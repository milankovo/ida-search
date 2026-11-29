"""
Backends -- convert typed ``SearchCandidate`` objects into searchable queries.

Each backend targets a different search strategy, ordered from
fastest/least-semantic to slowest/most-semantic:

1. ``ByteSearchBackend``       -- raw byte matching via ``idaapi.bin_search``.
2. ``InsnOperandBackend``      -- ``decode_insn`` at every offset (or only at
   defined instructions), inspect operands.
3. ``MicrocodeBackend``        -- Hex-Rays ``mba.for_all_ops`` microcode visitor.
4. ``CTreeBackend``            -- Hex-Rays ``cfunc_t.body`` ctree walk.
5. ``PseudocodeTextBackend``   -- substring search in decompiled pseudocode text.

Backends 1-2 are always available.  Backends 3-5 require the Hex-Rays
decompiler.

Backend 1 produces ``Pattern`` objects for ``bin_search``. Backends 2-5 all
consume the same ``model.TermSet``, which owns the rules for deciding whether
an integer, string, or float found in the database matches what the user
typed. Execution returns structured ``SearchHit`` objects carrying the
meanings that actually matched.

The ``BACKENDS`` tuple near the bottom of this module is the registry the rest
of the plugin reads: which IR terms each backend accepts, whether it needs
Hex-Rays, how its results are shown, and how to run it.  ``run_searches()`` is
the entry point; it collapses the three Hex-Rays backends into a single
``sweep_functions()`` pass so a function is decompiled once even when all three
are selected.

Nothing here imports ``idaapi`` at module scope, so the module can be imported
and tested outside IDA.  Classes that must subclass an IDA type are built by
cached factories on first use.
"""

from __future__ import annotations

import functools
import logging
import struct
import typing
from dataclasses import dataclass
from enum import Enum

from contextlib import contextmanager

from . import hexrays_compat
from .ir import (
    SearchTerm,
    NumberTerm,
    TextTerm,
    BytesTerm,
    FloatTerm,
    RangeTerm,
    FloatRangeTerm,
)
from .model import (
    SearchBackend,
    SearchCandidate,
    SearchHit,
    SearchMeaning,
    TermSet,
)
from .range_patterns import float_range_patterns, integer_range_patterns


logger = logging.getLogger("ida-search")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@contextmanager
def wait_box(message: str):
    """Context manager wrapping ``idaapi.show_wait_box`` / ``hide_wait_box``."""
    import idaapi

    idaapi.show_wait_box(message)
    try:
        yield
    finally:
        idaapi.hide_wait_box()


class TemporaryFailure(Exception):
    """A single unit of work failed; the surrounding sweep should continue."""


class Progress:
    """Cancellation polling and failure accounting for one search.

    Every backend reports position through the same object, so cancellation
    behaves identically whether the loop counts bytes or functions, and a
    search that partly failed says so instead of silently returning fewer
    results.
    """

    def __init__(self, label: str, *, stride: int = 1):
        self.label = label
        self.stride = stride
        self.cancelled = False
        self.failures: list[str] = []
        self._since_poll = 0

    def step(self, ea: int) -> bool:
        """Report progress at *ea*; return ``False`` once the user cancels."""
        import idaapi

        self._since_poll += 1
        if self._since_poll < self.stride:
            return not self.cancelled
        self._since_poll = 0

        idaapi.show_addr(ea)
        if idaapi.user_cancelled():
            self.cancelled = True
        return not self.cancelled

    def failure(self, ea: int, what: str) -> None:
        """Record that *what* could not be searched at *ea*."""
        self.failures.append(f"{what} @ {ea:#x}")
        logger.exception("%s failed at %#x", what, ea)

    def annotate(self, title: str) -> str:
        """Append what went wrong to a result window title."""
        notes = []
        if self.cancelled:
            notes.append("cancelled")
        if self.failures:
            notes.append(f"{len(self.failures)} failed")
        return f"{title} ({', '.join(notes)})" if notes else title


# ---------------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------------


class Endian(Enum):
    LITTLE = "little"
    BIG = "big"
    BOTH = "both"

    @classmethod
    def from_ida(cls) -> Endian:
        import idaapi

        return cls("big" if idaapi.inf_is_be() else "little")


@dataclass(frozen=True)
class BackendOptions:
    """Execution parameters that are not part of what is being matched."""

    reqmat: int | None = None
    cmat: int | None = None
    defined_code_only: bool = False


@dataclass(frozen=True)
class SearchScope:
    """The address range a search should cover.

    Hex-Rays backends sweep whole functions and ignore this.
    """

    start_ea: int
    end_ea: int

    @classmethod
    def whole_database(cls) -> SearchScope:
        import idaapi

        return cls(idaapi.inf_get_min_ea(), idaapi.inf_get_max_ea())


@dataclass(frozen=True, eq=True)
class Pattern:
    """A byte pattern with optional mask, ready for ``idaapi.bin_search``.

    When ``mask`` is not ``None``, bytes with mask ``0xFF`` must match
    exactly while bytes with mask ``0x00`` are wildcards.

    If ``strict_mask`` is ``True``, at least one mask byte has a value
    other than ``0x00`` or ``0xFF`` (per-bit masking), which requires
    ``BIN_SEARCH_BITMASK`` in IDA.

    ``meanings`` records every semantic interpretation that produced these
    bytes. Pattern identity remains byte/mask-based so callers can explicitly
    merge meanings for equivalent patterns.
    """

    data: bytes
    mask: bytes | None = None
    strict_mask: bool = False
    meanings: tuple[SearchMeaning, ...] = ()

    @property
    def key(self) -> tuple[bytes, bytes | None, bool]:
        """Byte-level identity, ignoring the meanings carried alongside."""
        return (self.data, self.mask, self.strict_mask)

    def __hash__(self):
        return hash(self.key)

    def __eq__(self, other):
        if not isinstance(other, Pattern):
            return NotImplemented
        return self.key == other.key

    def __str__(self):
        label = (
            "; ".join(meaning.display() for meaning in self.meanings)
            if self.meanings
            else "?"
        )
        if self.mask:
            assert len(self.data) == len(self.mask)
            parts: list[str] = []
            if self.strict_mask:
                for d, m in zip(self.data, self.mask):
                    parts.append(f"{d:02X}/{m:02X}")
            else:
                for d, m in zip(self.data, self.mask):
                    parts.append(f"{d:02X}" if m == 0xFF else "??")
            return f"{label}: {' '.join(parts)}"
        return f"{label}: {self.data.hex(' ')}"


# ===================================================================
# 1. ByteSearchBackend
# ===================================================================


def _encode_string(
    value: str, encodings: list[str]
) -> typing.Generator[tuple[str, bytes], None, None]:
    for enc in encodings:
        try:
            yield enc, value.encode(enc)
        except (UnicodeEncodeError, LookupError):
            pass


class ByteSearchBackend:
    """Produce ``Pattern`` objects for ``idaapi.bin_search``."""

    def emit(
        self,
        candidate: SearchCandidate,
        endian: Endian,
        encodings: list[str],
        *,
        case_sensitive: bool = False,
    ) -> list[Pattern]:
        term = candidate.term
        match term:
            case NumberTerm():
                return self._emit_number(term, candidate.meaning, endian)
            case TextTerm():
                return self._emit_text(
                    term,
                    candidate.meaning,
                    endian,
                    encodings,
                    case_sensitive,
                )
            case BytesTerm():
                return self._emit_bytes(term, candidate.meaning)
            case FloatTerm():
                return self._emit_float(term, candidate.meaning, endian)
            case RangeTerm():
                return self._emit_integer_range(term, candidate.meaning, endian)
            case FloatRangeTerm():
                return self._emit_float_range(term, candidate.meaning, endian)
            case _:
                return []

    # -- Number -----------------------------------------------------------

    @staticmethod
    def _emit_number(
        term: NumberTerm, meaning: SearchMeaning, endian: Endian
    ) -> list[Pattern]:
        results: list[tuple[str, bytes]] = []
        try:
            for byte_order in ByteSearchBackend._byte_orders(term.byte_orders, endian):
                results.append(
                    (
                        f"{byte_order}-endian",
                        term.value.to_bytes(
                            term.width,
                            byte_order,
                            signed=term.signed,
                        ),
                    )
                )
        except OverflowError:
            return []
        return [
            Pattern(
                data=data,
                meanings=(meaning.with_representation(representation),),
            )
            for representation, data in results
        ]

    # -- Text -------------------------------------------------------------

    @staticmethod
    def _emit_text(
        term: TextTerm,
        meaning: SearchMeaning,
        endian: Endian,
        encodings: list[str],
        case_sensitive: bool = False,
    ) -> list[Pattern]:
        enc_list: list[str]
        match term.encoding:
            case None:
                enc_list = list(encodings)
            case "ascii+latin1":
                enc_list = ["ascii", "latin1"]
            case "unicode":
                enc_list = ["utf-8"]
                match endian:
                    case Endian.BIG:
                        enc_list.extend(["utf-16be", "utf-32be"])
                    case Endian.LITTLE:
                        enc_list.extend(["utf-16le", "utf-32le"])
                    case Endian.BOTH:
                        enc_list.extend(
                            ["utf-16le", "utf-16be", "utf-32le", "utf-32be"]
                        )
            case "cp500":
                enc_list = ["cp500"]
            case _:
                enc_list = [term.encoding]

        if case_sensitive:
            return [
                Pattern(
                    data=data,
                    meanings=(meaning.with_representation(encoding),),
                )
                for encoding, data in _encode_string(term.text, enc_list)
            ]

        # Case-insensitive: bitmask trick for ASCII-compatible encodings,
        # upper/lower variant fallback for EBCDIC.
        results: list[Pattern] = []
        for enc in enc_list:
            if enc == "cp500":
                for variant in (term.text.upper(), term.text.lower()):
                    try:
                        results.append(
                            Pattern(
                                data=variant.encode(enc),
                                meanings=(meaning.with_representation(enc),),
                            )
                        )
                    except (UnicodeEncodeError, LookupError):
                        pass
            else:
                try:
                    data = term.text.encode(enc)
                except (UnicodeEncodeError, LookupError):
                    continue
                mask_bytes = bytearray(len(data))
                has_alpha = False
                for i, b in enumerate(data):
                    if 0x41 <= (b & 0xDF) <= 0x5A:
                        mask_bytes[i] = 0xDF
                        has_alpha = True
                    else:
                        mask_bytes[i] = 0xFF
                if has_alpha:
                    results.append(
                        Pattern(
                            data=data,
                            mask=bytes(mask_bytes),
                            strict_mask=True,
                            meanings=(meaning.with_representation(enc),),
                        )
                    )
                else:
                    results.append(
                        Pattern(
                            data=data,
                            meanings=(meaning.with_representation(enc),),
                        )
                    )
        return results

    # -- Bytes ------------------------------------------------------------

    @staticmethod
    def _emit_bytes(term: BytesTerm, meaning: SearchMeaning) -> list[Pattern]:
        return [
            Pattern(
                data=term.data,
                mask=term.mask,
                strict_mask=term.strict_mask,
                meanings=(meaning,),
            )
        ]

    # -- Float ------------------------------------------------------------

    @staticmethod
    def _emit_float(
        term: FloatTerm, meaning: SearchMeaning, endian: Endian
    ) -> list[Pattern]:
        fmt = "f" if term.width == 4 else "d"
        endian_formats = [
            (
                f"{byte_order}-endian",
                "<" if byte_order == "little" else ">",
            )
            for byte_order in ByteSearchBackend._byte_orders(term.byte_orders, endian)
        ]
        return [
            Pattern(
                data=struct.pack(f"{endian_char}{fmt}", term.value),
                meanings=(meaning.with_representation(representation),),
            )
            for representation, endian_char in endian_formats
        ]

    @staticmethod
    def _byte_orders(fixed: tuple[str, ...] | None, endian: Endian) -> tuple[str, ...]:
        if fixed is not None:
            return fixed
        if endian == Endian.BOTH:
            return ("little", "big")
        return (endian.value,)

    @staticmethod
    def _range_pattern(
        data: bytes,
        mask: bytes,
        meaning: SearchMeaning,
        byte_order: str,
    ) -> Pattern:
        return Pattern(
            data=data,
            mask=mask,
            strict_mask=any(mask_byte not in (0x00, 0xFF) for mask_byte in mask),
            meanings=(meaning.with_representation(f"{byte_order}-endian"),),
        )

    @classmethod
    def _emit_integer_range(
        cls, term: RangeTerm, meaning: SearchMeaning, endian: Endian
    ) -> list[Pattern]:
        if term.width is None:
            return []
        results: list[Pattern] = []
        for byte_order in cls._byte_orders(term.byte_orders, endian):
            for data, mask in integer_range_patterns(
                term.low,
                term.high,
                width=term.width,
                signed=term.signed,
                byte_order=byte_order,
            ):
                results.append(cls._range_pattern(data, mask, meaning, byte_order))
        return results

    @classmethod
    def _emit_float_range(
        cls,
        term: FloatRangeTerm,
        meaning: SearchMeaning,
        endian: Endian,
    ) -> list[Pattern]:
        results: list[Pattern] = []
        for byte_order in cls._byte_orders(term.byte_orders, endian):
            for data, mask in float_range_patterns(
                term.low,
                term.high,
                width=term.width,
                byte_order=byte_order,
            ):
                results.append(cls._range_pattern(data, mask, meaning, byte_order))
        return results


def compile_patterns(patterns: typing.Sequence[Pattern]):
    """Compile ``Pattern`` objects for ``idaapi.bin_search``.

    Returns the compiled vector and the search flags the patterns require.

    ``__to_bytevec`` is a private SWIG helper with no stability guarantee
    across IDA releases; this is deliberately the only place it is used.
    """
    import idaapi
    from ida_bytes import __to_bytevec

    compiled = idaapi.compiled_binpat_vec_t()
    flags = 0
    for pattern in patterns:
        entry = compiled.push_back()
        entry.bytes = __to_bytevec(pattern.data)
        if pattern.mask is not None:
            entry.mask = __to_bytevec(pattern.mask)
            if pattern.strict_mask:
                flags |= idaapi.BIN_SEARCH_BITMASK
    return compiled, flags


def byte_hit(patterns: typing.Sequence[Pattern], ea: int, index: int) -> SearchHit:
    """Build a hit from the pattern that ``bin_search`` reported."""
    pattern = patterns[index]
    return SearchHit(
        ea=ea,
        backend=SearchBackend.BYTES,
        meanings=pattern.meanings,
        length=len(pattern.data),
    )


BYTE_POLL_STRIDE = 0x1000


def search_byte_patterns(
    patterns: typing.Sequence[Pattern],
    scope: SearchScope,
    options: BackendOptions = BackendOptions(),
    progress: Progress | None = None,
) -> typing.Generator[SearchHit, None, None]:
    """Yield every occurrence of *patterns* within *scope*."""
    import idaapi

    if not patterns:
        return

    progress = progress or Progress("Searching bytes...", stride=BYTE_POLL_STRIDE)
    compiled, flags = compile_patterns(patterns)

    with wait_box(progress.label):
        ea = scope.start_ea
        while ea < scope.end_ea:
            ea, index = idaapi.bin_search(
                ea, scope.end_ea, compiled, flags | idaapi.BIN_SEARCH_FORWARD
            )
            if ea == idaapi.BADADDR:
                return

            yield byte_hit(patterns, ea, index)
            ea += 1
            if not progress.step(ea):
                return


# ===================================================================
# 2. InsnOperandBackend
# ===================================================================


class InsnOperandBackend:
    """Select the terms an instruction-operand sweep can look for."""

    def emit(self, candidate: SearchCandidate) -> TermSet | None:
        match candidate.term:
            case NumberTerm() | RangeTerm():
                return TermSet(candidates=(candidate,))
            case _:
                return None


def _segment_ranges(start_ea: int, end_ea: int):
    """Yield ``(seg_start, seg_end)`` for every segment intersecting the range."""
    import ida_segment

    seg = ida_segment.get_first_seg()
    while seg is not None:
        s = max(seg.start_ea, start_ea)
        e = min(seg.end_ea, end_ea)
        if s < e:
            yield s, e
        seg = ida_segment.get_next_seg(seg.start_ea)


def _defined_code(start_ea: int, end_ea: int) -> typing.Iterator[int]:
    """Yield the head of every instruction IDA has already disassembled."""
    import ida_bytes
    import idautils

    for seg_start, seg_end in _segment_ranges(start_ea, end_ea):
        for ea in idautils.Heads(seg_start, seg_end):
            if ida_bytes.is_code(ida_bytes.get_flags(ea)):
                yield ea


def _every_offset(start_ea: int, end_ea: int) -> typing.Iterator[int]:
    """Yield every address in range, so undisassembled bytes are decoded too."""
    for seg_start, seg_end in _segment_ranges(start_ea, end_ea):
        yield from range(seg_start, seg_end)


def _operand_meanings(terms: TermSet, insn) -> tuple[SearchMeaning, ...]:
    """Meanings matched by the first operand of *insn* that matches anything.

    An instruction is reported once, so the search stops at the operand that
    made it a hit rather than describing every operand.
    """
    import idaapi

    for op in insn.ops:
        if op.type == idaapi.o_void:
            break
        meanings: list[SearchMeaning] = []
        for meaning in (*terms.numbers(op.value), *terms.numbers(op.addr)):
            if meaning not in meanings:
                meanings.append(meaning)
        if meanings:
            return tuple(meanings)
    return ()


def search_insn_operands(
    terms: TermSet,
    scope: SearchScope,
    options: BackendOptions = BackendOptions(),
    progress: Progress | None = None,
) -> typing.Generator[SearchHit, None, None]:
    """Decode instructions and yield the ones with a matching operand.

    By default every byte offset is tried, which finds constants in bytes IDA
    never disassembled at the cost of also decoding data.  With
    ``options.defined_code_only`` only existing instructions are visited.

    Requires ``idaapi`` (runs inside IDA).
    """
    import idaapi

    progress = progress or Progress(
        "Searching instruction operands...", stride=BYTE_POLL_STRIDE
    )
    addresses = _defined_code if options.defined_code_only else _every_offset

    with wait_box(progress.label):
        insn = idaapi.insn_t()
        for ea in addresses(scope.start_ea, scope.end_ea):
            length = idaapi.decode_insn(insn, ea)
            if length > 0:
                meanings = _operand_meanings(terms, insn)
                if meanings:
                    yield SearchHit(
                        ea=ea,
                        backend=SearchBackend.INSTRUCTION,
                        meanings=meanings,
                        length=length,
                        detail=idaapi.generate_disasm_line(
                            ea, idaapi.GENDSM_REMOVE_TAGS
                        ),
                    )
            if not progress.step(ea):
                return


# ===================================================================
# Hex-Rays function sweep
# ===================================================================


class FunctionContext:
    """One function's Hex-Rays artifacts, produced at most once.

    Microcode generation and decompilation are the expensive parts of every
    Hex-Rays backend.  When several backends run together they share one
    context per function, so a function is decompiled once no matter how many
    of them asked for it.
    """

    __slots__ = ("ea", "options", "_mba", "_cfunc")

    _UNSET = object()

    def __init__(self, ea: int, options: BackendOptions):
        self.ea = ea
        self.options = options
        self._mba = self._UNSET
        self._cfunc = self._UNSET

    def microcode(self):
        """Microcode at the requested maturity, or ``None`` if unavailable."""
        if self._mba is self._UNSET:
            self._mba = self._generate_microcode()
        return self._mba

    def cfunc(self):
        """The decompiled function, or ``None`` if it cannot be decompiled."""
        if self._cfunc is self._UNSET:
            self._cfunc = self._decompile()
        return self._cfunc

    def _generate_microcode(self):
        import idaapi

        pfn = idaapi.get_func(self.ea)
        if not pfn:
            return None
        reqmat = self.options.reqmat
        if reqmat is None:
            reqmat = idaapi.MMAT_LOCOPT
        return idaapi.gen_microcode(
            idaapi.mba_ranges_t(pfn),
            idaapi.hexrays_failure_t(),
            None,
            idaapi.DECOMP_ALL_BLKS | idaapi.DECOMP_NO_WAIT,
            reqmat,
        )

    def _decompile(self):
        import idaapi

        return idaapi.decompile(self.ea)


class FunctionVisitor(typing.Protocol):
    """A backend's per-function half, as the sweep sees it."""

    backend: SearchBackend

    def visit(self, ctx: FunctionContext) -> typing.Iterator[SearchHit]:
        """Yield the hits this backend finds in one function."""
        ...


@functools.lru_cache(maxsize=None)
def _maturity_hook_class():
    """Build the ``Hexrays_Hooks`` subclass once, on first use inside IDA."""
    import idaapi

    class _MaturityHook(idaapi.Hexrays_Hooks):
        """Catches the ctree at a maturity earlier than ``CMAT_FINAL``.

        Installed once for a whole sweep rather than once per function, and
        keyed by entry address so hits survive until the visitor that wants
        them gets its turn.
        """

        def __init__(self, target_cmat: int, walk):
            super().__init__()
            self.target_cmat = target_cmat
            self.walk = walk
            self.captured: dict[int, list[SearchHit]] = {}

        def maturity(self, cfunc, new_maturity):
            if new_maturity == self.target_cmat:
                self.captured[cfunc.entry_ea] = list(self.walk(cfunc))
            return 0

        def take(self, ea: int) -> list[SearchHit] | None:
            return self.captured.pop(ea, None)

    return _MaturityHook


@contextmanager
def _maturity_capture(visitors: typing.Sequence[FunctionVisitor], cmat: int | None):
    """Install a maturity hook for the sweep, if any visitor needs one."""
    import idaapi

    ctree = next(
        (v for v in visitors if isinstance(v, CTreeVisitor)),
        None,
    )
    if ctree is None or cmat is None or cmat == idaapi.CMAT_FINAL:
        yield None
        return

    hook = _maturity_hook_class()(cmat, ctree.walk)
    hook.hook()
    ctree.hook = hook
    try:
        yield hook
    finally:
        ctree.hook = None
        hook.unhook()


def sweep_functions(
    visitors: typing.Sequence[FunctionVisitor],
    options: BackendOptions,
    progress: Progress,
) -> typing.Generator[SearchHit, None, None]:
    """Run every visitor over every function, decompiling each one once.

    Hits from all visitors are interleaved; each carries its own
    ``SearchHit.backend`` so the caller can route them to separate views.
    """
    import idaapi
    import idautils

    if not visitors or not idaapi.init_hexrays_plugin():
        return

    with wait_box(progress.label), _maturity_capture(visitors, options.cmat):
        for fnc_ea in idautils.Functions():
            ctx = FunctionContext(fnc_ea, options)
            for visitor in visitors:
                try:
                    yield from visitor.visit(ctx)
                except Exception:
                    progress.failure(fnc_ea, visitor.backend.value)
            if not progress.step(fnc_ea):
                return


# ===================================================================
# 3. MicrocodeBackend
# ===================================================================


class MicrocodeBackend:
    """Select the terms a Hex-Rays microcode sweep can look for."""

    def emit(
        self, candidate: SearchCandidate, *, case_sensitive: bool = False
    ) -> TermSet | None:
        match candidate.term:
            case (
                NumberTerm() | RangeTerm() | TextTerm() | FloatTerm() | FloatRangeTerm()
            ):
                return TermSet(
                    candidates=(candidate,),
                    case_sensitive=case_sensitive,
                )
            case _:
                return None


@functools.lru_cache(maxsize=None)
def _mop_visitor_class():
    """Build the ``mop_visitor_t`` subclass once, on first use inside IDA."""
    import idaapi

    class _MopVisitor(idaapi.mop_visitor_t):
        def __init__(self, fnc_ea: int, terms: TermSet):
            super().__init__()
            self.fnc_ea = fnc_ea
            self.terms = terms
            self.rangeset = terms.rangeset()
            self.results: list[SearchHit] = []

        def _hit_ea(self) -> int | None:
            """Best real address for the current operand, or ``None``."""
            curins = self.curins
            if curins is not None and curins.ea != idaapi.BADADDR:
                return curins.ea
            if self.fnc_ea != idaapi.BADADDR:
                return self.fnc_ea
            return None

        def _add(self, ea: int, meanings, detail: str) -> None:
            if meanings:
                self.results.append(
                    SearchHit(
                        ea=ea,
                        backend=SearchBackend.MICROCODE,
                        meanings=tuple(meanings),
                        detail=detail,
                    )
                )

        def _numeric_values(self, op) -> set[int]:
            values: set[int] = set()
            if op.is_constant():
                values.add(op.unsigned_value())
            if op.a is not None and op.a.is_constant():
                values.add(op.a.unsigned_value())
            if op.g is not None:
                values.add(op.g)
            if op.nnn is not None:
                values.add(op.nnn.value)
            if op.f is not None and op.f.callee != idaapi.BADADDR:
                values.add(op.f.callee)
            return values

        def _text_values(self, op) -> list[str]:
            values: list[str] = []
            if op.helper:
                values.append(op.helper)
            if op.cstr:
                values.append(op.cstr)
            if op.f is not None and op.f.callee != idaapi.BADADDR:
                callee_name = idaapi.get_name(op.f.callee)
                if callee_name:
                    values.append(callee_name)
            return values

        def visit_mop(self, op, tif, is_target: bool) -> int:
            ea = self._hit_ea()
            if ea is None:
                return 0

            if self.rangeset is not None:
                meanings: list[SearchMeaning] = []
                for value in self._numeric_values(op):
                    if not self.rangeset.contains(value):
                        continue
                    for meaning in self.terms.numbers(value):
                        if meaning not in meanings:
                            meanings.append(meaning)
                self._add(ea, meanings, op.dstr())

            if self.terms.has_texts:
                for text in self._text_values(op):
                    self._add(ea, self.terms.texts(text), text)

            if self.terms.has_floats:
                value = hexrays_compat.float_value(op)
                if value is not None:
                    self._add(ea, self.terms.floats(value), op.dstr())

            return 0

    return _MopVisitor


class MicrocodeVisitor:
    """Searches one function's microcode operands."""

    backend = SearchBackend.MICROCODE

    def __init__(self, terms: TermSet):
        self.terms = terms

    def visit(self, ctx: FunctionContext) -> typing.Iterator[SearchHit]:
        mba = ctx.microcode()
        if not mba:
            return iter(())
        visitor = _mop_visitor_class()(ctx.ea, self.terms)
        mba.for_all_ops(visitor)
        return iter(visitor.results)


def search_microcode(
    terms: TermSet,
    scope: SearchScope | None = None,
    options: BackendOptions = BackendOptions(),
    progress: Progress | None = None,
) -> typing.Generator[SearchHit, None, None]:
    """Sweep all functions in the IDB for microcode matches."""
    yield from sweep_functions(
        [MicrocodeVisitor(terms)],
        options,
        progress or Progress("Searching microcode..."),
    )


# ===================================================================
# 4. CTreeBackend
# ===================================================================


class CTreeBackend:
    """Select the terms a Hex-Rays ctree walk can look for."""

    def emit(
        self, candidate: SearchCandidate, *, case_sensitive: bool = False
    ) -> TermSet | None:
        match candidate.term:
            case (
                NumberTerm() | RangeTerm() | TextTerm() | FloatTerm() | FloatRangeTerm()
            ):
                return TermSet(
                    candidates=(candidate,),
                    case_sensitive=case_sensitive,
                )
            case _:
                return None


@functools.lru_cache(maxsize=None)
def _ctree_visitor_class():
    """Build the ``ctree_parentee_t`` subclass once, on first use inside IDA."""
    import idaapi

    class _CTreeVisitor(idaapi.ctree_parentee_t):
        def __init__(self, fnc_ea: int, terms: TermSet):
            super().__init__()
            self.fnc_ea = fnc_ea
            self.terms = terms
            self.results: list[SearchHit] = []

        def _add(self, ea: int, meanings, detail: str) -> None:
            if meanings:
                self.results.append(
                    SearchHit(
                        ea=ea,
                        backend=SearchBackend.CTREE,
                        meanings=meanings,
                        detail=detail,
                    )
                )

        def _match_ea(self, expr) -> int:
            if expr.ea != idaapi.BADADDR:
                return expr.ea

            parent_expr = self.parent_expr()
            if parent_expr is not None and parent_expr.ea != idaapi.BADADDR:
                return parent_expr.ea

            return self._match_insn_ea(expr)

        def _match_insn_ea(self, insn) -> int:
            if insn.ea != idaapi.BADADDR:
                return insn.ea

            parent_insn = self.parent_insn()
            if parent_insn is not None and parent_insn.ea != idaapi.BADADDR:
                return parent_insn.ea

            return self.fnc_ea

        def visit_expr(self, expr):
            ea = self._match_ea(expr)
            terms = self.terms

            if terms.has_numbers and expr.op in (idaapi.cot_num, idaapi.cot_obj):
                label = "num" if expr.op == idaapi.cot_num else "obj_ea"
                for value in hexrays_compat.iter_numeric_values(expr):
                    meanings = terms.numbers(value)
                    if meanings:
                        self._add(ea, meanings, f"{label} {value:#x}")
                        break

            if terms.has_texts:
                if expr.op == idaapi.cot_str:
                    expr_string = expr.string or ""
                    self._add(ea, terms.texts(expr_string), f'str "{expr_string}"')
                elif expr.op == idaapi.cot_obj:
                    name = idaapi.get_name(expr.obj_ea)
                    if name:
                        self._add(ea, terms.texts(name), f"obj {name}")

            if terms.has_floats and expr.op == idaapi.cot_fnum:
                value = hexrays_compat.float_value(expr)
                if value is not None:
                    self._add(ea, terms.floats(value), f"fnum {value}")

            return 0

        def visit_insn(self, insn):
            if not self.terms.has_numbers or insn.op != idaapi.cit_switch:
                return 0

            payload = hexrays_compat.switch_payload(insn)
            for value in hexrays_compat.iter_switch_case_values(payload):
                meanings = self.terms.numbers(value)
                if meanings:
                    self._add(
                        self._match_insn_ea(insn),
                        meanings,
                        f"switch case {value:#x}",
                    )
                    break

            return 0

    return _CTreeVisitor


class CTreeVisitor:
    """Searches one function's decompiled AST.

    When the caller asks for a maturity earlier than ``CMAT_FINAL``, the
    sweep installs a maturity hook and sets ``self.hook``; the walk then runs
    from inside the decompiler callback instead of on the finished ctree.
    """

    backend = SearchBackend.CTREE

    def __init__(self, terms: TermSet):
        self.terms = terms
        self.hook = None

    def walk(self, cfunc) -> list[SearchHit]:
        visitor = _ctree_visitor_class()(cfunc.entry_ea, self.terms)
        visitor.apply_to(cfunc.body, None)
        return visitor.results

    def visit(self, ctx: FunctionContext) -> typing.Iterator[SearchHit]:
        cfunc = ctx.cfunc()
        if not cfunc:
            return iter(())

        if self.hook is None:
            return iter(self.walk(cfunc))

        captured = self.hook.take(ctx.ea)
        if captured is None:
            # The decompiler never reported the requested maturity, usually
            # because it served a cached result.
            raise TemporaryFailure(f"maturity {self.hook.target_cmat} not reached")
        return iter(captured)


def search_ctree(
    terms: TermSet,
    scope: SearchScope | None = None,
    options: BackendOptions = BackendOptions(),
    progress: Progress | None = None,
) -> typing.Generator[SearchHit, None, None]:
    """Sweep all functions for ctree matches."""
    yield from sweep_functions(
        [CTreeVisitor(terms)],
        options,
        progress or Progress("Searching ctree..."),
    )


# ===================================================================
# 5. PseudocodeTextBackend
# ===================================================================


class PseudocodeTextBackend:
    """Select the terms a decompiled-text search can look for."""

    def emit(
        self, candidate: SearchCandidate, *, case_sensitive: bool = False
    ) -> TermSet | None:
        match candidate.term:
            case NumberTerm() | TextTerm() | FloatTerm():
                return TermSet(
                    candidates=(candidate,),
                    case_sensitive=case_sensitive,
                )
            case _:
                return None


class PseudocodeVisitor:
    """Substring-searches one function's rendered pseudocode."""

    backend = SearchBackend.PSEUDOCODE

    def __init__(self, terms: TermSet):
        self.terms = terms

    def visit(self, ctx: FunctionContext) -> typing.Iterator[SearchHit]:
        import idaapi

        cfunc = ctx.cfunc()
        if not cfunc:
            return

        for index, sline in enumerate(cfunc.pseudocode):
            line = idaapi.tag_remove(sline.line)
            meanings = self.terms.matching_substrings(line)
            if meanings:
                yield SearchHit(
                    ea=ctx.ea,
                    backend=SearchBackend.PSEUDOCODE,
                    meanings=meanings,
                    detail=line,
                    line_number=index,
                )


def search_pseudocode(
    terms: TermSet,
    scope: SearchScope | None = None,
    options: BackendOptions = BackendOptions(),
    progress: Progress | None = None,
) -> typing.Generator[SearchHit, None, None]:
    """Sweep all functions for pseudocode text matches."""
    yield from sweep_functions(
        [PseudocodeVisitor(terms)],
        options,
        progress or Progress("Searching pseudocode..."),
    )


# ===================================================================
# Backend registry
# ===================================================================


class QueryKind(str, Enum):
    """What kind of query a backend consumes."""

    PATTERNS = "patterns"
    TERMS = "terms"


class ResultView(str, Enum):
    """Which chooser layout presents a backend's hits."""

    ADDRESS = "address"
    CODE = "code"
    DETAIL = "detail"
    PSEUDOCODE = "pseudocode"


_ALL_TERMS: frozenset[type[SearchTerm]] = frozenset(
    {NumberTerm, TextTerm, BytesTerm, FloatTerm, RangeTerm, FloatRangeTerm}
)
_SEMANTIC_TERMS: frozenset[type[SearchTerm]] = frozenset(
    {NumberTerm, TextTerm, FloatTerm, RangeTerm, FloatRangeTerm}
)


@dataclass(frozen=True)
class BackendSpec:
    """Everything the rest of the plugin needs to know about a backend.

    ``accepts`` is the applicability matrix: which IR term types this backend
    can look for. It is the single source of truth, so the form, the dispatch
    loop and the docs all agree without being edited in step.

    A backend that works function by function supplies ``visitor`` as well as
    ``run``.  Selecting several such backends at once then costs one pass over
    the database instead of one per backend, because ``sweep_functions`` runs
    their visitors against a shared ``FunctionContext``.
    """

    id: SearchBackend
    label: str
    form_label: str
    query_kind: QueryKind
    accepts: frozenset[type[SearchTerm]]
    requires_hexrays: bool
    supports_transforms: bool
    result_view: ResultView
    run: typing.Callable[..., typing.Iterator[SearchHit]]
    visitor: typing.Callable[[TermSet], FunctionVisitor] | None = None
    poll_stride: int = 1
    option_field: str | None = None
    option_label: str | None = None


BACKENDS: tuple[BackendSpec, ...] = (
    BackendSpec(
        id=SearchBackend.BYTES,
        label="Byte search",
        form_label="B~y~te search",
        query_kind=QueryKind.PATTERNS,
        accepts=_ALL_TERMS,
        requires_hexrays=False,
        supports_transforms=True,
        result_view=ResultView.ADDRESS,
        run=search_byte_patterns,
        poll_stride=BYTE_POLL_STRIDE,
    ),
    BackendSpec(
        id=SearchBackend.INSTRUCTION,
        label="Instruction operand",
        form_label="~I~nstruction operands",
        query_kind=QueryKind.TERMS,
        accepts=frozenset({NumberTerm, RangeTerm}),
        requires_hexrays=False,
        supports_transforms=False,
        result_view=ResultView.CODE,
        run=search_insn_operands,
        poll_stride=BYTE_POLL_STRIDE,
    ),
    BackendSpec(
        id=SearchBackend.MICROCODE,
        label="Microcode",
        form_label="~M~icrocode",
        query_kind=QueryKind.TERMS,
        accepts=_SEMANTIC_TERMS,
        requires_hexrays=True,
        supports_transforms=False,
        result_view=ResultView.DETAIL,
        run=search_microcode,
        visitor=MicrocodeVisitor,
        option_field="reqmat",
        option_label="Microcode ~r~eqmat",
    ),
    BackendSpec(
        id=SearchBackend.CTREE,
        label="CTree",
        form_label="Ctr~e~e",
        query_kind=QueryKind.TERMS,
        accepts=_SEMANTIC_TERMS,
        requires_hexrays=True,
        supports_transforms=False,
        result_view=ResultView.DETAIL,
        run=search_ctree,
        visitor=CTreeVisitor,
        option_field="cmat",
        option_label="Ctree ~m~aturity",
    ),
    BackendSpec(
        id=SearchBackend.PSEUDOCODE,
        label="Pseudocode",
        form_label="Pseu~d~ocode text",
        query_kind=QueryKind.TERMS,
        accepts=frozenset({NumberTerm, TextTerm, FloatTerm}),
        requires_hexrays=True,
        supports_transforms=False,
        result_view=ResultView.PSEUDOCODE,
        run=search_pseudocode,
        visitor=PseudocodeVisitor,
    ),
)


def backend_bit(spec: BackendSpec) -> int:
    """Bit index of *spec* in the backend selection mask."""
    return BACKENDS.index(spec)


def selected_backends(mask: int) -> tuple[BackendSpec, ...]:
    """The backends a selection mask turns on, in registry order."""
    return tuple(spec for bit, spec in enumerate(BACKENDS) if mask & (1 << bit))


@dataclass
class SearchRun:
    """One backend's results and how the search that produced them went."""

    spec: BackendSpec
    progress: Progress
    hits: list[SearchHit]

    @property
    def title(self) -> str:
        return self.progress.annotate(f"{self.spec.label} results")


def run_searches(
    specs: typing.Sequence[BackendSpec],
    queries: dict[SearchBackend, typing.Any],
    scope: SearchScope,
    options: BackendOptions,
) -> list[SearchRun]:
    """Run every requested backend, sharing work where the backends allow it.

    Backends that walk functions are collapsed into a single sweep, so
    selecting microcode, ctree and pseudocode together decompiles the database
    once rather than three times.
    """
    requested = [spec for spec in specs if spec.id in queries]
    standalone = [spec for spec in requested if spec.visitor is None]
    sweeping = [spec for spec in requested if spec.visitor is not None]

    runs = {
        spec.id: SearchRun(
            spec,
            Progress(f"Searching: {spec.label}", stride=spec.poll_stride),
            [],
        )
        for spec in requested
    }

    for spec in standalone:
        run = runs[spec.id]
        run.hits.extend(spec.run(queries[spec.id], scope, options, run.progress))

    if sweeping:
        shared = Progress("Searching: " + ", ".join(spec.label for spec in sweeping))
        visitors = [
            typing.cast(typing.Any, spec.visitor)(queries[spec.id]) for spec in sweeping
        ]
        for hit in sweep_functions(visitors, options, shared):
            runs[hit.backend].hits.append(hit)
        for spec in sweeping:
            runs[spec.id].progress = shared

    return [runs[spec.id] for spec in requested]
