"""
Orchestration layer and public API for IDA Search.

This module ties together the three pipeline stages:

    Frontend (``frontend.py``)  →  IR (``ir.py``)  →  Backend (``backend.py``)

It provides ``PatternLocator`` -- the main entry point that both
``plugin.py`` and ``ask_form.py`` use -- and display helpers.

Everything the IDA-facing modules need is re-exported here, so ``plugin.py``
and ``ask_form.py`` import only ``parse``: the ``BACKENDS`` registry and its
helpers, ``Pattern``, ``Endian``, ``Types``, ``AliasToType``,
``PatternCategory``, and the byte-search execution entry points.
"""

from __future__ import annotations

import typing
from itertools import groupby

from .ir import (
    SearchTerm,
    NumberTerm,
    TextTerm,
    BytesTerm,
    FloatTerm,
    RangeTerm,
    FloatRangeTerm,
)
from .model import SearchBackend, SearchCandidate, TermSet
from .frontend import (
    TypeSpec,
    Types,
    AliasToType,
    PatternCategory,
    UnicodeSpec,
    MagicSpec,
)
from .backend import (
    BACKENDS,
    BackendOptions,
    BackendSpec,
    Endian,
    Pattern,
    Progress,
    QueryKind,
    ResultView,
    ByteSearchBackend,
    SearchRun,
    SearchScope,
    backend_bit,
    byte_hit,
    compile_patterns,
    run_searches,
    search_byte_patterns,
    selected_backends,
)
from .transforms import TransformSpec, get_transform, list_transforms


__all__ = [
    "PatternLocator",
    "MAX_PATTERN_EXPANSION",
    # Registry, re-exported so plugin.py and ask_form.py import only parse.
    "BACKENDS",
    "BackendOptions",
    "BackendSpec",
    "Progress",
    "QueryKind",
    "ResultView",
    "SearchBackend",
    "SearchRun",
    "SearchScope",
    "backend_bit",
    "byte_hit",
    "compile_patterns",
    "run_searches",
    "search_byte_patterns",
    "selected_backends",
    # Frontend and byte-pattern types used by the UI.
    "AliasToType",
    "Endian",
    "Pattern",
    "PatternCategory",
    "TypeSpec",
    "Types",
    # Display helpers.
    "help",
    "html_overview",
    "overview",
]


MAX_PATTERN_EXPANSION = 512

# Re-export for backward compatibility (ask_form.py references parse.UnicodeString)
UnicodeString = UnicodeSpec


def _term_priority(term: SearchTerm) -> int:
    if isinstance(term, RangeTerm):
        return 0
    if isinstance(term, FloatRangeTerm):
        return 1
    if isinstance(term, NumberTerm):
        return 2
    if isinstance(term, FloatTerm):
        return 3
    if isinstance(term, BytesTerm):
        return 4
    if isinstance(term, TextTerm):
        return 5
    return 6


def _merge_patterns(patterns: list[Pattern]) -> list[Pattern]:
    """Deduplicate byte-identical patterns while preserving all meanings."""
    merged: dict[tuple[bytes, bytes | None, bool], Pattern] = {}
    for pattern in patterns:
        key = pattern.key
        existing = merged.get(key)
        if existing is None:
            merged[key] = pattern
            continue
        meanings = list(existing.meanings)
        for meaning in pattern.meanings:
            if meaning not in meanings:
                meanings.append(meaning)
        merged[key] = Pattern(
            data=existing.data,
            mask=existing.mask,
            strict_mask=existing.strict_mask,
            meanings=tuple(meanings),
        )
    return list(merged.values())


# ---------------------------------------------------------------------------
# PatternLocator -- main entry point
# ---------------------------------------------------------------------------


class PatternLocator:
    """Bridges user input to backend queries.

    Typical usage::

        loc = PatternLocator.from_string("0x100,i32", endian="little")
        specs = selected_backends(mask)
        for run in run_searches(specs, loc.queries_for(specs), scope, options):
            show(run.title, run.hits)
    """

    __slots__ = (
        "value",
        "type_spec",
        "transforms",
        "endian",
        "encodings",
        "case_sensitive",
    )

    def __init__(
        self,
        value: str,
        type_spec: type[TypeSpec],
        endian: Endian = Endian.LITTLE,
        encodings: tuple[str, ...] = ("utf-8", "utf-16le", "utf-32le"),
        case_sensitive: bool = False,
        transforms: tuple[type[TransformSpec], ...] = (),
    ):
        self.value = value
        self.type_spec = type_spec
        self.transforms = transforms
        self.endian = endian
        self.encodings = encodings
        self.case_sensitive = case_sensitive

    # -- Backward-compatible aliases --
    @property
    def type(self):
        return self.type_spec

    def __str__(self):
        return self.to_string()

    def __repr__(self):
        return self.to_string()

    def __eq__(self, other):
        if not isinstance(other, PatternLocator):
            return NotImplemented
        return (
            self.value == other.value
            and self.type_spec == other.type_spec
            and self.transforms == other.transforms
            and self.endian == other.endian
            and self.encodings == other.encodings
            and self.case_sensitive == other.case_sensitive
        )

    def __hash__(self):
        return hash((self.value, self.type_spec, self.transforms))

    @classmethod
    def from_string(cls, t: str, endian="little", encodings=None, case_sensitive=False):
        """Parse a user query string like ``"hello,u|b64"``."""
        value, type_spec, transforms = cls._split_pipeline(t)
        if encodings is None:
            encodings = ("utf-8", "utf-16le", "utf-32le")
        if isinstance(encodings, list):
            encodings = tuple(encodings)
        if isinstance(endian, str):
            endian = Endian(endian)
        return cls(
            value=value,
            type_spec=type_spec,
            endian=endian,
            encodings=encodings,
            case_sensitive=case_sensitive,
            transforms=transforms,
        )

    @staticmethod
    def _split_pipeline(
        query: str,
    ) -> tuple[str, type[TypeSpec], tuple[type[TransformSpec], ...]]:
        query = query.rstrip()
        if "," not in query:
            return query, MagicSpec, ()

        value, expression = query.rsplit(",", 1)
        stages = [stage.strip() for stage in expression.split("|")]
        if not stages or any(not stage for stage in stages):
            if expression == "":
                return value, MagicSpec, ()
            raise ValueError("Pipeline stages must not be empty")

        first_type = AliasToType.get(stages[0])
        transform_start = 1
        if first_type is None:
            first_transform = get_transform(stages[0])
            if first_transform is None:
                raise ValueError(f"Unknown source or transform: {stages[0]!r}")
            first_type = MagicSpec
            transform_start = 0

        transforms: list[type[TransformSpec]] = []
        for stage in stages[transform_start:]:
            transform = get_transform(stage)
            if transform is None:
                raise ValueError(f"Unknown transform: {stage!r}")
            transforms.append(transform)

        for index, transform in enumerate(transforms):
            if transform.must_be_terminal and index != len(transforms) - 1:
                raise ValueError(f"Transform {transform.aliases[0]!r} must be terminal")
        return value, first_type, tuple(transforms)

    def to_string(self):
        aliases = [a for a in self.type_spec.aliases if a]
        if self.transforms:
            stages = []
            if self.type_spec is not MagicSpec:
                stages.append(aliases[0])
            stages.extend(transform.aliases[0] for transform in self.transforms)
            return f"{self.value},{'|'.join(stages)}"
        return f"{self.value},{aliases[0]}" if aliases else self.value

    # -- Frontend: parse to typed candidates --

    def to_candidates(self) -> list[SearchCandidate]:
        """Parse user input into typed semantic candidates."""
        return self.type_spec.parse(self.value)

    def _ordered_candidates(self) -> list[SearchCandidate]:
        """Order candidates so Magic mode prefers specific parses first."""
        return sorted(
            self.to_candidates(),
            key=lambda candidate: _term_priority(candidate.term),
        )

    # -- Backend 1: byte-level patterns --

    def to_pattern(self) -> list[Pattern]:
        """Produce byte-search ``Pattern`` objects (existing behavior)."""
        backend = ByteSearchBackend()
        patterns: list[Pattern] = []
        for candidate in self.to_candidates():
            patterns.extend(
                backend.emit(
                    candidate,
                    self.endian,
                    list(self.encodings),
                    case_sensitive=(True if self.transforms else self.case_sensitive),
                )
            )
        patterns = _merge_patterns(patterns)
        self._check_pattern_budget(patterns)
        for transform in self.transforms:
            if transform.accepts_exact and any(
                not self._pattern_is_exact(pattern) for pattern in patterns
            ):
                raise ValueError(
                    f"Transform {transform.aliases[0]!r} requires exact input patterns"
                )
            transformed_patterns = [
                transformed
                for pattern in patterns
                for transformed in transform.apply(pattern)
            ]
            if not transformed_patterns:
                raise ValueError(
                    transform.empty_error
                    or f"Transform {transform.aliases[0]!r} produced no patterns"
                )
            patterns = _merge_patterns(transformed_patterns)
            self._check_pattern_budget(patterns)
        return patterns

    @staticmethod
    def _pattern_is_exact(pattern: Pattern) -> bool:
        return pattern.mask is None or all(
            mask_byte == 0xFF for mask_byte in pattern.mask
        )

    @staticmethod
    def _check_pattern_budget(patterns: list[Pattern]) -> None:
        if len(patterns) > MAX_PATTERN_EXPANSION:
            raise ValueError(
                f"Search expands to {len(patterns)} patterns; limit is "
                f"{MAX_PATTERN_EXPANSION}. Choose a more explicit source type."
            )

    # -- Backends 2-5: semantic term sets --

    def term_set_for(self, spec: BackendSpec) -> TermSet | None:
        """The terms *spec* can look for, or ``None`` if it can look for none.

        Applicability comes entirely from ``spec.accepts``, so adding a term
        type to a backend is a one-line change in the registry.
        """
        if self.transforms and not spec.supports_transforms:
            return None
        accepted = tuple(
            candidate
            for candidate in self._ordered_candidates()
            if type(candidate.term) in spec.accepts
        )
        if not accepted:
            return None
        return TermSet(accepted, self.case_sensitive)

    def query_for(self, spec: BackendSpec):
        """Build whatever query *spec* consumes, or ``None`` if inapplicable."""
        if spec.query_kind is QueryKind.PATTERNS:
            if self.transforms and not spec.supports_transforms:
                return None
            return self.to_pattern() or None
        return self.term_set_for(spec)

    def queries_for(
        self, specs: typing.Sequence[BackendSpec]
    ) -> dict[SearchBackend, typing.Any]:
        """Queries for the backends that can search for this input at all."""
        queries = {}
        for spec in specs:
            query = self.query_for(spec)
            if query is not None:
                queries[spec.id] = query
        return queries


# ---------------------------------------------------------------------------
# Display helpers (used by ask_form.py and the help system)
# ---------------------------------------------------------------------------


def help() -> str:
    """Full help text listing all type specifiers."""
    text = (
        "Specify type by placing a comma followed by a type specifier "
        "at the end of the value to find in the text field.\n"
        'For example, the value "453f,h" would search for the hex bytes '
        '0x45 and 0x3f, the value "0x100,i32" would search for the '
        'integer 256, or the value "2.5,lf" would search for the '
        "double '2.5'. Compose encoded searches as source|transform, "
        'for example "hello,u|b64". A transform without a source, such '
        'as "hello,b64", uses Magic as its source.\n\n'
        "Rank is an internal priority used by Magic mode: lower-rank types "
        "are considered first, and Magic currently only tries types with "
        "rank < 5.\n\n"
        "The full list of type specifiers is:"
    )
    for t in sorted(Types, key=lambda x: (x.category, x.rank, x.name)):
        aliases = [a for a in t.aliases if a]
        text += f"\n{t.name} ({','.join(aliases)}) - {t.description}"
    text += "\n\nTransforms:"
    for transform in list_transforms():
        text += f"\n{transform.name} ({','.join(transform.aliases)})"
    return text


def overview() -> str:
    """Short text overview grouped by category."""
    lines: list[str] = []
    for feature, types_iter in groupby(
        sorted(Types, key=lambda x: (x.category, x.rank, x.name)),
        key=lambda x: x.category,
    ):
        aliases: list[str] = []
        for t in types_iter:
            aliases.extend(a for a in t.aliases if a)
        lines.append(f"{feature.name}: {', '.join(aliases)}")
    transform_aliases = [
        alias for transform in list_transforms() for alias in transform.aliases
    ]
    lines.append(f"transforms: {', '.join(transform_aliases)}")
    return "\n".join(lines)


def html_overview() -> str:
    """HTML table overview grouped by category."""
    rows: list[str] = []
    for feature, types_iter in groupby(
        sorted(Types, key=lambda x: (x.category, x.rank, x.name)),
        key=lambda x: x.category,
    ):
        aliases: list[str] = []
        for t in types_iter:
            aliases.extend(a for a in t.aliases if a)
        rows.append(f"<tr><td>{feature.name}</td><td>{', '.join(aliases)}</td></tr>")
    transform_aliases = [
        alias for transform in list_transforms() for alias in transform.aliases
    ]
    rows.append(f"<tr><td>transforms</td><td>{', '.join(transform_aliases)}</td></tr>")

    nl = "\n"
    return f"""
<table>
    <tr><th>Feature</th><th>Aliases</th></tr>
    {nl.join(rows)}
</table>"""
