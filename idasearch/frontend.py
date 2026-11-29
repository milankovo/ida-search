"""
Frontend -- parsers that convert user text into IR nodes.

Each ``TypeSpec`` subclass knows how to parse a particular input format
(hex bytes, integers, text, etc.) and produce one or more ``SearchTerm``
IR nodes.  The parsing is *purely syntactic* -- no encoding, endianness,
or search-strategy decisions happen here.

To add a new input type:
    1. Subclass ``TypeSpec``.
    2. Set ``name``, ``aliases``, ``description``, ``category``, ``rank``.
    3. Implement ``parse(value: str) -> list[SearchCandidate]``.
    4. The new class is auto-registered via ``TypeSpec.__init_subclass__``.

The module also provides the routing layer:
    - ``Types`` -- sorted list of all registered ``TypeSpec`` subclasses.
    - ``AliasToType`` -- alias string -> ``TypeSpec`` lookup dict.

``PatternLocator._split_pipeline`` in ``parse.py`` is the single place that
turns user input like ``"0x100,i32"`` or ``"hello,u|b64"`` into a value, a
source ``TypeSpec``, and a transform chain.
"""

from __future__ import annotations

import ipaddress
import logging
import re
from enum import IntFlag, auto

from .ir import BytesTerm, FloatTerm, NumberTerm, RangeTerm, SearchTerm, TextTerm
from .model import SearchCandidate, SearchMeaning
from .temporal import (
    FORMAT_NAMES,
    TIMESTAMP_FORMATS,
    TemporalFormatError,
    TimestampFormat,
    build_timestamp_terms,
)

logger = logging.getLogger("ida-search")


# ---------------------------------------------------------------------------
# Pattern categories (metadata on type specs, used by the UI)
# ---------------------------------------------------------------------------


class PatternCategory(IntFlag):
    text = auto()
    hex = auto()
    guid = auto()
    network = auto()
    timestamp = auto()
    signed = auto()
    unsigned = auto()
    float = auto()
    symbol = auto()
    magic = auto()


# ---------------------------------------------------------------------------
# TypeSpec base
# ---------------------------------------------------------------------------

_registry: list[type[TypeSpec]] = []


class TypeSpec:
    """Base class for all input-type parsers.

    Subclasses are auto-collected into ``_registry`` on definition.
    """

    name: str
    aliases: list[str | None]
    description: str
    category: PatternCategory = PatternCategory(0)
    rank: int = 0

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _registry.append(cls)

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        """Parse *value* into one or more typed search candidates.

        Must be overridden by every concrete subclass.
        """
        raise NotImplementedError

    @classmethod
    def type_id(cls) -> str:
        """Return the stable identifier used in structured search metadata."""
        return next(alias for alias in cls.aliases if alias is not None and alias != "")

    @classmethod
    def candidate(
        cls,
        term: SearchTerm,
        *,
        variant: str | None = None,
        representation: str | None = None,
    ) -> SearchCandidate:
        return SearchCandidate(
            term=term,
            meaning=SearchMeaning(
                type_id=cls.type_id(),
                type_name=cls.name,
                variant=variant,
                representation=representation,
            ),
        )


# ---------------------------------------------------------------------------
# Text parsers
# ---------------------------------------------------------------------------


class TextSpec(TypeSpec):
    """Searches for a string using all IDB encodings."""

    aliases = ["t"]
    name = "Text"
    description = "searches for a string using all IDB encodings."
    category = PatternCategory.text
    rank = 1

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        return [cls.candidate(TextTerm(text=value, encoding=None))]


class ASCIISpec(TypeSpec):
    """Searches for an ASCII+ANSI string."""

    aliases = ["a"]
    name = "ASCII String"
    description = "searches for an ASCII+ANSI string."
    category = PatternCategory.text
    rank = 2

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        return [cls.candidate(TextTerm(text=value, encoding="ascii+latin1"))]


class UnicodeSpec(TypeSpec):
    """Searches for a Unicode string."""

    aliases = ["u"]
    name = "Unicode String"
    description = "searches for a Unicode string."
    category = PatternCategory.text
    rank = 3

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        return [cls.candidate(TextTerm(text=value, encoding="unicode"))]


class EBCDICSpec(TypeSpec):
    """Searches for an EBCDIC string."""

    aliases = ["e"]
    name = "EBCDIC String"
    description = "searches for an EBCDIC string."
    category = PatternCategory.text
    rank = 5

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        return [cls.candidate(TextTerm(text=value, encoding="cp500"))]


# ---------------------------------------------------------------------------
# Hex / masked byte parsers
# ---------------------------------------------------------------------------


class HexBytesSpec(TypeSpec):
    r"""Searches for a set of hex bytes.

    Hex bytes can be entered without spaces.  Separators like commas,
    semicolons, curly braces, and ``0x`` prefixes are stripped.
    Use ``?`` or ``.`` for wildcard nibbles (``??``/``..`` for a full byte).

    Examples::

        453f,h          -> BytesTerm(b'\x45\x3f')
        45 4? 3f,h      -> BytesTerm(b'\x45\x40\x3f', mask=b'\xff\xf0\xff')
        0x41 0x42,h     -> BytesTerm(b'\x41\x42')
    """

    aliases = ["h"]
    name = "Hex Bytes"
    description = (
        "Searches for hex bytes. Use ? or . for wildcard nibbles. "
        "Bytes can be entered without spaces."
    )
    category = PatternCategory.hex
    rank = 1

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        value = value.lower()
        for ch in ";{}":
            value = value.replace(ch, " ")
        value = value.replace(",", " ")
        value = value.replace("0x", "")
        value = "".join(value.split()).replace(".", "?")
        if len(value) % 2:
            raise ValueError("Hex byte pattern must contain complete byte pairs")

        data = bytearray()
        mask = bytearray()
        for offset in range(0, len(value), 2):
            pair = value[offset : offset + 2]
            data_byte = 0
            mask_byte = 0
            for nibble_index, char in enumerate(pair):
                shift = 4 if nibble_index == 0 else 0
                if char == "?":
                    continue
                try:
                    nibble = int(char, 16)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid hex pattern character: {char!r}"
                    ) from exc
                data_byte |= nibble << shift
                mask_byte |= 0xF << shift
            data.append(data_byte)
            mask.append(mask_byte)

        if all(mask_byte == 0xFF for mask_byte in mask):
            return [cls.candidate(BytesTerm(data=bytes(data)))]

        strict = any(mask_byte not in (0, 0xFF) for mask_byte in mask)
        return [
            cls.candidate(
                BytesTerm(
                    data=bytes(data),
                    mask=bytes(mask),
                    strict_mask=strict,
                )
            )
        ]


_GUID_TEXT = (
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
    r"[0-9a-f]{4}-[0-9a-f]{12}"
)
_GUID_CANONICAL = re.compile(rf"^(?:{_GUID_TEXT}|\{{{_GUID_TEXT}\}})$")


def _split_guid(value: str, *, require_canonical: bool) -> tuple[bytes, bytes]:
    """Return the RFC 4122 and Windows mixed-endian forms of a GUID."""
    normalized = value.strip().lower()
    for prefix in ("urn:uuid:", "guid:"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    normalized = normalized.strip()

    if require_canonical and not _GUID_CANONICAL.fullmatch(normalized):
        raise ValueError(f"Not a canonical GUID: {value!r}")

    for separator in "{}()[]-":
        normalized = normalized.replace(separator, "")
    normalized = normalized.replace("0x", "").strip()
    if len(normalized) != 32 or any(
        char not in "0123456789abcdef" for char in normalized
    ):
        raise ValueError(f"Invalid GUID: {value!r}")

    raw = bytes.fromhex(normalized)
    windows = raw[0:4][::-1] + raw[4:6][::-1] + raw[6:8][::-1] + raw[8:16]
    return raw, windows


class GuidSpec(TypeSpec):
    """Searches for complete GUIDs in RFC 4122 and Windows layouts."""

    aliases = ["guid", "g"]
    name = "GUID"
    description = (
        "searches for a 128-bit GUID/UUID in Windows mixed-endian and "
        "RFC 4122 big-endian layouts."
    )
    category = PatternCategory.guid
    rank = 1

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        raw, windows = _split_guid(value, require_canonical=True)
        candidates = [
            cls.candidate(
                BytesTerm(data=windows),
                variant="full",
                representation="Windows layout",
            )
        ]
        if raw != windows:
            candidates.append(
                cls.candidate(
                    BytesTerm(data=raw),
                    variant="full",
                    representation="RFC 4122",
                )
            )
        return candidates


class GuidExSpec(TypeSpec):
    """Searches for complete GUIDs and independently stored GUID fields."""

    aliases = ["guidex", "gx"]
    name = "GUID (parts)"
    description = (
        "searches for a GUID plus its first dword and trailing 8-byte "
        "array (not used by Magic)."
    )
    category = PatternCategory.guid
    rank = 5

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        raw, windows = _split_guid(value, require_canonical=False)
        candidates = [
            cls.candidate(
                BytesTerm(data=windows),
                variant="full",
                representation="Windows layout",
            )
        ]
        if raw != windows:
            candidates.append(
                cls.candidate(
                    BytesTerm(data=raw),
                    variant="full",
                    representation="RFC 4122",
                )
            )
        candidates.extend(
            (
                cls.candidate(
                    BytesTerm(data=windows[0:4]),
                    variant="Data1",
                    representation="little-endian",
                ),
                cls.candidate(
                    BytesTerm(data=raw[0:4]),
                    variant="Data1",
                    representation="big-endian",
                ),
                cls.candidate(
                    BytesTerm(data=raw[8:16]),
                    variant="Data4 — last 8 bytes",
                ),
            )
        )
        return candidates


# ---------------------------------------------------------------------------
# Network indicator parsers
# ---------------------------------------------------------------------------


class IPv4Spec(TypeSpec):
    """Searches for a packed IPv4 address in network byte order."""

    aliases = ["ipv4", "ip4"]
    name = "IPv4"
    description = "searches for a packed canonical IPv4 address."
    category = PatternCategory.network
    rank = 1

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        normalized = value.strip()
        try:
            address = ipaddress.IPv4Address(normalized)
        except ipaddress.AddressValueError as exc:
            raise ValueError(f"Invalid canonical IPv4 address: {value!r}") from exc
        return [cls.candidate(BytesTerm(data=address.packed))]


class IPv6Spec(TypeSpec):
    """Searches for a packed IPv6 address in network byte order."""

    aliases = ["ipv6", "ip6"]
    name = "IPv6"
    description = "searches for a packed IPv6 address."
    category = PatternCategory.network
    rank = 1

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        normalized = value.strip()
        if "%" in normalized:
            raise ValueError(f"IPv6 scope IDs are not searchable: {value!r}")
        try:
            address = ipaddress.IPv6Address(normalized)
        except ipaddress.AddressValueError as exc:
            raise ValueError(f"Invalid IPv6 address: {value!r}") from exc
        return [cls.candidate(BytesTerm(data=address.packed))]


_MAC_SEPARATED = re.compile(
    r"^(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}$"
    r"|^(?:[0-9a-fA-F]{2}-){5}[0-9a-fA-F]{2}$"
)
_MAC_DOTTED = re.compile(r"^[0-9a-fA-F]{4}\.[0-9a-fA-F]{4}\.[0-9a-fA-F]{4}$")


class MacSpec(TypeSpec):
    """Searches for a six-byte EUI-48 MAC address."""

    aliases = ["mac"]
    name = "MAC"
    description = "searches for an EUI-48 MAC address."
    category = PatternCategory.network
    rank = 1

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        normalized = value.strip()
        if _MAC_SEPARATED.fullmatch(normalized):
            compact = normalized.replace(":", "").replace("-", "")
        elif _MAC_DOTTED.fullmatch(normalized):
            compact = normalized.replace(".", "")
        else:
            raise ValueError(f"Invalid EUI-48 MAC address: {value!r}")
        return [cls.candidate(BytesTerm(data=bytes.fromhex(compact)))]


# ---------------------------------------------------------------------------
# Timestamp parsers
# ---------------------------------------------------------------------------


def _timestamp_candidates(value: str, format_id: str) -> list[SearchCandidate]:
    return [
        SearchCandidate(
            term=result.term,
            meaning=SearchMeaning(
                type_id=format_id,
                type_name=FORMAT_NAMES[format_id],
                variant=result.interpretation,
            ),
        )
        for result in build_timestamp_terms(value, format_id)
    ]


class TimestampSpec(TypeSpec):
    """Searches one ISO-8601 value in all supported timestamp formats."""

    aliases = ["timestamp", "ts"]
    name = "Timestamp"
    description = "searches common binary timestamp representations."
    category = PatternCategory.timestamp
    rank = 1

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        candidates: list[SearchCandidate] = []
        for fmt in TIMESTAMP_FORMATS:
            try:
                candidates.extend(_timestamp_candidates(value, fmt.id))
            except TemporalFormatError:
                continue
        if not candidates:
            raise ValueError(f"No timestamp format can represent {value!r}")
        return candidates


def _make_timestamp_spec(fmt: TimestampFormat) -> type[TypeSpec]:
    """One single-format ``TypeSpec`` per entry in ``TIMESTAMP_FORMATS``."""

    def parse(cls, value: str) -> list[SearchCandidate]:
        try:
            return _timestamp_candidates(value, fmt.id)
        except TemporalFormatError as exc:
            raise ValueError(str(exc)) from exc

    return type(
        fmt.spec_name,
        (TypeSpec,),
        {
            "aliases": list(fmt.aliases),
            "name": fmt.name,
            "description": f"searches {fmt.name}.",
            "category": PatternCategory.timestamp,
            "rank": 5,
            "parse": classmethod(parse),
        },
    )


_TIMESTAMP_SPECS: dict[str, type[TypeSpec]] = {
    fmt.id: _make_timestamp_spec(fmt) for fmt in TIMESTAMP_FORMATS
}

Unix32Spec = _TIMESTAMP_SPECS["unix32"]
Unix64Spec = _TIMESTAMP_SPECS["unix64"]
UnixMillisecondsSpec = _TIMESTAMP_SPECS["unixms"]
FileTimeSpec = _TIMESTAMP_SPECS["filetime"]
DosDateSpec = _TIMESTAMP_SPECS["dosdate"]
DotNetTicksSpec = _TIMESTAMP_SPECS["dotticks"]
WebKitTimeSpec = _TIMESTAMP_SPECS["webkit"]
OleDateSpec = _TIMESTAMP_SPECS["oledate"]


class MaskedBytesSpec(TypeSpec):
    r"""Searches for bytes with per-bit masks.

    Every byte must be separated by a space. Use ``?`` or ``.`` in place of
    a digit to mask that position. Supports ``0b`` (binary), ``0o``
    (octal), and plain hex.  Alternatively, use ``byte/mask`` pairs.

    Grammar::

        value = byte (SP byte)*
        byte  = [prefix] digits | digits "/" digits
        prefix = "0b" | "0o"

    Examples::

        0b1?00001       -> matches 'A' or 'a'
        0x41/0x20       -> same (explicit mask)
    """

    aliases = ["m"]
    name = "Masked Bytes"
    description = (
        "Searches for bytes with per-bit masks. Use ? or . for masked digits. "
        "Every byte must be separated by a space."
    )
    category = PatternCategory.hex
    rank = 2

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        value = value.replace(".", "?").replace(",", " ")
        while "  " in value:
            value = value.replace("  ", " ")
        value = value.strip()
        parts = value.split(" ")

        in_bytes: list[int] = []
        mask: list[int] = []

        def to_byte(part: str) -> int:
            if part.startswith("0o"):
                return int(part[2:], 8)
            if part.startswith("0b"):
                return int(part[2:], 2)
            return int(part, 16)

        def _maskit(part: str, lo: str, hi: str) -> str:
            return "".join(hi if c == "?" else lo for c in part)

        def to_mask2(part: str, lo: str, hi: str) -> int:
            if part.startswith("0o"):
                return int(_maskit(part[2:], lo, hi), 8)
            if part.startswith("0b"):
                return int(_maskit(part[2:], lo, hi), 2)
            return int(_maskit(part, lo, hi), 16)

        def to_mask(part: str, lo: str, hi: str) -> int:
            return ~to_mask2(part, lo, hi) & 0xFF

        for p in parts:
            if "/" in p:
                byte_val, mask_val = p.split("/", 1)
                in_bytes.append(to_byte(byte_val.replace("?", "0")))
                mask.append(~to_byte(mask_val) & 0xFF)
            elif p.startswith("0o"):
                in_bytes.append(to_byte(p.replace("?", "0")))
                mask.append(to_mask(p, "0", "7"))
            elif p.startswith("0b"):
                in_bytes.append(to_byte(p.replace("?", "0")))
                mask.append(to_mask(p, "0", "1"))
            else:
                in_bytes.append(to_byte(p.replace("?", "0")))
                mask.append(to_mask(p, "0", "F"))

        if all(m == 0xFF for m in mask):
            return [cls.candidate(BytesTerm(data=bytes(in_bytes)))]

        strict = any(m != 0 and m != 0xFF for m in mask)
        return [
            cls.candidate(
                BytesTerm(
                    data=bytes(in_bytes),
                    mask=bytes(mask),
                    strict_mask=strict,
                )
            )
        ]


# ---------------------------------------------------------------------------
# Integer parsers  (generated via a factory to avoid 20 near-identical classes)
# ---------------------------------------------------------------------------


def _make_int_spec(
    name: str,
    aliases: list[str],
    description: str,
    width: int,
    signed: bool,
    category: PatternCategory,
    rank: int,
) -> type[TypeSpec]:
    """Dynamically create a TypeSpec subclass for an integer type."""

    cls_dict = {
        "name": name,
        "aliases": aliases,
        "description": description,
        "category": category,
        "rank": rank,
    }

    def parse(cls_, value: str) -> list[SearchCandidate]:
        n = int(value, 0)
        return [cls_.candidate(NumberTerm(value=n, width=width, signed=signed))]

    cls_dict["parse"] = classmethod(parse)
    return type(name.replace(" ", ""), (TypeSpec,), cls_dict)


SignedByteSpec = _make_int_spec(
    "Signed Byte",
    ["i8"],
    "searches for a signed byte.",
    1,
    True,
    PatternCategory.signed,
    1,
)
UnsignedByteSpec = _make_int_spec(
    "Unsigned Byte",
    ["u8", "db"],
    "searches for an unsigned byte.",
    1,
    False,
    PatternCategory.unsigned,
    1,
)
SignedShortSpec = _make_int_spec(
    "Signed Short",
    ["i16"],
    "searches for a signed short.",
    2,
    True,
    PatternCategory.signed,
    2,
)
UnsignedShortSpec = _make_int_spec(
    "Unsigned Short",
    ["u16", "dw"],
    "searches for an unsigned short.",
    2,
    False,
    PatternCategory.unsigned,
    2,
)
SignedIntSpec = _make_int_spec(
    "Signed Int",
    ["i32"],
    "searches for a signed dword.",
    4,
    True,
    PatternCategory.signed,
    3,
)
UnsignedIntSpec = _make_int_spec(
    "Unsigned Int",
    ["u32", "dd"],
    "searches for an unsigned dword.",
    4,
    False,
    PatternCategory.unsigned,
    3,
)
SignedQuadSpec = _make_int_spec(
    "Signed Quad",
    ["i64"],
    "searches for a signed quad word.",
    8,
    True,
    PatternCategory.signed,
    4,
)
UnsignedQuadSpec = _make_int_spec(
    "Unsigned Quad",
    ["u64", "dq"],
    "searches for an unsigned quad word.",
    8,
    False,
    PatternCategory.unsigned,
    4,
)


class AddressSpec(TypeSpec):
    """Searches for a hexadecimal address value."""

    aliases = ["addr", "ea", "address"]
    name = "Address"
    description = "searches for a hexadecimal address value."
    category = PatternCategory.unsigned
    rank = 4

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        normalized = value.strip().lower().replace("_", "")
        sign = -1 if normalized.startswith("-") else 1
        magnitude = normalized.lstrip("+-")
        magnitude = magnitude.removeprefix("0x")
        if not magnitude:
            raise ValueError("Address value is empty")

        n = sign * int(magnitude, 16)
        width = max(1, (len(magnitude) + 1) // 2)
        return [cls.candidate(NumberTerm(value=n, width=width, signed=(sign < 0)))]


SignedOctaSpec = _make_int_spec(
    "Signed Octa",
    ["i128"],
    "searches for a signed octaword.",
    16,
    True,
    PatternCategory.signed,
    5,
)
UnsignedOctaSpec = _make_int_spec(
    "Unsigned Octa",
    ["u128", "xmm"],
    "searches for an unsigned octaword.",
    16,
    False,
    PatternCategory.unsigned,
    5,
)
SignedHexadecaSpec = _make_int_spec(
    "Signed ymm word",
    ["i256"],
    "searches for a signed ymm word.",
    32,
    True,
    PatternCategory.signed,
    6,
)
UnsignedHexadecaSpec = _make_int_spec(
    "Unsigned ymm word",
    ["u256", "ymm"],
    "searches for an unsigned ymm word.",
    32,
    False,
    PatternCategory.unsigned,
    6,
)
SignedTetraSpec = _make_int_spec(
    "Signed zmm word",
    ["i512"],
    "searches for a signed zmm word.",
    64,
    True,
    PatternCategory.signed,
    7,
)
UnsignedTetraSpec = _make_int_spec(
    "Unsigned zmm word",
    ["u512", "zmm"],
    "searches for an unsigned zmm word.",
    64,
    False,
    PatternCategory.unsigned,
    7,
)


# ---------------------------------------------------------------------------
# Range parser
# ---------------------------------------------------------------------------


class RangeSpec(TypeSpec):
    """Searches for any integer in a [low..high] range (inclusive)."""

    aliases = ["range", "r"]
    name = "Range"
    description = "searches for any integer in [low..high] (inclusive)."
    category = PatternCategory.unsigned
    rank = 3

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        if ".." not in value:
            raise ValueError("Range requires 'low..high' syntax")
        low_s, high_s = value.split("..", 1)
        low = int(low_s.strip(), 0)
        high = int(high_s.strip(), 0)
        if low > high:
            raise ValueError(f"Range low ({low}) must be <= high ({high})")
        return [cls.candidate(RangeTerm(low=low, high=high))]


# ---------------------------------------------------------------------------
# Float parsers
# ---------------------------------------------------------------------------


class FloatSpec(TypeSpec):
    """Searches for a 32-bit float."""

    aliases = ["f", "f32", "float"]
    name = "Float"
    description = "searches for a float."
    category = PatternCategory.float
    rank = 1

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        return [cls.candidate(FloatTerm(value=float(value), width=4))]


class DoubleSpec(TypeSpec):
    """Searches for a 64-bit double."""

    aliases = ["lf", "f64", "double"]
    name = "Double"
    description = "searches for a double."
    category = PatternCategory.float
    rank = 2

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        return [cls.candidate(FloatTerm(value=float(value), width=8))]


# ---------------------------------------------------------------------------
# IDC symbol parser
# ---------------------------------------------------------------------------

_IDC_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _evaluate_idc(name: str) -> int:
    """Resolve *name* through the IDC expression evaluator.

    ``idc.eval_idc`` is this same call, but it refuses anything that comes
    back as a 64-bit value -- which on a 32-bit database is every constant
    above ``0x7FFFFFFF``, NTSTATUS codes included.
    """
    import ida_expr
    import idaapi

    value = ida_expr.idc_value_t()
    error = ida_expr.eval_idc_expr(value, idaapi.BADADDR, name)
    if error:
        raise ValueError(f"IDC: {error}")
    if value.vtype not in (ida_expr.VT_LONG, ida_expr.VT_INT64):
        raise ValueError(f"{name!r} does not resolve to an integer")
    return int(value.num)


def _idc_value_width(value: int) -> int:
    """The storage width an IDC constant is most likely to occupy.

    Constants and NTSTATUS-style codes fit in a dword, addresses and other
    wide symbols need a quadword.  Negative values are address-like, so they
    take the database's address width.
    """
    if value < 0:
        import idaapi

        return 8 if idaapi.inf_is_64bit() else 4
    return 4 if value.bit_length() <= 32 else 8


class IdcSpec(TypeSpec):
    """Resolves a single IDC constant or symbol to its value.

    IDC evaluates arbitrary expressions, including function calls with side
    effects, so this parser only accepts a bare identifier.  Anything IDC
    does not know -- or that evaluates to something other than an integer --
    reports "not my type" and lets the other parsers try.

    Examples::

        EXCEPTION_PRIV_INSTRUCTION,idc  -> 0xC0000096 as a dword
        another_exception_handler,idc  -> the address the name denotes
    """

    aliases = ["idc"]
    name = "IDC Symbol"
    description = (
        "resolves a single IDC constant or symbol, for example "
        "EXCEPTION_PRIV_INSTRUCTION. Address-valued symbols search as "
        "quadwords, constants as dwords."
    )
    category = PatternCategory.symbol
    rank = 4

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        name = value.strip()
        if not _IDC_IDENTIFIER.match(name):
            raise ValueError(f"Not an IDC identifier: {value!r}")

        try:
            resolved = _evaluate_idc(name)
        except ImportError as exc:
            raise ValueError("IDC is only available inside IDA") from exc

        # IDC reports ``BADADDR`` and other negative results as -1; the value
        # stored in the database is its unsigned two's complement.
        width = _idc_value_width(resolved)
        if resolved < 0:
            resolved &= (1 << (width * 8)) - 1

        return [
            cls.candidate(
                NumberTerm(value=resolved, width=width, signed=False),
                variant=name,
            )
        ]


# ---------------------------------------------------------------------------
# Magic (auto-detect)
# ---------------------------------------------------------------------------


class MagicSpec(TypeSpec):
    """Tries every parser with rank < 5 and returns all successful results."""

    aliases = ["magic", "", None]
    name = "Magic"
    description = "Searches for any type with rank < 5."
    category = PatternCategory.magic
    rank = 10000

    @classmethod
    def parse(cls, value: str) -> list[SearchCandidate]:
        candidates: list[SearchCandidate] = []
        for spec in Types:
            if spec is cls or spec.rank >= 5:
                continue
            try:
                candidates.extend(spec.parse(value))
            except ValueError:
                # "this input is not my type" -- the intended control flow.
                continue
            except Exception:
                logger.exception("%s failed to parse %r", spec.__name__, value)
        return candidates


# ---------------------------------------------------------------------------
# Registry and routing
# ---------------------------------------------------------------------------

Types: list[type[TypeSpec]] = sorted(
    _registry, key=lambda x: (x.category, x.rank, x.name)
)

AliasToType: dict[str | None, type[TypeSpec]] = {
    alias: t for t in Types for alias in t.aliases
}
