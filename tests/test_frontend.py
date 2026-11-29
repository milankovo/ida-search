"""Tests for the frontend parsers -- user text to IR terms.

Each ``TypeSpec`` owns one way of reading a query string.  These tests
pin down what each spec accepts, what it rejects, and which IR term it
produces, including the overflow behaviour that keeps a nonsense query
from reaching a backend.
"""

from __future__ import annotations

import pytest

from idasearch.ir import (
    NumberTerm,
    TextTerm,
    BytesTerm,
    FloatTerm,
    RangeTerm,
)
from idasearch.model import SearchCandidate
from idasearch.frontend import (
    Types,
    AliasToType,
    HexBytesSpec,
    MaskedBytesSpec,
    TextSpec,
    ASCIISpec,
    UnicodeSpec,
    EBCDICSpec,
    FloatSpec,
    DoubleSpec,
    MagicSpec,
    GuidSpec,
    GuidExSpec,
    SignedIntSpec,
    UnsignedIntSpec,
    AddressSpec,
    SignedByteSpec,
    UnsignedByteSpec,
    SignedShortSpec,
    UnsignedShortSpec,
    SignedQuadSpec,
    UnsignedQuadSpec,
    RangeSpec,
    IdcSpec,
)
from idasearch.backend import ByteSearchBackend, Endian
from idasearch.parse import PatternLocator

from helpers import candidate_for, only_term


class TestHexBytesSpec:
    def test_plain_hex(self):
        term = only_term(HexBytesSpec.parse("453f"))
        assert isinstance(term, BytesTerm)
        assert term.data == b"\x45\x3f"
        assert term.mask is None

    def test_hex_with_spaces(self):
        term = only_term(HexBytesSpec.parse("45 3f de ad"))
        assert term.data == b"\x45\x3f\xde\xad"

    def test_wildcard(self):
        term = only_term(HexBytesSpec.parse("45 ?? 3f"))
        assert term.data == b"\x45\x00\x3f"
        assert term.mask == b"\xff\x00\xff"

    def test_0x_prefix(self):
        term = only_term(HexBytesSpec.parse("0x41 0x42"))
        assert term.data == b"\x41\x42"

    def test_semicolons_and_braces(self):
        term = only_term(HexBytesSpec.parse("{41;42}"))
        assert term.data == b"\x41\x42"

    @pytest.mark.parametrize(
        ("pattern", "data", "mask"),
        [
            ("4?", b"\x40", b"\xf0"),
            ("?F", b"\x0f", b"\x0f"),
            ("4.", b"\x40", b"\xf0"),
            (".F", b"\x0f", b"\x0f"),
            ("..", b"\x00", b"\x00"),
        ],
    )
    def test_nibble_wildcards(self, pattern, data, mask):
        [candidate] = HexBytesSpec.parse(pattern)
        assert isinstance(candidate, SearchCandidate)
        assert candidate.term == BytesTerm(
            data=data,
            mask=mask,
            strict_mask=mask not in (b"\x00", b"\xff"),
        )

    def test_mixed_nibble_and_byte_wildcards(self):
        [candidate] = HexBytesSpec.parse("45 4? ?? ?f")
        assert candidate.term == BytesTerm(
            data=b"\x45\x40\x00\x0f",
            mask=b"\xff\xf0\x00\x0f",
            strict_mask=True,
        )


class TestGuidSpec:
    guid = "6B29FC40-CA47-1067-B31D-00DD010662DA"
    raw = bytes.fromhex("6B 29 FC 40 CA 47 10 67 B3 1D 00 DD 01 06 62 DA")
    windows = bytes.fromhex("40 FC 29 6B 47 CA 67 10 B3 1D 00 DD 01 06 62 DA")

    def test_braced_guid_emits_both_layouts(self):
        candidates = GuidSpec.parse(f"{{{self.guid}}}")
        assert {candidate.term.data for candidate in candidates} == {
            self.raw,
            self.windows,
        }

    def test_bare_dashed_guid_is_accepted(self):
        candidates = GuidSpec.parse(self.guid)
        assert {candidate.term.data for candidate in candidates} == {
            self.raw,
            self.windows,
        }

    def test_urn_uuid_prefix_is_accepted_case_insensitively(self):
        candidates = GuidSpec.parse(f"URN:UUID:{self.guid}")
        assert {candidate.term.data for candidate in candidates} == {
            self.raw,
            self.windows,
        }

    def test_dashless_guid_is_rejected(self):
        with pytest.raises(ValueError, match="canonical GUID"):
            GuidSpec.parse(self.guid.replace("-", ""))

    @pytest.mark.parametrize(
        "value",
        [
            "6B29FC40-CA47-1067-B31D-00DD010662D",
            "6B29FC40-CA47-1067-B31D-00DD010662DZ",
            "{6B29FC40-CA47-1067-B31D-00DD010662DA",
            "6B29FC40-CA47-1067-B31D-00DD010662DA}",
        ],
    )
    def test_invalid_guid_is_rejected(self, value):
        with pytest.raises(ValueError):
            GuidSpec.parse(value)


class TestGuidExSpec:
    guid = "6B29FC40-CA47-1067-B31D-00DD010662DA"
    raw = bytes.fromhex("6B 29 FC 40 CA 47 10 67 B3 1D 00 DD 01 06 62 DA")
    windows = bytes.fromhex("40 FC 29 6B 47 CA 67 10 B3 1D 00 DD 01 06 62 DA")

    def test_emits_full_and_partial_patterns(self):
        candidates = GuidExSpec.parse(self.guid)
        assert {candidate.term.data for candidate in candidates} == {
            self.raw,
            self.windows,
            self.raw[:4],
            self.windows[:4],
            self.raw[8:16],
        }

    def test_accepts_dashless_guid(self):
        candidates = GuidExSpec.parse(self.guid.replace("-", ""))
        assert {candidate.term.data for candidate in candidates} == {
            self.raw,
            self.windows,
            self.raw[:4],
            self.windows[:4],
            self.raw[8:16],
        }

    def test_is_excluded_from_magic(self):
        assert GuidExSpec.rank >= 5
        candidates = MagicSpec.parse(self.guid.replace("-", ""))
        assert not any(
            isinstance(candidate.term, BytesTerm) and len(candidate.term.data) in {4, 8}
            for candidate in candidates
        )


class TestMaskedBytesSpec:
    def test_binary_mask(self):
        term = only_term(MaskedBytesSpec.parse("0b1?000001"))
        assert isinstance(term, BytesTerm)
        assert term.data in (b"\x81", b"\xc1")
        assert term.mask is not None
        assert term.strict_mask is True

    def test_explicit_byte_mask_pair(self):
        term = only_term(MaskedBytesSpec.parse("41/DF"))
        assert isinstance(term, BytesTerm)
        assert term.mask is not None

    def test_all_exact_no_mask(self):
        term = only_term(MaskedBytesSpec.parse("41 42"))
        assert term.data == b"\x41\x42"
        assert term.mask is None

    def test_hex_question_mark(self):
        term = only_term(MaskedBytesSpec.parse("4?"))
        assert isinstance(term, BytesTerm)
        assert term.mask is not None

    @pytest.mark.parametrize(
        ("dot_pattern", "question_pattern"),
        [
            ("4.", "4?"),
            ("0b1.000001", "0b1?000001"),
            ("0o1.1", "0o1?1"),
        ],
    )
    def test_dot_is_question_mark_alias(self, dot_pattern, question_pattern):
        [dot_candidate] = MaskedBytesSpec.parse(dot_pattern)
        [question_candidate] = MaskedBytesSpec.parse(question_pattern)
        assert isinstance(dot_candidate, SearchCandidate)
        assert dot_candidate.term == question_candidate.term


class TestFrontendCandidates:
    def test_parser_returns_candidate_with_origin(self):
        [candidate] = TextSpec.parse("hello")
        assert candidate.term == TextTerm(text="hello", encoding=None)
        assert candidate.meaning.type_id == "t"
        assert candidate.meaning.type_name == "Text"

    def test_magic_preserves_originating_meanings(self):
        candidates = MagicSpec.parse("42")
        assert all(isinstance(candidate, SearchCandidate) for candidate in candidates)
        assert any(candidate.meaning.type_id == "i8" for candidate in candidates)
        assert any(candidate.meaning.type_id == "t" for candidate in candidates)

    def test_guidex_variants_are_precise(self):
        candidates = GuidExSpec.parse("6B29FC40-CA47-1067-B31D-00DD010662DA")
        assert [candidate.meaning.variant for candidate in candidates] == [
            "full",
            "full",
            "Data1",
            "Data1",
            "Data4 — last 8 bytes",
        ]
        assert [candidate.meaning.representation for candidate in candidates] == [
            "Windows layout",
            "RFC 4122",
            "little-endian",
            "big-endian",
            None,
        ]


class TestIntegerSpecs:
    def test_signed_int_hex(self):
        term = only_term(SignedIntSpec.parse("0x100"))
        assert isinstance(term, NumberTerm)
        assert term.value == 256
        assert term.width == 4
        assert term.signed is True

    def test_unsigned_int_decimal(self):
        term = only_term(UnsignedIntSpec.parse("42"))
        assert term.value == 42
        assert term.width == 4
        assert term.signed is False

    def test_signed_byte_negative(self):
        term = only_term(SignedByteSpec.parse("-1"))
        assert term.value == -1
        assert term.width == 1
        assert term.signed is True

    def test_unsigned_byte(self):
        term = only_term(UnsignedByteSpec.parse("0xFF"))
        assert term.value == 255
        assert term.width == 1

    def test_signed_short(self):
        term = only_term(SignedShortSpec.parse("0o777"))
        assert term.value == 0o777
        assert term.width == 2

    def test_unsigned_short(self):
        term = only_term(UnsignedShortSpec.parse("0b1010"))
        assert term.value == 0b1010
        assert term.width == 2

    def test_quad(self):
        term = only_term(SignedQuadSpec.parse("0x1000000000"))
        assert term.value == 0x1000000000
        assert term.width == 8

    def test_unsigned_quad(self):
        term = only_term(UnsignedQuadSpec.parse("123456789"))
        assert term.value == 123456789
        assert term.width == 8

    def test_address_hex_without_prefix(self):
        term = only_term(AddressSpec.parse("401000"))
        assert term.value == 0x401000
        assert term.width == 3
        assert term.signed is False

    def test_address_hex_with_prefix(self):
        term = only_term(AddressSpec.parse("0x401000"))
        assert term.value == 0x401000
        assert term.width == 3


class TestTextSpecs:
    def test_text_spec(self):
        term = only_term(TextSpec.parse("hello"))
        assert isinstance(term, TextTerm)
        assert term.text == "hello"
        assert term.encoding is None

    def test_ascii_spec(self):
        term = only_term(ASCIISpec.parse("abc"))
        assert term.encoding == "ascii+latin1"

    def test_unicode_spec(self):
        term = only_term(UnicodeSpec.parse("test"))
        assert term.encoding == "unicode"

    def test_ebcdic_spec(self):
        term = only_term(EBCDICSpec.parse("data"))
        assert term.encoding == "cp500"


class TestFloatSpecs:
    def test_float_spec(self):
        term = only_term(FloatSpec.parse("2.5"))
        assert isinstance(term, FloatTerm)
        assert term.value == 2.5
        assert term.width == 4

    def test_double_spec(self):
        term = only_term(DoubleSpec.parse("3.14"))
        assert term.value == pytest.approx(3.14)
        assert term.width == 8


class TestRangeSpec:
    def test_decimal_range(self):
        term = only_term(RangeSpec.parse("915..919"))
        assert isinstance(term, RangeTerm)
        assert term.low == 915
        assert term.high == 919

    def test_hex_range(self):
        term = only_term(RangeSpec.parse("0x100..0x200"))
        assert isinstance(term, RangeTerm)
        assert term.low == 0x100
        assert term.high == 0x200

    def test_mixed_bases(self):
        term = only_term(RangeSpec.parse("0o10..0xFF"))
        assert term.low == 8
        assert term.high == 255

    def test_single_value_range(self):
        term = only_term(RangeSpec.parse("42..42"))
        assert term.low == 42
        assert term.high == 42

    def test_missing_dots_raises(self):
        with pytest.raises(ValueError, match="low..high"):
            RangeSpec.parse("100")

    def test_inverted_range_raises(self):
        with pytest.raises(ValueError, match="must be <="):
            RangeSpec.parse("200..100")

    def test_split_pipeline_range(self):
        value, spec, _ = PatternLocator._split_pipeline("915..919,range")
        assert value == "915..919"
        assert spec is RangeSpec

    def test_split_pipeline_r(self):
        value, spec, _ = PatternLocator._split_pipeline("0x100..0x200,r")
        assert value == "0x100..0x200"
        assert spec is RangeSpec

    def test_alias_registered(self):
        assert AliasToType["range"] is RangeSpec
        assert AliasToType["r"] is RangeSpec


class TestIdcSpec:
    """The IDC evaluator turns constants and symbols into numbers."""

    def test_constant_resolves_as_dword(self, ida):
        ida.idc_values["EXCEPTION_PRIV_INSTRUCTION"] = 0xC0000096
        term = only_term(IdcSpec.parse("EXCEPTION_PRIV_INSTRUCTION"))
        assert isinstance(term, NumberTerm)
        assert term.value == 0xC0000096
        assert term.width == 4
        assert term.signed is False

    def test_address_resolves_as_quadword(self, ida):
        ida.idc_values["another_exception_handler"] = 0x1400600D8
        term = only_term(IdcSpec.parse("another_exception_handler"))
        assert term.value == 0x1400600D8
        assert term.width == 8

    def test_meaning_carries_the_symbol_name(self, ida):
        ida.idc_values["EXCEPTION_SINGLE_STEP"] = 0x80000004
        [candidate] = IdcSpec.parse("EXCEPTION_SINGLE_STEP")
        assert candidate.meaning.type_id == "idc"
        assert candidate.meaning.variant == "EXCEPTION_SINGLE_STEP"
        assert candidate.meaning.display().startswith(
            "IDC Symbol — EXCEPTION_SINGLE_STEP"
        )

    def test_undefined_symbol_is_not_my_type(self, ida):
        with pytest.raises(ValueError, match="pair"):
            IdcSpec.parse("pair")

    def test_non_identifier_is_rejected_before_evaluating(self, ida):
        with pytest.raises(ValueError, match="Not an IDC identifier"):
            IdcSpec.parse("patch_byte(0x401000, 0x90)")
        assert ida.idc_evaluations == []

    def test_magic_picks_up_idc_constants(self, ida):
        ida.idc_values["EXCEPTION_PRIV_INSTRUCTION"] = 0xC0000096
        candidates = MagicSpec.parse("EXCEPTION_PRIV_INSTRUCTION")
        values = {
            candidate.term.value
            for candidate in candidates
            if isinstance(candidate.term, NumberTerm)
        }
        assert 0xC0000096 in values

    def test_magic_ignores_undefined_names(self, ida):
        candidates = MagicSpec.parse("pair")
        assert not any(candidate.meaning.type_id == "idc" for candidate in candidates)

    def test_negative_value_wraps_to_its_stored_bytes(self, ida):
        ida.idc_values["BADADDR"] = -1
        term = only_term(IdcSpec.parse("BADADDR"))
        assert term.value == 0xFFFFFFFFFFFFFFFF
        assert term.width == 8

    def test_negative_value_takes_a_32_bit_address_width(self, ida):
        ida.is_64bit = False
        ida.idc_values["BADADDR"] = -1
        term = only_term(IdcSpec.parse("BADADDR"))
        assert term.value == 0xFFFFFFFF
        assert term.width == 4

    def test_string_result_is_not_my_type(self, ida):
        ida.idc_values["get_idb_path"] = "C:\\work\\sample.i64"
        with pytest.raises(ValueError, match="does not resolve to an integer"):
            IdcSpec.parse("get_idb_path")

    def test_alias_registered(self):
        assert AliasToType["idc"] is IdcSpec

    def test_explicit_suffix_produces_a_byte_pattern(self, ida):
        ida.idc_values["EXCEPTION_PRIV_INSTRUCTION"] = 0xC0000096
        loc = PatternLocator.from_string(
            "EXCEPTION_PRIV_INSTRUCTION,idc", endian="little"
        )
        patterns = loc.to_pattern()
        assert any(pattern.data == b"\x96\x00\x00\xc0" for pattern in patterns)


class TestMagicSpec:
    def test_returns_multiple_terms(self):
        candidates = MagicSpec.parse("42")
        assert len(candidates) > 1
        has_number = any(
            isinstance(candidate.term, NumberTerm) for candidate in candidates
        )
        assert has_number

    def test_text_input_doesnt_crash(self):
        candidates = MagicSpec.parse("hello world")
        assert isinstance(candidates, list)
        has_text = any(isinstance(candidate.term, TextTerm) for candidate in candidates)
        assert has_text

    def test_hex_like_input(self):
        candidates = MagicSpec.parse("DEADBEEF")
        assert len(candidates) >= 1

    def test_magic_detects_range_syntax(self):
        candidates = MagicSpec.parse("100..200")
        has_range = any(
            isinstance(candidate.term, RangeTerm) for candidate in candidates
        )
        assert has_range

    def test_magic_detects_bare_dashed_guid(self):
        raw = bytes.fromhex("6B 29 FC 40 CA 47 10 67 B3 1D 00 DD 01 06 62 DA")
        windows = bytes.fromhex("40 FC 29 6B 47 CA 67 10 B3 1D 00 DD 01 06 62 DA")
        candidates = MagicSpec.parse("6B29FC40-CA47-1067-B31D-00DD010662DA")
        byte_patterns = {
            candidate.term.data
            for candidate in candidates
            if isinstance(candidate.term, BytesTerm)
        }
        assert {raw, windows} <= byte_patterns


class TestOverflowSafety:
    """Values too large for the requested width must not crash."""

    backend = ByteSearchBackend()

    def test_value_too_big_for_1_byte(self):
        term = NumberTerm(value=1010010, width=1, signed=False)
        patterns = self.backend.emit(
            candidate_for(term), Endian.LITTLE, [], case_sensitive=True
        )
        assert patterns == []

    def test_value_too_big_for_2_bytes(self):
        term = NumberTerm(value=1010010, width=2, signed=True)
        patterns = self.backend.emit(
            candidate_for(term), Endian.LITTLE, [], case_sensitive=True
        )
        assert patterns == []

    def test_value_too_big_for_1_byte_big_endian(self):
        term = NumberTerm(value=0xFFFF, width=1, signed=False)
        patterns = self.backend.emit(
            candidate_for(term), Endian.BIG, [], case_sensitive=True
        )
        assert patterns == []

    def test_value_too_big_for_1_byte_both_endian(self):
        term = NumberTerm(value=0x1234, width=1, signed=False)
        patterns = self.backend.emit(
            candidate_for(term), Endian.BOTH, [], case_sensitive=True
        )
        assert patterns == []

    def test_negative_overflow_unsigned(self):
        term = NumberTerm(value=-1, width=1, signed=False)
        patterns = self.backend.emit(
            candidate_for(term), Endian.LITTLE, [], case_sensitive=True
        )
        assert patterns == []

    def test_value_fits_produces_pattern(self):
        term = NumberTerm(value=255, width=1, signed=False)
        patterns = self.backend.emit(
            candidate_for(term), Endian.LITTLE, [], case_sensitive=True
        )
        assert len(patterns) == 1
        assert patterns[0].data == b"\xff"

    def test_magic_large_value_no_crash(self):
        loc = PatternLocator.from_string("1010010", case_sensitive=True)
        patterns = loc.to_pattern()
        assert isinstance(patterns, list)
        fitting = [p for p in patterns if len(p.data) >= 4]
        assert len(fitting) >= 1

    def test_magic_very_large_value_no_crash(self):
        loc = PatternLocator.from_string("999999999999999999999", case_sensitive=True)
        patterns = loc.to_pattern()
        assert isinstance(patterns, list)


class TestTypeRegistry:
    """``AliasToType`` is what turns the suffix after the comma into a spec."""

    def test_types_is_not_empty(self):
        assert len(Types) > 5

    def test_alias_to_type_has_h(self):
        assert AliasToType["h"] is HexBytesSpec

    def test_alias_to_type_has_none(self):
        assert AliasToType[None] is MagicSpec

    def test_alias_to_type_has_i32(self):
        assert AliasToType["i32"] is SignedIntSpec

    def test_alias_to_type_has_addr(self):
        assert AliasToType["addr"] is AddressSpec


if __name__ == "__main__":
    pytest.main([__file__])
