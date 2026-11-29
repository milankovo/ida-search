"""Tests for ``PatternLocator`` -- the parse-to-backend orchestration.

The locator splits the query pipeline, runs the chosen ``TypeSpec``, and
hands each backend the subset of terms it can actually search for.  The
semantic backends' ``emit`` methods are here too, since selecting terms
is the same job seen from the other end.
"""

from __future__ import annotations

import struct

import pytest

from idasearch.ir import (
    NumberTerm,
    TextTerm,
    BytesTerm,
    FloatTerm,
    RangeTerm,
)
from idasearch.model import TermSet
from idasearch.frontend import (
    HexBytesSpec,
    TextSpec,
    DoubleSpec,
    MagicSpec,
    SignedIntSpec,
    AddressSpec,
)
from idasearch.backend import (
    BACKENDS,
    ByteSearchBackend,
    Endian,
    InsnOperandBackend,
    MicrocodeBackend,
    CTreeBackend,
    PseudocodeTextBackend,
)
from idasearch.parse import PatternLocator, help, overview, html_overview

from helpers import candidate_for

BYTES_BACKEND, INSN_BACKEND, MICRO_BACKEND, CTREE_BACKEND, PSEUDO_BACKEND = BACKENDS


class TestSplitPipeline:
    """``PatternLocator._split_pipeline`` is the only input splitter."""

    def test_hex_alias(self):
        value, spec, transforms = PatternLocator._split_pipeline("453f,h")
        assert value == "453f"
        assert spec is HexBytesSpec
        assert transforms == ()

    def test_no_comma_is_magic(self):
        value, spec, _ = PatternLocator._split_pipeline("hello world")
        assert value == "hello world"
        assert spec is MagicSpec

    def test_unknown_alias_raises(self):
        with pytest.raises(ValueError, match="Unknown source or transform"):
            PatternLocator._split_pipeline("123,ZZZZZ")

    def test_i32_alias(self):
        value, spec, _ = PatternLocator._split_pipeline("0x100,i32")
        assert value == "0x100"
        assert spec is SignedIntSpec

    def test_float_alias(self):
        value, spec, _ = PatternLocator._split_pipeline("2.5,lf")
        assert value == "2.5"
        assert spec is DoubleSpec

    def test_address_alias(self):
        value, spec, _ = PatternLocator._split_pipeline("401000,addr")
        assert value == "401000"
        assert spec is AddressSpec

    def test_empty_alias_is_magic(self):
        value, spec, _ = PatternLocator._split_pipeline("foo,")
        assert value == "foo"
        assert spec is MagicSpec


# ===================================================================
# Which terms each semantic backend will take
# ===================================================================


class TestInsnOperandBackend:
    backend = InsnOperandBackend()

    def test_number_is_accepted(self):
        term = NumberTerm(value=0x1234, width=4, signed=False)
        terms = self.backend.emit(candidate_for(term))
        assert isinstance(terms, TermSet)
        assert terms.numbers(0x1234)

    def test_text_returns_none(self):
        assert self.backend.emit(candidate_for(TextTerm(text="x"))) is None

    def test_bytes_returns_none(self):
        assert self.backend.emit(candidate_for(BytesTerm(data=b"\x00"))) is None

    def test_float_returns_none(self):
        assert self.backend.emit(candidate_for(FloatTerm(value=1.0, width=4))) is None

    def test_range_is_accepted(self):
        terms = self.backend.emit(candidate_for(RangeTerm(low=100, high=200)))
        assert isinstance(terms, TermSet)
        assert terms.numbers(150)
        assert not terms.numbers(201)


class TestMicrocodeBackend:
    backend = MicrocodeBackend()

    def test_number_is_accepted(self):
        terms = self.backend.emit(candidate_for(NumberTerm(42, 4, True)))
        assert isinstance(terms, TermSet)
        assert terms.numbers(42)

    def test_text_is_accepted(self):
        terms = self.backend.emit(candidate_for(TextTerm(text="hello")))
        assert isinstance(terms, TermSet)
        assert terms.texts("say hello")

    def test_float_is_accepted(self):
        terms = self.backend.emit(candidate_for(FloatTerm(value=1.0, width=4)))
        assert isinstance(terms, TermSet)
        assert terms.floats(1.0)

    def test_bytes_returns_none(self):
        assert self.backend.emit(candidate_for(BytesTerm(data=b"\x00"))) is None

    def test_range_is_accepted(self):
        terms = self.backend.emit(candidate_for(RangeTerm(low=915, high=919)))
        assert isinstance(terms, TermSet)
        assert terms.numbers(919)
        assert not terms.numbers(920)

    def test_case_sensitivity_is_carried_into_the_term_set(self):
        terms = self.backend.emit(
            candidate_for(TextTerm(text="hello")), case_sensitive=True
        )
        assert terms.case_sensitive is True


class TestCTreeBackend:
    backend = CTreeBackend()

    def test_number_is_accepted(self):
        terms = self.backend.emit(candidate_for(NumberTerm(0xFF, 4, False)))
        assert isinstance(terms, TermSet)
        assert terms.numbers(0xFF)

    def test_text_is_accepted(self):
        terms = self.backend.emit(candidate_for(TextTerm(text="abc")))
        assert isinstance(terms, TermSet)
        assert terms.texts("xabcx")

    def test_float_is_accepted(self):
        terms = self.backend.emit(candidate_for(FloatTerm(value=3.14, width=8)))
        assert isinstance(terms, TermSet)
        assert terms.floats(3.14)

    def test_bytes_returns_none(self):
        assert self.backend.emit(candidate_for(BytesTerm(data=b"\x00"))) is None

    def test_range_is_accepted(self):
        terms = self.backend.emit(candidate_for(RangeTerm(low=0x100, high=0x200)))
        assert isinstance(terms, TermSet)
        assert terms.numbers(0x180)
        assert not terms.numbers(0x201)


class TestPseudocodeTextBackend:
    backend = PseudocodeTextBackend()

    def test_number_matches_its_hex_rendering(self):
        term = NumberTerm(value=0x100, width=4, signed=False)
        terms = self.backend.emit(candidate_for(term))
        assert isinstance(terms, TermSet)
        assert terms.matching_substrings("v = 0x100;")

    def test_text_matches_verbatim(self):
        terms = self.backend.emit(candidate_for(TextTerm(text="foo_bar")))
        assert terms.matching_substrings("int foo_bar = 1;")

    def test_float_matches_its_decimal_rendering(self):
        terms = self.backend.emit(candidate_for(FloatTerm(value=2.5, width=4)))
        assert terms.matching_substrings("x = 2.5;")

    def test_bytes_returns_none(self):
        assert self.backend.emit(candidate_for(BytesTerm(data=b"\x00"))) is None

    def test_range_returns_none(self):
        term = RangeTerm(low=100, high=200)
        assert self.backend.emit(candidate_for(term)) is None


class TestPatternLocator:
    def test_magic_operand_query_aggregates_numeric_origins(self):
        query = PatternLocator.from_string("42").term_set_for(INSN_BACKEND)
        assert query is not None
        type_ids = {candidate.meaning.type_id for candidate in query.candidates}
        assert {"i8", "u8", "i16", "u16", "i32", "u32"} <= type_ids

    def test_direct_constructor_preserves_0_3_positional_endian_api(self):
        loc = PatternLocator("hello", TextSpec, Endian.BIG)

        assert loc.endian is Endian.BIG
        assert loc.transforms == ()

    def test_from_string_i32(self):
        loc = PatternLocator.from_string("0x100,i32", endian="little")
        assert loc.type_spec is SignedIntSpec
        assert loc.endian == Endian.LITTLE
        assert loc.value == "0x100"

    def test_from_string_default_encodings(self):
        loc = PatternLocator.from_string("hello,t")
        assert "utf-8" in loc.encodings

    def test_from_string_custom_encodings(self):
        loc = PatternLocator.from_string("x,t", encodings=["ascii"])
        assert loc.encodings == ("ascii",)

    def test_to_candidates_number(self):
        loc = PatternLocator.from_string("256,u32")
        candidates = loc.to_candidates()
        assert len(candidates) == 1
        assert isinstance(candidates[0].term, NumberTerm)
        assert candidates[0].term.value == 256

    def test_to_candidates_text(self):
        loc = PatternLocator.from_string("hello,t")
        candidates = loc.to_candidates()
        assert len(candidates) == 1
        assert isinstance(candidates[0].term, TextTerm)

    def test_to_pattern_number(self):
        loc = PatternLocator.from_string("0x100,i32", endian="little")
        patterns = loc.to_pattern()
        assert len(patterns) >= 1
        expected = (0x100).to_bytes(4, "little", signed=True)
        assert any(p.data == expected for p in patterns)

    def test_to_pattern_hex_bytes(self):
        loc = PatternLocator.from_string("DEADBEEF,h")
        patterns = loc.to_pattern()
        assert len(patterns) == 1
        assert patterns[0].data == b"\xde\xad\xbe\xef"

    def test_to_pattern_guid(self):
        loc = PatternLocator.from_string("{6B29FC40-CA47-1067-B31D-00DD010662DA},guid")
        patterns = {pattern.data for pattern in loc.to_pattern()}
        assert patterns == {
            bytes.fromhex("6B 29 FC 40 CA 47 10 67 B3 1D 00 DD 01 06 62 DA"),
            bytes.fromhex("40 FC 29 6B 47 CA 67 10 B3 1D 00 DD 01 06 62 DA"),
        }

    def test_to_pattern_float(self):
        loc = PatternLocator.from_string("2.5,f", endian="little")
        patterns = loc.to_pattern()
        assert any(p.data == struct.pack("<f", 2.5) for p in patterns)

    def test_to_operand_query_number(self):
        loc = PatternLocator.from_string("0x100,u32")
        q = loc.term_set_for(INSN_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(0x100)

    def test_to_operand_query_text_is_none(self):
        loc = PatternLocator.from_string("hello,t")
        assert loc.term_set_for(INSN_BACKEND) is None

    def test_to_microcode_query_number(self):
        loc = PatternLocator.from_string("42,i32")
        q = loc.term_set_for(MICRO_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(42)

    def test_to_microcode_query_text(self):
        loc = PatternLocator.from_string("hello,t")
        q = loc.term_set_for(MICRO_BACKEND)
        assert q.texts("say hello")

    def test_to_microcode_query_float(self):
        loc = PatternLocator.from_string("3.14,f")
        q = loc.term_set_for(MICRO_BACKEND)
        assert isinstance(q, TermSet)
        assert q.floats(3.14)

    def test_to_ctree_query_number(self):
        loc = PatternLocator.from_string("0xFF,u8")
        q = loc.term_set_for(CTREE_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(0xFF)

    def test_to_ctree_query_text(self):
        loc = PatternLocator.from_string("func_name,a")
        q = loc.term_set_for(CTREE_BACKEND)
        assert q.texts("call func_name()")

    def test_to_ctree_query_float(self):
        loc = PatternLocator.from_string("3.14,f")
        q = loc.term_set_for(CTREE_BACKEND)
        assert q.floats(3.14)

    def test_to_pseudocode_query_number(self):
        loc = PatternLocator.from_string("0x100,u32")
        q = loc.term_set_for(PSEUDO_BACKEND)
        assert isinstance(q, TermSet)
        assert q.matching_substrings("v = 0x100;")

    def test_to_pseudocode_query_text(self):
        loc = PatternLocator.from_string("myvar,t")
        q = loc.term_set_for(PSEUDO_BACKEND)
        assert q.matching_substrings("int myvar;")

    def test_to_pseudocode_query_hex_bytes_is_none(self):
        loc = PatternLocator.from_string("DEAD,h")
        assert loc.term_set_for(PSEUDO_BACKEND) is None

    def test_range_to_candidates(self):
        loc = PatternLocator.from_string("915..919,range")
        candidates = loc.to_candidates()
        assert len(candidates) == 1
        assert isinstance(candidates[0].term, RangeTerm)
        assert candidates[0].term.low == 915
        assert candidates[0].term.high == 919

    def test_range_to_pattern_empty(self):
        loc = PatternLocator.from_string("100..200,range")
        patterns = loc.to_pattern()
        assert patterns == []

    def test_range_to_operand_query(self):
        loc = PatternLocator.from_string("100..200,range")
        q = loc.term_set_for(INSN_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(100) and q.numbers(200)
        assert not q.numbers(201)

    def test_range_to_microcode_query(self):
        loc = PatternLocator.from_string("915..919,range")
        q = loc.term_set_for(MICRO_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(919)
        assert not q.numbers(920)

    def test_range_to_ctree_query(self):
        loc = PatternLocator.from_string("0x100..0x200,range")
        q = loc.term_set_for(CTREE_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(0x200)
        assert not q.numbers(0x201)

    def test_magic_range_to_operand_query(self):
        loc = PatternLocator.from_string("0x848..0x849")
        q = loc.term_set_for(INSN_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(0x848) and q.numbers(0x849)
        assert not q.numbers(0x84A)

    def test_magic_range_also_carries_the_literal_text(self):
        loc = PatternLocator.from_string("0x848..0x849")
        q = loc.term_set_for(MICRO_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(0x849)
        assert q.texts("0x848..0x849")

    def test_magic_range_to_ctree_query(self):
        loc = PatternLocator.from_string("0x848..0x849")
        q = loc.term_set_for(CTREE_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(0x848)
        assert q.texts("0x848..0x849")

    def test_magic_number_prefers_numeric_ctree_query(self):
        loc = PatternLocator.from_string("42")
        q = loc.term_set_for(CTREE_BACKEND)
        assert isinstance(q, TermSet)
        assert q.numbers(42)
        assert isinstance(q.candidates[0].term, NumberTerm)

    def test_range_to_pseudocode_query_is_none(self):
        loc = PatternLocator.from_string("100..200,range")
        assert loc.term_set_for(PSEUDO_BACKEND) is None

    def test_to_string_roundtrip(self):
        loc = PatternLocator.from_string("0x100,i32")
        assert loc.to_string() == "0x100,i32"

    def test_equality(self):
        a = PatternLocator.from_string("0x100,i32", endian="little")
        b = PatternLocator.from_string("0x100,i32", endian="little")
        assert a == b

    def test_hash(self):
        a = PatternLocator.from_string("0x100,i32")
        b = PatternLocator.from_string("0x100,i32")
        assert hash(a) == hash(b)


class TestCaseInsensitive:
    """Tests for case-insensitive search across the pipeline."""

    backend = ByteSearchBackend()

    # -- ByteSearchBackend bitmask trick --

    def test_ascii_text_produces_masked_pattern(self):
        term = TextTerm(text="Ab", encoding="ascii+latin1")
        patterns = self.backend.emit(
            candidate_for(term), Endian.LITTLE, [], case_sensitive=False
        )
        masked = [p for p in patterns if p.mask is not None]
        assert len(masked) >= 1
        p = masked[0]
        assert p.strict_mask is True
        for i, b in enumerate(p.data):
            if 0x41 <= (b & 0xDF) <= 0x5A:
                assert p.mask[i] == 0xDF
            else:
                assert p.mask[i] == 0xFF

    def test_mask_values_for_hello(self):
        term = TextTerm(text="Hello1")
        patterns = self.backend.emit(
            candidate_for(term),
            Endian.LITTLE,
            ["utf-8"],
            case_sensitive=False,
        )
        assert len(patterns) == 1
        p = patterns[0]
        assert p.mask is not None
        assert p.strict_mask is True
        assert p.mask == bytes([0xDF, 0xDF, 0xDF, 0xDF, 0xDF, 0xFF])

    def test_no_alpha_no_mask(self):
        term = TextTerm(text="123!")
        patterns = self.backend.emit(
            candidate_for(term),
            Endian.LITTLE,
            ["utf-8"],
            case_sensitive=False,
        )
        assert len(patterns) == 1
        assert patterns[0].mask is None

    def test_case_sensitive_no_mask(self):
        term = TextTerm(text="Hello")
        patterns = self.backend.emit(
            candidate_for(term),
            Endian.LITTLE,
            ["utf-8"],
            case_sensitive=True,
        )
        assert len(patterns) == 1
        assert patterns[0].mask is None
        assert patterns[0].data == b"Hello"

    def test_utf16le_mask(self):
        term = TextTerm(text="A", encoding="unicode")
        patterns = self.backend.emit(
            candidate_for(term), Endian.LITTLE, [], case_sensitive=False
        )
        utf16le_pats = [p for p in patterns if len(p.data) == 2]
        assert len(utf16le_pats) >= 1
        p = utf16le_pats[0]
        assert p.data == b"\x41\x00"
        assert p.mask == bytes([0xDF, 0xFF])
        assert p.strict_mask is True

    def test_utf16be_mask(self):
        term = TextTerm(text="A", encoding="unicode")
        patterns = self.backend.emit(
            candidate_for(term), Endian.BIG, [], case_sensitive=False
        )
        utf16be_pats = [p for p in patterns if len(p.data) == 2]
        assert len(utf16be_pats) >= 1
        p = utf16be_pats[0]
        assert p.data == b"\x00\x41"
        assert p.mask == bytes([0xFF, 0xDF])

    def test_cp500_fallback_variants(self):
        term = TextTerm(text="Ab", encoding="cp500")
        patterns = self.backend.emit(
            candidate_for(term), Endian.LITTLE, [], case_sensitive=False
        )
        data_set = {p.data for p in patterns}
        assert "AB".encode("cp500") in data_set
        assert "ab".encode("cp500") in data_set

    def test_number_not_affected(self):
        term = NumberTerm(value=0x41, width=1, signed=False)
        candidate = candidate_for(term)
        pats_ci = self.backend.emit(candidate, Endian.LITTLE, [], case_sensitive=False)
        pats_cs = self.backend.emit(candidate, Endian.LITTLE, [], case_sensitive=True)
        assert pats_ci == pats_cs

    # -- Microcode backend propagation --

    def test_microcode_emit_propagates_case_sensitive(self):
        mb = MicrocodeBackend()
        q = mb.emit(candidate_for(TextTerm(text="Foo")), case_sensitive=False)
        assert q is not None
        assert q.case_sensitive is False
        q2 = mb.emit(candidate_for(TextTerm(text="Foo")), case_sensitive=True)
        assert q2.case_sensitive is True

    def test_microcode_number_ignores_case(self):
        mb = MicrocodeBackend()
        q = mb.emit(
            candidate_for(NumberTerm(value=42, width=4, signed=True)),
            case_sensitive=False,
        )
        assert q is not None
        assert q.case_sensitive is False

    # -- CTree backend propagation --

    def test_ctree_emit_propagates_case_sensitive(self):
        cb = CTreeBackend()
        q = cb.emit(candidate_for(TextTerm(text="Bar")), case_sensitive=False)
        assert q is not None
        assert q.case_sensitive is False
        q2 = cb.emit(candidate_for(TextTerm(text="Bar")), case_sensitive=True)
        assert q2.case_sensitive is True

    # -- Pseudocode backend propagation --

    def test_pseudocode_emit_propagates_case_sensitive(self):
        pb = PseudocodeTextBackend()
        q = pb.emit(candidate_for(TextTerm(text="Baz")), case_sensitive=False)
        assert q is not None
        assert q.case_sensitive is False
        q2 = pb.emit(candidate_for(TextTerm(text="Baz")), case_sensitive=True)
        assert q2.case_sensitive is True

    def test_pseudocode_number_default_case(self):
        pb = PseudocodeTextBackend()
        q = pb.emit(candidate_for(NumberTerm(value=0xFF, width=4, signed=False)))
        assert q.case_sensitive is False

    # -- PatternLocator propagation --

    def test_locator_default_case_insensitive(self):
        loc = PatternLocator.from_string("hello,t")
        assert loc.case_sensitive is False

    def test_locator_explicit_case_sensitive(self):
        loc = PatternLocator.from_string("hello,t", case_sensitive=True)
        assert loc.case_sensitive is True

    def test_locator_to_pattern_case_insensitive(self):
        loc = PatternLocator.from_string("Ab,a", case_sensitive=False)
        patterns = loc.to_pattern()
        masked = [p for p in patterns if p.mask is not None]
        assert len(masked) >= 1
        assert all(p.strict_mask for p in masked)

    def test_locator_to_pattern_case_sensitive(self):
        loc = PatternLocator.from_string("Ab,a", case_sensitive=True)
        patterns = loc.to_pattern()
        assert all(p.mask is None for p in patterns)

    def test_locator_to_microcode_query_propagates(self):
        loc = PatternLocator.from_string("hello,t", case_sensitive=False)
        q = loc.term_set_for(MICRO_BACKEND)
        assert q is not None
        assert q.case_sensitive is False

    def test_locator_to_ctree_query_propagates(self):
        loc = PatternLocator.from_string("hello,t", case_sensitive=True)
        q = loc.term_set_for(CTREE_BACKEND)
        assert q is not None
        assert q.case_sensitive is True

    def test_locator_to_pseudocode_query_propagates(self):
        loc = PatternLocator.from_string("hello,t", case_sensitive=False)
        q = loc.term_set_for(PSEUDO_BACKEND)
        assert q is not None
        assert q.case_sensitive is False

    def test_locator_equality_respects_case_flag(self):
        a = PatternLocator.from_string("hello,t", case_sensitive=True)
        b = PatternLocator.from_string("hello,t", case_sensitive=False)
        assert a != b


class TestDisplayHelpers:
    def test_help_not_empty(self):
        h = help()
        assert len(h) > 100
        assert "hex" in h.lower() or "Hex" in h
        assert "b64" in h
        assert "source|transform" in h

    def test_overview_not_empty(self):
        o = overview()
        assert len(o) > 10

    def test_html_overview_contains_table(self):
        h = html_overview()
        assert "<table>" in h
        assert "</table>" in h

    def test_overview_contains_categories(self):
        o = overview()
        assert "text" in o.lower()
        assert "transforms:" in o.lower()
        assert "b64" in o


if __name__ == "__main__":
    pytest.main([__file__])
