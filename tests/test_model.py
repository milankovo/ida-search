"""Tests for the shared model types.

``TermSet`` is the one place that decides whether a value found in the
database matches what the user typed, so every semantic backend inherits
these rules.  The rest of the file covers the value objects that carry a
match back to the user.
"""

from __future__ import annotations

import pytest

from idasearch.ir import (
    NumberTerm,
    TextTerm,
    FloatTerm,
    FloatRangeTerm,
    RangeTerm,
)
from idasearch.model import (
    SearchBackend,
    SearchMeaning,
    SearchCandidate,
    SearchHit,
    TermSet,
)

from helpers import candidate_for


class TestTermSetMatching:
    """The shared matching rules every semantic backend relies on."""

    def test_exact_number_matches_and_reports_its_meaning(self):
        terms = TermSet((candidate_for(NumberTerm(42, 4, False), type_id="i32"),))
        [meaning] = terms.numbers(42)
        assert meaning.type_id == "i32"
        assert terms.numbers(43) == ()

    def test_range_matches_inclusive_bounds(self):
        terms = TermSet((candidate_for(RangeTerm(10, 20)),))
        assert terms.numbers(10)
        assert terms.numbers(15)
        assert terms.numbers(20)
        assert not terms.numbers(9)
        assert not terms.numbers(21)

    def test_number_and_range_both_contribute(self):
        terms = TermSet(
            (
                candidate_for(NumberTerm(5, 4, False), type_id="u32"),
                candidate_for(RangeTerm(10, 20), type_id="range"),
            )
        )
        assert [m.type_id for m in terms.numbers(5)] == ["u32"]
        assert [m.type_id for m in terms.numbers(15)] == ["range"]
        assert not terms.numbers(7)

    def test_overlapping_terms_report_every_meaning(self):
        terms = TermSet(
            (
                candidate_for(NumberTerm(15, 4, False), type_id="u32"),
                candidate_for(RangeTerm(10, 20), type_id="range"),
            )
        )
        assert [m.type_id for m in terms.numbers(15)] == ["u32", "range"]

    def test_text_matches_as_substring_case_insensitively(self):
        terms = TermSet((candidate_for(TextTerm("hello")),))
        assert terms.texts("say HELLO there")
        assert terms.texts("hello")
        assert not terms.texts("goodbye")

    def test_case_sensitive_text_requires_exact_case(self):
        terms = TermSet((candidate_for(TextTerm("hello")),), case_sensitive=True)
        assert terms.texts("say hello there")
        assert not terms.texts("say HELLO there")

    def test_float_matches_exactly_and_by_range(self):
        terms = TermSet(
            (
                candidate_for(FloatTerm(3.14, 8), type_id="lf"),
                candidate_for(FloatRangeTerm(1.0, 2.0, 8), type_id="oledate"),
            )
        )
        assert [m.type_id for m in terms.floats(3.14)] == ["lf"]
        assert [m.type_id for m in terms.floats(1.5)] == ["oledate"]
        assert not terms.floats(9.0)

    def test_predicates_report_which_matchers_are_worth_running(self):
        numeric = TermSet((candidate_for(NumberTerm(1, 4, False)),))
        assert numeric.has_numbers
        assert not numeric.has_texts
        assert not numeric.has_floats

        textual = TermSet((candidate_for(TextTerm("hi")),))
        assert not textual.has_numbers
        assert textual.has_texts

        ranged = TermSet((candidate_for(RangeTerm(1, 2)),))
        assert ranged.has_numbers

    def test_merge_unions_candidates_without_duplicates(self):
        left = TermSet((candidate_for(NumberTerm(1, 4, False)),))
        right = TermSet(
            (
                candidate_for(NumberTerm(1, 4, False)),
                candidate_for(NumberTerm(2, 4, False)),
            )
        )
        merged = left.merge(right)
        assert len(merged.candidates) == 2
        assert merged.numbers(1) and merged.numbers(2)

    def test_merge_keeps_the_receiver_case_policy(self):
        left = TermSet((candidate_for(TextTerm("a")),), case_sensitive=True)
        right = TermSet((candidate_for(TextTerm("b")),), case_sensitive=False)
        assert left.merge(right).case_sensitive is True

    def test_substrings_render_each_term_as_it_appears_in_text(self):
        terms = TermSet(
            (
                candidate_for(NumberTerm(0x1F, 4, False)),
                candidate_for(TextTerm("myvar")),
                candidate_for(FloatTerm(2.5, 8)),
                candidate_for(RangeTerm(1, 2)),
            )
        )
        assert [text for text, _ in terms.substrings()] == [
            "0x1F",
            "myvar",
            "2.5",
        ]

    def test_matching_substrings_scans_a_line(self):
        terms = TermSet(
            (
                candidate_for(NumberTerm(0x1F, 4, False), type_id="u32"),
                candidate_for(TextTerm("myvar"), type_id="t"),
            )
        )
        assert [m.type_id for m in terms.matching_substrings("v = myvar + 0x1f")] == [
            "u32",
            "t",
        ]
        assert not terms.matching_substrings("nothing here")


class TestSearchBackend:
    def test_enum_values(self):
        assert SearchBackend.BYTES.value == "bytes"
        assert SearchBackend.INSTRUCTION.value == "instruction"
        assert SearchBackend.MICROCODE.value == "microcode"
        assert SearchBackend.CTREE.value == "ctree"
        assert SearchBackend.PSEUDOCODE.value == "pseudocode"

    def test_is_str_enum(self):
        assert SearchBackend.BYTES == "bytes"
        assert isinstance(SearchBackend.BYTES, str)


class TestSearchMeaning:
    def test_frozen(self):
        m = SearchMeaning(type_id="int", type_name="Integer")
        with pytest.raises(AttributeError):
            m.type_id = "x"

    def test_strips_type_fields(self):
        m = SearchMeaning(type_id="  int  ", type_name="  Integer  ")
        assert m.type_id == "int"
        assert m.type_name == "Integer"

    def test_strips_optional_fields(self):
        m = SearchMeaning(
            type_id="int",
            type_name="Integer",
            variant="  signed i32  ",
            representation="  0x100  ",
        )
        assert m.variant == "signed i32"
        assert m.representation == "0x100"

    def test_rejects_empty_type_id(self):
        with pytest.raises(ValueError, match="type_id"):
            SearchMeaning(type_id="", type_name="Integer")

    def test_rejects_whitespace_type_id(self):
        with pytest.raises(ValueError, match="type_id"):
            SearchMeaning(type_id="   ", type_name="Integer")

    def test_rejects_empty_type_name(self):
        with pytest.raises(ValueError, match="type_name"):
            SearchMeaning(type_id="int", type_name="")

    def test_rejects_whitespace_type_name(self):
        with pytest.raises(ValueError, match="type_name"):
            SearchMeaning(type_id="int", type_name="   ")

    def test_rejects_empty_variant_when_provided(self):
        with pytest.raises(ValueError, match="variant"):
            SearchMeaning(type_id="int", type_name="Integer", variant="")

    def test_rejects_whitespace_variant_when_provided(self):
        with pytest.raises(ValueError, match="variant"):
            SearchMeaning(type_id="int", type_name="Integer", variant="   ")

    def test_rejects_empty_representation_when_provided(self):
        with pytest.raises(ValueError, match="representation"):
            SearchMeaning(type_id="int", type_name="Integer", representation="")

    def test_rejects_whitespace_representation_when_provided(self):
        with pytest.raises(ValueError, match="representation"):
            SearchMeaning(type_id="int", type_name="Integer", representation="   ")

    def test_display_type_name_only(self):
        m = SearchMeaning(type_id="int", type_name="Integer")
        assert m.display() == "Integer"

    def test_display_with_variant(self):
        m = SearchMeaning(type_id="int", type_name="Integer", variant="signed i32")
        assert m.display() == "Integer — signed i32"

    def test_display_with_representation(self):
        m = SearchMeaning(
            type_id="int",
            type_name="Integer",
            representation="0x100",
        )
        assert m.display() == "Integer (0x100)"

    def test_display_with_variant_and_representation(self):
        m = SearchMeaning(
            type_id="int",
            type_name="Integer",
            variant="signed i32",
            representation="0x100",
        )
        assert m.display() == "Integer — signed i32 (0x100)"

    def test_with_representation_returns_new_instance(self):
        original = SearchMeaning(
            type_id="int",
            type_name="Integer",
            variant="signed i32",
        )
        updated = original.with_representation("0x100")
        assert updated is not original
        assert updated.type_id == "int"
        assert updated.type_name == "Integer"
        assert updated.variant == "signed i32"
        assert updated.representation == "0x100"
        assert original.representation is None

    def test_with_representation_strips_value(self):
        m = SearchMeaning(type_id="int", type_name="Integer")
        updated = m.with_representation("  0x100  ")
        assert updated.representation == "0x100"


class TestSearchCandidate:
    def test_frozen(self):
        term = NumberTerm(value=256, width=4, signed=True)
        meaning = SearchMeaning(type_id="int", type_name="Integer")
        candidate = SearchCandidate(term=term, meaning=meaning)
        with pytest.raises(AttributeError):
            candidate.term = term

    def test_payload(self):
        term = NumberTerm(value=256, width=4, signed=True)
        meaning = SearchMeaning(
            type_id="int",
            type_name="Integer",
            variant="signed i32",
            representation="0x100",
        )
        candidate = SearchCandidate(term=term, meaning=meaning)
        assert candidate.term is term
        assert candidate.meaning is meaning
        assert candidate.meaning.display() == "Integer — signed i32 (0x100)"


class TestSearchHit:
    def _meaning(self, type_id="int", type_name="Integer", **kwargs):
        return SearchMeaning(type_id=type_id, type_name=type_name, **kwargs)

    def test_frozen(self):
        meaning = self._meaning()
        hit = SearchHit(ea=0x1000, backend=SearchBackend.BYTES, meanings=(meaning,))
        with pytest.raises(AttributeError):
            hit.ea = 0

    def test_requires_at_least_one_meaning(self):
        with pytest.raises(ValueError, match="meanings"):
            SearchHit(ea=0x1000, backend=SearchBackend.BYTES, meanings=())

    def test_rejects_negative_ea(self):
        meaning = self._meaning()
        with pytest.raises(ValueError, match="ea"):
            SearchHit(ea=-1, backend=SearchBackend.BYTES, meanings=(meaning,))

    def test_rejects_negative_length(self):
        meaning = self._meaning()
        with pytest.raises(ValueError, match="length"):
            SearchHit(
                ea=0x1000,
                backend=SearchBackend.BYTES,
                meanings=(meaning,),
                length=-1,
            )

    def test_rejects_negative_line_number(self):
        meaning = self._meaning()
        with pytest.raises(ValueError, match="line_number"):
            SearchHit(
                ea=0x1000,
                backend=SearchBackend.PSEUDOCODE,
                meanings=(meaning,),
                line_number=-1,
            )

    def test_display_meanings_single(self):
        meaning = self._meaning(variant="signed i32", representation="0x100")
        hit = SearchHit(ea=0x1000, backend=SearchBackend.BYTES, meanings=(meaning,))
        assert hit.display_meanings() == "Integer — signed i32 (0x100)"

    def test_display_meanings_joins_multiple(self):
        m1 = self._meaning(type_id="int", type_name="Integer", variant="signed i32")
        m2 = self._meaning(type_id="bytes", type_name="Bytes", representation="00 01")
        hit = SearchHit(
            ea=0x1000,
            backend=SearchBackend.BYTES,
            meanings=(m1, m2),
        )
        assert hit.display_meanings() == "Integer — signed i32; Bytes (00 01)"

    def test_display_meanings_deduplicates_in_first_seen_order(self):
        m1 = self._meaning(type_id="int", type_name="Integer", variant="signed i32")
        m2 = self._meaning(type_id="bytes", type_name="Bytes")
        m3 = self._meaning(type_id="int", type_name="Integer", variant="signed i32")
        hit = SearchHit(
            ea=0x1000,
            backend=SearchBackend.BYTES,
            meanings=(m1, m2, m3),
        )
        assert hit.display_meanings() == "Integer — signed i32; Bytes"


if __name__ == "__main__":
    pytest.main([__file__])
