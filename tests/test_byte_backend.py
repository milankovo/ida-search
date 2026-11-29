"""Tests for the byte-search backend -- IR terms to ``bin_search`` patterns.

This is the only backend that compiles terms down to bytes, so these
tests are about encoding: byte order, string encodings, masks, and the
meanings each generated pattern carries back to the results window.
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
from idasearch.model import SearchMeaning
from idasearch.backend import Endian, Pattern, ByteSearchBackend
from idasearch.parse import PatternLocator, _merge_patterns

from helpers import candidate_for


class TestByteSearchBackend:
    backend = ByteSearchBackend()

    def test_number_little_endian(self):
        term = NumberTerm(value=0x100, width=4, signed=True)
        patterns = self.backend.emit(candidate_for(term), Endian.LITTLE, [])
        assert len(patterns) == 1
        assert patterns[0].data == (0x100).to_bytes(4, "little", signed=True)

    def test_number_big_endian(self):
        term = NumberTerm(value=0x100, width=4, signed=False)
        patterns = self.backend.emit(candidate_for(term), Endian.BIG, [])
        assert len(patterns) == 1
        assert patterns[0].data == (0x100).to_bytes(4, "big")

    def test_number_both_endian(self):
        term = NumberTerm(value=0x100, width=4, signed=False)
        patterns = self.backend.emit(candidate_for(term), Endian.BOTH, [])
        le = (0x100).to_bytes(4, "little")
        be = (0x100).to_bytes(4, "big")
        data_set = {p.data for p in patterns}
        assert le in data_set
        assert be in data_set

    def test_text_default_encodings(self):
        term = TextTerm(text="AB")
        patterns = self.backend.emit(
            candidate_for(term), Endian.LITTLE, ["utf-8", "utf-16le"]
        )
        data_set = {p.data for p in patterns}
        assert b"AB" in data_set
        assert "AB".encode("utf-16le") in data_set

    def test_text_ascii_latin1(self):
        term = TextTerm(text="A", encoding="ascii+latin1")
        patterns = self.backend.emit(candidate_for(term), Endian.LITTLE, [])
        data_set = {p.data for p in patterns}
        assert b"A" in data_set

    def test_text_unicode_little(self):
        term = TextTerm(text="X", encoding="unicode")
        patterns = self.backend.emit(candidate_for(term), Endian.LITTLE, [])
        data_set = {p.data for p in patterns}
        assert b"X" in data_set  # utf-8
        assert "X".encode("utf-16le") in data_set
        assert "X".encode("utf-32le") in data_set

    def test_text_unicode_big(self):
        term = TextTerm(text="X", encoding="unicode")
        patterns = self.backend.emit(candidate_for(term), Endian.BIG, [])
        data_set = {p.data for p in patterns}
        assert "X".encode("utf-16be") in data_set
        assert "X".encode("utf-32be") in data_set

    def test_text_unicode_both(self):
        term = TextTerm(text="A", encoding="unicode")
        patterns = self.backend.emit(candidate_for(term), Endian.BOTH, [])
        data_set = {p.data for p in patterns}
        assert "A".encode("utf-16le") in data_set
        assert "A".encode("utf-16be") in data_set

    def test_text_cp500(self):
        term = TextTerm(text="A", encoding="cp500")
        patterns = self.backend.emit(
            candidate_for(term), Endian.LITTLE, [], case_sensitive=True
        )
        assert len(patterns) == 1
        assert patterns[0].data == "A".encode("cp500")

    def test_text_cp500_case_insensitive(self):
        term = TextTerm(text="A", encoding="cp500")
        patterns = self.backend.emit(candidate_for(term), Endian.LITTLE, [])
        data_set = {p.data for p in patterns}
        assert "A".encode("cp500") in data_set
        assert "a".encode("cp500") in data_set

    def test_bytes_passthrough(self):
        term = BytesTerm(data=b"\xde\xad", mask=b"\xff\xff")
        patterns = self.backend.emit(candidate_for(term), Endian.LITTLE, [])
        assert len(patterns) == 1
        assert patterns[0].data == b"\xde\xad"
        assert patterns[0].mask == b"\xff\xff"

    def test_bytes_no_mask(self):
        term = BytesTerm(data=b"\x90\x90")
        patterns = self.backend.emit(candidate_for(term), Endian.LITTLE, [])
        assert patterns[0].mask is None

    def test_float_little(self):
        term = FloatTerm(value=2.5, width=4)
        patterns = self.backend.emit(candidate_for(term), Endian.LITTLE, [])
        assert len(patterns) == 1
        assert patterns[0].data == struct.pack("<f", 2.5)

    def test_float_big(self):
        term = FloatTerm(value=2.5, width=4)
        patterns = self.backend.emit(candidate_for(term), Endian.BIG, [])
        assert patterns[0].data == struct.pack(">f", 2.5)

    def test_float_both(self):
        term = FloatTerm(value=1.0, width=8)
        patterns = self.backend.emit(candidate_for(term), Endian.BOTH, [])
        data_set = {p.data for p in patterns}
        assert struct.pack("<d", 1.0) in data_set
        assert struct.pack(">d", 1.0) in data_set


class TestByteSearchBackendRange:
    backend = ByteSearchBackend()

    def test_range_returns_empty(self):
        term = RangeTerm(low=100, high=200)
        patterns = self.backend.emit(candidate_for(term), Endian.LITTLE, [])
        assert patterns == []


class TestBackendMeaningPropagation:
    def test_number_pattern_adds_endian_representation(self):
        candidate = candidate_for(
            NumberTerm(value=0x1234, width=2, signed=False),
            type_id="u16",
            type_name="Unsigned Short",
        )
        [pattern] = ByteSearchBackend().emit(candidate, Endian.LITTLE, [])
        assert pattern.meanings == (
            candidate.meaning.with_representation("little-endian"),
        )

    def test_equivalent_patterns_merge_meanings_in_order(self):
        first = SearchMeaning("first", "First")
        second = SearchMeaning("second", "Second")
        patterns = _merge_patterns(
            [
                Pattern(data=b"\x42", meanings=(first,)),
                Pattern(data=b"\x42", meanings=(second, first)),
            ]
        )
        assert len(patterns) == 1
        assert patterns[0].meanings == (first, second)

    def test_guidex_patterns_keep_precise_meanings(self):
        patterns = PatternLocator.from_string(
            "6B29FC40-CA47-1067-B31D-00DD010662DA,guidex"
        ).to_pattern()
        displays = {
            meaning.display() for pattern in patterns for meaning in pattern.meanings
        }
        assert "GUID (parts) — Data4 — last 8 bytes" in displays
        assert "GUID (parts) — Data1 (little-endian)" in displays
        assert "GUID (parts) — full (RFC 4122)" in displays


if __name__ == "__main__":
    pytest.main([__file__])
