"""Tests for the search functions that read the database.

These run against the fake IDA in ``fake_ida.py``, whose ``bin_search`` does
real masked matching over a scripted byte image, so the assertions are about
addresses actually found rather than calls actually made.

Targets IDA 9.x.
"""

from __future__ import annotations

import pytest

from idasearch import parse
from idasearch.backend import (
    BACKENDS,
    BYTE_POLL_STRIDE,
    BackendOptions,
    ByteSearchBackend,
    Progress,
    SearchScope,
    search_byte_patterns,
    search_insn_operands,
)
from idasearch.ir import RangeTerm
from idasearch.model import SearchBackend, SearchCandidate, SearchMeaning


BYTES_SPEC, INSN_SPEC, MICROCODE_SPEC, CTREE_SPEC, PSEUDOCODE_SPEC = BACKENDS

BASE = 0x400000


def patterns_for(query: str, **kwargs):
    return parse.PatternLocator.from_string(query, **kwargs).to_pattern()


def terms_for(query: str, spec=INSN_SPEC, **kwargs):
    return parse.PatternLocator.from_string(query, **kwargs).term_set_for(spec)


def run_bytes(query: str, ida, *, progress=None, **kwargs):
    return list(
        search_byte_patterns(
            patterns_for(query, **kwargs),
            SearchScope(ida.min_ea, ida.max_ea),
            BackendOptions(),
            progress,
        )
    )


class TestByteSearch:
    def test_finds_every_occurrence_of_a_hex_pattern(self, ida):
        ida.image = b"\x00\x11\xde\xad\xbe\xef\x00\x00\xde\xad\xbe\xef\x00"
        hits = run_bytes("de ad be ef,h", ida)
        assert [hit.ea for hit in hits] == [BASE + 2, BASE + 8]

    def test_a_hit_carries_its_length_and_backend(self, ida):
        ida.image = b"\x00\xde\xad\xbe\xef"
        (hit,) = run_bytes("de ad be ef,h", ida)
        assert hit.backend is SearchBackend.BYTES
        assert hit.length == 4

    def test_a_hit_carries_the_meaning_that_matched(self, ida):
        ida.image = b"\x00\x00hello"
        (hit,) = run_bytes("hello,u", ida)
        assert hit.display_meanings() == "Unicode String (utf-8)"

    def test_an_integer_is_searched_in_database_byte_order(self, ida):
        ida.image = bytes([0x00, 0x78, 0x56, 0x34, 0x12])
        hits = run_bytes("0x12345678,u32", ida, endian=parse.Endian.from_ida())
        assert [hit.ea for hit in hits] == [BASE + 1]

    def test_big_endian_databases_search_the_other_way_round(self, ida):
        ida.big_endian = True
        ida.image = bytes([0x00, 0x12, 0x34, 0x56, 0x78])
        hits = run_bytes("0x12345678,u32", ida, endian=parse.Endian.from_ida())
        assert [hit.ea for hit in hits] == [BASE + 1]

    def test_a_wildcard_byte_matches_anything(self, ida):
        ida.image = b"\xaa\x00\xbb\xaa\xff\xbb"
        hits = run_bytes("aa ?? bb,h", ida)
        assert [hit.ea for hit in hits] == [BASE, BASE + 3]

    def test_a_bitmask_range_pattern_matches_every_value_inside_it(self, ida):
        # A width-carrying range compiles to a bit-masked pattern, which is a
        # different bin_search mode from the byte-level wildcard above.
        ida.image = bytes([0x0F, 0x10, 0x1F, 0x20])
        patterns = ByteSearchBackend().emit(
            SearchCandidate(
                term=RangeTerm(0x10, 0x1F, width=1),
                meaning=SearchMeaning("r", "Range"),
            ),
            parse.Endian.LITTLE,
            [],
        )
        hits = list(search_byte_patterns(patterns, SearchScope(ida.min_ea, ida.max_ea)))
        assert [hit.ea for hit in hits] == [BASE + 1, BASE + 2]

    def test_no_match_yields_nothing(self, ida):
        ida.image = b"\x00" * 16
        assert run_bytes("de ad be ef,h", ida) == []

    def test_an_empty_pattern_list_does_not_touch_the_database(self, ida):
        ida.image = b"\x00" * 16
        assert list(search_byte_patterns([], SearchScope(ida.min_ea, ida.max_ea))) == []
        assert ida.wait_boxes == []

    def test_the_scope_bounds_the_search(self, ida):
        ida.image = b"\xaa\xbb\x00\x00\xaa\xbb"
        hits = list(
            search_byte_patterns(
                patterns_for("aa bb,h"), SearchScope(BASE + 2, BASE + 6)
            )
        )
        assert [hit.ea for hit in hits] == [BASE + 4]

    def test_the_wait_box_is_labelled_with_the_progress_label(self, ida):
        ida.image = b"\xaa"
        run_bytes("aa,h", ida, progress=Progress("Searching bytes...", stride=1))
        assert ida.wait_boxes == ["Searching bytes..."]

    def test_the_default_progress_polls_rarely(self, ida):
        ida.image = b"\xaa\xaa"
        progress = Progress("bytes", stride=BYTE_POLL_STRIDE)
        run_bytes("aa,h", ida, progress=progress)
        assert ida.polls == 0


class TestCancellation:
    def test_cancelling_stops_the_search_early(self, ida):
        ida.image = b"\xaa\xaa\xaa\xaa"
        ida.cancel_after = 1
        progress = Progress("bytes", stride=1)
        hits = run_bytes("aa,h", ida, progress=progress)
        assert len(hits) == 2
        assert progress.cancelled

    def test_a_cancelled_search_says_so_in_the_title(self, ida):
        ida.image = b"\xaa\xaa\xaa"
        ida.cancel_after = 0
        progress = Progress("bytes", stride=1)
        run_bytes("aa,h", ida, progress=progress)
        assert progress.annotate("Byte search results") == (
            "Byte search results (cancelled)"
        )

    def test_an_untroubled_search_leaves_the_title_alone(self):
        assert Progress("bytes").annotate("Byte search results") == (
            "Byte search results"
        )

    def test_failures_are_counted_in_the_title(self):
        progress = Progress("sweep")
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            progress.failure(0x401000, "ctree")
        assert progress.annotate("CTree results") == "CTree results (1 failed)"

    def test_progress_reports_the_current_address(self, ida):
        ida.image = b"\xaa\x00\xaa"
        run_bytes("aa,h", ida, progress=Progress("bytes", stride=1))
        assert ida.shown_addrs


class TestInstructionOperands:
    def search(self, ida, query="0x1234,u32", **options):
        return list(
            search_insn_operands(
                terms_for(query),
                SearchScope(ida.min_ea, ida.max_ea),
                BackendOptions(**options),
                Progress("operands", stride=1),
            )
        )

    def test_finds_an_immediate_operand(self, ida):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE + 4, 5, 0x1234, text="mov eax, 1234h")
        (hit,) = self.search(ida)
        assert hit.ea == BASE + 4
        assert hit.backend is SearchBackend.INSTRUCTION
        assert hit.length == 5

    def test_the_disassembly_line_becomes_the_detail(self, ida):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE, 5, 0x1234, text="mov eax, 1234h")
        (hit,) = self.search(ida)
        assert hit.detail == "mov eax, 1234h"

    def test_an_operand_address_matches_as_well_as_its_value(self, ida):
        ida.image = b"\x00" * 16
        ida.instructions[BASE] = _instruction_with_addr(0x1234)
        (hit,) = self.search(ida)
        assert hit.ea == BASE

    def test_one_hit_per_instruction_even_with_two_matching_operands(self, ida):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE, 6, 0x1234, 0x1234)
        assert len(self.search(ida)) == 1

    def test_an_undecodable_address_is_skipped(self, ida):
        ida.image = b"\x00" * 8
        assert self.search(ida) == []

    def test_only_segments_are_scanned(self, ida):
        ida.image = b"\x00" * 32
        ida.segments = [(BASE + 16, BASE + 32)]
        ida.add_instruction(BASE, 4, 0x1234)
        ida.add_instruction(BASE + 16, 4, 0x1234)
        assert [hit.ea for hit in self.search(ida)] == [BASE + 16]

    def test_a_range_query_matches_operands_inside_it(self, ida):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE, 4, 0x50)
        ida.add_instruction(BASE + 8, 4, 0x500)
        hits = list(
            search_insn_operands(
                terms_for("0x40..0x60,r"),
                SearchScope(ida.min_ea, ida.max_ea),
                BackendOptions(),
                Progress("operands", stride=1),
            )
        )
        assert [hit.ea for hit in hits] == [BASE]

    def test_cancelling_stops_the_scan(self, ida):
        ida.image = b"\x00" * 64
        ida.cancel_after = 2
        for offset in range(0, 64, 8):
            ida.add_instruction(BASE + offset, 4, 0x1234)
        assert len(self.search(ida)) < 8


class TestDefinedCodeOnly:
    """The option that stops the backend decoding bytes IDA never defined."""

    def search(self, ida, **options):
        return list(
            search_insn_operands(
                terms_for("0x1234,u32"),
                SearchScope(ida.min_ea, ida.max_ea),
                BackendOptions(**options),
                Progress("operands", stride=1),
            )
        )

    def test_undefined_bytes_are_skipped(self, ida):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE, 4, 0x1234)
        ida.add_instruction(BASE + 8, 4, 0x1234, defined=False)
        assert [hit.ea for hit in self.search(ida, defined_code_only=True)] == [BASE]

    def test_the_exhaustive_default_finds_them(self, ida):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE, 4, 0x1234)
        ida.add_instruction(BASE + 8, 4, 0x1234, defined=False)
        assert [hit.ea for hit in self.search(ida)] == [BASE, BASE + 8]

    def test_a_data_item_that_happens_to_decode_is_skipped(self, ida):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE + 4, 4, 0x1234, defined=False)
        ida.add_data(BASE + 4)
        assert self.search(ida, defined_code_only=True) == []
        assert self.search(ida) != []

    def test_a_hit_still_reports_its_length_and_disassembly(self, ida):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE + 4, 5, 0x1234, text="mov eax, 1234h")
        (hit,) = self.search(ida, defined_code_only=True)
        assert (hit.length, hit.detail) == (5, "mov eax, 1234h")

    def test_a_database_with_no_defined_code_yields_nothing(self, ida):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE, 4, 0x1234, defined=False)
        assert self.search(ida, defined_code_only=True) == []

    def test_instructions_are_visited_in_address_order(self, ida):
        ida.image = b"\x00" * 32
        for offset in (16, 0, 8):
            ida.add_instruction(BASE + offset, 4, 0x1234)
        assert [hit.ea for hit in self.search(ida, defined_code_only=True)] == [
            BASE,
            BASE + 8,
            BASE + 16,
        ]

    def test_only_segments_are_walked(self, ida):
        ida.image = b"\x00" * 32
        ida.segments = [(BASE + 16, BASE + 32)]
        ida.add_instruction(BASE, 4, 0x1234)
        ida.add_instruction(BASE + 16, 4, 0x1234)
        assert [hit.ea for hit in self.search(ida, defined_code_only=True)] == [
            BASE + 16
        ]

    def test_cancelling_stops_the_walk(self, ida):
        ida.image = b"\x00" * 64
        ida.cancel_after = 2
        for offset in range(0, 64, 8):
            ida.add_instruction(BASE + offset, 4, 0x1234)
        assert len(self.search(ida, defined_code_only=True)) < 8


def _instruction_with_addr(addr: int):
    from fake_ida import FakeInstruction, FakeOperand

    return FakeInstruction(4, [FakeOperand(value=0, addr=addr)], "lea eax, [1234h]")


class TestScope:
    def test_whole_database_reads_the_database_bounds(self, ida):
        ida.image = b"\x00" * 256
        scope = SearchScope.whole_database()
        assert (scope.start_ea, scope.end_ea) == (ida.min_ea, ida.max_ea)


class TestEndian:
    def test_little_endian_database(self, ida):
        assert parse.Endian.from_ida() is parse.Endian.LITTLE

    def test_big_endian_database(self, ida):
        ida.big_endian = True
        assert parse.Endian.from_ida() is parse.Endian.BIG


if __name__ == "__main__":
    pytest.main([__file__])
