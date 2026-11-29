"""Tests for the backend registry and the search orchestrator.

``BACKENDS`` is the single source of truth the form, the dispatch loop and the
docs all read, so the invariants that the rest of the plugin assumes about it
are asserted here rather than rediscovered at runtime inside IDA.

Targets IDA 9.x.
"""

from __future__ import annotations

import pytest

from idasearch import parse
from idasearch.backend import (
    BACKENDS,
    BackendOptions,
    QueryKind,
    ResultView,
    SearchScope,
    backend_bit,
    run_searches,
    selected_backends,
)
from idasearch.ir import (
    BytesTerm,
    FloatRangeTerm,
    FloatTerm,
    NumberTerm,
    RangeTerm,
    TextTerm,
)
from idasearch.model import SearchBackend

from fake_ida import FakeExpr, FakeLine, FakeMop, cot_num


BYTES_SPEC, INSN_SPEC, MICROCODE_SPEC, CTREE_SPEC, PSEUDOCODE_SPEC = BACKENDS

FUNC_EA = 0x401000


class TestRegistryShape:
    def test_every_backend_id_appears_once(self):
        ids = [spec.id for spec in BACKENDS]
        assert len(ids) == len(set(ids))

    def test_every_search_backend_enum_member_has_a_spec(self):
        assert {spec.id for spec in BACKENDS} == set(SearchBackend)

    def test_labels_are_unique(self):
        assert len({spec.label for spec in BACKENDS}) == len(BACKENDS)

    def test_every_backend_accepts_at_least_one_term(self):
        assert all(spec.accepts for spec in BACKENDS)

    def test_only_the_byte_backend_consumes_patterns(self):
        pattern_backends = [
            spec for spec in BACKENDS if spec.query_kind is QueryKind.PATTERNS
        ]
        assert pattern_backends == [BYTES_SPEC]

    def test_only_the_byte_backend_supports_transforms(self):
        assert [spec for spec in BACKENDS if spec.supports_transforms] == [BYTES_SPEC]

    def test_only_the_byte_backend_understands_raw_bytes(self):
        assert [spec for spec in BACKENDS if BytesTerm in spec.accepts] == [BYTES_SPEC]

    def test_hexrays_backends_are_exactly_the_sweeping_ones(self):
        assert [spec for spec in BACKENDS if spec.requires_hexrays] == [
            spec for spec in BACKENDS if spec.visitor is not None
        ]

    def test_every_result_view_is_a_known_layout(self):
        assert all(isinstance(spec.result_view, ResultView) for spec in BACKENDS)

    def test_byte_oriented_backends_poll_rarely(self):
        assert BYTES_SPEC.poll_stride > 1
        assert INSN_SPEC.poll_stride > 1

    def test_function_oriented_backends_poll_every_function(self):
        assert all(spec.poll_stride == 1 for spec in BACKENDS if spec.visitor)

    def test_a_backend_with_an_option_labels_it(self):
        for spec in BACKENDS:
            assert (spec.option_field is None) == (spec.option_label is None)

    def test_option_fields_name_real_backend_options(self):
        fields = vars(BackendOptions()).keys()
        for spec in BACKENDS:
            if spec.option_field:
                assert spec.option_field in fields

    def test_instruction_operands_are_integer_only(self):
        assert INSN_SPEC.accepts == frozenset({NumberTerm, RangeTerm})

    def test_pseudocode_cannot_search_ranges(self):
        assert RangeTerm not in PSEUDOCODE_SPEC.accepts
        assert FloatRangeTerm not in PSEUDOCODE_SPEC.accepts

    def test_semantic_backends_accept_text_and_floats(self):
        for spec in (MICROCODE_SPEC, CTREE_SPEC, PSEUDOCODE_SPEC):
            assert TextTerm in spec.accepts
            assert FloatTerm in spec.accepts


class TestSelectionMask:
    def test_the_bit_index_follows_registry_order(self):
        assert [backend_bit(spec) for spec in BACKENDS] == list(range(len(BACKENDS)))

    def test_an_empty_mask_selects_nothing(self):
        assert selected_backends(0) == ()

    def test_a_single_bit_selects_its_backend(self):
        assert selected_backends(1 << backend_bit(CTREE_SPEC)) == (CTREE_SPEC,)

    def test_selection_comes_back_in_registry_order(self):
        mask = (1 << backend_bit(PSEUDOCODE_SPEC)) | (1 << backend_bit(BYTES_SPEC))
        assert selected_backends(mask) == (BYTES_SPEC, PSEUDOCODE_SPEC)

    def test_an_all_ones_mask_selects_everything(self):
        assert selected_backends((1 << len(BACKENDS)) - 1) == BACKENDS

    def test_bits_above_the_registry_are_ignored(self):
        assert selected_backends(1 << 30) == ()


class TestQuerySelection:
    def locator(self, query: str, **kwargs):
        return parse.PatternLocator.from_string(query, **kwargs)

    def test_a_byte_pattern_only_reaches_the_byte_backend(self):
        queries = self.locator("de ad be ef,h").queries_for(BACKENDS)
        assert set(queries) == {SearchBackend.BYTES}

    def test_an_integer_reaches_every_backend(self):
        queries = self.locator("0x1234,u32").queries_for(BACKENDS)
        assert set(queries) == {spec.id for spec in BACKENDS}

    def test_text_skips_the_instruction_backend(self):
        queries = self.locator("hello,u").queries_for(BACKENDS)
        assert SearchBackend.INSTRUCTION not in queries

    def test_a_transform_restricts_the_search_to_bytes(self):
        queries = self.locator("hello,u|b64").queries_for(BACKENDS)
        assert set(queries) == {SearchBackend.BYTES}

    def test_only_the_selected_backends_get_queries(self):
        queries = self.locator("0x1234,u32").queries_for([CTREE_SPEC])
        assert set(queries) == {SearchBackend.CTREE}


class TestRunSearches:
    def scope(self, ida):
        return SearchScope(ida.min_ea, ida.max_ea)

    def test_a_backend_without_a_query_does_not_run(self, ida):
        ida.image = b"\xaa"
        runs = run_searches(BACKENDS, {}, self.scope(ida), BackendOptions())
        assert runs == []

    def test_results_come_back_in_registry_order(self, ida):
        ida.image = b"\x34\x12\x00\x00"
        ida.add_function(FUNC_EA, pseudocode=[FakeLine("v1 = 0x1234;")])
        loc = parse.PatternLocator.from_string("0x1234,u32")
        specs = (BYTES_SPEC, PSEUDOCODE_SPEC)
        runs = run_searches(
            specs, loc.queries_for(specs), self.scope(ida), BackendOptions()
        )
        assert [run.spec for run in runs] == [BYTES_SPEC, PSEUDOCODE_SPEC]

    def test_each_run_only_carries_its_own_backends_hits(self, ida):
        ida.image = b"\x00" * 8
        ida.add_function(
            FUNC_EA,
            exprs=[FakeExpr(cot_num, ea=FUNC_EA, num=0x1234)],
            pseudocode=[FakeLine("v1 = 0x1234;")],
        )
        loc = parse.PatternLocator.from_string("0x1234,u32")
        specs = (CTREE_SPEC, PSEUDOCODE_SPEC)
        runs = run_searches(
            specs, loc.queries_for(specs), self.scope(ida), BackendOptions()
        )
        for run in runs:
            assert all(hit.backend is run.spec.id for hit in run.hits)
        assert all(run.hits for run in runs)

    def test_the_sweeping_backends_share_one_pass(self, ida):
        ida.add_function(
            FUNC_EA,
            mops=[FakeMop(value=0x1234, ea=FUNC_EA)],
            exprs=[FakeExpr(cot_num, ea=FUNC_EA, num=0x1234)],
            pseudocode=[FakeLine("v1 = 0x1234;")],
        )
        loc = parse.PatternLocator.from_string("0x1234,u32")
        specs = (MICROCODE_SPEC, CTREE_SPEC, PSEUDOCODE_SPEC)
        runs = run_searches(
            specs, loc.queries_for(specs), SearchScope(0, 0), BackendOptions()
        )
        assert ida.decompile_calls == 1
        assert len({id(run.progress) for run in runs}) == 1

    def test_a_standalone_backend_keeps_its_own_progress(self, ida):
        ida.image = b"\x34\x12\x00\x00"
        ida.add_function(FUNC_EA, pseudocode=[FakeLine("v1 = 0x1234;")])
        loc = parse.PatternLocator.from_string("0x1234,u32")
        specs = (BYTES_SPEC, PSEUDOCODE_SPEC)
        runs = run_searches(
            specs, loc.queries_for(specs), self.scope(ida), BackendOptions()
        )
        assert runs[0].progress is not runs[1].progress

    def test_the_title_names_the_backend(self, ida):
        ida.image = b"\x34\x12\x00\x00"
        loc = parse.PatternLocator.from_string("0x1234,u32")
        specs = (BYTES_SPEC,)
        (run,) = run_searches(
            specs, loc.queries_for(specs), self.scope(ida), BackendOptions()
        )
        assert run.title == "Byte search results"

    def test_the_title_reports_a_cancelled_sweep(self, ida):
        ida.add_function(FUNC_EA, pseudocode=[FakeLine("v1 = 0x1234;")])
        ida.cancel_after = 0
        loc = parse.PatternLocator.from_string("0x1234,u32")
        specs = (PSEUDOCODE_SPEC,)
        (run,) = run_searches(
            specs, loc.queries_for(specs), SearchScope(0, 0), BackendOptions()
        )
        assert run.title == "Pseudocode results (cancelled)"

    def test_the_wait_box_names_every_sweeping_backend(self, ida):
        ida.add_function(FUNC_EA)
        loc = parse.PatternLocator.from_string("0x1234,u32")
        specs = (MICROCODE_SPEC, CTREE_SPEC)
        run_searches(specs, loc.queries_for(specs), SearchScope(0, 0), BackendOptions())
        assert ida.wait_boxes == ["Searching: Microcode, CTree"]


if __name__ == "__main__":
    pytest.main([__file__])
