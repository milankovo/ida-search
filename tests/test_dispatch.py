"""Tests for the plugin's UI layer: choosers, action handlers, and the form.

Everything here used to be unreachable from pytest because ``ida_search`` and
``ask_form`` import ``idaapi`` at module scope.  With the fake in place the
dispatch path can be driven end to end: a hotkey handler runs a real search
over a scripted byte image and the resulting chooser rows are inspected.

Targets IDA 9.x.
"""

from __future__ import annotations

import pytest

import ida_search
from idasearch import ask_form
from idasearch import parse
from idasearch.backend import BACKENDS, ResultView
from idasearch.combine import CombineOp, GroupKey, GroupKind, ResultRegistry
from idasearch.model import SearchBackend, SearchHit, SearchMeaning

import fake_ida
from fake_ida import FakeLine


BYTES_SPEC, INSN_SPEC, MICROCODE_SPEC, CTREE_SPEC, PSEUDOCODE_SPEC = BACKENDS

BASE = 0x400000
FUNC_EA = 0x401000


def hit(ea=BASE, backend=SearchBackend.BYTES, **kwargs):
    return SearchHit(
        ea=ea,
        backend=backend,
        meanings=(SearchMeaning("u8", "Unsigned Integer", representation="8-bit"),),
        **kwargs,
    )


def context(**kwargs):
    return fake_ida.action_ctx_base_t(**kwargs)


class TestColumns:
    def test_every_result_view_has_a_layout(self):
        assert all(ida_search.columns_for(view) for view in ResultView)

    def test_every_backend_result_view_has_a_layout(self):
        assert all(ida_search.columns_for(spec.result_view) for spec in BACKENDS)

    def test_the_address_view_starts_with_the_address(self, ida):
        (first, *_) = ida_search.columns_for(ResultView.ADDRESS)
        assert first.title == "Address"
        assert first.value(hit(ea=0x401234)) == "0x401234"

    def test_the_pseudocode_view_shows_a_line_number(self, ida):
        titles = [column.title for column in ida_search.columns_for(ResultView.PSEUDOCODE)]
        assert "Line" in titles

    def test_the_detail_view_shows_the_detail(self, ida):
        columns = ida_search.columns_for(ResultView.DETAIL)
        detail_column = next(c for c in columns if c.title == "Detail")
        assert detail_column.value(hit(detail="num 0x1234")) == "num 0x1234"

    def test_a_missing_detail_renders_as_empty(self, ida):
        columns = ida_search.columns_for(ResultView.DETAIL)
        detail_column = next(c for c in columns if c.title == "Detail")
        assert detail_column.value(hit()) == ""

    def test_the_function_column_names_the_containing_function(self, ida):
        ida.add_function(FUNC_EA, name="sub_401000")
        columns = ida_search.columns_for(ResultView.ADDRESS)
        func_column = next(c for c in columns if c.title == "Function")
        assert func_column.value(hit(ea=FUNC_EA)) == "sub_401000"

    def test_the_bytes_column_renders_the_database_bytes(self, ida):
        ida.image = b"\xde\xad\xbe\xef"
        columns = ida_search.columns_for(ResultView.ADDRESS)
        bytes_column = next(c for c in columns if c.title == "Bytes")
        assert bytes_column.value(hit(length=4)) == "de ad be ef"


def item_column(view=ResultView.ADDRESS):
    title = "Instruction" if view is ResultView.CODE else "Item"
    return next(c for c in ida_search.columns_for(view) if c.title == title)


class TestItemColumn:
    def test_a_match_spanning_two_instructions_shows_both(self, ida):
        ida.add_instruction(BASE, 4, text="add rsp, 1234h")
        ida.add_instruction(BASE + 4, 4, text="sub rsp, 5678h")
        assert item_column().value(hit(length=8)) == "add rsp, 1234h ; sub rsp, 5678h"

    def test_a_match_starting_inside_an_instruction_names_that_instruction(self, ida):
        ida.add_instruction(BASE, 4, text="add rsp, 1234h")
        assert item_column().value(hit(ea=BASE + 2, length=1)) == "add rsp, 1234h"

    def test_an_instruction_the_match_only_partly_covers_is_listed(self, ida):
        ida.add_instruction(BASE, 4, text="add rsp, 1234h")
        ida.add_instruction(BASE + 4, 8, text="sub rsp, 5678h")
        assert item_column().value(hit(length=6)) == "add rsp, 1234h ; sub rsp, 5678h"

    def test_the_walk_stops_at_bytes_ida_never_defined(self, ida):
        ida.add_instruction(BASE, 4, text="add rsp, 1234h")
        ida.add_instruction(BASE + 4, 4, text="sub rsp, 5678h", defined=False)
        assert item_column().value(hit(length=8)) == "add rsp, 1234h"

    def test_undefined_bytes_render_a_single_line(self, ida):
        ida.add_instruction(BASE, 4, text="add rsp, 1234h", defined=False)
        ida.add_instruction(BASE + 4, 4, text="sub rsp, 5678h", defined=False)
        assert item_column().value(hit(length=8)) == "add rsp, 1234h"

    def test_undefined_bytes_still_force_decode_in_the_code_view(self, ida):
        ida.add_instruction(BASE, 4, text="add rsp, 1234h", defined=False)
        assert item_column(ResultView.CODE).value(hit(length=4)) == "add rsp, 1234h"

    def test_a_long_match_is_truncated(self, ida):
        for index in range(10):
            ida.add_instruction(BASE + index * 2, 2, text=f"nop{index}")
        cells = item_column().value(hit(length=20)).split(" ; ")
        assert cells == [f"nop{index}" for index in range(8)] + ["..."]

    def test_a_data_item_without_a_disassembly_line_is_skipped(self, ida):
        ida.add_data(BASE, length=4)
        ida.add_instruction(BASE + 4, 4, text="add rsp, 1234h")
        assert item_column().value(hit(length=8)) == "add rsp, 1234h"


class TestChooser:
    def test_rows_are_built_from_the_columns(self, ida):
        chooser = ida_search.hit_chooser(
            "Results", ida_search.columns_for(ResultView.ADDRESS), [hit(ea=BASE)]
        )
        chooser.OnInit()
        assert chooser.OnGetSize() == 1
        assert chooser.OnGetLine(0)[0] == hex(BASE)

    def test_the_row_carries_its_address_for_navigation(self, ida):
        chooser = ida_search.hit_chooser(
            "Results", ida_search.columns_for(ResultView.ADDRESS), [hit(ea=0x401234)]
        )
        chooser.OnInit()
        assert chooser.OnGetEA(0) == 0x401234

    def test_a_row_has_one_cell_per_column_plus_the_address(self, ida):
        columns = ida_search.columns_for(ResultView.DETAIL)
        chooser = ida_search.hit_chooser("Results", columns, [hit()])
        chooser.OnInit()
        assert len(chooser.OnGetLine(0)) == len(columns) + 1

    def test_refreshing_rebuilds_the_rows(self, ida):
        chooser = ida_search.hit_chooser(
            "Results", ida_search.columns_for(ResultView.ADDRESS), [hit()]
        )
        chooser.OnInit()
        chooser.hits = [hit(), hit(ea=BASE + 4)]
        chooser.OnRefresh(0)
        assert chooser.OnGetSize() == 2

    def test_an_empty_result_set_is_allowed(self, ida):
        chooser = ida_search.hit_chooser("Results", ida_search.columns_for(ResultView.CODE))
        chooser.OnInit()
        assert chooser.OnGetSize() == 0

    def test_show_hits_opens_a_window_with_the_given_title(self, ida):
        ida_search.show_hits("Byte search results", ResultView.ADDRESS, [hit()])
        (chooser,) = ida.choosers
        assert chooser.title == "Byte search results"
        assert chooser.shown


class TestValToPattern:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (0xFF, "0xff,u8"),
            (0x100, "0x100,u16"),
            (0x10000, "0x10000,u32"),
            (0x1_0000_0000, "0x100000000,u64"),
        ],
    )
    def test_the_width_follows_the_value(self, value, expected):
        assert ida_search.val_to_pattern(value) == expected

    def test_the_result_parses_back_to_the_same_number(self, ida):
        locator = parse.PatternLocator.from_string(ida_search.val_to_pattern(0x1234))
        (candidate,) = locator.to_candidates()
        assert candidate.term.value == 0x1234


class TestDefaultQuery:
    def test_the_cursor_value_seeds_the_query(self, ida):
        assert ida_search.build_default_query(context(cur_value=0x1234)) == "0x1234,u16"

    def test_without_a_cursor_value_the_last_query_is_reused(self, ida):
        assert ida_search.build_default_query(context(), "hello,u") == "hello,u"

    def test_nothing_to_go_on_gives_an_empty_query(self, ida):
        assert ida_search.build_default_query(context()) == ""


class TestSearchParameters:
    def parameters(self, ida, query="aa bb,h"):
        params = ida_search.search_parameters_t()
        params.set_patterns(parse.PatternLocator.from_string(query).to_pattern())
        params.set_range(ida.min_ea, ida.max_ea)
        return params

    def test_a_fresh_object_has_nothing_to_search_for(self):
        assert not ida_search.search_parameters_t().has_patterns()

    def test_search_next_finds_the_following_occurrence(self, ida):
        ida.image = b"\xaa\xbb\x00\x00\xaa\xbb"
        params = self.parameters(ida)
        assert params.search_next(BASE + 1).ea == BASE + 4

    def test_search_next_can_start_on_a_match(self, ida):
        ida.image = b"\xaa\xbb\x00\x00\xaa\xbb"
        params = self.parameters(ida)
        assert params.search_next(BASE).ea == BASE

    def test_search_prev_finds_the_preceding_occurrence(self, ida):
        ida.image = b"\xaa\xbb\x00\x00\xaa\xbb"
        params = self.parameters(ida)
        assert params.search_prev(BASE + 4).ea == BASE

    def test_running_off_the_end_finds_nothing(self, ida):
        ida.image = b"\xaa\xbb"
        params = self.parameters(ida)
        assert params.search_next(BASE + 1) is None

    def test_without_patterns_there_is_nothing_to_find(self, ida):
        ida.image = b"\xaa\xbb"
        assert ida_search.search_parameters_t().search_next(BASE) is None

    def test_resetting_the_range_widens_it_to_the_database(self, ida):
        ida.image = b"\xaa\xbb\x00\x00\xaa\xbb"
        params = self.parameters(ida)
        params.reset_range()
        assert params.search_next(BASE + 1).ea == BASE + 4

    def test_the_string_form_names_the_range_and_pattern_count(self, ida):
        ida.image = b"\xaa\xbb"
        assert "patterns=1" in str(self.parameters(ida))


class TestQuickSearchHandler:
    def test_a_match_opens_a_result_window(self, ida):
        ida.image = b"\x00\xde\xad\xbe\xef"
        ida.answer = "de ad be ef,h"
        handler = ida_search.binary_search_ah_t(ida_search.search_parameters_t())

        assert handler.activate(context()) == 1
        (chooser,) = ida.choosers
        assert chooser.OnGetSize() == 1

    def test_no_match_says_so_instead_of_opening_a_window(self, ida):
        ida.image = b"\x00" * 8
        ida.answer = "de ad be ef,h"
        handler = ida_search.binary_search_ah_t(ida_search.search_parameters_t())

        assert handler.activate(context()) == 0
        assert ida.info_messages == ["Pattern not found"]
        assert ida.choosers == []

    def test_an_empty_query_does_nothing(self, ida):
        ida.answer = ""
        handler = ida_search.binary_search_ah_t(ida_search.search_parameters_t())
        assert handler.activate(context()) == 0
        assert ida.choosers == []

    def test_the_query_is_remembered_for_next_time(self, ida):
        ida.image = b"\xde\xad\xbe\xef"
        ida.answer = "de ad be ef,h"
        handler = ida_search.binary_search_ah_t(ida_search.search_parameters_t())
        handler.activate(context())
        assert handler.last_query == "de ad be ef,h"

    def test_the_patterns_are_handed_to_the_next_prev_state(self, ida):
        ida.image = b"\xde\xad\xbe\xef"
        ida.answer = "de ad be ef,h"
        params = ida_search.search_parameters_t()
        ida_search.binary_search_ah_t(params).activate(context())
        assert params.has_patterns()


class TestNextPrevHandler:
    def prepared(self, ida, direction):
        params = ida_search.search_parameters_t()
        params.set_patterns(parse.PatternLocator.from_string("aa bb,h").to_pattern())
        params.set_range(ida.min_ea, ida.max_ea)
        return ida_search.binary_search_next_ah_t(params, direction)

    def test_next_jumps_to_the_following_match(self, ida):
        ida.image = b"\xaa\xbb\x00\x00\xaa\xbb"
        assert self.prepared(ida, 1).activate(context(cur_ea=BASE)) == 1
        assert ida.jumps == [BASE + 4]

    def test_prev_jumps_backwards(self, ida):
        ida.image = b"\xaa\xbb\x00\x00\xaa\xbb"
        assert self.prepared(ida, -1).activate(context(cur_ea=BASE + 4)) == 1
        assert ida.jumps == [BASE]

    def test_nothing_more_to_find_reports_it(self, ida):
        ida.image = b"\xaa\xbb"
        assert self.prepared(ida, 1).activate(context(cur_ea=BASE + 1)) == 0
        assert ida.info_messages == ["Pattern not found"]

    def test_without_a_previous_search_the_hotkey_is_inert(self, ida):
        handler = ida_search.binary_search_next_ah_t(ida_search.search_parameters_t())
        assert handler.activate(context(cur_ea=BASE)) == 0

    def test_an_unknown_direction_is_a_programming_error(self, ida):
        ida.image = b"\xaa\xbb"
        with pytest.raises(ValueError):
            self.prepared(ida, 0).activate(context(cur_ea=BASE))


class _StubForm:
    """Stands in for the modal form so dispatch can be driven headlessly."""

    def __init__(self, pattern, backends_mask, *, ok=1, defined_code_only=False):
        self.pattern = pattern
        self.backends_mask = backends_mask
        self.ok = ok
        self.defined_code_only = defined_code_only
        self.freed = False

    def Compile(self):
        return self, ()

    def Execute(self):
        return self.ok

    def Free(self):
        self.freed = True

    def get_pattern(self):
        return self.pattern

    def get_endian(self):
        return "little"

    def get_backends_mask(self):
        return self.backends_mask

    def get_options_mask(self):
        return 0

    def get_reqmat(self):
        return fake_ida.MMAT_LOCOPT

    def get_cmat(self):
        return fake_ida.CMAT_FINAL

    def get_case_sensitive(self):
        return False

    def get_defined_code_only(self):
        return self.defined_code_only


class TestAdvancedSearchHandler:
    def run(self, monkeypatch, form):
        monkeypatch.setattr(ask_form, "binary_search_form", lambda *a, **k: form)
        return ida_search.advanced_search_ah_t(ida_search.search_parameters_t())

    def test_cancelling_the_form_runs_no_search(self, ida, monkeypatch):
        ida.image = b"\xde\xad\xbe\xef"
        form = _StubForm("de ad be ef,h", 1, ok=0)
        handler = self.run(monkeypatch, form)
        assert handler.activate(context()) == 0
        assert ida.choosers == []
        assert form.freed

    def test_an_empty_pattern_runs_no_search(self, ida, monkeypatch):
        handler = self.run(monkeypatch, _StubForm("", 1))
        assert handler.activate(context()) == 0
        assert ida.choosers == []

    def test_a_byte_search_opens_one_window(self, ida, monkeypatch):
        ida.image = b"\x00\xde\xad\xbe\xef"
        handler = self.run(monkeypatch, _StubForm("de ad be ef,h", 1))
        assert handler.activate(context()) == 1
        (chooser,) = ida.choosers
        assert chooser.title == "Byte search results"

    def test_each_selected_backend_gets_its_own_window(self, ida, monkeypatch):
        ida.image = b"\x34\x12\x00\x00"
        ida.add_function(FUNC_EA, pseudocode=[FakeLine("v1 = 0x1234;")])
        mask = (1 << parse.backend_bit(BYTES_SPEC)) | (
            1 << parse.backend_bit(PSEUDOCODE_SPEC)
        )
        handler = self.run(monkeypatch, _StubForm("0x1234,u32", mask))

        assert handler.activate(context()) == 1
        assert [chooser.title for chooser in ida.choosers] == [
            "Byte search results",
            "Pseudocode results",
        ]

    def test_a_backend_with_no_hits_opens_no_window(self, ida, monkeypatch):
        ida.image = b"\x00" * 8
        ida.add_function(FUNC_EA, pseudocode=[FakeLine("v1 = 0x1234;")])
        mask = (1 << parse.backend_bit(BYTES_SPEC)) | (
            1 << parse.backend_bit(PSEUDOCODE_SPEC)
        )
        handler = self.run(monkeypatch, _StubForm("0x1234,u32", mask))

        handler.activate(context())
        assert [chooser.title for chooser in ida.choosers] == ["Pseudocode results"]

    def test_finding_nothing_at_all_says_so(self, ida, monkeypatch):
        ida.image = b"\x00" * 8
        handler = self.run(monkeypatch, _StubForm("de ad be ef,h", 1))
        assert handler.activate(context()) == 0
        assert ida.info_messages == ["No results found"]

    def test_the_form_state_is_remembered_for_next_time(self, ida, monkeypatch):
        ida.image = b"\xde\xad\xbe\xef"
        handler = self.run(monkeypatch, _StubForm("de ad be ef,h", 1))
        handler.activate(context())
        assert handler.last_query == "de ad be ef,h"
        assert handler.last_backends_mask == 1

    def test_a_byte_search_seeds_the_next_prev_state(self, ida, monkeypatch):
        ida.image = b"\xde\xad\xbe\xef"
        params = ida_search.search_parameters_t()
        monkeypatch.setattr(
            ask_form,
            "binary_search_form",
            lambda *a, **k: _StubForm("de ad be ef,h", 1),
        )
        ida_search.advanced_search_ah_t(params).activate(context())
        assert params.has_patterns()

    def test_a_semantic_only_search_leaves_next_prev_alone(self, ida, monkeypatch):
        ida.add_function(FUNC_EA, pseudocode=[FakeLine("v1 = 0x1234;")])
        params = ida_search.search_parameters_t()
        mask = 1 << parse.backend_bit(PSEUDOCODE_SPEC)
        monkeypatch.setattr(
            ask_form,
            "binary_search_form",
            lambda *a, **k: _StubForm("0x1234,u32", mask),
        )
        ida_search.advanced_search_ah_t(params).activate(context())
        assert not params.has_patterns()

    def instruction_search(self, ida, monkeypatch, *, defined_code_only):
        ida.image = b"\x00" * 16
        ida.add_instruction(BASE, 4, 0x1234)
        ida.add_instruction(BASE + 8, 4, 0x1234, defined=False)
        mask = 1 << parse.backend_bit(INSN_SPEC)
        handler = self.run(
            monkeypatch,
            _StubForm("0x1234,u32", mask, defined_code_only=defined_code_only),
        )
        handler.activate(context())
        (chooser,) = ida.choosers
        return chooser.OnGetSize()

    def test_the_defined_code_option_reaches_the_search(self, ida, monkeypatch):
        assert self.instruction_search(ida, monkeypatch, defined_code_only=True) == 1

    def test_without_the_option_undefined_bytes_are_decoded_too(self, ida, monkeypatch):
        assert self.instruction_search(ida, monkeypatch, defined_code_only=False) == 2


class TestForm:
    def test_every_backend_gets_a_checkbox(self, ida):
        form = ask_form.binary_search_form()
        assert len(form.cBackends.names) == len(BACKENDS)

    def test_hexrays_backends_disappear_without_the_decompiler(self, ida):
        ida.has_hexrays = False
        form = ask_form.binary_search_form()
        assert len(form.cBackends.names) == len(
            [spec for spec in BACKENDS if not spec.requires_hexrays]
        )

    def test_every_backend_label_reaches_the_template(self, ida):
        form = ask_form.binary_search_form()
        for spec in BACKENDS:
            assert spec.form_label in form.template

    def test_backend_options_reach_the_template(self, ida):
        form = ask_form.binary_search_form()
        for spec in BACKENDS:
            if spec.option_label:
                assert spec.option_label in form.template

    def test_the_selection_mask_survives_a_round_trip(self, ida):
        mask = (1 << parse.backend_bit(BYTES_SPEC)) | (
            1 << parse.backend_bit(CTREE_SPEC)
        )
        form = ask_form.binary_search_form(backends_mask=mask)
        assert form.get_backends_mask() == mask

    def test_a_hexrays_selection_is_dropped_without_the_decompiler(self, ida):
        ida.has_hexrays = False
        mask = (1 << parse.backend_bit(BYTES_SPEC)) | (
            1 << parse.backend_bit(CTREE_SPEC)
        )
        form = ask_form.binary_search_form(backends_mask=mask)
        assert form.get_backends_mask() == 1 << parse.backend_bit(BYTES_SPEC)

    def test_the_default_query_reaches_the_input(self, ida):
        form = ask_form.binary_search_form("hello,u")
        assert form.get_pattern() == "hello,u"

    def test_the_endian_choice_reads_back(self, ida):
        form = ask_form.binary_search_form()
        form.cGroup1.value = 1
        assert form.get_endian() == "big"

    def test_the_case_option_reads_back(self, ida):
        assert ask_form.binary_search_form(options_mask=1).get_case_sensitive()
        assert not ask_form.binary_search_form(options_mask=0).get_case_sensitive()

    def test_the_defined_code_option_reads_back(self, ida):
        form = ask_form.binary_search_form(options_mask=ask_form.OPT_DEFINED_CODE)
        assert form.get_defined_code_only()
        assert not form.get_case_sensitive()

    def test_the_two_options_are_independent(self, ida):
        form = ask_form.binary_search_form(options_mask=ask_form.OPTIONS_MASK)
        assert form.get_case_sensitive()
        assert form.get_defined_code_only()

    def test_no_options_are_set_by_default(self, ida):
        form = ask_form.binary_search_form()
        assert form.get_options_mask() == 0
        assert not form.get_defined_code_only()

    def test_the_options_mask_survives_a_round_trip(self, ida):
        form = ask_form.binary_search_form(options_mask=ask_form.OPT_DEFINED_CODE)
        assert form.get_options_mask() == ask_form.OPT_DEFINED_CODE

    def test_the_defined_code_checkbox_reaches_the_template(self, ida):
        assert "chkDefinedCode" in ask_form.binary_search_form().template

    def test_the_requested_maturities_read_back(self, ida):
        form = ask_form.binary_search_form(
            reqmat=fake_ida.MMAT_GLBOPT1, cmat=fake_ida.CMAT_BUILT
        )
        assert form.get_reqmat() == fake_ida.MMAT_GLBOPT1
        assert form.get_cmat() == fake_ida.CMAT_BUILT

    def test_maturity_defaults_are_used_without_hexrays(self, ida):
        ida.has_hexrays = False
        form = ask_form.binary_search_form()
        assert form.get_reqmat() == ask_form.default_reqmat()
        assert form.get_cmat() == ask_form.default_cmat()

    def test_the_preview_lists_the_generated_patterns(self, ida):
        form = ask_form.binary_search_form("de ad be ef,h")
        form.refresh()
        assert "Generated patterns: 1" in form.patterns.value

    def test_the_preview_reports_backend_applicability(self, ida):
        form = ask_form.binary_search_form("de ad be ef,h")
        form.refresh()
        assert "Byte search: yes" in form.patterns.value
        assert "Microcode: N/A" in form.patterns.value

    def test_a_bad_pattern_previews_the_error_instead_of_raising(self, ida):
        form = ask_form.binary_search_form("zz,h")
        form.refresh()
        assert form.patterns.value.startswith("Error:")

    def test_the_init_callback_fills_the_preview(self, ida):
        form = ask_form.binary_search_form("de ad be ef,h")
        assert form.OnFormChange(fake_ida.CB_INIT) == 1
        assert "Pipeline:" in form.patterns.value

    def test_a_callback_failure_is_reported_in_the_preview(self, ida, monkeypatch):
        form = ask_form.binary_search_form("de ad be ef,h")
        monkeypatch.setattr(
            form, "refresh", lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        assert form.OnFormChange(fake_ida.CB_INIT) == 1
        assert "Preview unavailable" in form.patterns.value

    def test_the_encodings_come_from_the_database(self, ida):
        ida.encodings = ["UTF-8", "Shift-JIS"]
        assert ask_form.database_encodings() == ["UTF-8", "Shift-JIS"]

    def test_maturity_choices_are_sorted_by_value(self, ida):
        values = [value for _, value in ask_form.get_cmat_choices()]
        assert values == sorted(values)


class TestGroupResolution:
    def test_a_hit_inside_a_function_belongs_to_that_function(self, ida):
        ida.image = b"\x00" * 0x40
        ida.add_function(FUNC_EA, name="sub_401000", size=0x20)
        key = ida_search._group_of(FUNC_EA + 8)
        assert key == GroupKey(GroupKind.FUNCTION, FUNC_EA, "sub_401000")

    def test_a_hit_outside_any_function_belongs_to_its_segment(self, ida):
        ida.image = b"\x00" * 0x40
        ida.segments = [(BASE, BASE + 0x40, ".rdata")]
        key = ida_search._group_of(BASE + 8)
        assert key == GroupKey(GroupKind.SEGMENT, BASE, ".rdata")

    def test_an_address_in_no_segment_has_no_group(self, ida):
        ida.image = b"\x00" * 0x10
        ida.segments = [(BASE, BASE + 0x10, ".text")]
        assert ida_search._group_of(BASE + 0x1000) is None

    def test_an_unnamed_function_falls_back_to_its_address(self, ida):
        ida.image = b"\x00" * 0x40
        ida.add_function(FUNC_EA, size=0x20)
        assert ida_search._group_of(FUNC_EA).name == hex(FUNC_EA)


class TestRecordingResults:
    def test_a_quick_search_is_recorded(self, ida):
        ida.image = b"\xde\xad\xbe\xef"
        ida.answer = "de ad be ef,h"
        registry = ResultRegistry()
        ida_search.binary_search_ah_t(ida_search.search_parameters_t(), registry).activate(
            context()
        )
        (saved,) = registry.sets
        assert saved.query == "de ad be ef,h"
        assert saved.backend_label == "Byte search"
        assert [hit.ea for hit in saved.hits] == [BASE]

    def test_a_fruitless_search_is_not_recorded(self, ida):
        ida.image = b"\x00" * 8
        ida.answer = "de ad be ef,h"
        registry = ResultRegistry()
        ida_search.binary_search_ah_t(ida_search.search_parameters_t(), registry).activate(
            context()
        )
        assert len(registry) == 0

    def test_an_advanced_search_records_one_set_per_backend(self, ida, monkeypatch):
        ida.image = b"\x34\x12\x00\x00"
        ida.add_function(FUNC_EA, pseudocode=[FakeLine("v1 = 0x1234;")])
        mask = (1 << parse.backend_bit(BYTES_SPEC)) | (
            1 << parse.backend_bit(PSEUDOCODE_SPEC)
        )
        monkeypatch.setattr(
            ask_form,
            "binary_search_form",
            lambda *a, **k: _StubForm("0x1234,u32", mask),
        )
        registry = ResultRegistry()
        ida_search.advanced_search_ah_t(ida_search.search_parameters_t(), registry).activate(
            context()
        )
        assert [saved.backend_label for saved in registry.sets] == [
            BYTES_SPEC.label,
            PSEUDOCODE_SPEC.label,
        ]


class _StubCombineForm:
    """Stands in for the modal combine form."""

    def __init__(self, sets, op=CombineOp.ALL, *, ok=1, selection=None):
        self.sets = tuple(sets)
        self.op = op
        self.ok = ok
        self.selection = self.sets if selection is None else tuple(selection)
        self.freed = False

    def Compile(self):
        return self, ()

    def Execute(self):
        return self.ok

    def Free(self):
        self.freed = True

    def get_selected_sets(self):
        return self.selection

    def get_operation(self):
        return self.op


class TestCombineHandler:
    def prepared(self, ida, monkeypatch, op=CombineOp.ALL, **kwargs):
        """Two searches over a database with two functions and some data.

        ``alpha`` holds both constants, ``beta`` only the second, and the
        first also turns up in ``.rdata`` outside any function.
        """
        ida.image = b"\x00" * 0x3000
        ida.segments = [
            (BASE, BASE + 0x2000, ".text"),
            (BASE + 0x2000, BASE + 0x3000, ".rdata"),
        ]
        ida.add_function(BASE, name="alpha", size=0x1000)
        ida.add_function(BASE + 0x1000, name="beta", size=0x1000)

        registry = ResultRegistry()
        registry.add("A", "Byte search", [hit(ea=BASE + 0x10), hit(ea=BASE + 0x2010)])
        registry.add("B", "Byte search", [hit(ea=BASE + 0x20), hit(ea=BASE + 0x1010)])

        form = _StubCombineForm(registry.sets, op, **kwargs)
        monkeypatch.setattr(ask_form, "combine_results_form", lambda *a, **k: form)
        return ida_search.combine_ah_t(registry), form

    def test_fewer_than_two_searches_explains_itself(self, ida):
        registry = ResultRegistry()
        registry.add("A", "Byte search", [hit()])
        assert ida_search.combine_ah_t(registry).activate(context()) == 0
        assert "at least two searches" in ida.info_messages[0]
        assert ida.choosers == []

    def test_cancelling_the_form_shows_nothing(self, ida, monkeypatch):
        handler, form = self.prepared(ida, monkeypatch, ok=0)
        assert handler.activate(context()) == 0
        assert ida.choosers == []
        assert form.freed

    def test_the_intersection_lists_only_the_shared_function(self, ida, monkeypatch):
        handler, _ = self.prepared(ida, monkeypatch, CombineOp.ALL)
        assert handler.activate(context()) == 1
        (chooser,) = ida.choosers
        assert [row[0] for row in chooser.items] == ["alpha"]

    def test_the_union_lists_functions_and_the_data_segment(self, ida, monkeypatch):
        handler, _ = self.prepared(ida, monkeypatch, CombineOp.ANY)
        handler.activate(context())
        (chooser,) = ida.choosers
        assert [row[0] for row in chooser.items] == ["alpha", "beta", "(.rdata)"]

    def test_each_row_counts_the_hits_of_every_set(self, ida, monkeypatch):
        handler, _ = self.prepared(ida, monkeypatch, CombineOp.ALL)
        handler.activate(context())
        (chooser,) = ida.choosers
        # Group, address, count for #1, count for #2, total, then the EA.
        assert chooser.items[0][2:5] == ["1", "1", "2"]

    def test_the_title_names_the_operation_and_the_sets(self, ida, monkeypatch):
        handler, _ = self.prepared(ida, monkeypatch, CombineOp.ALL)
        handler.activate(context())
        (chooser,) = ida.choosers
        assert chooser.title == "In all sets: #1, #2"

    def test_an_empty_combination_says_so(self, ida, monkeypatch):
        # Both searches only ever hit alpha, so "first set only" keeps nothing.
        ida.image = b"\x00" * 0x2000
        ida.add_function(BASE, name="alpha", size=0x1000)
        registry = ResultRegistry()
        registry.add("A", "Byte search", [hit(ea=BASE + 0x10)])
        registry.add("B", "Byte search", [hit(ea=BASE + 0x20)])
        form = _StubCombineForm(registry.sets, CombineOp.FIRST_ONLY)
        monkeypatch.setattr(ask_form, "combine_results_form", lambda *a, **k: form)

        assert ida_search.combine_ah_t(registry).activate(context()) == 0
        assert ida.info_messages == ["No group matches: in the first set only"]

    def test_selecting_nothing_says_so(self, ida, monkeypatch):
        handler, _ = self.prepared(ida, monkeypatch, selection=())
        assert handler.activate(context()) == 0
        assert ida.info_messages == ["No result sets were selected"]

    def test_a_row_navigates_to_its_group(self, ida, monkeypatch):
        handler, _ = self.prepared(ida, monkeypatch, CombineOp.ALL)
        handler.activate(context())
        (chooser,) = ida.choosers
        assert chooser.OnGetEA(0) == BASE

    def test_opening_a_row_lists_that_group_s_hits(self, ida, monkeypatch):
        handler, _ = self.prepared(ida, monkeypatch, CombineOp.ALL)
        handler.activate(context())
        groups = ida.choosers[0]
        groups.OnSelectLine(0)
        drilldown = ida.choosers[-1]
        assert drilldown.title == "Hits in alpha"
        assert [row[1] for row in drilldown.items] == [
            hex(BASE + 0x10),
            hex(BASE + 0x20),
        ]

    def test_the_drilldown_names_the_search_each_hit_came_from(self, ida, monkeypatch):
        handler, _ = self.prepared(ida, monkeypatch, CombineOp.ALL)
        handler.activate(context())
        ida.choosers[0].OnSelectLine(0)
        drilldown = ida.choosers[-1]
        assert [row[0] for row in drilldown.items] == ["#1 A", "#2 B"]

    def test_the_drilldown_navigates_to_the_hit(self, ida, monkeypatch):
        handler, _ = self.prepared(ida, monkeypatch, CombineOp.ALL)
        handler.activate(context())
        ida.choosers[0].OnSelectLine(0)
        assert ida.choosers[-1].OnGetEA(0) == BASE + 0x10


class TestClearResultsHandler:
    def test_clearing_forgets_every_set(self, ida):
        registry = ResultRegistry()
        registry.add("A", "Byte search", [hit()])
        registry.add("B", "Byte search", [hit()])
        assert ida_search.clear_results_ah_t(registry).activate(context()) == 1
        assert len(registry) == 0
        assert ida.info_messages == ["Forgot 2 recorded search result set(s)"]


class TestCombineForm:
    def sets(self, count=2):
        registry = ResultRegistry()
        for number in range(count):
            registry.add(f"query{number}", "Byte search", [hit()])
        return tuple(registry.sets)

    def test_every_set_gets_a_checkbox(self, ida):
        form = ask_form.combine_results_form(self.sets(3))
        assert len(form.cSets.names) == 3

    def test_every_operation_gets_a_radio_button(self, ida):
        form = ask_form.combine_results_form(self.sets())
        assert len(form.cOperation.names) == len(ask_form.COMBINE_OPERATIONS)

    def test_the_two_most_recent_sets_are_preselected(self, ida):
        form = ask_form.combine_results_form(self.sets(3))
        assert [result.query for result in form.get_selected_sets()] == [
            "query1",
            "query2",
        ]

    def test_the_selection_reads_back(self, ida):
        form = ask_form.combine_results_form(self.sets(3))
        form.cSets.value = 0b101
        assert [result.query for result in form.get_selected_sets()] == [
            "query0",
            "query2",
        ]

    def test_the_operation_reads_back(self, ida):
        form = ask_form.combine_results_form(self.sets())
        form.cOperation.value = 1
        assert form.get_operation() is CombineOp.ANY

    def test_intersection_is_the_default_operation(self, ida):
        assert ask_form.combine_results_form(self.sets()).get_operation() is (
            CombineOp.ALL
        )

    def row_label(self, form, field: str) -> str:
        """The label part of the template row carrying *field*."""
        (row,) = [line for line in form.template.splitlines() if field in line]
        return row.removeprefix("<##Result sets##").removesuffix(f":{{{field}}}>")

    def test_a_query_full_of_template_characters_cannot_break_the_form(self, ida):
        registry = ResultRegistry()
        registry.add("{41; 42},h <x>:", "Byte search", [hit()])
        registry.add("plain", "Byte search", [hit()])
        form = ask_form.combine_results_form(tuple(registry.sets))
        label = self.row_label(form, "optSet0")
        assert "41; 42" in label
        assert not set(label) & set("<>{}#:")

    def test_a_very_long_query_is_shortened(self, ida):
        registry = ResultRegistry()
        registry.add("A" * 200, "Byte search", [hit()])
        registry.add("plain", "Byte search", [hit()])
        form = ask_form.combine_results_form(tuple(registry.sets))
        label = self.row_label(form, "optSet0")
        assert len(label) == ask_form.COMBINE_LABEL_LIMIT
        assert label.endswith("...")


class TestPluginRegistration:
    def test_the_manifest_version_is_exposed(self):
        assert ida_search.PLUGIN_VERSION

    def test_the_plugin_does_not_outlive_the_database(self):
        # Recorded results are scoped by the plugin's lifetime rather than by
        # a database token, which only holds while PLUGIN_FIX stays off.
        assert not ida_search.BinarySearchPlugin.flags & fake_ida.PLUGIN_FIX

    def test_a_fresh_plugin_has_recorded_nothing(self, ida):
        instance = ida_search.BinarySearchPlugin()
        instance.init()
        assert len(instance.registry) == 0
        instance.term()

    def test_init_registers_every_hotkey_action(self, ida):
        instance = ida_search.BinarySearchPlugin()
        assert instance.init() == fake_ida.PLUGIN_KEEP
        registered = set(fake_ida.REGISTERED_ACTIONS)
        assert {
            instance.search_bytes_action_name,
            instance.search_next_action_name,
            instance.search_prev_action_name,
            instance.search_advanced_action_name,
            instance.combine_action_name,
            instance.clear_results_action_name,
        } <= registered
        instance.term()

    def test_the_searches_and_the_combine_share_one_registry(self, ida):
        instance = ida_search.BinarySearchPlugin()
        instance.init()
        handlers = [
            fake_ida.REGISTERED_ACTIONS[name].handler
            for name in (
                instance.search_bytes_action_name,
                instance.search_advanced_action_name,
                instance.combine_action_name,
            )
        ]
        assert {id(handler.registry) for handler in handlers} == {id(instance.registry)}
        instance.term()

    def test_term_unregisters_what_init_registered(self, ida):
        instance = ida_search.BinarySearchPlugin()
        instance.init()
        instance.term()
        assert instance.search_bytes_action_name not in fake_ida.REGISTERED_ACTIONS


if __name__ == "__main__":
    pytest.main([__file__])
