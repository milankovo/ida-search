"""Tests for the shared Hex-Rays function sweep.

The point of the sweep is that selecting microcode, ctree and pseudocode
together costs one decompilation per function rather than three, and that one
function failing does not abandon the rest of the database.  Both are asserted
here against the fake decompiler in ``fake_ida.py``.

Targets IDA 9.x.
"""

from __future__ import annotations

import pytest

from idasearch import parse
from idasearch.backend import (
    BACKENDS,
    BackendOptions,
    CTreeVisitor,
    FunctionContext,
    MicrocodeVisitor,
    Progress,
    PseudocodeVisitor,
    TemporaryFailure,
    search_ctree,
    search_microcode,
    search_pseudocode,
    sweep_functions,
)
from idasearch.model import SearchBackend

import fake_ida
from fake_ida import (
    CMAT_BUILT,
    CMAT_FINAL,
    FakeCInsn,
    FakeExpr,
    FakeLine,
    FakeMop,
    cit_switch,
    cot_fnum,
    cot_num,
    cot_obj,
    cot_str,
)


BYTES_SPEC, INSN_SPEC, MICROCODE_SPEC, CTREE_SPEC, PSEUDOCODE_SPEC = BACKENDS

FUNC_EA = 0x401000
OTHER_EA = 0x402000


def terms(query: str, spec=MICROCODE_SPEC, **kwargs):
    return parse.PatternLocator.from_string(query, **kwargs).term_set_for(spec)


class TestFunctionContext:
    def test_microcode_is_generated_once(self, ida):
        ida.add_function(FUNC_EA)
        ctx = FunctionContext(FUNC_EA, BackendOptions())
        assert ctx.microcode() is ctx.microcode()

    def test_decompilation_happens_once(self, ida):
        ida.add_function(FUNC_EA)
        ctx = FunctionContext(FUNC_EA, BackendOptions())
        assert ctx.cfunc() is ctx.cfunc()

    def test_a_missing_function_yields_no_microcode(self, ida):
        ctx = FunctionContext(FUNC_EA, BackendOptions())
        assert ctx.microcode() is None

    def test_a_failed_microcode_generation_is_remembered(self, ida):
        ida.add_function(FUNC_EA, microcode_fails=True)
        ctx = FunctionContext(FUNC_EA, BackendOptions())
        assert ctx.microcode() is None
        assert ctx.microcode() is None

    def test_the_requested_maturity_reaches_the_decompiler(self, ida):
        ida.add_function(FUNC_EA)
        ctx = FunctionContext(FUNC_EA, BackendOptions(reqmat=fake_ida.MMAT_GLBOPT1))
        assert ctx.microcode().reqmat == fake_ida.MMAT_GLBOPT1

    def test_without_a_requested_maturity_the_default_is_used(self, ida):
        ida.add_function(FUNC_EA)
        ctx = FunctionContext(FUNC_EA, BackendOptions())
        assert ctx.microcode().reqmat == fake_ida.MMAT_LOCOPT


class TestMicrocodeVisitor:
    def test_finds_a_constant_operand(self, ida):
        ida.add_function(
            FUNC_EA, mops=[FakeMop(value=0x1234, ea=FUNC_EA + 4, text="#0x1234")]
        )
        hits = list(search_microcode(terms("0x1234,u32")))
        assert [(hit.ea, hit.backend) for hit in hits] == [
            (FUNC_EA + 4, SearchBackend.MICROCODE)
        ]

    def test_the_operand_text_becomes_the_detail(self, ida):
        ida.add_function(
            FUNC_EA, mops=[FakeMop(value=0x1234, ea=FUNC_EA, text="#0x1234.4")]
        )
        (hit,) = list(search_microcode(terms("0x1234,u32")))
        assert hit.detail == "#0x1234.4"

    def test_finds_a_global_address(self, ida):
        ida.add_function(FUNC_EA, mops=[FakeMop(g=0x1234, ea=FUNC_EA)])
        assert len(list(search_microcode(terms("0x1234,u32")))) == 1

    def test_finds_a_call_target(self, ida):
        ida.add_function(FUNC_EA, mops=[FakeMop(callee=0x1234, ea=FUNC_EA)])
        assert len(list(search_microcode(terms("0x1234,u32")))) == 1

    def test_finds_a_helper_name(self, ida):
        ida.add_function(FUNC_EA, mops=[FakeMop(helper="__readfsqword", ea=FUNC_EA)])
        assert len(list(search_microcode(terms("readfsqword,u")))) == 1

    def test_finds_a_string_operand(self, ida):
        ida.add_function(FUNC_EA, mops=[FakeMop(cstr="hello world", ea=FUNC_EA)])
        assert len(list(search_microcode(terms("hello,u")))) == 1

    def test_finds_a_float_operand(self, ida):
        ida.add_function(FUNC_EA, mops=[FakeMop(fpc=2.5, ea=FUNC_EA)])
        assert len(list(search_microcode(terms("2.5,f64")))) == 1

    def test_a_non_matching_operand_is_not_a_hit(self, ida):
        ida.add_function(FUNC_EA, mops=[FakeMop(value=0x9999, ea=FUNC_EA)])
        assert list(search_microcode(terms("0x1234,u32"))) == []

    def test_an_operand_without_an_address_is_attributed_to_the_function(self, ida):
        ida.add_function(FUNC_EA, mops=[FakeMop(value=0x1234)])
        (hit,) = list(search_microcode(terms("0x1234,u32")))
        assert hit.ea == FUNC_EA

    def test_a_function_without_microcode_is_skipped(self, ida):
        ida.add_function(FUNC_EA, microcode_fails=True)
        assert list(search_microcode(terms("0x1234,u32"))) == []


class TestCTreeVisitor:
    def test_finds_a_number_node(self, ida):
        ida.add_function(FUNC_EA, exprs=[FakeExpr(cot_num, ea=FUNC_EA + 8, num=0x1234)])
        (hit,) = list(search_ctree(terms("0x1234,u32", CTREE_SPEC)))
        assert (hit.ea, hit.detail) == (FUNC_EA + 8, "num 0x1234")

    def test_finds_an_object_address(self, ida):
        ida.add_function(FUNC_EA, exprs=[FakeExpr(cot_obj, ea=FUNC_EA, obj_ea=0x1234)])
        (hit,) = list(search_ctree(terms("0x1234,u32", CTREE_SPEC)))
        assert hit.detail == "obj_ea 0x1234"

    def test_finds_a_string_literal(self, ida):
        ida.add_function(
            FUNC_EA, exprs=[FakeExpr(cot_str, ea=FUNC_EA, string="hello world")]
        )
        (hit,) = list(search_ctree(terms("hello,u", CTREE_SPEC)))
        assert hit.detail == 'str "hello world"'

    def test_finds_an_object_by_name(self, ida):
        ida.names[0x4050] = "g_config"
        ida.add_function(FUNC_EA, exprs=[FakeExpr(cot_obj, ea=FUNC_EA, obj_ea=0x4050)])
        (hit,) = list(search_ctree(terms("config,u", CTREE_SPEC)))
        assert hit.detail == "obj g_config"

    def test_finds_a_float_literal(self, ida):
        ida.add_function(FUNC_EA, exprs=[FakeExpr(cot_fnum, ea=FUNC_EA, fpc=2.5)])
        (hit,) = list(search_ctree(terms("2.5,f64", CTREE_SPEC)))
        assert hit.detail == "fnum 2.5"

    def test_finds_a_switch_case_label(self, ida):
        ida.add_function(
            FUNC_EA, insns=[FakeCInsn(cit_switch, ea=FUNC_EA, cases=[[0x1234]])]
        )
        (hit,) = list(search_ctree(terms("0x1234,u32", CTREE_SPEC)))
        assert hit.detail == "switch case 0x1234"

    def test_an_expression_without_an_address_borrows_its_parents(self, ida):
        parent = FakeExpr(cot_num, ea=FUNC_EA + 0x20)
        ida.add_function(FUNC_EA, exprs=[FakeExpr(cot_num, num=0x1234, parent=parent)])
        (hit,) = list(search_ctree(terms("0x1234,u32", CTREE_SPEC)))
        assert hit.ea == FUNC_EA + 0x20

    def test_an_orphan_expression_falls_back_to_the_function(self, ida):
        ida.add_function(FUNC_EA, exprs=[FakeExpr(cot_num, num=0x1234)])
        (hit,) = list(search_ctree(terms("0x1234,u32", CTREE_SPEC)))
        assert hit.ea == FUNC_EA


class TestPseudocodeVisitor:
    def test_finds_a_substring_in_a_line(self, ida):
        ida.add_function(
            FUNC_EA,
            pseudocode=[FakeLine("int v1;"), FakeLine('strcpy(dst, "hello");')],
        )
        (hit,) = list(search_pseudocode(terms("hello,u", PSEUDOCODE_SPEC)))
        assert (hit.ea, hit.line_number) == (FUNC_EA, 1)

    def test_the_whole_line_becomes_the_detail(self, ida):
        ida.add_function(FUNC_EA, pseudocode=[FakeLine("v1 = 0x1234;")])
        (hit,) = list(search_pseudocode(terms("0x1234,u32", PSEUDOCODE_SPEC)))
        assert hit.detail == "v1 = 0x1234;"

    def test_every_matching_line_is_reported(self, ida):
        ida.add_function(
            FUNC_EA, pseudocode=[FakeLine("a = 0x1234;"), FakeLine("b = 0x1234;")]
        )
        hits = list(search_pseudocode(terms("0x1234,u32", PSEUDOCODE_SPEC)))
        assert [hit.line_number for hit in hits] == [0, 1]

    def test_an_undecompilable_function_yields_nothing(self, ida):
        ida.add_function(FUNC_EA, decompile_fails=True)
        with pytest.raises(RuntimeError):
            list(
                PseudocodeVisitor(terms("x,u", PSEUDOCODE_SPEC)).visit(
                    FunctionContext(FUNC_EA, BackendOptions())
                )
            )


class TestSweep:
    def test_one_decompilation_serves_ctree_and_pseudocode(self, ida):
        for ea in (FUNC_EA, OTHER_EA):
            ida.add_function(
                ea,
                exprs=[FakeExpr(cot_num, ea=ea, num=0x1234)],
                pseudocode=[FakeLine("v1 = 0x1234;")],
            )
        visitors = [
            CTreeVisitor(terms("0x1234,u32", CTREE_SPEC)),
            PseudocodeVisitor(terms("0x1234,u32", PSEUDOCODE_SPEC)),
        ]
        hits = list(sweep_functions(visitors, BackendOptions(), Progress("sweep")))

        assert {hit.backend for hit in hits} == {
            SearchBackend.CTREE,
            SearchBackend.PSEUDOCODE,
        }
        assert ida.decompile_calls == 2

    def test_microcode_is_generated_once_per_function(self, ida):
        for ea in (FUNC_EA, OTHER_EA):
            ida.add_function(ea, mops=[FakeMop(value=0x1234, ea=ea)])
        visitors = [
            MicrocodeVisitor(terms("0x1234,u32")),
            MicrocodeVisitor(terms("0x1234,u32")),
        ]
        list(sweep_functions(visitors, BackendOptions(), Progress("sweep")))
        assert ida.microcode_calls == 2

    def test_a_microcode_only_sweep_never_decompiles(self, ida):
        ida.add_function(FUNC_EA, mops=[FakeMop(value=0x1234, ea=FUNC_EA)])
        list(search_microcode(terms("0x1234,u32")))
        assert ida.decompile_calls == 0

    def test_every_function_is_visited(self, ida):
        for ea in (FUNC_EA, OTHER_EA):
            ida.add_function(ea, pseudocode=[FakeLine("v1 = 0x1234;")])
        hits = list(search_pseudocode(terms("0x1234,u32", PSEUDOCODE_SPEC)))
        assert [hit.ea for hit in hits] == [FUNC_EA, OTHER_EA]

    def test_a_failing_function_does_not_abandon_the_sweep(self, ida):
        ida.add_function(FUNC_EA, decompile_fails=True)
        ida.add_function(OTHER_EA, pseudocode=[FakeLine("v1 = 0x1234;")])

        progress = Progress("sweep")
        visitor = PseudocodeVisitor(terms("0x1234,u32", PSEUDOCODE_SPEC))
        hits = list(sweep_functions([visitor], BackendOptions(), progress))

        assert [hit.ea for hit in hits] == [OTHER_EA]
        assert progress.failures == [f"pseudocode @ {FUNC_EA:#x}"]

    def test_the_failure_shows_up_in_the_title(self, ida):
        ida.add_function(FUNC_EA, decompile_fails=True)
        progress = Progress("sweep")
        list(
            sweep_functions(
                [PseudocodeVisitor(terms("x,u", PSEUDOCODE_SPEC))],
                BackendOptions(),
                progress,
            )
        )
        assert progress.annotate("Pseudocode results") == (
            "Pseudocode results (1 failed)"
        )

    def test_cancelling_stops_between_functions(self, ida):
        for ea in (FUNC_EA, OTHER_EA, 0x403000):
            ida.add_function(ea, pseudocode=[FakeLine("v1 = 0x1234;")])
        ida.cancel_after = 1

        progress = Progress("sweep")
        hits = list(
            sweep_functions(
                [PseudocodeVisitor(terms("0x1234,u32", PSEUDOCODE_SPEC))],
                BackendOptions(),
                progress,
            )
        )
        assert [hit.ea for hit in hits] == [FUNC_EA, OTHER_EA]
        assert progress.cancelled

    def test_no_visitors_means_no_work(self, ida):
        ida.add_function(FUNC_EA)
        assert list(sweep_functions([], BackendOptions(), Progress("sweep"))) == []
        assert ida.wait_boxes == []

    def test_without_hexrays_nothing_is_swept(self, ida):
        ida.has_hexrays = False
        ida.add_function(FUNC_EA, pseudocode=[FakeLine("v1 = 0x1234;")])
        assert list(search_pseudocode(terms("0x1234,u32", PSEUDOCODE_SPEC))) == []


class TestMaturityCapture:
    def test_an_early_maturity_is_captured_through_the_hook(self, ida):
        ida.add_function(
            FUNC_EA,
            exprs=[FakeExpr(cot_num, ea=FUNC_EA, num=0x1234)],
            reached_maturities=(CMAT_BUILT, CMAT_FINAL),
        )
        hits = list(
            sweep_functions(
                [CTreeVisitor(terms("0x1234,u32", CTREE_SPEC))],
                BackendOptions(cmat=CMAT_BUILT),
                Progress("sweep"),
            )
        )
        assert [hit.ea for hit in hits] == [FUNC_EA]

    def test_a_maturity_the_decompiler_never_reaches_is_a_failure(self, ida):
        ida.add_function(
            FUNC_EA,
            exprs=[FakeExpr(cot_num, ea=FUNC_EA, num=0x1234)],
            reached_maturities=(CMAT_FINAL,),
        )
        progress = Progress("sweep")
        hits = list(
            sweep_functions(
                [CTreeVisitor(terms("0x1234,u32", CTREE_SPEC))],
                BackendOptions(cmat=CMAT_BUILT),
                progress,
            )
        )
        assert hits == []
        assert progress.failures == [f"ctree @ {FUNC_EA:#x}"]

    def test_the_hook_is_removed_when_the_sweep_ends(self, ida):
        ida.add_function(FUNC_EA)
        list(
            sweep_functions(
                [CTreeVisitor(terms("0x1234,u32", CTREE_SPEC))],
                BackendOptions(cmat=CMAT_BUILT),
                Progress("sweep"),
            )
        )
        assert fake_ida._HOOKS == []

    def test_the_final_maturity_needs_no_hook(self, ida):
        ida.add_function(FUNC_EA, exprs=[FakeExpr(cot_num, ea=FUNC_EA, num=0x1234)])
        visitor = CTreeVisitor(terms("0x1234,u32", CTREE_SPEC))
        list(sweep_functions([visitor], BackendOptions(cmat=CMAT_FINAL), Progress("s")))
        assert visitor.hook is None
        assert fake_ida._HOOKS == []


class TestTemporaryFailure:
    def test_it_is_an_exception_the_sweep_counts(self, ida):
        ida.add_function(FUNC_EA)

        class Failing:
            backend = SearchBackend.CTREE

            def visit(self, ctx):
                raise TemporaryFailure("nope")

        progress = Progress("sweep")
        assert list(sweep_functions([Failing()], BackendOptions(), progress)) == []
        assert len(progress.failures) == 1


if __name__ == "__main__":
    pytest.main([__file__])
