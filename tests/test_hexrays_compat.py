"""Tests for the private-SWIG-attribute accessors.

These run outside IDA against duck-typed fakes shaped like the Hex-Rays
objects, which is the whole point of keeping the accessors in one module:
the fragile attribute reads are the only thing being asserted.
"""

from __future__ import annotations

from idasearch import hexrays_compat


class FakeNumber:
    def __init__(self, value):
        self._value = value


class FakeExpr:
    def __init__(self, *, n=None, obj_ea=None, numval=None, fpc=None):
        self.n = n
        self.obj_ea = obj_ea
        self.fpc = fpc
        self._numval = numval

    def numval(self):
        return self._numval


class TestIterNumericValues:
    def test_reads_the_private_num_value_first(self):
        expr = FakeExpr(n=FakeNumber(0x848), numval=0x848)
        assert list(hexrays_compat.iter_numeric_values(expr)) == [0x848]

    def test_collects_every_surface_and_deduplicates(self):
        expr = FakeExpr(n=FakeNumber(0x848), numval=0x849, obj_ea=0x401000)
        assert list(hexrays_compat.iter_numeric_values(expr)) == [
            0x848,
            0x849,
            0x401000,
        ]

    def test_falls_back_to_numval(self):
        assert list(hexrays_compat.iter_numeric_values(FakeExpr(numval=0x848))) == [
            0x848
        ]

    def test_skips_an_unusable_numval(self):
        expr = FakeExpr(numval=None, obj_ea=0x401000)
        assert list(hexrays_compat.iter_numeric_values(expr)) == [0x401000]

    def test_an_expression_with_no_numbers_yields_nothing(self):
        assert list(hexrays_compat.iter_numeric_values(FakeExpr())) == []


class TestFloatValue:
    def test_reads_the_private_float_attribute(self):
        class FakeFnum:
            _float = 2.5

        class FakeFpc:
            fnum = FakeFnum()

        assert hexrays_compat.float_value(FakeExpr(fpc=FakeFpc())) == 2.5

    def test_missing_fpc_is_not_an_error(self):
        assert hexrays_compat.float_value(FakeExpr()) is None

    def test_fnum_without_the_private_attribute_is_not_an_error(self):
        class FakeFpc:
            fnum = object()

        assert hexrays_compat.float_value(FakeExpr(fpc=FakeFpc())) is None


class TestSwitch:
    def test_reads_cswitch_directly(self):
        class FakeInsn:
            cswitch = "payload"

        assert hexrays_compat.switch_payload(FakeInsn()) == "payload"

    def test_falls_back_to_to_specific_type(self):
        class Specific:
            cswitch = "payload"

        class FakeInsn:
            to_specific_type = Specific()

        assert hexrays_compat.switch_payload(FakeInsn()) == "payload"

    def test_no_switch_is_not_an_error(self):
        assert hexrays_compat.switch_payload(object()) is None

    def test_iterates_case_labels_in_order(self):
        class FakeCase:
            def __init__(self, values):
                self.values = values

        class FakeSwitch:
            def __init__(self, cases):
                self.cases = cases

        switch = FakeSwitch([FakeCase([1, 2]), FakeCase([7]), FakeCase([])])
        assert list(hexrays_compat.iter_switch_case_values(switch)) == [1, 2, 7]

    def test_none_switch_yields_nothing(self):
        assert list(hexrays_compat.iter_switch_case_values(None)) == []
