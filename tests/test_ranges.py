from __future__ import annotations

import math
import struct

import pytest

from idasearch.backend import (
    ByteSearchBackend,
    CTreeBackend,
    Endian,
    MicrocodeBackend,
)
from idasearch.ir import FloatRangeTerm, FloatTerm, NumberTerm, RangeTerm
from idasearch.model import SearchCandidate, SearchMeaning
from idasearch.range_patterns import float_range_patterns, integer_range_patterns


def candidate(term, name: str = "Range") -> SearchCandidate:
    return SearchCandidate(term, SearchMeaning("test", name))


def pattern_matches(data: bytes, pattern_data: bytes, mask: bytes) -> bool:
    return all(
        (actual & mask_byte) == expected
        for actual, expected, mask_byte in zip(data, pattern_data, mask)
    )


def integer_matches(
    value: int,
    patterns: list[tuple[bytes, bytes]],
    *,
    width: int,
    signed: bool,
    byte_order: str,
) -> bool:
    encoded = value.to_bytes(width, byte_order, signed=signed)
    return any(pattern_matches(encoded, data, mask) for data, mask in patterns)


class TestSearchMeaningTransformations:
    def test_transformation_trail_preserves_representation(self):
        meaning = (
            SearchMeaning("text", "Text", representation="UTF-16LE")
            .with_transformation("URL encoded")
            .with_transformation("Base64 standard, alignment 1")
        )

        assert meaning.representation == "UTF-16LE"
        assert meaning.transformations == (
            "URL encoded",
            "Base64 standard, alignment 1",
        )
        assert (
            meaning.display()
            == "Text (UTF-16LE → URL encoded → Base64 standard, alignment 1)"
        )

    def test_empty_transformation_is_rejected(self):
        with pytest.raises(ValueError, match="transformation"):
            SearchMeaning("text", "Text").with_transformation(" ")


class TestTypedRangeIR:
    def test_legacy_range_defaults_to_semantic_only(self):
        term = RangeTerm(10, 20)

        assert term.width is None
        assert term.signed is False
        assert term.byte_orders is None

    def test_exact_terms_can_fix_byte_order(self):
        number = NumberTerm(42, 4, False, byte_orders=("big",))
        floating = FloatTerm(2.5, 8, byte_orders=("little",))

        assert number.byte_orders == ("big",)
        assert floating.byte_orders == ("little",)

    def test_float_range_carries_width_and_byte_order(self):
        term = FloatRangeTerm(1.25, 3.5, width=8, byte_orders=("little",))

        assert term.low == 1.25
        assert term.high == 3.5
        assert term.width == 8


class TestIntegerRangePatterns:
    @pytest.mark.parametrize("byte_order", ["little", "big"])
    def test_unsigned_interval_has_exact_coverage(self, byte_order):
        patterns = integer_range_patterns(
            10, 37, width=2, signed=False, byte_order=byte_order
        )

        assert len(patterns) < 28
        for value in range(0, 50):
            assert integer_matches(
                value,
                patterns,
                width=2,
                signed=False,
                byte_order=byte_order,
            ) is (10 <= value <= 37)

    @pytest.mark.parametrize("byte_order", ["little", "big"])
    def test_signed_interval_crossing_zero_has_exact_coverage(self, byte_order):
        patterns = integer_range_patterns(
            -7, 9, width=1, signed=True, byte_order=byte_order
        )

        for value in range(-128, 128):
            assert integer_matches(
                value,
                patterns,
                width=1,
                signed=True,
                byte_order=byte_order,
            ) is (-7 <= value <= 9)

    def test_full_byte_range_collapses_to_one_wildcard(self):
        assert integer_range_patterns(
            0, 255, width=1, signed=False, byte_order="little"
        ) == [(b"\x00", b"\x00")]

    def test_out_of_width_range_is_rejected(self):
        with pytest.raises(ValueError, match="fit"):
            integer_range_patterns(0, 256, width=1, signed=False, byte_order="little")


class TestFloatRangePatterns:
    @pytest.mark.parametrize("byte_order", ["little", "big"])
    def test_positive_double_interval_covers_endpoints_and_middle(self, byte_order):
        patterns = float_range_patterns(1.25, 3.5, width=8, byte_order=byte_order)

        def matches(value: float) -> bool:
            fmt = "<d" if byte_order == "little" else ">d"
            encoded = struct.pack(fmt, value)
            return any(pattern_matches(encoded, data, mask) for data, mask in patterns)

        assert matches(1.25)
        assert matches(2.0)
        assert matches(3.5)
        assert not matches(math.nextafter(1.25, -math.inf))
        assert not matches(math.nextafter(3.5, math.inf))

    def test_negative_and_zero_crossing_float_intervals(self):
        negative = float_range_patterns(-3.5, -1.25, width=8, byte_order="little")
        crossing = float_range_patterns(-1.0, 1.0, width=8, byte_order="little")

        def matches(value: float, patterns) -> bool:
            encoded = struct.pack("<d", value)
            return any(pattern_matches(encoded, data, mask) for data, mask in patterns)

        assert matches(-2.0, negative)
        assert not matches(-4.0, negative)
        assert matches(-0.5, crossing)
        assert matches(0.0, crossing)
        assert matches(0.5, crossing)
        assert not matches(2.0, crossing)

    def test_non_finite_float_bounds_are_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            float_range_patterns(0.0, math.inf, width=8, byte_order="little")


class TestRangeBackendIntegration:
    def test_fixed_number_order_overrides_search_endian(self):
        term = NumberTerm(0x1234, 2, False, byte_orders=("big",))
        [pattern] = ByteSearchBackend().emit(candidate(term), Endian.LITTLE, [])

        assert pattern.data == b"\x12\x34"
        assert pattern.meanings[0].representation == "big-endian"

    def test_typed_integer_range_emits_masked_patterns(self):
        term = RangeTerm(
            0x1000,
            0x10FF,
            width=2,
            signed=False,
            byte_orders=("big",),
        )
        patterns = ByteSearchBackend().emit(candidate(term), Endian.LITTLE, [])

        assert len(patterns) == 1
        assert patterns[0].data == b"\x10\x00"
        assert patterns[0].mask == b"\xff\x00"
        assert patterns[0].strict_mask is False

    def test_legacy_range_still_has_no_byte_patterns(self):
        assert (
            ByteSearchBackend().emit(candidate(RangeTerm(10, 20)), Endian.LITTLE, [])
            == []
        )

    def test_float_range_matches_microcode_and_ctree_values(self):
        term = FloatRangeTerm(1.25, 3.5, 8)
        search_candidate = candidate(term)
        micro = MicrocodeBackend().emit(search_candidate)
        ctree = CTreeBackend().emit(search_candidate)

        assert micro is not None
        assert ctree is not None
        assert micro.floats(2.0)
        assert not micro.floats(4.0)
        assert ctree.floats(2.0)
        assert not ctree.floats(4.0)
