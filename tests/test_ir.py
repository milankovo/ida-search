"""Tests for the IR term nodes.

The IR is the contract between the frontend parsers and the backends:
every term is a frozen value object, so a parsed query can be shared
between backends without any of them being able to disturb another.
"""

from __future__ import annotations

import pytest

from idasearch.ir import (
    SearchTerm,
    NumberTerm,
    TextTerm,
    BytesTerm,
    FloatTerm,
    RangeTerm,
)


class TestIRNodes:
    def test_number_term_frozen(self):
        t = NumberTerm(value=256, width=4, signed=True)
        assert t.value == 256
        assert t.width == 4
        assert t.signed is True
        with pytest.raises(AttributeError):
            t.value = 0

    def test_text_term_frozen(self):
        t = TextTerm(text="hello", encoding="ascii+latin1")
        assert t.text == "hello"
        assert t.encoding == "ascii+latin1"
        with pytest.raises(AttributeError):
            t.text = "x"

    def test_text_term_default_encoding(self):
        t = TextTerm(text="abc")
        assert t.encoding is None

    def test_bytes_term_frozen(self):
        t = BytesTerm(data=b"\xde\xad", mask=b"\xff\xff")
        assert t.data == b"\xde\xad"
        assert t.mask == b"\xff\xff"
        assert t.strict_mask is False

    def test_bytes_term_no_mask(self):
        t = BytesTerm(data=b"\x90")
        assert t.mask is None

    def test_float_term_frozen(self):
        t = FloatTerm(value=2.5, width=4)
        assert t.value == 2.5
        assert t.width == 4
        with pytest.raises(AttributeError):
            t.width = 8

    def test_range_term_frozen(self):
        t = RangeTerm(low=100, high=200)
        assert t.low == 100
        assert t.high == 200
        with pytest.raises(AttributeError):
            t.low = 0

    def test_all_are_search_terms(self):
        for node in [
            NumberTerm(1, 1, False),
            TextTerm("x"),
            BytesTerm(b"\x00"),
            FloatTerm(1.0, 4),
            RangeTerm(0, 10),
        ]:
            assert isinstance(node, SearchTerm)


if __name__ == "__main__":
    pytest.main([__file__])
