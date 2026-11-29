"""Convert numeric intervals into compact masked byte patterns."""

from __future__ import annotations

import math
import struct


def _validate_byte_order(byte_order: str) -> None:
    if byte_order not in {"little", "big"}:
        raise ValueError(f"Unsupported byte order: {byte_order!r}")


def _decompose_unsigned(low: int, high: int, bit_width: int) -> list[tuple[int, int]]:
    if low < 0 or high < low or high >= 1 << bit_width:
        raise ValueError("Range does not fit the requested bit width")

    full_mask = (1 << bit_width) - 1
    blocks: list[tuple[int, int]] = []
    current = low
    while current <= high:
        remaining = high - current + 1
        alignment = current & -current
        if current == 0:
            alignment = 1 << bit_width
        size = alignment
        while size > remaining:
            size >>= 1
        wildcard_bits = size.bit_length() - 1
        mask = full_mask ^ ((1 << wildcard_bits) - 1)
        blocks.append((current & mask, mask))
        current += size
    return blocks


def _encode_blocks(
    blocks: list[tuple[int, int]], width: int, byte_order: str
) -> list[tuple[bytes, bytes]]:
    return [
        (
            data.to_bytes(width, byte_order),
            mask.to_bytes(width, byte_order),
        )
        for data, mask in blocks
    ]


def integer_range_patterns(
    low: int,
    high: int,
    *,
    width: int,
    signed: bool,
    byte_order: str,
) -> list[tuple[bytes, bytes]]:
    """Return exact masked patterns covering an inclusive integer interval."""
    if width <= 0:
        raise ValueError("width must be positive")
    _validate_byte_order(byte_order)

    bit_width = width * 8
    if signed:
        minimum = -(1 << (bit_width - 1))
        maximum = (1 << (bit_width - 1)) - 1
    else:
        minimum = 0
        maximum = (1 << bit_width) - 1
    if low < minimum or high > maximum or low > high:
        raise ValueError("Range does not fit the requested integer width")

    modulus = 1 << bit_width
    intervals: list[tuple[int, int]]
    if signed and low < 0 <= high:
        intervals = [(modulus + low, modulus - 1), (0, high)]
    elif signed and high < 0:
        intervals = [(modulus + low, modulus + high)]
    else:
        intervals = [(low, high)]

    blocks = [
        block
        for interval_low, interval_high in intervals
        for block in _decompose_unsigned(interval_low, interval_high, bit_width)
    ]
    return _encode_blocks(blocks, width, byte_order)


def _float_bits(value: float, width: int) -> int:
    if width == 4:
        return int.from_bytes(struct.pack(">f", value), "big")
    if width == 8:
        return int.from_bytes(struct.pack(">d", value), "big")
    raise ValueError("Floating-point width must be 4 or 8 bytes")


def _is_negative(value: float) -> bool:
    return math.copysign(1.0, value) < 0


def float_range_patterns(
    low: float,
    high: float,
    *,
    width: int,
    byte_order: str,
) -> list[tuple[bytes, bytes]]:
    """Return masked IEEE-754 patterns covering an inclusive float interval."""
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError("Floating-point range bounds must be finite")
    if low > high:
        raise ValueError("Floating-point range low must be <= high")
    _validate_byte_order(byte_order)

    bit_width = width * 8
    sign_bit = 1 << (bit_width - 1)
    low_bits = _float_bits(low, width)
    high_bits = _float_bits(high, width)
    low_negative = _is_negative(low)
    high_negative = _is_negative(high)

    if low_negative and high_negative:
        intervals = [(high_bits, low_bits)]
    elif not low_negative and not high_negative:
        intervals = [(low_bits, high_bits)]
    else:
        intervals = [(sign_bit, low_bits), (0, high_bits)]

    blocks = [
        block
        for interval_low, interval_high in intervals
        for block in _decompose_unsigned(interval_low, interval_high, bit_width)
    ]
    return _encode_blocks(blocks, width, byte_order)
