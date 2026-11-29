"""Post-representation byte transforms for search pipelines."""

from __future__ import annotations

import base64
from urllib.parse import quote_from_bytes

from .backend import Pattern


class TransformSpec:
    """Base class for a concrete byte-pattern transformation."""

    aliases: tuple[str, ...]
    name: str
    accepts_exact: bool = True
    produces_masked: bool = False
    must_be_terminal: bool = False
    empty_error: str | None = None

    @classmethod
    def apply(cls, pattern: Pattern) -> list[Pattern]:
        raise NotImplementedError


_TRANSFORMS: dict[str, type[TransformSpec]] = {}


def register_transform(transform: type[TransformSpec]) -> None:
    if not transform.aliases:
        raise ValueError("Transform must define at least one alias")
    for alias in transform.aliases:
        if not alias or "|" in alias or "," in alias:
            raise ValueError(f"Invalid transform alias: {alias!r}")
        existing = _TRANSFORMS.get(alias)
        if existing is not None and existing is not transform:
            raise ValueError(f"Transform alias {alias!r} is already registered")
    for alias in transform.aliases:
        _TRANSFORMS[alias] = transform


def unregister_transform(transform: type[TransformSpec]) -> None:
    for alias in transform.aliases:
        if _TRANSFORMS.get(alias) is transform:
            del _TRANSFORMS[alias]


def get_transform(alias: str) -> type[TransformSpec] | None:
    return _TRANSFORMS.get(alias)


def list_transforms() -> tuple[type[TransformSpec], ...]:
    seen: list[type[TransformSpec]] = []
    for transform in _TRANSFORMS.values():
        if transform not in seen:
            seen.append(transform)
    return tuple(seen)


def _transformed_pattern(
    source: Pattern,
    data: bytes,
    label: str,
    *,
    mask: bytes | None = None,
) -> Pattern:
    return Pattern(
        data=data,
        mask=mask,
        strict_mask=False,
        meanings=tuple(
            meaning.with_transformation(label) for meaning in source.meanings
        ),
    )


_STANDARD_ALPHABET = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
_URLSAFE_ALPHABET = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


def _base64_embedded_pattern(
    source: bytes, alignment: int, alphabet: bytes
) -> tuple[bytes, bytes | None]:
    bits: list[int | None] = [None] * (alignment * 8)
    for byte in source:
        bits.extend((byte >> shift) & 1 for shift in range(7, -1, -1))

    encoded_bytes = (len(bits) + 23) // 24 * 3
    bits.extend([None] * (encoded_bytes * 8 - len(bits)))

    data = bytearray()
    mask = bytearray()
    for offset in range(0, len(bits), 6):
        sextet = bits[offset : offset + 6]
        if any(bit is None for bit in sextet):
            data.append(0)
            mask.append(0)
            continue
        value = 0
        for bit in sextet:
            value = (value << 1) | int(bit)
        data.append(alphabet[value])
        mask.append(0xFF)

    if all(mask_byte == 0xFF for mask_byte in mask):
        return bytes(data), None
    return bytes(data), bytes(mask)


class Base64Transform(TransformSpec):
    aliases = ("b64", "base64")
    name = "Base64"
    produces_masked = True
    must_be_terminal = True
    empty_error = "Base64 transform requires at least three represented bytes"

    @classmethod
    def apply(cls, pattern: Pattern) -> list[Pattern]:
        if len(pattern.data) < 3:
            return []

        results: list[Pattern] = []
        alphabets = (
            (
                "standard",
                _STANDARD_ALPHABET,
                base64.b64encode,
            ),
            (
                "URL-safe",
                _URLSAFE_ALPHABET,
                base64.urlsafe_b64encode,
            ),
        )
        for alphabet_name, alphabet, encode in alphabets:
            results.append(
                _transformed_pattern(
                    pattern,
                    encode(pattern.data),
                    f"Base64 {alphabet_name}, canonical",
                )
            )
            for alignment in range(3):
                data, mask = _base64_embedded_pattern(pattern.data, alignment, alphabet)
                results.append(
                    _transformed_pattern(
                        pattern,
                        data,
                        f"Base64 {alphabet_name}, alignment {alignment}",
                        mask=mask,
                    )
                )
        return results


def _lower_percent_escapes(value: bytes) -> bytes:
    result = bytearray(value)
    index = 0
    while index + 2 < len(result):
        if result[index] == ord("%"):
            for digit_index in (index + 1, index + 2):
                digit = result[digit_index]
                if ord("A") <= digit <= ord("F"):
                    result[digit_index] = digit + 0x20
            index += 3
        else:
            index += 1
    return bytes(result)


class UrlEncodeTransform(TransformSpec):
    aliases = ("url", "urlencode")
    name = "URL encoded"

    @classmethod
    def apply(cls, pattern: Pattern) -> list[Pattern]:
        rfc_upper = quote_from_bytes(pattern.data, safe="").encode("ascii")
        rfc_lower = _lower_percent_escapes(rfc_upper)
        full_upper = b"".join(f"%{byte:02X}".encode("ascii") for byte in pattern.data)
        full_lower = _lower_percent_escapes(full_upper)
        variants = (
            (rfc_upper, "URL encoded (RFC 3986)"),
            (
                rfc_lower,
                "URL encoded (RFC 3986 lowercase escapes)",
            ),
            (full_upper, "URL encoded (fully escaped)"),
            (
                full_lower,
                "URL encoded (fully escaped, lowercase)",
            ),
            (
                rfc_upper.replace(b"%20", b"+"),
                "URL encoded (form style)",
            ),
            (
                rfc_lower.replace(b"%20", b"+"),
                "URL encoded (form style, lowercase escapes)",
            ),
        )
        return [_transformed_pattern(pattern, data, label) for data, label in variants]


class HexStringTransform(TransformSpec):
    aliases = ("hexstr",)
    name = "Hex string"

    @classmethod
    def apply(cls, pattern: Pattern) -> list[Pattern]:
        lower = pattern.data.hex()
        upper = lower.upper()
        lower_spaced = pattern.data.hex(" ")
        upper_spaced = lower_spaced.upper()
        lower_escaped = "".join(f"\\x{byte:02x}" for byte in pattern.data)
        upper_escaped = "".join(f"\\x{byte:02X}" for byte in pattern.data)
        variants = (
            (lower.encode("ascii"), "Hex string lowercase"),
            (upper.encode("ascii"), "Hex string uppercase"),
            (
                lower_spaced.encode("ascii"),
                "Hex string lowercase spaced",
            ),
            (
                upper_spaced.encode("ascii"),
                "Hex string uppercase spaced",
            ),
            (
                lower_escaped.encode("ascii"),
                "Hex string lowercase escaped",
            ),
            (
                upper_escaped.encode("ascii"),
                "Hex string uppercase escaped",
            ),
        )
        return [_transformed_pattern(pattern, data, label) for data, label in variants]


register_transform(Base64Transform)
register_transform(UrlEncodeTransform)
register_transform(HexStringTransform)
