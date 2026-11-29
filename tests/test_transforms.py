from __future__ import annotations

from contextlib import contextmanager

import pytest

from idasearch.backend import BACKENDS, Pattern
from idasearch.frontend import MagicSpec, TextSpec
from idasearch.model import SearchMeaning
from idasearch.parse import MAX_PATTERN_EXPANSION, PatternLocator
from idasearch.transforms import (
    Base64Transform,
    HexStringTransform,
    TransformSpec,
    UrlEncodeTransform,
    register_transform,
    unregister_transform,
)

BYTES_BACKEND, INSN_BACKEND, MICRO_BACKEND, CTREE_BACKEND, PSEUDO_BACKEND = BACKENDS


@contextmanager
def registered(transform):
    register_transform(transform)
    try:
        yield
    finally:
        unregister_transform(transform)


class PrefixTransform(TransformSpec):
    aliases = ("test-prefix",)
    name = "Test prefix"

    @classmethod
    def apply(cls, pattern: Pattern) -> list[Pattern]:
        return [
            Pattern(
                data=b"X" + pattern.data,
                meanings=tuple(
                    meaning.with_transformation(cls.name)
                    for meaning in pattern.meanings
                ),
            )
        ]


class TerminalTransform(PrefixTransform):
    aliases = ("test-terminal",)
    name = "Test terminal"
    must_be_terminal = True


class ExplodingTransform(TransformSpec):
    aliases = ("test-explode",)
    name = "Test explode"

    @classmethod
    def apply(cls, pattern: Pattern) -> list[Pattern]:
        return [
            Pattern(
                data=index.to_bytes(2, "big") + pattern.data,
                meanings=pattern.meanings,
            )
            for index in range(MAX_PATTERN_EXPANSION + 1)
        ]


class TestPipelineGrammar:
    def test_explicit_source_and_transform_round_trip(self):
        with registered(PrefixTransform):
            locator = PatternLocator.from_string("hello,t|test-prefix")

            assert locator.type_spec is TextSpec
            assert locator.transforms == (PrefixTransform,)
            assert locator.to_string() == "hello,t|test-prefix"

    def test_transform_only_suffix_implies_magic_source(self):
        with registered(PrefixTransform):
            locator = PatternLocator.from_string("hello,test-prefix")

            assert locator.type_spec is MagicSpec
            assert locator.transforms == (PrefixTransform,)
            assert locator.to_string() == "hello,test-prefix"

    def test_unknown_pipeline_stage_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown"):
            PatternLocator.from_string("hello,t|not-a-transform")

    def test_terminal_transform_must_be_last(self):
        with registered(TerminalTransform), registered(PrefixTransform):
            with pytest.raises(ValueError, match="must be terminal"):
                PatternLocator.from_string("hello,t|test-terminal|test-prefix")


class TestTransformExecution:
    def test_transform_runs_after_text_representation(self):
        with registered(PrefixTransform):
            patterns = PatternLocator.from_string(
                "A,u|test-prefix", endian="little"
            ).to_pattern()

        assert {pattern.data for pattern in patterns} == {
            b"XA",
            b"XA\x00",
            b"XA\x00\x00\x00",
        }
        assert all(
            pattern.meanings[0].transformations == ("Test prefix",)
            for pattern in patterns
        )
        assert {pattern.meanings[0].representation for pattern in patterns} == {
            "utf-8",
            "utf-16le",
            "utf-32le",
        }

    def test_transformed_text_source_is_exact_even_when_match_case_is_off(self):
        with registered(PrefixTransform):
            [pattern] = PatternLocator.from_string(
                "Ab,a|test-prefix", case_sensitive=False
            ).to_pattern()

        assert pattern.data == b"XAb"
        assert pattern.mask is None

    def test_masked_source_is_rejected_before_transform(self):
        with registered(PrefixTransform):
            locator = PatternLocator.from_string("4?,h|test-prefix")
            with pytest.raises(ValueError, match="exact"):
                locator.to_pattern()

    def test_transformed_pipeline_disables_semantic_backends(self):
        with registered(PrefixTransform):
            locator = PatternLocator.from_string("42,i32|test-prefix")

            assert locator.term_set_for(INSN_BACKEND) is None
            assert locator.term_set_for(MICRO_BACKEND) is None
            assert locator.term_set_for(CTREE_BACKEND) is None
            assert locator.term_set_for(PSEUDO_BACKEND) is None

    def test_equivalent_transformed_patterns_merge_meanings(self):
        with registered(PrefixTransform):
            patterns = PatternLocator.from_string("A,a|test-prefix").to_pattern()

        assert len(patterns) == 1
        assert {meaning.representation for meaning in patterns[0].meanings} == {
            "ascii",
            "latin1",
        }

    def test_pattern_budget_fails_instead_of_truncating(self):
        with registered(ExplodingTransform):
            locator = PatternLocator.from_string("A,a|test-explode")
            with pytest.raises(ValueError, match="512"):
                locator.to_pattern()


class TestTransformRegistry:
    def test_duplicate_alias_is_rejected(self):
        class DuplicatePrefix(PrefixTransform):
            aliases = ("test-prefix",)

        with registered(PrefixTransform):
            with pytest.raises(ValueError, match="already registered"):
                register_transform(DuplicatePrefix)

    def test_transformation_display_keeps_source_provenance(self):
        meaning = SearchMeaning(
            "text", "Text", representation="UTF-8"
        ).with_transformation("Test prefix")

        assert meaning.display() == "Text (UTF-8 → Test prefix)"


def pattern_occurs(haystack: bytes, pattern: Pattern) -> bool:
    mask = pattern.mask or b"\xff" * len(pattern.data)
    return any(
        all(
            (actual & mask_byte) == expected
            for actual, expected, mask_byte in zip(
                haystack[offset : offset + len(pattern.data)],
                pattern.data,
                mask,
            )
        )
        for offset in range(len(haystack) - len(pattern.data) + 1)
    )


class TestBase64Transform:
    def test_transform_only_alias_implies_magic(self):
        locator = PatternLocator.from_string("hello,b64")

        assert locator.type_spec is MagicSpec
        assert locator.transforms == (Base64Transform,)

    def test_canonical_standard_and_urlsafe_outputs_are_emitted(self):
        patterns = PatternLocator.from_string("fb ff ef,h|b64").to_pattern()

        assert any(pattern.data == b"+//v" for pattern in patterns)
        assert any(pattern.data == b"-__v" for pattern in patterns)

    @pytest.mark.parametrize(
        ("prefix", "suffix"),
        [
            (b"", b""),
            (b"A", b""),
            (b"AB", b""),
            (b"", b"Z"),
            (b"A", b"Z"),
            (b"AB", b"YZ"),
        ],
    )
    def test_alignment_patterns_match_embedded_standard_stream(self, prefix, suffix):
        import base64

        source = b"\xfb\xff\xef\x01"
        patterns = PatternLocator.from_string(f"{source.hex(' ')},h|b64").to_pattern()
        standard = [
            pattern
            for pattern in patterns
            if any(
                "Base64 standard" in transformation
                for meaning in pattern.meanings
                for transformation in meaning.transformations
            )
        ]
        encoded = base64.b64encode(prefix + source + suffix)

        assert any(pattern_occurs(encoded, pattern) for pattern in standard)

    def test_unicode_source_is_encoded_before_base64(self):
        import base64

        patterns = PatternLocator.from_string("ABC,u|b64", endian="little").to_pattern()
        data = {pattern.data for pattern in patterns}

        assert base64.b64encode("ABC".encode("utf-8")) in data
        assert base64.b64encode("ABC".encode("utf-16le")) in data
        assert base64.b64encode("ABC".encode("utf-32le")) in data

    def test_short_variant_is_skipped_when_other_encodings_are_usable(self):
        patterns = PatternLocator.from_string("A,u|b64", endian="little").to_pattern()

        assert patterns
        assert {
            meaning.representation
            for pattern in patterns
            for meaning in pattern.meanings
        } == {"utf-32le"}

    def test_sources_shorter_than_three_bytes_are_rejected(self):
        with pytest.raises(ValueError, match="at least three"):
            PatternLocator.from_string("41 42,h|b64").to_pattern()

    def test_base64_is_registered_as_terminal(self):
        assert Base64Transform.must_be_terminal
        with pytest.raises(ValueError, match="must be terminal"):
            PatternLocator.from_string("hello,t|b64|hexstr")


class TestUrlEncodeTransform:
    def test_url_variants_cover_rfc_full_case_and_form_styles(self):
        patterns = PatternLocator.from_string("A B,a|url").to_pattern()
        data = {pattern.data for pattern in patterns}

        assert b"A%20B" in data
        assert b"A+B" in data
        assert b"%41%20%42" in data
        assert b"%41%20%42".lower() in data

    def test_url_can_precede_terminal_base64(self):
        locator = PatternLocator.from_string("A B,a|url|b64")

        assert locator.transforms == (
            UrlEncodeTransform,
            Base64Transform,
        )
        assert locator.to_pattern()


class TestHexStringTransform:
    def test_hex_string_variants(self):
        patterns = PatternLocator.from_string("de ad,h|hexstr").to_pattern()
        data = {pattern.data for pattern in patterns}

        assert {
            b"dead",
            b"DEAD",
            b"de ad",
            b"DE AD",
            b"\\xde\\xad",
            b"\\xDE\\xAD",
        } <= data

    def test_numeric_source_respects_endian_before_hex_transform(self):
        patterns = PatternLocator.from_string(
            "0x1234,u16|hexstr", endian="little"
        ).to_pattern()

        assert any(pattern.data == b"3412" for pattern in patterns)

    def test_transform_provenance_is_ordered(self):
        patterns = PatternLocator.from_string("A,a|url|hexstr").to_pattern()

        assert any(
            meaning.transformations
            == ("URL encoded (RFC 3986)", "Hex string lowercase")
            for pattern in patterns
            for meaning in pattern.meanings
        )

    def test_builtin_transforms_are_registered(self):
        assert PatternLocator.from_string("abc,url").transforms == (UrlEncodeTransform,)
        assert PatternLocator.from_string("abc,hexstr").transforms == (
            HexStringTransform,
        )
