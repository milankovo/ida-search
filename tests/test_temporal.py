from __future__ import annotations

from datetime import timezone
from zoneinfo import ZoneInfo

import pytest

from idasearch import temporal
from idasearch.frontend import (
    AliasToType,
    _TIMESTAMP_SPECS,
    DosDateSpec,
    DotNetTicksSpec,
    FileTimeSpec,
    OleDateSpec,
    TimestampSpec,
    Unix32Spec,
    Unix64Spec,
    UnixMillisecondsSpec,
    WebKitTimeSpec,
)
from idasearch.ir import FloatRangeTerm, FloatTerm, NumberTerm, RangeTerm
from idasearch.parse import PatternLocator


PRAGUE = ZoneInfo("Europe/Prague")


def terms(candidates):
    return [candidate.term for candidate in candidates]


def candidate_by_type(candidates, type_id):
    return [
        candidate for candidate in candidates if candidate.meaning.type_id == type_id
    ]


class TestTemporalParsing:
    def test_explicit_offset_has_one_interpretation(self):
        [span] = temporal.parse_temporal_spans(
            "2024-01-02T03:04:05+02:00", local_timezone=PRAGUE
        )

        assert span.interpretation == "explicit UTC+02:00"
        assert span.low.utcoffset().total_seconds() == 7200
        assert span.high == span.low

    def test_naive_datetime_emits_utc_and_local_interpretations(self):
        spans = temporal.parse_temporal_spans(
            "2024-01-02T03:04:05", local_timezone=PRAGUE
        )

        assert [span.interpretation for span in spans] == [
            "UTC interpretation",
            "local interpretation (Europe/Prague)",
        ]
        assert spans[0].low.astimezone(timezone.utc) != spans[1].low.astimezone(
            timezone.utc
        )

    def test_same_date_range_expands_to_whole_day(self):
        spans = temporal.parse_temporal_spans(
            "2024-03-31..2024-03-31", local_timezone=PRAGUE
        )
        utc_span, local_span = spans

        assert utc_span.high_exclusive
        assert (utc_span.high - utc_span.low).total_seconds() == 24 * 60 * 60
        assert (
            local_span.high.astimezone(timezone.utc)
            - local_span.low.astimezone(timezone.utc)
        ).total_seconds() == 23 * 60 * 60

    def test_two_date_range_includes_full_last_day(self):
        [span] = [
            item
            for item in temporal.parse_temporal_spans(
                "2024-01-01..2024-01-03", local_timezone=timezone.utc
            )
            if item.interpretation == "UTC interpretation"
        ]

        assert span.high_exclusive
        assert span.high.date().isoformat() == "2024-01-04"

    def test_mixed_date_and_datetime_range_is_rejected(self):
        with pytest.raises(ValueError, match="both dates or both datetimes"):
            temporal.parse_temporal_spans(
                "2024-01-01..2024-01-02T12:00:00Z",
                local_timezone=PRAGUE,
            )

    def test_reversed_range_is_rejected(self):
        with pytest.raises(ValueError, match="start must be <="):
            temporal.parse_temporal_spans(
                "2024-01-02T00:00:00Z..2024-01-01T00:00:00Z",
                local_timezone=PRAGUE,
            )


class TestTimestampConversions:
    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            (Unix32Spec, 0),
            (Unix64Spec, 0),
            (UnixMillisecondsSpec, 0),
            (FileTimeSpec, 116444736000000000),
            (DotNetTicksSpec, 621355968000000000),
            (WebKitTimeSpec, 11644473600000000),
            (OleDateSpec, 25569.0),
        ],
    )
    def test_unix_epoch_known_vectors(self, spec, expected):
        [candidate] = spec.parse("1970-01-01T00:00:00Z")

        assert candidate.term.value == expected

    def test_dos_date_time_known_vector(self):
        [candidate] = DosDateSpec.parse("2024-01-02T03:04:06Z")
        expected_date = ((2024 - 1980) << 9) | (1 << 5) | 2
        expected_time = (3 << 11) | (4 << 5) | 3

        assert candidate.term == NumberTerm(
            (expected_date << 16) | expected_time,
            width=4,
            signed=False,
            byte_orders=("little",),
        )

    def test_integer_timestamp_range_has_typed_storage_metadata(self):
        candidates = Unix32Spec.parse("1970-01-01..1970-01-01")

        assert all(isinstance(candidate.term, RangeTerm) for candidate in candidates)
        utc = next(
            candidate
            for candidate in candidates
            if candidate.meaning.variant == "UTC interpretation"
        )
        assert utc.term == RangeTerm(
            0,
            86399,
            width=4,
            signed=True,
            byte_orders=("little", "big"),
        )

    def test_ole_date_range_uses_float_range(self):
        candidates = OleDateSpec.parse("1970-01-01..1970-01-01")

        assert all(
            isinstance(candidate.term, FloatRangeTerm) for candidate in candidates
        )
        assert candidates[0].term.low == 25569.0
        assert candidates[0].term.high < 25570.0

    def test_exact_ole_date_uses_float_term(self):
        [candidate] = OleDateSpec.parse("1970-01-01T12:00:00Z")

        assert candidate.term == FloatTerm(25569.5, width=8, byte_orders=("little",))

    def test_explicit_out_of_domain_format_raises(self):
        with pytest.raises(ValueError, match="Unix 32"):
            Unix32Spec.parse("2040-01-01T00:00:00Z")

    def test_umbrella_skips_out_of_domain_formats(self):
        candidates = TimestampSpec.parse("2040-01-01T00:00:00Z")

        assert not candidate_by_type(candidates, "unix32")
        assert candidate_by_type(candidates, "unix64")


class TestFormatTable:
    """``TIMESTAMP_FORMATS`` is the only place a format is declared."""

    def test_every_format_has_a_registered_type_spec(self):
        for fmt in temporal.TIMESTAMP_FORMATS:
            spec = _TIMESTAMP_SPECS[fmt.id]
            assert spec.name == fmt.name
            assert spec.aliases == list(fmt.aliases)
            for alias in fmt.aliases:
                assert AliasToType[alias] is spec

    def test_format_names_is_derived_from_the_table(self):
        assert temporal.FORMAT_NAMES == {
            fmt.id: fmt.name for fmt in temporal.TIMESTAMP_FORMATS
        }

    def test_unknown_format_id_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown timestamp format"):
            temporal.build_timestamp_terms("2024-01-02T03:04:05Z", "nope")


class TestTimestampUmbrella:
    def test_aware_input_emits_every_format_in_the_table(self):
        candidates = TimestampSpec.parse("2024-01-02T03:04:06Z")

        assert {candidate.meaning.type_id for candidate in candidates} == {
            fmt.id for fmt in temporal.TIMESTAMP_FORMATS
        }

    def test_naive_input_meanings_distinguish_utc_and_local(self, monkeypatch):
        monkeypatch.setattr(temporal, "system_local_timezone", lambda: PRAGUE)
        candidates = TimestampSpec.parse("2024-01-02T03:04:06")
        unix64 = candidate_by_type(candidates, "unix64")

        assert {candidate.meaning.variant for candidate in unix64} == {
            "UTC interpretation",
            "local interpretation (Europe/Prague)",
        }
        assert len({candidate.term.value for candidate in unix64}) == 2

    def test_bare_iso_date_is_magic_detected(self):
        locator = PatternLocator.from_string("1970-01-01T00:00:00Z")
        candidates = locator.to_candidates()

        assert candidate_by_type(candidates, "timestamp") == []
        assert candidate_by_type(candidates, "unix32")
        assert candidate_by_type(candidates, "filetime")

    def test_explicit_timestamp_patterns_include_compressed_day_ranges(self):
        patterns = PatternLocator.from_string(
            "1970-01-01..1970-01-01,timestamp"
        ).to_pattern()

        assert patterns
        assert any(
            meaning.type_id == "unix32"
            for pattern in patterns
            for meaning in pattern.meanings
        )
