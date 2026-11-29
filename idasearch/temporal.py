"""ISO-8601 parsing and binary timestamp conversion helpers."""

from __future__ import annotations

import math
import os
import typing
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .ir import FloatRangeTerm, FloatTerm, NumberTerm, RangeTerm, SearchTerm


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)
_DOTNET_EPOCH = datetime(1, 1, 1, tzinfo=timezone.utc)
_OLE_EPOCH = datetime(1899, 12, 30, tzinfo=timezone.utc)


class TemporalFormatError(ValueError):
    """A valid temporal input cannot be represented by one timestamp format."""


@dataclass(frozen=True)
class TemporalSpan:
    low: datetime
    high: datetime
    interpretation: str
    is_range: bool = False
    high_exclusive: bool = False


@dataclass(frozen=True)
class TemporalTerm:
    term: SearchTerm
    interpretation: str


def system_local_timezone() -> tzinfo:
    """Return the best standard-library representation of local time."""
    candidates: list[str] = []
    if tz_name := os.environ.get("TZ"):
        candidates.append(tz_name.lstrip(":"))

    localtime = Path("/etc/localtime")
    try:
        resolved = str(localtime.resolve())
    except OSError:
        resolved = ""
    marker = "/zoneinfo/"
    if marker in resolved:
        candidates.append(resolved.split(marker, 1)[1])

    timezone_file = Path("/etc/timezone")
    try:
        candidates.append(timezone_file.read_text(encoding="ascii").strip())
    except (OSError, UnicodeError):
        pass

    for candidate in candidates:
        if not candidate:
            continue
        try:
            return ZoneInfo(candidate)
        except ZoneInfoNotFoundError:
            continue

    return datetime.now().astimezone().tzinfo or timezone.utc


def _timezone_label(value: tzinfo) -> str:
    key = getattr(value, "key", None)
    return key or str(value)


def _offset_label(value: datetime) -> str:
    offset = value.utcoffset()
    if offset is None:
        return "explicit timezone"
    total_minutes = int(offset.total_seconds() // 60)
    sign = "+" if total_minutes >= 0 else "-"
    hours, minutes = divmod(abs(total_minutes), 60)
    return f"explicit UTC{sign}{hours:02d}:{minutes:02d}"


def _parse_endpoint(value: str) -> tuple[date | datetime, bool]:
    normalized = value.strip()
    if _DATE_RE.fullmatch(normalized):
        try:
            return date.fromisoformat(normalized), True
        except ValueError as exc:
            raise ValueError(f"Invalid ISO-8601 date: {value!r}") from exc

    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 datetime: {value!r}") from exc
    return parsed, False


def _interpret_naive(
    low: datetime,
    high: datetime,
    *,
    local_timezone: tzinfo,
    is_range: bool,
    high_exclusive: bool,
) -> list[TemporalSpan]:
    return [
        TemporalSpan(
            low.replace(tzinfo=timezone.utc),
            high.replace(tzinfo=timezone.utc),
            "UTC interpretation",
            is_range,
            high_exclusive,
        ),
        TemporalSpan(
            low.replace(tzinfo=local_timezone),
            high.replace(tzinfo=local_timezone),
            f"local interpretation ({_timezone_label(local_timezone)})",
            is_range,
            high_exclusive,
        ),
    ]


def parse_temporal_spans(
    value: str, *, local_timezone: tzinfo | None = None
) -> list[TemporalSpan]:
    """Parse one ISO value or ``low..high`` into timezone-aware spans."""
    local_timezone = local_timezone or system_local_timezone()
    is_range = ".." in value
    if is_range:
        low_text, high_text = value.split("..", 1)
        if not low_text.strip() or not high_text.strip():
            raise ValueError("Timestamp range requires both endpoints")
    else:
        low_text = high_text = value

    low_value, low_is_date = _parse_endpoint(low_text)
    high_value, high_is_date = _parse_endpoint(high_text)
    if is_range and low_is_date != high_is_date:
        raise ValueError(
            "Timestamp range endpoints must be both dates or both datetimes"
        )

    high_exclusive = False
    if low_is_date:
        assert isinstance(low_value, date) and not isinstance(low_value, datetime)
        assert isinstance(high_value, date) and not isinstance(high_value, datetime)
        low = datetime.combine(low_value, time.min)
        if is_range:
            high = datetime.combine(high_value + timedelta(days=1), time.min)
            high_exclusive = True
        else:
            high = low
    else:
        assert isinstance(low_value, datetime)
        assert isinstance(high_value, datetime)
        low = low_value
        high = high_value
        if (low.tzinfo is None) != (high.tzinfo is None):
            raise ValueError(
                "Timestamp range endpoints must use compatible timezone notation"
            )

    if low.tzinfo is None:
        spans = _interpret_naive(
            low,
            high,
            local_timezone=local_timezone,
            is_range=is_range,
            high_exclusive=high_exclusive,
        )
    else:
        spans = [
            TemporalSpan(
                low,
                high,
                _offset_label(low),
                is_range,
                high_exclusive,
            )
        ]

    for span in spans:
        if span.low.astimezone(timezone.utc) > span.high.astimezone(timezone.utc):
            raise ValueError("Timestamp range start must be <= end")
    return spans


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


def _delta_microseconds(value: datetime, epoch: datetime) -> int:
    delta = _as_utc(value) - epoch
    return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds


def _scaled_floor(value: datetime, epoch: datetime, units: int) -> int:
    numerator = _delta_microseconds(value, epoch) * units
    return numerator // 1_000_000


def _scaled_ceil(value: datetime, epoch: datetime, units: int) -> int:
    numerator = _delta_microseconds(value, epoch) * units
    return -(-numerator // 1_000_000)


def _integer_values(
    span: TemporalSpan, epoch: datetime, units: int
) -> tuple[int, int] | int:
    if not span.is_range:
        return _scaled_floor(span.low, epoch, units)
    low = _scaled_ceil(span.low, epoch, units)
    if span.high_exclusive:
        high = _scaled_ceil(span.high, epoch, units) - 1
    else:
        high = _scaled_floor(span.high, epoch, units)
    return low, high


def _validate_integer(
    value: int | tuple[int, int],
    *,
    width: int,
    signed: bool,
    format_name: str,
) -> None:
    bit_width = width * 8
    minimum = -(1 << (bit_width - 1)) if signed else 0
    maximum = (1 << (bit_width - 1)) - 1 if signed else (1 << bit_width) - 1
    values = value if isinstance(value, tuple) else (value,)
    if any(item < minimum or item > maximum for item in values):
        raise TemporalFormatError(f"{format_name} cannot represent the requested date")


def _integer_term(
    span: TemporalSpan,
    *,
    epoch: datetime,
    units: int,
    width: int,
    signed: bool,
    byte_orders: tuple[str, ...],
    format_name: str,
) -> SearchTerm:
    values = _integer_values(span, epoch, units)
    _validate_integer(values, width=width, signed=signed, format_name=format_name)
    if isinstance(values, tuple):
        return RangeTerm(
            values[0],
            values[1],
            width=width,
            signed=signed,
            byte_orders=byte_orders,
        )
    return NumberTerm(
        values,
        width=width,
        signed=signed,
        byte_orders=byte_orders,
    )


def _ceil_dos(value: datetime) -> datetime:
    if value.microsecond or value.second % 2:
        value += timedelta(seconds=2 - value.second % 2)
        value = value.replace(microsecond=0)
    return value


def _floor_dos(value: datetime) -> datetime:
    return value.replace(second=value.second - value.second % 2, microsecond=0)


def _pack_dos(value: datetime) -> int:
    if not 1980 <= value.year <= 2107:
        raise TemporalFormatError("DOS date/time cannot represent the requested date")
    date_word = ((value.year - 1980) << 9) | (value.month << 5) | value.day
    time_word = (value.hour << 11) | (value.minute << 5) | (value.second // 2)
    return (date_word << 16) | time_word


def _dos_term(span: TemporalSpan) -> SearchTerm:
    if not span.is_range:
        return NumberTerm(
            _pack_dos(_floor_dos(span.low)),
            4,
            False,
            byte_orders=("little",),
        )
    low = _pack_dos(_ceil_dos(span.low))
    high_time = (
        span.high - timedelta(microseconds=1) if span.high_exclusive else span.high
    )
    high = _pack_dos(_floor_dos(high_time))
    return RangeTerm(
        low,
        high,
        width=4,
        signed=False,
        byte_orders=("little",),
    )


def _ole_value(value: datetime) -> float:
    return _delta_microseconds(value, _OLE_EPOCH) / 86_400_000_000


def _ole_term(span: TemporalSpan) -> SearchTerm:
    low = _ole_value(span.low)
    if not span.is_range:
        return FloatTerm(low, 8, byte_orders=("little",))
    high = _ole_value(span.high)
    if span.high_exclusive:
        high = math.nextafter(high, -math.inf)
    return FloatRangeTerm(low, high, width=8, byte_orders=("little",))


@dataclass(frozen=True)
class TimestampFormat:
    """One binary timestamp encoding.

    Most formats are a scaled integer offset from an epoch, described by
    ``epoch``, ``units``, ``width`` and ``signed``.  DOS date/time and OLE
    Automation dates are not, so they carry a ``builder`` instead.
    """

    id: str
    name: str
    aliases: tuple[str, ...]
    spec_name: str
    byte_orders: tuple[str, ...] = ("little",)
    epoch: datetime | None = None
    units: int = 1
    width: int = 8
    signed: bool = False
    builder: typing.Callable[[TemporalSpan], SearchTerm] | None = None

    def term(self, span: TemporalSpan) -> SearchTerm:
        if self.builder is not None:
            return self.builder(span)
        assert self.epoch is not None
        return _integer_term(
            span,
            epoch=self.epoch,
            units=self.units,
            width=self.width,
            signed=self.signed,
            byte_orders=self.byte_orders,
            format_name=self.name,
        )


TIMESTAMP_FORMATS: tuple[TimestampFormat, ...] = (
    TimestampFormat(
        id="unix32",
        name="Unix 32 timestamp",
        aliases=("unix32",),
        spec_name="Unix32Spec",
        byte_orders=("little", "big"),
        epoch=_UNIX_EPOCH,
        units=1,
        width=4,
        signed=True,
    ),
    TimestampFormat(
        id="unix64",
        name="Unix 64 timestamp",
        aliases=("unix64",),
        spec_name="Unix64Spec",
        byte_orders=("little", "big"),
        epoch=_UNIX_EPOCH,
        units=1,
        width=8,
        signed=True,
    ),
    TimestampFormat(
        id="unixms",
        name="Unix milliseconds",
        aliases=("unixms",),
        spec_name="UnixMillisecondsSpec",
        byte_orders=("little", "big"),
        epoch=_UNIX_EPOCH,
        units=1_000,
        width=8,
        signed=True,
    ),
    TimestampFormat(
        id="filetime",
        name="Windows FILETIME",
        aliases=("filetime",),
        spec_name="FileTimeSpec",
        epoch=_FILETIME_EPOCH,
        units=10_000_000,
        width=8,
        signed=False,
    ),
    TimestampFormat(
        id="dosdate",
        name="DOS date/time",
        aliases=("dosdate",),
        spec_name="DosDateSpec",
        builder=_dos_term,
    ),
    TimestampFormat(
        id="dotticks",
        name=".NET ticks",
        aliases=("dotticks",),
        spec_name="DotNetTicksSpec",
        epoch=_DOTNET_EPOCH,
        units=10_000_000,
        width=8,
        signed=False,
    ),
    TimestampFormat(
        id="webkit",
        name="WebKit timestamp",
        aliases=("webkit",),
        spec_name="WebKitTimeSpec",
        epoch=_FILETIME_EPOCH,
        units=1_000_000,
        width=8,
        signed=True,
    ),
    TimestampFormat(
        id="oledate",
        name="OLE Automation date",
        aliases=("oledate",),
        spec_name="OleDateSpec",
        builder=_ole_term,
    ),
)


FORMATS_BY_ID: dict[str, TimestampFormat] = {fmt.id: fmt for fmt in TIMESTAMP_FORMATS}
FORMAT_NAMES: dict[str, str] = {fmt.id: fmt.name for fmt in TIMESTAMP_FORMATS}


def build_timestamp_terms(
    value: str,
    format_id: str,
    *,
    local_timezone: tzinfo | None = None,
) -> list[TemporalTerm]:
    try:
        fmt = FORMATS_BY_ID[format_id]
    except KeyError:
        raise ValueError(f"Unknown timestamp format: {format_id!r}") from None

    return [
        TemporalTerm(fmt.term(span), span.interpretation)
        for span in parse_temporal_spans(value, local_timezone=local_timezone)
    ]
