"""
Shared immutable models for IDA Search results and metadata.

These types bridge parsed search terms, backend execution, and UI display.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, replace
from enum import Enum

from .ir import (
    FloatRangeTerm,
    FloatTerm,
    NumberTerm,
    RangeTerm,
    SearchTerm,
    TextTerm,
)


class SearchBackend(str, Enum):
    BYTES = "bytes"
    INSTRUCTION = "instruction"
    MICROCODE = "microcode"
    CTREE = "ctree"
    PSEUDOCODE = "pseudocode"


def _require_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty or whitespace")
    return stripped


def _normalize_optional(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty(value, field_name)


@dataclass(frozen=True)
class SearchMeaning:
    """How a search term should be described to the user."""

    type_id: str
    type_name: str
    variant: str | None = None
    representation: str | None = None
    transformations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_id", _require_non_empty(self.type_id, "type_id"))
        object.__setattr__(
            self, "type_name", _require_non_empty(self.type_name, "type_name")
        )
        object.__setattr__(
            self, "variant", _normalize_optional(self.variant, "variant")
        )
        object.__setattr__(
            self,
            "representation",
            _normalize_optional(self.representation, "representation"),
        )
        object.__setattr__(
            self,
            "transformations",
            tuple(
                _require_non_empty(transformation, "transformation")
                for transformation in self.transformations
            ),
        )

    def with_representation(self, representation: str) -> SearchMeaning:
        return replace(
            self,
            representation=_require_non_empty(representation, "representation"),
        )

    def with_transformation(self, transformation: str) -> SearchMeaning:
        return replace(
            self,
            transformations=(
                *self.transformations,
                _require_non_empty(transformation, "transformation"),
            ),
        )

    def display(self) -> str:
        parts = [self.type_name]
        if self.variant is not None:
            parts.append(f" — {self.variant}")
        trail = []
        if self.representation is not None:
            trail.append(self.representation)
        trail.extend(self.transformations)
        if trail:
            parts.append(f" ({' → '.join(trail)})")
        return "".join(parts)


@dataclass(frozen=True)
class SearchCandidate:
    """A parsed term paired with the meaning it should carry into search."""

    term: SearchTerm
    meaning: SearchMeaning


def _unique_meanings(
    candidates: typing.Iterable[SearchCandidate],
) -> tuple[SearchMeaning, ...]:
    meanings: list[SearchMeaning] = []
    for candidate in candidates:
        if candidate.meaning not in meanings:
            meanings.append(candidate.meaning)
    return tuple(meanings)


def _render_substring(term: SearchTerm) -> str | None:
    """How a term appears in decompiled text, if it appears at all."""
    match term:
        case NumberTerm():
            return f"0x{term.value:X}"
        case TextTerm():
            return term.text
        case FloatTerm():
            return str(term.value)
        case _:
            return None


@dataclass(frozen=True)
class TermSet:
    """What a backend should look for, and how to compare it.

    Every semantic backend -- instruction operands, microcode, ctree and
    pseudocode text -- asks the same three questions of the user's input:
    does this integer match, does this string match, does this float match.
    ``TermSet`` answers them once so the backends do not each carry their own
    copy of the comparison rules.
    """

    candidates: tuple[SearchCandidate, ...]
    case_sensitive: bool = False

    # -- Introspection used by backends to skip work ----------------------

    @property
    def has_numbers(self) -> bool:
        return any(
            isinstance(candidate.term, (NumberTerm, RangeTerm))
            for candidate in self.candidates
        )

    @property
    def has_texts(self) -> bool:
        return any(
            isinstance(candidate.term, TextTerm) for candidate in self.candidates
        )

    @property
    def has_floats(self) -> bool:
        return any(
            isinstance(candidate.term, (FloatTerm, FloatRangeTerm))
            for candidate in self.candidates
        )

    # -- Matching ---------------------------------------------------------

    def numbers(self, value: int) -> tuple[SearchMeaning, ...]:
        """Meanings whose integer term equals or contains *value*."""
        return _unique_meanings(
            candidate
            for candidate in self.candidates
            if (
                isinstance(candidate.term, NumberTerm) and candidate.term.value == value
            )
            or (
                isinstance(candidate.term, RangeTerm)
                and candidate.term.low <= value <= candidate.term.high
            )
        )

    def texts(self, value: str) -> tuple[SearchMeaning, ...]:
        """Meanings whose text term occurs inside *value*."""
        return _unique_meanings(
            candidate
            for candidate in self.candidates
            if isinstance(candidate.term, TextTerm)
            and self._contains(candidate.term.text, value)
        )

    def floats(self, value: float) -> tuple[SearchMeaning, ...]:
        """Meanings whose float term equals or contains *value*."""
        return _unique_meanings(
            candidate
            for candidate in self.candidates
            if (isinstance(candidate.term, FloatTerm) and candidate.term.value == value)
            or (
                isinstance(candidate.term, FloatRangeTerm)
                and candidate.term.low <= value <= candidate.term.high
            )
        )

    def substrings(self) -> tuple[tuple[str, SearchMeaning], ...]:
        """Each candidate rendered the way it appears in decompiled text."""
        return tuple(
            (substring, candidate.meaning)
            for candidate in self.candidates
            if (substring := _render_substring(candidate.term)) is not None
        )

    def matching_substrings(self, line: str) -> tuple[SearchMeaning, ...]:
        """Meanings whose rendered form occurs in *line*."""
        seen: list[SearchMeaning] = []
        for substring, meaning in self.substrings():
            if self._contains(substring, line) and meaning not in seen:
                seen.append(meaning)
        return tuple(seen)

    def _contains(self, needle: str, haystack: str) -> bool:
        if self.case_sensitive:
            return needle in haystack
        return needle.lower() in haystack.lower()

    # -- IDA interop ------------------------------------------------------

    def rangeset(self):
        """Build an ``idaapi.rangeset_t``, or ``None`` without numeric terms.

        This is the single place the inclusive bounds carried by ``RangeTerm``
        become the half-open intervals ``rangeset_t`` expects.
        """
        if not self.has_numbers:
            return None

        import idaapi

        rs = idaapi.rangeset_t()
        for candidate in self.candidates:
            term = candidate.term
            if isinstance(term, NumberTerm):
                rs.add(term.value, term.value + 1)
            elif isinstance(term, RangeTerm):
                rs.add(term.low, term.high + 1)
        return rs

    # -- Composition ------------------------------------------------------

    def merge(self, other: TermSet) -> TermSet:
        merged = list(self.candidates)
        for candidate in other.candidates:
            if candidate not in merged:
                merged.append(candidate)
        return TermSet(tuple(merged), self.case_sensitive)


@dataclass(frozen=True)
class SearchHit:
    """A single backend match with one or more contributing meanings."""

    ea: int
    backend: SearchBackend
    meanings: tuple[SearchMeaning, ...]
    length: int | None = None
    detail: str | None = None
    line_number: int | None = None

    def __post_init__(self) -> None:
        if not self.meanings:
            raise ValueError("meanings must contain at least one SearchMeaning")
        if self.ea < 0:
            raise ValueError("ea must not be negative")
        if self.length is not None and self.length < 0:
            raise ValueError("length must not be negative")
        if self.line_number is not None and self.line_number < 0:
            raise ValueError("line_number must not be negative")

    def display_meanings(self) -> str:
        seen: list[SearchMeaning] = []
        for meaning in self.meanings:
            if meaning not in seen:
                seen.append(meaning)
        return "; ".join(meaning.display() for meaning in seen)
