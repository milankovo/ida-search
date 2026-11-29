"""Small builders shared by the pipeline tests."""

from __future__ import annotations

from idasearch.ir import SearchTerm
from idasearch.model import SearchCandidate, SearchMeaning


def only_term(candidates: list[SearchCandidate]) -> SearchTerm:
    """The single term a spec produced, asserting there is exactly one."""
    [candidate] = candidates
    return candidate.term


def candidate_for(
    term: SearchTerm,
    *,
    type_id: str = "test",
    type_name: str = "Test",
    variant: str | None = None,
) -> SearchCandidate:
    """A candidate with a throwaway meaning, for tests that only care about terms."""
    return SearchCandidate(
        term=term,
        meaning=SearchMeaning(
            type_id=type_id,
            type_name=type_name,
            variant=variant,
        ),
    )
