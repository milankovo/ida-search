"""
Combining the results of several searches.

A single search answers "where does A occur".  This module answers the
follow-up question: "which functions contain both A and B".  Searches are
recorded in a ``ResultRegistry`` as they run, and ``combine`` then groups
their hits by the function (or, for hits outside any function, the segment)
that contains them and keeps the groups a ``CombineOp`` selects.

Nothing here imports ``idaapi``.  The one thing that needs the database --
turning an address into the group that contains it -- is injected as the
``group_of`` callable, which ``plugin.py`` supplies.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field
from enum import Enum

from .model import SearchHit


MAX_SETS = 32


class GroupKind(Enum):
    """What kind of container a group of hits shares."""

    FUNCTION = "function"
    SEGMENT = "segment"


@dataclass(frozen=True)
class GroupKey:
    """The container hits are grouped by, and how to name it.

    Segment groups exist so hits in data -- which no function contains --
    still take part in the combination instead of being dropped.
    """

    kind: GroupKind
    ea: int
    name: str

    @property
    def display(self) -> str:
        if self.kind is GroupKind.SEGMENT:
            return f"({self.name})"
        return self.name


@dataclass(frozen=True)
class ResultSet:
    """One recorded search: what was asked, and what came back."""

    index: int
    query: str
    backend_label: str
    hits: tuple[SearchHit, ...]

    @property
    def label(self) -> str:
        return (
            f"#{self.index} {self.query} [{self.backend_label}] ({len(self.hits)} hits)"
        )


@dataclass
class ResultRegistry:
    """Every search run against the open database, newest last.

    The plugin is loaded and unloaded with the database, so the registry
    lives exactly as long as the results in it make sense.
    """

    sets: list[ResultSet] = field(default_factory=list)
    _next_index: int = 1

    def add(
        self,
        query: str,
        backend_label: str,
        hits: typing.Iterable[SearchHit],
    ) -> ResultSet:
        result = ResultSet(
            index=self._next_index,
            query=query,
            backend_label=backend_label,
            hits=tuple(hits),
        )
        self._next_index += 1
        self.sets.append(result)
        del self.sets[:-MAX_SETS]
        return result

    def clear(self) -> int:
        """Forget every set, and say how many there were."""
        forgotten = len(self.sets)
        self.sets.clear()
        return forgotten

    def __len__(self) -> int:
        return len(self.sets)


class CombineOp(Enum):
    """Which groups survive, given the sets each one appears in."""

    ALL = "all"
    ANY = "any"
    FIRST_ONLY = "first only"
    EXACTLY_ONE = "exactly one"

    @property
    def label(self) -> str:
        match self:
            case CombineOp.ALL:
                return "In all sets"
            case CombineOp.ANY:
                return "In any set"
            case CombineOp.FIRST_ONLY:
                return "In the first set only"
            case CombineOp.EXACTLY_ONE:
                return "In exactly one set"

    def keeps(self, membership: typing.Sequence[bool]) -> bool:
        match self:
            case CombineOp.ALL:
                return all(membership)
            case CombineOp.ANY:
                return any(membership)
            case CombineOp.FIRST_ONLY:
                return bool(membership) and membership[0] and not any(membership[1:])
            case CombineOp.EXACTLY_ONE:
                return sum(membership) == 1


@dataclass(frozen=True)
class CombinedGroup:
    """One function or segment that survived the combination."""

    key: GroupKey
    hits_by_set: tuple[tuple[SearchHit, ...], ...]

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(len(hits) for hits in self.hits_by_set)

    @property
    def total(self) -> int:
        return sum(self.counts)

    @property
    def hits(self) -> tuple[SearchHit, ...]:
        return tuple(hit for hits in self.hits_by_set for hit in hits)


def group_hits(
    hits: typing.Iterable[SearchHit],
    group_of: typing.Callable[[int], GroupKey | None],
) -> dict[GroupKey, list[SearchHit]]:
    """Bucket *hits* by the group containing them, dropping the homeless."""
    grouped: dict[GroupKey, list[SearchHit]] = {}
    for hit in hits:
        key = group_of(hit.ea)
        if key is None:
            continue
        grouped.setdefault(key, []).append(hit)
    return grouped


def combine(
    sets: typing.Sequence[ResultSet],
    op: CombineOp,
    group_of: typing.Callable[[int], GroupKey | None],
) -> list[CombinedGroup]:
    """Group every set's hits, then keep the groups *op* selects.

    Groups come back in address order.  Each surviving group carries its hits
    split per set, in the order the sets were given, so the caller can show a
    count per query.
    """
    grouped = [group_hits(result.hits, group_of) for result in sets]

    keys: list[GroupKey] = []
    for buckets in grouped:
        keys.extend(key for key in buckets if key not in keys)

    combined = []
    for key in sorted(keys, key=lambda key: (key.ea, key.name)):
        membership = [key in buckets for buckets in grouped]
        if not op.keeps(membership):
            continue
        combined.append(
            CombinedGroup(
                key=key,
                hits_by_set=tuple(tuple(buckets.get(key, ())) for buckets in grouped),
            )
        )
    return combined
