"""Tests for combining several searches into per-function groups.

None of this needs IDA: ``combine`` takes the address-to-group lookup as a
callable, so the tests hand it a dictionary describing an imaginary layout.
"""

from __future__ import annotations

from idasearch.combine import (
    MAX_SETS,
    CombinedGroup,
    CombineOp,
    GroupKey,
    GroupKind,
    ResultRegistry,
    ResultSet,
    combine,
    group_hits,
)
from idasearch.model import SearchBackend, SearchHit, SearchMeaning


FUNC_A = GroupKey(GroupKind.FUNCTION, 0x401000, "alpha")
FUNC_B = GroupKey(GroupKind.FUNCTION, 0x402000, "beta")
FUNC_C = GroupKey(GroupKind.FUNCTION, 0x403000, "gamma")
RDATA = GroupKey(GroupKind.SEGMENT, 0x404000, ".rdata")

# Which group every address the tests use belongs to.
LAYOUT = {
    0x401010: FUNC_A,
    0x401020: FUNC_A,
    0x402010: FUNC_B,
    0x403010: FUNC_C,
    0x404010: RDATA,
}


def group_of(ea: int) -> GroupKey | None:
    return LAYOUT.get(ea)


def hit(ea: int) -> SearchHit:
    return SearchHit(
        ea=ea,
        backend=SearchBackend.BYTES,
        meanings=(SearchMeaning("u32", "Unsigned Integer"),),
        length=4,
    )


def result_set(index: int, *eas: int, query: str = "0x1234,u32") -> ResultSet:
    return ResultSet(
        index=index,
        query=query,
        backend_label="Byte search",
        hits=tuple(hit(ea) for ea in eas),
    )


class TestGroupKey:
    def test_a_function_group_shows_its_name(self):
        assert FUNC_A.display == "alpha"

    def test_a_segment_group_is_parenthesised(self):
        assert RDATA.display == "(.rdata)"

    def test_groups_are_hashable_so_they_can_key_buckets(self):
        assert len({FUNC_A, GroupKey(GroupKind.FUNCTION, 0x401000, "alpha")}) == 1


class TestRegistry:
    def test_a_recorded_search_comes_back(self):
        registry = ResultRegistry()
        registry.add("0x1234,u32", "Byte search", [hit(0x401010)])
        (saved,) = registry.sets
        assert saved.query == "0x1234,u32"
        assert saved.hits == (hit(0x401010),)

    def test_sets_are_numbered_in_the_order_they_ran(self):
        registry = ResultRegistry()
        registry.add("a", "Byte search", [])
        registry.add("b", "Byte search", [])
        assert [saved.index for saved in registry.sets] == [1, 2]

    def test_the_label_names_the_query_the_backend_and_the_count(self):
        registry = ResultRegistry()
        saved = registry.add(
            "0x1234,u32", "Byte search", [hit(0x401010), hit(0x402010)]
        )
        assert saved.label == "#1 0x1234,u32 [Byte search] (2 hits)"

    def test_only_the_most_recent_sets_are_kept(self):
        registry = ResultRegistry()
        for number in range(MAX_SETS + 5):
            registry.add(str(number), "Byte search", [])
        assert len(registry) == MAX_SETS
        assert registry.sets[0].query == "5"

    def test_numbering_survives_the_cap(self):
        registry = ResultRegistry()
        for number in range(MAX_SETS + 1):
            registry.add(str(number), "Byte search", [])
        assert registry.sets[-1].index == MAX_SETS + 1

    def test_clearing_reports_how_many_sets_were_forgotten(self):
        registry = ResultRegistry()
        registry.add("a", "Byte search", [])
        registry.add("b", "Byte search", [])
        assert registry.clear() == 2
        assert len(registry) == 0


class TestGrouping:
    def test_hits_in_the_same_function_share_a_bucket(self):
        grouped = group_hits([hit(0x401010), hit(0x401020)], group_of)
        assert list(grouped) == [FUNC_A]
        assert len(grouped[FUNC_A]) == 2

    def test_a_hit_outside_any_function_lands_in_its_segment(self):
        grouped = group_hits([hit(0x404010)], group_of)
        assert list(grouped) == [RDATA]

    def test_an_address_belonging_nowhere_is_dropped(self):
        assert group_hits([hit(0x500000)], group_of) == {}


class TestOperations:
    """Set A covers alpha and .rdata, set B covers alpha and beta."""

    def sets(self):
        return [
            result_set(1, 0x401010, 0x404010, query="A"),
            result_set(2, 0x401020, 0x402010, query="B"),
        ]

    def groups(self, op: CombineOp) -> list[GroupKey]:
        return [group.key for group in combine(self.sets(), op, group_of)]

    def test_intersection_keeps_only_the_shared_function(self):
        assert self.groups(CombineOp.ALL) == [FUNC_A]

    def test_union_keeps_every_group(self):
        assert self.groups(CombineOp.ANY) == [FUNC_A, FUNC_B, RDATA]

    def test_first_only_keeps_what_the_later_sets_lack(self):
        assert self.groups(CombineOp.FIRST_ONLY) == [RDATA]

    def test_exactly_one_excludes_the_shared_function(self):
        assert self.groups(CombineOp.EXACTLY_ONE) == [FUNC_B, RDATA]

    def test_a_single_set_intersects_with_itself(self):
        sets = [result_set(1, 0x401010, 0x402010)]
        assert [group.key for group in combine(sets, CombineOp.ALL, group_of)] == [
            FUNC_A,
            FUNC_B,
        ]

    def test_no_sets_produce_no_groups(self):
        assert combine([], CombineOp.ALL, group_of) == []

    def test_every_operation_has_a_label(self):
        assert all(op.label for op in CombineOp)


class TestCombinedGroups:
    def test_hits_stay_split_per_set(self):
        sets = [result_set(1, 0x401010, 0x401020), result_set(2, 0x401010)]
        (group,) = combine(sets, CombineOp.ALL, group_of)
        assert group.counts == (2, 1)
        assert group.total == 3

    def test_a_group_missing_from_a_set_counts_zero_there(self):
        sets = [result_set(1, 0x401010), result_set(2, 0x402010)]
        first, second = combine(sets, CombineOp.ANY, group_of)
        assert first.counts == (1, 0)
        assert second.counts == (0, 1)

    def test_groups_are_returned_in_address_order(self):
        sets = [result_set(1, 0x403010, 0x401010, 0x402010)]
        assert [group.key.ea for group in combine(sets, CombineOp.ANY, group_of)] == [
            0x401000,
            0x402000,
            0x403000,
        ]

    def test_the_flat_hit_list_follows_the_set_order(self):
        sets = [result_set(1, 0x401010), result_set(2, 0x401020)]
        (group,) = combine(sets, CombineOp.ALL, group_of)
        assert [hit.ea for hit in group.hits] == [0x401010, 0x401020]

    def test_a_group_can_be_built_directly(self):
        group = CombinedGroup(key=FUNC_A, hits_by_set=((hit(0x401010),), ()))
        assert group.counts == (1, 0)
