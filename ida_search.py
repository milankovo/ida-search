"""
IDA plugin entry point for IDA Search.

Registers six actions:

    Alt-B           Quick byte search (ask_str dialog)
    Alt-Shift-B     Advanced search (form with backend checkboxes)
    Ctrl-B          Search next
    Ctrl-Shift-B    Search previous
    Alt-Shift-C     Combine the results of earlier searches
    (menu only)     Forget the recorded results

The advanced search form lets the user select which backends to run:
byte patterns, instruction operands, microcode, ctree, pseudocode text.

Every search is recorded in a ``ResultRegistry`` so a later combine can group
the hits of two or more searches by the function containing them.  The plugin
returns ``PLUGIN_KEEP`` without ``PLUGIN_FIX``, so it -- and with it the
recorded results -- is loaded and unloaded together with the database.

Author: Milankovo, 2025
License: MIT
Inspired by: https://www.sweetscape.com/010editor/manual/Find.htm
"""

import json
import logging
import typing
from dataclasses import dataclass
from pathlib import Path

import idaapi

from idasearch import parse
from idasearch import ask_form
from idasearch.combine import (
    CombinedGroup,
    GroupKey,
    GroupKind,
    ResultRegistry,
    ResultSet,
    combine,
)
from idasearch.model import SearchHit

SELECTION_THRESHOLD = 64
PLUGIN_DISPLAY_NAME = "IDA Search"
PLUGIN_SLUG = "ida-search"
ACTION_NAMESPACE = "ids"


logger = logging.getLogger(PLUGIN_SLUG)


def _load_plugin_manifest() -> dict:
    manifest_path = Path(__file__).with_name("ida-plugin.json")
    with manifest_path.open("r", encoding="ascii") as handle:
        return json.load(handle)["plugin"]


PLUGIN_MANIFEST = _load_plugin_manifest()
PLUGIN_VERSION = PLUGIN_MANIFEST["version"]
PLUGIN_REPOSITORY_URL = PLUGIN_MANIFEST["urls"]["repository"]


class search_parameters_t:
    """Ctrl-B / Ctrl-Shift-B navigation state: what to find and where."""

    def __init__(self):
        self.start_ea = idaapi.BADADDR
        self.end_ea = idaapi.BADADDR

        self.byte_patterns: list[parse.Pattern] = []

    def __str__(self):
        return (
            f"search_parameters_t(start={self.start_ea:#x}, "
            f"end={self.end_ea:#x}, patterns={len(self.byte_patterns)})"
        )

    def has_patterns(self) -> bool:
        return bool(self.byte_patterns)

    def _step(self, from_ea: int, to_ea: int, direction: int) -> SearchHit | None:
        compiled, flags = parse.compile_patterns(self.byte_patterns)
        ea, index = idaapi.bin_search(from_ea, to_ea, compiled, direction | flags)
        if ea == idaapi.BADADDR:
            return None
        return parse.byte_hit(self.byte_patterns, ea, index)

    def _in_range(self, ea: int) -> bool:
        return self.start_ea <= ea < self.end_ea

    def search_next(self, start_ea: int) -> SearchHit | None:
        """Find the next occurrence at or after *start_ea*."""
        if not self.has_patterns():
            return None
        end_ea = self.end_ea if self._in_range(start_ea) else idaapi.inf_get_max_ea()
        return self._step(start_ea, end_ea, idaapi.BIN_SEARCH_FORWARD)

    def search_prev(self, start_ea: int) -> SearchHit | None:
        """Find the previous occurrence before *start_ea*."""
        if not self.has_patterns():
            return None
        from_ea = self.start_ea if self._in_range(start_ea) else idaapi.inf_get_min_ea()
        return self._step(from_ea, start_ea, idaapi.BIN_SEARCH_BACKWARD)

    def reset_range(self):
        self.start_ea = idaapi.BADADDR
        self.end_ea = idaapi.BADADDR

    def set_range(self, start_ea: int, end_ea: int):
        self.start_ea = start_ea
        self.end_ea = end_ea

    def set_patterns(self, byte_patterns: list[parse.Pattern]):
        self.byte_patterns = byte_patterns


# ---------------------------------------------------------------------------
# Result presentation
# ---------------------------------------------------------------------------


def _func_name(ea: int) -> str:
    return idaapi.get_func_name(ea) or idaapi.get_name(ea) or ""


def _group_of(ea: int) -> GroupKey | None:
    """The function containing *ea*, or the segment when no function does."""
    import ida_segment

    func = idaapi.get_func(ea)
    if func is not None:
        return GroupKey(
            GroupKind.FUNCTION,
            func.start_ea,
            _func_name(func.start_ea) or hex(func.start_ea),
        )

    seg = ida_segment.getseg(ea)
    if seg is not None:
        return GroupKey(
            GroupKind.SEGMENT,
            seg.start_ea,
            ida_segment.get_segm_name(seg) or hex(seg.start_ea),
        )
    return None


def _hex_bytes(ea: int, size: int) -> str:
    return (idaapi.get_bytes(ea, size) or b"").hex(" ")


def _disasm(ea: int, *, force_code: bool) -> str:
    flags = idaapi.GENDSM_REMOVE_TAGS
    if force_code:
        flags |= idaapi.GENDSM_FORCE_CODE
    return (idaapi.generate_disasm_line(ea, flags) or "").strip()


DISASM_SEPARATOR = " ; "
MAX_DISASM_ITEMS = 8


def _covered_items(ea: int, length: int) -> list[int]:
    """Heads of the items IDA already defined that ``[ea, ea + length)`` touches.

    The walk never decodes anything: it follows defined heads only, so bytes
    IDA has not disassembled end the list instead of being forced into code.
    """
    end_ea = ea + max(length, 1)
    heads: list[int] = []
    current = idaapi.get_item_head(ea)
    while current < end_ea:
        if not idaapi.is_head(idaapi.get_flags(current)):
            break
        heads.append(current)
        item_end = idaapi.get_item_end(current)
        if item_end <= current:
            break
        current = item_end
    return heads


def _disasm_match(hit: SearchHit, *, force_code: bool) -> str:
    """Every item the match spans, or the single line when nothing is defined."""
    heads = _covered_items(hit.ea, hit.length or 1)
    if not heads:
        return _disasm(hit.ea, force_code=force_code)

    lines = [
        line
        for head in heads[:MAX_DISASM_ITEMS]
        if (line := _disasm(head, force_code=force_code))
    ]
    if len(heads) > MAX_DISASM_ITEMS:
        lines.append("...")
    return DISASM_SEPARATOR.join(lines)


@dataclass(frozen=True)
class Column:
    """One chooser column: its header, its width, and how to fill it.

    A row is usually a ``SearchHit``, but the combined view rows carry the
    result set a hit came from as well, so the callable takes whatever the
    chooser was handed.
    """

    title: str
    width: int
    flags: int
    value: typing.Callable[[typing.Any], str]


def _address_columns(*, force_code: bool) -> tuple[Column, ...]:
    return (
        Column("Address", 10, idaapi.Choose.CHCOL_EA, lambda hit: hex(hit.ea)),
        Column(
            "Function", 15, idaapi.Choose.CHCOL_FNAME, lambda hit: _func_name(hit.ea)
        ),
        Column("Match", 35, idaapi.Choose.CHCOL_PLAIN, SearchHit.display_meanings),
        Column(
            "Bytes",
            15,
            idaapi.Choose.CHCOL_HEX,
            lambda hit: _hex_bytes(hit.ea, hit.length or 1),
        ),
        Column(
            "Instruction" if force_code else "Item",
            30,
            idaapi.Choose.CHCOL_PLAIN,
            lambda hit: _disasm_match(hit, force_code=force_code),
        ),
    )


def _detail_columns() -> tuple[Column, ...]:
    return (
        Column("Address", 10, idaapi.Choose.CHCOL_EA, lambda hit: hex(hit.ea)),
        Column(
            "Function", 15, idaapi.Choose.CHCOL_FNAME, lambda hit: _func_name(hit.ea)
        ),
        Column("Match", 35, idaapi.Choose.CHCOL_PLAIN, SearchHit.display_meanings),
        Column("Detail", 40, idaapi.Choose.CHCOL_PLAIN, lambda hit: hit.detail or ""),
    )


def _pseudocode_columns() -> tuple[Column, ...]:
    return (
        Column(
            "Function", 15, idaapi.Choose.CHCOL_FNAME, lambda hit: _func_name(hit.ea)
        ),
        Column(
            "Line",
            5,
            idaapi.Choose.CHCOL_DEC,
            lambda hit: "" if hit.line_number is None else str(hit.line_number),
        ),
        Column("Match", 35, idaapi.Choose.CHCOL_PLAIN, SearchHit.display_meanings),
        Column(
            "Text",
            60,
            idaapi.Choose.CHCOL_PLAIN,
            lambda hit: (hit.detail or "").strip(),
        ),
    )


def columns_for(view: parse.ResultView) -> tuple[Column, ...]:
    match view:
        case parse.ResultView.ADDRESS:
            return _address_columns(force_code=False)
        case parse.ResultView.CODE:
            return _address_columns(force_code=True)
        case parse.ResultView.DETAIL:
            return _detail_columns()
        case parse.ResultView.PSEUDOCODE:
            return _pseudocode_columns()


def _hit_ea(hit: SearchHit) -> int:
    return hit.ea


class hit_chooser(idaapi.Choose):
    """Tabular view of search hits, laid out by a column description.

    Based on ida/python/examples/ui/tabular_views/custom/func_chooser.py.

    ``ea_of`` says where a row navigates to, so rows that wrap a hit rather
    than being one can still be shown here.
    """

    def __init__(
        self,
        title: str,
        columns: tuple[Column, ...],
        hits: list | None = None,
        ea_of: typing.Callable[[typing.Any], int] = _hit_ea,
    ):
        idaapi.Choose.__init__(
            self,
            title,
            [[column.title, column.width | column.flags] for column in columns],
        )
        self.columns = columns
        self.hits = hits or []
        self.ea_of = ea_of
        self.items: list[list] = []
        self.icon = idaapi.get_icon_id_by_name("resources/menu/OpenFunctions.svg")

    def OnInit(self):
        self.items = [
            [column.value(hit) for column in self.columns] + [self.ea_of(hit)]
            for hit in self.hits
        ]
        return True

    def OnGetSize(self):
        return len(self.items)

    def OnGetLine(self, n):
        return self.items[n]

    def OnGetEA(self, n):
        return self.items[n][-1]

    def OnRefresh(self, n):
        self.OnInit()
        # try to preserve the cursor
        return [idaapi.Choose.ALL_CHANGED] + self.adjust_last_item(n)


def show_hits(
    title: str,
    view: parse.ResultView,
    hits: list[SearchHit],
    modal: bool = False,
) -> None:
    hit_chooser(title, columns_for(view), hits).Show(modal=modal)


# ---------------------------------------------------------------------------
# Combined results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaggedHit:
    """One hit of a combined group, and the search that found it."""

    hit: SearchHit
    result_set: ResultSet


def _tagged_hit_columns() -> tuple[Column, ...]:
    return (
        Column(
            "Set",
            20,
            idaapi.Choose.CHCOL_PLAIN,
            lambda row: f"#{row.result_set.index} {row.result_set.query}",
        ),
        Column("Address", 10, idaapi.Choose.CHCOL_EA, lambda row: hex(row.hit.ea)),
        Column(
            "Match",
            35,
            idaapi.Choose.CHCOL_PLAIN,
            lambda row: row.hit.display_meanings(),
        ),
        Column(
            "Bytes",
            15,
            idaapi.Choose.CHCOL_HEX,
            lambda row: _hex_bytes(row.hit.ea, row.hit.length or 1),
        ),
        Column(
            "Item",
            30,
            idaapi.Choose.CHCOL_PLAIN,
            lambda row: _disasm_match(row.hit, force_code=False),
        ),
    )


def _group_columns(sets: typing.Sequence[ResultSet]) -> tuple[Column, ...]:
    """Group name and address, then one hit count per combined set."""
    counts = tuple(
        Column(
            f"#{result.index}",
            8,
            idaapi.Choose.CHCOL_DEC,
            lambda group, position=position: str(group.counts[position]),
        )
        for position, result in enumerate(sets)
    )
    return (
        Column(
            "Group",
            30,
            idaapi.Choose.CHCOL_FNAME,
            lambda group: group.key.display,
        ),
        Column("Address", 10, idaapi.Choose.CHCOL_EA, lambda group: hex(group.key.ea)),
        *counts,
        Column("Total", 8, idaapi.Choose.CHCOL_DEC, lambda group: str(group.total)),
    )


class group_chooser(idaapi.Choose):
    """One row per function (or segment) that survived the combination.

    Opening a row shows that group's hits, labelled with the search each one
    came from.
    """

    def __init__(
        self,
        title: str,
        sets: typing.Sequence[ResultSet],
        groups: list[CombinedGroup] | None = None,
    ):
        self.columns = _group_columns(sets)
        idaapi.Choose.__init__(
            self,
            title,
            [[column.title, column.width | column.flags] for column in self.columns],
        )
        self.sets = tuple(sets)
        self.groups = groups or []
        self.items: list[list] = []
        self.icon = idaapi.get_icon_id_by_name("resources/menu/OpenFunctions.svg")

    def OnInit(self):
        self.items = [
            [column.value(group) for column in self.columns] + [group.key.ea]
            for group in self.groups
        ]
        return True

    def OnGetSize(self):
        return len(self.items)

    def OnGetLine(self, n):
        return self.items[n]

    def OnGetEA(self, n):
        return self.items[n][-1]

    def OnSelectLine(self, n):
        group = self.groups[n]
        rows = [
            TaggedHit(hit, result)
            for result, hits in zip(self.sets, group.hits_by_set)
            for hit in hits
        ]
        hit_chooser(
            f"Hits in {group.key.display}",
            _tagged_hit_columns(),
            rows,
            ea_of=lambda row: row.hit.ea,
        ).Show()
        return (idaapi.Choose.NOTHING_CHANGED,)


def show_groups(
    title: str,
    sets: typing.Sequence[ResultSet],
    groups: list[CombinedGroup],
    modal: bool = False,
) -> None:
    group_chooser(title, sets, groups).Show(modal=modal)


def val_to_pattern(val: int):
    bl = val.bit_length()
    if bl <= 8:
        return f"{val:#x},u8"
    if bl <= 16:
        return f"{val:#x},u16"
    if bl <= 32:
        return f"{val:#x},u32"
    if bl <= 64:
        return f"{val:#x},u64"
    if bl <= 128:
        return f"{val:#x},u128"
    if bl <= 256:
        return f"{val:#x},u256"
    return f"{val:#x},u512"


def build_default_query(ctx: idaapi.action_ctx_base_t, last_query: str = "") -> str:
    default_query = last_query

    current_highlight = idaapi.get_highlight(ctx.widget, 0)
    if current_highlight is not None:
        highlighted_value, _ = current_highlight
        try:
            val = int(highlighted_value, 16)
            if val == ctx.cur_ea:
                default_query = val_to_pattern(val)
        except ValueError:
            pass

    if default_query == last_query and ctx.cur_value != idaapi.BADADDR:
        default_query = val_to_pattern(ctx.cur_value)

    if ctx.has_flag(idaapi.ACF_HAS_SELECTION):
        ok, sel_start, sel_end = idaapi.read_range_selection(ctx.widget)
        if ok:
            selected_bytes = idaapi.get_bytes(sel_start, sel_end - sel_start)
            if (
                selected_bytes is not None
                and len(selected_bytes) <= SELECTION_THRESHOLD
            ):
                default_query = selected_bytes.hex(" ") + ",h"

    return default_query


class binary_search_ah_t(idaapi.action_handler_t):
    def __init__(
        self,
        search_parameters: search_parameters_t,
        registry: ResultRegistry | None = None,
    ):
        super().__init__()
        self.last_query = ""
        self.search_parameters = search_parameters
        self.registry = registry if registry is not None else ResultRegistry()

    def activate(self, ctx: idaapi.action_ctx_base_t):
        start, end = idaapi.inf_get_min_ea(), idaapi.inf_get_max_ea()
        default_query = build_default_query(ctx, self.last_query)
        title = "Search for bytes"

        if ctx.has_flag(idaapi.ACF_HAS_SELECTION):
            ok, sel_start, sel_end = idaapi.read_range_selection(ctx.widget)
            if ok:
                selected_bytes = idaapi.get_bytes(sel_start, sel_end - sel_start)

                if (
                    selected_bytes is not None
                    and len(selected_bytes) <= SELECTION_THRESHOLD
                ):
                    default_query = selected_bytes.hex(" ") + ",h"
                else:
                    start, end = sel_start, sel_end
                    title = f"Search for bytes in {sel_start:x} - {sel_end:x}"

        q = idaapi.ask_str(default_query, idaapi.HIST_SRCH, title)
        if not q:
            return 0

        b = parse.PatternLocator.from_string(
            q, endian=parse.Endian.from_ida(), case_sensitive=False
        )

        byte_patterns = b.to_pattern()

        self.search_parameters.set_patterns(byte_patterns)
        self.search_parameters.set_range(start, end)

        hits = list(
            parse.search_byte_patterns(byte_patterns, parse.SearchScope(start, end))
        )

        self.last_query = q
        if not hits:
            idaapi.info("Pattern not found")
            return 0

        self.registry.add(q, "Byte search", hits)
        show_hits("Search results", parse.ResultView.ADDRESS, hits)
        return 1

    def update(self, ctx: idaapi.action_ctx_base_t):
        return idaapi.AST_ENABLE_ALWAYS


class advanced_search_ah_t(idaapi.action_handler_t):
    """Open the unified search form with backend checkboxes."""

    def __init__(
        self,
        search_parameters: search_parameters_t,
        registry: ResultRegistry | None = None,
    ):
        super().__init__()
        self.last_query = ""
        self.last_backends_mask = 1
        self.last_options_mask = 0
        self.last_reqmat = ask_form.default_reqmat()
        self.last_cmat = ask_form.default_cmat()
        self.search_parameters = search_parameters
        self.registry = registry if registry is not None else ResultRegistry()

    def activate(self, ctx: idaapi.action_ctx_base_t):
        form = ask_form.binary_search_form(
            build_default_query(ctx, self.last_query),
            backends_mask=self.last_backends_mask,
            options_mask=self.last_options_mask,
            reqmat=self.last_reqmat,
            cmat=self.last_cmat,
        )
        form, args = form.Compile()
        ok = form.Execute()
        if ok != 1:
            form.Free()
            return 0

        pattern_str = form.get_pattern()
        endian = form.get_endian()
        backends = form.get_backends_mask()
        options_mask = form.get_options_mask()
        reqmat = form.get_reqmat()
        cmat = form.get_cmat()
        case_sensitive = form.get_case_sensitive()
        defined_code_only = form.get_defined_code_only()
        form.Free()

        if not pattern_str:
            return 0

        self.last_query = pattern_str
        self.last_backends_mask = backends
        self.last_options_mask = options_mask
        self.last_reqmat = reqmat
        self.last_cmat = cmat

        loc = parse.PatternLocator.from_string(
            pattern_str,
            endian=endian,
            encodings=ask_form.database_encodings() or None,
            case_sensitive=case_sensitive,
        )

        scope = parse.SearchScope.whole_database()
        options = parse.BackendOptions(
            reqmat=reqmat, cmat=cmat, defined_code_only=defined_code_only
        )
        specs = parse.selected_backends(backends)
        queries = loc.queries_for(specs)

        byte_patterns = queries.get(parse.SearchBackend.BYTES)
        if byte_patterns is not None:
            self._remember_patterns(byte_patterns, scope)

        found_anything = False
        for run in parse.run_searches(specs, queries, scope, options):
            if not run.hits:
                continue
            found_anything = True
            self.registry.add(pattern_str, run.spec.label, run.hits)
            show_hits(run.title, run.spec.result_view, run.hits)

        if not found_anything:
            idaapi.info("No results found")
            return 0

        return 1

    def _remember_patterns(self, patterns, scope: parse.SearchScope) -> None:
        """Let Ctrl-B / Ctrl-Shift-B continue the byte search just run."""
        self.search_parameters.set_patterns(list(patterns))
        self.search_parameters.set_range(scope.start_ea, scope.end_ea)

    def update(self, ctx: idaapi.action_ctx_base_t):
        return idaapi.AST_ENABLE_ALWAYS


class combine_ah_t(idaapi.action_handler_t):
    """Group the hits of two or more recorded searches by function."""

    def __init__(self, registry: ResultRegistry):
        super().__init__()
        self.registry = registry

    def activate(self, ctx: idaapi.action_ctx_base_t):
        sets = tuple(self.registry.sets)
        if len(sets) < 2:
            idaapi.info(
                "Combining needs at least two searches.\n"
                "Run a couple of searches first; each one is recorded."
            )
            return 0

        form = ask_form.combine_results_form(sets)
        form, args = form.Compile()
        ok = form.Execute()
        if ok != 1:
            form.Free()
            return 0

        selected = form.get_selected_sets()
        op = form.get_operation()
        form.Free()

        if not selected:
            idaapi.info("No result sets were selected")
            return 0

        groups = combine(selected, op, _group_of)
        if not groups:
            idaapi.info(f"No group matches: {op.label.lower()}")
            return 0

        numbers = ", ".join(f"#{result.index}" for result in selected)
        show_groups(f"{op.label}: {numbers}", selected, groups)
        return 1

    def update(self, ctx: idaapi.action_ctx_base_t):
        return idaapi.AST_ENABLE_ALWAYS


class clear_results_ah_t(idaapi.action_handler_t):
    """Forget every recorded search."""

    def __init__(self, registry: ResultRegistry):
        super().__init__()
        self.registry = registry

    def activate(self, ctx: idaapi.action_ctx_base_t):
        forgotten = self.registry.clear()
        idaapi.info(f"Forgot {forgotten} recorded search result set(s)")
        return 1

    def update(self, ctx: idaapi.action_ctx_base_t):
        return idaapi.AST_ENABLE_ALWAYS


class binary_search_next_ah_t(idaapi.action_handler_t):
    def __init__(self, search_parameters: search_parameters_t, direction: int = 1):
        super().__init__()
        self.search_parameters = search_parameters
        self.direction = direction

    def activate(self, ctx: idaapi.action_ctx_base_t):
        if not self.search_parameters.has_patterns():
            return 0

        match self.direction:
            case 1:
                hit = self.search_parameters.search_next(
                    idaapi.next_head(ctx.cur_ea, idaapi.inf_get_max_ea())
                )
            case -1:
                hit = self.search_parameters.search_prev(ctx.cur_ea)
            case _:
                raise ValueError("Invalid direction")
        if hit is None:
            idaapi.info("Pattern not found")
            return 0

        idaapi.jumpto(hit.ea)
        return 1

    def update(self, ctx):
        return idaapi.AST_ENABLE_ALWAYS


class BinarySearchPlugin(idaapi.plugin_t):
    """IDA plugin class for IDA Search.

    Registers six actions on ``init()``:

        - ``ids:quick`` (Alt-B) -- quick byte search via ``ask_str``.
        - ``ids:advanced`` (Alt-Shift-B) -- advanced search form
          with backend checkboxes.
        - ``ids:next`` (Ctrl-B) -- find next match.
        - ``ids:prev`` (Ctrl-Shift-B) -- find previous match.
        - ``ids:combine`` (Alt-Shift-C) -- combine recorded results.
        - ``ids:clear`` -- forget recorded results.
    """

    flags = idaapi.PLUGIN_HIDE
    comment = "010 Editor-style type-aware binary search with multiple backends"
    help = "Type-aware search: Alt-B for quick byte search, Alt-Shift-B for advanced multi-backend search"
    wanted_name = PLUGIN_DISPLAY_NAME
    search_bytes_action_name = f"{ACTION_NAMESPACE}:quick"
    search_next_action_name = f"{ACTION_NAMESPACE}:next"
    search_prev_action_name = f"{ACTION_NAMESPACE}:prev"
    search_advanced_action_name = f"{ACTION_NAMESPACE}:advanced"
    combine_action_name = f"{ACTION_NAMESPACE}:combine"
    clear_results_action_name = f"{ACTION_NAMESPACE}:clear"
    wanted_hotkey = ""
    search_parameters_t = None
    registry = None

    def init(self):
        addon = idaapi.addon_info_t()
        addon.id = "milankovo.ida-search"
        addon.name = PLUGIN_DISPLAY_NAME
        addon.producer = "Milankovo"
        addon.url = PLUGIN_REPOSITORY_URL
        addon.version = PLUGIN_VERSION
        idaapi.register_addon(addon)

        self.search_parameters_t = search_parameters_t()
        self.registry = ResultRegistry()

        search_bytes_action = idaapi.action_desc_t(
            self.search_bytes_action_name,
            "search bytes",
            binary_search_ah_t(self.search_parameters_t, self.registry),
            "Alt-B",
        )
        idaapi.register_action(search_bytes_action)

        search_next_action = idaapi.action_desc_t(
            self.search_next_action_name,
            "search next",
            binary_search_next_ah_t(self.search_parameters_t, 1),
            "Ctrl-B",
        )
        idaapi.register_action(search_next_action)

        search_prev_action = idaapi.action_desc_t(
            self.search_prev_action_name,
            "search previous",
            binary_search_next_ah_t(self.search_parameters_t, -1),
            "Ctrl-Shift-B",
        )
        idaapi.register_action(search_prev_action)

        advanced_action = idaapi.action_desc_t(
            self.search_advanced_action_name,
            "advanced search",
            advanced_search_ah_t(self.search_parameters_t, self.registry),
            "Alt-Shift-B",
        )
        idaapi.register_action(advanced_action)
        idaapi.attach_action_to_menu(
            "Search/", self.search_advanced_action_name, idaapi.SETMENU_APP
        )

        combine_action = idaapi.action_desc_t(
            self.combine_action_name,
            "combine search results",
            combine_ah_t(self.registry),
            "Alt-Shift-C",
        )
        idaapi.register_action(combine_action)
        idaapi.attach_action_to_menu(
            "Search/", self.combine_action_name, idaapi.SETMENU_APP
        )

        clear_results_action = idaapi.action_desc_t(
            self.clear_results_action_name,
            "forget search results",
            clear_results_ah_t(self.registry),
        )
        idaapi.register_action(clear_results_action)
        idaapi.attach_action_to_menu(
            "Search/", self.clear_results_action_name, idaapi.SETMENU_APP
        )

        return idaapi.PLUGIN_KEEP

    def term(self):
        idaapi.unregister_action(self.search_bytes_action_name)
        idaapi.unregister_action(self.search_next_action_name)
        idaapi.unregister_action(self.search_prev_action_name)
        idaapi.unregister_action(self.search_advanced_action_name)
        idaapi.unregister_action(self.combine_action_name)
        idaapi.unregister_action(self.clear_results_action_name)

    def run(self, arg):
        pass


def PLUGIN_ENTRY():
    return BinarySearchPlugin()
