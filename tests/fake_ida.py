"""A small fake IDA, enough to exercise the IDA-facing half of the plugin.

The real ``idaapi`` cannot be imported outside IDA, which used to leave
``backend``'s execution functions, ``plugin``'s dispatch and choosers, and
``ask_form``'s template generation completely untested.  This module installs
stand-ins for ``idaapi``, ``ida_bytes``, ``ida_segment`` and ``idautils`` so
those paths can run under pytest.

The byte image is real: ``bin_search`` performs actual masked matching over
``Database.image``, so byte-search tests assert on found addresses rather than
on recorded call arguments.  The Hex-Rays side is scripted: a test hands the
database ``FakeFunction`` records describing what the decompiler would have
returned, and the production visitors walk them.

``install()`` runs once from ``conftest.py``; the ``ida`` fixture gives each
test a fresh, empty ``Database``.

Targets IDA 9.x.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field

BADADDR = 0xFFFFFFFFFFFFFFFF

BIN_SEARCH_FORWARD = 0x01
BIN_SEARCH_BACKWARD = 0x02
BIN_SEARCH_BITMASK = 0x04

GENDSM_REMOVE_TAGS = 0x01
GENDSM_FORCE_CODE = 0x02

MS_CLS = 0x600
FF_UNK = 0x000
FF_TAIL = 0x200
FF_DATA = 0x400
FF_CODE = 0x600

o_void = 0
o_imm = 5

MMAT_LOCOPT = 3
MMAT_GLBOPT1 = 5

CMAT_BUILT = 2
CMAT_TRANS1 = 3
CMAT_FINAL = 8

cot_num = 1
cot_obj = 2
cot_str = 3
cot_fnum = 4
cot_add = 5
cit_expr = 19
cit_switch = 20

DECOMP_ALL_BLKS = 0x01
DECOMP_NO_WAIT = 0x02


# ---------------------------------------------------------------------------
# Hex-Rays node fakes
#
# The production visitors read these duck-typed, so the fakes only need the
# attributes each visitor actually touches.
# ---------------------------------------------------------------------------


class FakeFnum:
    def __init__(self, value: float):
        self._float = value


class FakeFpc:
    def __init__(self, value: float):
        self.fnum = FakeFnum(value)


class FakeCallInfo:
    def __init__(self, callee: int = BADADDR):
        self.callee = callee


class FakeNumber:
    def __init__(self, value: int):
        self._value = value


class FakeMop:
    """One microcode operand, as ``_MopVisitor`` reads it."""

    def __init__(
        self,
        *,
        value: int | None = None,
        addr_value: int | None = None,
        g: int | None = None,
        nnn: int | None = None,
        callee: int = BADADDR,
        helper: str = "",
        cstr: str = "",
        fpc: float | None = None,
        text: str = "",
        ea: int | None = None,
    ):
        self._value = value
        self.a = FakeMop(value=addr_value) if addr_value is not None else None
        self.g = g
        self.nnn = FakeNumber(nnn) if nnn is not None else None
        self.f = FakeCallInfo(callee) if callee != BADADDR else None
        self.helper = helper
        self.cstr = cstr
        self.fpc = FakeFpc(fpc) if fpc is not None else None
        self.text = text
        self.insn = FakeMicroInsn(ea) if ea is not None else None

    def is_constant(self) -> bool:
        return self._value is not None

    def unsigned_value(self) -> int:
        return self._value or 0

    def dstr(self) -> str:
        return self.text


class FakeMicroInsn:
    def __init__(self, ea: int):
        self.ea = ea


class FakeExpr:
    """One ctree expression, as ``_CTreeVisitor`` reads it."""

    def __init__(
        self,
        op: int,
        *,
        ea: int = BADADDR,
        num: int | None = None,
        obj_ea: int | None = None,
        string: str | None = None,
        fpc: float | None = None,
        parent: FakeExpr | None = None,
    ):
        self.op = op
        self.ea = ea
        self.n = FakeNumber(num) if num is not None else None
        self.obj_ea = obj_ea
        self.string = string
        self.fpc = FakeFpc(fpc) if fpc is not None else None
        self.parent = parent


class FakeCase:
    def __init__(self, values):
        self.values = values


class FakeSwitch:
    def __init__(self, cases):
        self.cases = cases


class FakeCInsn:
    """One ctree statement, as ``_CTreeVisitor.visit_insn`` reads it."""

    def __init__(
        self,
        op: int = cit_expr,
        *,
        ea: int = BADADDR,
        cases=(),
        parent: FakeCInsn | None = None,
    ):
        self.op = op
        self.ea = ea
        self.cswitch = FakeSwitch([FakeCase(v) for v in cases]) if cases else None
        self.parent = parent


# ---------------------------------------------------------------------------
# Scriptable database
# ---------------------------------------------------------------------------


@dataclass
class FakeOperand:
    """One ``op_t``, as ``search_insn_operands`` reads it."""

    type: int = o_imm
    value: int = 0
    addr: int = 0


@dataclass
class FakeInstruction:
    length: int
    ops: list[FakeOperand] = field(default_factory=list)
    text: str = ""


@dataclass
class FakeLine:
    line: str


@dataclass
class FakeFunction:
    """What Hex-Rays would report for one function.

    ``size`` is only needed by tests that look a function up by an address
    inside it; it defaults to 0, which keeps ``get_func`` an exact-address
    lookup for the Hex-Rays tests that pass entry points.
    """

    ea: int
    name: str = ""
    size: int = 0
    mops: list[FakeMop] = field(default_factory=list)
    exprs: list[FakeExpr] = field(default_factory=list)
    insns: list[FakeCInsn] = field(default_factory=list)
    pseudocode: list[FakeLine] = field(default_factory=list)
    microcode_fails: bool = False
    decompile_fails: bool = False
    reached_maturities: tuple[int, ...] = (CMAT_BUILT, CMAT_FINAL)

    @property
    def start_ea(self) -> int:
        return self.ea

    @property
    def end_ea(self) -> int:
        return self.ea + self.size

    def contains(self, ea: int) -> bool:
        return self.ea <= ea < self.end_ea


@dataclass
class Database:
    """Everything the fake IDA knows.  Tests build one per test."""

    base_ea: int = 0x400000
    image: bytes = b""
    big_endian: bool = False
    is_64bit: bool = True
    has_hexrays: bool = True
    encodings: list[str] = field(default_factory=lambda: ["UTF-8", "UTF-16LE"])
    # Everything ``decode_insn`` can decode, whether or not IDA defined it.
    instructions: dict[int, FakeInstruction] = field(default_factory=dict)
    # The heads IDA has actually defined, which is what ``Heads`` walks.
    code_heads: list[int] = field(default_factory=list)
    data_heads: list[int] = field(default_factory=list)
    # How far each defined head extends, for ``get_item_head``/``get_item_end``.
    item_sizes: dict[int, int] = field(default_factory=dict)
    functions: list[FakeFunction] = field(default_factory=list)
    names: dict[int, str] = field(default_factory=dict)
    # What the IDC evaluator resolves, mirroring IDC constants and symbols.
    idc_values: dict[str, int | str] = field(default_factory=dict)
    idc_evaluations: list[str] = field(default_factory=list)
    # Either ``(start, end)`` or ``(start, end, name)``.
    segments: list[tuple] | None = None

    # Recorded interactions, for tests that assert on the UI.
    wait_boxes: list[str] = field(default_factory=list)
    shown_addrs: list[int] = field(default_factory=list)
    info_messages: list[str] = field(default_factory=list)
    jumps: list[int] = field(default_factory=list)
    choosers: list = field(default_factory=list)
    answer: str | None = None

    # Cancellation: cancel once this many polls have happened.
    cancel_after: int | None = None
    polls: int = 0

    # How often the expensive Hex-Rays entry points were actually called.
    decompile_calls: int = 0
    microcode_calls: int = 0

    @property
    def min_ea(self) -> int:
        return self.base_ea

    @property
    def max_ea(self) -> int:
        return self.base_ea + len(self.image)

    def add_function(self, ea: int, **kwargs) -> FakeFunction:
        func = FakeFunction(ea, **kwargs)
        self.functions.append(func)
        return func

    def add_instruction(
        self, ea: int, length: int, *values, text: str = "", defined: bool = True
    ) -> None:
        """Make an instruction decodable at *ea*.

        ``defined=False`` leaves it out of the head list, modelling bytes that
        happen to decode but that IDA never disassembled.
        """
        self.instructions[ea] = FakeInstruction(
            length, [FakeOperand(value=v) for v in values], text
        )
        if defined:
            self.code_heads.append(ea)
            self.item_sizes[ea] = length

    def add_data(self, ea: int, length: int = 1) -> None:
        """Mark *ea* as a defined data item."""
        self.data_heads.append(ea)
        self.item_sizes[ea] = length

    def function(self, ea: int) -> FakeFunction | None:
        """The function starting at, or containing, *ea*."""
        exact = next((f for f in self.functions if f.ea == ea), None)
        if exact is not None:
            return exact
        return next((f for f in self.functions if f.contains(ea)), None)

    def poll_cancelled(self) -> bool:
        self.polls += 1
        return self.cancel_after is not None and self.polls > self.cancel_after


CURRENT = Database()


def reset(database: Database | None = None) -> Database:
    """Point the fake modules at a fresh database."""
    global CURRENT
    CURRENT = database if database is not None else Database()
    return CURRENT


# ---------------------------------------------------------------------------
# Byte search
# ---------------------------------------------------------------------------


class _CompiledPattern:
    def __init__(self):
        self.bytes = b""
        self.mask = b""


class compiled_binpat_vec_t(list):
    def push_back(self):
        entry = _CompiledPattern()
        self.append(entry)
        return entry

    def size(self):
        return len(self)


def _matches(entry: _CompiledPattern, chunk: bytes, bitwise: bool) -> bool:
    if len(chunk) < len(entry.bytes):
        return False
    for index, expected in enumerate(entry.bytes):
        actual = chunk[index]
        if not entry.mask:
            if actual != expected:
                return False
        elif bitwise:
            if (actual ^ expected) & entry.mask[index]:
                return False
        elif entry.mask[index] and actual != expected:
            return False
    return True


def bin_search(start_ea, end_ea, patterns, flags):
    """Masked matching over ``Database.image``."""
    db = CURRENT
    bitwise = bool(flags & BIN_SEARCH_BITMASK)
    addresses = range(start_ea, end_ea)
    if flags & BIN_SEARCH_BACKWARD:
        addresses = reversed(addresses)

    for ea in addresses:
        offset = ea - db.base_ea
        if offset < 0 or offset >= len(db.image):
            continue
        for index, entry in enumerate(patterns):
            if _matches(entry, db.image[offset : offset + len(entry.bytes)], bitwise):
                return ea, index
    return BADADDR, 0


def get_bytes(ea, size):
    db = CURRENT
    offset = ea - db.base_ea
    if offset < 0 or offset >= len(db.image):
        return None
    return db.image[offset : offset + size] or None


# ---------------------------------------------------------------------------
# Database properties and UI
# ---------------------------------------------------------------------------


def inf_get_min_ea():
    return CURRENT.min_ea


def inf_get_max_ea():
    return CURRENT.max_ea


def inf_is_be():
    return CURRENT.big_endian


def inf_is_64bit():
    return CURRENT.is_64bit


def show_wait_box(message):
    CURRENT.wait_boxes.append(message)


def hide_wait_box():
    pass


def show_addr(ea):
    CURRENT.shown_addrs.append(ea)


def user_cancelled():
    return CURRENT.poll_cancelled()


def info(message):
    CURRENT.info_messages.append(message)


def jumpto(ea):
    CURRENT.jumps.append(ea)
    return True


def get_name(ea):
    return CURRENT.names.get(ea, "")


def get_func_name(ea):
    func = CURRENT.function(ea)
    return func.name if func else ""


def get_encoding_qty():
    return len(CURRENT.encodings) + 1


def get_encoding_name(index):
    return CURRENT.encodings[index - 1]


def get_icon_id_by_name(name):
    return 0


def next_head(ea, max_ea):
    return min(ea + 1, max_ea)


def generate_disasm_line(ea, flags=0):
    insn = CURRENT.instructions.get(ea)
    return insn.text if insn else ""


def tag_remove(line):
    return line


def ask_str(default, history, title):
    return CURRENT.answer if CURRENT.answer is not None else default


def get_highlight(widget, flags):
    return None


def read_range_selection(widget):
    return False, BADADDR, BADADDR


VT_LONG = 2
VT_STR = 7
VT_INT64 = 9


class idc_value_t:
    """The value ``eval_idc_expr`` fills in, reduced to what the plugin reads."""

    def __init__(self):
        self.vtype = VT_LONG
        self.num = 0


def eval_idc_expr(value, ea, expr):
    """Resolve ``expr`` from ``idc_values``, reporting errors the IDC way.

    A value that does not fit a signed 32-bit long comes back as 64-bit, as
    it does on a 32-bit database.
    """
    CURRENT.idc_evaluations.append(expr)
    if expr not in CURRENT.idc_values:
        return f"1: Variable '{expr}' is undefined"

    resolved = CURRENT.idc_values[expr]
    if isinstance(resolved, str):
        value.vtype = VT_STR
        return None
    value.vtype = VT_INT64 if resolved.bit_length() > 31 else VT_LONG
    value.num = resolved
    return None


# ---------------------------------------------------------------------------
# Instruction decoding
# ---------------------------------------------------------------------------


class insn_t:
    def __init__(self):
        self.ea = BADADDR
        self.size = 0
        self.ops = [FakeOperand(type=o_void)]


def decode_insn(insn, ea):
    described = CURRENT.instructions.get(ea)
    if described is None:
        return 0
    insn.ea = ea
    insn.size = described.length
    insn.ops = list(described.ops) + [FakeOperand(type=o_void)]
    return described.length


def get_flags(ea):
    if ea in CURRENT.code_heads:
        return FF_CODE
    if ea in CURRENT.data_heads:
        return FF_DATA
    return FF_UNK


def is_code(flags):
    return flags & MS_CLS == FF_CODE


def is_head(flags):
    return bool(flags & FF_DATA)


def get_item_end(ea):
    return ea + CURRENT.item_sizes.get(ea, 1)


def get_item_head(ea):
    for head, size in CURRENT.item_sizes.items():
        if head <= ea < head + size:
            return head
    return ea


def _heads(start_ea, end_ea):
    """Every defined item head in the range, in address order."""
    heads = set(CURRENT.code_heads) | set(CURRENT.data_heads)
    return sorted(ea for ea in heads if start_ea <= ea < end_ea)


class _Segment:
    def __init__(self, start_ea, end_ea, name=".text"):
        self.start_ea = start_ea
        self.end_ea = end_ea
        self.name = name


def _segments() -> list[_Segment]:
    ranges = CURRENT.segments or [(CURRENT.min_ea, CURRENT.max_ea)]
    return [_Segment(*entry) for entry in ranges]


def _get_first_seg():
    segments = _segments()
    return segments[0] if segments else None


def _get_next_seg(start_ea):
    return next((s for s in _segments() if s.start_ea > start_ea), None)


def _getseg(ea):
    return next((s for s in _segments() if s.start_ea <= ea < s.end_ea), None)


def _get_segm_name(seg):
    return seg.name if seg is not None else ""


# ---------------------------------------------------------------------------
# Hex-Rays
# ---------------------------------------------------------------------------


def init_hexrays_plugin():
    return CURRENT.has_hexrays


class rangeset_t:
    def __init__(self):
        self.ranges: list[tuple[int, int]] = []

    def add(self, low, high):
        self.ranges.append((low, high))

    def contains(self, value):
        return any(low <= value < high for low, high in self.ranges)


class hexrays_failure_t:
    pass


class mba_ranges_t:
    def __init__(self, pfn):
        self.pfn = pfn


class _Mba:
    def __init__(self, func: FakeFunction, reqmat: int):
        self.func = func
        self.reqmat = reqmat

    def for_all_ops(self, visitor):
        for mop in self.func.mops:
            visitor.curins = mop.insn
            visitor.visit_mop(mop, None, False)


class _Cfunc:
    def __init__(self, func: FakeFunction):
        self.entry_ea = func.ea
        self.body = func
        self.pseudocode = func.pseudocode


def get_func(ea):
    return CURRENT.function(ea)


def gen_microcode(mbr, hf, retlist, flags, reqmat):
    CURRENT.microcode_calls += 1
    func = mbr.pfn
    if func is None or func.microcode_fails:
        return None
    return _Mba(func, reqmat)


_HOOKS: list = []


def decompile(ea):
    CURRENT.decompile_calls += 1
    func = CURRENT.function(ea)
    if func is None:
        return None
    if func.decompile_fails:
        raise RuntimeError(f"decompilation failed at {ea:#x}")
    cfunc = _Cfunc(func)
    for hook in _HOOKS:
        for maturity in func.reached_maturities:
            hook.maturity(cfunc, maturity)
    return cfunc


class Hexrays_Hooks:
    def hook(self):
        _HOOKS.append(self)

    def unhook(self):
        if self in _HOOKS:
            _HOOKS.remove(self)

    def maturity(self, cfunc, new_maturity):
        return 0


class mop_visitor_t:
    def __init__(self):
        self.curins = None

    def visit_mop(self, op, tif, is_target):
        return 0


class ctree_parentee_t:
    """Walks the scripted expression and statement lists of a ``FakeFunction``."""

    def __init__(self):
        self._current = None

    def apply_to(self, body, parent):
        for expr in body.exprs:
            self._current = expr
            self.visit_expr(expr)
        for insn in body.insns:
            self._current = insn
            self.visit_insn(insn)
        self._current = None

    def parent_expr(self):
        parent = getattr(self._current, "parent", None)
        return parent if isinstance(parent, FakeExpr) else None

    def parent_insn(self):
        parent = getattr(self._current, "parent", None)
        return parent if isinstance(parent, FakeCInsn) else None

    def visit_expr(self, expr):
        return 0

    def visit_insn(self, insn):
        return 0


# ---------------------------------------------------------------------------
# UI scaffolding
# ---------------------------------------------------------------------------


class Choose:
    CHCOL_PLAIN = 0
    CHCOL_EA = 0x100
    CHCOL_FNAME = 0x200
    CHCOL_HEX = 0x300
    CHCOL_DEC = 0x400
    NOTHING_CHANGED = 1
    ALL_CHANGED = 3

    def __init__(self, title, columns, flags=0):
        self.title = title
        self.chooser_columns = columns
        self.shown = False

    def Show(self, modal=False):
        self.shown = True
        self.OnInit()
        CURRENT.choosers.append(self)
        return 0

    def OnInit(self):
        return True

    def adjust_last_item(self, n):
        return [n]


CB_INIT = -1
CB_YES = -2
CB_CLOSE = -3
CB_INVISIBLE = -4
CB_DESTROYING = -5
CB_NO = -6
CB_CANCEL = -7


class _Control:
    _next_id = 1

    def __init__(self, **kwargs):
        self.id = _Control._next_id
        _Control._next_id += 1
        for key, value in kwargs.items():
            setattr(self, key, value)
        self.value = kwargs.get("value", kwargs.get("selval", 0))
        self.visible = True


class Form:
    FT_HTML_LABEL = "html"

    class StringInput(_Control):
        pass

    class StringLabel(_Control):
        def __init__(self, text="", tp=None):
            super().__init__(text=text, tp=tp)

    class FormChangeCb(_Control):
        def __init__(self, callback):
            super().__init__(callback=callback)

    class RadGroupControl(_Control):
        def __init__(self, names, value=0):
            super().__init__(names=names, value=value)

    class DropdownListControl(_Control):
        def __init__(self, items=(), readonly=True, selval=0):
            super().__init__(items=items, readonly=readonly, selval=selval)

    class ChkGroupControl(_Control):
        def __init__(self, names, value=0):
            super().__init__(names=names, value=value)

    def __init__(self, template, controls):
        self.template = template
        self.controls = controls
        for name, control in controls.items():
            setattr(self, name, control)
        for control in controls.values():
            for name in getattr(control, "names", ()):
                setattr(self, name, _Control())

    def Compile(self):
        return self, (self.template,)

    def Execute(self):
        return 1

    def Free(self):
        pass

    def ShowField(self, field, visible):
        field.visible = visible

    def GetControlValue(self, field):
        return field.value

    def SetControlValue(self, field, value):
        field.value = value


class action_handler_t:
    def __init__(self):
        pass


class action_ctx_base_t:
    def __init__(self, cur_ea=BADADDR, cur_value=BADADDR, widget=None, flags=0):
        self.cur_ea = cur_ea
        self.cur_value = cur_value
        self.widget = widget
        self.flags = flags

    def has_flag(self, flag):
        return bool(self.flags & flag)


class action_desc_t:
    def __init__(self, name, label, handler, hotkey=None, *args, **kwargs):
        self.name = name
        self.label = label
        self.handler = handler
        self.hotkey = hotkey


class addon_info_t:
    def __init__(self):
        self.id = ""
        self.name = ""
        self.producer = ""
        self.version = ""
        self.url = ""
        self.freeform = ""


class plugin_t:
    pass


ACF_HAS_SELECTION = 0x01
AST_ENABLE_ALWAYS = 1
# The real values, so a test can reason about the plugin's lifecycle flags.
PLUGIN_HIDE = 0x10
PLUGIN_FIX = 0x80
PLUGIN_KEEP = 2
SETMENU_APP = 0x01
HIST_SRCH = 0

REGISTERED_ACTIONS: dict[str, object] = {}


def register_action(desc):
    REGISTERED_ACTIONS[desc.name] = desc
    return True


def unregister_action(name):
    REGISTERED_ACTIONS.pop(name, None)
    return True


def attach_action_to_menu(path, name, flags):
    return True


def register_addon(addon):
    return 0


# ---------------------------------------------------------------------------
# Module installation
# ---------------------------------------------------------------------------


def _make_module(name: str, members: dict) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in members.items():
        setattr(module, key, value)
    return module


def install() -> None:
    """Register the fake modules in ``sys.modules``."""
    exported = {
        key: value
        for key, value in globals().items()
        if not key.startswith("_") and key not in {"install", "reset", "annotations"}
    }
    sys.modules["idaapi"] = _make_module("idaapi", exported)
    sys.modules["ida_bytes"] = _make_module(
        "ida_bytes",
        {
            "__to_bytevec": bytes,
            "get_bytes": get_bytes,
            "get_flags": get_flags,
            "is_code": is_code,
            "FF_CODE": FF_CODE,
            "FF_DATA": FF_DATA,
            "MS_CLS": MS_CLS,
        },
    )
    sys.modules["idautils"] = _make_module(
        "idautils",
        {
            "Functions": lambda: [f.ea for f in CURRENT.functions],
            "Heads": _heads,
        },
    )
    sys.modules["ida_segment"] = _make_module(
        "ida_segment",
        {
            "get_first_seg": _get_first_seg,
            "get_next_seg": _get_next_seg,
            "getseg": _getseg,
            "get_segm_name": _get_segm_name,
        },
    )
    sys.modules["ida_expr"] = _make_module(
        "ida_expr",
        {
            "idc_value_t": idc_value_t,
            "eval_idc_expr": eval_idc_expr,
            "VT_LONG": VT_LONG,
            "VT_STR": VT_STR,
            "VT_INT64": VT_INT64,
        },
    )
