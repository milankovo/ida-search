"""Accessors for Hex-Rays data that has no stable public API.

Everything in this module reaches for a SWIG attribute that IDA does not
promise to keep: ``cnumber_t._value``, ``fnumber_t._float``, the ``cswitch``
payload of a ``cinsn_t``.  Keeping them here means one file to check when a
new IDA release moves something, instead of a search through the backends.

The accessors are deliberately written against duck-typed objects rather than
``idaapi`` types, so they can be exercised without IDA.

Targets IDA 9.x.
"""

from __future__ import annotations

import typing


def iter_numeric_values(expr) -> typing.Iterator[int]:
    """Yield every integer a ctree expression exposes, in preference order.

    Hex-Rays number nodes surface their value through more than one attribute
    depending on the operand kind and maturity, and which one is populated is
    not predictable.  Collecting all of them means exact and range matches do
    not depend on guessing right.
    """
    seen: set[int] = set()

    n = getattr(expr, "n", None)
    raw_value = getattr(n, "_value", None)
    if raw_value is not None:
        value = int(raw_value)
        seen.add(value)
        yield value

    numval = getattr(expr, "numval", None)
    if callable(numval):
        try:
            value = int(typing.cast(typing.Any, numval()))
        except (TypeError, ValueError):
            value = None
        if value is not None and value not in seen:
            seen.add(value)
            yield value

    obj_ea = getattr(expr, "obj_ea", None)
    if obj_ea is not None:
        value = int(obj_ea)
        if value not in seen:
            yield value


def float_value(carrier) -> float | None:
    """Read the Python float out of an ``fpc``-carrying node, if present.

    *carrier* is a ``cexpr_t`` or ``mop_t``; both expose their floating-point
    constant as ``fpc.fnum``, whose value lives in the private ``_float``.
    """
    fpc = getattr(carrier, "fpc", None)
    if fpc is None:
        return None
    fnum = getattr(fpc, "fnum", None)
    if fnum is None or not hasattr(fnum, "_float"):
        return None
    return fnum._float


def switch_payload(insn):
    """Return the switch payload of a ``cit_switch`` instruction, or ``None``."""
    switch = getattr(insn, "cswitch", None)
    if switch is not None:
        return switch

    specific = getattr(insn, "to_specific_type", None)
    if specific is not None:
        return getattr(specific, "cswitch", None)

    return None


def iter_switch_case_values(switch) -> typing.Iterator[int]:
    """Yield the integer case labels of a switch payload."""
    if switch is None:
        return

    for case in getattr(switch, "cases", ()):
        for value in getattr(case, "values", ()):
            yield int(value)
