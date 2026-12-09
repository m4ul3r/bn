"""MLIL-SSA IL helpers + call/thunk resolution.

Import-free of ``binaryninja``: all BN access is via duck-typed attributes on
passed objects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# --------------------------------------------------------------------------
# small IL helpers (defensive getattr style, matching bridge.py)
# --------------------------------------------------------------------------

def op_name(item: Any) -> str:
    operation = getattr(item, "operation", None)
    name = getattr(operation, "name", None)
    return str(name) if name else str(operation)


def var_key(v: Any) -> tuple[str, Any]:
    """Stable identity for a Variable or the base of an SSAVariable."""
    base = getattr(v, "var", v)
    ident = getattr(base, "identifier", None)
    if ident is not None:
        try:
            return ("id", int(ident))
        except Exception:
            pass
    return ("name", str(getattr(base, "name", base)))


def function_at(bv: Any, addr: int | None) -> Any | None:
    """``get_function_at`` with ARM/Thumb low-bit normalization.

    A code pointer on ARM carries the Thumb tag in its LSB, so an indirect/
    value-set target address can be odd while the function lives at ``addr & ~1``.
    The exact lookup is tried first (raw address preserved for diagnostics), then
    the normalized one (#89). Returns None when neither resolves or *bv* lacks
    ``get_function_at`` (the synthetic test fakes).
    """
    if addr is None or not hasattr(bv, "get_function_at"):
        return None
    try:
        fn = bv.get_function_at(addr)
    except Exception:
        fn = None
    if fn is None and (addr & 1):
        try:
            fn = bv.get_function_at(addr & ~1)
        except Exception:
            fn = None
    return fn


# --------------------------------------------------------------------------
# unified call-target / thunk resolver
# --------------------------------------------------------------------------
# "What does this call target, through thunks?" Kept import-free of
# binaryninja: all BN access is via duck-typed methods on the passed objects,
# and symbol-table lookups are guarded so the resolver degrades gracefully
# against the synthetic fakes the tests use.


def _mlil_ssa(fn: Any) -> Any:
    """MLIL SSA form of a function, tolerating the ``mlil`` vs ``medium_level_il``
    attribute alias (real BN exposes both; the test fakes expose only ``mlil``)."""
    mlil = getattr(fn, "mlil", None) or getattr(fn, "medium_level_il", None)
    if mlil is None:
        return None
    return getattr(mlil, "ssa_form", None)


def _ssa_instructions(ssaf: Any) -> list[Any]:
    """All SSA instructions, preferring ``.instructions`` and falling back to
    flattening ``.basic_blocks`` (both are valid on real BN)."""
    try:
        return list(ssaf.instructions)
    except Exception:
        out: list[Any] = []
        for block in (getattr(ssaf, "basic_blocks", None) or []):
            try:
                out.extend(list(block))
            except Exception:
                continue
        return out


def _symbols_by_name(bv: Any, name: str) -> list[Any]:
    fn = getattr(bv, "get_symbols_by_name", None)
    if fn is None:
        return []
    try:
        return list(fn(name) or [])
    except Exception:
        return []


def _symbol_by_raw_name(bv: Any, name: str) -> Any:
    fn = getattr(bv, "get_symbol_by_raw_name", None)
    if fn is None:
        return None
    try:
        return fn(name)
    except Exception:
        return None


def extract_dest_address(bv: Any, dest: Any) -> int | None:
    """Numeric address of a call/tailcall destination expression, or None.

    Handles a raw int, MLIL_CONST_PTR (``.constant``), and MLIL_IMPORT. For
    imports the symbol name is resolved *before* ``.constant`` because
    ``.constant`` is the GOT slot, not the function entry point.
    """
    try:
        return int(dest)
    except (ValueError, TypeError):
        pass
    name = getattr(dest, "name", None) or str(dest)
    if name:
        for sym in _symbols_by_name(bv, name):
            fn = bv.get_function_at(sym.address)
            if fn is not None:
                return int(fn.start)
        sym = _symbol_by_raw_name(bv, name)
        if sym is not None:
            fn = bv.get_function_at(sym.address)
            if fn is not None:
                return int(fn.start)
    addr = getattr(dest, "constant", None)
    if addr is not None:
        return int(addr)
    return None


def follow_thunk(bv: Any, fn: Any) -> Any | None:
    """If *fn* is a single-instruction tailcall thunk, return its real target.

    Follows thunk chains (PLT stubs, GCC veneers) iteratively, guarding against
    cycles of *any* length via a visited-set of function starts. The old
    recursive form only rejected a direct A->A self-loop, so a multi-step
    tailcall cycle in the binary (A->B->A, or longer) recursed without bound and
    raised ``RecursionError``. Returns the deepest resolved target, or None when
    *fn* is not a thunk.
    """
    seen: set[int] = {int(getattr(fn, "start", -1))}
    cur = fn
    result: Any | None = None
    while True:
        ssa = _mlil_ssa(cur)
        if ssa is None:
            break
        instructions = _ssa_instructions(ssa)
        if len(instructions) != 1:
            break
        insn = instructions[0]
        if "TAILCALL" not in op_name(insn):
            break
        dest = getattr(insn, "dest", None)
        if dest is None:
            break
        addr = extract_dest_address(bv, dest)
        if addr is None:
            break
        target = bv.get_function_at(addr)
        if target is None:
            target = bv.get_function_at(addr & ~1)
        if target is None or int(getattr(target, "start", -2)) in seen:
            break
        seen.add(int(getattr(target, "start", -1)))
        result = target
        cur = target
    return result


@dataclass
class ResolvedTarget:
    """Result of resolving a call instruction's callee."""
    address: int | None         # entry of the resolved function
    function: Any | None        # bv function object, or None


def resolve_call_target(bv: Any, call_insn: Any) -> ResolvedTarget:
    """Resolve a call instruction's callee to a function.

    Direct numeric/``.constant`` dest first, then import-name resolution (the
    primary path for PLT stubs, where ``.constant`` is a GOT slot). Thunks are
    not followed and value-sets are not consulted.
    """
    dest = getattr(call_insn, "dest", None)
    if dest is None:
        return ResolvedTarget(None, None)

    fn = None
    try:
        addr = int(dest)
    except (ValueError, TypeError):
        addr = getattr(dest, "constant", None)
    if addr is not None and addr != 0:
        fn = bv.get_function_at(int(addr))
        if fn is None:
            fn = bv.get_function_at(int(addr) & ~1)

    if fn is None:
        name = getattr(dest, "name", None)
        if name:
            for sym in _symbols_by_name(bv, name):
                fn = bv.get_function_at(sym.address)
                if fn is not None:
                    break
            if fn is None:
                sym = _symbol_by_raw_name(bv, name)
                if sym is not None:
                    fn = bv.get_function_at(sym.address)

    if fn is None:
        return ResolvedTarget(None, None)

    return ResolvedTarget(int(getattr(fn, "start", 0)), fn)

