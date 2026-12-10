"""Unit tests for the IL walk helpers (no Binary Ninja required).

``il_walk`` is import-free of ``binaryninja``, so it is driven with small
duck-typed fakes.
"""
from __future__ import annotations

from types import SimpleNamespace

from bn_agent_bridge import il_walk


def _op(name):
    return SimpleNamespace(name=name)


def _const_ptr(addr):
    return SimpleNamespace(operation=_op("MLIL_CONST_PTR"), constant=addr)


def _import(name, got_slot):
    return SimpleNamespace(operation=_op("MLIL_IMPORT"), name=name, constant=got_slot)


def _func(name, start, instructions):
    ssa = SimpleNamespace(instructions=instructions)
    return SimpleNamespace(name=name, start=start, mlil=SimpleNamespace(ssa_form=ssa))


def _tailcall_thunk(name, start, target_addr):
    return _func(name, start, [
        SimpleNamespace(operation=_op("MLIL_TAILCALL_SSA"), dest=_const_ptr(target_addr)),
    ])


def _leaf_func(name, start):
    return _func(name, start, [SimpleNamespace(operation=_op("MLIL_RET"))])


def _call(dest):
    return SimpleNamespace(operation=_op("MLIL_CALL_SSA"), dest=dest)


class _BV:
    def __init__(self, funcs):
        self._funcs = funcs

    def get_function_at(self, addr):
        return self._funcs.get(addr)


class _BVSym(_BV):
    def __init__(self, funcs, sym_names):
        super().__init__(funcs)
        self._sym_names = sym_names

    def get_symbols_by_name(self, name):
        addr = self._sym_names.get(name)
        return [SimpleNamespace(address=addr)] if addr is not None else []

    def get_symbol_by_raw_name(self, name):
        addr = self._sym_names.get(name)
        return SimpleNamespace(address=addr) if addr is not None else None


def test_extract_dest_address_import_name_before_constant():
    # .constant is the GOT slot; the import name resolves to the real entry
    bv = _BVSym({0x401050: _leaf_func("memcpy", 0x401050)}, {"memcpy": 0x401050})
    assert il_walk.extract_dest_address(bv, _import("memcpy", 0x600000)) == 0x401050


def test_extract_dest_address_const_ptr_without_symbol_apis():
    # a view with no symbol-lookup APIs must fall back to .constant, not crash
    assert il_walk.extract_dest_address(_BV({}), _const_ptr(0x401070)) == 0x401070


def test_follow_thunk_single_tailcall_resolves_target():
    real = _leaf_func("real_impl", 0x401200)
    thunk = _tailcall_thunk("j_real_impl", 0x401100, 0x401200)
    bv = _BV({0x401200: real, 0x401100: thunk})
    assert il_walk.follow_thunk(bv, thunk) is real


def test_follow_thunk_non_thunk_returns_none():
    real = _leaf_func("real_impl", 0x401200)
    assert il_walk.follow_thunk(_BV({0x401200: real}), real) is None


def test_follow_thunk_self_loop_returns_none():
    # a PLT stub whose tailcall resolves back to itself must not loop forever
    selfish = _tailcall_thunk("plt_stub", 0x401100, 0x401100)
    assert il_walk.follow_thunk(_BV({0x401100: selfish}), selfish) is None


def test_follow_thunk_two_step_cycle_terminates():
    a = _tailcall_thunk("a", 0x401100, 0x401200)
    b = _tailcall_thunk("b", 0x401200, 0x401100)
    bv = _BV({0x401100: a, 0x401200: b})
    assert il_walk.follow_thunk(bv, a) is b  # deepest target before the cycle closes


def test_follow_thunk_long_cycle_terminates():
    a = _tailcall_thunk("a", 0x401100, 0x401200)
    b = _tailcall_thunk("b", 0x401200, 0x401300)
    c = _tailcall_thunk("c", 0x401300, 0x401100)
    bv = _BV({0x401100: a, 0x401200: b, 0x401300: c})
    assert il_walk.follow_thunk(bv, a) is c


def test_follow_thunk_multi_hop_chain_resolves_deepest():
    real = _leaf_func("real_impl", 0x401300)
    a = _tailcall_thunk("a", 0x401100, 0x401200)
    b = _tailcall_thunk("b", 0x401200, 0x401300)
    bv = _BV({0x401100: a, 0x401200: b, 0x401300: real})
    assert il_walk.follow_thunk(bv, a) is real


def test_resolve_call_target_direct_const():
    target = _leaf_func("read", 0x401070)
    rt = il_walk.resolve_call_target(_BV({0x401070: target}), _call(_const_ptr(0x401070)))
    assert rt.function is target
    assert rt.address == 0x401070


def test_resolve_call_target_import_name():
    target = _leaf_func("memcpy", 0x401050)
    bv = _BVSym({0x401050: target}, {"memcpy": 0x401050})
    rt = il_walk.resolve_call_target(bv, _call(_import("memcpy", 0x600000)))
    assert rt.function is target


def test_resolve_call_target_does_not_follow_thunks():
    real = _leaf_func("real_impl", 0x401200)
    thunk = _tailcall_thunk("j_real_impl", 0x401100, 0x401200)
    bv = _BV({0x401100: thunk, 0x401200: real})
    assert il_walk.resolve_call_target(bv, _call(_const_ptr(0x401100))).function is thunk


def test_resolve_call_target_unresolved_indirect():
    dest = SimpleNamespace(operation=_op("MLIL_VAR_SSA"))
    rt = il_walk.resolve_call_target(_BV({}), _call(dest))
    assert rt.address is None
    assert rt.function is None


def test_function_at_normalizes_thumb_low_bit():
    target = SimpleNamespace(name="handler", start=0x8000)
    bv = _BV({0x8000: target})
    # Even address resolves directly; odd (Thumb-tagged) falls back to addr & ~1.
    assert il_walk.function_at(bv, 0x8000) is target
    assert il_walk.function_at(bv, 0x8001) is target
    assert il_walk.function_at(bv, 0x9000) is None  # genuinely absent
    assert il_walk.function_at(object(), 0x8000) is None  # no get_function_at
