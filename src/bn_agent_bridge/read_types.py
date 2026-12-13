"""Type listing and type-info lookups.

The ``types`` (list/search) and ``type_info`` read ops that used to live on
``BinaryNinjaBridge`` move here as module-level free functions, each taking the
``BridgeContext`` seam (``ctx``) in place of ``self``. ``BinaryNinjaBridge``
keeps a thin delegating shim for every name the test suite / op binders
reference (``_types``, ``_type_info``).

Outbound calls resolve through:
  * ``ctx`` -- the type-entry builders and resolver relocated to the seam in
    Stage 2/4: ``_resolve_view``, ``_find_type``, ``_type_entry`` (and
    ``_current_type_entry``). Relocating the type-entry builders to the seam is
    what breaks the ``read_types <-> mutation_engine`` cycle, so this module
    never imports the mutation engine.
  * ``_shared`` -- module-free helpers (``_validate_count``).

Import direction is one-way: this module NEVER imports ``bridge``, ``seam``,
or ``mutation_engine`` (design spec §3.2).
"""
from __future__ import annotations

from functools import partial
from typing import Any

from . import read_misc
from ._shared import _split_qualified_name, _type_class_name, _validate_count
from .read_listing import _analysis_state_fields


def _types(ctx, selector: str | None, *, query, offset: int, limit: int | None,
           count_only: bool = False):
    offset = _validate_count(offset, label="offset", minimum=0)
    limit = _validate_count(limit, label="limit", minimum=1, allow_none=True)
    bv = ctx._resolve_view(selector)
    items = []
    needle = str(query).lower() if query else None
    for name, type_obj in list(bv.types.items()):
        entry = ctx._type_entry(name, type_obj)
        if needle and needle not in entry["name"].lower() and needle not in entry["decl"].lower():
            continue
        items.append(entry)
    if count_only:
        return {"kind": "types", "count": len(items), "total": len(items),
                **_analysis_state_fields(bv)}
    items.sort(key=lambda item: item["name"].lower())
    # Honest paging envelope ({kind,items,total,offset,limit,returned,has_more}),
    # matching strings/imports/sections/function-list (#122/#131).
    result = read_misc._paged_list_result(items, offset=offset, limit=limit, kind="types")
    # #820: a --quick view's type set is what the loader parsed, not what analysis
    # would have synthesized, so the listing carries the same analysis-state
    # disclosure function list does -- the page is real, its completeness is not.
    result.update(_analysis_state_fields(bv))
    return result


# ``typedef struct { ... } Alias;`` is registered by BN the idiomatic C way: the
# body becomes a named struct (auto-named ``_Alias`` when anonymous) and ``Alias``
# becomes a NamedTypeReference to it, so the alias object itself carries no
# ``members``. A chain of typedefs can be arbitrarily long (and a malformed one
# even self-referential), so the follow is bounded.
_MAX_TYPEDEF_FOLLOW = 16


def _is_named_type_ref(type_obj) -> bool:
    """True if *type_obj* is BN's ``TypeClass.NamedTypeReference`` (11), i.e. a
    typedef alias rather than a concrete type. Duck-typed: the unit fakes carry a
    plain string type_class."""
    tc = getattr(type_obj, "type_class", None)
    if tc is None:
        return False
    try:
        if int(tc) == 11:  # TypeClass.NamedTypeReferenceClass
            return True
    except (TypeError, ValueError):
        pass
    name = str(getattr(tc, "name", None) or tc)
    return "NamedTypeReference" in name or "typedef" in name


def _follow_typedef(bv, resolved_name: str, type_obj):
    """Follow a typedef chain to the underlying registered type so struct-shaped
    reads can see the body's members (#674). Returns ``(name, type_obj, reason)``;
    *reason* is None when the chain was followed to a terminal type, and otherwise
    says why it could not be: an unresolvable reference, a cycle, or a chain
    past ``_MAX_TYPEDEF_FOLLOW``. A called-out reason is what lets the caller
    report an unresolvable alias distinctly from a type that really has no
    members. Each hop performs one view lookup: native ``target(bv)`` recursively
    follows the entire chain and would bypass both the budget and cycle guard."""
    seen: set[tuple[str, object]] = set()
    while _is_named_type_ref(type_obj):
        try:
            type_id = getattr(type_obj, "type_id", None)
            name = None if type_id else getattr(type_obj, "name", None)
            target = None
            if type_id or name:
                # Native lookups return fresh wrappers; Python object identity
                # cannot detect cycles. An ID is authoritative when present.
                key = ("id", type_id) if type_id else ("name", name)
                if key in seen:
                    return resolved_name, type_obj, "the typedef chain is cyclic"
                if len(seen) >= _MAX_TYPEDEF_FOLLOW:
                    return (resolved_name, type_obj,
                            f"the typedef chain is longer than {_MAX_TYPEDEF_FOLLOW} hops")
                seen.add(key)
                target = (bv.get_type_by_id(type_id) if type_id
                          else bv.get_type_by_name(name))
        except Exception:
            target = None
        if target is None:
            return (resolved_name, type_obj,
                    "its target type could not be resolved")
        registered = getattr(getattr(target, "registered_name", None), "name", None)
        if registered:
            resolved_name = str(registered)
        type_obj = target
    return resolved_name, type_obj, None


_STRUCTURE_KINDS = {
    "StructStructureType": "struct",
    "UnionStructureType": "union",
    "ClassStructureType": "class",
}
_MEMBER_KINDS = {
    "IntegerTypeClass": "integer",
    "PointerTypeClass": "pointer",
    "ArrayTypeClass": "array",
}


def _structure_kind(type_obj: Any) -> str | None:
    variant = getattr(type_obj, "type", None)
    return _STRUCTURE_KINDS.get(getattr(variant, "name", variant))


def _registered_identity(bv: Any, ref: Any) -> tuple[str | None, str | None]:
    """Verify the reference against its native registration, not a printed tag."""
    type_id = getattr(ref, "type_id", None)
    name = getattr(ref, "name", None)
    if not isinstance(type_id, str) or not type_id or not name:
        return None, None
    # The native components identify the registration even when the printed
    # spelling would select a different type (e.g. ["ui::Point"] vs ["ui", "Point"]).
    try:
        if bv.get_type_id(name) != type_id:
            return None, None
    except (AttributeError, KeyError, RuntimeError):
        return None, None  # No readable registration is not evidence of an identity.
    text = str(name)
    if "::" in text and getattr(name, "name", [text]) != _split_qualified_name(text):
        return None, type_id
    return text, type_id


def _byte_count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _add_member_details(bv: Any, member: Any, entry: dict[str, Any]) -> None:
    original = getattr(member, "type", None)
    terminal = original
    named = _is_named_type_ref(original)
    if named:
        _, terminal, error = _follow_typedef(bv, entry["name"], original)
        if error:
            terminal = None

    tc = _type_class_name(terminal)
    kind = signed = embedded = type_id = anonymous = None
    if tc == "StructureTypeClass":
        kind = _structure_kind(terminal)
        # A concrete copy can retain the original registered_name (even its
        # current ID) without following later changes to that registration.
        entry["named_reference"] = named
        if named:
            anonymous = False
            embedded, type_id = _registered_identity(bv, original)
        else:
            registration = getattr(original, "registered_name", ...)
            if registration is not ...:
                anonymous = registration is None
    elif tc:
        kind = _MEMBER_KINDS.get(tc, "other")
        if kind == "integer":
            flag = getattr(terminal, "signed", None)
            value = getattr(flag, "value", flag)
            if isinstance(value, bool) and getattr(flag, "confidence", 1):
                signed = value

    # The member's stored width, not the size of a possibly redeclared
    # target. A bitfield's storage unit is not its byte width.
    width = None if getattr(member, "bit_width", 0) else _byte_count(getattr(original, "width", None))
    entry.setdefault("offset", None)
    entry.update(width=width, signed=signed, kind=kind, embedded=embedded,
                 type_id=type_id, anonymous=anonymous)


def _type_info(ctx, selector: str | None, type_name: str, *,
               require_struct: bool = False) -> dict[str, Any]:
    bv = ctx._resolve_view(selector)
    resolved_name, type_obj = ctx._find_type(bv, type_name)
    if require_struct:
        resolved_name, type_obj, follow_error = _follow_typedef(bv, resolved_name, type_obj)
        if follow_error is not None:
            # The alias could not be followed at all: reporting "not a struct-like
            # type" here is actively wrong (it may well be struct-like) and hides
            # the real failure, so name the alias and the reason (#674 review).
            raise RuntimeError(
                f"Could not resolve typedef {resolved_name!r} to a struct: {follow_error}"
            )
    aggregate = _type_class_name(type_obj) == "StructureTypeClass"
    entry = ctx._type_entry(resolved_name, type_obj, bv,
                            enrich_member=partial(_add_member_details, bv) if aggregate else None)
    if require_struct and "members" not in entry:
        raise RuntimeError(f"Type is not a struct-like type: {resolved_name}")
    if aggregate:
        # Use the body actually selected by show (including alias and case
        # resolution), never a second lookup of the user's display spelling.
        _, type_id = _registered_identity(bv, getattr(type_obj, "registered_name", None))
        entry.update(size=_byte_count(getattr(type_obj, "width", None)),
                     alignment=_byte_count(getattr(type_obj, "alignment", None)),
                     aggregate_kind=_structure_kind(type_obj), type_id=type_id)
    return entry
