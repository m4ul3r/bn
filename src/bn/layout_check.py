"""Validate partial layout expectations and compare only native type facts."""
from __future__ import annotations

from typing import Any

from .cli import decode_json_input
from .transport import BridgeError


_AGGREGATES = ("struct", "union", "class")
_MEMBER_KINDS = (*_AGGREGATES, "integer", "pointer", "array", "other")
_LAYOUT_FIELDS = {"size": int, "alignment": int, "kind": str}
_MEMBER_FIELDS = {
    "offset": int, "width": int, "signed": bool, "kind": str,
    "embedded": str, "type_id": str, "anonymous": bool,
}


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A last-key-wins decode could silently discard a failed check.
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _nonempty_object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not value:
        raise BridgeError(f"{path} must be a non-empty JSON object")
    return value


def _validate_fact(key: str, value: Any, *, member: str | None = None) -> None:
    fields = _LAYOUT_FIELDS if member is None else _MEMBER_FIELDS
    path = key if member is None else f"members.{member}.{key}"
    if key not in fields:
        raise BridgeError(f"Unknown layout expectation {path!r}")
    if key == "kind":
        choices = _AGGREGATES if member is None else _MEMBER_KINDS
        if value not in choices:
            raise BridgeError(f"{path!r} must be one of: {', '.join(choices)}")
    elif fields[key] is int:
        minimum = 1 if key == "alignment" else 0
        if type(value) is not int or value < minimum:
            raise BridgeError(f"{path!r} must be an integer >= {minimum} (bytes)")
    elif fields[key] is bool:
        if type(value) is not bool:
            raise BridgeError(f"{path!r} must be true or false")
    elif not isinstance(value, str) or not value.strip():
        raise BridgeError(f"{path!r} must be a non-empty string")


def parse_layout_expectation(raw: str) -> dict[str, Any]:
    value = decode_json_input(raw, refusal="Invalid layout JSON", object_pairs_hook=_unique_keys)
    expected = _nonempty_object(value, "Layout expectation")
    for key, fact in expected.items():
        if key != "members":
            _validate_fact(key, fact)
            continue
        for name, checks in _nonempty_object(fact, "members").items():
            if not name.strip():
                raise BridgeError("Expected member names must be non-empty")
            for field, target in _nonempty_object(checks, f"members.{name!r}").items():
                _validate_fact(field, target, member=name)
    return expected


def _member_index(layout: dict[str, Any], wanted: dict[str, Any]) -> dict[str, dict[str, Any] | None]:
    """Index requested names only; None means more than one member has this name."""
    rows = layout.get("members")
    if not isinstance(rows, list):
        raise BridgeError("Invalid verification_layout: expected a members list")
    index = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            raise BridgeError("Invalid verification_layout: cannot identify a member by name")
        name = row["name"]
        if name in wanted:
            index[name] = None if name in index else row
    return index


def _contradictory_member_type(row: dict[str, Any]) -> bool:
    # A partial reply may omit kind, but signedness and aggregate identity
    # still cannot both describe the member's own type.
    kind = row.get("kind")
    anonymous = row.get("anonymous")
    registered = row.get("embedded") is not None or row.get("type_id") is not None
    aggregate = registered or anonymous is not None
    if registered and anonymous is True:
        return True
    if row.get("signed") is not None:
        return aggregate or (kind is not None and kind != "integer")
    return aggregate and kind is not None and kind not in _AGGREGATES


def compare_layout(name: str, expected: dict[str, Any], result: Any) -> dict[str, Any]:
    layout = result.get("verification_layout") if isinstance(result, dict) else None
    if not isinstance(layout, dict):
        raise BridgeError("Bridge did not return verification_layout; update and restart the bridge "
                          "to use struct verify")

    checks = 0
    mismatches = []

    def check(path: str, wanted: Any, observed: Any, reason: str | None = None) -> None:
        nonlocal checks
        checks += 1
        if observed is None:
            reason = reason or "unknown"
        elif type(observed) is not type(wanted):  # True == 1 and False == 0 in Python.
            reason = "invalid type"
            observed = None
        elif observed != wanted:
            reason = "mismatch"
        else:
            return
        mismatches.append({"field": path, "expected": wanted, "observed": observed, "reason": reason})

    for key, target in expected.items():
        if key != "members":
            check(key, target, layout.get(key))
            continue
        index = _member_index(layout, target)
        for member, fields in target.items():
            row = index.get(member)
            problem = None
            if row is None:
                problem = "ambiguous member" if member in index else "missing member"
            conflict = row is not None and _contradictory_member_type(row)
            for field, wanted in fields.items():
                path = f"members.{member}.{field}"
                if conflict and field not in ("offset", "width"):
                    check(path, wanted, None, "contradictory type facts")
                else:
                    check(path, wanted, row.get(field) if row else None, problem)
    return {"kind": "struct_verification", "name": name, "ok": not mismatches,
            "checks": checks, "mismatches": mismatches}
