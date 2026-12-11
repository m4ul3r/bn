"""Row hints for collection envelopes built by the bridge or the CLI."""
from __future__ import annotations

from typing import Any


def annotate_row_fields(
    page: dict[str, Any], declared: tuple[str, ...], conditions: dict[str, str],
) -> None:
    """Name only keys safe to index on every row, in declaration then observed order.

    On empty pages the declaration stands in for the missing rows. A declared
    conditional key stays optional even when every row on this page carries it:
    the next page might not (#1037). Undeclared keys on some rows are optional too.
    """
    items = page["items"]
    counts = dict.fromkeys(declared, 0)
    for row in items:
        if not isinstance(row, dict):
            return  # Not a row collection (e.g. a list of strings).
        for key in row:
            counts[key] = counts.get(key, 0) + 1

    fields = [key for key, count in counts.items()
              if count == len(items) and key not in conditions]
    optional = {
        key: conditions.get(key, "present on some rows of this page only")
        for key, count in counts.items()
        if key in conditions or 0 < count < len(items)
    }
    if fields or optional:
        page["row_fields"] = fields
    if optional:
        page["row_fields_optional"] = optional
