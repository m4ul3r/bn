"""The one multi-target hint grammar, shared by the CLI and the bridge (#688).

The same condition -- several targets open, no selector -- is refused in two
places: the CLI pre-flight (`_implicit_target`, for `require_target=True`
commands) and the bridge resolver (`TargetManager.resolve` /
`_resolve_sole_target_for_close`, for everything else and for every raw
socket client). Before this module each rendered its own listing, so an agent
that learned one shape misparsed the other and every message improvement had
to be made twice.

Rows render the `-t` form, shell-quoted, because they are a copy-paste
contract: for some commands (`bn save`) the positional is an OUTPUT PATH, so
echoing a bare selector invites `bn save <selector>` -- a silent wrong-file
write -- and an unquoted selector with a space splits into exactly that shape.

Symlinked into ``src/bn_agent_bridge/`` like ``paths.py``, so the process that
prints the hint pre-flight and the process that prints it at resolve time
cannot drift.
"""
from __future__ import annotations

import re
import shlex
from typing import Any, Callable

SELECT_HINT_LINE = "Pass -t <selector> (--target) to choose one."
OPEN_TARGETS_HEADING = "Open targets:"
STABLE_ID_NOTE = "note: view_id / target_id are stable across `bn save`; only target_id is a selector"
VIEW_ID_NOTE = (
    "view_id is process-local and can be reused after restart. "
    "Use the selector or full target_id from `bn target list`, not a bare view number."
)
# #996 review: the tail of a destructive close's refusal when its selector named
# the target only through a `.bndb`-stripped alias. The bridge ends the message
# with this lead plus the shell-quoted LISTED selector (which resolves to
# exactly that target); the CLI replaces the tail with the spelling of the
# command that was run (`bn close -t X` / `bn target close X`).
LISTED_SELECTOR_LEAD = "close it by its listed selector instead: "


def is_bare_view_id(selector: object) -> bool:
    """Reserve every spelling a legacy view_id could have had (#1115).

    A stale pin must not fall through to a file named `2` or `2.bndb` either.
    A path such as `dir/2`, or a name like `002`, is unambiguous here.
    """
    value = str(selector).strip()
    return value.isascii() and value.isdecimal() and not value.startswith("0")


def _escape_controls(text: str) -> str:
    """*text* on one line: backslash, newline and carriage return escaped, so a
    crafted file name cannot start a line of its own in a listing."""
    return "".join(
        f"\\x{ord(char):02x}" if ord(char) < 32 or 127 <= ord(char) < 160
        else "\\\\" if char == "\\" else char
        for char in text
    )


def pending_load_hint(jobs: Any) -> str:
    """Suffix shared by target listings and resolution refusals on both sides."""
    if not isinstance(jobs, list):
        return ""
    lines = []
    for job in jobs:
        if not isinstance(job, dict):
            continue
        path = _escape_controls(str(job.get("path", "<unknown>")))
        lines.append(f"Detached load {job.get('state')}: {path} [job {job.get('job_id')}]")
        if job.get("status_command"):
            lines.append(f"  wait: {job['status_command']} --wait")
    return "\n" + "\n".join(lines) if lines else ""


def target_option(selector: str) -> str:
    """The `-t` argument for *selector*, shell-quoted. A selector starting with
    `-` would be read as the next option after a bare `-t`, so it is attached:
    `--target=<sel>` (#996 re-check)."""
    quoted = shlex.quote(selector)
    return f"--target={quoted}" if selector.startswith("-") else f"-t {quoted}"


def positional_selector(selector: str) -> str:
    """*selector* as a positional argument, shell-quoted, after `--` when it
    starts with `-` so argparse does not read it as an option (#996 re-check)."""
    quoted = shlex.quote(selector)
    return f"-- {quoted}" if selector.startswith("-") else quoted


def instance_option(instance_id: str) -> str:
    """The root `-i` argument for *instance_id*, shell-quoted; attached as
    `--instance=<id>` when the id starts with `-` (#1033 item 4)."""
    quoted = shlex.quote(instance_id)
    return f"--instance={quoted}" if instance_id.startswith("-") else f"-i {quoted}"


def instance_id_option(instance_id: str) -> str:
    """The `session start --instance-id` argument for *instance_id*, attached
    when the id starts with `-` (#1033 item 4)."""
    quoted = shlex.quote(instance_id)
    sep = "=" if instance_id.startswith("-") else " "
    return f"--instance-id{sep}{quoted}"


# The active row's marker is a trailing `(active)`, not a leading `*`: a
# leading `*` in a pasted raw row is a glob, which a populated directory
# expands into a file name the shell then runs as the command (#1033 item 2).
# A trailing `(` is a shell syntax error, so a pasted active row runs nothing.
ACTIVE_SUFFIX = "  (active)"


def target_row(target: dict[str, Any]) -> str:
    """One listing row, indent and active marker included."""
    selector = str(target.get("selector", ""))
    if any(ord(char) < 32 or 127 <= ord(char) < 160 for char in selector):
        selector = str(target.get("target_id") or selector)
    return (
        f"    {target_option(selector)}"
        f"  view_id={target.get('view_id', '')}"
        f"  target_id={target.get('target_id', '')}"
        f"  {shlex.quote(_escape_controls(str(target.get('filename', ''))))}"
        + (ACTIVE_SUFFIX if target.get("active") else "")
    )


def open_target_lines(
    targets: list[dict[str, Any]],
    *,
    row: Callable[[Any], str] = target_row,
) -> list[str]:
    """The `Open targets:` listing. ``row`` is injectable so the CLI, which
    renders rows out of a JSON reply rather than its own records, can keep its
    tolerance for a row that is not a dict."""
    return [OPEN_TARGETS_HEADING, *(row(target) for target in targets), STABLE_ID_NOTE]


def format_multi_target_hint(
    headline: str,
    targets: list[dict[str, Any]],
    *,
    row: Callable[[Any], str] = target_row,
) -> str:
    """``headline`` (the condition, which differs per refusal site) followed by
    the shared instruction line and listing."""
    return "\n".join([headline, SELECT_HINT_LINE, *open_target_lines(targets, row=row)])


_ROW_START = re.compile(r"^    (?:-t |--target=)")


def _parse_row(text: str) -> tuple[bool, str, str] | None:
    """``(active, selector, metadata)`` of one `target_row` (which may span
    lines when the quoted selector holds a newline), or None when *text* is
    not a complete row."""
    start = _ROW_START.match(text)
    if start is None:
        return None
    rest = text[start.end():]
    lexer = shlex.shlex(rest, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        selector = lexer.get_token()
    except ValueError:              # the quoted selector continues on a later line
        return None
    if selector is None:
        return None
    metadata = rest[lexer.instream.tell():].strip()
    if not metadata.startswith("view_id="):
        return None
    if is_bare_view_id(selector):
        # Legacy error replies carry an already-rendered listing rather
        # than JSON target rows. Use only the ID field, not filename text.
        identity = re.match(r"view_id=\S+  target_id=([0-9]+:[0-9]+:\S+)(?:  |$)", metadata)
        if identity is None:
            return None
        selector = identity.group(1)
    active = metadata.endswith(ACTIVE_SUFFIX)
    return active, selector, metadata.removesuffix(ACTIVE_SUFFIX) if active else metadata


def respell_for_positional(message: str, command: str) -> str:
    return _respell_rows(message, lambda selector: f"{command} {positional_selector(selector)}",
                         f"{command} <selector>")


def respell_for_option(message: str, argv: list[str]) -> str:
    """Render canonical parsed arguments, which contain no target selector."""
    command = shlex.join(argv)
    return _respell_rows(
        message, lambda selector: f"bn {target_option(selector)} {command}",
        "bn -t <selector> " + command,
    )


def _respell_rows(message: str, render: Callable[[str], str], example: str) -> str:
    """Render only grammar-valid listing rows, never row-shaped error prose."""
    # Only the final, complete listing is trusted. A typed selector in the
    # headline may itself contain row-shaped text or an entire fake listing.
    headings = ("\n" + OPEN_TARGETS_HEADING + "\n", "\nMatching targets:\n")
    heading = max(message.rfind(value) for value in headings)
    if heading < 0:
        return message
    prefix, listing = message[:heading + 1], message[heading + 1:]
    lines = listing.split("\n")
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line == SELECT_HINT_LINE:
            out.append(f"Run one of these to choose: {example}")
            index += 1
            continue
        parsed = None
        end = index
        if _ROW_START.match(line):
            # A quoted selector holding a newline continues the row; join
            # until it parses (bounded by the message).
            for end in range(index, len(lines)):
                parsed = _parse_row("\n".join(lines[index:end + 1]))
                if parsed is not None:
                    break
        if parsed is None:
            out.append(line)
            index += 1
            continue
        active, selector, metadata = parsed
        # The metadata is one line by construction: `target_row` escapes the
        # file name, and the parse stops at the end of the quoted selector.
        note = ("active  " if active else "") + metadata
        out.append(f"  {render(selector)}  # {note}")
        index = end + 1
    instruction = f"Run one of these to choose: {example}"
    return prefix.replace(SELECT_HINT_LINE, instruction) + "\n".join(out)
