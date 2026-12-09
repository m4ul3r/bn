"""Generate the command synopsis blocks of the `bn` skill references.

The skill references are what an agent reads as the CLI's surface: a flag the
reference omits is a flag agents conclude does not exist. Hand-kept synopsis
lines drifted from the parser in both directions, so each reference carries one
generated block instead, delimited by ``BEGIN``/``END``:

* WHICH commands a reference lists comes from the skill's ``## Command index``
  (``- **Group** — `cmd`, ... → `reference/<file>.md```), so the map an agent
  reads first and the file it is sent to cannot disagree;
* HOW each command is spelled comes from the live argparse tree, so every flag
  the parser accepts is shown and none it lacks can be.

``python -m bn.skill_synopsis`` rewrites the blocks; ``--check`` exits 1 when
one is stale (``tests/test_skill_synopsis.py`` runs the same comparison).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from . import cli
from .paths import skills_source_dir

BEGIN = "<!-- synopsis:begin -->"
END = "<!-- synopsis:end -->"
INDEX_HEADING = "## Command index"

# Options every command carries; the block's first line names them once.
_UNIVERSAL = frozenset({"--help", "--help-full", "--format", "--out", "--instance", "--target"})
# Option sets many commands share, abbreviated to a `+tag` the block's legend
# spells out. They are real per-command capabilities (each is an explicit
# allow-list in the registry), so a command that lacks one must not show it.
_SHARED = {
    "+paged": frozenset({"--limit", "--offset"}),
    "+range": frozenset({"--min-address", "--max-address"}),
    "+est": frozenset({"--estimate-output"}),
    "+all": frozenset({"--all-instances", "--all-targets"}),
}
# What each label stands for, as the block's legend prints it. `--out` is
# universal and so not shown per command, which hides that argparse makes it
# exclusive with `--estimate-output`: the legend has to say so.
_LEGEND = {
    "+paged": "[--limit N] [--offset N]",
    "+range": "[--min-address ADDR] [--max-address ADDR]",
    "+est": "[--estimate-output] (instead of --out, never with it)",
    "+all": "[--all-instances] [--all-targets]",
}
_HEADER = ("# Every command also takes -i/--instance ID, --format {text,json,ndjson} and --out FILE;"
           " a command that reads a target takes -t/--target SELECTOR.")

_INDEX_LINE = re.compile(r"\s*[-*+] +\*\*[^*]+\*\* — (?P<entries>.*) → `(?P<pointer>[^`]+)`\s*$")
_INDEX_ENTRY = re.compile(
    r"`(?P<cmd>[a-z][a-z -]*(?:/[a-z-]+)*)(?: \[(?P<optional>[a-z]+)\])?`(?: \([^)]*\))?")


def index_commands(skill_text: str) -> dict[str, list[tuple[str, ...]]]:
    """Reference file -> the command paths the index sends an agent there for, in index order."""
    if skill_text.count(INDEX_HEADING) != 1:
        raise ValueError(f"expected exactly one {INDEX_HEADING!r} section")
    section = skill_text.split(INDEX_HEADING, 1)[1].split("\n", 1)[1].split("\n## ", 1)[0]
    commands: dict[str, list[tuple[str, ...]]] = {}
    for line in filter(str.strip, section.splitlines()):
        parsed = _INDEX_LINE.match(line)
        if parsed is None:
            raise ValueError(f"unreadable Command index line: {line!r}")
        owned = commands.setdefault(parsed["pointer"], [])
        for raw in filter(None, map(str.strip, parsed["entries"].split(","))):
            entry = _INDEX_ENTRY.fullmatch(raw)
            if entry is None:
                raise ValueError(f"unreadable Command index entry: {raw!r}")
            *prefix, last = entry["cmd"].split()
            paths = [(*prefix, alternative) for alternative in last.split("/")]
            if entry["optional"]:
                paths += [(*path, entry["optional"]) for path in paths]
            owned.extend(paths)
    return commands


def _leaf(parser: argparse.ArgumentParser, path: tuple[str, ...]) -> argparse.ArgumentParser:
    for name in path:
        subparsers = next(action for action in parser._actions
                          if isinstance(action, argparse._SubParsersAction))
        parser = subparsers.choices[name]
    return parser


def usage(parser: argparse.ArgumentParser, path: tuple[str, ...]) -> str:
    """`bn <path> <flags and positionals> <+tags>` for one registered command, on one line."""
    leaf = _leaf(parser, path)
    shown = [action for action in leaf._actions
             if not isinstance(action, argparse._SubParsersAction)
             and not set(action.option_strings) & _UNIVERSAL
             and action.help is not argparse.SUPPRESS]
    # A member of a mutually exclusive group the usage renders stays where it
    # is: `--linear [N] | --limit` says something `+paged` would not.
    kept = {id(action) for action in shown}
    grouped = {id(action) for group in leaf._mutually_exclusive_groups
               if all(id(member) in kept for member in group._group_actions)
               for action in group._group_actions}
    free = {option for action in shown if id(action) not in grouped
            for option in action.option_strings}
    tags = [tag for tag, options in _SHARED.items() if options <= free]
    abbreviated = frozenset().union(*(_SHARED[tag] for tag in tags))
    shown = [action for action in shown
             if id(action) in grouped or not set(action.option_strings) & abbreviated]
    # `color=False`: Python 3.14 colours usage by default when the environment
    # asks for it, and an escape sequence must never reach a checked-in block.
    formatter = argparse.HelpFormatter("bn " + " ".join(path), width=1 << 20, color=False)
    formatter.add_usage(None, shown, leaf._mutually_exclusive_groups, prefix="")
    return " ".join([*formatter.format_help().split(), *tags])


def render_block(paths: list[tuple[str, ...]], parser: argparse.ArgumentParser) -> str:
    helps = {spec["path"]: spec["help"] for spec in cli._COMMANDS}
    rows: list[str] = []
    used: set[str] = set()
    for path in paths:
        if path not in helps:
            raise ValueError(f"the Command index names an unregistered command: {' '.join(path)}")
        line = usage(parser, path)
        used.update(word for word in line.split() if word in _LEGEND)
        rows.append(f"{line}  # {' '.join(helps[path].split())}")
    header = [_HEADER]
    if used:
        header.append("# A +label is shorthand, not an argument: " + "; ".join(
            f"{tag} = {meaning}" for tag, meaning in _LEGEND.items() if tag in used))
    return "\n".join([BEGIN, "```bash", *header, *rows, "```", END])


def sync(skill_dir: Path, *, write: bool) -> list[Path]:
    """Regenerate every synopsis block under *skill_dir*; return the files that were stale."""
    parser = cli.build_parser()
    index = index_commands((skill_dir / "SKILL.md").read_text(encoding="utf-8"))
    stale: list[Path] = []
    for pointer, paths in index.items():
        reference = skill_dir / pointer
        text = reference.read_text(encoding="utf-8")
        if text.count(BEGIN) != 1 or text.count(END) != 1:
            raise ValueError(f"{reference} needs exactly one {BEGIN} ... {END} block")
        head, rest = text.split(BEGIN, 1)
        updated = head + render_block(paths, parser) + rest.split(END, 1)[1]
        if updated != text:
            stale.append(reference)
            if write:
                reference.write_text(updated, encoding="utf-8")
    return stale


def main(argv: list[str] | None = None) -> int:
    options = argparse.ArgumentParser(prog="python -m bn.skill_synopsis", description=__doc__)
    options.add_argument("--check", action="store_true",
                         help="Report stale blocks and exit 1 instead of rewriting them")
    args = options.parse_args(argv)
    stale = sync(skills_source_dir() / "bn", write=not args.check)
    for reference in stale:
        print(f"{'stale' if args.check else 'updated'}: {reference}")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
