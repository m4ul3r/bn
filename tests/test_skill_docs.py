"""Guards for the shipped skill documents.

What the bn skill says is decided by measurement (`bench/`): agents read
SKILL.md, run `bn <command> --help` for anything it does not cover, and almost
never open a reference file, so the skill stays short. These guards keep what it
does say runnable -- every command a skill document shows parses with the real
parser -- and keep each document within a byte budget, because an agent pays for
the whole file on every task that loads it.
"""
from __future__ import annotations

import contextlib
import io
import re
import shlex
from pathlib import Path

import pytest

from bn import cli

SKILLS = Path(__file__).resolve().parents[1] / "skills"
DOCS = sorted(SKILLS.rglob("*.md"))

# Bytes. Raising one is a deliberate act: first cut what the addition makes
# redundant, and measure the change with `bench/run.py` before and after.
SIZE_BUDGETS = {
    "SKILL.md": 5_000,
    "reference/install.md": 7_000,
}

_SPAN = re.compile(r"`(bn [^`]+)`")
_SHELL_BLOCK = re.compile(r"```(?:bash|sh|shell|console)\n(.*?)```", re.S)
_OPTIONAL = re.compile(r"\[[^\]]*\]")
_SHELL_STOP = {"|", "||", "&&", ";", "2>&1"}
_ROUTING = {"-i", "--instance", "-t", "--target"}
# A command named in prose (`bn load`, `session start --instance-id`) is a
# name, not an invocation: it may leave out what the parser requires, but it
# may not name a command or flag the parser does not have.
_INCOMPLETE = ("the following arguments are required", "expected one argument")


def shown_commands(text: str) -> list[tuple[str, bool]]:
    """Every `bn ...` command *text* shows, paired with whether it is shown as a
    complete invocation: a line of a shell block is, an inline code span is not
    necessarily."""
    commands = [(match.group(1), False) for match in _SPAN.finditer(text)]
    for block in _SHELL_BLOCK.findall(text):
        commands += [(line.strip(), True) for line in block.replace("\\\n", " ").splitlines()
                     if line.strip().startswith("bn ")]
    return commands


def argv_of(command: str) -> list[str] | None:
    """The argv a shown command passes to `bn`, or None for a template: one
    whose command word is itself a placeholder (`bn <command> --help`), or one
    carrying the `…` the CLI prints for "the rest of your invocation".

    `[...]` marks an optional part and is dropped; the argv ends where the
    shell takes over (a pipe, a redirect, a heredoc). A trailing backslash is
    a markdown escape, not part of the command. Raises ValueError for quoting
    a shell cannot split."""
    if "…" in command:
        return None
    words = shlex.split(_OPTIONAL.sub("", command.rstrip("\\")), comments=True)[1:]
    for index, word in enumerate(words):
        if word in _SHELL_STOP or word.startswith(("<<", ">")):
            words = words[:index]
            break
    rest = list(words)
    while len(rest) >= 2 and rest[0] in _ROUTING:
        rest = rest[2:]
    if rest and rest[0].startswith("<"):
        return None
    return words


def parse_error(argv: list[str]) -> str | None:
    """What the real parser says about *argv*, or None when it accepts it."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.build_parser().parse_args(argv)
        except SystemExit as exc:
            if exc.code:
                return err.getvalue().strip().splitlines()[-1] if err.getvalue().strip() else f"exit {exc.code}"
    return None


@pytest.mark.parametrize("doc", DOCS, ids=lambda path: str(path.relative_to(SKILLS)))
def test_every_command_a_skill_shows_parses(doc: Path):
    """A shown command that does not parse costs the agent that copies it a
    call, and its trust in the rest of the page."""
    broken = {}
    for command, complete in shown_commands(doc.read_text(encoding="utf-8")):
        try:
            argv = argv_of(command)
        except ValueError as exc:
            broken[command] = f"unsplittable shell quoting: {exc}"
            continue
        error = None if argv is None else parse_error(argv)
        if error and (complete or not any(text in error for text in _INCOMPLETE)):
            broken[command] = error
    assert not broken, broken


def test_the_bn_skill_shows_its_core_commands():
    """The parse guard is only as good as its extraction: an empty harvest
    would pass every document vacuously."""
    commands = {" ".join(argv[:2]) for command, _ in shown_commands(
        (SKILLS / "bn" / "SKILL.md").read_text(encoding="utf-8"))
        if (argv := argv_of(command))}
    for expected in ("session start", "decompile <fn>", "strings <text>",
                     "symbol rename", "comment set", "save <path>"):
        assert any(command.startswith(expected) for command in commands), (expected, commands)


@pytest.mark.parametrize("argv,accepted", [
    (["decompile", "main", "--lines", "1:20"], True),
    (["decompile", "main", "--no-such-flag"], False),
    (["no-such-command"], False),
])
def test_the_parse_guard_tells_a_real_command_from_a_broken_one(argv, accepted):
    assert (parse_error(argv) is None) is accepted


def test_every_bn_skill_document_declares_a_size_budget():
    shipped = {str(path.relative_to(SKILLS / "bn")) for path in (SKILLS / "bn").rglob("*.md")}
    assert shipped == set(SIZE_BUDGETS), (
        "every bn skill document needs a budget, and a budget needs a document: "
        f"{sorted(shipped ^ set(SIZE_BUDGETS))}")


@pytest.mark.parametrize("document", sorted(SIZE_BUDGETS))
def test_a_bn_skill_document_stays_within_its_size_budget(document: str):
    size = len((SKILLS / "bn" / document).read_bytes())
    assert size <= SIZE_BUDGETS[document], (
        f"skills/bn/{document} is {size} bytes, over its {SIZE_BUDGETS[document]}-byte "
        "budget: cut what the addition makes redundant before raising it")
