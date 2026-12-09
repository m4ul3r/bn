"""The `bn` skill's command synopsis is generated, and its references stay small.

Two properties the hand-kept references lost over time:

* a synopsis line is the parser's own usage. The references used to carry
  hand-written `bn <command> [flags]` lines, pinned one flag at a time by
  whichever bug report noticed an omission; `bn.skill_synopsis` now renders the
  block from the `@command` registry and the Command index, and this module
  fails when a checked-in block is not what the generator renders;
* a reference is read whole, so its size is a cost every task pays. One file
  grew from 21 KB to 92 KB a paragraph at a time with every doc test green.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from bn import skill_synopsis

SKILL_DIR = Path(__file__).resolve().parents[1] / "skills" / "bn"

# Bytes. A budget is what the file costs an agent that opens it, so raising one
# is a deliberate act: first cut what the addition makes redundant, or move a
# specialist topic into its own reference and give it an index line. Cutting is
# checked the other way round: `tests/skill_evals/bn` asks an agent for verdicts
# the references must supply, so run it before and after a compression.
SIZE_BUDGETS = {
    "SKILL.md": 6_000,
    "reference/reading.md": 27_000,
    "reference/dataflow.md": 20_500,
    "reference/evidence.md": 12_500,
    "reference/classes.md": 13_500,
    "reference/decompile_warnings.md": 14_000,
    "reference/install.md": 7_000,
    "reference/mutating.md": 26_000,
    "reference/runtime.md": 21_000,
}


def test_the_checked_in_synopsis_blocks_are_what_the_generator_renders():
    stale = skill_synopsis.sync(SKILL_DIR, write=False)
    assert not stale, (
        f"stale synopsis blocks in {[path.name for path in stale]}: a command, flag "
        "or help string changed, or the Command index moved a command. Run "
        "`uv run python -m bn.skill_synopsis` and commit the result")


def test_a_synopsis_line_carries_no_terminal_colour(monkeypatch):
    """Python 3.14 colours argparse usage when the environment asks for it; a
    block generated in such a shell would be stale everywhere else."""
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("PYTHON_COLORS", raising=False)
    line = skill_synopsis.usage(skill_synopsis.cli.build_parser(), ("function", "list"))
    assert "\x1b" not in line, repr(line)


def test_a_block_explains_exactly_the_labels_it_uses():
    """A `+label` is not an argument, so a block that uses one unexplained
    sends an agent to type it; one explained but unused is noise."""
    parser = skill_synopsis.cli.build_parser()
    index = skill_synopsis.index_commands((SKILL_DIR / "SKILL.md").read_text(encoding="utf-8"))
    for reference, paths in index.items():
        _, _, *lines = skill_synopsis.render_block(paths, parser).splitlines()
        legend = [line for line in lines if line.startswith("# A +label")]
        rows = [line.split("  # ", 1)[0] for line in lines if line.startswith("bn ")]
        used = {word for row in rows for word in row.split() if word in skill_synopsis._LEGEND}
        explained = set(re.findall(r"(\+\w+) = ", legend[0])) if legend else set()
        assert used == explained, (reference, sorted(used ^ explained))


def test_a_synopsis_line_shows_every_flag_its_command_accepts():
    """The generator abbreviates shared flags to `+tags` and omits the universal
    ones; neither may cost a command a flag of its own."""
    parser = skill_synopsis.cli.build_parser()
    index = skill_synopsis.index_commands((SKILL_DIR / "SKILL.md").read_text(encoding="utf-8"))
    lost = {}
    for path in (path for paths in index.values() for path in paths):
        line = skill_synopsis.usage(parser, path)
        shown = set(re.findall(r"--[\w-]+", line))
        for tag, options in skill_synopsis._SHARED.items():
            if tag in line.split():
                shown |= options
        # An option is shown under whichever of its spellings argparse prints.
        missing = sorted(
            action.option_strings[0]
            for action in skill_synopsis._leaf(parser, path)._actions
            if action.option_strings and action.help is not argparse.SUPPRESS
            and not set(action.option_strings) & (skill_synopsis._UNIVERSAL | shown))
        if missing:
            lost[" ".join(path)] = missing
    assert not lost, f"the synopsis drops flags the parser accepts: {lost}"


def test_every_reference_declares_a_size_budget():
    shipped = {str(path.relative_to(SKILL_DIR)) for path in SKILL_DIR.rglob("*.md")}
    assert shipped == set(SIZE_BUDGETS), (
        "every skill document needs a budget, and a budget needs a document: "
        f"{sorted(shipped ^ set(SIZE_BUDGETS))}")


@pytest.mark.parametrize("document", sorted(SIZE_BUDGETS))
def test_a_reference_stays_within_its_size_budget(document):
    size = len((SKILL_DIR / document).read_bytes())
    assert size <= SIZE_BUDGETS[document], (
        f"skills/bn/{document} is {size} bytes, over its {SIZE_BUDGETS[document]}-byte "
        "budget. An agent pays for the whole file on every task that opens it: cut "
        "what the addition makes redundant or split the topic out before raising "
        "the budget")
