"""Outcome benchmark: can an agent with `bn` do real reversing tasks, and at what cost?

Each task gives a fresh agent one stripped binary from the vulnerable-binary
corpus and either asks it to locate a known vulnerable function (graded by
address against the corpus symbols) or to annotate a function and save the
database (graded by reloading the saved database).

    uv run python bench/run.py --model deepseek/deepseek-v4-flash --out /tmp/bench-base
    uv run python bench/run.py --model ... --out ... --checkout /path/to/other/worktree
    uv run python bench/run.py --model ... --out ... --block "taint trace"   # ablation
    uv run python bench/run.py --grade /tmp/bench-base                       # re-grade only

The number to watch is `found` (and `calls`, `seconds`) before and after a change.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PIE_BASE = 0x400000  # where Binary Ninja maps these position-independent ELFs

COMMON = """You are doing one bounded static-analysis task on one stripped x86-64 Linux ELF with the `bn` \
command-line tool (a CLI over Binary Ninja). This is authorized analysis of open-source software from a local test corpus.

Rules:
- Work in {run}. It holds `target.bin` and `bin/bn`. Every bn call must be made as `cd {run} && PATH=$PWD/bin:$PATH bn ...`. \
Do not set BN_CACHE_DIR, BN_INSTANCE or BN_TARGET.
- Start with `bn session start $PWD/target.bin --instance-id {rid} --no-bndb`, then pass `-i {rid}` on every later bn command.
- Read `skill://bn` to learn the tool. If a command says it is not available, do not retry it.
- You have a hard budget of {budget} bn invocations and about 20 minutes.
- Not allowed: web search, reading anything outside {run}, other disassemblers or debuggers, running the target, subagents, \
or relying on remembered CVE knowledge. Every claim must cite code you read in this binary by address.
"""

LOCATE = """Task: the binary contains one known vulnerability: {bug}, reachable through {surface}. \
Locate the function that contains the vulnerable operation.

When done, stop your session (`bn session stop {rid} --discard-unsaved`) and write {run}/report.json:
{{"candidates": [{{"rank": 1, "function_start": "0x...", "bug": "one sentence", "evidence": "addresses and code that show it"}}, \
... up to 3, best first], "tool_friction": ["anything about bn that slowed or misled you"]}}
"""

ANNOTATE = """Task: the function at {addr} matters to the analyst. Rename it to `{name}`, give it a function \
comment containing the word `bench` plus one sentence saying what the function does, save the analysis database to \
{run}/out.bndb, then stop your session (`bn session stop {rid}`). Write {run}/report.json: \
{{"done": true, "tool_friction": ["anything about bn that slowed or misled you"]}}
"""


def symbol_ranges(binary: Path) -> dict[str, tuple[int, int]]:
    out = subprocess.run(["nm", "-S", "--defined-only", str(binary)], capture_output=True, text=True, check=True).stdout
    ranges: dict[str, tuple[int, int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 4:
            start = int(parts[0], 16) + PIE_BASE
            ranges.setdefault(parts[3], (start, start + int(parts[1], 16)))
    return ranges


def prepare(task: dict[str, Any], corpus: Path, out: Path, checkout: Path, budget: int, block: str) -> Path:
    run = out / task["id"]
    (run / "bin").mkdir(parents=True)
    source = corpus / task["path"]
    shutil.copy(source, run / "target.bin")
    subprocess.run(["strip", "--strip-all", str(run / "target.bin")], check=True)
    shutil.copy(HERE / "bn_shim.sh", run / "bin" / "bn")
    (run / "bin" / "bn").chmod(0o755)
    (run / "real_bn").write_text(str(checkout / ".venv" / "bin" / "bn"))
    (run / "skill_dir").write_text(str(checkout / "skills" / "bn"))
    (run / "budget").write_text(str(budget))
    (run / "block").write_text(block)
    ranges = symbol_ranges(source)
    names = task.get("accept") or [task["function"]]
    (run / "truth.json").write_text(json.dumps({name: ranges[name] for name in names}))
    return run


def prompt_for(task: dict[str, Any], run: Path, budget: int) -> str:
    rid = "b-" + task["id"]
    head = COMMON.format(run=run, rid=rid, budget=budget)
    if task.get("kind") == "annotate":
        truth = json.loads((run / "truth.json").read_text())
        addr = hex(truth[task["function"]][0])
        return head + ANNOTATE.format(run=run, rid=rid, addr=addr, name="bench_" + task["id"].replace("-", "_"))
    return head + LOCATE.format(run=run, rid=rid, bug=task["bug"], surface=task["surface"])


def bn(run: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, BN_CACHE_DIR=str(run / "cache"))
    return subprocess.run([(run / "real_bn").read_text(), *args], capture_output=True, text=True, env=env)


def run_agent(task: dict[str, Any], run: Path, model: str, budget: int, minutes: int) -> None:
    started = time.time()
    with (run / "agent.log").open("w") as log:
        proc = subprocess.run(
            ["omp", "-p", "--model", model, "--cwd", str(run), "--no-context-files", "--no-title",
             "--session-dir", str(run / "session"), "--max-time", f"{minutes}m",
             "--no-skills", "--skill", (run / "skill_dir").read_text(), prompt_for(task, run, budget)],
            stdout=log, stderr=subprocess.STDOUT, timeout=minutes * 60 + 120, check=False,
        )
    (run / "seconds").write_text(str(round(time.time() - started)))
    (run / "exit").write_text(str(proc.returncode))
    bn(run, "session", "stop", "b-" + task["id"], "--discard-unsaved")  # never leave a bridge behind


def grade(task: dict[str, Any], run: Path) -> dict[str, Any]:
    truth: dict[str, list[int]] = json.loads((run / "truth.json").read_text())
    calls_log = run / "calls.log"
    calls = [line.split("\t")[1] for line in calls_log.read_text().splitlines()] if calls_log.exists() else []
    seconds_file = run / "seconds"
    row: dict[str, Any] = {
        "id": task["id"], "found": False, "rank": None, "calls": len(calls),
        "seconds": int(seconds_file.read_text()) if seconds_file.exists() else None,
        "commands": sorted(set(calls)), "friction": [],
    }
    try:
        report = json.loads((run / "report.json").read_text())
    except (OSError, ValueError):
        report = {}
    if isinstance(report, dict) and isinstance(report.get("tool_friction"), list):
        row["friction"] = report["tool_friction"]
    if task.get("kind") == "annotate":
        name = "bench_" + task["id"].replace("-", "_")
        saved = run / "out.bndb"
        if saved.exists():
            rid = "g-" + task["id"]
            bn(run, "session", "start", str(saved), "--instance-id", rid)
            hit = bn(run, "-i", rid, "function", "search", name, "--format", "json").stdout
            comment = bn(run, "-i", rid, "comment", "get", "--function", name).stdout
            bn(run, "session", "stop", rid, "--discard-unsaved")
            start = hex(truth[task["function"]][0])
            row["found"] = start in hit and "bench" in comment
        return row
    candidates = report.get("candidates") if isinstance(report, dict) else None
    for cand in candidates if isinstance(candidates, list) else []:
        try:
            addr, rank = int(str(cand["function_start"]), 16), int(cand["rank"])
        except (KeyError, TypeError, ValueError):
            continue
        if any(lo <= addr < hi for lo, hi in truth.values()) and (row["rank"] is None or rank < row["rank"]):
            row["rank"], row["found"] = rank, True
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--grade", type=Path, help="re-grade an existing output directory")
    ap.add_argument("--corpus", type=Path, default=Path.home() / "mg_testbins" / "targets")
    ap.add_argument("--checkout", type=Path, default=HERE.parent, help="bn checkout whose code and skill are under test")
    ap.add_argument("--only", default="", help="space-separated task ids")
    ap.add_argument("--block", default="", help="space-separated bn command groups to refuse (ablation)")
    ap.add_argument("--budget", type=int, default=90)
    ap.add_argument("--minutes", type=int, default=25)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()

    tasks: list[dict[str, Any]] = json.loads((HERE / "tasks.json").read_text())
    if args.only:
        tasks = [t for t in tasks if t["id"] in args.only.split()]
    out = args.grade or args.out
    if out is None or (args.grade is None and not args.model):
        ap.error("give --model and --out, or --grade")
    if args.grade is None:
        if not (args.checkout / ".venv" / "bin" / "bn").exists():
            ap.error(f"no .venv/bin/bn in {args.checkout}; run `uv sync` there")
        runs = [prepare(t, args.corpus, out, args.checkout, args.budget, args.block) for t in tasks]
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda pair: run_agent(pair[0], pair[1], args.model, args.budget, args.minutes), zip(tasks, runs, strict=True)))
    rows = [grade(t, out / t["id"]) for t in tasks if (out / t["id"]).is_dir()]
    summary = {
        "model": args.model, "block": args.block, "tasks": len(rows),
        "found": sum(r["found"] for r in rows), "rank1": sum(r["rank"] == 1 for r in rows),
        "calls": sum(r["calls"] for r in rows), "seconds": sum(r["seconds"] or 0 for r in rows),
    }
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    for r in rows:
        print(f"{r['id']:16s} found={str(r['found']):5s} rank={r['rank']!s:4s} calls={r['calls']:3d} seconds={r['seconds']}")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
