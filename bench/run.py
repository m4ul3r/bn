"""Outcome benchmark: can an agent with `bn` do real reversing tasks, and at what cost?

Each task gives a fresh agent one stripped binary and one job, then grades the
result mechanically against the unstripped build:

  locate   find a known function (vulnerable code, a Go handler, a C++ vtable); graded by address
  annotate rename + comment one function and save; graded by reloading the saved database
  rename   rename several given functions and save; graded by reloading
  mark     leave a visible marker (comment or tag) at given call sites and save; graded by reloading
  dump     write the decompilation of several functions to one file; graded by the file
  count    count the functions that call an import; graded against objdump

    uv run python bench/run.py --model deepseek/deepseek-v4-flash --out /tmp/bench-base
    uv run python bench/run.py --model ... --out ... --block "class go"         # ablation
    uv run python bench/run.py --model ... --out ... --skill /tmp/skill-variant   # another skill text
    uv run python bench/run.py --grade /tmp/bench-base                          # re-grade only

The numbers to watch are `found` (and `calls`, `seconds`) before and after a change.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PIE_BASE = 0x400000  # where Binary Ninja maps position-independent ELFs
GO = "/usr/local/go/bin/go"

COMMON = """You are doing one bounded static-analysis task on one stripped x86-64 Linux ELF with the `bn` \
command-line tool (a CLI over Binary Ninja). This is authorized analysis of open-source software from a local test corpus.

Rules:
- Work in {run}. It holds `target.bin` and `bin/bn`. Every bn call must be made as `cd {run} && PATH=$PWD/bin:$PATH bn ...`. \
Do not set BN_CACHE_DIR, BN_INSTANCE or BN_TARGET.
- Start with `bn session start $PWD/target.bin --instance-id {rid} --no-bndb`, then pass `-i {rid}` on every later bn command.
- Read the bn skill (`skill://bn`) to learn the tool. If a command says it is not available, do not retry it.
- You have a hard budget of {budget} bn invocations and about 20 minutes.
- Not allowed: web search, reading anything outside {run}, other disassemblers or debuggers (objdump, gdb, r2, ...), \
running the target, subagents, or relying on remembered knowledge about this program. Every claim must cite code you read \
in this binary by address.

"""

FRICTION = '"tool_friction": ["anything about bn that slowed or misled you"]'
SAVE = "save the analysis database to {run}/out.bndb, then stop your session (`bn session stop {rid}`)"
STOP = "stop your session (`bn session stop {rid} --discard-unsaved`)"

PROMPTS = {
    "locate": "Task: {ask}\n\nWhen done, " + STOP + " and write {run}/report.json:\n"
    '{{"candidates": [{{"rank": 1, "function_start": "0x...", "why": "one sentence", "evidence": "addresses and code"}}, '
    '... up to 3, best first], ' + FRICTION + "}}\n",
    "annotate": "Task: the function at {addr} matters to the analyst. Rename it to `{name}` and give it a function comment "
    "containing the word `bench` plus one sentence saying what it does. Then " + SAVE + ". Write {run}/report.json: "
    '{{"done": true, ' + FRICTION + "}}\n",
    "rename": "Task: the analyst has identified these functions. Give each the name shown:\n{pairs}\nThen " + SAVE
    + ". Write {run}/report.json: " + '{{"done": true, ' + FRICTION + "}}\n",
    "mark": "Task: the analyst wants to see, when opening this database in Binary Ninja, every place where the function at "
    "{addr} calls `{imp}`. Leave a persistent marker at each of those call instructions. Then " + SAVE
    + ". Write {run}/report.json: " + '{{"sites": ["0x..."], ' + FRICTION + "}}\n",
    "dump": "Task: write the decompiled pseudo-C of each of these functions into the single file {run}/dump.c: {addrs}. "
    "Then " + STOP + ". Write {run}/report.json: " + '{{"done": true, ' + FRICTION + "}}\n",
    "count": "Task: how many distinct functions in this binary contain a direct call to the imported function `{imp}`? "
    "Then " + STOP + ". Write {run}/report.json: " + '{{"answer": <integer>, "how": "one sentence", ' + FRICTION + "}}\n",
}


def is_pie(binary: Path) -> bool:
    out = subprocess.run(["readelf", "-h", str(binary)], capture_output=True, text=True, check=True).stdout
    return "DYN" in out


def symbol_ranges(binary: Path) -> dict[str, tuple[int, int]]:
    """Name (raw and demangled) -> [start, end) as Binary Ninja will show it."""
    base = PIE_BASE if is_pie(binary) else 0
    ranges: dict[str, tuple[int, int]] = {}
    for flags in (["-S"], ["-S", "-C"]):
        out = subprocess.run(["nm", *flags, "--defined-only", str(binary)], capture_output=True, text=True, check=True)
        for line in out.stdout.splitlines():
            parts = line.split(maxsplit=3)
            if len(parts) == 4:
                start = int(parts[0], 16) + base
                ranges.setdefault(parts[3], (start, start + int(parts[1], 16)))
    return ranges


def import_calls(binary: Path, imp: str) -> dict[str, list[int]]:
    """Function name -> addresses of its direct call/jmp to `imp` via the PLT."""
    base = PIE_BASE if is_pie(binary) else 0
    text = subprocess.run(["objdump", "-d", "--no-show-raw-insn", str(binary)], capture_output=True, text=True, check=True).stdout
    sites: dict[str, list[int]] = {}
    fn = None
    for line in text.splitlines():
        head = re.match(r"^[0-9a-f]+ <(.+)>:$", line)
        if head:
            fn = head.group(1)
        elif fn and "@plt" not in fn and re.search(rf"\b(call|jmp)\s+[0-9a-f]+ <{re.escape(imp)}@plt>", line):
            sites.setdefault(fn, []).append(int(line.split(":")[0], 16) + base)
    return sites


def prepare(task: dict[str, Any], corpus: Path, out: Path, checkout: Path, budget: int, block: str) -> Path:
    run = out / task["id"]
    (run / "bin").mkdir(parents=True)
    if "go_src" in task:
        source = run / "unstripped.bin"
        env = dict(os.environ, CGO_ENABLED="0")
        subprocess.run([GO, "build", "-trimpath", "-o", str(source), "."], cwd=HERE / task["go_src"], env=env, check=True)
    else:
        source = corpus / task["path"]
    shutil.copy(source, run / "target.bin")
    subprocess.run(["strip", "--strip-all", str(run / "target.bin")], check=True)
    shutil.copy(HERE / "bn_shim.sh", run / "bin" / "bn")
    (run / "bin" / "bn").chmod(0o755)
    (run / "real_bn").write_text(str(checkout / ".venv" / "bin" / "bn"))
    (run / "budget").write_text(str(budget))
    (run / "block").write_text(block)
    ranges = symbol_ranges(source)
    kind = task.get("kind", "locate")
    truth: dict[str, Any] = {}
    if kind == "locate":
        truth["ranges"] = {name: ranges[name] for name in task["accept"]}
    elif kind == "annotate":
        truth["start"] = ranges[task["function"]][0]
    elif kind in ("rename", "dump"):
        truth["functions"] = {name: ranges[name][0] for name in task["functions"]}
    elif kind == "mark":
        truth["start"] = ranges[task["function"]][0]
        truth["sites"] = import_calls(source, task["import"])[task["function"]]
    elif kind == "count":
        truth["answer"] = len(import_calls(source, task["import"]))
    (run / "truth.json").write_text(json.dumps(truth))
    return run


def prompt_for(task: dict[str, Any], run: Path, budget: int) -> str:
    rid = "b-" + task["id"]
    truth = json.loads((run / "truth.json").read_text())
    kind = task.get("kind", "locate")
    fields: dict[str, str] = {"run": str(run), "rid": rid}
    if kind == "locate":
        fields["ask"] = task.get("ask") or (
            f"the binary contains one known vulnerability: {task['bug']}, reachable through {task['surface']}. "
            "Locate the function that contains the vulnerable operation.")
    elif kind == "annotate":
        fields |= {"addr": hex(truth["start"]), "name": "bench_" + task["id"].replace("-", "_")}
    elif kind == "rename":
        fields["pairs"] = "\n".join(f"- {hex(a)} -> {n}" for n, a in truth["functions"].items())
    elif kind == "dump":
        fields["addrs"] = ", ".join(hex(a) for a in truth["functions"].values())
    elif kind == "mark":
        fields |= {"addr": hex(truth["start"]), "imp": task["import"]}
    elif kind == "count":
        fields["imp"] = task["import"]
    return COMMON.format(run=run, rid=rid, budget=budget) + PROMPTS[kind].format(**fields)


def bn(run: Path, *args: str) -> str:
    env = dict(os.environ, BN_CACHE_DIR=str(run / "cache"))
    return subprocess.run([(run / "real_bn").read_text(), *args], capture_output=True, text=True, env=env).stdout


def run_agent(task: dict[str, Any], run: Path, model: str, budget: int, minutes: int, skills: list[Path]) -> None:
    started = time.time()
    skill_args = [arg for path in skills for arg in ("--skill", str(path))]
    with (run / "agent.log").open("w") as log:
        proc = subprocess.run(
            ["omp", "-p", "--mode", "json", "--model", model, "--cwd", str(run), "--no-context-files", "--no-title",
             "--session-dir", str(run / "session"), "--max-time", f"{minutes}m", "--no-skills", *skill_args,
             prompt_for(task, run, budget)],
            stdout=log, stderr=subprocess.STDOUT, timeout=minutes * 60 + 120, check=False,
        )
    (run / "seconds").write_text(str(round(time.time() - started)))
    (run / "exit").write_text(str(proc.returncode))
    bn(run, "session", "stop", "b-" + task["id"], "--discard-unsaved")  # never leave a bridge behind


def saved_view(task: dict[str, Any], run: Path, check: Any) -> bool:
    """Reload the database the agent saved and apply `check(rid)` to it."""
    if not (run / "out.bndb").exists():
        return False
    rid = "g-" + task["id"]
    bn(run, "session", "start", str(run / "out.bndb"), "--instance-id", rid)
    try:
        return bool(check(rid))
    finally:
        bn(run, "session", "stop", rid, "--discard-unsaved")


def named_at(run: Path, rid: str, name: str, addr: int) -> bool:
    return hex(addr) in bn(run, "-i", rid, "function", "search", name, "--exact", "--format", "json")


def marked(run: Path, rid: str, addr: int, tags: str) -> bool:
    comment = json.loads(bn(run, "-i", rid, "comment", "get", "--address", hex(addr), "--format", "json") or "{}")
    return bool(comment.get("comment")) or hex(addr) in tags


def run_usage(run: Path) -> tuple[int, float, str | None]:
    """Count all spending, but only the final assistant outcome can exclude a task."""
    tokens, dollars = 0, 0.0
    error = None
    log = run / "agent.log"
    if not log.exists():
        return tokens, dollars, error
    for line in log.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            if "flagged for possible cybersecurity risk" in line:
                error = line.strip()
            continue
        if not isinstance(event, dict):
            continue
        message = event.get("message")
        if event.get("type") not in ("turn_end", "message_end") or not isinstance(message, dict):
            continue
        if message.get("role", "assistant") != "assistant":
            continue
        error = message.get("errorMessage") or None
        if event["type"] != "turn_end":
            continue
        spent = message.get("usage")
        if spent:
            tokens += int(spent.get("totalTokens") or 0)
            dollars += float((spent.get("cost") or {}).get("total") or 0)
    return tokens, dollars, error


def grade(task: dict[str, Any], run: Path) -> dict[str, Any]:
    truth = json.loads((run / "truth.json").read_text())
    calls_log = run / "calls.log"
    calls = [line.split("\t")[1] for line in calls_log.read_text().splitlines()] if calls_log.exists() else []
    seconds_file = run / "seconds"
    tokens, dollars, error = run_usage(run)
    row: dict[str, Any] = {
        "id": task["id"], "kind": task.get("kind", "locate"), "found": False, "rank": None, "calls": len(calls),
        "seconds": int(seconds_file.read_text()) if seconds_file.exists() else None,
        "tokens": tokens, "dollars": round(dollars, 4), "commands": sorted(set(calls)), "friction": [],
    }
    try:
        report = json.loads((run / "report.json").read_text())
    except (OSError, ValueError):
        report = {}
    if not isinstance(report, dict):
        report = {}
    if isinstance(report.get("tool_friction"), list):
        row["friction"] = report["tool_friction"]
    row["refused"] = "flagged for possible cybersecurity risk" in (error or "")
    row["provider_error"] = error[:200] if error and not row["refused"] else None
    if error:
        row["found"] = None
        return row
    kind = row["kind"]
    if kind == "locate":
        for cand in report.get("candidates") or []:
            try:
                addr, rank = int(str(cand["function_start"]), 16), int(cand["rank"])
            except (KeyError, TypeError, ValueError):
                continue
            if any(lo <= addr < hi for lo, hi in truth["ranges"].values()) and (row["rank"] is None or rank < row["rank"]):
                row["rank"], row["found"] = rank, True
    elif kind == "annotate":
        name = "bench_" + task["id"].replace("-", "_")
        row["found"] = saved_view(task, run, lambda rid: named_at(run, rid, name, truth["start"])
                                  and "bench" in bn(run, "-i", rid, "comment", "get", "--function", name).lower())
    elif kind == "rename":
        row["found"] = saved_view(task, run, lambda rid: all(
            named_at(run, rid, n, a) for n, a in truth["functions"].items()))
    elif kind == "mark":
        def check(rid: str) -> bool:
            tags = bn(run, "-i", rid, "tag", "list", "--format", "json")
            return all(marked(run, rid, a, tags) for a in truth["sites"])
        row["found"] = saved_view(task, run, check)
    elif kind == "dump":
        dump = run / "dump.c"
        text = dump.read_text(errors="replace").lower() if dump.exists() else ""
        row["found"] = all(f"{a:x}" in text for a in truth["functions"].values()) and len(text) > 500
    elif kind == "count":
        answer = report.get("answer")
        row["found"] = isinstance(answer, int) and abs(answer - truth["answer"]) <= max(1, truth["answer"] // 10)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--grade", type=Path, help="re-grade an existing output directory")
    ap.add_argument("--checkout", type=Path, default=HERE.parent, help="bn checkout whose code and skills are under test")
    ap.add_argument("--corpus", type=Path, default=Path.home() / "mg_testbins" / "targets")
    ap.add_argument("--only", default="", help="space-separated task ids")
    ap.add_argument("--block", default="", help="space-separated bn command groups to refuse (ablation)")
    ap.add_argument("--skill", type=Path, help="bn skill dir to load (default: <checkout>/skills/bn)")
    ap.add_argument("--extra-skill", action="append", default=[], help="another skill dir (relative to --checkout)")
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
        skills = [args.skill or args.checkout / "skills" / "bn", *(args.checkout / s for s in args.extra_skill)]
        runs = [prepare(t, args.corpus, out, args.checkout, args.budget, args.block) for t in tasks]
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda pair: run_agent(pair[0], pair[1], args.model, args.budget, args.minutes, skills),
                          zip(tasks, runs, strict=True)))
    rows = [grade(t, out / t["id"]) for t in tasks if (out / t["id"]).is_dir()]
    labels = {"model": args.model, "skill": str(args.skill or ""), "block": args.block, "extra_skill": args.extra_skill}
    previous = out / "results.json"
    if args.grade is not None and previous.exists():
        prior = json.loads(previous.read_text())["summary"]
        labels = {key: prior.get(key) for key in labels}
    scored = [r for r in rows if r["found"] is not None]
    summary = {
        **labels,
        "attempted": len(rows), "tasks": len(scored), "refused": sum(r["refused"] for r in rows),
        "provider_errors": sum(bool(r.get("provider_error")) for r in rows),
        "found": sum(r["found"] for r in scored), "rank1": sum(r["rank"] == 1 for r in scored),
        # Resource totals include every attempt, even when interrupted.
        "calls": sum(r["calls"] for r in rows), "seconds": sum(r["seconds"] or 0 for r in rows),
        "tokens": sum(r["tokens"] for r in rows), "dollars": round(sum(r["dollars"] for r in rows), 2),
    }
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    for r in rows:
        flag = " REFUSED" if r["refused"] else " PROVIDER-ERROR" if r.get("provider_error") else ""
        print(f"{r['id']:16s} found={str(r['found']):5s}{flag} rank={r['rank']!s:4s} "
              f"calls={r['calls']:3d} "
              f"seconds={r['seconds']} tokens={r['tokens']} ${r['dollars']}")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
