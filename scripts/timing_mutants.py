"""Run source mutants and prove that timing assertions catch them (design section 5, A2).

For every mutant in ``tests/mutants/<area>.py`` (all areas by default):
1. ``old`` occurs exactly once in its file;
2. the target tests pass on the unmutated copy;
3. the mutated line executed during a target run (``sys.monitoring`` line hits;
   for a pure deletion, the deleted lines executed in the unmutated run);
4. at least one target fails during the test call with exactly the declared
   exception type name (``Failed: DID NOT RAISE``/``DID NOT WARN`` counts as an
   AssertionError). For AssertionError and TimeoutError the innermost repository
   frame must be the failing test's own module; messages from the virtual clock,
   realtime guard or state machine never count.

Verdicts: ``invalid`` when pytest exits outside (0, 1), a target errors in
collection, setup or teardown, or the line never ran; ``hang`` when a test
started and never reported a call result (watchdog exit) and no other target
caught the mutant; ``caught``; ``survived``.

All runs happen in one temporary copy of the tree (rsync without .venv/.git);
the worktree is never modified. Exit status is non-zero unless every mutant is
caught.

Usage: python scripts/timing_mutants.py [--area AREA ...] [--only ID ...] [--discover TEST ...]
``--discover`` runs each selected mutant against the given tests and lists every
failure, to help choose targets.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Prefer the repo venv; fall back to the running interpreter (frozen extracts, other layouts).
PYTHON = str(ROOT / ".venv/bin/python") if (ROOT / ".venv/bin/python").exists() else sys.executable
sys.path.insert(0, str(ROOT))
from tests.mutants import Mutant  # noqa: E402
from tests.realtime_guard import baseline_ids  # noqa: E402


def load_areas(selected: list[str] | None, files: list[str] | None = None) -> dict[str, list[Mutant]]:
    areas = {}
    paths = [Path(f).resolve() for f in files] if files else sorted((ROOT / "tests" / "mutants").glob("[!_]*.py"))
    for path in paths:
        if selected and path.stem not in selected:
            continue
        spec = importlib.util.spec_from_file_location(f"_mutants_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        areas[path.stem] = list(module.MUTANTS)
    return areas


def copy_tree() -> Path:
    tree = Path(tempfile.mkdtemp(prefix="giraffe-mutants-")).resolve() / "tree"
    subprocess.run(["rsync", "-a", "--exclude", ".venv", "--exclude", ".git", "--exclude", "outputs",
                    "--exclude", "artifacts", "--exclude", "__pycache__", f"{ROOT}/", f"{tree}/"], check=True)
    return tree


INFRA_MESSAGES = ("Virtual clock frozen", "clock.thread_sleep(", "Undeclared run state transition")
INFRA_FILES = ("tests/virtual_clock.py", "tests/conftest.py", "tests/realtime_guard.py")


@dataclass
class Run:
    returncode: int
    rows: list[dict]
    hits: set[str]
    tail: str

    def phases(self) -> dict[str, list[dict]]:
        found: dict[str, list[dict]] = {}
        for row in self.rows:
            if row["kind"] == "phase":
                found.setdefault(row["nodeid"], []).append(row)
        return found

    def started(self) -> list[str]:
        return [row["nodeid"] for row in self.rows if row["kind"] == "start"]

    def hung(self) -> list[str]:
        """Tests that started but never reported a call phase (watchdog exit mid-test)."""
        phases = self.phases()
        return [n for n in self.started()
                if not any(p["when"] == "call" or (p["when"] == "setup" and p["type"]) for p in phases.get(n, []))]

    def broken(self) -> list[str]:
        """Reasons this run cannot prove anything: crash exit, collection/setup/teardown errors."""
        reasons = []
        if self.returncode not in (0, 1):
            reasons.append(f"pytest exited {self.returncode}")
        reasons += [f"collection error in {r['nodeid'] or '<session>'}" for r in self.rows if r["kind"] == "collect"]
        reasons += [f"{p['when']} error in {n}: {p['type']}" for n, ps in self.phases().items()
                    for p in ps if p["when"] != "call" and p["type"]]
        return reasons

    def failed_calls(self) -> dict[str, dict]:
        return {n: p for n, ps in self.phases().items() for p in ps if p["when"] == "call" and p["type"]}


def run_pytest(tree: Path, targets, lines: list[str]) -> Run:
    work = Path(tempfile.mkdtemp(prefix="run-", dir=tree.parent))
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": f"{tree}/src:{tree}",
           "GIRAFFE_MUTANT_REPORT": str(work / "report.json")}
    env.pop("GIRAFFE_REALTIME_RECORD", None)
    if lines:
        env["GIRAFFE_MUTANT_LINES"] = ",".join(lines)
        env["GIRAFFE_MUTANT_HITS"] = str(work / "hits.txt")
    proc = subprocess.run([PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "-p", "tests.mutants._plugin", "-o", "faulthandler_timeout=300", *targets],
                          cwd=tree, env=env, capture_output=True, text=True)
    report = work / "report.json"
    rows = [json.loads(line) for line in report.read_text().splitlines()] if report.exists() else []
    hits_file = work / "hits.txt"
    hits = set(json.loads(line) for line in hits_file.read_text().splitlines()) if hits_file.exists() else set()
    shutil.rmtree(work, ignore_errors=True)
    return Run(proc.returncode, rows, hits, (proc.stdout[-1500:] + proc.stderr[-1500:]))


def not_executable(text: str) -> bool:
    return all(line.strip() in {"", "pass"} or line.strip().startswith("#")
               or line.strip().startswith("pass ") for line in text.splitlines())


def span(path: Path, text: str, start: int, replacement: str) -> list[str]:
    """Line ids of ``replacement`` placed at character offset ``start`` of ``text``."""
    first = text[:start].count("\n") + 1
    path = os.path.realpath(path)
    count = max(1, replacement.count("\n") + (0 if replacement.endswith("\n") else 1))
    return [f"{path}:{n}" for n in range(first, first + count)]


def line_span(path: Path, text: str, needle: str) -> list[str]:
    return span(path, text, text.index(needle), needle)


def kill_reason(tree: Path, nodeid: str, phase: dict, expect: str) -> str | None:
    """None when this failed call is a genuine kill for ``expect``; otherwise why it is not."""
    typename, message = phase["type"], phase["message"]
    if expect == "AssertionError" and typename == "Failed" and message.startswith("DID NOT"):
        pass  # pytest.raises/warns that did not trigger is an assertion
    elif typename != expect:
        return f"wrong exception {typename}"
    if any(prefix in message for prefix in INFRA_MESSAGES):
        return f"infrastructure assertion: {message[:80]}"
    root = os.path.realpath(tree)
    module = os.path.realpath(tree / nodeid.split("::")[0])
    repo_frames = [f for f in phase["frames"] if f.startswith(root + os.sep)]
    if expect in ("AssertionError", "TimeoutError"):
        # The innermost repository frame must be the test's own module: its assert, or
        # its own bound (asyncio/stdlib frames below it are skipped).
        if not repo_frames:
            return "no repository frame in traceback"
        inner = repo_frames[-1]
        if inner != module:
            return f"raised from {os.path.relpath(inner, root)}, not the test module"
    else:
        # A declared library/product error: its innermost repository frame must not be
        # test infrastructure (outer frames such as the virtual loop runner are normal).
        if repo_frames and os.path.relpath(repo_frames[-1], root) in INFRA_FILES:
            return f"raised from {os.path.relpath(repo_frames[-1], root)}"
    return None


def verdict(tree: Path, run: Run, expect: str, executed: bool) -> tuple[str, str]:
    broken = run.broken()
    if broken:
        return "invalid", "; ".join(broken[:3]) + f" | {run.tail[-200:]!r}"
    if not executed:
        return "invalid", "mutated line never executed in the target run"
    failed = run.failed_calls()
    reasons = {n: kill_reason(tree, n, p, expect) for n, p in failed.items()}
    caught = sorted(n for n, r in reasons.items() if r is None)
    if caught:
        return "caught", f"{caught[0]}{' +%d' % (len(caught) - 1) if len(caught) > 1 else ''}"
    hung = run.hung()
    if hung:
        return "hang", f"no call result for {hung[0]} (watchdog exit {run.returncode})"
    if failed:
        kinds = sorted({f"{n.split('::')[-1]}: {r}" for n, r in reasons.items()})
        return "invalid", f"targets failed only with {kinds[:3]}, expected {expect!r}"
    if not run.started():
        return "invalid", f"no test ran: {run.tail[-200:]!r}"
    return "survived", f"all {len(run.started())} target tests passed"


def check(tree: Path, mutant: Mutant, baseline_cache: dict, listed: dict) -> tuple[str, str]:
    path = tree / mutant.file
    original = path.read_text()
    count = original.count(mutant.old)
    if count != 1:
        return "invalid", f"old text occurs {count} times in {mutant.file}"
    start = original.index(mutant.old)
    old_lines = span(path, original, start, mutant.old)
    key = tuple(mutant.targets)
    if key not in baseline_cache:
        # One unmutated run per target set, tracing the old lines of every mutant that shares it.
        baseline_cache[key] = run_pytest(tree, mutant.targets, baseline_cache["lines"][key])
    base = baseline_cache[key]
    if base.broken() or base.hung() or base.failed_calls() or not base.started():
        return "invalid", (f"unmutated run not clean: {base.broken()[:2]} hung={base.hung()[:1]} "
                           f"failed={sorted(base.failed_calls())[:3]} | {base.tail[-200:]!r}")
    executed = bool(base.hits & set(old_lines))  # pure deletion: the deleted lines ran unmutated
    mutated = original[:start] + mutant.new + original[start + len(mutant.old):]
    path.write_text(mutated)
    try:
        new_lines = span(path, mutated, start, mutant.new) if mutant.new.strip() else []
        run = run_pytest(tree, mutant.targets, new_lines)
    finally:
        path.write_text(original)
    if new_lines:
        # A replacement that compiles to no bytecode (``pass``, comments) cannot emit line
        # events; then the unmutated run of the replaced lines is the evidence.
        executed = bool(run.hits) or (not_executable(mutant.new) and executed)
    status, detail = verdict(tree, run, mutant.expect, executed)
    flaky = sorted({n for n in mutant.targets if n in listed or any(i.startswith(n) for i in listed)})
    if flaky and status in ("caught", "survived"):
        detail += f"; targets in realtime baseline (proof only as deterministic as they are): {len(flaky)}"
    return status, detail


TIMING_WORDS = ("_ms", "_seconds", "ttft", "elapsed", "deadline", "rate")


def timing_asserting_tests() -> dict[str, list[str]]:
    """Heuristic (A2 survivor report): test functions with an ``assert`` mentioning a timing word."""
    import ast
    from tests.realtime_guard import area_of
    found: dict[str, list[str]] = {}
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text())
        functions = [(n, "") for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        functions += [(m, f"{c.name}::") for c in tree.body if isinstance(c, ast.ClassDef)
                      for m in c.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for fn, prefix in functions:
            if not fn.name.startswith("test"):
                continue
            asserts = [ast.unparse(n.test) for n in ast.walk(fn) if isinstance(n, ast.Assert)]
            if any(word in text for text in asserts for word in TIMING_WORDS):
                nodeid = f"tests/{path.name}::{prefix}{fn.name}"
                found.setdefault(area_of(nodeid), []).append(nodeid)
    return found


def survivors(areas: dict[str, list[Mutant]]) -> dict[str, list[str]]:
    covered = {t for mutants in areas.values() for m in mutants for t in m.targets}

    def is_covered(nodeid):
        return any(nodeid == t or t.startswith(nodeid + "[") or nodeid.startswith(t + "::")
                   or nodeid.split("::")[0] == t for t in covered)
    return {area: [n for n in ids if not is_covered(n)] for area, ids in timing_asserting_tests().items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--area", action="append")
    parser.add_argument("--only", action="append", help="mutant id")
    parser.add_argument("--discover", nargs="+", metavar="TEST")
    parser.add_argument("--mutants-file", action="append", help="load MUTANTS from this file instead of tests/mutants/")
    parser.add_argument("--survivors", action="store_true", help="print timing-asserting tests no mutant targets")
    args = parser.parse_args()
    areas = load_areas(args.area, args.mutants_file)
    if args.survivors:
        for area, ids in sorted(survivors(load_areas(None)).items()):
            print(f"## {area}: {len(ids)}")
            for nodeid in ids:
                print(f"- {nodeid}")
        return 0
    tree = copy_tree()
    listed = baseline_ids()
    rows, cache = [], {"lines": {}}
    for mutants in areas.values():
        for mutant in mutants:
            path = tree / mutant.file
            text = path.read_text()
            if text.count(mutant.old) == 1:
                cache["lines"].setdefault(tuple(mutant.targets), []).extend(line_span(path, text, mutant.old))
    try:
        for area, mutants in areas.items():
            for mutant in mutants:
                if args.only and mutant.id not in args.only:
                    continue
                if args.discover:
                    path = tree / mutant.file
                    original = path.read_text()
                    path.write_text(original.replace(mutant.old, mutant.new))
                    try:
                        run = run_pytest(tree, args.discover, [])
                    finally:
                        path.write_text(original)
                    print(f"== {mutant.id}  broken={run.broken()} hung={run.hung()}")
                    for nodeid, phase in sorted(run.failed_calls().items()):
                        print(f"   {nodeid}  {phase['type']}  {kill_reason(tree, nodeid, phase, mutant.expect)}")
                    continue
                status, detail = check(tree, mutant, cache, listed)
                rows.append((area, mutant.id, status, detail))
                print(f"{area:12s} {mutant.id:34s} {status:9s} {detail}", flush=True)
    finally:
        shutil.rmtree(tree.parent, ignore_errors=True)
    if args.discover:
        return 0
    print("\n| area | mutant | result | detail |\n|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    totals = {s: sum(r[2] == s for r in rows) for s in ("caught", "survived", "hang", "invalid")}
    print(f"\n{totals}")
    return 0 if rows and totals["caught"] == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
