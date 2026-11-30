"""Measure per-test flake rate under CPU contention.

Runs ``--workers`` parallel loops. Each loop runs all node ids ``--iterations``
times, one pytest process per iteration with its own junitxml, while
``--burners`` busy-loop processes compete for the CPU. Burners and loops exit on
their own when the harness dies, and each pytest runs in its own process group
that is killed with the loop (on harness death, Ctrl+C or the loop's SIGTERM),
so a killed or interrupted run leaves nothing behind.

Every iteration deletes its junitxml first. A pytest exit code outside (0, 1),
or a missing or unparsable xml, is a crash: it counts as a failed execution of
every node id that run was given. The JSON output holds run/fail/skip counts per
real node id (``path::name``). A skipped case is not an execution: the harness
prints expected vs actual (non-skipped) executions per node and exits non-zero on
any shortfall, so an always-skipped test can never pass as measured.

With ``--frozen <rev>`` the tests run in a ``git archive`` extract of that
revision, removed afterwards, so results never come from a tree that is being
edited. Pass ``--python PATH``: a venv synced to that revision's uv.lock.
Without it the branch venv is used, and the harness warns.

Example::

    python scripts/flake_rate.py --frozen HEAD --python /tmp/rev-venv/bin/python \\
        --iterations 5 --workers 6 --burners 18 --out flake.json tests/test_runner.py
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

CRASH = "<crash>"
PASSED, FAILED, SKIPPED = "passed", "failed", "skipped"


def burn() -> None:
    parent = os.getppid()  # read in the child: correct under fork, spawn and forkserver
    while os.getppid() == parent:
        for _ in range(1_000_000):
            pass


def node_id(case: ET.Element, repo: str) -> str:
    """Real node id from a junit testcase: the file path plus the test name."""
    classname, name = case.get("classname", ""), case.get("name", "")
    path = case.get("file")
    parts = classname.split(".")
    if not path:
        # classname is dotted module path [+ class]; find the longest prefix that is a file.
        for cut in range(len(parts), 0, -1):
            candidate = "/".join(parts[:cut]) + ".py"
            if os.path.exists(os.path.join(repo, candidate)):
                path, parts = candidate, parts[cut:]
                break
        else:
            return f"{classname}::{name}"
    else:
        module = path[:-3].replace("/", ".")
        rest = classname[len(module):].lstrip(".") if classname.startswith(module) else ""
        parts = rest.split(".") if rest else []
    return "::".join([path, *parts, name])


def selected(nodeid: str, requested: list[str]) -> list[str]:
    return [r for r in requested if nodeid == r or nodeid.startswith(r + "::") or nodeid.startswith(r + "[")]


def outcome(case: ET.Element) -> str:
    """PASSED, FAILED (a failure or error element) or SKIPPED (a skipped element) for a junit testcase."""
    tags = {child.tag for child in case}
    if tags & {"failure", "error"}:
        return FAILED
    return SKIPPED if "skipped" in tags else PASSED


def kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL pytest's process group (it runs in its own session) and reap the leader."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def terminated(signum, frame):
    raise SystemExit(128 + signum)


def run_once(repo: str, python: str, nodeids: list[str], xml: str, parent: int) -> tuple[int, list[tuple[str, str]]]:
    """One pytest run. Returns (returncode, [(nodeid, outcome)]); crash rows carry CRASH+requested id."""
    try:
        os.unlink(xml)
    except FileNotFoundError:
        pass
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": os.path.join(repo, "src")}
    proc = subprocess.Popen([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=300",
                             f"--junitxml={xml}", *nodeids],
                            cwd=repo, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    try:
        while True:
            try:
                code = proc.wait(timeout=1)
                break
            except subprocess.TimeoutExpired:
                if os.getppid() != parent:  # harness died: take pytest's whole group with us
                    raise SystemExit(1) from None
    except BaseException:  # also Ctrl+C (KeyboardInterrupt) and the harness's terminate (SIGTERM)
        kill_group(proc)
        raise
    rows: list[tuple[str, str]] = []
    if code in (0, 1):
        try:
            for case in ET.parse(xml).getroot().iter("testcase"):
                rows.append((node_id(case, repo), outcome(case)))
        except (OSError, ET.ParseError):
            rows = []
        if rows:
            return code, rows
    return code, [(f"{CRASH} {n}", FAILED) for n in nodeids]


def loop(repo: str, python: str, iterations: int, nodeids: list[str], worker: int, outdir: str, queue,
         parent: int) -> None:
    # main() stops loops with terminate(); make SIGTERM unwind run_once so it kills its pytest group.
    signal.signal(signal.SIGTERM, terminated)
    for i in range(iterations):
        if os.getppid() != parent:
            return
        code, rows = run_once(repo, python, nodeids, os.path.join(outdir, f"w{worker}-{i}.xml"), parent)
        queue.put((worker, i, code, rows))


def extract(repo: Path, rev: str) -> Path:
    target = Path(tempfile.mkdtemp(prefix=f"flake-{rev.replace('/', '_')}-"))
    archive = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", rev], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(target)], input=archive, check=True)
    return target


def executions(counts: list[int]) -> int:
    runs, _fails, *skips = counts
    return runs - sum(skips)


def shortfalls(results: dict, requested: list[str], expected: int) -> dict[str, tuple[int, int]]:
    """Requested id -> (expected, actual) executions where actual < expected.

    ``results`` maps a node to ``[runs, fails, skips]``; actual executions are the
    runs that were not skipped. For a file or prefix the expected count is per node
    it expands to; a requested id that matched no node at all, or a crash, is a
    shortfall.
    """
    short = {}
    for req in requested:
        nodes = [n for n in results if not n.startswith(CRASH) and selected(n, [req])]
        crashes = results.get(f"{CRASH} {req}", [0, 0])[0]
        if crashes or not nodes:
            short[req] = (expected, min((executions(results[n]) for n in nodes), default=0))
        for n in nodes:
            if executions(results[n]) < expected:
                short[n] = (expected, executions(results[n]))
    return short


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("nodeids", nargs="+", help="pytest node ids or test files")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--frozen", metavar="REV", help="run in a git-archive extract of this revision")
    parser.add_argument("--python", default=os.environ.get("FLAKE_PYTHON"),
                        help="interpreter: with --frozen, a venv synced to that revision's uv.lock "
                             "(default: <repo>/.venv/bin/python)")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--burners", type=int, default=18)
    parser.add_argument("--out", required=True, help="JSON output; junitxml goes to <out>.d/")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    python = args.python or str(repo / ".venv/bin/python")
    if args.frozen and not args.python:
        print(f"WARNING: --frozen {args.frozen} without --python: using the BRANCH venv {python}; its "
              "dependencies may not match that revision's uv.lock", file=sys.stderr)
    run_dir = extract(repo, args.frozen) if args.frozen else repo
    outdir = args.out + ".d"
    os.makedirs(outdir, exist_ok=True)
    started = time.time()
    results: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # runs, fails, skips
    hogs, loops = [], []
    try:
        hogs = [mp.Process(target=burn, daemon=True) for _ in range(args.burners)]
        for hog in hogs:
            hog.start()
        queue = mp.Queue()
        loops = [mp.Process(target=loop, args=(str(run_dir), python, args.iterations, args.nodeids, w, outdir,
                                               queue, os.getpid()))
                 for w in range(args.workers)]
        for proc in loops:
            proc.start()
        while any(proc.is_alive() for proc in loops) or not queue.empty():
            try:
                _worker, _i, _code, rows = queue.get(timeout=1)
            except Exception:
                continue
            for name, result in rows:
                results[name][0] += 1
                results[name][1] += result == FAILED
                results[name][2] += result == SKIPPED
    finally:
        for proc in [*loops, *hogs]:
            if proc.is_alive():
                proc.terminate()
        for proc in [*loops, *hogs]:
            proc.join(5)
        if args.frozen:
            shutil.rmtree(run_dir, ignore_errors=True)
    rows = sorted(({"test": k, "runs": v[0], "fails": v[1], "skips": v[2], "executions": executions(v)}
                   for k, v in results.items()),
                  key=lambda r: (-r["fails"], r["test"]))
    expected = args.iterations * args.workers
    short = shortfalls(results, args.nodeids, expected)
    with open(args.out, "w") as out:
        json.dump({"seconds": round(time.time() - started), "workers": args.workers, "burners": args.burners,
                   "frozen": args.frozen, "python": python, "tree": str(run_dir), "expected_per_node": expected,
                   "shortfalls": {k: {"expected": e, "actual": a} for k, (e, a) in short.items()},
                   "rows": rows}, out, indent=1)
    flaky = [r for r in rows if r["fails"]]
    print(f"{len(rows)} tests, {sum(r['executions'] for r in rows)} executions, "
          f"{sum(r['skips'] for r in rows)} skipped, {len(flaky)} flaky, "
          f"{round(time.time() - started)}s")
    print("executions per node (expected/actual, skipped):")
    for r in sorted(rows, key=lambda r: r["test"]):
        print(f"  {expected}/{r['executions']}\t{r['skips']} skipped\t{r['test']}")
    for r in flaky:
        print(f"{r['fails']}/{r['executions']}\t{r['test']}")
    for name, (e, a) in sorted(short.items()):
        print(f"SHORTFALL {name}: expected {e}, got {a}", file=sys.stderr)
    return 1 if short else 0


if __name__ == "__main__":
    sys.exit(main())
