"""Run test files across schedule seeds x jitter seeds and summarise failures per node.

Each lane is one pytest process with ``GIRAFFE_SCHEDULE_SEED=<s>`` and
``GIRAFFE_SIM_JITTER_SEED=<j>``; ``--lanes`` of them run in parallel, each in its
own process group. Node ids and seeds are passed as argv lists, never through a
shell, so nothing depends on word splitting.

The JSON summary maps every node id to its executions, failing ``[schedule, jitter]``
seed pairs, and a classification:
``pass`` (never failed), ``every-seed`` (failed at every pair with the same
failure message), ``every-seed-varied`` (failed everywhere, messages differ) or
``seed-dependent``; ``incomplete`` (uniform over the pairs that ran, but some
pairs did not execute, so ``every-seed``/``pass`` cannot be claimed); ``skipped``
(never executed). A skipped case is not an
execution: it is counted under ``skips`` and the node is reported as missing
runs for that pair. A lane that crashes (exit outside 0/1, or no junitxml) is a
failure of every requested id at that pair. Exit status is non-zero when any
node failed, any lane crashed, or any node has fewer executions than pairs.

Example::

    python scripts/schedule_sweep.py --schedule-seeds 8 --jitter-seeds 4 --lanes 6 \\
        --out sweep.json tests/test_virtual_schedule.py tests/test_sim_conformance.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flake_rate import CRASH, FAILED, SKIPPED, node_id, outcome  # noqa: E402

SCHEDULE_ENV = "GIRAFFE_SCHEDULE_SEED"
JITTER_ENV = "GIRAFFE_SIM_JITTER_SEED"


def lane(repo: str, python: str, files: list[str], schedule: int, jitter: int, outdir: str,
         timeout: float) -> list[tuple[str, str, str | None]]:
    """[(nodeid, outcome, failure message or None)] for one seed pair."""
    xml = os.path.join(outdir, f"s{schedule}-j{jitter}.xml")
    if os.path.exists(xml):
        os.unlink(xml)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONPATH": os.path.join(repo, "src"), SCHEDULE_ENV: str(schedule), JITTER_ENV: str(jitter)}
    proc = subprocess.Popen([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}", *files],
                            cwd=repo, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        code = -signal.SIGKILL
    rows: list[tuple[str, str, str | None]] = []
    if code in (0, 1):
        try:
            for case in ET.parse(xml).getroot().iter("testcase"):
                bad = [c for c in case if c.tag in {"failure", "error"}]
                message = (bad[0].get("message") or bad[0].tag).splitlines()[0][:200] if bad else None
                rows.append((node_id(case, repo), outcome(case), message))
        except (OSError, ET.ParseError):
            rows = []
    if not rows:
        rows = [(f"{CRASH} {f}", FAILED, f"lane exited {code} without a junitxml") for f in files]
    return rows


def summarise(results: dict[str, list[tuple[int, int, str | None]]],
              skips: dict[str, list[tuple[int, int]]] | None = None,
              pairs: int | None = None) -> dict[str, dict]:
    """``results``: executed (non-skipped) runs per node; ``skips``: skipped seed pairs per node;
    ``pairs``: seed pairs requested, so a node that executed fewer is labelled ``incomplete``."""
    skips = skips or {}
    summary = {}
    for node in sorted(set(results) | set(skips)):
        runs = results.get(node, [])
        failing = [(s, j, m) for s, j, m in runs if m is not None]
        if not runs:
            kind = "skipped"
        elif failing and len(failing) < len(runs):
            kind = "seed-dependent"  # passed at some executed pair and failed at another
        elif pairs is not None and len(runs) < pairs:
            kind = "incomplete"  # uniform over the pairs that ran, but not every pair ran
        elif not failing:
            kind = "pass"
        elif len(failing) == len(runs):
            kind = "every-seed" if len({m for _, _, m in failing}) == 1 else "every-seed-varied"
        summary[node] = {"runs": len(runs), "skips": len(skips.get(node, [])), "kind": kind,
                         "failures": len(failing),
                         "failing_seeds": [[s, j] for s, j, _ in failing],
                         "messages": sorted({m for _, _, m in failing})}
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="test files or node ids")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--python", help="interpreter (default: <repo>/.venv/bin/python)")
    parser.add_argument("--schedule-seeds", type=int, default=4, help="schedule seeds 1..N")
    parser.add_argument("--jitter-seeds", type=int, default=2, help="jitter seeds 1..M")
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--lane-timeout", type=float, default=900)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    repo = str(Path(args.repo).resolve())
    python = args.python or os.path.join(repo, ".venv/bin/python")
    pairs = list(itertools.product(range(1, args.schedule_seeds + 1), range(1, args.jitter_seeds + 1)))
    results: dict[str, list[tuple[int, int, str | None]]] = {}
    skips: dict[str, list[tuple[int, int]]] = {}
    with tempfile.TemporaryDirectory(prefix="sweep-") as outdir, ThreadPoolExecutor(args.lanes) as pool:
        futures = {pool.submit(lane, repo, python, args.files, s, j, outdir, args.lane_timeout): (s, j)
                   for s, j in pairs}
        for future, (s, j) in futures.items():
            for node, result, message in future.result():
                if result == SKIPPED:
                    skips.setdefault(node, []).append((s, j))
                else:
                    results.setdefault(node, []).append((s, j, message))
    summary = summarise(results, skips, len(pairs))
    with open(args.out, "w") as out:
        json.dump({"files": args.files, "pairs": [list(p) for p in pairs], "nodes": summary}, out, indent=1)
    bad = {n: v for n, v in summary.items() if v["failures"]}
    short = {n: v for n, v in summary.items() if v["runs"] != len(pairs)}
    print(f"{len(summary)} nodes x {len(pairs)} seed pairs, {len(bad)} failing, {len(short)} with missing runs")
    for node, v in sorted(bad.items()):
        print(f"{v['kind']:18s} {v['failures']}/{v['runs']}  {node}  seeds={v['failing_seeds'][:6]}")
    for node, v in sorted(short.items()):
        print(f"MISSING {node}: {v['runs']}/{len(pairs)} executed, {v['skips']} skipped", file=sys.stderr)
    return 1 if bad or short else 0


if __name__ == "__main__":
    sys.exit(main())
