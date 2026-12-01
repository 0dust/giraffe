"""Real-time guard: baseline lists may only shrink, and the guard and AST backstop bite."""

import os
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tests import realtime_guard as guard
from tests.realtime_static import scan_source, scan_tree

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
ENV.pop(guard.RECORD_ENV, None)


def collected_ids():
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--collect-only", "tests"],
                         cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return {line.strip() for line in out.stdout.splitlines() if "::" in line}


@pytest.mark.parametrize("area", guard.AREAS)
def test_baseline_header_matches_body_and_never_grows(area):
    path = guard.BASELINE_DIR / f"{area}.txt"
    count, sha, ids = guard.read_baseline(path)
    assert count is not None and sha is not None, (
        f"{path}: missing '# count=<n> sha256=<hex> recorded-on=<platform>' header")
    assert "recorded-on=" in path.read_text().splitlines()[0], f"{path}: header must name the recording platform"
    assert len(ids) <= count, (
        f"{path} grew: {len(ids)} ids but its committed ceiling (header count) is {count}. The list may only "
        f"shrink. New real-time tests must use run_virtual/SimEndpoint or carry @pytest.mark.realtime(reason=...). "
        f"Raising the ceiling means editing the header line, which shows in review.")
    assert ids == sorted(set(ids)), f"{path}: ids must be sorted and unique"
    assert len(ids) == count and sha == guard.body_sha(ids), (
        f"{path}: header (count={count} sha256={sha}) does not match the body ({len(ids)} ids, "
        f"sha256={guard.body_sha(ids)}). After removing ids, rewrite the header to the new count and hash.")
    wrong = [i for i in ids if guard.area_of(i) != area]
    assert not wrong, f"{path}: ids belong to another area: {wrong}"


def test_baselines_hold_no_stale_ids():
    existing = collected_ids()
    stale = {area: [i for i in guard.read_baseline(guard.BASELINE_DIR / f"{area}.txt")[2] if i not in existing]
             for area in guard.AREAS}
    stale = {area: ids for area, ids in stale.items() if ids}
    assert not stale, f"baseline ids that no longer exist must be removed (and the header updated): {stale}"


def test_no_unlisted_literal_real_waits_in_tests():
    problems = scan_tree(ROOT / "tests", set(guard.baseline_ids()))
    assert not problems, "literal real waits outside realtime/baseline tests:\n" + "\n".join(problems)


PLANTED = '''
import asyncio, threading, time
import pytest
from tests.fake_endpoint import FakeEndpoint
from tests.virtual_clock import run_virtual

def test_asyncio_run_50ms():
    asyncio.run(asyncio.sleep(0.05))

def test_time_sleep_50ms():
    time.sleep(0.05)

def test_fake_endpoint():
    with FakeEndpoint():
        pass

def test_thread_started_by_test_waits():
    thread = threading.Thread(target=lambda: threading.Event().wait(0.05))
    thread.start(); thread.join()

def test_virtual_hour_is_free(monkeypatch):
    run_virtual(monkeypatch, asyncio.sleep(3600))

@pytest.mark.realtime(reason="planted: deliberately real")
def test_marked_realtime_may_wait():
    asyncio.run(asyncio.sleep(0.05))

def test_tiny_sleep_is_free():
    time.sleep(0.001)

def test_sysctl_probe_is_exempt():
    from giraffe import open_files
    open_files._macos_cap()

def test_asyncio_run_executor_job_teardown_is_free():
    async def main():
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, time.sleep, 0.004)  # still running at teardown: shutdown really selects
        return await loop.run_in_executor(None, int, "7")
    assert asyncio.run(main()) == 7

def test_unfired_hang_guard_is_counted():
    # A hang guard on a real loop is counted at creation, fired or not (F95 is
    # settled by creation counting: no dependence on whether the loop idles).
    async def main():
        return await asyncio.wait_for(asyncio.sleep(0), 5)
    asyncio.run(main())

def test_periodic_product_timer_finishing_early_is_counted():
    # The run monitor's shape: a 50 ms periodic tick, but the run ends first.
    # Counting only fired timers flagged this on slow runners only.
    async def main():
        done = asyncio.Event()
        async def monitor():
            while not done.is_set():
                await asyncio.sleep(.05)
        task = asyncio.create_task(monitor())
        await asyncio.sleep(0)
        done.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(main())
'''


def run_planted(tmp_path, source, name):
    planted = ROOT / "tests" / name
    planted.write_text(source)
    try:
        xml = tmp_path / "out.xml"
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}",
                              f"tests/{name}"], cwd=ROOT, env=ENV, capture_output=True, text=True)
        outcomes = {}
        if xml.exists():
            for case in ET.parse(xml).getroot().iter("testcase"):
                bad = [child for child in case if child.tag in {"failure", "error"}]
                outcomes[case.get("name")] = (bad[0].tag, bad[0].get("message", "")) if bad else ("passed", "")
        return out, outcomes
    finally:
        planted.unlink()


def test_planted_real_time_tests_fail_via_guard_and_ast(tmp_path):
    name = f"test_zz_planted_realtime_{os.getpid()}.py"
    out, outcomes = run_planted(tmp_path, PLANTED, name)
    for test in ("test_asyncio_run_50ms", "test_time_sleep_50ms", "test_fake_endpoint", "test_thread_started_by_test_waits",
                 "test_unfired_hang_guard_is_counted", "test_periodic_product_timer_finishing_early_is_counted"):
        kind, message = outcomes[test]
        assert kind == "error" and "really waited" in message, (test, outcomes[test], out.stdout[-2000:])
    assert "timer created timeout=0.05" in outcomes["test_asyncio_run_50ms"][1]
    assert "timer created timeout=5" in outcomes["test_unfired_hang_guard_is_counted"][1]
    assert "timer created timeout=0.05" in outcomes["test_periodic_product_timer_finishing_early_is_counted"][1]
    assert "time.sleep timeout=0.05" in outcomes["test_time_sleep_50ms"][1]
    assert "FakeEndpoint.__enter__" in outcomes["test_fake_endpoint"][1]
    assert "Event.wait timeout=0.05" in outcomes["test_thread_started_by_test_waits"][1]
    for test in ("test_virtual_hour_is_free", "test_marked_realtime_may_wait", "test_tiny_sleep_is_free",
                 "test_sysctl_probe_is_exempt", "test_asyncio_run_executor_job_teardown_is_free"):
        assert outcomes[test] == ("passed", ""), (test, outcomes[test])
    flagged = scan_source(PLANTED, f"tests/{name}")
    assert [p.split("::")[1].split(" ")[0] for p in flagged] == [
        "test_asyncio_run_50ms", "test_time_sleep_50ms", "test_thread_started_by_test_waits",
        "test_periodic_product_timer_finishing_early_is_counted"], flagged


def test_realtime_mark_without_reason_is_a_usage_error(tmp_path):
    name = f"test_zz_planted_reasonless_{os.getpid()}.py"
    out, _ = run_planted(tmp_path, "import pytest\n\n@pytest.mark.realtime\ndef test_x():\n    pass\n", name)
    assert out.returncode == 4 and f"tests/{name}::test_x" in out.stderr + out.stdout, out.stderr[-2000:]


def test_ast_exempts_only_sync_virtual_tests():
    source = textwrap.dedent('''
        import asyncio
        from tests.virtual_clock import run_virtual
        def helper(monkeypatch, coroutine):
            return run_virtual(monkeypatch, coroutine)
        def real_helper(coroutine):
            return asyncio.run(coroutine)
        def test_virtual(monkeypatch):
            helper(monkeypatch, asyncio.sleep(5))
        def test_mixed(monkeypatch):
            helper(monkeypatch, asyncio.sleep(5)); real_helper(asyncio.sleep(5))
        def test_plain():
            asyncio.run(asyncio.sleep(0.05))
        async def test_async():
            await asyncio.sleep(0.05)
    ''')
    flagged = {p.split("::")[1].split(" ")[0] for p in scan_source(source, "tests/x.py")}
    assert flagged == {"test_mixed", "test_plain", "test_async"}
