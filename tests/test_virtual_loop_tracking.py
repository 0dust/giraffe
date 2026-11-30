"""VirtualLoop freezes its clock on real foreign work and fails fast when that work is stuck."""

import asyncio
import concurrent.futures
import gc
import sys
import threading
import time

import pytest

from giraffe import clock, runner
from tests import virtual_clock
from tests.virtual_clock import run_virtual


def busy(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass
    return "done"


@pytest.mark.realtime(reason="proves the stall detector fires after STALL_SECONDS of real time")
def test_stuck_thread_fails_fast_and_teardown_does_not_hang(monkeypatch):
    monkeypatch.setattr(virtual_clock, "STALL_SECONDS", .5)
    release = threading.Event()

    async def scenario():
        await asyncio.wait_for(asyncio.to_thread(release.wait), 30)

    began = time.monotonic()
    try:
        with pytest.raises(AssertionError, match="Virtual clock frozen.*wait"):
            run_virtual(monkeypatch, scenario())
        assert time.monotonic() - began < 5  # raise plus Runner teardown, not a 30 s or endless join
    finally:
        release.set()


def test_finalizers_read_virtual_time_during_runner_teardown(monkeypatch):
    seen = []

    async def ticker():
        try:
            while True:
                yield
                await asyncio.sleep(10)
        finally:
            seen.append((clock.monotonic(), clock._source is time))

    async def scenario():
        agen = ticker()
        await agen.__anext__()
        await asyncio.sleep(25)
        scenario.agen = agen  # left open: closed by Runner's shutdown_asyncgens

    run_virtual(monkeypatch, scenario())
    del scenario.agen
    gc.collect()
    assert seen == [(25, False)]


def test_cancelled_executor_job_keeps_the_clock_frozen_until_its_thread_ends(monkeypatch):
    started, finished = threading.Event(), []

    def job():
        started.set()
        busy(.05)
        finished.append(True)

    async def scenario():
        work = asyncio.get_running_loop().run_in_executor(None, job)
        while not started.is_set():
            await asyncio.sleep(0)
        work.cancel()  # the asyncio wrapper is cancelled; the thread keeps running
        await asyncio.sleep(1)  # the virtual second cannot pass while the thread runs
        return bool(finished), clock.monotonic()

    assert run_virtual(monkeypatch, scenario()) == (True, 1)


@pytest.mark.parametrize("work", [0, .002, .02, .1])
def test_wrap_future_from_a_foreign_pool_is_deterministic(monkeypatch, work):
    # Reviewer repro (adv0c test_zz_virtual_race): the verdict no longer depends on thread speed.
    async def scenario():
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            done, _ = await asyncio.wait({asyncio.wrap_future(pool.submit(busy, work))}, timeout=30)
            return bool(done), clock.monotonic()

    assert run_virtual(monkeypatch, scenario()) == (True, 0)


def test_subprocess_wait_is_decided_by_the_process_not_by_a_race(monkeypatch):
    async def scenario():
        process = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(.3)")
        await asyncio.wait_for(process.wait(), 5)
        return process.returncode, clock.monotonic()

    assert run_virtual(monkeypatch, scenario()) == (0, 0)


def test_run_virtual_can_keep_the_real_metrics_exporter(monkeypatch):
    original = runner._metrics
    run_virtual(monkeypatch, asyncio.sleep(0), exporter=True)
    assert runner._metrics is original
    run_virtual(monkeypatch, asyncio.sleep(0))
    assert runner._metrics is not original
