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


def test_executor_shutdown_freezes_the_clock_until_workers_exit(monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        pool = concurrent.futures.ThreadPoolExecutor(1)
        loop.set_default_executor(pool)
        # Submit directly so only the join, not run_in_executor, can freeze time.
        release = threading.Event()
        worker = pool.submit(release.wait, 5)
        select = loop._selector.select

        def poll(timeout=None):
            # The loop decides whether to advance to the deadline before polling.
            release.set()
            return select(timeout)

        monkeypatch.setattr(loop._selector, "select", poll)
        # Model Runner's shutdown deadline on Python 3.11 as well as 3.12+.
        async with asyncio.timeout(1):
            await loop.shutdown_default_executor()
        assert worker.done() and worker.result()
        assert clock.monotonic() == 0
        await asyncio.sleep(1)
        assert clock.monotonic() == 1

    run_virtual(monkeypatch, scenario())


def spin_until(condition, seconds=5):
    end = time.perf_counter() + seconds
    while not condition() and time.perf_counter() < end:
        pass


@pytest.mark.parametrize("handoff", ["run_in_executor", "wrap_future"])
def test_clock_stays_frozen_until_the_loop_receives_the_executor_result(monkeypatch, handoff):
    # Reviewer repro: the worker has returned, but asyncio's cross-thread post of the
    # result is held back. A 10 ms virtual deadline must not expire in that gap.
    async def scenario():
        loop = asyncio.get_running_loop()
        loop_thread, post, run_once = threading.get_ident(), loop.call_soon_threadsafe, loop._run_once
        turns, wrapped = [], threading.Event()
        wrapped.held = False  # hold back only the result's post

        def counted_run_once():
            turns.append(loop.time())
            run_once()
        loop._run_once = counted_run_once

        def held_post(callback, *args, **kwargs):
            if threading.get_ident() != loop_thread and not wrapped.held:
                wrapped.held, seen = True, len(turns)
                post(lambda: None)  # wake the loop, then let it run three iterations
                spin_until(lambda: len(turns) >= seen + 3)
            return post(callback, *args, **kwargs)
        loop.call_soon_threadsafe = held_post

        def job():
            spin_until(wrapped.is_set)  # finish only once asyncio is waiting on the handoff
            return 7
        if handoff == "run_in_executor":
            work = loop.run_in_executor(None, job)
            wrapped.set()
            return await asyncio.wait_for(work, .01), clock.monotonic()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            work = asyncio.wrap_future(pool.submit(job))
            wrapped.set()
            return await asyncio.wait_for(work, .01), clock.monotonic()

    assert run_virtual(monkeypatch, scenario()) == (7, 0)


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
