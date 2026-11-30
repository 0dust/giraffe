"""VirtualLoop schedule perturbation (design A4): seeded, off by default."""

import asyncio
import threading
import time

from tests.virtual_clock import SCHEDULE_SEED_ENV, run_virtual


async def observed_order():
    order = []

    async def ready(index):
        await asyncio.sleep(0)
        order.append(("ready", index))

    async def timer(index):
        await asyncio.sleep(1)  # same due time for every task: a pure tie
        order.append(("timer", index))

    await asyncio.gather(*(ready(i) for i in range(6)), *(timer(i) for i in range(6)))
    return order


def run(monkeypatch, seed):
    if seed is None:
        monkeypatch.delenv(SCHEDULE_SEED_ENV, raising=False)
    else:
        monkeypatch.setenv(SCHEDULE_SEED_ENV, str(seed))
    return run_virtual(monkeypatch, observed_order())


def test_default_schedule_is_unperturbed_and_deterministic(monkeypatch):
    first, second = run(monkeypatch, None), run(monkeypatch, None)
    assert first == second
    assert first[:6] == [("ready", i) for i in range(6)]  # asyncio's FIFO ready queue
    # Equal-time timers keep asyncio's heap order (not FIFO, but fixed run to run).
    assert sorted(first[6:]) == [("timer", i) for i in range(6)]


def test_seeded_schedule_reorders_timer_ties_but_keeps_call_soon_fifo(monkeypatch):
    orders = {seed: run(monkeypatch, seed) for seed in range(8)}
    timers = {tuple(i for kind, i in order if kind == "timer") for order in orders.values()}
    assert len(timers) > 1
    for order in orders.values():
        # call_soon FIFO (task creation and wake order) is a documented guarantee: never permuted.
        assert order[:6] == [("ready", i) for i in range(6)]
        # Perturbation reorders within an iteration; it never runs a timer before it is due.
        assert [kind for kind, _ in order[6:]] == ["timer"] * 6
    # The same seed replays the same schedule (within one process).
    assert run(monkeypatch, 3) == orders[3]


async def near_tie():
    order = []

    async def accumulated():
        await asyncio.sleep(.1)
        await asyncio.sleep(.2)  # due at 0.30000000000000004
        order.append("accumulated")

    async def direct():
        await asyncio.sleep(.3)
        order.append("direct")

    await asyncio.gather(accumulated(), direct())
    return tuple(order)


def test_seeded_jitter_explores_nominal_ties(monkeypatch):
    def outcome(seed):
        if seed is None:
            monkeypatch.delenv(SCHEDULE_SEED_ENV, raising=False)
        else:
            monkeypatch.setenv(SCHEDULE_SEED_ENV, str(seed))
        return run_virtual(monkeypatch, near_tie())

    assert {outcome(None) for _ in range(3)} == {("direct", "accumulated")}  # float order, fixed
    assert {outcome(seed) for seed in range(20)} == {("direct", "accumulated"), ("accumulated", "direct")}


async def thread_completions():
    order = []

    started, release = threading.Barrier(7), threading.Event()

    def job(index):
        started.wait()
        release.wait()
        return index

    loop = asyncio.get_running_loop()
    futures = [loop.run_in_executor(None, job, i) for i in range(6)]
    await asyncio.to_thread(started.wait)
    release.set()
    time.sleep(.05)  # hold the loop thread so all six completions land in one batch
    for future in asyncio.as_completed(futures):
        order.append(await future)
    return tuple(order)


def test_seeded_mode_permutes_executor_completion_order(monkeypatch):
    seen = set()
    for seed in range(10):
        monkeypatch.setenv(SCHEDULE_SEED_ENV, str(seed))
        seen.add(run_virtual(monkeypatch, thread_completions()))
    assert len(seen) > 1 and all(sorted(order) == list(range(6)) for order in seen)
