"""Arrival scheduling, bounded admission, and honest qualification evidence."""

import asyncio
import time
from collections import Counter

import pytest

from giraffe import traffic
from giraffe.models import RequestRecord, RequestSpec, TrafficConfig
from tests.virtual_clock import run_virtual
from tests.clock_helpers import seam_time
from tests.test_concurrent_load import run_load_virtual


def profile(**overrides):
    return TrafficConfig(**({
        "rates": [50], "duration_seconds": .08, "max_in_flight": 4,
        "mix": {"short": 1, "long_input": 0, "long_output": 0},
        "drain_timeout_seconds": .3,
    } | overrides))


class Harness:
    def __init__(self, slots=4, budget=100, delay=.003):
        self.slots, self.available, self.budget = slots, slots, budget
        self.delay = delay
        self.starts, self.finishes, self.records = [], [], []
        self.stop = None
        self.transform = lambda record: record
        self.on_start = lambda: None

    def reserve(self):
        if self.budget <= 0:
            return False
        self.budget -= 1
        return True

    def acquire(self):
        if self.available == 0:
            return False
        self.available -= 1
        return True

    def release(self):
        self.available += 1
        assert self.available <= self.slots

    async def execute(self, spec, finalize_record):
        start = time.monotonic()
        self.starts.append(start)
        self.on_start()
        status = "completed"
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            status = "cancelled"
        self.finishes.append(time.monotonic())
        record = RequestRecord(
            id=str(len(self.records)), target="test", fixture_id=spec.fixture_id,
            scenario=spec.scenario, check_ids=spec.check_ids, started_at="now", status=status,
            elapsed_ms=(time.monotonic() - start) * 1000, valid=status == "completed",
            score=status == "completed", first_output_ms=1, last_output_ms=2,
            answer_chunks=2, output_tokens=2, max_stream_gap_ms=1,
        )
        self.records.append(record)
        record = self.transform(record)
        finalize_record(record)
        return record

    async def run(self, settings=None, deadline=None, **options):
        settings = settings or profile()
        evidence = await traffic.run_stage(
            traffic=settings, rate_rps=settings.rates[0], stage_index=0,
            execute=self.execute, reserve_offer=self.reserve, try_acquire=self.acquire,
            release=self.release, stop_reason=lambda: self.stop,
            deadline=deadline or time.monotonic() + 5,
            spec_factory=lambda index: SPEC, check_id="load", scenario="traffic", **options,
        )
        result = summary(evidence)
        assert result["scheduled"] == sum(result[key] for key in (
            "started", "dropped_local", "dropped_late", "not_offered"))
        assert self.available == self.slots
        return result


SPEC = RequestSpec(fixture_id="short", scenario="traffic", check_ids=["load"],
                   messages=[], scorer="exact", expected="ok")


def summary(evidence):
    """Count the scheduler ledger: every planned arrival has exactly one outcome."""
    outcomes = Counter(evidence.outcomes)
    statuses = Counter(record.status for _, record in evidence.records)
    return {
        "scheduled": len(evidence.schedule), "started": outcomes["started"] + outcomes["cancelled"],
        "dropped_local": outcomes["dropped_local"], "dropped_late": outcomes["dropped_late"],
        "not_offered": outcomes["not_offered"], "completed": statuses["completed"],
        "cancelled": statuses["cancelled"], "failed": evidence.execution_errors,
        "peak_in_flight": evidence.peak, "reasons": list(evidence.reasons),
        "drain_expired": evidence.drain_expired, "overflow": evidence.overflow,
    }


def test_seeded_poisson_and_fixture_mix_are_reproducible_and_uneven():
    settings = profile(arrival="poisson", duration_seconds=1,
                       mix={"short": .5, "long_input": .25, "long_output": .25})
    schedule, overflow = traffic.arrival_schedule(settings, 50)
    assert not overflow
    assert traffic.arrival_schedule(settings, 50) == (schedule, overflow)
    assert traffic.arrival_schedule(settings.model_copy(update={"seed": 43}), 50)[0] != schedule
    assert {kind for _, kind in schedule} == {"short", "long_input", "long_output"}
    intervals = [right[0] - left[0] for left, right in zip(schedule, schedule[1:])]
    assert max(intervals) > 3 * min(intervals)
    assert all(0 < offset < 1 for offset, _ in schedule)


def test_arrivals_start_while_earlier_request_is_still_running(monkeypatch):
    async def scenario():
        monkeypatch.setattr("tests.test_traffic.time", seam_time())
        harness = Harness(delay=.11)
        result = await harness.run(profile(rates=[25], duration_seconds=.12))
        assert len(harness.starts) == 3
        assert harness.starts[1] < harness.finishes[0]
        assert result["peak_in_flight"] == 3 and result["completed"] == 3
        assert all(record.traffic_rate_rps == 25 and record.traffic_class == "short"
                   and record.arrival_elapsed_ms >= record.elapsed_ms for record in harness.records)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("build_seconds,late,unissued", [(.01, 0, 0), (.2, 5, 0), (.6, 8, 2)])
def test_explicit_stage_rechecks_spec_build_delay_before_dispatch(monkeypatch, build_seconds, late, unissued):
    async def scenario():
        monkeypatch.setattr("tests.test_traffic.time", seam_time())
        harness = Harness()
        evidence = []

        def build(index):
            if index == 0:
                asyncio.get_running_loop().now += build_seconds
            return SPEC

        async def execute(spec, finalize, check_admission):
            if check_admission():
                return await harness.execute(spec, finalize)
            return None

        evidence.append(await traffic.run_stage(
            traffic=traffic.ExplicitTrafficStage(duration_seconds=.5, max_in_flight=4,
                                                 scheduler_lag_tolerance_ms=100),
            rate_rps=20, stage_index=0, execute=execute,
            reserve_offer=harness.reserve, try_acquire=harness.acquire, release=harness.release,
            stop_reason=lambda: harness.stop, deadline=5,
            schedule_override=[(index / 20, "short") for index in range(10)],
            spec_factory=build, check_id="load", scenario="traffic",
        ))
        result = summary(evidence[0])
        assert result["dropped_late"] == late
        assert result["not_offered"] == unissued
        assert result["started"] == 10-late-unissued
        assert harness.available == harness.slots
        assert evidence[0].offer_lags_ms[0] == pytest.approx(build_seconds*1000)
        assert all(start < .5 for start in harness.starts)
        if late:
            assert evidence[0].outcomes[0] == "dropped_late"
            assert evidence[0].stalls[0] == (0, build_seconds)
            assert all(start > build_seconds for start in harness.starts)
    run_virtual(monkeypatch, scenario())


def test_nearly_coincident_arrivals_within_tolerance_are_not_missed_ticks(monkeypatch):
    async def scenario():
        monkeypatch.setattr("tests.test_traffic.time", seam_time())
        # A valid uneven cluster can be closer than the event loop's clock/timer
        # resolution. Dispatch lateness, not the next random gap, governs admission.
        schedule = [(0, "short"), (.000001, "short"), (.000002, "short"), (.04, "short")]
        monkeypatch.setattr(traffic, "arrival_schedule", lambda *_: (schedule, False))
        harness = Harness()
        clock = asyncio.get_running_loop()

        def coalesce_first_cluster():
            if len(harness.starts) == 1:
                clock.now += .001

        harness.on_start = coalesce_first_cluster
        result = await harness.run()
        assert result["started"] == result["scheduled"] == 4
        assert result["dropped_late"] == 0
        assert any(0 < record.dispatch_lag_ms < profile().scheduler_lag_tolerance_ms
                   for record in harness.records)

    run_virtual(monkeypatch, scenario())


def test_seeded_poisson_profile_does_not_drop_healthy_nearby_arrivals(monkeypatch):
    async def scenario():
        monkeypatch.setattr("tests.test_traffic.time", seam_time())
        harness = Harness(slots=8, delay=.005)
        result = await harness.run(profile(
            rates=[20], duration_seconds=1, arrival="poisson", seed=43, max_in_flight=8,
        ))
        assert result["scheduled"] == result["started"] == 20
        assert result["dropped_late"] == 0

    run_virtual(monkeypatch, scenario())


def test_local_ceiling_drops_arrivals_without_waiting_or_exceeding_bound(monkeypatch):
    async def virtual_body():
        harness = Harness(slots=2, delay=.15)
        result = await harness.run(profile(rates=[100], duration_seconds=.1, max_in_flight=2))
        assert result["started"] == result["peak_in_flight"] == 2
        assert result["dropped_local"] > 0
        assert harness.budget == 100 - result["scheduled"]

    run_load_virtual(monkeypatch, virtual_body())


def test_budget_exhaustion_counts_exact_remainder_and_drains_admitted_requests(monkeypatch):
    async def scenario():
        monkeypatch.setattr("tests.test_traffic.time", seam_time())
        harness = Harness(budget=2, delay=.07)
        drops = []
        result = await harness.run(profile(rates=[20], duration_seconds=.2),
                                   on_drop=lambda: drops.append(harness.budget))
        assert drops == []
        assert result["scheduled"] == 4
        assert result["started"] == result["completed"] == result["not_offered"] == 2
        assert "Request budget stopped the planned arrivals." in result["reasons"]

    run_virtual(monkeypatch, scenario())


def test_stop_cancels_active_tasks_and_preserves_exact_plan(monkeypatch):
    async def scenario():
        monkeypatch.setattr(__name__ + ".time", seam_time())
        harness = Harness(delay=1)
        harness.on_start = lambda: setattr(harness, "stop", "Stopped by user.")
        start = time.monotonic()
        drops = []
        result = await harness.run(profile(duration_seconds=.2),
                                   on_drop=lambda: drops.append(harness.budget))
        assert drops == []
        assert time.monotonic() - start < .2
        assert result["started"] == result["cancelled"] == 1
        assert result["not_offered"] == result["scheduled"] - 1
        assert "Stopped by user." in result["reasons"]

    run_virtual(monkeypatch, scenario())


async def test_global_deadline_cancels_drain_without_leaking_tasks(monkeypatch):
    harness = Harness(delay=1)
    result = await harness.run(profile(rates=[10], duration_seconds=.2),
                               deadline=time.monotonic() + .025)
    assert result["started"] == result["cancelled"] == 1
    assert result["not_offered"] == 1


def test_outer_cancellation_is_preserved_as_partial_stage_evidence(monkeypatch):
    async def virtual_body():
        harness = Harness(delay=1)
        task = asyncio.create_task(harness.run(profile(duration_seconds=.2)))
        while not harness.starts:
            await asyncio.sleep(0)
        task.cancel()
        result = await task
        assert result["started"] == result["cancelled"] == 1
        assert "Traffic stage cancelled." in result["reasons"]

    run_load_virtual(monkeypatch, virtual_body())


def test_cancellation_before_request_coroutine_starts_still_releases_slot(monkeypatch):
    async def virtual_body():
        create_task = asyncio.create_task

        def cancel_before_start(coroutine):
            task = create_task(coroutine)
            task.cancel()
            return task

        monkeypatch.setattr(traffic.asyncio, "create_task", cancel_before_start)
        harness = Harness()
        drops = []
        result = await harness.run(on_drop=lambda: drops.append(harness.budget))
        assert result["not_offered"] == result["scheduled"] and result["started"] == 0
        assert len(drops) == 100 - harness.budget == result["scheduled"]

    run_load_virtual(monkeypatch, virtual_body())


def test_monitor_cancellation_during_stop_cleanup_keeps_partial_stage(monkeypatch):
    async def virtual_body():
        harness = Harness(delay=1)
        execute = harness.execute
        cleanup_started = asyncio.Event()

        async def slow_cleanup(spec, finalize_record):
            try:
                return await execute(spec, finalize_record)
            finally:
                cleanup_started.set()
                await asyncio.sleep(.02)

        harness.execute = slow_cleanup
        harness.on_start = lambda: setattr(harness, "stop", "Stopped by user.")
        task = asyncio.create_task(harness.run(profile(duration_seconds=.2)))
        await cleanup_started.wait()
        task.cancel()
        result = await task
        assert result["started"] == result["cancelled"] == 1
        assert result["not_offered"] == result["scheduled"] - 1
        assert "Traffic stage cancelled." in result["reasons"]

    run_load_virtual(monkeypatch, virtual_body())


def test_drain_expiry_cancels_unfinished_answers(monkeypatch):
    async def virtual_body():
        harness = Harness(delay=1)
        result = await harness.run(profile(duration_seconds=.04, drain_timeout_seconds=.02))
        assert result["drain_expired"] and result["cancelled"] == 2 and result["completed"] == 0

    run_load_virtual(monkeypatch, virtual_body())


def test_missed_ticks_are_dropped_instead_of_sent_in_a_catchup_burst(monkeypatch):
    async def scenario():
        monkeypatch.setattr("tests.test_traffic.time", seam_time())
        harness = Harness()
        block_once = True

        def block_event_loop_once():
            nonlocal block_once
            if block_once:
                block_once = False
                # A 45 ms loop block on the virtual timeline, as a synchronous stall would cost.
                asyncio.get_running_loop().now += .045

        harness.on_start = block_event_loop_once
        result = await harness.run(profile(rates=[100], duration_seconds=.1,
                                           scheduler_lag_tolerance_ms=10))
        return harness, result

    harness, result = run_virtual(monkeypatch, scenario())
    # Virtual time makes the missed 10-40 ms ticks exact.
    assert result["dropped_late"] == 4
    assert [record.scheduled_offset_ms for record in harness.records] == [0, 50, 60, 70, 80, 90]
    assert harness.records[1].scheduled_offset_ms >= 50
    assert not any(0 < record.scheduled_offset_ms < 50 for record in harness.records)


async def test_poisson_schedule_overflow_is_bounded_and_never_dispatched(monkeypatch):
    monkeypatch.setattr(traffic, "MAX_PLANNED_ARRIVALS", 2)
    harness = Harness()
    result = await harness.run(profile(arrival="poisson", rates=[100], duration_seconds=1))
    assert result["overflow"] and result["scheduled"] == result["not_offered"] == 2
    assert result["started"] == 0


def test_callback_that_does_not_start_request_releases_reserved_slot(monkeypatch):
    async def virtual_body():
        harness = Harness()

        async def no_request(_, finalize_record):
            return None

        harness.execute = no_request
        drops = []
        result = await harness.run(on_drop=lambda: drops.append(harness.budget))
        assert result["not_offered"] == result["scheduled"] and result["started"] == 0
        assert len(drops) == 100 - harness.budget == result["scheduled"]

    run_load_virtual(monkeypatch, virtual_body())


def test_escaped_callback_failure_is_not_reported_as_success(monkeypatch):
    async def virtual_body():
        harness = Harness()

        async def broken_callback(_, finalize_record):
            raise RuntimeError("private transport details")

        harness.execute = broken_callback
        result = await harness.run()
        assert result["failed"] == result["started"] > 0 and result["completed"] == 0
        assert "private transport" not in str(result)

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize("kind", ["local", "late"])
async def test_reserved_offers_dropped_before_sending_notify_live_progress(monkeypatch, kind):
    schedule = [(0, "short"), (.01, "short"), (.02, "short")]
    monkeypatch.setattr(traffic, "arrival_schedule", lambda *_: (schedule, False))
    harness = Harness(slots=0 if kind == "local" else 1)
    drops = []
    if kind == "late":
        def late_reservation():
            time.sleep(.025)
            return Harness.reserve(harness)
        harness.reserve = late_reservation
    result = await harness.run(profile(scheduler_lag_tolerance_ms=1 if kind == "late" else 100),
                               on_drop=lambda: drops.append(harness.budget))
    expected = result["dropped_local"] + result["dropped_late"]
    assert len(drops) == expected > 0
    assert not harness.starts
