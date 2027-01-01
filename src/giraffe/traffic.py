"""Finite arrival-rate traffic with immediate admission and scored goodput.

The scheduler has no request queue. A missing slot is evidence of the local
generator's limit, not a measurement of the service's internal queue.
"""

from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from giraffe import clock
from giraffe import reason_codes as rc
from giraffe import states
from .models import MAX_PLANNED_ARRIVALS, Limits, RequestRecord, RequestSpec, TrafficConfig


AUTHORITATIVE_TERMINATION_REASONS = {
    "endpoint_unresponsive", "user_stop", "server_shutdown", "memory_limit", "error_threshold", "rate_limit_threshold",
    "run_duration_limit",
}


def load_rate_text(rate: float) -> str:
    """Round-trip the configured rate in load point IDs and their labels.

    Six significant digits (:g) can give distinct stages the same ID.
    Keep the compact spelling of integer rates, e.g. r5 rather than r5.0.
    """
    return str(rate).removesuffix(".0")


class ScheduleObservation:
    """Record scheduler intent, independently of admission or actual occupancy.

    Intervals use the run's monotonic origin, as do request dispatch timestamps.
    They are appended when entered (including live/partial runs), then closed in
    place. A zero target during drain means no further work is intended, even
    though outstanding requests can remain active above that target.
    """

    def __init__(self, rows, *, start, origin, stage_id, check_id, kind,
                 concurrency=None, rate=None, label=None, pattern=None):
        self.rows = rows
        self.origin = origin
        self.sending = {
            "stage_id": stage_id, "check_id": check_id, "kind": kind,
            "label": label or stage_id, "pattern": pattern,
            "start_ms": (start - origin) * 1000, "end_ms": None,
            "intended_concurrency": concurrency, "intended_rate_rps": rate,
        }
        self.drain = None
        if rows is not None:
            rows.append(self.sending)

    def begin_drain(self, when):
        if self.drain is not None:
            return
        elapsed = max(self.sending["start_ms"], (when - self.origin) * 1000)
        self.sending["end_ms"] = elapsed
        self.drain = {
            **self.sending, "stage_id": self.sending["stage_id"] + ".drain",
            "kind": "drain", "label": "Drain", "start_ms": elapsed, "end_ms": None,
            "intended_concurrency": 0 if self.sending["intended_concurrency"] is not None else None,
            "intended_rate_rps": 0 if self.sending["intended_rate_rps"] is not None else None,
        }
        if self.rows is not None:
            self.rows.append(self.drain)

    def finish(self, when):
        self.begin_drain(when)
        self.drain["end_ms"] = max(self.drain["start_ms"], (when - self.origin) * 1000)


def arrival_schedule(traffic: TrafficConfig, rate_rps: float, stage_index: int = 0, *, poisson_unconditioned: bool = False):
    """Return a bounded, reproducible list of (offset seconds, workload class)."""
    arrivals, choices = random.Random(traffic.seed + stage_index), random.Random(
        (traffic.seed + stage_index) ^ 0x6A09E667
    )
    weights = traffic.mix.model_dump() if hasattr(traffic.mix, "model_dump") else traffic.mix
    classes = [key for key, weight in weights.items() if weight > 0]
    cumulative, total = [], 0.0
    for key in classes:
        total += weights[key]
        cumulative.append(total)
    if traffic.arrival == "poisson" and poisson_unconditioned:
        schedule, offset = [], arrivals.expovariate(rate_rps)
        while offset < traffic.duration_seconds:
            if len(schedule) >= MAX_PLANNED_ARRIVALS:
                return schedule, True
            kind = choices.choices(classes, weights=[weights[k] for k in classes])[0]
            schedule.append((offset, kind))
            offset += arrivals.expovariate(rate_rps)
        return schedule, False
    # Condition Poisson arrivals on N so a seeded draw cannot under-offer a rate.
    count = (round(rate_rps * traffic.duration_seconds) if traffic.arrival == "poisson"
             else math.ceil(rate_rps * traffic.duration_seconds))
    if traffic.arrival == "steady":
        while count > 0 and (count - 1) / rate_rps >= traffic.duration_seconds:
            count -= 1
        while count / rate_rps < traffic.duration_seconds:
            count += 1
    overflow = count > MAX_PLANNED_ARRIVALS
    count = min(count, MAX_PLANNED_ARRIVALS)
    offsets = (sorted(arrivals.random() * traffic.duration_seconds for _ in range(count))
               if traffic.arrival == "poisson" else None)
    schedule = []
    for index in range(count):
        choice = choices.random() * total
        kind = next(key for key, bound in zip(classes, cumulative, strict=True) if choice < bound)
        schedule.append((index / rate_rps if offsets is None else offsets[index], kind))
    return schedule, overflow


def _timing(record: RequestRecord, limits: Limits) -> tuple[bool, bool]:
    """Return (violated, missing); arrival-relative latency includes dispatch lag."""
    measured = (
        (limits.first_output_ms, record.arrival_first_output_ms, False),
        (limits.latency_ms, record.arrival_elapsed_ms, False),
        (limits.stream_gap_ms if record.stream_gap_applicable else None,
         record.max_stream_gap_ms if record.stream else None, False),
        (limits.min_output_tokens_per_second, record.generation_tokens_per_second, True),
    )
    violated = missing = False
    for limit, value, minimum in measured:
        if limit is None:
            continue
        if value is None:
            missing = True
        elif (value < limit if minimum else value > limit):
            violated = True
    return violated, missing


@dataclass(frozen=True)
class StageEvidence:
    """Inference-only stage facts, retained privately while scores are pending.

    Records are deliberately shared so post-run evaluation can update scores.
    All scheduler inputs and timings are captured before evaluation starts.
    """

    stage_index: int
    rate_rps: float
    duration_seconds: float
    observation_seconds: float
    schedule: tuple[tuple[float, str], ...]
    outcomes: tuple[str, ...]
    records: tuple[tuple[int, RequestRecord], ...]
    lifetimes: tuple[tuple[float, float], ...]
    reasons: tuple[str, ...]
    peak: int
    execution_errors: int
    overflow: bool
    interrupted: bool
    drain_expired: bool
    stalls: tuple[tuple[float, float], ...] = ()
    arrival: str = "steady"
    started_monotonic: float | None = None
    sending_seconds: float | None = None
    offer_lags_ms: tuple[float | None, ...] = ()


@dataclass(frozen=True)
class ExplicitTrafficStage:
    """Runtime settings for a stage whose caller has already built its offers."""

    duration_seconds: float
    max_in_flight: int
    scheduler_lag_tolerance_ms: float
    drain_timeout_seconds: float | None = None
    arrival: str = "steady"


async def run_stage(
    *,
    traffic: TrafficConfig | ExplicitTrafficStage,
    rate_rps: float,
    stage_index: int,
    execute: (
        Callable[[RequestSpec, Callable[[RequestRecord], None]], Awaitable[RequestRecord | None]]
        | Callable[[RequestSpec, Callable[[RequestRecord], None], Callable[[], bool]], Awaitable[RequestRecord | None]]
    ),
    reserve_offer: Callable[[], bool],
    try_acquire: Callable[[], bool],
    release: Callable[[], None],
    stop_reason: Callable[[], str | None],
    deadline: float,
    on_drop: Callable[[], None] | None = None,
    schedule_override: list[tuple[float, str]] | None = None,
    spec_factory: Callable[[int], RequestSpec],
    check_id: str,
    scenario: str,
    run_start: float | None = None,
    schedule_observations: list[dict] | None = None,
    schedule_stage_id: str | None = None,
    schedule_label: str | None = None,
    schedule_pattern: str | None = None,
) -> StageEvidence:
    """Run one stage; callbacks own shared run budgets and global admission slots.

    ``traffic.max_in_flight`` must already be resolved against the global bound.
    ``execute`` uses the reserved slot without waiting for another semaphore and
    calls its second argument to annotate the terminal record before persisting
    or returning it. It must finish promptly after cancellation, returning that record or
    attaching it as ``giraffe_record`` to the propagated CancelledError.
    Explicit stages also pass an eligibility check to call before transport dispatch.
    ``on_drop`` reports reserved offers that never dispatch, including tasks
    cancelled before starting; unreserved schedule entries are not drops.
    """
    if traffic.max_in_flight is None:
        raise ValueError("resolve traffic.max_in_flight against the global bound first")
    if schedule_override is None:
        if isinstance(traffic, ExplicitTrafficStage):
            raise ValueError("an explicit traffic stage requires a finite offer schedule")
        schedule, overflow = arrival_schedule(traffic, rate_rps, stage_index)
    else:
        schedule, overflow = schedule_override, len(schedule_override) > MAX_PLANNED_ARRIVALS
    started_at = clock.monotonic()
    intent = ScheduleObservation(
        schedule_observations, start=started_at,
        origin=run_start if run_start is not None else started_at,
        stage_id=schedule_stage_id or scenario,
        check_id=check_id, kind="arrival_rate", label=schedule_label,
        pattern=schedule_pattern or traffic.arrival,
        # A synthetic rate used to drive a finite burst schedule is not an
        # intended continuous arrival rate.
        rate=None if schedule_pattern == "bursts" else rate_rps,
    )
    stage_end = started_at + traffic.duration_seconds
    stage_cutoff = min(stage_end, deadline)
    explicit = isinstance(traffic, ExplicitTrafficStage)
    sending_finished_at = None
    recorded_sending_end = None
    offer_lags_ms = [None] * len(schedule)
    outcomes = [states.OFFER_NOT_OFFERED] * len(schedule)
    dropped_indices: set[int] = set()
    records: list[tuple[int, RequestRecord]] = []
    lifetimes: dict[int, tuple[float, float]] = {}
    tasks: set[asyncio.Task] = set()
    reasons = []
    peak = 0
    execution_errors = 0
    discard_through = -math.inf if explicit else -1.0
    stalls: list[tuple[float, float]] = []
    interrupted = overflow
    drain_expired = False
    if overflow:
        reasons.append("The Poisson schedule exceeded the finite arrival bound.")

    def interruption() -> str | None:
        return stop_reason() or ("Global duration reached." if clock.monotonic() >= deadline else None)

    async def wait_until(when: float) -> str | None:
        while clock.monotonic() < when:
            if reason := interruption():
                return reason
            await asyncio.sleep(min(.05, max(0, when - clock.monotonic())))
        return interruption()

    def missed_arrival(offset: float, now: float) -> bool:
        nonlocal discard_through
        elapsed = now - started_at
        # Compare explicit offers on the same clock used to wake their tasks.
        due = started_at + offset if explicit else offset
        late = (now > due + traffic.scheduler_lag_tolerance_ms / 1000
                if explicit else (elapsed - offset) * 1000 > traffic.scheduler_lag_tolerance_ms)
        if late:
            # Discard the entire already-due backlog after an excessive stall,
            # rather than replaying it in a catch-up burst. Close Poisson
            # arrivals within the explicit tolerance are legitimate clusters;
            # the next random gap is not a scheduler lateness threshold.
            discard_through = max(discard_through, now if explicit else elapsed)
            stalls.append((offset, elapsed))
        return due <= discard_through

    def blocked_offer(offset: float, now: float, *, refused: bool = False) -> str | None:
        if not explicit:
            return states.OFFER_DROPPED_LATE if missed_arrival(offset, now) else None
        if interruption() is not None:
            return states.OFFER_NOT_OFFERED
        cutoff = stage_cutoff if sending_finished_at is None else sending_finished_at
        if refused or now >= cutoff:
            # A closed window takes precedence when it precedes the lag limit.
            # The public ledger keeps reserved offers that did not dispatch.
            late = (started_at+offset+traffic.scheduler_lag_tolerance_ms/1000 < cutoff
                    and missed_arrival(offset, now))
            return states.OFFER_DROPPED_LATE if late else states.OFFER_NOT_OFFERED
        return states.OFFER_DROPPED_LATE if missed_arrival(offset, now) else None

    def finish_sending() -> float:
        nonlocal sending_finished_at, recorded_sending_end
        if sending_finished_at is None:
            now = clock.monotonic()
            sending_finished_at = max(started_at, min(now, stage_cutoff)) if explicit else now
            # Load reports the closed sending window even if the scheduler
            # wakes later. Keep the actual wake as the drain timeout anchor.
            recorded_sending_end = (max(started_at, min(sending_finished_at, stage_cutoff))
                                    if check_id == "load" else sending_finished_at)
            intent.begin_drain(recorded_sending_end)
        return sending_finished_at

    def drop(index: int, outcome: str):
        states.check_offer_transition(outcomes[index], outcome)
        outcomes[index] = outcome
        if index not in dropped_indices:
            dropped_indices.add(index)
            if on_drop:
                on_drop()

    def annotate(index: int, kind: str, offset: float, lag_ms: float, record: RequestRecord):
        record.traffic_rate_rps = rate_rps
        record.traffic_class = kind
        record.scheduled_offset_ms = offset * 1000
        if check_id == "load" or scenario == "scale_down_followup":
            # Offsets can repeat, and dropped offers leave gaps in the schedule.
            record.answer_occurrence = index
        if run_start is not None and record.scheduled_ms is not None:
            clock_start = record.timing_start_ms if record.timing_start_ms is not None else record.dispatch_ms
            if clock_start is not None:
                lag_ms = max(lag_ms, clock_start-record.scheduled_ms)
        if explicit:
            offer_lags_ms[index] = lag_ms
        record.dispatch_lag_ms = lag_ms
        record.arrival_first_output_ms = (lag_ms + record.first_output_ms
                                           if record.first_output_ms is not None else None)
        record.arrival_elapsed_ms = lag_ms + record.elapsed_ms
        # Preserve transport cancellation provenance, including designed stops.
        if record.status == "cancelled" and record.load_point is not None:
            if record.termination_reason not in AUTHORITATIVE_TERMINATION_REASONS:
                record.error, record.error_code, record.exception_class = (
                    "overall run deadline reached" if drain_expired
                    else "; ".join(reasons) or "run stopped",
                    rc.LOAD_STAGE_CANCELLED, None,
                )
            record.load_point["cancellation_reason"] = record.error

    async def dispatch(index: int, kind: str, offset: float):
        nonlocal execution_errors
        dispatched = clock.monotonic()
        lag_ms = max(0.0, (dispatched - started_at - offset) * 1000)
        offer_lags_ms[index] = lag_ms
        if outcome := blocked_offer(offset, dispatched):
            drop(index, outcome)
            return
        states.check_offer_transition(outcomes[index], states.OFFER_STARTED)
        outcomes[index] = states.OFFER_STARTED
        try:
            spec = spec_factory(index).model_copy(update={
                "scenario": scenario, "check_ids": [check_id],
            })
            if run_start is not None:
                spec.workload = {**spec.workload, "scheduled_ms": (started_at - run_start + offset) * 1000}
            def annotate_record(record):
                annotate(index, kind, offset, lag_ms, record)

            refusal = None
            if explicit:
                ready = clock.monotonic()
                lag_ms = max(0.0, (ready - started_at - offset) * 1000)
                offer_lags_ms[index] = lag_ms
                if outcome := blocked_offer(offset, ready):
                    drop(index, outcome)
                    return

                def check_admission():
                    nonlocal refusal
                    now = clock.monotonic()
                    refusal = blocked_offer(offset, now)
                    if refusal is not None:
                        offer_lags_ms[index] = max(0.0, (now - started_at - offset) * 1000)
                    return refusal is None

                record = await execute(spec, annotate_record, check_admission)
            else:
                record = await execute(spec, annotate_record)
            if record is None:
                if explicit and refusal is None:
                    refused = clock.monotonic()
                    offer_lags_ms[index] = max(0.0, (refused-started_at-offset)*1000)
                    refusal = blocked_offer(offset, refused, refused=True)
                drop(index, refusal or states.OFFER_NOT_OFFERED)
                return
            records.append((index, record))
        except asyncio.CancelledError as exc:
            states.check_offer_transition(outcomes[index], states.OFFER_CANCELLED)
            outcomes[index] = states.OFFER_CANCELLED
            record = getattr(exc, "giraffe_record", None)
            if record is not None:
                records.append((index, record))
            elif explicit:
                drop(index, states.OFFER_NOT_OFFERED)
        except Exception:
            # Backend normally records exceptions. Keep a truthful failure if a
            # callback unexpectedly escapes without leaking transport text.
            execution_errors += 1
        finally:
            lifetimes[index] = (dispatched - started_at, clock.monotonic() - started_at)

    def finished(task: asyncio.Task):
        # A done callback also runs when cancellation happens before the task's
        # coroutine starts; a coroutine finalizer alone can leak that slot.
        release()
        tasks.discard(task)

    try:
        if not overflow:
            for index, (offset, kind) in enumerate(schedule):
                reason = await wait_until(started_at + offset)
                if reason:
                    reasons.append(reason)
                    interrupted = True
                    break
                if not reserve_offer():
                    reasons.append("Request budget stopped the planned arrivals.")
                    interrupted = True
                    break
                now = clock.monotonic()
                offer_lags_ms[index] = max(0, (now - started_at - offset) * 1000)
                if outcome := blocked_offer(offset, now):
                    drop(index, outcome)
                    continue
                active = sum(not task.done() for task in tasks)
                if active >= traffic.max_in_flight or not try_acquire():
                    drop(index, states.OFFER_DROPPED_LOCAL)
                    continue
                states.check_offer_transition(outcomes[index], states.OFFER_DISPATCHING)
                outcomes[index] = states.OFFER_DISPATCHING
                task = asyncio.create_task(dispatch(index, kind, offset))
                tasks.add(task)
                task.add_done_callback(finished)
                peak = max(peak, active + 1)
                # Give the reserved request a chance to start before processing
                # another due arrival; this never waits for its completion.
                await asyncio.sleep(0)
            else:
                if reason := await wait_until(stage_end):
                    reasons.append(reason)
                    interrupted = True

        sending_finished_at = finish_sending()
        drain_deadline = (deadline if traffic.drain_timeout_seconds is None else
                          min(deadline, sending_finished_at + traffic.drain_timeout_seconds))
        while tasks:
            if reason := interruption():
                reasons.append(reason)
                interrupted = True
                break
            remaining = drain_deadline - clock.monotonic()
            if remaining <= 0:
                reasons.append("Admitted requests exceeded the drain deadline.")
                drain_expired = True
                break
            await asyncio.wait(tasks, timeout=min(.05, remaining))
    except asyncio.CancelledError:
        reasons.append("Traffic stage cancelled.")
        interrupted = True
    finally:
        finish_sending()
        # Copy: task completion callbacks remove tasks from the live set.
        pending = list(tasks)
        for task in pending:
            task.cancel()
        if pending:
            cleanup = asyncio.gather(*pending, return_exceptions=True)
            while not cleanup.done():
                try:
                    # The run monitor can cancel this stage after it has
                    # already noticed a user stop and begun draining. Preserve
                    # those partial records instead of interrupting cleanup.
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    reasons.append("Traffic stage cancelled.")
                    interrupted = True
        finished_at = clock.monotonic()
        intent.finish(finished_at)

    # A task cancelled before its coroutine starts still consumed an offer.
    for index, outcome in enumerate(outcomes):
        if outcome == states.OFFER_DISPATCHING:
            drop(index, states.OFFER_NOT_OFFERED)

    evidence = StageEvidence(
        stage_index=stage_index, rate_rps=rate_rps,
        duration_seconds=traffic.duration_seconds,
        observation_seconds=finished_at - started_at,
        schedule=tuple(schedule), outcomes=tuple(outcomes), records=tuple(records),
        lifetimes=tuple(lifetimes.values()), reasons=tuple(reasons), peak=peak,
        execution_errors=execution_errors, overflow=overflow, interrupted=interrupted,
        drain_expired=drain_expired, stalls=tuple(stalls),
        arrival=traffic.arrival,
        started_monotonic=started_at,
        sending_seconds=min(traffic.duration_seconds, recorded_sending_end - started_at),
        offer_lags_ms=tuple(offer_lags_ms),
    )
    return evidence

