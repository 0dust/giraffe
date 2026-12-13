"""Dispatch the cancellation recipe and matched recovery experiment."""

from __future__ import annotations

import asyncio

from . import clock
from .cancellation_recipe import cancellation_recipe
from .fixtures import deterministic_options, traffic_fixtures
from .request_outcome import request_outcome


async def execute_cancellation(run, target, client, effective, options, *, builtin_fixtures):
    fixtures = builtin_fixtures(effective)
    planned = {step.scenario: step.count for step in cancellation_recipe(options, fixtures["limits"])}
    normal = [spec.model_copy(update={"scorer": "none", "options": deterministic_options(run.config, spec.options)})
                     if spec.fixture_id.startswith("limits.stop.") else spec
                     for spec in fixtures["limits"] if spec.cancel_after_ms is None
                     and not spec.fixture_id.startswith("limits.stop_control")]
    cancel = [spec.model_copy(update={"cancel_after_ms": None,
                                     "cancel_after_chunks": options["cancel_after_chunks"]})
              for spec in fixtures["limits"] if spec.cancel_after_ms is not None]
    await run.group(target, client, [spec for spec in fixtures["limits"]
                    if spec.fixture_id.startswith("limits.stop_control")], "stop_control",
                    count=planned["stop_control"], checks=["cancellation"])
    await run.group(target, client, normal, "limits",
                    count=planned["limits"], checks=["cancellation"])
    if "cancellation_baseline" in planned:
        # Same-fixture baseline: a follow-up queued behind leaked generation shows as delay.
        await run.group(target, client, fixtures["short"][:1], "cancellation_baseline",
                        count=planned["cancellation_baseline"], checks=["cancellation"])
    await run.group(target, client, cancel, "client_cancel", count=planned.get("client_cancel", 0),
                    checks=["cancellation"])
    # Follow-ups go immediately after the disconnect, while leaked work would still run.
    await run.group(target, client, fixtures["short"], "cancellation_probe",
                    count=planned["cancellation_probe"], checks=["cancellation"])
    if "client_deadline" in planned:  # Only planned with a cancel fixture, so cancel[0] exists.
        deadline_spec = run._spec(cancel[0].model_copy(update={"cancel_after_ms": None, "cancel_after_chunks": None}),
                              "client_deadline", ["cancellation"])
        probe_timeout = min(options["deadline_probe_ms"] / 1000, effective.request_timeout_seconds)
        run.observations[target.name]["deadline_probe_ms"] = probe_timeout * 1000
        await run.request(target, client, deadline_spec, timeout_override=probe_timeout)
    from .backend_cancellation import exercise

    # The exercise records why verification is unavailable and only sends for eligible targets.
    await exercise(run, target, client, fixtures)


def prepare_recovery(run, target, effective, *, builtin_fixtures):
    """Resolve probes and reserve later work before the inter-check cleanup wait."""
    from .planning import recovery_later_reserves

    probes = builtin_fixtures(effective)["sustained"]
    reserve, has_later_work = recovery_later_reserves(
        run.config, runtime_counts_by_target={target.name: run.runtime_gateway_request_counts(target)},
    )[target.name]
    return probes, reserve, has_later_work


async def execute_recovery(run, target, client, effective, probe_specs, later_reserve, has_later_work):
    remaining = run.remaining(target.name)
    if remaining is None or remaining > (
            later_reserve + 2 * effective.samples
            + max(effective.limits.min_samples, effective.concurrency*2)):
        # Uncounted warm-up so the baseline is not the probe fixture's cold first use.
        await run.request(target, client, probe_specs[0].model_copy(update={
            "scenario": "recovery_prime", "check_ids": []}))
    await run.group(target, client, probe_specs, "recovery_baseline",
                    count=effective.samples, checks=["recovery"])
    remaining = run.remaining(target.name)
    reserved = later_reserve + effective.samples
    # Preserve later fixed work and probes; cap the remaining share
    # only when another selected check still needs request budget.
    allowance = (max(0, min(remaining // 2 if has_later_work else remaining, remaining-reserved))
                 if remaining is not None else None)
    budget = {
        "allowance": allowance, "reserved_later": reserved,
        "policy": "reserve fixed later work and probes; half quota cap only with later checks"}
    run.observations[target.name]["sustained_budget"] = budget
    heavy = traffic_fixtures(effective)
    heavy_specs = [spec.model_copy(update={
        "deadline_source": "check" if effective._request_timeout_check else "run",
        "timeout_check": effective._request_timeout_check})
        for spec in heavy["long_input"] + heavy["long_output"]]
    end = min(run.deadline, clock.monotonic() + effective.sustained_seconds)
    dispatched, exhausted = 0, False
    async def worker():
        nonlocal dispatched, exhausted
        while clock.monotonic() < end:
            if (allowance is not None and dispatched >= allowance) or not run.allowed(target.name):
                if allowance is not None and dispatched >= allowance:
                    budget["allowance_exhausted"] = True
                    run.mark_request_limit()
                exhausted = True
                return
            index = dispatched
            dispatched += 1
            spec = run._spec(heavy_specs[index % len(heavy_specs)], "sustained", ["recovery"])
            await run.request(target, client, spec, admission_deadline=end, prepared_admission=True)
    run.start_condition(target.name, "sustained", planned=allowance, planned_kind="upper_bound")
    run.emit("scenario_started", target.name, "sustained")
    outcomes = await asyncio.gather(*(worker() for _ in range(effective.concurrency)),
                                    return_exceptions=True)
    worker_cancelled = False
    for outcome in outcomes:
        # A sustained worker can be cancelled by its own phase or
        # transport. Preserve its record and still probe recovery.
        # Cancellation of this target itself propagates from gather.
        if isinstance(outcome, asyncio.CancelledError) and not asyncio.current_task().cancelling():
            worker_cancelled = True
            continue
        if isinstance(outcome, BaseException):
            raise outcome
    run.emit("scenario_finished", target.name, "sustained")
    run.finish_condition(target.name, "sustained", reason="sending window ended" if allowance is None or dispatched < allowance else None)
    sustained = [r for r in run.records if r.target == target.name and r.scenario == "sustained"]
    run.observations[target.name]["sustained_batches"] = len(sustained)
    window_ms = max((r.completed_ms for r in sustained), default=0) - min(
        (r.dispatch_ms for r in sustained), default=0)
    weighted = sum(r.completed_ms-r.dispatch_ms for r in sustained) / window_ms if window_ms else 0
    enough = len(sustained) >= max(effective.limits.min_samples, effective.concurrency*2)
    # Dispatch/refill and drain edges make an exact time average of C
    # impossible. Require >=90% occupancy as well as the observed peak.
    loaded = enough and weighted >= effective.concurrency*.9 and run.peak[(target.name, "sustained")] >= effective.concurrency
    elapsed = clock.monotonic() >= end and end < run.deadline
    if elapsed and not exhausted and not worker_cancelled:
        budget["allowance_exhausted"] = False
    successful = sum(request_outcome(r) == "ok" for r in sustained)
    occupied = weighted >= effective.concurrency*.9 and run.peak[(target.name, "sustained")] >= effective.concurrency
    complete = successful >= effective.limits.min_samples and ((elapsed and occupied) or (exhausted and loaded))
    run.observations[target.name]["sustained_complete"] = complete
    run.observations[target.name]["sustained_completion"] = {
        "reason": "duration elapsed" if elapsed and complete else
                  "allowance consumed with sustained concurrency" if complete else "insufficient load evidence",
        "time_weighted_in_flight": weighted, "minimum_occupancy_fraction": .9,
        "requests": len(sustained), "required_requests": max(effective.limits.min_samples, effective.concurrency*2),
        "successful_requests": successful, "required_successful_requests": effective.limits.min_samples}
    await run.group(target, client, probe_specs, "recovery",
                    count=effective.samples, checks=["recovery"])
