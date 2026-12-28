"""Adaptive throughput discovery from repeated, closed-loop request groups."""

from collections import defaultdict
from math import sqrt
from statistics import variance

from . import reason_codes as rc, states
from .fixtures import short_fixtures
from .knee_search import confirmation_level, next_measurement, window_limit
from .models import CHECK_NAMES, CheckResult, RequestSpec
from .performance import concurrency_series
from .request_outcome import count_outcomes, request_outcome
from .request_pack import pack_specs
from .stats import percentile
from .timing import run_quality


def requests(config, custom):
    """Keep request shape and options, without inheriting scoring or other checks."""
    sources = (pack_specs(config, knee=True) if config.request_source == "request_pack"
               else custom or short_fixtures(config))
    specs = []
    for spec in sources:
        request = RequestSpec(
            fixture_id=f"knee:{spec.fixture_id}", scenario="knee", check_ids=["knee"],
            messages=spec.messages, input_chars=spec.input_chars, options=spec.options,
            max_tokens=spec.max_tokens or config.max_output_tokens, stream=config.stream and spec.stream,
            request_timeout_seconds=spec.request_timeout_seconds or config.request_timeout_seconds,
            deadline_source="run", workload={"request_source": spec.workload.get("request_source", "builtin")},
        )
        request._fixture_request_timeout_seconds = spec._fixture_request_timeout_seconds
        specs.append(request)
    return specs


def window_size(config, level, width, *, previous=0):
    # Every window contains the same mix, with enough work for repeated refills.
    minimum = max(config.limits.min_samples, 4 * level)
    if previous:
        # Four times the sample halves the nominal sampling error. Allow
        # several hundred samples even at low concurrency, then stop growing.
        limit = window_limit(level)
        minimum = min(limit, max(20 * level, 4 * previous))
        if minimum <= previous:
            return None
    count = (minimum + width - 1) // width * width
    # With k equal-time service slots, the last batch wastes (-count % k)
    # slots. Keep count / (count + waste) >= 95% for every possible k.
    # At 19 * (level - 1) requests even the worst remainder fits.
    while any(19 * (-count % k) > count for k in range(level, 1, -1)):
        count += width
    return count


def window_orders(specs):
    # Keep the mix fixed, but change which requests drain last.
    return specs, reversed(specs)


def _relative_error(records):
    """Sampling heuristic for the mean lifetime with a fixed mix of fixtures."""
    samples = defaultdict(list)
    for record in records:
        if record.completed_ms is None:
            return None
        samples[record.fixture_id].append(record.completed_ms - record.dispatch_ms)
    total = sum(map(sum, samples.values()))
    if not total or any(len(group) < 2 for group in samples.values()):
        return None
    return sqrt(sum(len(group) * variance(group) for group in samples.values())) / total


def _window(records):
    sent = [r for r in records if r.sent is not False and r.dispatch_ms is not None]
    start = min((r.dispatch_ms for r in sent), default=0)
    end = max((r.completed_ms for r in sent if r.completed_ms is not None), default=start)
    occupancy = concurrency_series(sent, start, end)
    seconds = (end - start) / 1000
    counts = count_outcomes(records)
    return {"relative_error": _relative_error(sent),
            "sent": len(sent), "completed": counts["ok"], "errors": counts["errors"],
            "seconds": seconds, "throughput_rps": counts["ok"] / seconds if seconds > 0 else None,
            "peak_concurrency": occupancy["peak"], "average_concurrency": occupancy["average"]}


def _measurement(run, target, level, count, records):
    windows = [_window(batch) for i in (1, 2)
               if (batch := [r for r in records if r.workload["window"] == i])]
    seconds = sum(w["seconds"] for w in windows)
    completed = sum(w["completed"] for w in windows)
    area = sum((w["average_concurrency"] or 0) * w["seconds"] for w in windows)
    point = {
        "concurrency": level, "windows": windows, "seconds": seconds,
        "sent": sum(w["sent"] for w in windows), "completed": completed,
        "errors": sum(w["errors"] for w in windows),
        "peak_concurrency": max((w["peak_concurrency"] or 0 for w in windows), default=0),
        "average_concurrency": area / seconds if seconds > 0 else None,
        "throughput_rps": completed / seconds if seconds > 0 else None,
        "p95_ms": percentile([r.elapsed_ms for r in records if request_outcome(r) == "ok"], .95),
        "complete": len(windows) == 2 and all(w["completed"] == count for w in windows),
    }
    if completed != len(records):
        return point, "A request failed, timed out or did not produce a valid completion."
    if not point["complete"] or any(not w["throughput_rps"] for w in windows):
        return point, "Insufficient completed requests or measurable time."
    if any(w["peak_concurrency"] != level for w in windows):
        return point, "The client did not sustain the requested concurrency."
    if run_quality(run, records, target, ("latency_ms",))["status"] == "client_delayed":
        return point, "Client scheduling delays affected the measurement."
    return point, ""


async def _measure(run, target, client, specs, level, points, count):
    name = target.name
    history = [p for p in points if p["concurrency"] == level]
    run.knee_progress[name] = {
        "target": name, "concurrency": level, "measurements": len(points),
        "throughput_rps": points[-1]["throughput_rps"] if points else None,
        "throughput_concurrency": points[-1]["concurrency"] if points else None,
    }
    offset = len(run.records)
    problem = "No requests were dispatched."
    try:
        for window, order in enumerate(window_orders(specs), start=1):
            batch = [s.model_copy(update={"workload": {
                **s.workload, "concurrency": level, "window": window, "repeat": bool(history), "attempt": len(history) + 1,
            }}) for s in order]
            remaining = run.remaining(name)
            planned = count if remaining is None else min(count, remaining)
            rows = await run.group(target, client, batch, "knee", planned, level, ["knee"])
            if len(rows) != count or any(request_outcome(r) != "ok" for r in rows):
                break
            if window == 1 and not run.allowed(name):
                break
    finally:
        # The engine retains terminal records even when cancellation
        # interrupts group() before it can return its list.
        records = [r for r in run.records[offset:] if r.target == name and r.scenario == "knee"]
        if records:
            point, problem = _measurement(run, name, level, count, records)
            if history:
                history[-1]["superseded"] = True
            points.append(point)
            run.knee_progress[name] = {**run.knee_progress[name], "measurements": len(points),
                                       "throughput_concurrency": level,
                                       "throughput_rps": point["throughput_rps"]}
            run.emit("knee_measured", name, "knee")
    return problem


async def execute(run, target, client):
    config, name = run.config, target.name
    specs = requests(config, run.load_custom_specs)
    points = []
    metrics = run.knee_results[name] = {"points": points, "knee": None}
    latest = {}
    # Per-target caps partition the ceiling. When targets outnumber slots,
    # queue their single-worker runs to respect the aggregate default.
    async with run.knee_slots:
        try:
            level, estimate, reason = 1, None, ""
            provisional = None
            confirmed_at_limit = set()
            while run.allowed(name):
                previous = latest[level]["windows"][0]["sent"] if level in latest else 0
                count = window_size(config, level, len(specs), previous=previous)
                if count is None and estimate is not None and level not in confirmed_at_limit:
                    # A bounded confirmation can refresh an old point at the
                    # size ceiling. Never repeat a failed qualification this way.
                    confirmed_at_limit.add(level)
                    count = previous
                if count is None:
                    metrics["stop_reason"] = f"Reached the window size limit at concurrency {level}. {reason}"
                    break
                problem = await _measure(run, target, client, specs, level, points, count)
                if run.stop_reason(name):
                    break
                if problem:
                    if run.allowed(name):
                        metrics["stop_reason"] = problem
                    break
                # A longer measurement above the knee can displace the final
                # pair. Only strict growth there can renew capped confirmations.
                if provisional is not None and level > provisional and 0 < previous < count:
                    confirmed_at_limit.clear()
                latest[level] = points[-1]
                level, estimate, reason = next_measurement(latest, points, config.knee_cap)
                if estimate is not None:
                    # A refreshed rate against an older peak can move the
                    # crossing even if neither steady state supports the move.
                    if provisional is not None and estimate != provisional:
                        metrics["stop_reason"] = (
                            f"The estimated knee changed from {provisional} to {estimate} during confirmation."
                        )
                        break
                    provisional = estimate
                    level = confirmation_level(points, estimate)
                    if level is not None:
                        reason = "Could not confirm the knee and its lower neighbour in consecutive measurements."
                if level is None:
                    metrics.update(knee=estimate, stop_reason=reason)
                    break
        finally:
            run.knee_progress.pop(name, None)
            if "stop_reason" not in metrics:
                run.unfinished[name].add("knee")
                # A target can consume its share before the suite exhausts
                # its budget. Preserve that cause across later target stops.
                if not run.halt_reason(name) and run.remaining(name) == 0:
                    metrics.update(stop_reason=states.STOP_REQUEST_BUDGET, reason_code="budget_limited")


def result(run, target):
    name, config = target.name, run.config
    metrics = run.knee_results.get(name, {"points": [], "knee": None}).copy()
    points, estimate = metrics["points"], metrics["knee"]
    reason = None
    if metrics.get("reason_code") == "budget_limited":
        reason = rc.reason("budget_limited")
    elif "stop_reason" not in metrics:
        reason = run.refusal_reason(name)
        metrics["stop_reason"] = (run.endpoint_health[name]["abort_reason"] or run.reason
                                  or (states.STOP_REQUEST_BUDGET if run.remaining(name) == 0
                                      else "Measurement interrupted."))
    levels = [p["concurrency"] for p in points if p["sent"]]
    metrics.update(cap=config.knee_cap, max_requests=config.max_requests,
                   max_duration_seconds=config.max_duration_seconds,
                   tested_range=[min(levels), max(levels)] if levels else [])
    if estimate is not None:
        point = next(p for p in points if p["concurrency"] == estimate and not p.get("superseded"))
        summary = (f"Estimated knee at {estimate} concurrent requests with "
                   f"{point['throughput_rps']:.3g} completions/s and {point['p95_ms']:.3g} ms p95 latency.")
    else:
        reason = reason or rc.reason("knee_not_established")
        metrics["reason_code"] = reason.code
        summary = "No knee established. " + metrics["stop_reason"].rstrip(".") + "."
    return CheckResult(
        id="knee", title=CHECK_NAMES["knee"], target=name, required=True,
        status="pass" if estimate is not None else "inconclusive",
        summary=summary, metrics=metrics, reasons=[reason] if reason else [],
        evidence_ids=[r.id for r in run.records if r.target == name and r.scenario == "knee"],
    )
