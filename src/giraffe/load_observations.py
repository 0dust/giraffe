"""Explain one saved Load point using its request ledger and observation window."""

from copy import deepcopy
import math

from .models import Limits, RunReport
from .request_outcome import count_outcomes, dispatched_count, request_outcome
from .states import OUTCOME_COUNTING_VERSION
from .stats import distribution, percentile
from .timing import configured_metrics, qualify, threshold


WINDOW_TOLERANCE_MS = 1e-3
_RATE_NAMES = ("completed_requests_per_second", "aggregate_output_tokens_per_second",
               "correct_work_per_second")
_TIMING_LIMITS = {
    "max_first_answer_ms": "first_output_ms",
    "max_completion_ms": "latency_ms",
    "max_stream_pause_ms": "stream_gap_ms",
    "min_generation_tokens_per_second": "min_output_tokens_per_second",
}


def _object(value):
    return value if isinstance(value, dict) else {}


def _objects(value):
    return [_object(item) for item in value] if isinstance(value, list) else []


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return value
    return None


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _fraction(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def _distribution(values):
    result = distribution(_number(value) for value in values)
    result["count"] = result.pop("n")
    result["p50"] = result.pop("median")
    return result


def _members_match(ids, rows):
    if not isinstance(ids, list) or not all(isinstance(id_, str) for id_ in ids):
        return False
    row_ids = {row.id for row in rows}
    return len(ids) == len(rows) == len(row_ids) and set(ids) == row_ids


def arrival_clocks_consistent(row):
    """Reconcile the arrival and transport clocks when dispatch lag was recorded."""
    lag = row.dispatch_lag_ms
    if lag is not None and _number(lag) is None:
        return False
    for arrival, transport in ((row.arrival_elapsed_ms, row.elapsed_ms),
                               (row.arrival_first_output_ms, row.first_output_ms)):
        if arrival is None:
            continue
        if _number(arrival) is None:
            return False
        if lag is not None and transport is not None and not math.isclose(
                arrival, lag + transport, rel_tol=0, abs_tol=WINDOW_TOLERANCE_MS):
            return False
    return (row.arrival_first_output_ms is None or row.arrival_elapsed_ms is None
            or row.arrival_first_output_ms <= row.arrival_elapsed_ms + WINDOW_TOLERANCE_MS)


def _arrival_consistent(row, duration_ms):
    # Arrival clocks include dispatch delay and start at the scheduled offset.
    offset = row.scheduled_offset_ms
    if (offset is not None and _number(offset) is None) or not arrival_clocks_consistent(row):
        return False
    return all(arrival is None or (offset or 0) + arrival <= duration_ms + WINDOW_TOLERANCE_MS
               for arrival in (row.arrival_elapsed_ms, row.arrival_first_output_ms))


def _timestamps_consistent(start, end, sending, observation, rows, *, arrival):
    # The writer stores run-relative timestamps in ms and durations in seconds.
    tolerance_ms = WINDOW_TOLERANCE_MS
    if start is None and end is not None:
        start = end - sending * 1000
        if start < -tolerance_ms:
            return False
    if start is not None and end is not None:
        if not math.isclose(end - start, sending * 1000, rel_tol=0, abs_tol=tolerance_ms):
            return False

    duration_ms = observation * 1000
    for row in rows or ():
        if arrival and not _arrival_consistent(row, duration_ms):
            return False
        if start is not None and row.completed_ms is not None:
            if not start - tolerance_ms <= row.completed_ms <= start + duration_ms + tolerance_ms:
                return False
        # The transport clock starts at or after dispatch. Use its duration
        # only as a lower bound, without inferring a completion timestamp.
        dispatch = _number(row.dispatch_ms)
        offset = max(0, dispatch - start) if dispatch is not None and start is not None else 0
        elapsed = _number(row.elapsed_ms)
        if elapsed is not None and offset + elapsed > duration_ms + tolerance_ms:
            return False
    return True


def _window_bounds(point, rows):
    sending = _number(point.get("delivered_window_seconds"))
    observation = _number(point.get("observation_seconds"))
    recorded_drain = _number(point.get("drain_seconds"))
    start = _number(point.get("sending_start_ms"))
    end = _number(point.get("sending_end_ms"))
    drain = None
    if sending is not None and observation is not None and observation > 0 and observation >= sending:
        drain = observation - sending
    consistent = (
        drain is not None
        and (point.get("drain_seconds") is None
             or recorded_drain is not None and math.isclose(
                 drain, recorded_drain, rel_tol=0, abs_tol=WINDOW_TOLERANCE_MS / 1000))
        and (point.get("sending_start_ms") is None or start is not None)
        and (point.get("sending_end_ms") is None or end is not None)
        and _timestamps_consistent(start, end, sending, observation, rows, arrival=point.get("pattern") != "concurrent")
    )
    return {
        "sending_start_ms": start,
        "sending_seconds": sending,
        "drain_seconds": drain,
        "recorded_drain_seconds": recorded_drain,
        "observation_seconds": observation,
        "sending_end_ms": end,
        "consistent": consistent,
    }


def load_stage_window_consistent(stage, rows, point, *, arrival):
    """Reconcile a closed scheduler interval with its records and any saved point."""
    if stage["duration_s"] <= 0 or not _timestamps_consistent(
        stage["start_ms"], stage["sending_end_ms"], stage["sending_s"],
        stage["duration_s"], rows, arrival=arrival
    ):
        return False
    if point is None:
        return True
    bounds = _window_bounds(point, None)
    return bounds["consistent"] and all(
        bounds[key] is None or math.isclose(bounds[key] * scale, stage[stage_key] * scale,
                                            rel_tol=0, abs_tol=WINDOW_TOLERANCE_MS)
        for key, stage_key, scale in (
            ("sending_start_ms", "start_ms", 1),
            ("sending_end_ms", "sending_end_ms", 1),
            ("sending_seconds", "sending_s", 1000),
            ("observation_seconds", "duration_s", 1000),
            ("recorded_drain_seconds", "drain_s", 1000),
        )
    )


def _window(point, rows):
    bounds = _window_bounds(point, rows)
    # All terminal requests take time, but only completed transports count toward throughput.
    completed = [row for row in rows if row.status == "completed"] if rows is not None else None
    finish = _completed_after(completed, bounds["sending_end_ms"]) if bounds["consistent"] else None
    during_sending = len(completed) - finish if finish is not None else None
    return dict(bounds, completed_during_drain=finish, completed_during_sending=during_sending,
                sending_completed_requests_per_second=_fraction(during_sending, bounds["sending_seconds"]))


def _completed_after(rows, end):
    if rows is None or end is None:
        return None
    times = [_number(row.completed_ms) for row in rows]
    return sum(time > end for time in times) if all(time is not None for time in times) else None


def _delivery(point, counts, rows):
    fields = ("not_run", "cut_short", "schedule_overflow", "local_drops", "late_arrivals",
              "not_sent", "cancelled", "not_dispatched", "load_qualified", "client_mean_inflight",
              "client_peak_inflight", "server_evidenced_concurrency", "delivery_cause", "window_reason",
              "concurrency_reason")
    result = {field: point.get(field) for field in fields}
    sent, scheduled = counts["sent"], counts["scheduled"]
    result.update(state="delivered", reason=None, sent_fraction=_fraction(sent, scheduled))
    if point.get("not_run") or point.get("cut_short"):
        result.update(state="incomplete", reason=point.get("window_reason") or "Load point did not finish.")
    elif (any(point.get(name) for name in ("schedule_overflow", "not_sent", "cancelled", "not_dispatched"))
          or any(row.status == "cancelled" or row.not_dispatched for row in rows)
          or point.get("reason_code") == "load_not_delivered"
          or (point.get("pattern") == "concurrent" and point.get("load_qualified") is False)
          or sent == 0 or (sent is not None and sent != counts["recorded"])
          or (sent is not None and scheduled is not None and sent != scheduled)):
        result.update(state="incomplete", reason="The requested traffic was not fully delivered.")
    elif sent is None or (point.get("pattern") == "concurrent" and point.get("load_qualified") is not True
                          or point.get("pattern") != "concurrent" and scheduled is None):
        result.update(state="unknown", reason="Actual delivery could not be established.")
    return result


def _unavailable_goodput(reason):
    return {"state": "unavailable", "value": None, "reason": reason, "timely_correct": None}


def _limits(criteria):
    values = {}
    for name, field in _TIMING_LIMITS.items():
        value = criteria.get(name)
        if value is not None:
            if not _number(value):
                return None
            values[field] = value
    return Limits(**values)


def _timely_correct(rows, limits, *, arrival):
    # Reuse the same per-response rules as Load's live assessment. Saved
    # aggregate counters alone cannot detect when raw timing was lost.
    from .runner import _missing_timing, _timing_violations
    from .traffic import _timing

    if limits is None:
        return None
    valid = [row for row in rows if request_outcome(row) == "ok"]
    if _missing_timing(valid, limits):
        return None
    arrived_on_time = []
    for row in valid:
        first = row.arrival_first_output_ms if arrival else row.first_output_ms
        elapsed = row.arrival_elapsed_ms if arrival else row.elapsed_ms
        if (limits.first_output_ms is not None and _number(first) is None
                or limits.latency_ms is not None and not _number(elapsed)
                or limits.stream_gap_ms is not None and row.stream_gap_applicable
                and _number(row.max_stream_gap_ms) is None
                or limits.min_output_tokens_per_second is not None and row.output_tokens != 1
                and _number(row.generation_tokens_per_second) is None):
            return None
        if arrival:
            violated, missing = _timing(row, limits)
            if missing:
                return None
            if not violated and row.score is True:
                arrived_on_time.append(row.id)
    if arrival:
        return len(arrived_on_time)

    violations = set(_timing_violations(valid, limits))
    return sum(row.score is True and row.id not in violations and not _missing_timing([row], limits)
               for row in valid)


def _assessed_metrics(group):
    quality = _object(group.get("timing_quality"))
    affected = _object(quality.get("affected_metrics"))
    if quality.get("status") == "qualified":
        return affected
    # A delayed assessment only clears other clocks if it identifies the affected one.
    if quality.get("status") == "client_delayed" and any(isinstance(ids, list) and ids for ids in affected.values()):
        return affected
    return {}


def _metric_status(rows, saved_timing, metrics, groups):
    health, delay_limit, max_lag = saved_timing
    if health is not None or max_lag is not None:
        result = qualify(rows, health, delay_limit, metrics, legacy_max_lag_ms=max_lag or 0)
        if result["scope"] == "request_intervals" or max_lag is not None:
            return {metric: "client_delayed" if ids else "qualified"
                    for metric, ids in result["affected_metrics"].items()}

    # The live assessor only checks configured clocks. An empty assessment
    # can be qualified without establishing anything about these metrics.
    assessments = [_assessed_metrics(group) for group in groups]
    status = {}
    for metric in metrics:
        affected = [assessment.get(metric) for assessment in assessments]
        if any(isinstance(ids, list) and ids for ids in affected):
            status[metric] = "client_delayed"
        elif affected and all(ids == [] for ids in affected):
            status[metric] = "qualified"
        else:
            status[metric] = "unknown"
    return status


def _required_timing_qualified(rows, saved_timing, limits, group):
    if limits is None:
        return False
    # Use the same records and configured clocks as the live Load assessor.
    timing_rows = [row for row in rows if request_outcome(row) in {"ok", "timeout", "failed"}]
    status = _metric_status(timing_rows, saved_timing, configured_metrics(limits), [group])
    return all(value == "qualified" for value in status.values())


def _goodput(groups, counts, recomputed, limits, seconds, timing_qualified):
    if limits is None or not (limits.first_output_ms or limits.latency_ms):
        return _unavailable_goodput("No first-answer or completion limit is established.")
    if not counts["scored"]:
        return _unavailable_goodput("No valid scored answers are established.")
    if not seconds:
        return _unavailable_goodput("A consistent, positive observation duration is required.")
    if not timing_qualified or any(
        _object(group.get("timing_quality")).get("status") != "qualified"
        or group.get("missing_timing") != [] or group.get("unattributed_timing_violations")
        for group in groups
    ):
        return _unavailable_goodput("Complete and qualified required timing is unavailable.")
    if any(value is None for value in recomputed):
        return _unavailable_goodput("Required timing observations are missing from retained request records.")
    numerators = [_count(group.get("correct_work_meeting_limits")) for group in groups]
    if numerators != recomputed:
        return _unavailable_goodput("The saved timely correct counts do not match the retained request records.")
    count = sum(recomputed)
    partial = counts["scored"] < counts["valid"]
    return {
        "state": "scored_subset" if partial else "measured",
        "value": count / seconds,
        "reason": "Only the scored subset of valid answers contributes." if partial else None,
        "timely_correct": count,
    }


def _cohort(rows, *, arrival, groups, saved_timing, complete, scheduled, seconds, sending_end):
    """Derive counts from scoped request records under the current Load definitions."""
    completed = [row for row in rows if row.status == "completed"]
    valid = [row for row in rows if request_outcome(row) == "ok"]
    scored = sum(row.score is not None for row in valid)
    correct = sum(row.score is True for row in valid)
    sent_known = sum(row.sent is not None for row in rows)
    sent = sum(row.sent is True for row in rows) if complete and sent_known == len(rows) else None
    counts = {"scheduled": scheduled, "recorded": len(rows), "sent": sent}
    counts.update(dispatched=dispatched_count(rows), completed=len(completed), valid=len(valid),
                  scored=scored, correct=correct, unscored=len(valid) - scored)
    output = _distribution(row.output_tokens for row in completed)
    total_output = sum(row.output_tokens for row in completed) if output["count"] == len(completed) else None
    first = [_number(row.arrival_first_output_ms if arrival else row.first_output_ms) for row in valid]
    elapsed = [_number(row.arrival_elapsed_ms if arrival else row.elapsed_ms) for row in valid]
    first_known = sum(value is not None for value in first)
    elapsed_known = sum(bool(value) for value in elapsed)
    generation = _distribution(row.generation_tokens_per_second for row in valid)
    metrics = {"first_answer": "first_output_ms", "completion": "latency_ms",
               "generation": "generation_tokens_per_second"}
    status = _metric_status(valid, saved_timing, tuple(metrics.values()), groups)
    qualified = {field: status[metric] == "qualified" for field, metric in metrics.items()}
    timing = {
        "clock": "planned arrival (includes dispatch delay)" if arrival else "dispatch",
        "quality": "qualified" if all(qualified.values()) else "unqualified_or_unknown",
        "qualified": qualified,
        "generation_status": status["generation_tokens_per_second"],
        "raw_percentiles": {},
    }
    for field, values, known in (("first_answer", first, first_known), ("completion", elapsed, elapsed_known)):
        for label, q in (("p50", .5), ("p95", .95)):
            name = f"{field}_{label}_ms"
            raw_value = percentile(values, q)
            timing["raw_percentiles"][name] = raw_value
            timing[name] = raw_value if complete and qualified[field] and known == len(valid) else None
    coverage = {
        "request_records_complete": complete,
        "sent_known": sent_known,
        "score_fraction": _fraction(scored, len(valid)) if complete else None,
        "correct_fraction": _fraction(correct, scored) if complete else None,
        "output_tokens_known": output["count"],
        "first_answer_known": first_known,
        "completion_known": elapsed_known,
        "generation_known": generation["count"],
        "generation_timing_qualified": complete and qualified["generation"],
    }
    rates = {
        "completed_requests_per_second": _fraction(len(completed), seconds) if complete else None,
        "aggregate_output_tokens_per_second": (
            _fraction(total_output, seconds) if complete and completed else None
        ),
    }
    finish = _completed_after(completed if complete else None, _number(sending_end))
    return {"counts": counts, "coverage": coverage, "rates": rates, "timing": timing, "generation": generation,
            "lengths": {"output_tokens": output, "total_output_tokens": total_output if complete else None,
                        "input_tokens": _distribution(row.input_tokens for row in rows)},
            "outcomes": count_outcomes(rows), "completed_during_drain": finish}


def _criteria(report, metrics):
    config = _object(report.manifest.get("config"))
    effective = _object(report.manifest.get("effective_checks"))
    for settings in (metrics.get("effective_settings"), effective.get("load"), config.get("load_test")):
        criteria = _object(settings).get("pass_criteria")
        if isinstance(criteria, dict):
            return criteria
    return {}


def _recorded_rates(groups):
    recorded = {}
    for name in _RATE_NAMES:
        values = [_number(group.get(name)) for group in groups]
        recorded[name] = sum(values) if values and all(value is not None for value in values) else None
    return recorded


def observe_load(report: RunReport, *, target: str, point_id: str) -> dict:
    """Reconcile one point. Incomplete or unsupported evidence remains visible with reasons.

    Raises ValueError when the selected target and point do not identify a unique saved Load result.
    """
    matches = [(check.metrics, point) for check in report.checks
               if check.id == "load" and check.target == target
               for point in _objects(check.metrics.get("points")) if point.get("id") == point_id]
    if len(matches) != 1:
        description = "was not found" if not matches else "is ambiguous"
        raise ValueError(f"Load point {point_id!r} for target {target!r} {description}.")
    metrics, point = matches[0]
    groups = _objects(point.get("groups"))
    target_rows = [row for row in report.requests if row.target == target]
    rows = [row for row in target_rows if (row.load_point or {}).get("point_id") == point_id]
    saved_timing = (report.observations.get("client_timing_health"), threshold(target_rows),
                    _number(report.observations.get("generator_max_lag_ms")))
    pattern = point.get("pattern")
    issues = []
    supported = pattern in ("concurrent", "constant", "poisson", "bursts") and point.get("type") != "interference"
    if not supported:
        issues.append("This Load point does not have a supported single measurement window.")
    if report.abort_reason or report.observations.get("interrupted"):
        issues.append("The saved run was interrupted.")
    if report.manifest.get("outcome_counting_version") != OUTCOME_COUNTING_VERSION:
        issues.append("The saved report uses an unsupported request outcome definition.")
        supported = False
    shapes = [group.get("shape") for group in groups]
    shapes_known = bool(shapes) and all(isinstance(shape, str) for shape in shapes)
    rows_by_shape = {shape: [] for shape in shapes} if shapes_known else {}
    for row in rows:
        shape = (row.load_point or {}).get("shape")
        if isinstance(shape, str) and shape in rows_by_shape:
            rows_by_shape[shape].append(row)
    complete = (shapes_known and len(rows_by_shape) == len(groups) and _members_match(point.get("request_ids"), rows)
                and sum(map(len, rows_by_shape.values())) == len(rows)
                and all(_members_match(group.get("request_ids"), rows_by_shape[group["shape"]])
                        for group in groups))
    if not complete:
        issues.append("Saved Load point and group membership does not match the available request records.")
    window = _window(point, rows if complete and supported else None)
    if not window["consistent"]:
        issues.append("A consistent, positive Load observation window is unavailable.")
    seconds = window["observation_seconds"] if supported and window["consistent"] else None
    arrival = pattern != "concurrent"
    scheduled = _count(point.get("scheduled"))
    cohort = _cohort(rows, arrival=arrival, groups=groups, saved_timing=saved_timing,
                     complete=complete and supported, scheduled=scheduled, seconds=seconds,
                     sending_end=point.get("sending_end_ms"))
    delivery = _delivery(point, cohort["counts"], rows)
    if delivery["state"] != "delivered":
        issues.append(delivery["reason"])

    criteria = _criteria(report, metrics)
    limits = _limits(criteria)
    group_results = []
    timely_correct = []
    required_timing = []
    for group in groups:
        shape = group.get("shape")
        group_rows = rows_by_shape.get(shape, []) if isinstance(shape, str) else []
        item = _cohort(group_rows, arrival=arrival, groups=[group], saved_timing=saved_timing,
                       complete=complete and supported, scheduled=_count(group.get("scheduled")),
                       seconds=seconds, sending_end=point.get("sending_end_ms"))
        item.update(shape=shape, status=group.get("status"), reason=group.get("reason"),
                    reason_code=group.get("reason_code"), recorded_rates=_recorded_rates([group]),
                    timing_quality=group.get("timing_quality"), missing_timing=group.get("missing_timing"))
        group_results.append(item)
        timely_correct.append(_timely_correct(group_rows, limits, arrival=arrival) if complete and supported else None)
        required_timing.append(_required_timing_qualified(group_rows, saved_timing, limits, group))

    group_counts_agree = []
    for group, item in zip(groups, group_results, strict=True):
        mismatches = [field for field in ("dispatched", "completed", "valid", "scored", "correct")
                      if group.get(field) is not None and _count(group[field]) != item["counts"][field]]
        group_counts_agree.append(not mismatches)
        if mismatches:
            issues.append(f"Saved counts for {item['shape']} disagree with the request records: {', '.join(mismatches)}.")
    point_count_agrees = (point.get("dispatched") is None
                          or _count(point["dispatched"]) == cohort["counts"]["dispatched"])
    if not point_count_agrees:
        issues.append("The saved point's dispatch count disagrees with its request records.")

    goodput_rates_agree = True
    for group, item, agrees, timely, timing_qualified in zip(
        groups, group_results, group_counts_agree, timely_correct, required_timing, strict=True
    ):
        item["goodput"] = _goodput([group], item["counts"], [timely], limits,
                                   seconds if complete and agrees else None, timing_qualified)
        item["rates"]["correct_work_per_second"] = item["goodput"]["value"]
        for name, derived in item["rates"].items():
            recorded = item["recorded_rates"][name]
            if derived is None or recorded is None or math.isclose(derived, recorded, abs_tol=1e-9):
                continue
            explanation = f"The saved {name.replace('_', ' ')} for {item['shape']} disagrees with its count and window."
            issues.append(explanation)
            if name == "correct_work_per_second":
                goodput_rates_agree = False
                item["goodput"] = _unavailable_goodput(explanation)
                item["rates"][name] = None

    goodput = _goodput(groups, cohort["counts"], timely_correct, limits,
                       seconds if complete and point_count_agrees and all(group_counts_agree) else None,
                       all(required_timing))
    if not goodput_rates_agree:
        goodput = _unavailable_goodput("The saved subgroup goodput does not reconcile with its count and window.")
    cohort["rates"]["correct_work_per_second"] = goodput["value"]
    cohort.pop("completed_during_drain")
    return deepcopy({
        **cohort, "target": target, "point_id": point_id, "run_id": report.run_id,
        **{field: point.get(field) for field in ("status", "reason", "reason_code")},
        "condition": {field: point.get(field) for field in ("type", "workload", "pattern", "level", "rate", "bursts")},
        "window": window, "delivery": delivery, "goodput": goodput, "groups": group_results, "issues": issues,
        "criteria": criteria,
        "recorded_counts": {field: point.get(field) for field in ("scheduled", "dispatched", "valid", "not_sent")},
        "recorded_rates": _recorded_rates(groups),
    })
