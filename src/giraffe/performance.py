"""Version 1 of the shared performance report contract.

All durations originate at the request's monotonic timing start, except occupancy
(dispatch to completion), and explicitly arrival-relative metrics. Percentiles
use linear interpolation at (n - 1) * p. Concurrency ties close before opening;
zero-duration lifetimes occupy no time. Full windows include startup and drain.
Each headline belongs to ONE target/cohort/window; controls, warmups, calibration
and different workload shapes and roles remain selectable, never silently pooled.
Schedule levels/rates of one workload are windows of its common full cohort. Raw series
retain all observations, including failures. Rendering/decimation belongs to UI.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re

from . import states
from .availability import LIMITS, action_commands, window_action, window_check_ids
from .display_format import quantity
from .load_observations import WINDOW_TOLERANCE_MS, load_stage_window_consistent
from .request_outcome import request_outcome
from .stats import PERCENTILES, distribution as sample_distribution, percentile as percentile
from .traffic import load_rate_text

# Bump whenever a derived metric definition, an explanation or a name it quotes changes: stored summaries of another
# version are recomputed.
PERFORMANCE_SCHEMA = 17
SPEC_DECODE_ROWS = (
    ("spec_decode_drafts", "Speculative decoding drafts", "drafts"),
    ("spec_decode_draft_tokens", "Proposed speculative tokens", "tokens"),
    ("spec_decode_accepted_tokens", "Accepted speculative tokens", "tokens"),
    ("spec_decode_proposal_length", "Proposed tokens per speculative draft", "tokens/draft"),
    ("spec_decode_acceptance_ratio", "Speculative decoding acceptance rate", "fraction"),
    ("spec_decode_sglang_acceptance_length", "SGLang reported acceptance length", "tokens/forward"),
    ("spec_decode_sglang_acceptance_ratio", "SGLang reported acceptance rate", "fraction"),
)

KPI_IDS = ("request_throughput", "output_throughput", "response_latency", "first_useful_output",
           "tpot", "generation_pace", "client_ttft", "itl", "first_reasoning", "server_ttft")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def metric(value=None, *, label, unit, source, target, window, state=None, reason=None,
           action=None, cause=None, detail=None, sample_count=0, eligible_count=0, **details):
    """One envelope for scalar, structured and distribution-valued metrics."""
    if isinstance(value, float) and not math.isfinite(value):
        value = None
    state = state or ("measured" if value is not None else "not_measured")
    if value is None and state in {"measured", "estimated"}:
        state = "insufficient_evidence"
    states.check_metric_state(state, value)
    return dict(value=value, label=label, unit=unit, source=source, state=state,
                reason=reason, action=action, cause=cause, detail=detail,
                sample_count=sample_count, eligible_count=eligible_count,
                counts={"sample": sample_count, "eligible": eligible_count,
                        "missing": max(0, eligible_count - sample_count)},
                window=window, target=target, **details)


def distribution(values, **kwargs):
    result = sample_distribution(values)
    return metric(result if result["n"] else None, sample_count=result["n"],
                  percentile_convention=PERCENTILES, **kwargs)


def concurrency_series(records, start_ms, end_ms):
    """Clipped lifetimes; includes requests in flight at the window boundary."""
    events = []
    occupancy_ms = 0.0
    known = 0
    for record in records:
        if record.dispatch_ms is None:
            continue
        finish = record.completed_ms if record.completed_ms is not None else end_ms
        left, right = max(start_ms, record.dispatch_ms), min(end_ms, finish)
        if right <= left:
            continue
        known += 1
        occupancy_ms += right - left
        events.extend(((left, 1), (right, -1)))
    events.sort(key=lambda e: (e[0], e[1]))  # completion before dispatch at a tie
    count = peak = 0
    points = [{"elapsed_s": 0.0, "in_flight": 0}]
    for when, delta in events:
        count += delta
        peak = max(peak, count)
        points.append({"elapsed_s": (when - start_ms) / 1000, "in_flight": count})
    points.append({"elapsed_s": max(0, end_ms - start_ms) / 1000, "in_flight": count})
    duration = end_ms - start_ms
    return {"points": points, "peak": peak if duration > 0 else None,
            "average": occupancy_ms / duration if duration > 0 else None,
            "sample_count": known,
            "tie_rule": "Completion before dispatch at equal timestamps; zero-duration lifetimes excluded."}


def completion_buckets(records, start_ms, end_ms):
    """Counts, not rates; half-open buckets except the final inclusive endpoint."""
    seconds = max(0, end_ms - start_ms) / 1000
    widths = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600)
    width = next((w for w in widths if seconds / w <= 20), max(3600, math.ceil(seconds / 20 / 3600) * 3600))
    buckets = []
    for i in range(math.ceil(seconds / width)):
        left, right = i * width, min(seconds, (i + 1) * width)
        buckets.append(dict(start_s=left, end_s=right, duration_s=right-left,
                            count=0, valid_completions=0, partial=right-left < width))
    for record in records:
        if record.completed_ms is None or not start_ms <= record.completed_ms <= end_ms or not buckets:
            continue
        index = min(len(buckets) - 1, int((record.completed_ms-start_ms) / 1000 / width))
        buckets[index]["count"] += 1
        buckets[index]["valid_completions"] += int(request_outcome(record) == "ok")
    return {"unit": "requests", "width_s": width, "buckets": buckets,
            "rule": "Aim for 10–20 buckets; choose first 1/2/5/10/15/30/60/120/300/600/900/1800/3600-second width giving at most 20 (whole hours thereafter).",
            "boundary_rule": "Half-open [start,end), final endpoint inclusive; every terminal request assigned once.",
            "final_partial_bucket": bool(buckets and buckets[-1]["partial"]),
            "partial_bucket_disclosure": "Final bucket uses its actual duration; counts are not requests/s."}


_PERFORMANCE_CHECKS = {"load", "knee", "sessions", "multi_user"}

# Stored explanations quote workload names and are not renamed here, so a rename also bumps PERFORMANCE_SCHEMA.
_FORMER_CHECK_NAMES = {
    "access": ("Endpoint access",), "serving": ("Invalid responses",),
    "first_output": ("Time to first answer",), "generation": ("Generation speed",),
    "context": ("Long-context recall",), "cancellation": ("Cancellation & limits",),
    "prefix": ("Prefix cache",), "sessions": ("Multi-turn sessions",), "tools": ("Tool calling",),
}


def _display_performance_names(value, report):
    """Refresh generated names in a display payload without changing saved data."""
    from .conditions import condition_for
    from .models import CHECK_NAMES

    from .pack_results import SERIAL_PASS

    repeat_labels = {check.target: pack.get("repeat_label") for check in report.checks
                     if check.id == "correctness" and isinstance(pack := check.metrics.get("request_pack"), dict)}
    for target in value.get("targets", []):
        renamed = {}
        for cohort in target.get("cohorts", []):
            check, label, scenarios = cohort.get("check"), cohort.get("label"), cohort.get("scenarios")
            if check not in CHECK_NAMES or not isinstance(label, str) or not isinstance(scenarios, list) or not scenarios:
                continue
            current = CHECK_NAMES[check]
            names = (current, *_FORMER_CHECK_NAMES.get(check, ()))
            display = label
            if scenarios == ["pack_control"] and label in ("Quiet baseline", f"{current} · Quiet baseline"):
                display = label.removesuffix("Quiet baseline") + SERIAL_PASS
            elif scenarios == ["pack_loaded"] and label in ("Your questions under load", f"{current} · Your questions under load"):
                display = label.removesuffix("Your questions under load") + (repeat_labels.get(target.get("target")) or "Repeat requests")
            elif all(scenario == check for scenario in scenarios):
                default = condition_for(check, {})["label"]
                if label in (*names, default, *(name + " · " + default for name in names)):
                    display = current + (" · Recovery check" if check == "recovery" else "")
            elif check == "json" and all(isinstance(scenario, str) and re.fullmatch(r"json_c\d+", scenario) for scenario in scenarios):
                if label in (*names, "Structured JSON"):
                    display = current
            elif check == "sessions" and all(isinstance(scenario, str) and re.fullmatch(r"session_.+", scenario) for scenario in scenarios):
                for name in names:
                    if label.startswith(name + " · "):
                        display = current + label[len(name):]
                        break
            if display != label:
                cohort["label"] = display
                renamed[cohort["id"]] = label, display
        windows = [*target.get("windows", []), *(summary.get("window", {}) for summary in target.get("summaries", {}).values())]
        for window in windows:
            old, new = renamed.get(window.get("cohort_id"), (None, None))
            if old is None or window.get("workload_label") != old:
                continue
            window["workload_label"] = new
            selection = window.get("selection_label")
            scope = "full run" if window.get("kind") == "full" else f"Stage {window.get('label')}"
            count = window.get("request_count")
            if not isinstance(selection, str) or not isinstance(count, int) or window.get("kind") not in {"full", "stage"}:
                continue
            generated = (re.escape(old + " · " + scope + " (")
                         + r"(?:-?[\d,]+(?:\.\d+)?–-?[\d,]+(?:\.\d+)? s|timing not measured)"
                         + re.escape(f", {count:,} requests)"))
            if re.fullmatch(generated, selection):
                window["selection_label"] = new + selection[len(old):]
    return value


def _cohort(record):
    """Comparable workload identity; schedule level/rate is a window, not a cohort.

    Explicit source, shape, phase and role remain part of identity. Actual token
    counts vary within a workload and are not its requested shape.
    """
    from .conditions import condition_for

    if "knee" in record.check_ids:
        # All adaptive levels form one curve for this target and request mix.
        return "knee"
    if "multi_user" in record.check_ids and record.workload.get("window_id"):
        return str(record.workload["window_id"])
    point = record.load_point or {}
    identity = str(point.get("point_id") or record.condition_id
                   or condition_for(record.scenario, record.workload)["id"])
    if _preparation(record):
        return identity
    if point or _PERFORMANCE_CHECKS.intersection(record.check_ids):
        identity = re.sub(r"_stage_\d+$", "", identity)
        identity = re.sub(r"_c\d+(?=\.|$)", "", identity)
        identity = re.sub(r"_r[0-9.e+-]+(?=\.|$)", "", identity)
        # Concurrent, fixed-rate, Poisson and burst delivery alter the schedule,
        # not the workload. Strip only the executor's known suffix grammar.
        if identity.startswith("load_"):
            identity = re.sub(r"_(?:concurrent|constant|poisson|bursts)(?:_bursts)?(?:_only)?$", "", identity)
        parts = [identity]
        parts.extend(f"{key}={point[key]}" for key in ("type", "workload", "shape", "phase", "role")
                     if point.get(key) is not None and not (key == "role" and point[key] == "request"))
        parts.append("check=" + ",".join(sorted(record.check_ids)))
        parts.extend(f"{key}={record.workload[key]}" for key in ("request_source", "input_shape", "output_shape", "role", "phase")
                     if record.workload.get(key) is not None)
        return ":".join(parts)
    return identity


def _cohort_label(group, observation):
    from .conditions import condition_for
    from .models import CHECK_NAMES

    first = group[0]
    point = first.load_point or {}
    check = next((name for name in first.check_ids if name in _PERFORMANCE_CHECKS), first.check_ids[0] if first.check_ids else "serving")
    check_label = CHECK_NAMES.get(check, check.replace("_", " ").capitalize())
    if check == "knee":
        return check, check_label
    if check == "multi_user" and first.workload.get("role"):
        return check, condition_for(first.scenario, first.workload)["label"]
    if point:
        shape = point.get("shape") or point.get("workload")
        name = {
            "mixed": "Mixed workload", "interference": "Interference workload", "input": "Large-input stress", "output": "Large-output stress"
        }.get(shape, check_label)
        # The compact arrow label matches the request-shape selector.
        if shape and re.fullmatch(r"(short|medium|long)_(short|medium|long)", shape):
            name = " → ".join(part.title() for part in shape.split("_"))
        label = f"{check_label} · {name}" if name != check_label else check_label
        source = {"custom_fixtures": "Custom questions", "request_pack": "Request pack"}.get(first.workload.get("request_source"))
        if source:
            label += " · " + source
        role = (point.get("phase") or first.workload.get("phase") or first.workload.get("role")
                or (point.get("role") if point.get("role") != "request" else None))
        if role:
            label += " · " + str(role).replace("_", " ").capitalize()
        return check, label
    saved = next((row.get("condition", {}).get("label") for row in observation.get("conditions", [])
                  if row.get("condition", {}).get("id") == first.condition_id), None)
    label = saved or condition_for(first.scenario, first.workload)["label"]
    label = re.sub(r"(?: · | at )\d+(?: concurrent requests?| at once| per second).*?$", "", label)
    if re.fullmatch(r"synthetic_stage_\d+", first.scenario):
        label = saved.split(" · ")[0] if saved else "Comparable request workload"
    return check, f"{check_label} · {label}" if check in _PERFORMANCE_CHECKS and label != check_label else label


def _identities(records):
    return {str(value) for row in records for value in
            (row.scenario, row.condition_id, (row.load_point or {}).get("point_id")) if value}


def _rates_match(left, right):
    """Older load IDs could collide. Use the unrounded rate when both sides kept it."""
    return left is None or right is None or left == right


def _stage_population(group, sending):
    """Requests the scheduler admitted to one stage, dispatched or not.

    Transport dispatch follows local preparation, so a request the stage admitted
    while sending can reach transport at or after its sending end. Every producer
    names its stage id in the request identity (load concurrency scenario/point,
    load arrival point, multi-user window, scale-down condition). Only load
    arrivals have one configured rate per point. A multi-user stage can span
    multiple activation rates.
    """
    rate = sending.get("intended_rate_rps") if sending.get("check_id") == "load" else None
    return [r for r in group if str(sending["stage_id"]) in _identities([r])
            and _rates_match(rate, (r.load_point or {}).get("rate"))]


def _cohort_schedule(group, observation):
    """Only this workload's sending stages and their recorded drain intervals.

    A row belongs to the cohort only when a cohort record names its stage id
    (a drain: its base id). Zero-length rows remain: a named stage whose sending
    interval is zero is still a stage. Live open rows end at the last observed
    completion; until one exists after their start they are not yet visible.
    """
    own_ids = _identities(group)
    checks = {name for row in group for name in row.check_ids}
    indices = []
    observed_end = _observed_interval(group)[1]
    for index, stage in enumerate(observation.get("schedule_transitions", [])):
        left = stage.get("start_ms")
        right = stage.get("end_ms") if stage.get("end_ms") is not None else observed_end
        if not _number(left) or not _number(right) or right < left:
            continue
        identifier = str(stage.get("stage_id", ""))
        named = identifier.removesuffix(".drain") if stage.get("kind") == "drain" else identifier
        if (not stage.get("check_id") or stage["check_id"] in checks) and named in own_ids:
            indices.append(index)
    return indices


def _cohort_stages(group, indices, stages, observed_end):
    """The one stage model every consumer reads.

    A stage is the work its scheduler admitted while sending, followed through
    its own drain. Consecutive sending rows sharing one stage id (multi-user
    activation steps) are one stage and share one ``<stage_id>.drain``, paired
    when it starts within tolerance of the last sending end. Load uses the
    observation window tolerance. Other producers can compute activation and
    drain timestamps separately, so keep their 1 ms tolerance.
    """
    result = []
    position = 0
    while position < len(indices):
        first = stages[indices[position]]
        rows, position = [indices[position]], position + 1
        if first.get("kind") == "drain":
            continue
        while (position < len(indices) and stages[indices[position]].get("kind") != "drain"
               and stages[indices[position]].get("stage_id") == first["stage_id"]):
            rows.append(indices[position])
            position += 1
        sending_rows = list(rows)
        last = stages[rows[-1]]
        following = stages[indices[position]] if position < len(indices) else {}
        tolerance_ms = WINDOW_TOLERANCE_MS if first.get("check_id") == "load" else 1
        drain = (following if following.get("kind") == "drain" and following.get("stage_id") == str(first["stage_id"]) + ".drain"
                 and (last.get("end_ms") is None or following.get("start_ms") is None
                      or abs(following["start_ms"] - last["end_ms"]) <= tolerance_ms)
                 else None)
        if drain is not None:
            rows.append(indices[position])
            position += 1
        left = first["start_ms"]
        right = last.get("end_ms") if last.get("end_ms") is not None else observed_end
        if right is None:
            continue
        # Owned requests count even when every one reached transport after sending ended.
        population = _stage_population(group, first)
        if not population:
            continue
        finish = (drain["end_ms"] if drain is not None and drain.get("end_ms") is not None else
                  max([right, *(row.completed_ms for row in population if row.completed_ms is not None)]))
        steps = ([_stage_label(stages[index]) for index in sending_rows if not _idle(stages[index])]
                 or [_stage_label(stages[index]) for index in sending_rows])
        result.append(dict(rows=rows, sending_rows=sending_rows, stage_id=first["stage_id"], left=left, right=right,
                           drain=drain, finish=finish, population=population,
                           label=" → ".join(dict.fromkeys(steps)), steps=steps))
    return result


def _idle(row):
    """A sending step whose intended arrival rate is 0: nobody was due to send.

    Labels, offered rates and chart copies omit it; ``schedule_indices`` keep it,
    so the stage still starts at its first row and its sending seconds include it.
    """
    return row.get("kind") != "drain" and row.get("intended_rate_rps") == 0


def _step_labelled(rows):
    """Schedule-interval copies; a step of a multi-step stage carries its own label.

    Activation steps share the producer's role label, so the chart view would
    otherwise list two identical entries for one stage.
    """
    out = [dict(row) for row in rows]
    position = 0
    while position < len(out):
        end = position + 1
        if out[position].get("kind") != "drain":
            while (end < len(out) and out[end].get("kind") != "drain"
                   and out[end].get("stage_id") == out[position].get("stage_id")):
                end += 1
            if end - position > 1:
                for row in out[position:end]:
                    row["label"] = _stage_label(row)
        position = end
    return out


def _stage_label(stage):
    if stage.get("intended_concurrency") is not None:
        return f"C{stage['intended_concurrency']:g}"
    if (rate := stage.get("intended_rate_rps")) is not None:
        label = load_rate_text(rate) if stage.get("check_id") == "load" else f"{rate:g}"
        return f"{label} requests/s"
    return str(stage.get("pattern") or "Recorded stage").replace("_", " ").capitalize()


def _window_labels(window, full_start):
    left, right = window["start_ms"], window["end_ms"]
    bounds = (f"{(left-full_start)/1000:,.2f}–{(right-full_start)/1000:,.2f} s" if left is not None and right is not None and full_start is not None
              else "timing not measured")
    population = f"{window['request_count']:,} requests"
    scope = "full run" if window["kind"] == "full" else f"Stage {window['label']}"
    window["selection_label"] = f"{window['workload_label']} · {scope} ({bounds}, {population})"
    window["description"] = " · ".join(filter(None, (window["label"],
        "includes first-request startup" if window["includes_startup"] else None,
        (f"{window['sending_s']:,.2f} s sending + {window['drain_s']:,.2f} s drain" if window["kind"] == "stage"
         else f"{window['duration_s']:,.2f} s" if window["duration_s"] is not None else "timing not measured"),
        population, window.get("stages_description"))))


def _preparation(record):
    return (record.scenario in {"warm", "initial", "readiness", "connection", "recovery_prime"}
            or "calibration" in record.scenario or not record.check_ids
            or record.workload.get("phase") == "warmup")  # Multi-user warm-up; its scenario name varies.


def _observed_interval(records):
    starts = [r.dispatch_ms for r in records if r.dispatch_ms is not None]
    ends = [r.completed_ms for r in records if r.completed_ms is not None]
    # No wall-clock or elapsed-time substitution for absent monotonic lifetimes.
    return (min(starts), max(ends)) if starts and ends else (None, None)


def _request_series(records, observation):
    restore = observation.get("lmcache_restore")
    linked = restore.get("requests") if isinstance(restore, dict) else None
    partial = restore.get("partial_requests") if isinstance(restore, dict) else None
    unavailable = restore.get("unavailable") if isinstance(restore, dict) else None
    rows = []
    for number, record in enumerate(records, 1):
        modern = getattr(record, "timing_schema", 0) >= 1
        generation_pace = record.generation_tokens_per_second
        stream_duration = (record.last_output_ms - record.first_output_ms
                           if record.stream and record.first_output_ms is not None and record.last_output_ms is not None
                           and record.last_output_ms >= record.first_output_ms else None)
        finish_relative = (record.completed_ms - record.timing_start_ms
                           if record.completed_ms is not None and record.timing_start_ms is not None else record.elapsed_ms)
        tail = (finish_relative - record.last_output_ms
                if record.last_output_ms is not None and finish_relative >= record.last_output_ms else None)
        before = (record.timing_start_ms + record.first_output_ms - record.dispatch_ms
                  if record.first_output_ms is not None and record.timing_start_ms is not None and record.dispatch_ms is not None else None)
        rows.append(dict(number=number, request_id=record.id, cohort_id=_cohort(record),
            status=record.status, valid=record.valid, dispatch_ms=record.dispatch_ms,
            completed_ms=record.completed_ms, timing_start_ms=record.timing_start_ms,
            values={"response_latency_ms": record.elapsed_ms if record.elapsed_ms > 0 else None,
                    "first_useful_output_ms": record.first_output_ms,
                    "before_first_useful_output_ms": before,
                    "answer_streaming_ms": stream_duration, "completion_tail_ms": tail,
                    "client_ttft_ms": getattr(record, "first_token_ms", None) if modern else None,
                    "first_reasoning_ms": record.first_reasoning_ms,
                    "input_tokens": record.input_tokens, "answer_tokens": record.output_tokens,
                    "completion_tokens": record.completion_tokens,
                    "cached_prompt_tokens": record.cached_prompt_tokens,
                    "reasoning_tokens": record.reasoning_tokens,
                    "tpot_estimate_ms": 1000 / generation_pace if generation_pace else None,
                    "tpot_direct_ms": getattr(record, "tpot_direct_ms", None) if modern else None}))
        if isinstance(linked, dict):
            rows[-1]["lmcache_restore"] = linked.get(record.id)
            if restore.get("reason"):
                rows[-1]["lmcache_error"] = restore["reason"]
            if restore.get("skipped_lines"):
                rows[-1]["lmcache_skipped_lines"] = restore["skipped_lines"]
            if isinstance(partial, dict) and record.id in partial:
                rows[-1]["lmcache_partial"] = partial[record.id]
            if isinstance(unavailable, dict) and record.id in unavailable:
                rows[-1]["lmcache_unavailable"] = unavailable[record.id]
    return rows


def _final_load_stage(window, population, points, schedule, owned):
    if not owned:
        return False, None
    first = schedule[owned[0]]
    stage_id = window["stage_id"]
    if first.get("check_id") != "load" or not any(
        (row.load_point or {}).get("point_id") == stage_id for row in population
    ):
        return False, None  # Interference phases have separate intervals within one Load point.
    last_index = owned[-1]
    paired = schedule[last_index].get("kind") == "drain"
    drain_index = last_index if paired else last_index + 1
    drain = schedule[drain_index] if drain_index < len(schedule) else {}
    closed_drain = drain.get("stage_id") == f"{stage_id}.drain" and drain.get("end_ms") is not None
    point = next((point for point in points if point.get("id") == stage_id), None)
    point_finalized = point is not None and not point.get("not_run") and point.get("observation_seconds") is not None
    if not closed_drain and not point_finalized:
        return False, None  # Live stages can appear while still sending or draining.
    if (not paired or not closed_drain or not load_stage_window_consistent(
        window, population, point, arrival=first.get("kind") == "arrival_rate"
    )):
        return True, "The recorded Load observation window is inconsistent with its schedule or request timings."
    return True, None


def _window_summary(report, target, window, records, series, observation, *, measured_in=None, values_only=False):
    from .runner import _ordinary_rate_limit_scope, _stats
    from .timing import qualify, threshold

    wid = window["id"]
    start, end = window["start_ms"], window["end_ms"]
    duration = (end-start) / 1000 if start is not None and end is not None and end > start else None
    stage = window["kind"] == "stage"
    schedule = observation.get("schedule_transitions", [])
    owned = [index for index in window.get("schedule_indices", []) if index < len(schedule)]
    # A stage is the work its scheduler admitted while sending, followed through
    # its own drain, so rates divide that work by sending + drain seconds.
    if stage:
        first = next((schedule[i] for i in owned if schedule[i]["stage_id"] == window["stage_id"]), None)
        population = _stage_population(records, first) if first else []
        finished = [r for r in population if r.completed_ms is not None]
    else:
        population = records
        finished = [r for r in records if r.completed_ms is not None and start is not None and end is not None and start <= r.completed_ms <= end]
    by_id = {check.id: check.metrics for check in report.checks if check.target == target}
    load_points = by_id.get("load", observation.get("load_test", {})).get("points", [])
    point_rates = _load_point_rates(population, load_points)
    points = [p for p in load_points if _matches_load_point(p, point_rates)]
    final_load, window_issue = _final_load_stage(window, population, points, schedule, owned) if stage else (False, None)
    unavailable_rates = {
        "request_throughput", "input_throughput", "output_throughput", "completion_throughput", "total_throughput",
        "output_per_in_flight", "total_per_in_flight", "dispatch_rate", "goodput", "highest_acceptable_rate",
        "baseline_capacity",
    } if window_issue else ()
    good = [r for r in population if request_outcome(r) == "ok"]
    # A finalized Load point has a complete scheduler interval and a known
    # population even when an individual completion timestamp is absent.
    rate_good = good if final_load and not window_issue else [r for r in finished if request_outcome(r) == "ok"]
    missing_completion = final_load and any(r.dispatch_ms is not None and r.completed_ms is None for r in population)
    occupancy_reason = {
        "state": "insufficient_evidence", "cause": "data_missing",
        "reason": "Some dispatched requests lack a completion timestamp for calculating in-flight time.",
        "action": "Rerun the Load test to record complete request lifetimes.",
    } if missing_completion else {}
    n = len(population)
    base = dict(target=target, window=wid, eligible_count=n)
    metrics, distributions = {}, {}

    def put(key, value=None, label=None, unit="", source="Request records", samples=None, eligible=None, **extra):
        if key in unavailable_rates:
            value = None
            extra.update(state="insufficient_evidence", cause="data_missing", reason=window_issue,
                         action="Rerun the Load test to record a consistent observation window.")
        row = metric(value, label=label or key.replace('_', ' ').capitalize(), unit=unit,
                     source=source, **{**base, "eligible_count": n if eligible is None else eligible,
                     "sample_count": n if samples is None and value is not None else (samples or 0)}, **extra)
        row["id"] = key
        metrics[key] = row
        return row

    def dist(key, values, label, unit="ms", source="Client receipt timestamps; request timing origin", state=None, reason=None, action=None):
        row = distribution(values, label=label, unit=unit, source=source, state=state,
                           reason=reason, action=action, **base)
        row["id"] = key
        distributions[key] = row
        headline = row["value"]["median"] if row["value"] else None
        put(key, headline, label, unit, source, samples=row["sample_count"], state=row["state"],
            reason=row["reason"], action=row["action"], distribution=key,
            p95=row["value"]["p95"] if row["value"] else None)
        return row

    ids = {r.id for r in population}
    selected_series = [row for row in series if row["request_id"] in ids]
    valid_ids = {r.id for r in good}
    valid_series = [row for row in selected_series if row["request_id"] in valid_ids]
    for key, field, label in (
        ("response_latency", "response_latency_ms", "Response latency"),
        ("first_useful_output", "first_useful_output_ms", "First useful output"),
        ("answer_streaming", "answer_streaming_ms", "Answer streaming duration"),
        ("completion_tail", "completion_tail_ms", "Completion time (tail)"),
        ("client_ttft", "client_ttft_ms", "TTFT (client-measured)"),
        ("first_reasoning", "first_reasoning_ms", "First reasoning latency")):
        # Receipt timing remains observable on partial responses and designed stops.
        observed_series = selected_series if key in {"client_ttft", "first_reasoning", "first_useful_output"} else valid_series
        row = dist(key, [row["values"][field] for row in observed_series], label)
    modern = [r for r in good if getattr(r, "timing_schema", 0) >= 1]
    event_records = [r for r in population if getattr(r, "timing_schema", 0) >= 1]
    gaps = [gap for r in event_records for gap in (getattr(r, "read_gaps_ms", None) or [])]
    reasoning_gaps = [gap for r in event_records for gap in (getattr(r, "reasoning_read_gaps_ms", None) or [])]
    dist("answer_read_gap", gaps, "Answer read gaps", source="Gaps between answer network reads with visible text, on every reply; not token ITL")
    dist("reasoning_read_gap", reasoning_gaps, "Reasoning read gaps", source="Gaps between separate reasoning network reads; not token ITL")
    maximum_gaps = gaps + [r.max_stream_gap_ms for r in good if r.max_stream_gap_ms is not None]
    put("longest_stream_pause", max(maximum_gaps, default=None), "Longest stream pause", "ms",
        "Maximum gap between answer network reads; not token ITL", samples=len(maximum_gaps))
    # Generation pace requires cumulative usage at both answer-read boundaries.
    # Direct/token-event metrics additionally require the newer timing schema.
    generation_rates = [r.generation_tokens_per_second for r in good]
    estimates = [1000 / rate if rate else None for rate in generation_rates]
    direct = [r.tpot_direct_ms for r in modern]
    dist("tpot_estimate", estimates, "TPOT estimate", "ms/token", "1000 / generation_tokens_per_second", state="estimated")
    dist("tpot_direct", direct, "Direct TPOT", "ms/token", "(last answer receipt − first answer receipt) / (answer tokens − tokens in the first answer read); token counts proven by streamed logprobs and usage")
    selected_tpot = metrics["tpot_direct"] if metrics["tpot_direct"]["value"] is not None else metrics["tpot_estimate"]
    metrics["tpot"] = {**selected_tpot, "id": "tpot", "label": "Time per output token (TPOT)"}
    dist("generation_pace", generation_rates, "Generation pace (per request)", "tok/s",
         "Client-observed pace from server token counts (cumulative usage or streamed logprobs) at first/last answer reads", state="estimated")
    itl = [gap for r in modern for gap in (r.itl_ms or [])]
    evidence_states = Counter(r.workload.get("token_evidence", {}).get("logprobs", "not_recorded") for r in good)
    dist("itl", itl, "Inter-token latency (ITL)", "ms", "Gaps between answer arrivals (network reads, including whitespace-only reads) with token counts proven by streamed logprobs and usage; tokens that arrive together form one arrival")
    metrics["itl"]["capability_evidence"] = dict(evidence_states)
    for key, prop in (("answer_read_gap", "read_gaps_ms"), ("reasoning_read_gap", "reasoning_read_gaps_ms"), ("itl", "itl_ms")):
        eligible_records = modern if key == "itl" else event_records
        eligible_count = len(good) if key == "itl" else n
        covered = sum(bool(getattr(r, prop, None)) for r in eligible_records)
        for row in (metrics[key], distributions[key]):
            row["request_coverage"] = {"sample": covered, "eligible": eligible_count, "missing": eligible_count-covered}
            row["sample_unit"] = "gaps"
    metrics["itl"]["sample_unit"] = distributions["itl"]["sample_unit"] = "arrival gaps"
    if metrics["itl"]["value"] is not None:
        arrivals = [tokens for r in modern for _, tokens in (r.answer_arrivals or [])]
        multi, mean = sum(tokens > 1 for tokens in arrivals), sum(arrivals) / len(arrivals)
        metrics["itl"]["grouping"] = {"arrivals": len(arrivals), "multi_token_arrivals": multi, "tokens_per_arrival_mean": mean}
        if multi:
            metrics["itl"]["detail"] = (f"Tokens arrived together: about {mean:.1f} tokens per arrival ({multi}/{len(arrivals)} "
                                        "arrivals held more than one token). ITL is the gap between arrivals.")
    outcome_records = [
        r for r in population
        if not (r.http_status == 429 and not r.intentional and not r.load_point and r.traffic_rate_rps is None
                and "load" not in r.check_ids and _ordinary_rate_limit_scope(r.scenario))
    ]
    stats = _stats(outcome_records)
    put("attempted", n, "Requests started", "requests")
    for key, label in (("completed", "Valid completions"),
                       ("failed", "Failed / invalid"), ("timed_out", "Timeouts"),
                       ("cancelled", "Cancelled"), ("reasoning_budget_exhausted", "Reasoning budget exhausted"),
                       ("intentional_stop", "Deliberately stopped"),
                       ("not_dispatched", "Not sent (local preparation failed)")):
        put(key, stats[key], label, "requests")
    put("rate_limited", n - len(outcome_records), "Rate-limited ordinary requests", "requests",
        "HTTP 429 responses during ordinary traffic")
    put("error_rate", stats["error_rate"], "Error rate", "ratio",
        "Invalid + failed + timeout outcomes / evaluated outcomes (ok + errors), excluding ordinary HTTP 429s",
        samples=stats["evaluated"], eligible=stats["evaluated"])
    scored = [r for r in population if r.score is not None]
    put("scored", len(scored), "Scored", "requests")
    put("unscored", n-len(scored), "Unscored", "requests")
    put("correctness", sum(r.score is True for r in scored)/len(scored) if scored else None,
        "Answer correctness", "ratio", "Correct / scored; unscored answers are not correct", samples=len(scored))
    # These describe response evidence/termination shape, including designed stops, rather than server errors.
    for key, label, predicate in (
        ("partial_failed", "Partial failed responses", lambda r: r.status != states.REQUEST_COMPLETED and (r.first_output_ms is not None or r.first_reasoning_ms is not None)),
        ("length_capped", "Length-capped replies", lambda r: r.finish_reason == "length"),
        ("normal_finish", "Normally stopped replies", lambda r: r.finish_reason == "stop")):
        put(key, sum(map(predicate, population)), label, "requests")
    # Legacy reports have no warning evidence, so surface recorded warnings only.
    warned = sum(bool(r.response_warnings) for r in population)
    if warned:
        put("response_warnings", warned, "Requests with response warnings", "requests",
            "Replies ending in repeated text or excessive whitespace, counted once per request")
    for key, label, check in (("structured_correctness", "Structured-output correctness", "json"), ("tool_correctness", "Tool-call correctness", "tools")):
        values = [r for r in scored if check in r.check_ids]
        put(key, sum(r.score is True for r in values)/len(values) if values else None,
            label, "ratio", "Existing request scoring", samples=len(values),
            state="measured" if values else "not_applicable", reason=None if values else "No scored requests for this check in the selected scope.")
    judgements = [r.load_point.get("response_criteria") for r in population if r.load_point and r.load_point.get("response_criteria")]
    put("latency_attainment", judgements or None, "Latency-limit attainment", "responses",
        "Existing per-response load criteria; no new acceptance decision", samples=len(judgements))
    def rate_source(what, full):
        return (f"{what} of requests this stage admitted / sending + drain seconds; the drain tail runs with fewer "
                "requests in flight, as in the Load table. The Load table counts every completed response, including "
                "invalid ones, and needs every token count known; this counts valid completions and totals the known subset."
                if stage else full)
    put("request_throughput", len(rate_good)/duration if duration else None,
        "Completed request throughput", "req/s", rate_source("Valid completions", "Valid completions with observed completion timestamps in window / window seconds"),
        samples=len(finished) + sum(r.completed_ms is None for r in rate_good),
        partial=window["kind"] == "full" and len(finished) < n)

    # Usage fields can overlap: completion includes reasoning, cached is part of
    # input. Totals are known subsets if coverage is partial, never zero-filled.
    totals = {}
    for key, field, label in (("input", "input_tokens", "Prompt tokens received"), ("answer", "output_tokens", "Answer tokens"),
            ("completion", "completion_tokens", "Completion tokens"), ("cached", "cached_prompt_tokens", "Cached prompt tokens"),
            ("reasoning", "reasoning_tokens", "Reasoning tokens")):
        values = [getattr(r, field) for r in good if getattr(r, field) is not None]
        totals[key] = sum(values) if values else None
        put(key+"_tokens", totals[key], label, "tokens", "Endpoint-reported usage on valid completions; known subset when coverage is partial",
            samples=len(values), partial=len(values) < len(good), eligible=len(good))
        dist(key+"_length", values, label+" distribution", "tokens", "Endpoint-reported usage on valid completions")
        if key in {"input", "answer", "completion"}:
            rate_values = [getattr(r, field) for r in rate_good if getattr(r, field) is not None]
            put({"answer": "output", "input": "input", "completion": "completion"}[key]+"_throughput",
                sum(rate_values)/duration if rate_values and duration else None,
                {"answer": "Output token throughput (all requests)", "input": "Input throughput", "completion": "Completion throughput"}[key],
                "tok/s", rate_source("Known usage on valid completions", "Known valid-completion usage with observed completion timestamps / matching window seconds; partial totals disclosed"), samples=len(rate_values), partial=len(rate_values) < len(good))
    paired = [r.input_tokens + r.completion_tokens for r in good if r.input_tokens is not None and r.completion_tokens is not None]
    total = sum(paired) if paired else None
    put("total_tokens", total, "Total input + completion", "tokens", "Input + completion once; cached subset and answer tokens not added again", samples=len(paired), partial=len(paired) < len(good))
    rate_pairs = [r.input_tokens+r.completion_tokens for r in rate_good if r.input_tokens is not None and r.completion_tokens is not None]
    put("total_throughput", sum(rate_pairs)/duration if rate_pairs and duration else None, "Total throughput (input + completion)", "tok/s",
        rate_source("Input + completion usage on valid completions", "Input + completion usage on matching observed completions / window seconds"), samples=len(rate_pairs), partial=len(rate_pairs) < len(good))
    cache_pairs = [r for r in good if r.cached_prompt_tokens is not None and r.input_tokens is not None and 0 <= r.cached_prompt_tokens <= r.input_tokens]
    cache_den = sum(r.input_tokens for r in cache_pairs)
    put("cached_share", sum(r.cached_prompt_tokens for r in cache_pairs)/cache_den if cache_den else None,
        "Cached input share", "ratio", "Cached / input from matching usage population; not a server hit rate or latency saving", samples=len(cache_pairs))
    put("missing_usage", {key: sum(getattr(r, field) is None for r in population) for key, field in
        (("input", "input_tokens"), ("answer", "output_tokens"), ("completion", "completion_tokens"), ("reasoning", "reasoning_tokens"), ("cached", "cached_prompt_tokens"))},
        "Missing usage", "requests", "Unknown token counts are not zero")
    identical = bool(good) and all(r.completion_tokens is not None and r.output_tokens == r.completion_tokens
                                    and r.reasoning_tokens == 0 for r in good)
    metrics["completion_throughput"]["semantically_identical_to_answer"] = identical
    dist("output_rate", [r.output_tokens*1000/r.elapsed_ms for r in good if r.output_tokens is not None and r.elapsed_ms > 0],
         "Output rate per request", "tok/s", "Answer tokens / whole request latency; distinct from streaming generation pace")
    empty = dict(points=[], peak=None, average=None, sample_count=0)
    has_occupancy_bounds = not missing_completion and start is not None and end is not None
    # A missing completion in another stage cannot establish carry-in.
    occupancy_records = [r for r in records if r.completed_ms is not None] if final_load and has_occupancy_bounds else records
    occupancy = concurrency_series(occupancy_records, start, end) if has_occupancy_bounds else empty
    # The workload-wide chart covers the whole stage window (its drain tail
    # included). A stage's peak and average are measured while it was sending,
    # over this workload's requests, as the Load table's in-flight. Per-in-flight
    # ratios divide this stage's throughput by its own occupancy over sending +
    # drain, the same window as that throughput.
    sending_occupancy = (concurrency_series(occupancy_records, start, window["sending_end_ms"])
                         if has_occupancy_bounds else empty) if stage else occupancy
    own_occupancy = (concurrency_series(population, start, end)
                     if has_occupancy_bounds else empty) if stage else occupancy
    for key, label in (("peak", "Peak concurrency"), ("average", "Average concurrency")):
        put(key+"_concurrency", sending_occupancy[key], label, "requests",
            "Recorded request lifetimes for this workload while this stage was sending; time weighted average"
            if stage else "Request lifetimes clipped to window; time weighted average",
            samples=sending_occupancy["sample_count"], **occupancy_reason)
    config = report.manifest.get("config", {})
    ceiling = by_id.get("knee", {}).get("cap") if window["cohort_id"] == "knee" else config.get("concurrency")
    put("configured_ceiling", ceiling, "Configured ceiling", "requests", "Configuration; never used as intended concurrency")
    for prefix in ("output", "total"):
        rate = metrics[prefix+"_throughput"]["value"]
        ratio = rate/own_occupancy["average"] if rate is not None and own_occupancy["average"] else None
        put(prefix+"_per_in_flight", ratio, prefix.capitalize()+" throughput per in-flight request", "tok/s/request",
            "Stage token throughput / time-weighted average of this stage's own requests in flight over sending + drain; "
            "Average concurrency covers sending only, as in the Load table; not individual generation speed"
            if stage else "Window token throughput / time-weighted average concurrency; not individual generation speed",
            samples=own_occupancy["sample_count"] if ratio is not None else 0, **occupancy_reason)
    health = report.observations.get("client_timing_health", {})
    quality = qualify(population, health, threshold(population), legacy_max_lag_ms=report.observations.get("generator_max_lag_ms", 0))
    put("timing_quality", quality, "Latency samples affected", "requests", "Existing overlapping client timing qualification")
    pauses = [{**w, "elapsed_s": (w["end_ms"]-start)/1000} for w in health.get("windows", [])
              if start is not None and w.get("end_ms", -1) >= start and w.get("start_ms", math.inf) <= end]
    put("max_event_loop_delay", max((w["lag_ms"] for w in pauses), default=None), "Maximum event-loop delay", "ms", "Client scheduling health; cause not established", samples=len(pauses),
        state="measured" if pauses else "not_observed", reason=None if pauses else "No delays above recording threshold in this window.")
    put("delayed_intervals", len(pauses) if health else None, "Delayed sampling intervals", "intervals", "Client scheduling health")
    dispatched = [r for r in population if r.dispatch_ms is not None] if stage else [r for r in records if start is not None and r.dispatch_ms is not None and start <= r.dispatch_ms <= end]
    sending = window["sending_s"] if stage else duration
    put("dispatch_rate", len(dispatched)/sending if sending else None, "Observed dispatch rate", "req/s",
        "Dispatched requests this stage admitted / sending seconds" if stage else "Dispatches within selected window / window seconds", samples=len(dispatched))
    for key, field, label in (("client_preparation", "client_preparation_ms", "Client preparation"), ("client_wait", "client_wait_ms", "Client wait"),
                             ("dispatch_delay", "dispatch_lag_ms", "Dispatch delay"), ("arrival_first_output", "arrival_first_output_ms", "Arrival-to-output latency"),
                             ("arrival_completion", "arrival_elapsed_ms", "Arrival-to-completion latency")):
        dist(key, [getattr(r, field) for r in population], label, source="Recorded client scheduler/request timestamps; not server queue time")
    # Copies only: persisted schedule rows are never relabelled.
    # Idle steps go before step labelling, so a stage left with one active step
    # keeps the producer label, as it would without the idle step.
    transitions = [row for row in _step_labelled([schedule[index] for index in owned if not _idle(schedule[index])])
                   if start is not None and row.get("start_ms", math.inf) < end
                   and (row.get("end_ms") if row.get("end_ms") is not None else end) > start]
    # Closed zero-width rows stay in schedule_indices (a drain still pairs) but
    # draw no chart band; open live rows still draw.
    intended = [{**row, "elapsed_s": (max(start, row["start_ms"])-start)/1000,
                 "end_elapsed_s": (min(end, row["end_ms"] if row.get("end_ms") is not None else end)-start)/1000}
                for row in transitions if row.get("end_ms") is None or row["end_ms"] > row["start_ms"]]
    put("sampled_concurrency", list(dict.fromkeys(row["intended_concurrency"] for row in transitions if row.get("intended_concurrency") is not None and row.get("kind") != "drain")) or None,
        "Sampled concurrency", "requests", "Recorded schedule transitions only")
    rates = list(dict.fromkeys(row["intended_rate_rps"] for row in transitions if row.get("intended_rate_rps") is not None and row.get("kind") != "drain"))
    with_bursts = any(row.get("pattern") == "steady_with_bursts" for row in transitions)
    put("offered_rate", rates or None, "Scheduled steady arrival rate" if with_bursts else "Offered / scheduled arrival rate",
        "req/s", "Burst offers are counted separately in the Multi-user results" if with_bursts else
        "Recorded arrival scheduler transitions; distinct from intended concurrency", state="measured" if rates else "not_applicable")
    _bind_existing(report, by_id, window, population, observation, points, put, window_issue=window_issue)
    source_sections = _server_rows(report, target, window, observation, put, metrics)
    _baseline_rows(report, target, window, population, point_rates, put)
    if values_only:
        return metrics
    sections = {
        "delivery": ("sampled_concurrency", "dispatch_rate", "max_event_loop_delay", "delayed_intervals", "timing_quality", "client_preparation", "client_wait", "offered_rate", "dispatch_delay", "arrival_first_output", "arrival_completion", "drops", "server_running", "server_queue"),
        "outcomes": ("attempted", "completed", "failed", "timed_out", "cancelled", "intentional_stop", "not_dispatched", "rate_limited", "error_rate", "reasoning_budget_exhausted", "partial_failed", "length_capped", "normal_finish",
                     *(("response_warnings",) if warned else ()),
                     "scored", "unscored", "correctness", "structured_correctness", "tool_correctness", "latency_attainment"),
        "token_accounting": ("input_tokens", "answer_tokens", "completion_tokens", "total_tokens", "cached_tokens", "cached_share", "reasoning_tokens", "missing_usage"),
        "throughput_capacity": ("input_throughput", "completion_throughput", "total_throughput", "output_rate", "output_per_in_flight", "total_per_in_flight", "goodput", "knee", "highest_acceptable_rate"),
        "conversations": ("turn_latency", "turn_generation", "conversation_completion", "user_fairness", "workload_occupancy", "decode_interference", "response_interference", "recovery_ratios", "cancel_followup"),
        "server": ("gpu_utilization", "gpu_memory", "gpu_temperature", "gpu_errors", "throttling", "server_running", "server_waiting", "kv_cache", "prefix_cache", "prefix_hit_rate", "preemptions", "server_retractions_per_second", "server_queue", "server_inference", "server_prompt_tokens_per_second", "server_tokens", "host_cpu", "host_ram", "websocket_rtt", "spec_decode_request")
                  + tuple(key for key, _, _ in SPEC_DECODE_ROWS)
                  + (("spec_decode_accepted_by_position",) if "spec_decode_accepted_by_position" in metrics else ())
                  + tuple(key for key in metrics if key.startswith("mtplx_latest_")),
        "baseline": ("baseline_throughput", "baseline_timing", "baseline_generation", "baseline_quality", "baseline_capacity"),
    }
    sections.update(source_sections)
    from .availability import WindowFacts, explain_window, timing_exclusion
    # Both measures require the same proven token arrivals. A retained reply
    # can lack the original stream, so count only exclusions recorded at receipt.
    timing_exclusions = Counter(reason for r in good
                                if (reason := timing_exclusion(r.missing_reasons.get("token_timing"))))
    for key in ("itl", "tpot_direct"):
        metrics[key]["exclusion_reasons"] = dict(timing_exclusions)
    facts = WindowFacts(report, window, population, good, rate_good, duration,
                        cohort=records, dispatched=dispatched, cache_den=cache_den,
                        occupancy_average=own_occupancy["average"], measured_in=measured_in)
    availability = explain_window(metrics, distributions, facts)
    for row in (*metrics.values(), *distributions.values()):
        states.check_metric_state(row["state"], row["value"])
    return {"availability": availability, "metrics": metrics, "kpis": list(KPI_IDS), "distributions": distributions,
            "sections": {name: [metrics[key] for key in keys] for name, keys in sections.items()},
            "request_row_indices": [row["number"] - 1 for row in selected_series],
            "window": window,
            "series_units": {"timing": "ms", "tokens": "tokens"},
            "series_definitions": {"response_latency_ms": "Client request timing start to completion.",
                "before_first_useful_output_ms": "Dispatch to first useful output; includes offset before client timing start. Missing origin remains unavailable.",
                "first_useful_output_ms": "Client request timing start to first useful answer/tool output.",
                "answer_streaming_ms": "First to last answer receipt; not continuous server generation timing.",
                "completion_tail_ms": "Last answer receipt to recorded request completion, with matching timing origin; client elapsed fallback when absolute origins absent.",
                "client_ttft_ms": "Client request timing start to first generated-content event. Distinct from first useful output."},
            "completion_buckets": completion_buckets(population, start, end) if start is not None and end is not None else None,
            "actual_concurrency": occupancy,
            "intended_concurrency": [row for row in intended if row.get("intended_concurrency") is not None],
            "intended_arrival_rate": [row for row in intended if row.get("intended_rate_rps") is not None],
            "schedule_intervals": intended,
            "intended_state": "measured" if any(row.get("intended_concurrency") is not None for row in intended) else "not_collected",
            "intended_reason": None if any(row.get("intended_concurrency") is not None for row in intended) else "No recorded intended-concurrency transitions; configured ceiling is not intended history.",
            "client_pauses": pauses, "client_pause_threshold_ms": health.get("delay_floor_ms"),
            "event_evidence": {"timing_schema": 1, "eligible_requests": n, "versioned_requests": len(event_records),
                "truncated_requests": sum(bool(getattr(r, "output_events_truncated", False) or getattr(r, "read_timestamps_truncated", False)) for r in event_records)},
            "timing_quality": quality}


def _load_point_rates(records, points):
    """Select this window's rates for both Load aggregates and capacity comparisons.

    Old Load summaries could count the same requests at two rounded rates.
    Neither point's aggregates then describe its own stage. Request-derived
    measurements remain available.
    """
    rates = defaultdict(set)
    for row in records:
        if row.load_point and row.load_point.get("point_id"):
            rates[row.load_point["point_id"]].add(row.load_point.get("rate"))
    counts = Counter(p.get("id") for p in points)
    seen = defaultdict(set)
    for point in points:
        key = point.get("id")
        if key in rates and counts[key] > 1:
            ids = point.get("request_ids") or []
            if not seen[key].isdisjoint(ids):
                rates.pop(key)
            seen[key].update(ids)
    return rates


def _matches_load_point(point, rates):
    return any(_rates_match(point.get("rate"), rate) for rate in rates.get(point.get("id"), ()))


def _bind_existing(report, by_id, window, records, observation, points, put, *, window_issue):
    """Expose existing qualification, never infer capacity from observed rates."""
    cohort = window["cohort_id"]
    user_summary = by_id.get("multi_user", {}).get("multi_user", observation.get("multi_user", {}).get("summary", {}))
    user_window = next((value for value in user_summary.get("windows", [])
                        if value.get("phase") == "measurement" and value.get("id") == cohort), {})
    if points:
        delivery = [{key: p.get(key) for key in ("id", "scheduled", "dispatched", "not_sent", "local_drops", "late_drops", "not_offered", "window_reason", "reason", "reason_code")}
                    for p in points]
    elif user_window.get("offer_accounting"):
        # One multi-user window is one stage id, so its stage is the whole window
        # and uses the window ledger, as a load stage uses its whole point ledger.
        delivery = [{"id": cohort, **user_window["offer_accounting"]}]
    else:
        delivery = None
    put("drops", delivery, "Local drops / late drops / not offered", "requests", "Existing scoped scheduler ledger; unsent work is not an endpoint error",
        samples=len(delivery or ()), state="measured" if delivery else "not_applicable")
    accepted = [p for p in points if p.get("status") == "pass"] if not window_issue else []
    rate_findings = [p.get("rate") for p in accepted if p.get("rate") is not None and p.get("pattern") in {"constant", "poisson"} and not p.get("bursts")]
    put("highest_acceptable_rate", max(rate_findings, default=None), "Highest acceptable arrival rate", "req/s",
        "Existing qualified acceptance at tested rates for this cohort; not maximum deployment capacity",
        samples=len(rate_findings), state="measured" if rate_findings else "insufficient_evidence",
        reason=None if rate_findings else "No accepted arrival-rate evidence for this cohort.")
    goodput = []
    missing_goodput = set()
    phase_goodput_issue = ("Load goodput covers the whole interference point. This stage contains only one phase."
                           if window["kind"] == "stage" and any(p.get("type") == "interference" for p in points) else None)
    shapes = {(row.load_point or {}).get("shape") for row in records} - {None}
    point_groups = [group for point in points for group in point.get("groups", [])
                    if not shapes or group.get("shape") in shapes]
    load_config = report.manifest.get("config", {}).get("load_test")
    criteria = load_config.get("pass_criteria") if isinstance(load_config, dict) else None
    for point in points:
        groups = [group for group in point.get("groups", []) if not shapes or group.get("shape") in shapes]
        seconds = None if window_issue or phase_goodput_issue else point.get("observation_seconds")
        limited = (any(criteria.get(key) is not None for key in ("max_first_answer_ms", "max_completion_ms"))
                   if criteria is not None else False)
        scored = any((_number(group.get("scored")) and group["scored"] > 0)
                     or (_number(group.get("correct_work_meeting_limits")) and group["correct_work_meeting_limits"] > 0)
                     for group in groups)
        if not limited:
            missing_goodput.add("No first-answer or completion latency limit is established.")
        if not scored:
            missing_goodput.add("Answers are unscored; answer correctness is unknown.")
        if seconds and groups and limited and scored and all(g.get("correct_work_meeting_limits") is not None and
                g.get("timing_quality", {}).get("status") == "qualified" for g in groups):
            goodput.append(sum(g["correct_work_meeting_limits"] for g in groups)/seconds)
        elif not missing_goodput:
            missing_goodput.add("Complete observation duration and qualified client timing are required.")
    coverage_groups = point_groups
    partial_scoring = any(group.get("unscored", 0) > 0 for group in coverage_groups)
    reason = (" ".join(sorted(missing_goodput)) if missing_goodput else
              "Separate load-point rates are not pooled." if len(goodput) > 1 else
              "No scored and timing-qualified load-point evidence in this scope.")
    available_goodput = len(goodput) == 1 and not missing_goodput
    request_coverage = None
    if coverage_groups and all(group.get("scored") is not None and group.get("valid") is not None for group in coverage_groups):
        scored_count = sum(group["scored"] for group in coverage_groups)
        valid_count = sum(group["valid"] for group in coverage_groups)
        request_coverage = {"sample": scored_count, "eligible": valid_count, "missing": valid_count-scored_count}
    coverage_note = (f"{len(goodput)} / {len(points)} eligible load points"
                     + (f" · {request_coverage['sample']} / {request_coverage['eligible']} scored valid requests"
                        if request_coverage is not None else ""))
    put("goodput", goodput[0] if available_goodput else None,
        "Scored-subset correct goodput" if partial_scoring and goodput else "Goodput", "req/s",
        "Valid, correct answers meeting configured latency limits per observation second; unscored answers are excluded",
        samples=len(goodput), eligible=len(points), sample_unit="load points", request_coverage=request_coverage,
        scored_subset=partial_scoring, display_note=coverage_note,
        state="measured" if available_goodput else "insufficient_evidence",
        reason=None if available_goodput else phase_goodput_issue or reason,
        cause="data_missing" if phase_goodput_issue else None,
        action=("Set a first-answer or completion latency limit and configure answer scoring to measure correct goodput; throughput and latency remain available."
                if not available_goodput and not phase_goodput_issue else None))
    discovery = None
    if cohort == "knee":
        discovery = next((check for check in report.checks
                          if check.id == "knee" and check.target == window["target"]), None)
    measurements = [p for p in discovery.metrics.get("points", []) if not p.get("superseded")] if discovery else []
    estimate = discovery.metrics.get("knee") if discovery and discovery.status == states.CHECK_PASS else None
    put("knee", estimate, "Throughput knee", "requests", "Knee discovery across the tested concurrency range",
        samples=sum(bool(row.get("complete")) for row in measurements), eligible=len(measurements),
        sample_unit="measurements", state="estimated" if estimate is not None else "insufficient_evidence",
        reason=discovery.metrics.get("stop_reason") if discovery and estimate is None else None)
    if point_groups:
        put("latency_attainment", [{k: g.get(k) for k in ("shape", "valid", "timing_violations", "unattributed_timing_violations", "missing_timing", "timing_quality", "status", "reason")} for g in point_groups],
            "Latency-limit attainment", "responses", "Existing scoped per-response criteria and client-timing qualification; no new acceptance decision", samples=len(point_groups))
    sessions = by_id.get("sessions", {}).get("conversation_performance", observation.get("session_performance", {})) if cohort.startswith("session_") else {}
    if not sessions and cohort.startswith("session_"):
        from .session_metrics import performance
        from .runner import _stats
        session_observation = observation.get("sessions", {})
        if isinstance(session_observation, dict):
            sessions = performance(session_observation, records, _stats)
    turns = sessions.get("turns", [])
    put("turn_latency", [{k: row.get(k) for k in ("task_type", "mode", "turn", "p50_ms", "p95_ms", "first_output_p50_ms", "first_output_p95_ms", "attempted")} for row in turns] or None,
        "Per-turn latency / first output", "ms", "Existing session performance; turn and task populations retained", samples=len(turns), state="measured" if turns else "not_applicable")
    put("turn_generation", [{k: row.get(k) for k in ("task_type", "mode", "turn", "generation_tokens_per_second_mean", "actual_input_tokens", "actual_output_tokens", "unmeasured_generation_requests")} for row in turns] or None,
        "Per-turn generation pace / token growth", "tok/s, tokens", "Existing session performance; streaming estimates", samples=len(turns), state="estimated" if turns else "not_applicable")
    planned = sessions.get("planned_conversations")
    put("conversation_completion", sessions.get("completed_conversations", 0)/planned if planned else None,
        "Conversation completion rate", "ratio", "Completed / planned conversations from session lifecycle", samples=sessions.get("started_conversations", 0), state="measured" if planned else "not_applicable")
    put("user_fairness", sessions.get("users") or None, "Per-user generation pace / fairness", "tok/s", "Existing per-user estimates and equal-user weighting; missing coverage retained",
        samples=sessions.get("users_with_measured_generation", 0), state="estimated" if sessions.get("users") else "not_applicable")
    if user_window:
        users = user_window.get("users", [])
        eligible = user_window.get("population", len(users))
        samples = sum(_number(user.get("output_tokens_per_second")) for user in users)
        complete = eligible > 0 and samples == eligible
        put("persistent_user_delivery", users if samples else None, "Persistent user delivery", "tok/s",
            "Completed valid output tokens inside the common user window / its actual duration; all planned users retained",
            samples=samples, eligible=eligible,
            state="measured" if samples else "insufficient_evidence", partial=bool(samples and not complete),
            reason=None if complete else "Not every planned user has a known shared-window output rate.",
            window_policy=user_summary.get("window_policy"))
    matched = [p for p in points if p.get("interference")]
    interference = [p.get("interference") for p in matched]
    for key, field, label in (("decode_interference", "slowdown", "Decode interference slowdown"),
                              ("response_interference", "response_time_ratio", "Response-time interference ratio")):
        values = []
        for evidence in interference:
            if not isinstance(evidence, dict):
                continue
            completion_only = evidence.get("comparison_metric") == "short-answer completion time"
            if key == "decode_interference" and completion_only:
                continue
            value = evidence.get("slowdown" if completion_only else field)
            if value is not None:
                values.append(value)
        put(key, values or None, label, "ratio", "Existing paired control/probe matched evidence; no pooled headline",
            samples=len(values), state="measured" if values else "not_applicable")
    workload = [{"point_id": p.get("id"), "shape": g.get("shape"), **{k:g.get(k) for k in
        ("client_mean_inflight", "client_peak_inflight", "requested_share_percent", "observed_request_share_percent", "server_evidenced_concurrency")}}
        for p in points for g in p.get("groups", []) if not shapes or g.get("shape") in shapes]
    put("workload_occupancy", workload or None, "Mixed-workload occupancy / shares", "requests, ratio", "Existing per-shape delivery/occupancy evidence", samples=len(workload), state="measured" if workload else "not_applicable")
    recovery = by_id.get("recovery", {}) if cohort.startswith(("recovery", "sustained")) else {}
    ratios = {k: recovery[k] for k in ("latency_ratio", "first_output_ratio") if recovery.get(k) is not None}
    put("recovery_ratios", ratios or None, "Recovery latency / first-output ratio", "ratio", "Existing recovery probe / baseline medians", samples=len(ratios), state="measured" if ratios else "not_applicable")
    followup = by_id.get("cancellation", {}).get("followup_delay") if any("cancellation" in r.check_ids for r in records) else None
    put("cancel_followup", followup, "Post-cancellation follow-up delay", "ms", "Existing matched cancellation follow-up evidence", samples=1 if followup else 0, state="measured" if followup else "not_applicable")


def _counter_coverage(details):
    observed = details.get("observed_intervals", 0)
    excluded = details.get("excluded_intervals", 0)
    note = f"{observed} / {observed + excluded} telemetry intervals"
    first, last = details.get("first_elapsed_seconds"), details.get("last_elapsed_seconds")
    duration = details.get("duration_seconds")
    if _number(first) and _number(last):
        note += f" · {first:g}–{last:g} s elapsed"
    if _number(duration):
        note += f" · {duration:g} s covered"
    if details.get("partial_coverage"):
        note += " · Partial coverage; totals include valid intervals only"
    return note + " · Server-wide; attribution to the selected request window is not established."


def _server_rows(report, target, window, observation, put, metrics):
    from .speculation import observe_speculation
    from .telemetry import CACHED_PROMPT_SOURCES, PROMPT_SOURCES, derive_server_metrics

    telemetry = observation.get("serving_telemetry", {})
    target_config = next((t for t in report.manifest.get("config", {}).get("targets", []) if t.get("name") == target), {})
    derived = telemetry.get("derived") or derive_server_metrics(telemetry, host_configured=bool(target_config.get("host_metrics_url")))
    # Older stored derivations lack classification; rebuild unavailable rows from
    # their saved scrape evidence while retaining every measured value.
    missing_causes = {key for key, row in derived.items() if row.get("value") is None and not row.get("cause")}
    if missing_causes:
        fresh = derive_server_metrics(telemetry, host_configured=bool(target_config.get("host_metrics_url")))
        derived = {key: fresh.get(key, row) if key in missing_causes else row for key, row in derived.items()}
    if any(key not in derived for key, _, _ in SPEC_DECODE_ROWS):
        fresh = derive_server_metrics(telemetry)
        derived = {**derived, **{key: fresh[key] for key, _, _ in SPEC_DECODE_ROWS
                                if key not in derived and key in fresh}}
    source_sections, prompt_rows = {}, {}
    for section, prefix, sources in (("prompt_sources", "server_prompt", PROMPT_SOURCES),
                                     ("cached_prompt_sources", "server_cached_prompt", CACHED_PROMPT_SOURCES)):
        rows = {key: label for source, label in sources.items() if (key := f"{prefix}_{source}_tokens") in derived}
        if rows:
            source_sections[section] = tuple(rows)
            prompt_rows |= rows
    mapping = (
        ("server_ttft", "server_ttft_mean_ms", "TTFT (server-reported)", "ms"),
        ("gpu_utilization", "utilization", "GPU utilization", "%"),
        ("gpu_memory", "memory", "GPU memory used", "bytes"),
        ("gpu_temperature", "temperature", "GPU temperature", "°C"),
        ("gpu_errors", "device_errors", "GPU device errors", "code"),
        ("server_running", "running", "Server running requests", "requests"),
        ("server_waiting", "waiting", "Server waiting requests", "requests"),
        ("kv_cache", "cache_occupancy", "KV-cache occupancy", "%"),
        ("prefix_cache", "prefix_cache_hit_ratio", "Server prefix-cache hit rate", "ratio"),
        ("preemptions", "server_preemptions_per_second", "Preemptions / retractions", "events/s"),
        ("server_queue", "server_queue_mean_ms", "Server queue duration", "ms"),
        ("server_inference", "server_inference_mean_ms", "Server inference duration", "ms"),
        ("server_tokens", "server_generated_tokens_per_second", "Server token throughput", "tok/s"),
        ("host_cpu", "host_cpu_percent", "Server CPU utilization", "%"),
        ("host_ram", "host_ram_used_bytes", "Server host RAM", "bytes"),
    ) + tuple((key, key, label, unit) for key, label, unit in SPEC_DECODE_ROWS) + tuple(
        (key, key, label, "tokens") for key, label in prompt_rows.items())
    # Scrapes have a separate collection window. Never relabel them as linked
    # request/stage samples. Preserve raw bounds/coverage in each row.
    for key, derived_key, label, unit in mapping:
        row = derived.get(derived_key, {})
        if row.get("value") is None and key not in {"host_cpu", "host_ram"} and not key.startswith("spec_decode_") and not telemetry.get("snapshots"):
            row = {**row, "state": "not_collected", "cause": "collector_unavailable", "reason": "This saved run has no runtime telemetry collection evidence.",
                   "action": "New runs discover same-origin /metrics automatically; an exporter at another route requires targets[].metrics_url."}
        put(key, row.get("value"), label, row.get("unit", unit), row.get("source", "Server telemetry"),
            samples=row.get("sample_count", 0), state=row.get("state", "not_collected"),
            reason=row.get("reason"), action=row.get("action"), cause=row.get("cause"), detail=row.get("detail"), scope="server-wide",
            collection_window="telemetry sample interval; may extend beyond selected request window",
            details={**row.get("details", {}), "selected_window_attribution": "not established"})
        metrics[key]["action"] = row.get("action")
        metrics[key]["eligible_count"] = row.get("eligible_count", 0)
        metrics[key]["counts"] = {"sample": row.get("sample_count", 0), "eligible": row.get("eligible_count", 0),
                                  "missing": max(0, row.get("eligible_count", 0)-row.get("sample_count", 0))}
        if key.startswith("spec_decode_") or key in prompt_rows:
            metrics[key]["partial"] = bool(row.get("details", {}).get("partial_coverage"))
            details = row.get("details", {})
            if key.startswith("spec_decode_sglang_"):
                metrics[key]["sample_unit"] = "label series in latest scrape"
                metrics[key]["display_note"] = " · ".join(str(v) for v in (
                    "Latest exporter sample", details.get("collected_at"),
                    details.get("aggregation"), details.get("freshness"),
                    "Server-wide; attribution to the selected request window is not established.") if v)
            else:
                metrics[key]["sample_unit"] = "telemetry intervals"
                metrics[key]["display_note"] = _counter_coverage(details)
        if key in {"server_ttft", "server_queue", "server_inference"}:
            family = {"server_ttft": "server_ttft", "server_queue": "server_queue", "server_inference": "server_inference"}[key]
            metrics[key]["statistic"] = "counter-delta mean; not a request median"
            metrics[key]["histogram_percentiles"] = {q: derived.get(f"{family}_{q}_ms") for q in ("p95", "p99")}
    row = observe_speculation(observation, derived)
    put("spec_decode_request", row["value"], "Speculative decoding, requested and observed",
        source="Recorded launch request and server-wide metrics", samples=row["sample_count"], eligible=row["eligible_count"],
        **{key: row[key] for key in ("state", "reason", "action", "cause", "detail", "sample_unit", "partial")},
        display_note=row["display_note"] or _counter_coverage(row["coverage"] or derived["spec_decode_drafts"]["details"]),
        scope="server-wide", collection_window="telemetry sample interval; may extend beyond selected request window",
        details={"selected_window_attribution": "not established"})
    for key, row in derived.items():
        if key in {derived_key for _, derived_key, _, _ in mapping}:
            continue
        mtplx = key.startswith("mtplx_latest_")
        label = row.get("label", key.replace('_', ' ').capitalize()) if mtplx else key.replace('_', ' ').capitalize()
        put(key, row.get("value"), label, row.get("unit", ""), row.get("source", "Server telemetry"),
            samples=row.get("sample_count", 0), state=row.get("state", "not_collected"), reason=row.get("reason"), action=row.get("action"),
            cause=row.get("cause"), detail=row.get("detail"),
            scope=row.get("scope", "server-wide") if mtplx else "server-wide",
            collection_window="telemetry sample interval", details=row.get("details", {}),
            **({"eligible": row.get("eligible_count", 0)} if mtplx else {}))
        metrics[key]["action"] = row.get("action")
    accepted = derived.get("spec_decode_accepted_tokens", {})
    positions = accepted.get("details", {}).get("accepted_tokens_by_position", [])
    if positions:
        coverage = accepted["details"].get("position_coverage", {})
        put("spec_decode_accepted_by_position", positions, "Accepted speculative tokens by position", "",
            "Optional vLLM position counters; zero-based positions. Acceptance rate uses all drafts on the engines exposing each position, not only drafts proposing that position.",
            samples=coverage.get("observed_intervals", 0),
            eligible=coverage.get("observed_intervals", 0) + coverage.get("excluded_intervals", 0),
            scope="server-wide", collection_window="telemetry sample interval",
            partial=bool(coverage.get("partial_coverage")), sample_unit="telemetry intervals",
            display_note=_counter_coverage(coverage),
            details={**coverage, "selected_window_attribution": "not established"})
    put("websocket_rtt", None, "WebSocket round-trip time", "ms", "Inference transport: HTTP/SSE", state="not_applicable",
        reason="HTTP/SSE requests have no WebSocket round trip.", action="An actual WebSocket transport and request/response timing would be required.")
    return source_sections


def _excess_dispatches(snapshot):
    """Capacity snapshots omit request IDs, but impossible counts still expose pooling."""
    scheduled, dispatched = snapshot.get("scheduled"), snapshot.get("dispatched")
    return _number(scheduled) and _number(dispatched) and dispatched > scheduled


def _baseline_rows(report, target, window, records, point_rates, put):
    baseline = report.baseline
    entry = next((t for t in (baseline or {}).get("targets", []) if t.get("target") == target), {})
    cohort = window["cohort_id"]
    check_scenarios = {(check, r.scenario) for r in records for check in r.check_ids}
    checks = {check for check, _ in check_scenarios}
    load_points = [r.load_point for r in records if r.load_point and "load" in r.check_ids]
    user_requests = {r.id: (r.workload["user_id"], r.workload.get("cohort") or "")
                     for r in records if "multi_user" in r.check_ids
                     and r.workload.get("window_id") == cohort and r.workload.get("user_id")}
    user_cohorts = set(user_requests.values())

    def matches(row):
        check = row.get("check")
        if check == "multi_user":
            if window["kind"] != "full" or row.get("window_id") != cohort:
                return False  # The comparison covers the whole user window.
            user = row.get("user_id")
            if "cohort" in row:
                return (user, row["cohort"] or "") in user_cohorts
            # Older timing rows identify the cohort through their request links.
            linked = {user_requests.get(rid) for rid in row.get("evidence_ids") or ()}
            return len(linked) == 1 and None not in linked and next(iter(linked))[0] == user
        if check != "load":
            scenario = row.get("scenario")
            return (check, scenario) in check_scenarios or (check in checks and scenario == cohort)
        point = row.get("load_point") or {}
        fields = ("type", "workload", "shape", "pattern", "level", "rate", "bursts")
        return bool(point) and any(
            (point["point_id"] == other.get("point_id") and _rates_match(point.get("rate"), other.get("rate")) if point.get("point_id")
             else all(point.get(key) == other.get(key) for key in fields))
            and point.get("shape") == other.get("shape")
            and point.get("phase") == other.get("phase")
            and (point.get("role") or "request") == (other.get("role") or "request")
            for other in load_points)

    # Existing comparisons already carry sample/shape/timing qualifications.
    comparisons = [r for r in entry.get("comparisons", []) if matches(r)]
    mapping = (("baseline_throughput", "Throughput change",
                {"output_tokens_per_second", "shared_window_output_tokens_per_second"}),
               ("baseline_timing", "Latency / first-output change", {"latency_ms", "first_output_ms", "max_stream_gap_ms",
                 "latency_p95_ms", "first_output_p95_ms", "max_stream_gap_p95_ms",
                 "first_output_uncached_ms", "first_output_cached_ms"}),
               ("baseline_generation", "Generation pace change", {"generation_tokens_per_second"}),
               ("baseline_quality", "Error / correctness change", {"error_rate", "correctness_rate", "valid_completion_rate"}))
    for key, label, names in mapping:
        rows = [r for r in comparisons if r.get("metric") in names]
        qualified = [r for r in rows if r.get("status") in {"pass", "fail"} and "worsening" in r]
        qualification = ("Shared-window delivery compares completed output per user in the common measurement interval."
                         if key == "baseline_throughput" and window["kind"] == "full" and user_cohorts else
                         "Output-token rates in existing comparisons are per-request end-to-end rates; goodput deltas use requests/s. No aggregate throughput delta is invented.")
        put(key, qualified or None, label, "% change / percentage points", "Existing like-for-like qualified baseline comparisons; per-check/scenario",
            samples=len(qualified), state="measured" if qualified else ("no_baseline" if baseline is None else "insufficient_evidence"),
            reason=None if qualified else ("No baseline attached." if baseline is None else "No comparable qualified baseline population for this scope."),
            evidence=rows, comparable=bool(qualified), qualification=qualification)
    capacity = [r for r in entry.get("load_test", {}).get("points", [])
                if _matches_load_point(r.get("current") or {}, point_rates)
                and not _excess_dispatches(r.get("current") or {})
                and not _excess_dispatches(r.get("baseline") or {})
                and (r.get("acceptance_change") in {"gained", "lost", "unchanged_accepted", "unchanged_not_accepted"}
                     or ("acceptance_change" not in r and r.get("status") in {"pass", "fail"}))]
    put("baseline_capacity", capacity or None, "Accepted capacity change", "tested load", "Existing qualified tested-load baseline; not inferred saturation",
        samples=len(capacity), state="measured" if capacity else ("no_baseline" if baseline is None else "insufficient_evidence"))


def _window_catalog(name, records, observation):
    """Cohorts, the default cohort and every selectable window of one target.

    Stages come from ``_cohort_stages`` only, so the selector, the full-window
    overview and the stage summaries agree.
    """
    groups = defaultdict(list)
    for record in records:
        groups[_cohort(record)].append(record)
    cohorts = []
    for key, group in groups.items():
        check, label = _cohort_label(group, observation)
        label = " ".join(label.split())  # As a browser shows it: "order__id" would read the same as "order-id".
        cohorts.append(dict(id=key, label=label, check=check, request_count=len(group),
            valid_completions=sum(request_outcome(row) == "ok" for row in group),
            preparation=all(_preparation(row) for row in group),
            measurement_scope=any(row.scenario != "performance_evidence_probe" for row in group),
            performance_workload=bool(_PERFORMANCE_CHECKS.intersection(group[0].check_ids)),
            scenarios=list(dict.fromkeys(row.scenario for row in group))))
    measurement_cohorts = [row for row in cohorts if row["measurement_scope"]] or cohorts
    candidates = [row for row in measurement_cohorts if not row["preparation"]] or measurement_cohorts
    representative = max(candidates, key=lambda row: (row["performance_workload"], row["valid_completions"])) if candidates else None
    default = representative["id"] if representative else None
    windows = []
    for descriptor in cohorts:
        cohort, group = descriptor["id"], groups[descriptor["id"]]
        start, end = _observed_interval(group)
        indices = _cohort_schedule(group, observation)
        stages = observation.get("schedule_transitions", [])
        found = _cohort_stages(group, indices, stages, end)
        count_words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
        kinds = {stages[index].get("kind") for stage in found for index in stage["sending_rows"]}
        changes = (f"{count_words.get(len(found), str(len(found)))} changing " +
                   ("concurrency" if kinds == {"concurrency"} else "arrival-rate" if kinds == {"arrival_rate"} else "load") + " stages") if len(found) > 1 else None
        # The full window spans observed request lifetimes (first dispatch to last
        # completion); a stage spans its scheduler interval (sending start to drain
        # end). A single-stage cohort can therefore show different throughput in the
        # two windows over the same requests. Full windows keep their bounds so
        # saved baselines stay comparable.
        window = dict(id=f"full:{cohort}", target=name, kind="full", label="Full request window", cohort_id=cohort,
                      workload_label=descriptor["label"], cohort_check=descriptor["check"],
                      check_ids=sorted(window_check_ids({}, group)), stage_count=len(found),
                      stage_labels=[stage["label"] for stage in found], stages_description=changes,
                      schedule_indices=[index for stage in found for index in stage["rows"]],
                      start_ms=start, end_ms=end, duration_s=(end-start)/1000 if start is not None and end is not None else None,
                      request_count=len(group), dispatch_count=sum(r.dispatch_ms is not None for r in group),
                      completion_count=sum(r.completed_ms is not None for r in group), includes_startup=True, includes_drain=True,
                      population="One comparable workload across its recorded load stages; preparation, shapes, sources and control/probe roles remain separate.")
        # Label times share one origin per cohort, so a stage that started before
        # the first dispatch (nobody due yet) never shows a negative time.
        origin = min([value for value in (start, *(stage["left"] for stage in found)) if value is not None], default=None)
        _window_labels(window, origin)
        windows.append(window)
        # Live runs: a stage appears once its row is closed or a cohort request has
        # completed after its start; staged multi-user windows (activations, bursts)
        # write their rows only when the window ends.
        for stage in found:
            left, right, finish, population = stage["left"], stage["right"], stage["finish"], stage["population"]
            item = dict(id=f"stage:{stage['rows'][0]}:{cohort}", target=name, kind="stage", label=stage["label"],
                workload_label=descriptor["label"], cohort_id=cohort, stage_id=stage["stage_id"],
                cohort_check=descriptor["check"], check_ids=sorted(window_check_ids({}, group)),
                schedule_indices=stage["rows"], start_ms=left, sending_end_ms=right, end_ms=finish,
                duration_s=(finish-left)/1000, sending_s=(right-left)/1000, drain_s=(finish-right)/1000,
                request_count=len(population), dispatch_count=sum(row.dispatch_ms is not None for row in population),
                completion_count=sum(row.completed_ms is not None for row in population), includes_startup=False,
                includes_drain=True,
                population="Requests this stage's scheduler admitted while sending, followed to completion through its own drain; "
                           "per-in-flight ratios use this stage's own occupancy, the concurrency chart counts this workload's requests in flight.")
            _window_labels(item, origin)
            windows.append(item)
    if not windows:
        window = dict(id="full", target=name, kind="full", label="Full request window", cohort_id="empty", start_ms=None,
                      end_ms=None, duration_s=None, request_count=0, dispatch_count=0, completion_count=0,
                      check_ids=[], cohort_check=None, includes_startup=True, includes_drain=True,
                      population="No request lifetime evidence.", workload_label="No requests",
                      stage_count=0, stage_labels=[], schedule_indices=[])
        _window_labels(window, None)
        windows.append(window)
    return groups, cohorts, default, windows


def _measured_in(windows, cohorts, default, selected, values, found):
    """Find another window the Measurement menu offers that has a value for a measure.

    ``values(window)`` returns that window's own metrics, so advice cannot disagree with what the user then opens.
    They are derived only when a missing measure asks, once per window, and kept in ``found``. Several checks can record
    one measure, such as an arrival rate, so windows of the check it is named after come first but others count too. A
    full window covers all its stages, so only this workload's stages are searched, for measures that are not pooled.
    Advice quotes the menu label, so a window whose label is shared with another one, or too long to quote, is never
    returned.
    """
    labels = Counter(w["selection_label"] for w in windows)
    offered = {row["id"] for row in cohorts if row["measurement_scope"] and not row["preparation"]}
    own = selected["cohort_id"]
    candidates = sorted((w for w in windows if w["id"] != selected["id"] and w["cohort_id"] in offered
                         and labels[w["selection_label"]] == 1
                         and len(window_action(w["selection_label"])) <= LIMITS["action"]),
                        key=lambda w: (w["cohort_id"] != own, w["cohort_id"] != default))

    def measured_in(key, check, kind):
        for item in sorted(candidates, key=lambda w: check is not None and check not in w["check_ids"]):
            if item["kind"] == "stage" and (kind != "stage" or item["cohort_id"] != own):
                continue
            if item["id"] not in found:
                found[item["id"]] = values(item)
            row = found[item["id"]].get(key)
            if row is not None and row["value"] is not None:
                return item
        return None
    return measured_in


def build_performance(report, *, target=None, window=None, measured=None):
    """Use saved default metrics, or derive an explicitly selected target/window.

    Only the default selection is persisted, without the raw request series.
    Alternate selections intentionally use the current measurement code.
    The window catalog is cheap; only the selected summary is aggregated. Raw
    dispatch-ordered series occurs once per target. Summaries reference its row
    indices instead of copying rows. Missing selectors choose the first target
    and the performance workload with most valid completions (earliest on ties). Unknown explicit selectors are errors.
    A caller that builds many selections of one unchanged report passes the same ``measured`` dict to each, so the
    windows searched for advice are summarized once.
    """
    if target is None and window is None and getattr(report, "_stored_derived", False):
        # Reuse the current-schema headline and catalog. Raw rows and alternate
        # target or window selections come from retained request evidence.
        from copy import deepcopy
        stored = deepcopy(report.performance)
        for entry in stored.get("targets", []):
            records = sorted((r for r in report.requests if r.target == entry["target"] and r.identity is None),
                             key=lambda r: (r.dispatch_ms is None, r.dispatch_ms or 0, r.started_at, r.id))
            observation = report.observations.get("targets", {}).get(entry["target"], {})
            entry["request_series"] = _request_series(records, observation)
        return _display_performance_names(stored, report)
    requested_window = window
    config_targets = report.manifest.get("config", {}).get("targets", [])
    names = list(dict.fromkeys([t["name"] for t in config_targets if t.get("name")] + [r.target for r in report.requests]))
    selected = target if target is not None else (names[0] if names else None)
    if target is not None and target not in names:
        raise ValueError("Unknown performance target")
    available = [{"target": name, "identity": next(({
        k: item.get(k) for k in ("name", "url", "model", "route", "parent")
    } for item in config_targets if item.get("name") == name), {"name": name})} for name in names]
    targets = []
    for name in [selected] if selected is not None else []:
        records = [r for r in report.requests if r.target == name and r.identity is None]
        records.sort(key=lambda r: (r.dispatch_ms is None, r.dispatch_ms if r.dispatch_ms is not None else 0, r.started_at, r.id))
        observation = report.observations.get("targets", {}).get(name, {})
        series = _request_series(records, observation)
        groups, cohorts, default, windows = _window_catalog(name, records, observation)
        # Name the windows before explanations quote them.
        _display_performance_names({"targets": [{"target": name, "cohorts": cohorts, "windows": windows}]}, report)
        default_window = f"full:{default}" if default is not None else "full"
        selected_window = requested_window if requested_window is not None else default_window
        descriptor = next((item for item in windows if item["id"] == selected_window), None)
        if descriptor is None:
            raise ValueError("Unknown performance window")

        def summarize(item, **options):
            cohort = item["cohort_id"]
            return _window_summary(report, name, item, groups.get(cohort, []),
                                   [row for row in series if row["cohort_id"] == cohort], observation, **options)
        measured_in = _measured_in(windows, cohorts, default, descriptor,
                                   lambda item: summarize(item, values_only=True),
                                   {} if measured is None else measured.setdefault(name, {}))
        group = groups.get(descriptor["cohort_id"], [])
        summaries = {selected_window: summarize(descriptor, measured_in=measured_in)}
        full_start, full_end = _observed_interval(records)
        target_config = next((t for t in config_targets if t.get("name") == name), {})
        targets.append(dict(target=name, identity={k: target_config.get(k) for k in ("name", "url", "model", "route", "parent")}, default_cohort=default,
            default_window=default_window, selected_window=selected_window, cohorts=cohorts,
            windows=windows, summaries=summaries, request_series=series,
            full_request_window={"start_ms": full_start, "end_ms": full_end, "request_count": len(records),
                "population": "All target requests, including preparation and distinct conditions; no pooled headline."},
            full_series_summary_window=selected_window if descriptor["kind"] == "full" and len(group) == len(records) else None,
            schedule_transitions=observation.get("schedule_transitions", []),
            scope_note="Headlines use one comparable workload across its recorded load stages; shapes, sources and control/probe roles remain separate. Every request remains in the dispatch-ordered series; observed throughput does not establish capacity."))
    return dict(performance_schema=PERFORMANCE_SCHEMA, timing_schema=1,
                percentile_convention=PERCENTILES, default_target=names[0] if names else None,
                selected_target=selected, available_targets=available, targets=targets)


def refresh_performance(report, *, force=False):
    if getattr(report, "_stored_derived", False) and not force:
        return report
    report._stored_derived = False
    report.performance = build_performance(report)
    from .conditions import aggregate_conditions
    report.conditions = aggregate_conditions(report)
    return report


@dataclass(frozen=True)
class UnavailableKpis:
    """KPIs without a value that share one state and one explanation."""
    state: str  # display state, e.g. "not measured"; "unavailable" when a shared precondition spans states
    metrics: list[str]  # KPI labels
    reason: str | None  # why they have no value
    action: str | None  # what to try next
    shared: bool = False
    commands: tuple[str, ...] = ()  # commands inside ``action``, each to be shown whole  # the window-level precondition explains every one of them


@dataclass(frozen=True)
class DefaultWindowSummary:
    """One target's default measurement window as the terminal and CI summaries show it."""
    target: str
    window: str
    workload_label: str | None
    rows: list[tuple[str, str]]  # KPI label, "value unit"
    unavailable: list[UnavailableKpis]  # shared precondition first, then one group per state and explanation


def _state_text(state):
    return (state or "unavailable").replace("_", " ")


# The only command shape the availability producers build at run time (``checks_flag``): ``--checks a,b,c``.
_CHECKS_COMMAND = re.compile(r"--checks [a-z][a-z0-9_]*(?:,[a-z][a-z0-9_]*)*")


def _saved_commands(row) -> tuple[str, ...]:
    """A saved hint's commands; reports saved before ``action_commands`` existed get them back from the action text,
    matching only the shapes current producers emit, so prose is never marked as a command."""
    if "action_commands" in row:
        return tuple(row["action_commands"] or ())
    from .models import CHECK_NAMES
    known = {*CHECK_NAMES}
    action = row.get("full_action") or row.get("action")
    issued = [found for found in _CHECKS_COMMAND.findall(action or "")
              if set(found.removeprefix("--checks ").split(",")) <= known]
    return tuple(action_commands(action, issued))


def same_value_as(metrics: dict, key: str) -> str | None:
    """The short name of the KPI this one is by definition in this window (``sameValueAs`` in run-view.mjs).

    Client TTFT times the first token of any kind and first useful output the first answer or tool token; with no
    reasoning in the window they time the same token. Values that merely look alike never qualify."""
    reasoning = metrics.get("first_reasoning") or {}
    if key != "client_ttft" or reasoning.get("state") != "not_applicable" or reasoning.get("partial"):
        return None
    value, repeated = (metrics.get(key) or {}).get("value"), (metrics.get("first_useful_output") or {}).get("value")
    return "first useful output" if value is not None and value == repeated else None


def default_window_summaries(report) -> list[DefaultWindowSummary]:
    performance = report.performance or build_performance(report)
    entries = []
    for entry in performance["available_targets"]:
        target = (performance if entry["target"] == performance["selected_target"] else
                  build_performance(report, target=entry["target"]))["targets"][0]
        wid = target["default_window"]
        summary = target["summaries"][wid]
        availability = summary.get("availability")
        window = next((item for item in target["windows"] if item["id"] == wid), {})
        rows, shared, groups = [], [], {}
        for key in KPI_IDS:
            row = summary["metrics"][key]
            if row["value"] is not None:
                note = ["estimate"] if row["state"] == "estimated" else []
                if (same := same_value_as(summary["metrics"], key)) is not None:
                    note.append(f"same as {same}: no reasoning in this window")
                if (grouping := row.get("grouping")) and grouping["multi_token_arrivals"]:
                    note.append(f"about {grouping['tokens_per_arrival_mean']:.1f} tokens/arrival")
                rows.append((row["label"], quantity(row["value"], row["unit"]) + (f" ({'; '.join(note)})" if note else "")))
            elif availability and all(row.get(field) == availability.get(field) for field in ("cause", "reason", "full_reason", "action", "full_action")):
                shared.append(row)
            else:
                group = (_state_text(row["state"]), row.get("full_reason") or row.get("reason"),
                         row.get("full_action") or row.get("action"), _saved_commands(row))
                groups.setdefault(group, []).append(row["label"])
        unavailable = [UnavailableKpis(state, labels, reason, action, commands=commands)
                       for (state, reason, action, commands), labels in groups.items()]
        if shared:
            row_states = {row["state"] for row in shared}
            state = _state_text(next(iter(row_states))) if len(row_states) == 1 else "unavailable"
            unavailable.insert(0, UnavailableKpis(state, [row["label"] for row in shared],
                                                  availability.get("full_reason") or availability.get("reason"),
                                                  availability.get("full_action") or availability.get("action"), shared=True,
                                                  commands=_saved_commands(availability)))
        entries.append(DefaultWindowSummary(target["target"], wid, window.get("workload_label"), rows, unavailable))
    return entries
