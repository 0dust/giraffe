"""Compare independent saved Load pairs without promoting a configuration."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime
from functools import cache
import json
import math
from pathlib import Path

from pydantic import ValidationError

from . import states
from .analysis_wire import validate_experiment_side
from .cli_parser import load_report
from .deployment import deployment_diff, sanitize
from .evidence import _has_non_finite
from .load_observations import WINDOW_TOLERANCE_MS, observe_load
from .models import SHAPES, RunReport, known_request_counts, load_shape_label
from .performance import SPEC_DECODE_ROWS
from .reporting import (
    _LOAD_POINT_FIELDS, _acceptance_status, _different_output_work, _input_work_changed,
    _load_work_comparison, _output_work, _recorded_url, compare_baseline,
)
from .request_outcome import request_outcome
from .telemetry import derive_server_metrics
from .transport import inference_header_bindings


_ORDERS = ("AB", "BA")
_HIGHER = {
    "completed_requests_per_second": ("rates", "completed_requests_per_second"),
    "aggregate_output_tokens_per_second": ("rates", "aggregate_output_tokens_per_second"),
    "correct_work_per_second": ("rates", "correct_work_per_second"),
    "generation_p50_tokens_per_second": ("generation", "p50"),
    "generation_p95_tokens_per_second": ("generation", "p95"),
    "correct_fraction": ("coverage", "correct_fraction"),
}
_LOWER = {
    "first_answer_p50_ms": ("timing", "first_answer_p50_ms"),
    "first_answer_p95_ms": ("timing", "first_answer_p95_ms"),
    "completion_p50_ms": ("timing", "completion_p50_ms"),
    "completion_p95_ms": ("timing", "completion_p95_ms"),
    "error_rate": ("outcomes", "error_rate"),
}


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _target_observations(report, target):
    return _mapping(_mapping(report.observations.get("targets")).get(target))


def _speculation(target_observations):
    telemetry = _mapping(target_observations.get("serving_telemetry"))
    measured = _mapping(telemetry.get("derived"))
    if any(metric not in measured for metric, _, _ in SPEC_DECODE_ROWS):
        measured = {**derive_server_metrics(telemetry), **measured}
    return sanitize({
        "scope": "server-wide",
        "attribution": "The counters cover telemetry intervals, which can include other requests.",
        "metrics": {metric: measured.get(metric) for metric, _, _ in SPEC_DECODE_ROWS},
    }, bounded=False)


def _read_report(path: str) -> tuple[RunReport | None, str | None]:
    try:
        return load_report(Path(path)), None
    except (KeyError, TypeError, AttributeError, OverflowError, ValidationError):
        return None, "The saved report is invalid."
    except (OSError, ValueError) as error:
        return None, f"Cannot read the saved report. {error}"


def _assess_side(source, reader, target, point_id):
    side = dict(path=source, run_id=None, started_at=None, finished_at=None, acceptance=None,
                observation=None, serving_telemetry=None)
    report, unavailable_reason = reader(source)
    if report is None:
        return side, None, [unavailable_reason]
    side.update(run_id=report.run_id, started_at=report.started_at, finished_at=report.finished_at)
    if not report.finished_at.strip():
        return side, None, ["The saved report does not record a finished run"]

    # These untyped sections feed the full CLI comparison, including values
    # omitted from the browser projection. Reject an unsafe side before pairing.
    if (_has_non_finite(report.manifest)
            or _has_non_finite(_target_observations(report, target).get("deployment"))
            or any(_has_non_finite(check.metrics) for check in report.checks
                   if check.id == "load" and check.target == target)):
        return side, None, ["Saved comparison metadata contains a non-finite number."]

    issues = []
    try:
        side["acceptance"] = _acceptance_status(report)
    except (AttributeError, KeyError, TypeError, ValueError):
        issues.append("Saved acceptance metadata is invalid.")
    try:
        side["serving_telemetry"] = _speculation(_target_observations(report, target))
    except (AttributeError, KeyError, TypeError, ValueError):
        side["serving_telemetry"] = _speculation({})
    if not report.run_id.strip():
        issues.append("The saved run ID is missing.")
    try:
        side["observation"] = observe_load(report, target=target, point_id=point_id)
    except ValueError as error:
        issues.append(str(error))
    except (AttributeError, KeyError, OverflowError, TypeError):
        issues.append("Saved Load metadata is invalid.")
    issues.extend(validate_experiment_side(side))
    return side, report, issues


def _recorded_intervals(a, b):
    try:
        result = [tuple(datetime.fromisoformat(value) for value in (run.started_at, run.finished_at))
                  for run in (a, b)]
    except ValueError:
        return None
    return result if all(value.utcoffset() is not None for interval in result for value in interval) else None


def _load_records(report, target, point_id):
    # observe_load has already checked these rows against both point and group membership.
    return [record for record in report.requests if record.target == target
            and (record.load_point or {}).get("point_id") == point_id]


def _endpoint_preflights(report, targets, identities):
    # CLI probes run in configured target order before *any* workload, even for
    # targets measured later. Only the accounting snapshot retains these sends.
    counts = known_request_counts(report.observations.get("request_counts"))
    if not counts or not counts["complete"] or counts["targets"].keys() != targets.keys():
        raise ValueError("Incomplete request counts")
    key = states.REQUEST_BUDGET_EXEMPTION_PREFLIGHT
    by_target = {name: row["budget_exempt_by_reason"].get(key, 0) for name, row in counts["targets"].items()}
    if sum(by_target.values()) != counts["budget_exempt_by_reason"].get(key, 0):
        raise ValueError("Inconsistent preflight counts")
    sent = Counter(record.target for record in report.requests if record.sent)
    for name, identity in identities.items():
        if counts["targets"][name]["sent"] != sent[name] + by_target[name] or (by_target[name] and not identity):
            raise ValueError("Incomplete endpoint traffic")
    return [(name, by_target[name]) for name in identities if by_target[name]]


def _inference_headers(target):
    # Compare references only. Never resolve credentials while reading a saved run.
    headers = target["headers_env"]
    key = target.get("api_key_env")
    if not isinstance(headers, dict) or (key is not None and not isinstance(key, str)):
        raise ValueError("Invalid inference header bindings")
    bindings = {}
    for name, ref in headers.items():
        if not isinstance(name, str) or not name or name.lower() in bindings or not isinstance(ref, str) or not ref:
            raise ValueError("Ambiguous inference header bindings")
        bindings[name.lower()] = ref
    key, custom = inference_header_bindings(key, headers)
    if custom != headers:
        raise ValueError("Unverified default header overrides")
    return key, tuple(sorted(bindings.items()))


def _competing_overlaps(measured, competing):
    """Compare the share of measured requests in flight with each competing request."""
    if not measured:
        raise ValueError("Missing measured requests")
    starts, ends = [], []
    for record in measured:
        start, end = record.dispatch_ms, record.completed_ms
        if start is None or end is None or not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("Unknown measured request interval")
        if end - start > WINDOW_TOLERANCE_MS:
            starts.append(start)
            ends.append(end)
    starts.sort()
    ends.sort()
    overlaps = Counter()
    for start, end, work in competing:
        count = 0
        if end - start > WINDOW_TOLERANCE_MS:
            # A request must start before the peer finishes and still be in
            # flight when it starts. Sorting avoids a scan for each peer.
            count = (bisect_left(starts, end - WINDOW_TOLERANCE_MS)
                     - bisect_right(ends, start + WINDOW_TOLERANCE_MS))
        overlaps[work, count / len(measured)] += 1
    return overlaps


def _same_endpoint_traffic(report, config, target, point_id, window):
    """Compare earlier preparation and concurrent work, excluding the point being measured."""
    def origin(url):
        if url is None:
            return None
        try:
            return url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80)
        except ValueError:
            return None

    targets = {_mapping(item).get("name"): _mapping(item) for item in config.get("targets") or []}
    endpoint = origin(_recorded_url(targets[target].get("url")))
    identities = {}
    for name, peer in targets.items():
        url = _recorded_url(peer.get("url"))
        peer_endpoint = origin(url)
        if endpoint is None or peer_endpoint is None:
            identities[name] = None
        elif peer_endpoint == endpoint:
            identities[name] = (name, peer_endpoint, url.path, url.query, peer.get("model"))

    # A later target matters only if it also sent a preflight or relevant work.
    @cache
    def headers(name):
        return _inference_headers(targets[name])

    preflights = [(identities[name], headers(name), count)
                  for name, count in _endpoint_preflights(report, targets, identities)]

    start, end = window["sending_start_ms"], window["sending_end_ms"]
    if start is None or window["drain_seconds"] is None:
        raise ValueError("Unknown observation window")
    if end is None:
        end = start + window["observation_seconds"] * 1000
    else:
        end += window["drain_seconds"] * 1000
    earlier, competing = [], []
    for record in report.requests:
        if record.target not in identities or record.sent is False:
            continue
        point = _mapping(record.load_point)
        if record.target == target and point.get("point_id") == point_id:
            continue
        dispatch, completion = record.dispatch_ms, record.completed_ms
        if dispatch is None or not math.isfinite(dispatch):
            raise ValueError("Unknown dispatch time")
        if dispatch >= end - WINDOW_TOLERANCE_MS:
            continue
        identity = identities[record.target]
        if identity is None or record.sent is None:
            raise ValueError("Unknown endpoint traffic")
        if completion is None or not math.isfinite(completion) or completion < dispatch:
            raise ValueError("Unknown completion time")
        load = json.dumps({field: point.get(field) for field in _LOAD_POINT_FIELDS}, sort_keys=True)
        timeout, evidence_fields = record.request_timeout_seconds, ()
        if record.scenario == states.SETUP_PROBE_PERFORMANCE_EVIDENCE:
            # Compatibility retries share a configured timeout. Each record stores
            # only the time remaining when that probe was prepared.
            timeout = config["request_timeout_seconds"]
            evidence_fields = tuple(record.workload.get("evidence_fields") or ())
        work = (identity, headers(record.target), record.scenario, load, record.fixture_id, record.input_chars,
                record.requested_max_tokens, timeout, record.stream, evidence_fields)
        if completion <= start + WINDOW_TOLERANCE_MS:
            earlier.append((dispatch, completion, work))
        else:
            competing.append((dispatch, completion, work))

    during = Counter(work for _, _, work in competing)
    overlaps = _competing_overlaps(_load_records(report, target, point_id), competing) if competing else Counter()
    return headers(target), preflights, (earlier, during), overlaps


def _dispatch_times(rows):
    # Pair repeated work by dispatch order. Break equal-time ties by completion
    # so changing the order of saved rows cannot affect the comparison.
    seen, times = Counter(), {}
    for start, end, work in sorted(rows, key=lambda row: row[:2]):
        seen[work] += 1
        times[work, seen[work]] = (start, end)
    return times


def _preserves_serial_order(times, other):
    # A long concurrent request must not hide a serial sequence beside it.
    # Sweep completions once, tracking how late that finished work started
    # in the other run. Equal dispatch times do not establish an order.
    finished = sorted((end, start, other[key][0]) for key, (start, end) in times.items())
    latest = -math.inf
    i = 0
    for key, (start, _) in times.items():
        while i < len(finished) and finished[i][0] <= start and finished[i][1] < start:
            latest = max(latest, finished[i][2])
            i += 1
        if latest > other[key][0]:
            return False
    return True


def _traffic_matches(a, b):
    earlier_a, during_a = a
    earlier_b, during_b = b
    if during_a != during_b or len(earlier_a) != len(earlier_b):
        return False
    left, right = _dispatch_times(earlier_a), _dispatch_times(earlier_b)
    return (left.keys() == right.keys() and _preserves_serial_order(left, right)
            and _preserves_serial_order(right, left))


def _delta(a, b):
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (a, b)):
        return None
    return b - a


def _deltas(a, b, *, comparable_answers):
    def value(observation, path):
        section, key = path
        return observation[section].get(key)

    changes = {name: _delta(value(a, path), value(b, path)) for name, path in _HIGHER.items()}
    changes.update({name: _delta(value(b, path), value(a, path)) for name, path in _LOWER.items()})
    # The raw correct fraction remains visible, with its scored fraction. Comparing
    # partially scored cohorts would treat unknown correctness as observed.
    if not comparable_answers:
        for metric in ("first_answer_p50_ms", "first_answer_p95_ms", "completion_p50_ms", "completion_p95_ms"):
            changes[metric] = None
    if not comparable_answers or any(side["coverage"]["score_fraction"] != 1 for side in (a, b)):
        changes["correct_fraction"] = None
    if any(side["goodput"]["state"] != "measured" for side in (a, b)):
        changes["correct_work_per_second"] = None
    # Generation pace depends on the subset with token and stream timing evidence.
    if not comparable_answers or any(
        side["generation"]["count"] != side["counts"]["valid"]
        or side["coverage"]["generation_timing_qualified"] is not True for side in (a, b)
    ):
        changes["generation_p50_tokens_per_second"] = changes["generation_p95_tokens_per_second"] = None
    return changes


def _repeatability(a, b, *, comparable_lengths):
    return {
        "delta_direction": "B minus A",
        "counts": {name: _delta(before, b["counts"].get(name)) for name, before in a["counts"].items()},
        "window": {name: _delta(a["window"].get(name), b["window"].get(name)) for name in (
            "sending_seconds", "drain_seconds", "observation_seconds", "completed_during_drain")},
        "output_tokens": {name: _delta(a["lengths"]["output_tokens"].get(name),
                                       b["lengths"]["output_tokens"].get(name))
                          if name == "count" or comparable_lengths else None
                          for name in ("count", "mean", "p50", "p95")},
    }


_WORK_WARNINGS = {
    "input_work_changed": "Observed input work differs",
    "output_work_changed": "Generated output lengths differ",
    "requested_work_changed": "The measured requests differ",
    "request_mix_changed": "The mix of measured requests differs",
    "stream_options_changed": "Streaming options differ",
}
_WORK_METRICS = {
    "latency_ms": "completion p50", "latency_p95_ms": "completion p95",
    "first_output_ms": "first answer p50", "first_output_p95_ms": "first answer p95",
    "generation_tokens_per_second": "generation pace", "output_tokens_per_second": "per-request output rate",
}


def _work_warnings(entry, point_id, shapes):
    # Acceptance can still pass when the baseline cannot compare timing for
    # equivalent work. Use known codes, never arbitrary text from the report.
    affected = defaultdict(set)
    for row in entry["comparisons"]:
        point = row.get("load_point") or {}
        shape, metric = point.get("shape"), row.get("metric")
        if (row.get("check") != "load" or point.get("point_id") != point_id
                or shape not in shapes or metric not in _WORK_METRICS):
            continue
        for warning in row.get("warnings", []):
            code = warning.get("code")
            if code in _WORK_WARNINGS:
                affected[shape, code].add(metric)
    for (shape, code), metrics in affected.items():
        scope = f" for {load_shape_label(shape)}" if len(shapes) > 1 and shape in SHAPES else ""
        labels = ", ".join(label for key, label in _WORK_METRICS.items() if key in metrics)
        yield (f"{_WORK_WARNINGS[code]}{scope}. The baseline comparison is inconclusive for {labels}. "
               "Delivery rates may also reflect this difference.")


def _comparison(a, b, target, point_id):
    compared = compare_baseline(b, a).baseline
    entry = next((item for item in compared["targets"] if item["target"] == target), None)
    if entry is None:
        return None, {}, ["The target has no baseline comparison."], []
    load = entry.get("load_test") or {}
    point = next((row for row in load.get("points", [])
                  if all((row.get(side) or {}).get("id") == point_id for side in ("baseline", "current"))), None)
    baseline = {"status": entry["status"], "reason": entry["summary"], "point": point}
    warnings = []
    if point is None:
        reasons = list(entry["reasons"]) or ["The selected Load point did not match in the baseline comparison."]
    elif point["acceptance_change"] == states.LOAD_ACCEPTANCE_WORK_CHANGED:
        reasons = [point["reason"]]
    else:
        current = _load_records(b, target, point_id)
        work_reason, mix_changed = _load_work_comparison(current, _load_records(a, target, point_id))
        reasons = [work_reason] if work_reason else []
        if mix_changed:
            reasons.append("The request mix differs by more than 10 percentage points.")
        if not reasons:
            warnings.extend(_work_warnings(entry, point_id, {row.load_point.get("shape") for row in current}))
    return sanitize(baseline, bounded=False), sanitize(entry["identity_changes"], bounded=False), reasons, warnings


def _same_samples(current, previous):
    return (not current and not previous) or not any(_load_work_comparison(current, previous))


def _scheduled_work_warnings(samples, threshold, scope):
    # Scheduled arrivals have no baseline timing rows. Check their observed
    # work directly, using the baseline threshold and only complete samples.
    if all(r.input_tokens is not None for rows in samples for r in rows) and _input_work_changed(
            *samples, threshold, include_tail=True):
        yield f"Observed input work differs{scope}. This can affect first answer and completion timing."
    output = [_output_work(rows, check="load") for rows in samples]
    if any(work["reported_token_samples"] != work["valid_completions"] for work in output):
        for work in output:
            work["reported_output_tokens_p50"] = None
    if _different_output_work(*output, threshold):
        yield f"Generated output lengths differ{scope}. This can affect completion timing and rates."


def _sample_differences(a, b, previous, current, threshold, warnings):
    # A failed request still counts toward delivery, but contributes no answer
    # timing. Match the samples actually used for each family of measurements.
    rows = (current, previous)
    valid = [[r for r in side if request_outcome(r) == "ok"] for side in rows]
    # The full request mix already passed the baseline work check.
    answers_match = all(len(ok) == len(side) for ok, side in zip(valid, rows)) or _same_samples(*valid)
    lengths_match = all(obs["counts"]["completed"] == obs["counts"]["recorded"] for obs in (a, b))
    if not lengths_match:
        lengths_match = _same_samples(*([r for r in side if r.status == "completed"] for side in rows))
    if not answers_match:
        warnings.append("The valid responses cover different work. Timing and correctness differences "
                        "are unavailable for the point and affected groups.")
    if not lengths_match:
        warnings.append("Completed requests cover different work. Answer length differences are unavailable.")
    if any(obs["coverage"]["output_tokens_known"] != obs["counts"]["completed"] for obs in (a, b)):
        lengths_match = False
        warnings.append("Missing output token counts prevent comparing answer lengths.")

    groups = {group["shape"]: group for group in b["groups"]}
    changes = {}
    for group in a["groups"]:
        shape = group["shape"]
        samples = [[r for r in rows if r.load_point["shape"] == shape] for rows in valid]
        comparable = answers_match or _same_samples(*samples)
        changes[shape] = _deltas(group, groups[shape], comparable_answers=comparable)
        if comparable and any(r.traffic_rate_rps is not None for side in samples for r in side):
            scope = f" for {load_shape_label(shape)}" if len(groups) > 1 and shape in SHAPES else ""
            warnings.extend(_scheduled_work_warnings(samples, threshold, scope))
    return dict(deltas=_deltas(a, b, comparable_answers=answers_match), group_deltas=changes,
                repeatability=_repeatability(a, b, comparable_lengths=lengths_match))


def _compare_pair(order, a, b, target, point_id):
    a_side, a_report, a_issues = a
    b_side, b_report, b_issues = b
    pair = dict(order=order, a=a_side, b=b_side, status="invalid", reasons=[], warnings=[],
                baseline=None, deployment_differences=None, identity_changes={}, deltas=None,
                repeatability=None, group_deltas=None)
    reasons, warnings = pair["reasons"], pair["warnings"]
    for side, issues in (("A", a_issues), ("B", b_issues)):
        reasons.extend(f"{side}: {issue}" for issue in issues)
    if order not in _ORDERS:
        reasons.append(f"Unrecognized pair order {order!r}. Use AB or BA.")
    if a_report is None or b_report is None:
        return pair

    if intervals := _recorded_intervals(a_report, b_report):
        first, second = intervals if order == "AB" else intervals[::-1]
        if order in _ORDERS and not (first[0] <= first[1] <= second[0] <= second[1]):
            reasons.append("Saved run timestamps overlap or contradict the declared order.")
    else:
        warnings.append("Saved timestamps do not verify the declared order.")

    deployment_a, deployment_b = (
        _target_observations(run, target).get("deployment")
        for run in (a_report, b_report))
    try:
        differences = deployment_diff(deployment_b, deployment_a)
    except (KeyError, TypeError, AttributeError, ValueError):
        warnings.append("Saved deployment evidence is invalid.")
        differences = deployment_diff(None, None)
    pair["deployment_differences"] = sanitize(differences, bounded=False)
    if differences["launch_comparison"]["status"] == "unverified":
        warnings.append("The declared launch setting change could not be verified.")
    if differences["confounded"]:
        warnings.append("Deployment evidence shows changes beyond the declared change.")
    if not deployment_a or not deployment_b or differences["unknown_fields"]:
        warnings.append("Deployment evidence is incomplete.")
    if any(row["change"] != "no_observed_change" for row in differences["fields"]) and not differences["intended_change"]:
        warnings.append("Deployment evidence changed without a declared setting change.")

    config_a, config_b = (_mapping(run.manifest.get("config")) for run in (a_report, b_report))
    if any("proxy" not in cfg or (cfg["proxy"] is not None and not isinstance(cfg["proxy"], str))
           for cfg in (config_a, config_b)):
        reasons.append("The recorded inference proxy settings are unavailable.")
    elif config_a["proxy"] != config_b["proxy"]:
        reasons.append("The recorded inference proxy settings differ.")
    a_obs, b_obs = a_side["observation"], b_side["observation"]
    if a_obs is not None and b_obs is not None:
        if a_obs["condition"] != b_obs["condition"]:
            reasons.append("The selected Load conditions differ.")
        if a_obs.get("criteria") != b_obs.get("criteria"):
            reasons.append("The selected Load acceptance criteria differ.")
        try:
            headers_a, probes_a, traffic_a, overlaps_a = _same_endpoint_traffic(
                a_report, config_a, target, point_id, a_obs["window"])
            headers_b, probes_b, traffic_b, overlaps_b = _same_endpoint_traffic(
                b_report, config_b, target, point_id, b_obs["window"])
            same_traffic = _traffic_matches(traffic_a, traffic_b)
        except (KeyError, TypeError, ValueError, OverflowError):
            reasons.append("Traffic at the selected endpoint could not be established. "
                           "Rerun with complete request counts and timing evidence.")
        else:
            if headers_a != headers_b:
                reasons.append("Inference header bindings differ for the selected target.")
            elif not same_traffic:
                reasons.append("Traffic at the selected endpoint differs before or during the Load window.")
            elif overlaps_a != overlaps_b:
                reasons.append("The share of measured requests that overlap competing traffic differs.")
            elif probes_a != probes_b:
                reasons.append("Inference preflight traffic at the selected endpoint differs.")
    if (config_a.get("restart_target") == target) != (config_b.get("restart_target") == target):
        reasons.append("The selected target's restart preparation differs.")
    if (a_obs is not None and b_obs is not None and a_report.run_id != b_report.run_id
            and not any(run.observations.get("interrupted") for run in (a_report, b_report))):
        try:
            pair["baseline"], pair["identity_changes"], compatibility, work_warnings = _comparison(
                a_report, b_report, target, point_id)
        except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
            reasons.append("Saved report metadata is invalid for the baseline comparison.")
        else:
            reasons.extend(compatibility)
            warnings.extend(work_warnings)
            if pair["identity_changes"]:
                warnings.append("Recorded target identity fields differ.")
    if reasons:
        return pair

    a_shapes, b_shapes = ({group["shape"] for group in obs["groups"]} for obs in (a_obs, b_obs))
    if a_shapes != b_shapes:
        reasons.append("The selected Load result groups differ.")
        return pair
    try:
        differences = _sample_differences(
            a_obs, b_obs, _load_records(a_report, target, point_id), _load_records(b_report, target, point_id),
            float(config_b.get("limits", {}).get("regression_percent", 20)), warnings)
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
        reasons.append("Saved Load samples could not be compared.")
        return pair
    pair.update(status="matched", **differences)
    return pair


def _counts(pairs):
    matched = sum(pair["status"] == "matched" for pair in pairs)
    return {"attempted": len(pairs), "matched": matched, "invalid": len(pairs) - matched}


def compare_pairs(pairs: list[tuple[str, str, str]], *, target: str, point_id: str) -> dict:
    """Explain saved pairs for one target and Load point; input paths are always A then B."""
    return compare_saved_pairs(pairs, target=target, point_id=point_id, reader=_read_report)


def compare_saved_pairs(pairs: Iterable[tuple[str, str, str]], *, target: str, point_id: str,
                        reader: Callable[[str], tuple[RunReport | None, str | None]]) -> dict:
    """Assess ordered pairs using the caller's saved report reader."""
    results = []
    for order, a, b in pairs:
        results.append(_compare_pair(order, _assess_side(a, reader, target, point_id),
                                     _assess_side(b, reader, target, point_id), target, point_id))

    # Reject every use, so reordering pair declarations cannot choose the surviving repetition.
    run_counts = Counter(pair[side]["run_id"] for pair in results for side in ("a", "b"))
    for pair in results:
        for side in ("a", "b"):
            run_id = pair[side]["run_id"]
            if run_id and run_counts[run_id] > 1:
                pair["reasons"].append(f"{side.upper()}: Run {run_id!r} appears more than once in the comparison.")
                pair.update(status="invalid", deltas=None, repeatability=None, group_deltas=None)
    return {
        "target": target, "point_id": point_id,
        "delta_direction": "B minus A for rates, correctness and generation pace. A minus B for latency and error rate.",
        "interpretation": "Differences describe the saved pairs. Run-to-run variation and a deployment setting’s effect are unquantified.",
        "pairs": results,
        "summary": {
            **_counts(results),
            "orders": {order: _counts([pair for pair in results if pair["order"] == order]) for order in _ORDERS},
            "metrics": {metric: {"pairs": sum((pair["deltas"] or {}).get(metric) is not None for pair in results)}
                        for metric in (*_HIGHER, *_LOWER)},
        },
    }
