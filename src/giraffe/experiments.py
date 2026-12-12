"""Compare independent saved Load pairs without promoting a configuration."""

from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime
import json
import math
from pathlib import Path

from pydantic import ValidationError

from . import states
from .analysis_wire import validate_experiment_side
from .cli_parser import load_report
from .deployment import deployment_diff, sanitize
from .load_observations import observe_load
from .models import RunReport
from .performance import SPEC_DECODE_ROWS
from .reporting import (
    _LOAD_POINT_FIELDS, _acceptance_status, _load_work_comparison, _recorded_url, compare_baseline,
)
from .telemetry import derive_server_metrics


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
    else:
        issues.extend(side["observation"]["issues"])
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


def _same_endpoint_traffic(report, config, target, window):
    """Compare work sent before or during this Load window on the same endpoint."""
    def origin(url):
        if url is None:
            return None
        try:
            return url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80)
        except ValueError:
            return None

    targets = {_mapping(item).get("name"): _mapping(item) for item in config.get("targets") or []}
    endpoint = origin(_recorded_url(targets.get(target, {}).get("url")))
    peers = {}
    for name, peer in targets.items():
        if name == target:
            continue
        url = _recorded_url(peer.get("url"))
        peer_endpoint = origin(url)
        if endpoint is None or peer_endpoint is None or peer_endpoint == endpoint:
            peers[name] = (peer, url, peer_endpoint)
    if not peers:
        return Counter()

    start, seconds = window["sending_start_ms"], window["observation_seconds"]
    end = start + seconds * 1000 if start is not None and seconds is not None else None
    work = Counter()
    for record in report.requests:
        if record.target not in peers or record.sent is False:
            continue
        dispatch, completion = record.dispatch_ms, record.completed_ms
        if end is None or dispatch is None or not math.isfinite(dispatch):
            return None
        if dispatch >= end:
            continue
        if endpoint is None or peers[record.target][2] is None or record.sent is None:
            return None
        if dispatch < start and (completion is None or not math.isfinite(completion)):
            return None
        phase = "before" if completion is not None and completion <= start else "overlapping"
        peer, url, _ = peers[record.target]
        point = _mapping(record.load_point)
        load = json.dumps({field: point.get(field) for field in _LOAD_POINT_FIELDS}, sort_keys=True)
        work[(phase, record.target, url.path, peer.get("model"), record.scenario, load, record.fixture_id,
              record.input_chars, record.requested_max_tokens, record.request_timeout_seconds, record.stream)] += 1
    return work


def _delta(a, b):
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (a, b)):
        return None
    return b - a


def _deltas(a, b):
    def value(observation, path):
        section, key = path
        return observation[section].get(key)

    changes = {name: _delta(value(a, path), value(b, path)) for name, path in _HIGHER.items()}
    changes.update({name: _delta(value(b, path), value(a, path)) for name, path in _LOWER.items()})
    # The raw correct fraction remains visible, with its scored fraction. Comparing
    # partially scored cohorts would treat unknown correctness as observed.
    if any(side["coverage"]["score_fraction"] != 1 for side in (a, b)):
        changes["correct_fraction"] = None
    if any(side["goodput"]["state"] != "measured" for side in (a, b)):
        changes["correct_work_per_second"] = None
    # Generation pace depends on the subset with token and stream timing evidence.
    if any(side["generation"]["count"] != side["counts"]["valid"]
           or side["coverage"]["generation_timing_qualified"] is not True for side in (a, b)):
        changes["generation_p50_tokens_per_second"] = changes["generation_p95_tokens_per_second"] = None
    return changes


def _repeatability(a, b):
    return {
        "delta_direction": "B minus A",
        "counts": {name: _delta(before, b["counts"].get(name)) for name, before in a["counts"].items()},
        "window": {name: _delta(a["window"].get(name), b["window"].get(name)) for name in (
            "sending_seconds", "drain_seconds", "observation_seconds", "completed_during_drain")},
        "output_tokens": {name: _delta(a["lengths"]["output_tokens"].get(name),
                                       b["lengths"]["output_tokens"].get(name))
                          for name in ("count", "mean", "p50", "p95")},
    }


def _comparison(a, b, target, point_id):
    compared = compare_baseline(b, a).baseline
    entry = next((item for item in compared["targets"] if item["target"] == target), None)
    if entry is None:
        return None, {}, ["The target has no baseline comparison."]
    load = entry.get("load_test") or {}
    point = next((row for row in load.get("points", [])
                  if all((row.get(side) or {}).get("id") == point_id for side in ("baseline", "current"))), None)
    baseline = {"status": entry["status"], "reason": entry["summary"], "point": point}
    if point is None:
        reasons = list(entry["reasons"]) or ["The selected Load point did not match in the baseline comparison."]
    elif point["acceptance_change"] == states.LOAD_ACCEPTANCE_WORK_CHANGED:
        reasons = [point["reason"]]
    else:
        work_reason, mix_changed = _load_work_comparison(
            _load_records(b, target, point_id), _load_records(a, target, point_id))
        reasons = [work_reason] if work_reason else []
        if mix_changed:
            reasons.append("The request mix differs by more than 10 percentage points.")
    return sanitize(baseline, bounded=False), sanitize(entry["identity_changes"], bounded=False), reasons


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
    a_obs, b_obs = a_side["observation"], b_side["observation"]
    if a_obs is not None and b_obs is not None:
        if a_obs["condition"] != b_obs["condition"]:
            reasons.append("The selected Load conditions differ.")
        if a_obs.get("criteria") != b_obs.get("criteria"):
            reasons.append("The selected Load acceptance criteria differ.")
        try:
            traffic_a = _same_endpoint_traffic(a_report, config_a, target, a_obs["window"])
            traffic_b = _same_endpoint_traffic(b_report, config_b, target, b_obs["window"])
        except (KeyError, TypeError, ValueError, OverflowError):
            traffic_a = traffic_b = None
        if traffic_a is None or traffic_b is None:
            reasons.append("Traffic from other targets at the selected endpoint could not be established.")
        elif traffic_a != traffic_b:
            reasons.append("Traffic from other targets at the selected endpoint differs before or during the Load window.")
    if (config_a.get("restart_target") == target) != (config_b.get("restart_target") == target):
        reasons.append("The selected target's restart preparation differs.")
    if (a_obs is not None and b_obs is not None and a_report.run_id != b_report.run_id
            and not any(run.observations.get("interrupted") for run in (a_report, b_report))):
        try:
            pair["baseline"], pair["identity_changes"], compatibility = _comparison(
                a_report, b_report, target, point_id)
        except (KeyError, TypeError, AttributeError, ValueError):
            reasons.append("Saved report metadata is invalid for the baseline comparison.")
        else:
            reasons.extend(compatibility)
            if pair["identity_changes"]:
                warnings.append("Recorded target identity fields differ.")
    if reasons:
        return pair

    a_groups, b_groups = ({group["shape"]: group for group in obs["groups"]} for obs in (a_obs, b_obs))
    if a_groups.keys() != b_groups.keys():
        reasons.append("The selected Load result groups differ.")
        return pair
    pair.update(status="matched", deltas=_deltas(a_obs, b_obs), repeatability=_repeatability(a_obs, b_obs),
                group_deltas={shape: _deltas(group, b_groups[shape]) for shape, group in a_groups.items()})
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
