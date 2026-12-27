"""Evaluate the serial First answer criterion on live or saved observations."""

from __future__ import annotations

import hashlib
import json
from sys import float_info
from typing import TypedDict

from . import reason_codes as rc, states
from .check_verdicts import timing_pass
from .models import CURRENT_SCHEMA, CheckResult, Limits, Reason, RequestRecord, RunReport
from .request_outcome import preparation_failure_reason, request_outcome
from .stats import percentile
from .timing import exceeded_unfinished, qualified_violations, qualify

TIMING_MEASUREMENT_VERSION = 4
REASSESSMENT_KEY = "first_answer_reassessment"
REASSESSMENT_VERSION = 2
METRIC = "first_output_ms"
FIRST_ANSWER_TIMINGS = (METRIC, "elapsed_ms", "timing_start_ms", "dispatch_ms",
                        "completed_ms", "scheduled_ms", "dispatch_lag_ms")


class FirstAnswerRunFacts(TypedDict):
    unfinished: bool
    unfinished_cause: str | None
    restart_blocker: str | None
    client_error: str | None
    preparation_failure: str | None
    memory_interruption: str | None
    target_abort: str | None


def first_answer_records(target_records: list[RequestRecord]) -> list[RequestRecord]:
    return [r for r in target_records if r.identity is None and "first_output" in r.check_ids
            and r.scenario in {"warm", "generation"}]


def first_answer_preparation_failure(target_records: list[RequestRecord]) -> str | None:
    # Preparation can fail outside the First answer timing cohort.
    return preparation_failure_reason(r for r in target_records if "first_output" in r.check_ids)


def evaluate_first_answer(records: list[RequestRecord], limits: Limits, quality: dict,
                          *, unfinished: bool, restart_blocker: str | None,
                          client_error: str | None, blocker_reason: Reason | None = None) -> tuple[str, str, dict, list[Reason]]:
    outcomes = [(r, request_outcome(r)) for r in records]
    ok = [r for r, outcome in outcomes if outcome == "ok"]
    samples = [r.first_output_ms for r in ok if r.first_output_ms is not None]
    p95 = percentile(samples, .95)
    metrics = {"first_output_p95_ms": p95, "completed": len(ok)}
    if restart_blocker is not None:
        return ("blocked", restart_blocker, metrics,
                rc.lead(blocker_reason, []) if blocker_reason is not None else [])
    if client_error:
        return ("blocked", client_error, metrics,
                rc.lead(blocker_reason, []) if blocker_reason is not None else [])
    if not records:
        if unfinished:
            metrics["reason_code"] = "unfinished"
        return ("inconclusive", "No applicable requests completed within the run budget.", metrics,
                [rc.reason("unfinished") if unfinished else rc.reason("no_applicable_requests_completed")])

    metrics["measured_gap_samples"] = sum(r.measured_stream_gap for r in ok)
    limit = limits.first_output_ms
    if limit is None:
        metrics["reason_code"] = "missing_acceptance_limit"
        return ("inconclusive", timing_pass("first_output", metrics, limits), metrics,
                [rc.reason("missing_acceptance_limit")])

    # A completed-answer p95 and an unfinished accepted request's lower bound
    # are independent ways to establish a violation.
    unfinished_ids = {r.id for r, outcome in outcomes if outcome != "ok"
                      and METRIC in exceeded_unfinished(r, limits)}
    violations = [r.id for r in records if (r.first_output_ms is not None and r.first_output_ms > limit
                  or METRIC in exceeded_unfinished(r, limits))]
    if p95 is not None and p95 <= limit:
        violations = [identifier for identifier in violations if identifier in unfinished_ids]
    assessed_limits = limits.model_copy(update={"latency_ms": None, "stream_gap_ms": None,
                                               "min_output_tokens_per_second": None})
    qualified = qualified_violations(records, assessed_limits, quality, unfinished=True)
    affected = set(quality["affected_metrics"].get(METRIC, []))
    # Use a favorable lower bound without dropping affected samples from the cohort.
    best_case_p95 = percentile([0 if r.id in affected else r.first_output_ms
                                for r in ok if r.first_output_ms is not None], .95)
    if best_case_p95 is None or best_case_p95 <= limit:
        qualified = [identifier for identifier in qualified if identifier in unfinished_ids]
    delayed = quality["status"] == "client_delayed"
    if qualified:
        metrics["violations"] = qualified
        return ("fail", "Observed request timing exceeded a configured limit without overlapping client scheduling delay.",
                metrics, [rc.reason("timing_limit_exceeded", violations=len(qualified), qualified=True)])
    if violations and delayed:
        metrics.update(reason_code="client_delayed", unattributed_timing_violations=violations)
        return ("inconclusive", "Client scheduling delay prevents attributing observed timing violations to the endpoint.",
                metrics, [rc.reason("client_delayed", violations=len(violations))])
    if violations:
        metrics["violations"] = violations
        return ("fail", "Observed request timing exceeded a configured limit.", metrics,
                [rc.reason("timing_limit_exceeded", violations=len(violations), qualified=False)])
    if delayed or len(ok) < limits.min_samples:
        metrics["reason_code"] = "client_delayed" if delayed else "insufficient_timing_samples"
        return ("inconclusive", "Timing has too few successful samples or overlapping client scheduling delay.", metrics,
                [rc.reason("client_delayed") if delayed else
                 rc.reason("too_few_samples", completed=len(ok), required=limits.min_samples)])
    if spent := sum(outcome == "budget_exhausted" for _, outcome in outcomes):
        return ("inconclusive", "Reasoning exhausted the output budget before an answer.", metrics,
                [rc.reason("reasoning_budget_exhausted", count=spent)])
    if len(samples) != len(ok):
        return ("inconclusive", "Useful first-output timing unavailable for some responses.", metrics,
                [rc.reason("missing_timing")])
    if unfinished:
        metrics["reason_code"] = "unfinished"
        return ("inconclusive", "This check was unfinished when a run budget or stop condition was reached.", metrics,
                [rc.reason("unfinished")])
    return "pass", timing_pass("first_output", metrics, limits), metrics, []


def passing_blocker(status: str, *blockers: str | None) -> str | None:
    """Apply ordered final blockers only to a result that could otherwise pass."""
    return next((reason for reason in blockers if reason), None) if status == "pass" else None


def first_answer_assessment_reason(status: str, summary: str, reason_code: str | None,
                                   facts: FirstAnswerRunFacts) -> str:
    if (status == "inconclusive" and facts["unfinished"] and facts["unfinished_cause"]
            and reason_code in {"unfinished", "insufficient_timing_samples"}):
        return f"{summary} {facts['unfinished_cause'].rstrip('.')}."
    return summary


# The leading verdict reason, as (code, stop_kind), that explains each stop somebody asked for.
_REQUESTED_STOP_REASONS = {states.STOP_CANCELLED_BY_USER: ("run_stopped_by_user", None),
                           states.STOP_SHUTDOWN: ("run_stopped", states.STOP_KIND_SHUTDOWN)}


def validate_requested_stop(check: CheckResult, facts: FirstAnswerRunFacts) -> None:
    lead = (check.reasons[0].code, check.reasons[0].params.get("stop_kind")) if check.reasons else None
    if (check.status == "inconclusive" and facts["unfinished"]
            and facts["unfinished_cause"] in states.STOP_REQUEST_REASONS
            and check.metrics.get("reason_code") in ("unfinished", "insufficient_timing_samples", "cancelled")
            and (lead != _REQUESTED_STOP_REASONS[facts["unfinished_cause"]]
                 or check.finding_summary != check.summary)):
        raise ValueError("Missing or inconsistent stop explanation. Rerun the check.")


def reassessment_health(health: dict) -> dict:
    """Keep the original scheduling snapshot, excluding GC diagnostics added after evaluation."""
    return {key: value for key, value in health.items()
            if key not in {"gc_pause_count", "gc_pause_total_ms", "gc_pause_max_ms"}}


def unique_evidence_ids(records: list[RequestRecord], requests: list[RequestRecord]) -> bool:
    """Evidence links must resolve once across the whole report, including other targets."""
    ids = {r.id for r in records}
    return len(ids) == len(records) and sum(r.id in ids for r in requests) == len(ids)


def first_answer_inputs(records: list[RequestRecord], facts: FirstAnswerRunFacts,
                        limit: float | None, min_samples: int, health: dict, threshold: float,
                        published_reason: str, *, run_id: str, target: str) -> str:
    """Bind adjudication inputs even when a change would leave the original verdict unchanged."""
    measurements = [(r.id, r.scenario, request_outcome(r), r.status, r.valid, r.http_status, [
        None if (value := getattr(r, field)) is None else float(value) for field in FIRST_ANSWER_TIMINGS
    ]) for r in records]
    payload = (REASSESSMENT_VERSION, run_id, target, measurements, facts,
               None if limit is None else float(limit), min_samples, reassessment_health(health),
               float(threshold), published_reason)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
                          .encode()).hexdigest()


def _valid_limit(limit: object) -> bool:
    return type(limit) in {int, float} and 0 < limit <= float_info.max


def _same_metric(measured: object, saved: object) -> bool:
    # A duration can be written as an integer. Counts and flags must retain their types.
    return measured == saved and (type(measured) is type(saved) or
                                  type(measured) is float and type(saved) is int)


def _unavailable(reason: str) -> ValueError:
    return ValueError(f"{reason}.")


def recheck_first_answer(report: RunReport, *, target: str | None,
                         first_output_ms: float) -> dict:
    """Reproduce one target's First answer result and apply a different limit."""
    if not _valid_limit(first_output_ms):
        raise ValueError("First answer limit must be a finite positive number of milliseconds.")
    if report.observations.get("interrupted") or not report.finished_at.strip():
        raise _unavailable("a recovered journal or unfinished report cannot establish a finalized First answer result")
    if report._source_schema != CURRENT_SCHEMA or report.schema_version != CURRENT_SCHEMA:
        raise _unavailable("unsupported source report schema")
    manifest = report.manifest
    if (type(manifest.get("timing_measurement_version")) is not int
            or manifest["timing_measurement_version"] != TIMING_MEASUREMENT_VERSION
            or type(manifest.get("outcome_counting_version")) is not int
            or manifest["outcome_counting_version"] != states.OUTCOME_COUNTING_VERSION):
        raise _unavailable("unsupported timing or request-outcome semantics")
    config = manifest.get("config")
    target_config = config.get("targets") if isinstance(config, dict) else None
    if not isinstance(target_config, list) or not target_config:
        raise _unavailable("the saved target configuration is missing or incompatible")
    targets = [row["name"] for row in target_config if isinstance(row, dict) and isinstance(row.get("name"), str)]
    if target is None:
        if len(targets) != 1:
            raise _unavailable("select a target with --target when the run has multiple targets")
        target = targets[0]
    if targets.count(target) != 1:
        raise _unavailable(f"target {target!r} is missing or ambiguous")
    selected = config.get("checks")
    checks = [c for c in report.checks if c.target == target and c.id == "first_output"]
    if (not isinstance(selected, list) or selected.count("first_output") != 1
            or len(checks) != 1 or not checks[0].required or checks[0].status == "skipped"):
        raise _unavailable(f"no unique selected First answer check for target {target!r}")
    check = checks[0]
    saved = check.metrics.get(REASSESSMENT_KEY)
    version = saved.get("version") if isinstance(saved, dict) else None
    if type(version) is not int or version != REASSESSMENT_VERSION:
        raise _unavailable("report lacks compatible First answer completion facts. Rerun First answer")
    facts = saved.get("completion")
    if (not isinstance(facts, dict) or facts.keys() != FirstAnswerRunFacts.__required_keys__
            or type(facts["unfinished"]) is not bool
            or any(value is not None and not isinstance(value, str) for key, value in facts.items()
                   if key != "unfinished")):
        raise _unavailable("First answer completion facts are incomplete or invalid")
    target_records = [r for r in report.requests if r.target == target]
    records = first_answer_records(target_records)
    ids = [r.id for r in records]
    if ids != check.evidence_ids or not unique_evidence_ids(records, report.requests):
        raise _unavailable("recorded First answer evidence membership is missing or incompatible")
    if (target, check.id) in report._invalid_reassessment_inputs:
        raise _unavailable("recorded First answer selection or measurements are missing or incompatible")
    if first_answer_preparation_failure(target_records) != facts["preparation_failure"]:
        raise _unavailable("required preparation evidence is missing or incompatible")
    effective = manifest.get("effective_checks")
    first_output = effective.get("first_output") if isinstance(effective, dict) else None
    original = first_output.get("limits") if isinstance(first_output, dict) else None
    if (not isinstance(original, dict) or "first_output_ms" not in original
            or (original["first_output_ms"] is not None and not _valid_limit(original["first_output_ms"]))
            or type(original.get("min_samples")) is not int or original["min_samples"] < 2):
        raise _unavailable("the original effective First answer limits are missing or invalid")
    saved_quality = check.metrics.get("timing_quality")
    health = report.observations.get("client_timing_health")
    threshold = saved_quality.get("threshold_ms") if isinstance(saved_quality, dict) else None
    if not isinstance(health, dict) or not _valid_limit(threshold):
        raise _unavailable("recorded timing reliability is missing or incompatible")
    published_reason = check.finding_summary or check.summary
    try:
        intact_evidence = first_answer_inputs(records, facts, original["first_output_ms"],
            original["min_samples"], health, threshold, published_reason,
            run_id=report.run_id, target=target) == saved.get("inputs_sha256")
    except (TypeError, ValueError):
        intact_evidence = False
    if not intact_evidence:
        raise _unavailable("required request evidence or evaluation inputs are missing or incompatible")
    cohort_count = sum(request_outcome(r) == "ok" and r.first_output_ms is not None for r in records)

    def evaluate(limit: float | None, *, precise_reason: bool = False) -> tuple[dict, dict, dict]:
        quality = qualify(records, health, threshold, (METRIC,) if limit is not None else ())
        limits = Limits(first_output_ms=limit, min_samples=original["min_samples"])
        status, reason, metrics, _ = evaluate_first_answer(records, limits, quality,
            unfinished=facts["unfinished"], restart_blocker=facts["restart_blocker"], client_error=facts["client_error"])
        if blocker := passing_blocker(status, facts["preparation_failure"], facts["memory_interruption"], facts["target_abort"]):
            status, reason = "inconclusive", blocker
            if facts["preparation_failure"]:
                metrics["reason_code"] = "not_dispatched"
        if precise_reason and status == "pass":
            reason = timing_pass("first_output", metrics, limits, precise=True)
        reason = first_answer_assessment_reason(status, reason, metrics.get("reason_code"), facts)
        return {"limit_ms": limit, "p95_ms": metrics["first_output_p95_ms"], "eligible_count": cohort_count,
                "status": status, "reason": reason, "evidence_ids": list(ids)}, metrics, quality

    old, old_metrics, old_quality = evaluate(original["first_output_ms"])
    if (old_quality.get("scope") != "request_intervals" or old_quality.keys() != saved_quality.keys()
            or any(not _same_metric(value, saved_quality[key]) for key, value in old_quality.items())
            or old["status"] != check.status or old["reason"] != saved.get("reason")
            or "first_output_p95_ms" not in check.metrics
            or any(not _same_metric(old_metrics.get(key), check.metrics.get(key)) for key in
                   ("first_output_p95_ms", "completed", "reason_code", "violations", "unattributed_timing_violations"))):
        raise _unavailable("saved evidence does not reproduce the original First answer result")
    validate_requested_stop(check, facts)
    revised, _, _ = evaluate(float(first_output_ms), precise_reason=first_output_ms != old["limit_ms"])
    if (revised["status"], revised["reason"]) == (old["status"], old["reason"]) and (
            revised["limit_ms"] == old["limit_ms"] or revised["status"] in {"inconclusive", "blocked"}):
        revised["reason"] = published_reason
    old["reason"] = published_reason
    return {"run_id": report.run_id, "target": target, "original": old, "revised": revised}
