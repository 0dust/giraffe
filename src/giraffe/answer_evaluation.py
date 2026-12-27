"""Evaluate known answers and reassess retained built-in correctness evidence."""

from __future__ import annotations

import hashlib
import json
from sys import float_info
from typing import TypedDict

from . import reason_codes as rc, states
from .check_verdicts import correctness_sentence
from .first_answer import (FIRST_ANSWER_TIMINGS, REASSESSMENT_KEY, TIMING_MEASUREMENT_VERSION,
                           FirstAnswerRunFacts, passing_blocker,
                           reassessment_health, unique_evidence_ids, validate_requested_stop)
from .fixtures import without_answer_excerpts
from .models import CURRENT_SCHEMA, Limits, Reason, RequestRecord, RunReport
from .overlap import MIN_OVERLAP_MS, NEEDS_STREAM, max_evidenced_overlap, output_timing_complete, peak_evidenced_concurrency
from .pack_results import CACHE_NOTE, describe_pack_passes, observed_pack_traffic, pack_error_sentence, pack_overlap_missing, pack_verdict_text
from .request_outcome import preparation_failure_reason, request_outcome
from .response_evaluation import ordinary_check_records, ordinary_response_records
from .stats import cannot_meet_correctness

CORRECTNESS_REASSESSMENT_KEY = "correctness_reassessment"
_REASSESSMENT_VERSION = 1
_BUILTIN_SCOPE = "built_in"
_COUNT_KEYS = ("attempted", "completed", "scored", "correct")
_INTERRUPTION_KEYS = FirstAnswerRunFacts.__required_keys__


class CorrectnessExecution(TypedDict):
    stream: bool
    concurrency: int
    parallelism_requested: bool
    evidenced_overlap: int
    unfinished_at_evaluation: bool


def correctness_records(target_records: list[RequestRecord]) -> list[RequestRecord]:
    return ordinary_check_records(ordinary_response_records(target_records), "correctness")


def correctness_preparation_failure(records: list[RequestRecord]) -> str | None:
    return preparation_failure_reason(r for r in records if "correctness" in r.check_ids)


def select_answer_records(check_id: str, target_records: list[RequestRecord], *, pack_active: bool) -> list[RequestRecord]:
    if check_id == "correctness" and pack_active:
        return [r for r in target_records if r.scenario in {"pack_control", "pack_loaded"} or r.load_point]
    if check_id == "correctness":
        return correctness_records(target_records)
    return ordinary_check_records(ordinary_response_records(target_records), check_id)


def answer_counts(records: list[RequestRecord]) -> dict:
    outcomes = [request_outcome(r) for r in records]
    return {"attempted": len(records), "completed": outcomes.count("ok"),
            "scored": sum(r.score is not None for r in records),
            "correct": sum(r.score is True for r in records), "cancelled": outcomes.count("cancelled")}


def evaluate_answer_counts(counts: dict, limits: Limits, *, concurrency: int, stream: bool,
                           parallelism_requested: bool, evidenced_overlap: int, unfinished: bool,
                           restart_blocker: str | None, client_error: str | None,
                           pack_active: bool = False, scoring_disabled: bool = False,
                           precise_reason: bool = False) -> tuple[str, str, dict, list[Reason]]:
    """Shared correctness and JSON criteria, without excerpts or transport diagnostics."""
    metrics = {key: counts[key] for key in _COUNT_KEYS}
    # Only saved reassessment supplies these text-only blockers. Live finalization owns their reasons.
    if restart_blocker is not None:
        return "blocked", restart_blocker, metrics, []
    if client_error:
        return "blocked", client_error, metrics, []
    attempted, completed, scored, correct = (counts[key] for key in _COUNT_KEYS)
    if not attempted:
        why = [rc.reason("no_applicable_requests_completed")]
        if unfinished:
            metrics["reason_code"] = "unfinished"
            why = [rc.reason("unfinished")]
        return "inconclusive", "No applicable requests completed within the run budget.", metrics, why

    metrics["accuracy"] = correct / scored if scored else None
    if not pack_active:
        metrics.update(configured_concurrency=concurrency, evidenced_overlap=evidenced_overlap,
                       evidenced_overlap_capped_at=2)
    complete = scored == completed == attempted and bool(scored)
    lacking_overlap = not pack_active and concurrency > 1 and evidenced_overlap < 2 and complete
    sentence = correctness_sentence(correct, scored, limits.min_correctness, precise=precise_reason)
    accuracy_fails = cannot_meet_correctness(counts, limits.min_correctness)
    if lacking_overlap and not parallelism_requested:
        metrics["concurrency_evidence"] = "not observed — server concurrency is unverified"
    if accuracy_fails:
        why = [rc.reason(
            "correctness_below_limit", correct=correct, scored=scored, min_correctness=limits.min_correctness)]
        return "fail", sentence + ".", metrics, why
    if lacking_overlap and parallelism_requested:
        metrics["reason_code"] = "missing_concurrent_answers"
        qualification = (f"; {NEEDS_STREAM}." if not stream else
                         " (client overlap alone does not show server concurrency).")
        why = [rc.reason("missing_concurrent_answers", stream=stream, configured_concurrency=concurrency,
                         evidenced_overlap=evidenced_overlap)]
        return "inconclusive", ("Known-answer checks were not shown to run concurrently: recorded timing did not show a scored "
                                "answer's streamed response overlapping another outside client scheduling delays" + qualification
                                + " Server concurrency is unverified."), metrics, why
    if scoring_disabled:
        metrics["reason_code"] = "scoring_disabled"
        why = [rc.reason("scoring_disabled")]
        return "inconclusive", "Some request-pack cases have scoring disabled; answer correctness cannot be established.", metrics, why
    if completed != attempted or scored < completed or not scored:
        if counts["cancelled"]:
            metrics["reason_code"] = "cancelled"
            why = [rc.reason("cancelled", cancelled=counts["cancelled"])]
        else:
            why = [rc.reason("missing_judgments", scored=scored, attempted=attempted, completed=completed)]
        return "inconclusive", "Some fixtures have no complete, locally scored answer.", metrics, why
    if unfinished:
        metrics["reason_code"] = "unfinished"
        why = [rc.reason("unfinished")]
        return "inconclusive", "This check was unfinished when a run budget or stop condition was reached.", metrics, why
    sentence += "."
    if not pack_active and concurrency > 1 and evidenced_overlap >= 2:
        sentence += " Answers were checked while requests overlapped."
    return "pass", sentence, metrics, []


def evaluate_correctness(records: list[RequestRecord], limits: Limits, *, concurrency: int, stream: bool,
                         parallelism_requested: bool, evidenced_overlap: int, unfinished: bool,
                         restart_blocker: str | None, client_error: str | None,
                         precise_reason: bool = False) -> tuple[str, str, dict]:
    status, reason, metrics, _ = evaluate_answer_counts(
        answer_counts(records), limits, concurrency=concurrency, stream=stream,
        parallelism_requested=parallelism_requested, evidenced_overlap=evidenced_overlap,
        unfinished=unfinished, restart_blocker=restart_blocker, client_error=client_error, precise_reason=precise_reason)
    return status, reason, metrics


def evaluate_pack(target_records, specs, limits, concurrency, delays, *,
                  preview, use_load, request_stats) -> tuple[dict, list[Reason]]:
    quiet = [r for r in target_records if r.scenario == "pack_control"]
    cases = []
    control_error = control_miss = False
    for spec in specs:
        records = [r for r in quiet if r.fixture_id == spec.fixture_id]
        outcomes = [(r, request_outcome(r)) for r in records]
        valid = [r for r, outcome in outcomes if outcome == "ok"]
        scored = [r for r in valid if r.score is not None]
        errored = any(outcome in states.REQUEST_OUTCOME_ERRORS for _, outcome in outcomes)
        missed = any(r.score is False for r in scored)
        control_error |= errored
        control_miss |= missed
        failed = errored or missed
        preparation_reason = preparation_failure_reason(records)
        status = "fail" if failed else "pass" if scored and not preparation_reason else "inconclusive"
        cases.append({"case_id": spec.workload["case_id"], "quiet": {
            "planned": 1, "offered": len(records), "started": len(records),
            "valid": len(valid), "scored": len(scored),
            "correct": sum(r.score is True for r in scored),
            "errors": sum(outcome in states.REQUEST_OUTCOME_ERRORS for _, outcome in outcomes), "status": status,
            **({"reason": preparation_reason} if preparation_reason and not failed else {}),
        }})
    for case, spec in zip(cases, specs, strict=True):
        loaded = [r for r in target_records if r.fixture_id == spec.fixture_id
                  and (r.scenario == "pack_loaded" or bool(r.load_point))]
        stats = request_stats(loaded)
        accuracy = stats["correct"] / stats["scored"] if stats["scored"] else None
        failed = cannot_meet_correctness(stats, limits.min_correctness)
        observed = bool(loaded) and all(request_outcome(r) == "ok" and r.score is not None for r in loaded)
        evidenced = max_evidenced_overlap((r for r in loaded if r.score is not None), target_records, delays)
        concurrent = concurrency == 1 or evidenced >= 2
        case["loaded"] = {**stats, "errors": stats["outcome_counts"]["errors"], "accuracy": accuracy, "evidenced_overlap": evidenced, "evidenced_overlap_capped_at": 2,
                          "configured_concurrency": concurrency,
                          "concurrency_reason": None if concurrent else NEEDS_STREAM
                              if not any(r.stream for r in loaded) else "No streamed responses overlapped outside client scheduling delays.",
                          "status": "fail" if failed else "pass" if observed and concurrent else "inconclusive"}
        preparation_reason = preparation_failure_reason(loaded)
        if preparation_reason and case["loaded"]["status"] == "pass":
            case["loaded"].update(status="inconclusive", reason=preparation_reason)
    coverage = bool(cases) and all(case["quiet"]["scored"] >= 1 for case in cases)
    all_scored = all(spec.answer_checked for spec in specs)
    control_status = ("fail" if any(case["quiet"]["status"] == "fail" for case in cases)
                      else "pass" if coverage and all_scored
                          and all(case["quiet"]["status"] == "pass" for case in cases) else "inconclusive")
    loaded_status = ("fail" if any(case["loaded"]["status"] == "fail" for case in cases)
                     else "pass" if cases and all(case["loaded"]["status"] == "pass" for case in cases)
                     else "inconclusive")
    pack = {"control_status": control_status, "loaded_status": loaded_status, "coverage_complete": coverage,
            "all_cases_scored": all_scored, "cases": cases,
            "errors": sum(case["quiet"]["errors"] + case["loaded"]["errors"] for case in cases),
            "workload_note": CACHE_NOTE,
            "unique_effective_requests": preview["unique_effective_requests"],
            "repeated_requests_per_target": preview["repeated_requests_per_target"]}
    describe_pack_passes(pack, target_records, use_load=use_load, concurrency=concurrency)
    control_reasons = []
    if control_error:
        control_reasons.append(rc.reason("requests_failed", phase="pack_serial"))
    if control_miss:
        control_reasons.append(rc.reason("correctness_below_limit", phase="pack_serial"))
    return pack, control_reasons


def pack_verdict(status: str, summary: str, pack: dict, why: list[Reason], control_reasons: list[Reason], *,
                 stream: bool) -> tuple[str, str, list[Reason]]:
    if pack["control_status"] == "fail" and status != "blocked":
        status, summary = "fail", pack_verdict_text(pack, "control_fail")
        why = control_reasons
    elif pack["control_status"] != "pass" and status == "pass":
        status, summary = "inconclusive", pack_verdict_text(pack, "control_incomplete")
        why = [rc.reason("pack_coverage_incomplete", phase="serial")]
    elif pack["loaded_status"] == "fail":
        status, summary = "fail", pack_verdict_text(pack, "repeat_fail")
        why = [rc.reason("correctness_below_limit", phase="pack_repeat")]
    elif pack["loaded_status"] != "pass" and status == "pass":
        status, summary = "inconclusive", pack_verdict_text(pack, "repeat_incomplete")
        why = [rc.reason("missing_concurrent_answers", stream=stream) if pack_overlap_missing(pack)
               else rc.reason("pack_coverage_incomplete", phase="repeat")]
    elif status == "pass":
        summary = pack_verdict_text(pack, "pass")
    else:
        summary += pack_error_sentence(pack)
    return status, summary + observed_pack_traffic(pack), why


def correctness_reason_text(text: str, retention: str) -> str:
    """Apply the summary retention rule to the reason bound into correctness evidence."""
    return without_answer_excerpts(text) if retention == "none" else text


def answer_overlap(records: list[RequestRecord], target_records: list[RequestRecord], health: dict) -> int:
    delays = health["windows"]
    if health["overflow_window"]:
        delays = [*delays, health["overflow_window"]]
    return max_evidenced_overlap((r for r in records if r.score is not None), target_records, delays)


def reply_overlap(records: list[RequestRecord], limit: int, delays) -> dict | None:
    """Peak simultaneous scored answers against the request limit; an observation that never changes a verdict."""
    scored = [r for r in records if r.score is not None]
    if not scored:
        return None
    peak = max(1, peak_evidenced_concurrency(scored, delays))
    complete, reached = output_timing_complete(scored, delays), peak >= limit
    if limit == 1:
        text = "Requests were sent one at a time (limit 1)."
    else:
        measured = f"overlapped for {MIN_OVERLAP_MS} ms or more"  # shorter overlaps are not counted, so do not deny them
        few = f"Only {len(scored)} were scored, so {limit} together could not be observed." if len(scored) < limit else None
        if len(scored) == 1:
            seen = "Only 1 answer was scored, so overlap could not be observed."
        elif not any(r.stream for r in scored):
            seen = "Streaming was off, so whether answers overlapped is unknown."
        elif reached:
            seen = f"{peak} scored answers overlapped at once, reaching the limit."
        elif peak == 1:
            seen = f"No scored answers {measured}." if complete else "Whether any scored answers overlapped is unknown."
        elif complete:
            seen = f"At most {peak} scored answers {measured}. {few or f'{limit} together were not observed.'}"
        else:
            seen = f"At least {peak} scored answers overlapped. {few or f'Whether {limit} overlapped is unknown.'}"
        text = f"Up to {limit} requests were allowed. {seen}"
    return {"limit": limit, "peak": peak, "complete": complete, "reached": reached, "text": text}


def builtin_evidence(records: list[RequestRecord]) -> bool:
    return all(not r.load_point and r.scenario.startswith("correctness_c")
               and r.fixture_id.startswith("correctness.") and r.judgement is None
               and r.workload.get("request_source") in (None, "builtin")
               and r.forbidden_matches is None
               and (r.evaluation is None or (r.evaluation.scorer == "exact"
                                             and r.evaluation.must_not_contain is None))
               for r in records)


def _valid_timings(row: dict, fields: tuple[str, ...]) -> bool:
    return all(key in row and (row[key] is None or
               type(row[key]) in (int, float) and -float_info.max <= row[key] <= float_info.max)
               for key in fields)


def _valid_outcome_fields(row: dict) -> bool:
    return ("http_status" in row and (row["http_status"] is None or type(row["http_status"]) is int)
            and all(type(row.get(key)) is bool for key in ("valid", "intentional")))


def invalid_reassessment_inputs(raw: dict, report: RunReport) -> set[tuple[str, str]]:
    """Remember coercions per target and check without preventing ordinary report reads."""
    keys = {"first_output": REASSESSMENT_KEY, "correctness": CORRECTNESS_REASSESSMENT_KEY}
    evidence = {(c.target, c.id): set(c.evidence_ids) for c in report.checks
                if c.id in keys and keys[c.id] in c.metrics}
    if not evidence:
        return set()
    invalid = {(c["target"], c["id"]) for c in raw.get("checks", []) if isinstance(c, dict)
               and (c["target"], c["id"]) in evidence and c.get("required") is not True}
    for row in raw.get("requests", []):
        if not isinstance(row, dict):
            continue
        first, correctness = (row["target"], "first_output"), (row["target"], "correctness")
        # A tagged preparation failure can block a pass outside the measured cohort.
        if type(row.get("not_dispatched")) is not bool:
            invalid.update(key for key in (first, correctness) if key in evidence and key[1] in row["check_ids"])
        if first in evidence and row["id"] in evidence[first]:
            if not _valid_timings(row, FIRST_ANSWER_TIMINGS) or not _valid_outcome_fields(row):
                invalid.add(first)
        if correctness in evidence:
            # Any request on this target can provide overlap, only selected answers supply scores.
            if type(row.get("stream")) is not bool or not _valid_timings(
                    row, ("timing_start_ms", "first_output_ms", "stream_end_ms")):
                invalid.add(correctness)
            if row["id"] in evidence[correctness] and (
                    "score" not in row or row["score"] is not None and type(row["score"]) is not bool
                    or not _valid_outcome_fields(row)):
                invalid.add(correctness)
    return invalid


def _valid_limit(limit: object) -> bool:
    return type(limit) in {int, float} and 0 <= limit <= 1


def _counts_consistent(records: list[RequestRecord]) -> bool:
    return all((r.score is None or type(r.score) is bool and request_outcome(r) == "ok") for r in records)


def _valid_health(health: object) -> bool:
    if not isinstance(health, dict) or type(health.get("schema_version")) is not int or health["schema_version"] != 1:
        return False
    windows = health.get("windows")
    if not isinstance(windows, list) or "overflow_window" not in health:
        return False
    if health["overflow_window"] is not None:
        windows = [*windows, health["overflow_window"]]
    return all(isinstance(window, dict) and all(
        type(window.get(key)) in {int, float} and -1e308 <= window[key] <= 1e308
        for key in ("start_ms", "end_ms", "lag_ms")) and window["start_ms"] <= window["end_ms"]
        for window in windows)


def _assess(records: list[RequestRecord], limits: Limits, execution: CorrectnessExecution,
            facts: FirstAnswerRunFacts, *, precise_reason: bool = False) -> tuple[str, str, dict]:
    status, reason, metrics = evaluate_correctness(records, limits, concurrency=execution["concurrency"],
        stream=execution["stream"], parallelism_requested=execution["parallelism_requested"],
        evidenced_overlap=execution["evidenced_overlap"], unfinished=execution["unfinished_at_evaluation"],
        restart_blocker=facts["restart_blocker"], client_error=facts["client_error"], precise_reason=precise_reason)
    if blocker := passing_blocker(status, facts["preparation_failure"], facts["memory_interruption"], facts["target_abort"]):
        status, reason = "inconclusive", blocker
        if facts["preparation_failure"]:
            metrics["reason_code"] = "not_dispatched"
    if status == "inconclusive" and facts["unfinished"] and facts["unfinished_cause"] and metrics.get("reason_code") in {
        "unfinished", "cancelled",
    }:
        reason += f" {facts['unfinished_cause'].rstrip('.')}."
    if status != "blocked" and metrics["completed"] < limits.min_samples:
        metrics["low_confidence"] = True
    return status, reason, metrics


def _inputs(report_id: str, target_records: list[RequestRecord], records: list[RequestRecord], saved: dict,
            limits: dict, health: dict, target: str, status: str, published_reason: str) -> str:
    measurements = [(r.id, r.target, r.identity, r.scenario, r.fixture_id, r.load_point, r.check_ids, r.stream,
                     *[None if value is None else float(value)
                       for value in (r.timing_start_ms, r.first_output_ms, r.stream_end_ms)])
                    for r in target_records]
    scores = [(r.id, request_outcome(r), r.status, r.valid, r.http_status, r.score) for r in records]
    payload = (report_id, target, measurements, scores, saved, limits, reassessment_health(health), status, published_reason)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
                          .encode()).hexdigest()


def bind_correctness_reassessment(check, *, run_id: str, target_records: list[RequestRecord], limits: dict,
                                  health: dict, retention: str, stream: bool, concurrency: int,
                                  parallelism_requested: bool, unfinished_at_evaluation: bool,
                                  facts: FirstAnswerRunFacts) -> None:
    records = correctness_records(target_records)
    if not builtin_evidence(records) or not _counts_consistent(records):
        return
    execution: CorrectnessExecution = {"stream": stream, "concurrency": concurrency,
        "parallelism_requested": parallelism_requested, "evidenced_overlap": answer_overlap(records, target_records, health),
        "unfinished_at_evaluation": unfinished_at_evaluation}
    _, reason, _ = _assess(records, Limits.model_validate(limits), execution, facts)
    saved = {"version": _REASSESSMENT_VERSION, "scope": _BUILTIN_SCOPE, "reason": reason,
             "completion": facts, "execution": execution}
    published_reason = correctness_reason_text(check.finding_summary or check.summary, retention)
    saved["inputs_sha256"] = _inputs(run_id, target_records, records, saved, limits, health, check.target,
                                     check.status, published_reason)
    check.metrics[CORRECTNESS_REASSESSMENT_KEY] = saved


def recheck_correctness(report: RunReport, *, target: str | None, min_correctness: float) -> dict:
    """Reproduce a selected built-in Answer correctness result, then change only its minimum."""
    if not _valid_limit(min_correctness):
        raise ValueError("Minimum correctness must be a finite fraction from 0 to 1.")
    if report.observations.get("interrupted") or not report.finished_at.strip():
        raise ValueError("A recovered journal or unfinished report cannot establish a finalized Answer correctness result.")
    if report._source_schema != CURRENT_SCHEMA or report.schema_version != CURRENT_SCHEMA:
        raise ValueError("Unsupported source report schema.")
    manifest = report.manifest
    if (type(manifest.get("outcome_counting_version")) is not int
            or manifest["outcome_counting_version"] != states.OUTCOME_COUNTING_VERSION
            or type(manifest.get("timing_measurement_version")) is not int
            or manifest["timing_measurement_version"] != TIMING_MEASUREMENT_VERSION):
        raise ValueError("Unsupported timing or request-outcome semantics.")
    config = manifest.get("config")
    target_config = config.get("targets") if isinstance(config, dict) else None
    if (not isinstance(target_config, list) or not target_config or any(
            not isinstance(row, dict) or type(row.get("name")) is not str for row in target_config)):
        raise ValueError("The saved target configuration is missing or incompatible.")
    targets = [row["name"] for row in target_config]
    if target is None:
        if len(targets) != 1:
            raise ValueError("Select a target with --target when the run has multiple targets.")
        target = targets[0]
    if targets.count(target) != 1:
        raise ValueError(f"Target {target!r} is missing or ambiguous.")
    selected = config.get("checks")
    checks = [c for c in report.checks if c.target == target and c.id == "correctness"]
    if (not isinstance(selected, list) or selected.count("correctness") != 1
            or len(checks) != 1 or not checks[0].required or checks[0].status == "skipped"):
        raise ValueError(f"No unique selected Answer correctness check for target {target!r}.")
    check = checks[0]
    if config.get("custom_fixtures") or config.get("request_source") != "builtin" or manifest.get("request_pack"):
        raise ValueError("Saved Answer correctness supports built-in deterministic fixtures only. Custom fixtures and request packs are unsupported.")
    target_records = [r for r in report.requests if r.target == target]
    records = correctness_records(target_records)
    if not builtin_evidence(records):
        raise ValueError("Saved Answer correctness supports built-in deterministic fixtures only. "
                         "Forbidden-text checks, judged questions and loaded questions are unsupported.")

    saved = check.metrics.get(CORRECTNESS_REASSESSMENT_KEY)
    if (not isinstance(saved, dict) or type(saved.get("version")) is not int
            or saved["version"] != _REASSESSMENT_VERSION or saved.get("scope") != _BUILTIN_SCOPE
            or type(saved.get("reason")) is not str):
        raise ValueError("Report lacks compatible Answer correctness reassessment facts.")
    facts, execution = saved.get("completion"), saved.get("execution")
    if (not isinstance(facts, dict) or facts.keys() != _INTERRUPTION_KEYS or type(facts["unfinished"]) is not bool
            or any(value is not None and (type(value) is not str or not value)
                   for key, value in facts.items() if key != "unfinished")):
        raise ValueError("Answer correctness completion facts are incomplete or invalid.")
    if (not isinstance(execution, dict) or execution.keys() != CorrectnessExecution.__required_keys__
            or type(execution["stream"]) is not bool or type(execution["parallelism_requested"]) is not bool
            or type(execution["unfinished_at_evaluation"]) is not bool
            or (execution["unfinished_at_evaluation"] and not facts["unfinished"])
            or type(execution["concurrency"]) is not int or execution["concurrency"] < 1
            or type(execution["evidenced_overlap"]) is not int or not 0 <= execution["evidenced_overlap"] <= 2):
        raise ValueError("Answer correctness execution facts are incomplete or invalid.")
    ids = [r.id for r in records]
    if ids != check.evidence_ids or not unique_evidence_ids(target_records, report.requests):
        raise ValueError("Recorded Answer correctness evidence membership is missing or incompatible.")
    if (target, check.id) in report._invalid_reassessment_inputs or not _counts_consistent(records):
        raise ValueError("Recorded Answer correctness selection, measurements or scores are missing or incompatible.")
    if correctness_preparation_failure(target_records) != facts["preparation_failure"]:
        raise ValueError("Required preparation evidence is missing or incompatible.")
    effective = manifest.get("effective_checks")
    correctness = effective.get("correctness") if isinstance(effective, dict) else None
    limits_data = correctness.get("limits") if isinstance(correctness, dict) else None
    if (not isinstance(limits_data, dict) or not _valid_limit(limits_data.get("min_correctness"))
            or type(limits_data.get("min_samples")) is not int or limits_data["min_samples"] < 2
            or type(correctness.get("concurrency")) is not int or correctness["concurrency"] != execution["concurrency"]
            or type(config.get("stream")) is not bool or config["stream"] != execution["stream"]):
        raise ValueError("The original effective Answer correctness settings are missing or invalid.")
    health = report.observations.get("client_timing_health")
    if not _valid_health(health):
        raise ValueError("Recorded client scheduling evidence is missing or incompatible.")
    published_reason = correctness_reason_text(check.finding_summary or check.summary, config.get("retention", "failures"))
    try:
        intact = _inputs(report.run_id, target_records, records, {k: v for k, v in saved.items() if k != "inputs_sha256"},
                         limits_data, health, target, check.status, published_reason) == saved.get("inputs_sha256")
    except (ValueError, TypeError):
        intact = False
    if not intact:
        raise ValueError("Required request evidence or evaluation inputs are missing or incompatible.")
    if answer_overlap(records, target_records, health) != execution["evidenced_overlap"]:
        raise ValueError("Saved evidence does not reproduce the original streamed overlap.")

    limits = Limits.model_validate(limits_data)
    old_status, old_reason, old_metrics = _assess(records, limits, execution, facts)
    verified = {*_COUNT_KEYS, "accuracy", "evidenced_overlap", "low_confidence", "reason_code",
                "concurrency_evidence", "configured_concurrency", "evidenced_overlap_capped_at"}
    # The verdict must reproduce, not its wording; the saved wording is covered by the inputs hash above.
    if (old_status != check.status
            or any(type(old_metrics.get(key)) is not type(check.metrics.get(key))
                   or old_metrics.get(key) != check.metrics.get(key) for key in verified)):
        raise ValueError("Saved evidence does not reproduce the original Answer correctness result.")

    validate_requested_stop(check, facts)
    new_limits = limits.model_copy(update={"min_correctness": float(min_correctness)})
    new_status, new_reason, new_metrics = _assess(records, new_limits, execution, facts, precise_reason=True)
    if (facts["unfinished_cause"] in states.STOP_REQUEST_REASONS and new_status == "inconclusive"
            and (new_status, new_reason) == (old_status, old_reason)):
        new_reason = published_reason
    original = {"min_correctness": limits.min_correctness, **{key: old_metrics[key] for key in _COUNT_KEYS},
                "status": old_status, "reason": published_reason, "evidence_ids": ids}
    revised = {"min_correctness": new_limits.min_correctness, **{key: new_metrics[key] for key in _COUNT_KEYS},
               "status": new_status, "reason": published_reason if new_limits == limits else new_reason,
               "evidence_ids": list(ids)}
    result = {"run_id": report.run_id, "target": target, "check_id": "correctness",
              "original": original, "revised": revised}
    if old_metrics.get("concurrency_evidence"):
        result["caveat"] = "Server concurrency is unverified. The recorded answers did not establish overlap."
    return result
