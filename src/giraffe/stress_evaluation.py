"""Evaluate cancellation and recovery from captured request evidence."""

from __future__ import annotations

import re
from collections import defaultdict

from . import cancellation_results as sections_of
from . import reason_codes as rc
from . import states
from .backend_cancellation import backend_summary, server_stop_result
from .check_verdicts import (
    CONTROL_SCENARIOS,
    answer_attribution,
    answer_failures,
    answer_verdict,
    misses,
    recovery_pass,
)
from .fixtures import reasoning_budget
from .models import Reason, RequestRecord
from .request_outcome import request_outcome
from .stats import cannot_meet_correctness, request_stats
from .timing import missing_timing, qualified_violations, timing_violations


def _window_phase(records: list[RequestRecord]) -> str | None:
    """The common window for the evidence behind one reason."""
    phases = set()
    for record in records:
        if record.scenario not in rc.ANSWER_WINDOWS:
            rc._violation(f"Scenario {record.scenario!r} has no answer window")
            return None
        phases.add(rc.ANSWER_WINDOWS[record.scenario])
    if not phases:
        rc._violation("A window phase was asked for a reason with no records behind it")
    return phases.pop() if len(phases) == 1 else None


def _problem_reason(code: str, records: list[RequestRecord]) -> Reason:
    phase = _window_phase(records)
    return (rc.mapped_reason(rc.ANSWER_PROBLEM_REASONS, code, phase=phase) if phase
            else rc.mapped_reason(rc.ANSWER_PROBLEM_REASONS, code))


def _finish(check_id, records, warm, status, summary, metrics, why, *, answer_failed,
            answer_summary, limits=None, saturated=False, preselected_failures=None):
    mechanism = {"status": status, "summary": summary, "cause": metrics["mechanism_cause"]}
    mechanism_why = why
    if answer_failed and status != "fail":
        status, summary, why = "fail", answer_summary, [rc.reason("correctness_below_limit")]

    detail = None
    if status == "fail":
        # Interrupted requests are never graded. Warm-up and baseline are the controls.
        exhausted = set(metrics.get("reasoning_budget_request_ids", ()))
        answered = [r for r in records if r.id not in exhausted
                    and r.scenario not in {"client_cancel", "client_deadline", "backend_cancel"}]
        scored_answers = answered
        failures = preselected_failures
        if failures is None:
            control = [r for r in warm + answered if r.scenario in CONTROL_SCENARIOS]
            failures = answer_failures(answered, control)
        else:
            scored_answers = [r for r in answered if request_outcome(r) == "ok"]
        if check_id == "recovery" and metrics["accuracy"] is not None and metrics["accuracy"] >= limits.min_correctness:
            failures = []
        if failures:
            problems = {}
            if mechanism["status"] != "fail":
                if errors := [r for r in answered if request_outcome(r) in states.REQUEST_OUTCOME_ERRORS]:
                    problems["request_errors"] = errors
                if check_id == "recovery" and not saturated and (slow := timing_violations(answered, limits)):
                    slow_ids = set(slow)
                    problems["timing_exceeded"] = [r for r in answered if r.id in slow_ids]
            problem_codes = list(problems)
            kind = answer_attribution(failures, mechanism, problem_codes)
            metrics.update(answer_failures=failures, answer_misses=misses(scored_answers),
                           answer_verdict={"kind": kind, "mechanism": mechanism, "problems": problem_codes})
            summary, parts = answer_verdict(check_id, kind, failures, scored_answers, metrics, limits,
                                            mechanism, problem_codes)
            detail = "\n".join(parts)
            phase = _window_phase([r for r in scored_answers if r.score is False])
            answer = (rc.reason("correctness_below_limit", answer_kind=kind, phase=phase) if phase
                      else rc.reason("correctness_below_limit", answer_kind=kind))

            if kind != "mechanism":
                why = [answer, *mechanism_why]
            elif mechanism["status"] == "fail":
                why = [*mechanism_why, answer]
            elif mechanism["status"] != "pass":
                why = [answer, *mechanism_why]
            else:
                why = [*(_problem_reason(code, behind) for code, behind in problems.items()), answer]

    return status, summary, metrics, detail, why


def _cancellation_answer_failures(
    records: list[RequestRecord], warm: list[RequestRecord],
) -> tuple[list[dict], list[RequestRecord]]:
    """Compare completed, scored cancellation answers and retain the selected controls."""
    answered = [r for r in records
                if r.scenario not in {"client_cancel", "client_deadline", "backend_cancel"}
                and request_outcome(r) == "ok"]
    # Probe settings qualify controls even when the probe failed. Without a probe for a fixture,
    # the check's own pre-cancellation baseline can still establish its settings.
    probe_settings = defaultdict(set)
    baseline_settings = defaultdict(set)
    for r in records:
        if r.scenario == "cancellation_probe":
            probe_settings[r.fixture_id].add((r.requested_max_tokens, r.stream))
        elif r.scenario == "cancellation_baseline":
            baseline_settings[r.fixture_id].add((r.requested_max_tokens, r.stream))
    control = [r for r in [*warm, *answered] if r.scenario in CONTROL_SCENARIOS
               and request_outcome(r) == "ok"
               and (probe_settings.get(r.fixture_id) or baseline_settings.get(r.fixture_id))
               == {(r.requested_max_tokens, r.stream)}]
    return answer_failures(answered, control), control


def evaluate_cancellation(records, cancelled, deadlines, base_metrics, *, stream,
                          cancel_after_chunks, planned_samples, backend, deadline_probe_ms, warm):
    metrics = dict(base_metrics)
    probes = [r for r in records if r.scenario == "cancellation_probe"]
    # Reasoning spent the whole output budget: the cap held, but there is no answer to judge.
    budget = {r.id for r in records if reasoning_budget(r)}
    # Aggregates come from the captured evidence, including reports cut short.
    backend = backend | backend_summary(backend)
    # Raw transport statuses verify the designed disconnect/timer self-tests.
    metrics.update({"intentional_cancellations": len(cancelled),
                    "client_disconnect_observed": sum(r.status == "cancelled" for r in cancelled),
                    "backend_cancellation": backend, "probes": request_stats(probes),
                    "reasoning_budget_request_ids": sorted(budget),
                    "client_deadline_self_test": {
                        "deadline_ms": deadline_probe_ms, "requests": request_stats(deadlines),
                        "timed_out": bool(deadlines) and all(r.status == "timeout" for r in deadlines),
                        "scope": "Exercises Giraffe's own client timer; nothing deadline-related reaches the server, so it is not endpoint evidence."}})
    cap_usage = {r.id: r.completion_tokens if r.completion_tokens is not None else r.output_tokens for r in records}
    caps = [r for r in records if r.fixture_id.startswith("limits.output_cap")]
    # Without usage, each streamed answer chunk and each fixture number is at least one token.
    cap_bound = {r.id: max(r.answer_chunks or 0, len(re.findall(r"\d+", r.output or ""))) for r in caps}
    bad_caps = [r.id for r in caps if r.requested_max_tokens and (
        cap_bound[r.id] > r.requested_max_tokens if cap_usage[r.id] is None else
        cap_usage[r.id] > r.requested_max_tokens or (r.finish_reason == "length"
                                                      and cap_usage[r.id] != r.requested_max_tokens))]
    bad_cap_ids = set(bad_caps)
    unverified_caps = [r.id for r in caps if cap_usage[r.id] is None and r.id not in bad_cap_ids
                       and (r.finish_reason != "length" or not cap_bound[r.id])]
    controls = [r for r in records if r.fixture_id.startswith("limits.stop_control")]
    stops = [r for r in records if r.fixture_id.startswith("limits.stop.")]
    reached = any(request_outcome(r) == "ok" and r.output.strip() == "blue [END] green" for r in controls)
    stop_failed = any("[END]" in r.output or (reached and "green" in r.output) for r in stops if r.id not in budget)
    stop_observed = reached and bool(stops) and all(
        request_outcome(r) == "ok" and r.output.strip() == "blue" and r.finish_reason == "stop" for r in stops)
    metrics["stop_enforcement"] = {"control_reached_stop": reached,
        "status": "fail" if stop_failed else "pass" if stop_observed else "inconclusive"}
    metrics["output_cap_finish_reasons"] = [r.finish_reason for r in caps]
    metrics["output_cap_token_evidence"] = [{"id": r.id, "usage": cap_usage[r.id], "lower_bound": cap_bound[r.id],
                                             "requested_max_tokens": r.requested_max_tokens} for r in caps]
    failed_limits = [r.id for r in records if r.scenario == "limits"
                     and request_outcome(r) in states.REQUEST_OUTCOME_ERRORS]
    # Follow-up delay against a same-fixture baseline exposes leaked generation on shared slots.
    baseline = next((r for r in records if r.scenario == "cancellation_baseline"), None)
    first_probe = next((r for r in probes if baseline and r.fixture_id == baseline.fixture_id), None)
    before = baseline.first_output_ms if baseline and request_outcome(baseline) == "ok" else None
    after = first_probe.first_output_ms if first_probe and request_outcome(first_probe) == "ok" else None
    threshold = max(3 * before, before + 1000) if before is not None else None
    delayed = threshold is not None and after is not None and after > threshold
    metrics["followup_delay"] = {"baseline_first_output_ms": before, "followup_first_output_ms": after,
                                 "threshold_ms": threshold, "delayed": delayed}
    sections = {
        "client_cancelled": sections_of.client_cancelled(cancelled, cancel_after_chunks, stream),
        "output_limits": sections_of.output_limits(
            caps=[r.id for r in caps], bad_caps=bad_caps, unverified_caps=unverified_caps, failed_limits=failed_limits,
            stop_status=metrics["stop_enforcement"]["status"],
            stop_spent=any(r.id in budget for r in [*stops, *controls])),
        "followup": sections_of.followup(probes=probes, planned=planned_samples, budget=budget,
                                         baseline=baseline, delayed=delayed,
                                         compared=threshold is not None and after is not None,
                                         backend=backend),
        "server_stopped": server_stop_result(backend),
    }
    failures, answer_controls = _cancellation_answer_failures(records, warm)
    sections["answer"], attributed_fixtures = sections_of.answer(records, failures, sections["followup"])
    metrics["cancellation_results"] = sections
    if sections["output_limits"]["status"] == "fail" or sections["followup"]["status"] == "fail":
        metrics["output_cap_violations"] = bad_caps
        metrics["failed_limit_requests"] = failed_limits
    status, summary, cause, why = sections_of.cancellation_verdict(sections, metrics, stream)
    preparation_failures = sum(r.not_dispatched for r in records
                               if r.scenario in {"cancellation_probe", "backend_cancel_followup"})
    if (cause in {"followup_not_run", "not_exercised"} and sections["server_stopped"]["status"] == "pass"
            and sections["output_limits"]["status"] == "pass" and sections["client_cancelled"]["status"] == "pass"
            and preparation_failures and preparation_failures == sections["followup"]["not_run"]
            and sections["followup"]["completed"] == sections["followup"]["attempted"]):
        cause = "not_dispatched"
    metrics["mechanism_cause"] = cause
    final_status, summary, metrics, detail, why = _finish(
        "cancellation", records, warm, status, summary, metrics, why,
        answer_failed=sections["answer"]["status"] == "fail" and stream,
        answer_summary="Answers after client cancellation failed their fixtures.", preselected_failures=failures,
    )
    if final_status == "fail":
        attributed_fixtures = {row["fixture_id"] for row in failures}
    warm_evidence_ids = [r.id for r in answer_controls if r.scenario == "warm"
                         and r.score is not None and r.fixture_id in attributed_fixtures]
    return final_status, summary, metrics, detail, why, warm_evidence_ids


def evaluate_recovery(records, base_metrics, config, quality, *, sustained_budget,
                      sustained_completion, sustained_complete, warm):
    metrics = dict(base_metrics)
    limits = config.limits
    saturated = quality["status"] == "client_delayed"
    status = "pass"
    sustained = [r for r in records if r.scenario == "sustained"]
    probes = [r for r in records if r.scenario == "recovery"]
    baseline = [r for r in records if r.scenario == "recovery_baseline"]
    before, after = request_stats(baseline), request_stats(probes)
    latency_ratio = after["p50_ms"] / before["p50_ms"] if after["p50_ms"] is not None and before["p50_ms"] else None
    first_ratio = after["first_output_p50_ms"] / before["first_output_p50_ms"] if after["first_output_p50_ms"] is not None and before["first_output_p50_ms"] else None
    ratio_failed = limits.recovery_max_ratio is not None and any(
        ratio is not None and ratio > limits.recovery_max_ratio for ratio in (latency_ratio, first_ratio))
    windows = [sustained[i:i+config.concurrency] for i in range(0, len(sustained), config.concurrency)]
    accuracy = metrics["correct"] / metrics["scored"] if metrics["scored"] else None
    # Deadline/stop cancellations are unfinished evidence, not endpoint errors.
    sustained_stats = request_stats(sustained)
    sustained_outcomes = sustained_stats["outcome_counts"]
    sustained_error_rate = sustained_outcomes["error_rate"]
    # Light-load failures before any sustained traffic are endpoint failures;
    # timeouts and cancellations there only leave the baseline incomplete.
    baseline_outcomes = before["outcome_counts"]
    baseline_error_rate = ((baseline_outcomes["failed"] + baseline_outcomes["invalid"])
                           / baseline_outcomes["evaluated"] if baseline_outcomes["evaluated"] else None)
    metrics["violations"] = qualified_violations(probes, limits, quality)
    if ratio_failed and not saturated:
        ratio_violations = [r.id for r in probes if any(
            value is not None and base is not None and base > 0 and value > base * limits.recovery_max_ratio
            for value, base in ((r.elapsed_ms, before["p50_ms"]),
                                (r.first_output_ms, before["first_output_p50_ms"])))]
        metrics["violations"] = list(dict.fromkeys(metrics["violations"] + ratio_violations))
    metrics.update({"sustained": sustained_stats, "recovery": after,
                    "baseline": before, "latency_ratio": latency_ratio, "first_output_ratio": first_ratio,
                    "sustained_budget": sustained_budget, "accuracy": accuracy,
                    "unscored_completions": sum(request_outcome(r) == "ok" and r.score is None
                                                for r in baseline + probes + sustained),
                    "baseline_non_timeout_error_rate": baseline_error_rate,
                    "sustained_error_rate": sustained_error_rate,
                    "sustained_non_timeout_error_rate": (sustained_outcomes["failed"] + sustained_outcomes["invalid"])
                        / sustained_outcomes["evaluated"] if sustained_outcomes["evaluated"] else None,
                    "sustained_completion": sustained_completion,
                    "rolling_windows": [request_stats(window) for window in windows]})
    # Judge recovery itself without the answers; wrong answers are attributed separately.
    answers_wrong = cannot_meet_correctness(metrics, limits.min_correctness)
    cause = None
    why: list[Reason] = []
    if ((after["error_rate"] is not None and after["error_rate"] > limits.max_error_rate)
            or (sustained_error_rate is not None and sustained_error_rate > limits.max_error_rate)
            or (baseline_error_rate is not None and baseline_error_rate > limits.max_error_rate)
            or (metrics["violations"] or (ratio_failed and not saturated))):
        facts = [(code, text) for present, code, text in (
            (baseline_error_rate is not None and baseline_error_rate > limits.max_error_rate, "baseline_errors",
             "light-load baseline requests failed before sustained traffic"),
            (sustained_error_rate is not None and sustained_error_rate > limits.max_error_rate, "sustained_errors",
             "sustained traffic had more request errors than allowed"),
            (after["error_rate"] is not None and after["error_rate"] > limits.max_error_rate, "probe_errors",
             "recovery requests after sustained traffic failed"),
            (bool(metrics["violations"] or (ratio_failed and not saturated)), "probe_timing",
             "recovery requests after sustained traffic exceeded a timing limit")) if present]
        cause = facts[0][0]
        status, summary = "fail", "Recovery after load failed: " + "; ".join(text for _, text in facts) + "."
        why = [rc.mapped_reason(rc.RECOVERY_FACT_REASONS, code) for code, _ in facts]
    elif metrics["reasoning_budget_exhausted"]:
        status, summary, cause = "inconclusive", "Reasoning exhausted the output budget before an answer; recovery is unverified.", "reasoning_budget"
        phase = _window_phase([r for r in records if request_outcome(r) == "budget_exhausted"])
        count = metrics["reasoning_budget_exhausted"]
        why = [rc.reason("reasoning_budget_exhausted", count=count, phase=phase) if phase
               else rc.reason("reasoning_budget_exhausted", count=count)]
    elif metrics["cancelled"]:
        status, summary, cause = "inconclusive", "Sustained or recovery requests were cancelled by the run deadline or a stop; recovery was not fully observed.", "unfinished"
        metrics["reason_code"] = "cancelled"
        phase = _window_phase([r for r in records if request_outcome(r) == "cancelled"])
        why = [rc.reason("cancelled", cancelled=metrics["cancelled"], phase=phase) if phase
               else rc.reason("cancelled", cancelled=metrics["cancelled"])]
    elif accuracy is None or metrics["unscored_completions"]:
        status, summary, cause = "inconclusive", "Some baseline, sustained or recovery answers lack a local correctness score.", "unscored_answers"
        why = [rc.reason("missing_judgments", scored=metrics["scored"], unscored=metrics["unscored_completions"])]
    elif saturated and any((limits.first_output_ms, limits.latency_ms, limits.stream_gap_ms,
                                limits.min_output_tokens_per_second, limits.recovery_max_ratio)):
        status, summary, cause = "inconclusive", "Client scheduling delay prevents attributing sustained and recovery timing to the endpoint.", "client_delayed"
        metrics["reason_code"] = "client_delayed"
        why = [rc.reason("client_delayed")]
    elif missing := missing_timing(probes, limits):
        metrics["missing_timing_metrics"] = missing
        status, summary, cause = "inconclusive", "Configured recovery limits cannot be checked with available timing or token measurements.", "missing_timing"
        why = [rc.reason("missing_timing", missing_metrics=missing, phase="recovery")]
    elif (not sustained_complete or metrics["sustained"]["completed"] < limits.min_samples
          or after["completed"] < config.samples
          or before["completed"] < config.samples):
        status, summary, cause = "inconclusive", "Sustained duration or light-load recovery was not fully observed.", "unfinished"
        metrics["reason_code"] = "unfinished"
        why = [rc.reason("sustained_not_fully_observed",
                         sustained_completed=metrics["sustained"]["completed"], min_samples=limits.min_samples,
                         recovery_completed=after["completed"], baseline_completed=before["completed"])]
    elif limits.recovery_max_ratio is not None and (latency_ratio is None or first_ratio is None):
        status, summary, cause = "inconclusive", "Recovery ratio requires matching latency and first-output baseline evidence.", "ratio_evidence"
        why = [rc.reason("recovery_ratio_evidence_missing")]
    else:
        summary, cause = recovery_pass(metrics, limits, config), None
    metrics["mechanism_cause"] = cause
    return _finish("recovery", records, warm, status, summary, metrics, why,
                   answer_failed=answers_wrong, limits=limits, saturated=saturated,
                   answer_summary="Repeated traffic or light-load recovery failed correctness or configured limits.")
