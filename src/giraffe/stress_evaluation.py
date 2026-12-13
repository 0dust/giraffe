"""Evaluate cancellation and recovery from captured request evidence."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from . import states
from .backend_cancellation import server_stop_result
from .check_verdicts import (
    CONTROL_SCENARIOS,
    cancellation_pass,
    fixture_attribution,
    followup_misses,
    miss_kind,
    recovery_pass,
)
from .fixtures import reasoning_budget
from .models import RequestRecord
from .request_outcome import dispatched_records, request_outcome
from .stats import cannot_meet_correctness, request_stats
from .timing import missing_timing, qualified_violations


def answer_failures(records: list[RequestRecord], warm: list[RequestRecord]) -> list[dict]:
    failed = Counter(r.fixture_id for r in records if r.score is False)
    scored = Counter(r.fixture_id for r in records if r.score is not None)
    control_failed = Counter(r.fixture_id for r in warm if r.score is False)
    control_scored = Counter(r.fixture_id for r in warm if r.score is not None)
    control_refused = Counter(r.fixture_id for r in warm if r.score is False and miss_kind(r) == "refused")
    # Answers under the check's own condition, so control and condition miss rates can be compared.
    controls = {r.id for r in warm}
    condition_failed = Counter(r.fixture_id for r in records if r.score is False and r.id not in controls)
    condition_scored = Counter(r.fixture_id for r in records if r.score is not None and r.id not in controls)
    return [{"fixture_id": fixture, "failed": failed[fixture], "scored": scored[fixture],
             "control_failed": control_failed[fixture], "control_scored": control_scored[fixture],
             "control_refused": control_refused[fixture],
             "condition_failed": condition_failed[fixture], "condition_scored": condition_scored[fixture]}
            for fixture in sorted(failed)]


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


_FOLLOWUP_BUDGET = "Reasoning exhausted the follow-up output budget before an answer; follow-up inference is unverified."
# A clause: the row joins it with other facts, the check ends it as its own sentence.
_BASELINE_BUDGET = ("reasoning exhausted the pre-cancellation baseline's output budget before an answer; "
                    "follow-up delay cannot be compared")
# Label reply part: the first group with a present fact names it.
_REPLY_PARTS = ((("client_error", "backend_error"), "Follow-up request failed"),
                (("client_unsent", "backend_unsent", "not_dispatched", "incomplete"), "Some follow-ups not completed"),
                (("backend_budget",), "Reply without an answer"),
                (("delayed",), "Reply delayed"))
_SEVERITY = {"fail": 0, "inconclusive": 1, None: 2}


def _sentence(clauses: str) -> str:
    """End joined clauses as a sentence, capitalising a leading word but never an identifier such as a fixture id."""
    return (clauses[:1].upper() + clauses[1:] if re.match(r"[a-z][a-z-]* ", clauses) else clauses) + "."


def _followup_facts(records: list[RequestRecord], failures: list[dict], backend: dict, planned: int,
                    stream: bool) -> dict:
    """Every fact about the post-cancellation follow-ups, derived once for the Follow-up answer row and the check.

    ``facts`` maps each present fact's code, most severe first, to its contribution to the row (``fail``,
    ``inconclusive`` or None: shown, never changing the status) and its summary clause (None when another fact
    already explains it). ``planned`` is the recipe's client probe count; ``delay`` compares the first probe's
    first output with the same-fixture baseline's.
    """
    # A local preparation failure occupies a planned slot and keeps its evidence, but never reached transport.
    recorded = [r for r in records if r.scenario in {"cancellation_probe", "backend_cancel_followup"}]
    recorded_probes = [r for r in recorded if r.scenario == "cancellation_probe"]
    followups = dispatched_records(recorded)
    not_dispatched = len(recorded) - len(followups)
    missing = planned - len(recorded_probes)
    probes = [r for r in followups if r.scenario == "cancellation_probe"]
    sent = [r for r in followups if r.scenario == "backend_cancel_followup"]
    outcomes = {r.id: request_outcome(r) for r in recorded}

    def count(items, matching):
        return sum(outcomes[r.id] in matching for r in items)

    # Follow-up delay against a same-fixture baseline exposes leaked generation on shared slots.
    baseline = next((r for r in records if r.scenario == "cancellation_baseline"), None)
    first = next((r for r in recorded_probes if baseline and r.fixture_id == baseline.fixture_id), None)
    before = baseline.first_output_ms if baseline and request_outcome(baseline) == "ok" else None
    after = first.first_output_ms if first and outcomes[first.id] == "ok" else None
    threshold = max(3 * before, before + 1000) if before is not None else None
    delayed = threshold is not None and after is not None and after > threshold
    baseline_budget = bool(baseline and reasoning_budget(baseline))
    # A missing comparison needs its own clause only when no other fact covers the baseline or first probe record.
    explained = ((before is not None or baseline_budget)
                 and (after is not None or (outcomes[first.id] != "ok" if first else missing > 0)))
    wrong = {r.fixture_id for r in probes if r.score is False}
    rows = [row for row in failures if row["fixture_id"] in wrong]
    caused = [row for row in rows if fixture_attribution(row) == "condition"]
    # Misses that do not change the status are still named, including ones only before cancellation.
    other = [row for row in failures if fixture_attribution(row) != "condition"
             and (row in rows or fixture_attribution(row) == "baseline")]
    unsent = sum(bool(probe.get("followup_unsent")) for probe in backend.get("probes", []))
    errors, sent_errors = count(probes, states.REQUEST_OUTCOME_ERRORS), count(sent, states.REQUEST_OUTCOME_ERRORS)
    incomplete = count(followups, {"cancelled", "intentional_stop"})
    budget, sent_budget = count(probes, {"budget_exhausted"}), count(sent, {"budget_exhausted"})
    unscored = sum(outcomes[r.id] == "ok" and r.score is None for r in probes)
    candidates = (
        ("client_error", errors, "fail", f"{errors} of {len(probes)} follow-up requests failed after client cancellation"),
        ("backend_error", sent_errors, "fail", f"{sent_errors} of {len(sent)} backend follow-up requests failed"),
        ("cancel_caused_miss", caused, "fail", caused and followup_misses(caused, probes)),
        ("client_unsent", missing > 0, "inconclusive", f"{missing} of {planned} client follow-ups were not sent"),
        ("backend_unsent", unsent, "inconclusive", f"{unsent} backend follow-up{'s were' if unsent > 1 else ' was'} "
                                                   "not sent; inference after cancellation is unverified"),
        ("not_dispatched", not_dispatched, "inconclusive",
         f"{not_dispatched} follow-up{'s' if not_dispatched > 1 else ''} could not be prepared locally "
         f"and {'were' if not_dispatched > 1 else 'was'} not sent"),
        ("incomplete", incomplete, "inconclusive", f"{incomplete} of {len(followups)} follow-up requests did not complete"),
        ("probe_budget", budget, "inconclusive", f"{budget} of {len(probes)} follow-ups ran out of output budget before an answer"),
        ("backend_budget", sent_budget, "inconclusive",
         f"{sent_budget} backend follow-up{'s' if sent_budget > 1 else ''} ran out of output budget before an answer"),
        ("unscored", unscored, "inconclusive", f"{unscored} of {len(probes)} answers could not be scored"),
        ("delayed", delayed, "inconclusive",
         "follow-up first output was delayed after cancellation; the server may still be generating cancelled requests"),
        ("baseline_budget", baseline_budget, "inconclusive", _BASELINE_BUDGET),
        ("no_compare", threshold is None or after is None, "inconclusive",
         None if explained else "follow-up first output could not be compared with a pre-cancellation baseline"),
        ("other_miss", other, None, other and followup_misses(other, probes)),
        ("no_stream", not stream, None, "client cancellation requires streaming"),
    )
    kinds = {fixture_attribution(row) for row in rows}
    present = sorted((fact for fact in candidates if fact[1]), key=lambda fact: _SEVERITY[fact[2]])
    facts = {code: (contribution, text) for code, _, contribution, text in present}
    # Losing the first probe locally also prevents a delay comparison. A missing baseline is independent.
    preparation_only = "not_dispatched" in facts and explained and facts.keys() <= {"not_dispatched", "no_compare", "other_miss"}
    return {"facts": facts, "preparation_only": preparation_only,
            "attributed_fixtures": {row["fixture_id"] for row in caused + other},
            "delay": {"baseline_first_output_ms": before, "followup_first_output_ms": after,
                      "threshold_ms": threshold, "delayed": delayed},
            "replies_received": sum(outcome in {"ok", "budget_exhausted"} for outcome in outcomes.values()),
            "replies_attempted": len(followups),
            "copy_attempted": len(probes),
            "copy_correct": sum(r.score is True for r in probes), "copy_scored": sum(r.score is not None for r in probes),
            "copy_cause": (next(iter(kinds)) if len(kinds) == 1 else "mixed") if kinds else None,
            "evidence_ids": [r.id for r in recorded]}


def _followup_result(found: dict) -> dict:
    """The Follow-up answer row, formatted from ``_followup_facts``: its status is this row's contribution to the check.

    Status is the worst fact (capped at inconclusive without streaming); the label names the reply and the copy
    score; the summary names every present fact once, most severe first.
    """
    facts, attempted = found["facts"], found["replies_attempted"]
    worst = min((contribution for contribution, _ in facts.values()), key=_SEVERITY.get, default=None)
    status = ("inconclusive" if worst == "fail" and "no_stream" in facts else
              worst or ("pass" if attempted else "inconclusive"))
    correct, scored, probes = found["copy_correct"], found["copy_scored"], found["copy_attempted"]
    reply = next((text for codes, text in _REPLY_PARTS if facts.keys() & set(codes)), "Reply received")
    copy = ("copy score failed" if scored > correct else "copy score passed" if scored == probes > 0 else
            "copy score incomplete" if scored else "no scored answer")
    clauses = [text for _, text in facts.values() if text]
    if status == "pass":
        clauses = ["follow-up replies received", *(clauses or [f"{correct} of {scored} answers correct"])]
    summary = "; ".join(clauses) or "no follow-up request was sent after cancellation"
    return {"title": "Follow-up answer", "status": status,
            "label": f"{reply}, {copy}" if attempted else "No follow-up sent",
            "summary": _sentence(summary), "facts": list(facts),
            **{key: found[key] for key in ("replies_received", "replies_attempted", "copy_correct", "copy_scored",
                                           "copy_cause", "evidence_ids")}}


def evaluate_cancellation(records, cancelled, deadlines, base_metrics, *, stream,
                          cancel_after_chunks, backend, deadline_probe_ms, warm, planned, interrupted):
    metrics = dict(base_metrics)
    status = "pass"
    probes = [r for r in records if r.scenario == "cancellation_probe"]
    # Reasoning spent the whole output budget: the cap held, but there is no answer to judge.
    budget = {r.id for r in records if reasoning_budget(r)}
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
    unverified_caps = [r.id for r in caps if cap_usage[r.id] is None and r.id not in bad_caps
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
    # Every follow-up-driven cause below reads these facts, the same ones the Follow-up answer row shows.
    failures, answer_controls = _cancellation_answer_failures(records, warm)
    found = _followup_facts(records, failures, backend, planned, stream)
    facts = found["facts"]
    metrics["followup_delay"] = found["delay"]
    # Judge the cancellation mechanism without the answers; wrong answers are attributed separately.
    cause = None  # The mechanism's own result, as a code its next step is chosen from.
    if bad_caps or failed_limits or stop_failed or "client_error" in facts:
        faults = [(code, text) for present, code, text in (
            (bad_caps, "output_cap", "the server exceeded the requested output cap"),
            (stop_failed, "stop_ignored", "the server did not stop at the configured stop sequence"),
            (failed_limits, "limit_requests_failed", "output-limit requests failed"),
            ("client_error" in facts, "followup_failed", "follow-up requests failed after client cancellation")) if present]
        cause = faults[0][0]
        status, summary = "fail", "Cancellation failed: " + "; ".join(text for _, text in faults) + "."
        metrics["output_cap_violations"] = bad_caps
        metrics["failed_limit_requests"] = failed_limits
    elif not cancelled or not all(r.status == "cancelled" and any(
                                      value is not None and 0 <= value <= (
                                          r.client_cancelled_ms if r.client_cancelled_ms is not None else r.elapsed_ms)
                                      for value in (r.first_output_ms, r.first_reasoning_ms))
                                      and r.client_cancelled_at_ns is not None and r.finish_reason is None
                                      and (r.generation_chunks or r.answer_chunks) >= cancel_after_chunks for r in cancelled) or not probes:
        status, summary, cause = "inconclusive", "Client disconnect or follow-up inference could not be exercised.", "not_exercised"
    elif "probe_budget" in facts or "baseline_budget" in facts:
        status, cause = "inconclusive", "reasoning_budget"
        summary = _FOLLOWUP_BUDGET if "probe_budget" in facts else _sentence(_BASELINE_BUDGET)
    elif not stop_observed:
        spent = any(r.id in budget for r in [*stops, *controls])
        status, summary = "inconclusive", ("Reasoning exhausted the stop fixture's output budget before an answer; stop enforcement is unverified."
                                           if spent else
                                           "Server stop enforcement lacks a matching full-output control or stop finish reason.")
        cause = "reasoning_budget" if spent else "stop_unverified"
    elif unverified_caps:
        status, summary, cause = "inconclusive", "Output token usage or a usable token bound is missing; output cap compliance is unverified.", "usage_missing"
    elif "delayed" in facts:
        status, summary, cause = "inconclusive", "follow-up delayed after cancellation; server may still be generating cancelled requests.", "followup_delayed"
    elif "no_compare" in facts:
        status, summary, cause = "inconclusive", "Follow-up first output could not be compared with a pre-cancellation baseline.", "no_baseline_compare"
    else:
        summary = cancellation_pass(metrics, "unverified")
    if not stream:
        status, summary, cause = "inconclusive", "client cancellation requires streaming", "no_stream"
    server_stop = server_stop_result(backend)
    metrics["cancellation_results"] = {"server_stopped": server_stop, "followup": _followup_result(found)}
    if backend["status"] == "fail":
        status, summary, cause = "fail", "Backend cancellation or follow-up inference failed.", "backend_failed"
    elif status == "pass" and backend["status"] == "inconclusive" and "backend_budget" in facts:
        status, summary, cause = "inconclusive", _FOLLOWUP_BUDGET, "reasoning_budget"
    elif status == "pass" and backend["status"] in {"inconclusive", "blocked"}:
        status, summary, cause = backend["status"], backend["summary"], "backend_unverified"
        # Use the run's stop guidance when only the follow-up was cut short after verified aborts.
        if (server_stop["status"] == "pass" and "backend_unsent" in facts and "cancel_caused_miss" not in facts
                and interrupted):
            metrics["reason_code"] = "unfinished"
    elif status == "pass" and backend["status"] == "pass":
        summary = cancellation_pass(metrics, "pass")
        if server_stop["status"] != "pass":
            status, summary, cause = server_stop["status"], server_stop["summary"], "backend_unverified"
    # Errors and budget already decided the status: a probe still without a score did not finish or was unscorable.
    # A cancellation-caused miss leads instead: it fails the check below.
    if status == "pass" and facts.keys() & {"incomplete", "unscored"} and "cancel_caused_miss" not in facts:
        status, summary, cause = "inconclusive", "Some completed answer fixtures could not be scored.", "unscored_answers"
    # Retain the shared preparation guidance unless required termination evidence was also missing.
    if (found["preparation_only"] and cause in {"no_baseline_compare", "backend_unverified"}
            and server_stop["status"] in {"pass", "unverified"}):
        cause = "not_dispatched"
    metrics["mechanism_cause"] = cause
    # Wrong answers fail the check only when cancellation caused them: right before it, wrong after.
    if stream and status != "fail" and "cancel_caused_miss" in facts:
        metrics["mechanism"] = {"status": status, "summary": summary, "cause": cause}
        status, summary = "fail", "Answers after client cancellation failed their fixtures."
    if status == "pass" and "client_unsent" in facts:
        status, summary = "inconclusive", _sentence(facts["client_unsent"][1])
        metrics["reason_code"] = "unfinished"
    attributed_fixtures = found["attributed_fixtures"]
    if status == "fail" and failures:
        metrics["answer_failures"] = failures
        attributed_fixtures = {row["fixture_id"] for row in failures}
    warm_evidence_ids = [r.id for r in answer_controls if r.scenario == "warm"
                         and r.score is not None and r.fixture_id in attributed_fixtures]
    return status, summary, metrics, warm_evidence_ids


def evaluate_recovery(records, base_metrics, config, quality, *, sustained_budget,
                      sustained_completion, sustained_complete):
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
    elif metrics["reasoning_budget_exhausted"]:
        status, summary, cause = "inconclusive", "Reasoning exhausted the output budget before an answer; recovery is unverified.", "reasoning_budget"
    elif metrics["cancelled"]:
        status, summary, cause = "inconclusive", "Sustained or recovery requests were cancelled by the run deadline or a stop; recovery was not fully observed.", "unfinished"
        metrics["reason_code"] = "cancelled"
    elif accuracy is None or metrics["unscored_completions"]:
        status, summary, cause = "inconclusive", "Some baseline, sustained or recovery answers lack a local correctness score.", "unscored_answers"
    elif saturated and any((limits.first_output_ms, limits.latency_ms, limits.stream_gap_ms,
                                limits.min_output_tokens_per_second, limits.recovery_max_ratio)):
        status, summary, cause = "inconclusive", "Client scheduling delay prevents attributing sustained and recovery timing to the endpoint.", "client_delayed"
        metrics["reason_code"] = "client_delayed"
    elif missing_timing(probes, limits):
        metrics["missing_timing_metrics"] = missing_timing(probes, limits)
        status, summary, cause = "inconclusive", "Configured recovery limits cannot be checked with available timing or token measurements.", "missing_timing"
    elif (not sustained_complete or metrics["sustained"]["completed"] < limits.min_samples
          or after["completed"] < config.samples
          or before["completed"] < config.samples):
        status, summary, cause = "inconclusive", "Sustained duration or light-load recovery was not fully observed.", "unfinished"
        metrics["reason_code"] = "unfinished"
    elif limits.recovery_max_ratio is not None and (latency_ratio is None or first_ratio is None):
        status, summary, cause = "inconclusive", "Recovery ratio requires matching latency and first-output baseline evidence.", "ratio_evidence"
    else:
        summary, cause = recovery_pass(metrics, limits, config), None
    metrics["mechanism_cause"] = cause
    if answers_wrong and status != "fail":
        metrics["mechanism"] = {"status": status, "summary": summary, "cause": cause}
        status, summary = "fail", "Repeated traffic or light-load recovery failed correctness or configured limits."
    return status, summary, metrics
