"""Assess captured interaction evidence independently of the request runner."""

from collections import Counter, defaultdict

from . import reason_codes as rc
from .conditions import condition_for
from .fixtures import final_answer
from .logprob_workload import assess_logprobs, corpus_width, sample_count
from .overlap import NEEDS_STREAM, evidenced_overlap
from .request_outcome import request_outcome
from .session_metrics import performance
from .states import REQUEST_OUTCOME_ERRORS
from .timing import qualified_violations
from .tool_checks import is_discovery_rejection, tool_cases


_WORKLOAD_OBSERVED = "Bounded workload observed; untested combinations remain unverified."
TOOL_EVALUATION_COMPONENTS = ("choice", "arguments", "task", "protocol", "calls", "content")
TOOL_FAILED_COMPONENTS = (*TOOL_EVALUATION_COMPONENTS, "request_error", "conversation")


def _scenario_records(records):
    buckets = {}
    for record in records:
        items = buckets.setdefault(record.scenario, [])
        if record.workload.get("phase") != "priming":
            items.append(record)
    return {scenario: items for scenario, items in buckets.items() if items}


def _buckets(scenarios, stats, check):
    groups = {}
    for scenario, items in scenarios.items():
        entry = stats(items)
        entry["achieved_overlap"] = max((r.workload.get("observed_overlap", 0) for r in items), default=0)
        entry["workload"] = items[0].workload
        if check == "prefix":
            entry["cache_observations"] = [{
                "request_id": r.id, "input_tokens": r.input_tokens,
                "cached_tokens": r.cached_prompt_tokens, "source": r.cache_source,
                "reuse": "reported" if r.cached_prompt_tokens is not None else "unverified",
            } for r in items]
        groups[scenario] = entry
    return groups


def _evaluate_consistency(records, scenarios, groups, settings, minimum, metrics):
    status, summary, reason = "pass", _WORKLOAD_OBSERVED, None
    for scenario, items in scenarios.items():
        entry = groups[scenario]
        hashes = Counter(
            r.answer_hash
            for r in items
            if r.valid and r.status == "completed" and r.finish_reason != "length"
            and final_answer(r.output)[0].strip() and r.answer_hash
        )
        entry.update(
            distinct_answer_hashes=dict(hashes),
            agreement_rate=max(hashes.values()) / sum(hashes.values()) if hashes else None,
            equality=settings.equality,
            correctness=entry["correct"] / entry["scored"] if entry["scored"] else None,
            expected_samples=(settings.repetitions * corpus_width(settings)
                              if settings.logprobs else
                              sample_count(settings.repetitions, items[0].workload["level"])),
            interpretation="Run-to-run repeatability within this level.",
        )
        if len(hashes) > 1 and settings.strict:
            status, summary, reason = (
                "fail",
                "Configured strict consistency violated; correctness is reported independently.",
                rc.reason("strict_consistency_violated", scope="within_level", scenario=scenario,
                          distinct_answers=len(hashes), level=items[0].workload["level"],
                          agreement_rate=entry["agreement_rate"]),
            )
        if len(hashes) > 1 and not settings.strict and status == "pass":
            status, summary, reason = (
                "inconclusive", "Answer variation observed; enable strict to enforce.",
                rc.reason("answer_variation_not_enforced", scope="within_level", distinct_answers=len(hashes),
                          level=items[0].workload["level"], agreement_rate=entry["agreement_rate"]),
            )
        answers = sum(hashes.values())
        qualified = sum(r.valid and r.status == "completed" and r.finish_reason != "length"
                        and r.workload.get("load_qualified", False) for r in items)
        if status != "fail" and (len(items) < entry["expected_samples"] or answers < minimum or qualified < minimum):
            status, summary, reason = (
                "inconclusive",
                "Repetition/load coverage lacks sufficient samples or server-evidenced overlap (overlapping streamed output).",
                rc.reason("repetition_coverage_insufficient", issued=len(items), expected=entry["expected_samples"],
                          answers=answers, qualified=qualified, required=minimum),
            )

    if settings.logprobs:
        probability, probability_reason = assess_logprobs(records, settings, min_samples=minimum)
        metrics["logprobs"] = probability
        probability_status = probability["status"]
        coverage_notes = list(dict.fromkeys(note for row in probability["conditions"] for note in row["coverage_reasons"]))
        if probability_status == "fail" or (probability_status == "inconclusive" and status == "pass"):
            status, summary, reason = (
                probability_status,
                "Token probability consistency or capability expectation is not satisfied; see independent probability outcomes.",
                probability_reason,
            )
        elif status == "pass":
            summary = "Token probability comparison completed (" + probability_status + "); answer correctness is separate."
        if probability_status == "inconclusive" and status != "fail" and coverage_notes:
            summary += " " + " ".join(note[:1].upper() + note[1:].rstrip(".") + "." for note in coverage_notes)
        return status, summary, reason

    comparisons = []
    for name, entry in groups.items():
        identity = entry["workload"]
        baseline = next((v for v in groups.values() if v["workload"].get("level") == 1
            and v["workload"].get("input_bucket") == identity.get("input_bucket")
            and v["workload"].get("prompt_index") == identity.get("prompt_index")), None)
        hashes = entry["distinct_answer_hashes"]
        control_hashes = baseline["distinct_answer_hashes"] if baseline else {}
        modal = max(control_hashes, key=control_hashes.get) if control_hashes else None
        agreement = hashes.get(modal, 0) / sum(hashes.values()) if hashes and modal else None
        entry["level1_agreement_rate"] = agreement
        comparisons.append({"scenario": name, "level": identity["level"],
                            "level1_modal_hash": modal, "agreement_rate": agreement})
        if identity["level"] != 1 and agreement is not None and agreement < 1:
            if settings.strict:
                status, summary, reason = (
                    "fail", "Strict cross-level answer consistency violated against level-1 modal answer.",
                    rc.reason("strict_consistency_violated", scope="cross_level", scenario=name,
                              level=identity["level"], agreement_rate=agreement),
                )
            elif status == "pass":
                status, summary, reason = (
                    "inconclusive", "Cross-level answer variation observed; enable strict to enforce.",
                    rc.reason("answer_variation_not_enforced", scope="cross_level",
                              level=identity["level"], agreement_rate=agreement),
                )
        if agreement is None and status != "fail":
            status, summary, reason = (
                "inconclusive", "Missing comparable level-1 answer baseline.",
                rc.reason("cross_level_comparison_unavailable", level=identity["level"], scenario=name,
                          baseline_found=baseline is not None),
            )
    metrics["cross_level"] = comparisons
    return status, summary, reason


def _evaluate_sessions(records, observation, stop_codes, settings, minimum, delays, stats, metrics):
    status, summary, reason = "pass", _WORKLOAD_OBSERVED, None
    metrics["sessions"] = observation
    metrics["conversation_performance"] = performance(metrics["sessions"], records, stats)
    stopped = [session for session in (observation or {}).get("sessions", []) if session["stop_reason"]]
    if not observation or stopped:
        session_stops = list(dict.fromkeys(stop_codes[session["id"]] for session in stopped))
        status, summary, reason = (
            "inconclusive",
            "Sessions stopped at a failure or budget; complete conversation coverage not established.",
            rc.reason("sessions_stopped_early", session_stops=session_stops if observation else ["not_started"],
                      sessions_stopped=len(stopped)),
        )
    completed_sessions = {mode: sum(s["mode"] == mode and not s["stop_reason"]
        and s["completed_turns"] == s["planned_turns"]
        for s in (metrics["sessions"] or {}).get("sessions", []))
        for mode in settings.modes}
    metrics["completed_sessions_per_mode"] = completed_sessions
    short_mode = next((mode for mode, count in completed_sessions.items() if count < minimum), None)
    if short_mode is not None and status != "fail":
        status, summary, reason = (
            "inconclusive", "Insufficient completed independent sessions per mode.",
            rc.reason("too_few_samples", mode=short_mode, completed=completed_sessions[short_mode], required=minimum),
        )
    metrics["configured_session_concurrency"] = settings.concurrency
    metrics["evidenced_session_overlap"] = max((evidenced_overlap(r, [other for other in records
        if other is r or other.workload.get("session_id") != r.workload.get("session_id")], delays)
        for r in records), default=0)
    metrics["conversation_performance"]["evidenced_overlap"] = metrics["evidenced_session_overlap"]
    if status != "fail" and settings.concurrency < 2:
        status, summary, reason = (
            "inconclusive", "Conversations were not observed concurrently: session concurrency is below two.",
            rc.reason("session_concurrency_below_two", concurrency=settings.concurrency),
        )
    elif status != "fail" and metrics["evidenced_session_overlap"] < 2:
        stream = any(r.stream for r in records)
        status, summary, reason = (
            "inconclusive",
            "Conversations were not observed concurrently: no session turn's output overlapped another conversation's output; "
            + ("client overlap alone does not show server concurrency" if stream else NEEDS_STREAM) + ".",
            rc.reason("missing_concurrent_answers", stream=stream, configured_concurrency=settings.concurrency,
                      evidenced_overlap=metrics["evidenced_session_overlap"]),
        )
    return status, summary, reason


def _case_id(record):
    return record.workload.get("tool_fixture_id"), record.workload.get("mode")


def _response_result(record):
    """How one single-response attempt counts."""
    if is_discovery_rejection(record):
        return "unverified"
    outcome = request_outcome(record)
    if outcome in REQUEST_OUTCOME_ERRORS:
        return "errored"
    if record.score is not None:
        return "passed" if record.score else "wrong"
    return "unfinished" if outcome == "cancelled" else "unverified"


def _conversation_result(session):
    """How one conversation session counts."""
    if session["status"] == "pass":
        return "passed"
    if session["status"] == "fail":
        return "errored" if session["reason"] == "protocol_or_api_failure" else "wrong"
    return "unfinished" if session["reason"] in {"not_started", "budget_exhausted", "cancelled"} else "unverified"


def _tool_attempts(cases, records, results, conversations):
    """One row per case, problems first; attempts never started count as unfinished."""
    counts = defaultdict(Counter)
    for record, result in results:
        counts[_case_id(record)][result] += 1
    for session in conversations:
        counts[session["fixture_id"], session["mode"]][_conversation_result(session)] += 1
    last = {_case_id(record): record for record in records if record.workload.get("selection") != "forced diagnostic"}
    rows = []
    for case_id, case in cases.items():
        count = counts[case_id]
        # The runner gives up on a case whose first attempt ends in a request error.
        not_repeated = (count.total() == 1 < case.attempts and case_id in last
                        and request_outcome(last[case_id]) in REQUEST_OUTCOME_ERRORS)
        count["unfinished"] += max(0, case.attempts - count.total())
        condition = condition_for(case.scenario)
        rows.append({
            "condition_id": condition["id"], "name": condition["label"], "kind": case.kind,
            "fixture_id": case.fixture.fixture_id, "mode": case.mode, "planned": case.attempts,
            **{name: count[name] for name in ("passed", "wrong", "errored", "unverified", "unfinished")},
            "not_repeated": not_repeated,
            "status": "fail" if count["wrong"] or count["errored"] else
                      "inconclusive" if count["unverified"] or count["unfinished"] else "pass",
        })
    return sorted(rows, key=lambda row: ("fail", "inconclusive", "pass").index(row["status"]))


def _evaluate_tools(records, conversations, config, metrics):
    status, summary, reason = "pass", _WORKLOAD_OBSERVED, None
    auto = [r for r in records if r.workload.get("selection") in {"automatic", "contract"}]
    results = [(record, _response_result(record)) for record in auto]
    cases = {(case.fixture.fixture_id, case.mode): case for case in tool_cases(config) if case.kind != "forced"}
    observed = Counter(_case_id(r) for r in auto)
    observed.update((session["fixture_id"], session["mode"]) for session in conversations
                    if session["status"] in {"pass", "fail"})
    metrics["conversations"] = conversations
    metrics["attempts"] = _tool_attempts(cases, records, results, conversations)
    complete_coverage = observed == Counter({case_id: case.attempts for case_id, case in cases.items()})
    metrics["forced_diagnostic"] = [
        {"request_id": r.id, "status": r.status, "score": r.score,
         "reason": r.error or r.score_message}
        for r in records if r.workload.get("selection") == "forced diagnostic"
    ]
    metrics["outcomes"] = [
        {"request_id": r.id, "fixture_id": r.workload.get("tool_fixture_id"),
         "mode": r.workload.get("mode"), "selection": r.workload.get("selection"),
         "score": r.score,
         **(r.tool_evaluation.model_dump() if r.tool_evaluation else {})}
        for r in records
    ]
    metrics["parity"] = {
        "status": "not_established", "basis": "independent_generations",
        "reason": "Each mode is checked against its fixture. Independent generations "
                  "can differ; these outcomes do not establish parser loss or exact parity.",
    }
    metrics["missing_cases"] = [
        {"fixture_id": fixture_id, "mode": mode}
        for fixture_id, mode in sorted(case_id for case_id, case in cases.items()
                                       if observed[case_id] < case.attempts)
    ]
    metrics["capability_support"] = (
        "observed for configured fixtures"
        if complete_coverage and all(r.score is True for r in auto)
        and all(session["status"] == "pass" for session in conversations)
        else "rejected or unverified; see request outcomes"
    )
    failing = [record for record, result in results if result in {"wrong", "errored"}]
    failed_conversations = [session for session in conversations if session["status"] == "fail"]
    unverified_conversations = [session for session in conversations if session["status"] == "inconclusive"]
    if failing or failed_conversations:
        components = [
            name for name in TOOL_EVALUATION_COMPONENTS
            if any((outcome := getattr(r.tool_evaluation, name, None)) is not None
                   and outcome.status == "fail" for r in failing)
        ]
        if any(result == "errored" for _, result in results):
            components.append("request_error")
        if failed_conversations:
            components.append("conversation")
        failed_cases = {_case_id(r) for r in failing}
        failed_cases.update((session["fixture_id"], session["mode"]) for session in failed_conversations)
        conversation_reasons = list(dict.fromkeys(session["reason"] for session in failed_conversations))
        status, summary, reason = (
            "fail",
            "Required tool fixture failed; declared choice, text and calls must pass. "
            "No tools were executed.",
            rc.reason("tool_fixture_failed", failed_components=components, count=len(failed_cases),
                      conversation_reasons=conversation_reasons)
            if conversation_reasons else
            rc.reason("tool_fixture_failed", failed_components=components, count=len(failed_cases)),
        )
    elif any(r.score is None for r in auto) or unverified_conversations:
        conversation_reasons = list(dict.fromkeys(
            "run_refused" if session["reason"] == "budget_exhausted" else session["reason"]
            for session in unverified_conversations
        ))
        status, summary, reason = (
            "inconclusive", "Tool fixture evaluation could not establish correctness. See component outcomes.",
            rc.reason("tool_evaluation_unverified", conversation_reasons=conversation_reasons)
            if conversation_reasons else rc.reason("tool_evaluation_unverified"),
        )
    elif not complete_coverage:
        status, summary, reason = (
            "inconclusive",
            "Tool fixture coverage unfinished. Legacy forced selection is separate diagnostic evidence.",
            rc.reason("tool_coverage_incomplete", count=len(metrics["missing_cases"])),
        )
    return status, summary, reason


def _workload_limits(check, assessed, config, quality, stats, violations, missing_timing,
                     metrics, verdict, *, unfinished, no_records, prefix_rejected):
    status, summary, reason = verdict
    minimum = config.limits.min_samples
    saturated = quality["status"] == "client_delayed"
    assessed_stats = stats(assessed)
    prefix_rejected_ids = {r.id for r in prefix_rejected}
    if check == "prefix":
        metrics["context_rejections"] = len(prefix_rejected)
    budget_records = [r for r in assessed if check in {"prefix", "sessions", "tools"}
                      and request_outcome(r) == "budget_exhausted"]
    if check in {"prefix", "sessions", "tools"}:
        metrics["reasoning_budget_unscored"] = len(budget_records)
    successful = assessed_stats["completed"] + (len(budget_records) if check == "prefix" else 0)
    if check != "tools" and successful < minimum and status != "fail":
        status, summary, reason = (
            "inconclusive", "Too few successful samples for workload acceptance.",
            rc.reason("too_few_samples", completed=successful, required=minimum),
        )
    errors = stats([r for r in assessed if not (
        (check == "consistency" and r.logprob_evidence and
         r.logprob_evidence.status == "rejected" and config.consistency.logprobs and
         config.consistency.logprobs.support == "discover")
        or (r.tool_conversation and r.tool_conversation["status"] == "inconclusive")
        or r.id in prefix_rejected_ids
    )])["error_rate"]
    if budget_records or prefix_rejected:
        metrics["failed"] -= stats(budget_records + prefix_rejected)["failed"]
        metrics["error_rate"] = errors
    cap_violations = [
        r.id
        for r in assessed
        if r.completion_tokens is not None and r.completion_tokens > r.requested_max_tokens
    ]
    metrics["output_cap_violations"] = cap_violations
    if check == "consistency":
        metrics["correctness_observed"] = (assessed_stats["correct"] / assessed_stats["scored"]
                                            if assessed_stats["scored"] else None)
    failed_tasks = sum(r.score is False for r in assessed) if check != "consistency" else 0
    violated = [name for name, hit in (
        ("output_cap", bool(cap_violations)), ("task_check", failed_tasks > 0),
        ("error_rate", errors is not None and errors > config.limits.max_error_rate),
    ) if hit]
    if violated:
        status, summary, reason = (
            "fail",
            "Workload task checks or request errors violated configured limits; variation and telemetry are assessed separately.",
            rc.reason("workload_limits_violated", violated=violated, cap_violations=len(cap_violations),
                      failed_tasks=failed_tasks, error_rate=errors, max_error_rate=config.limits.max_error_rate)
            if errors is not None else
            rc.reason("workload_limits_violated", violated=violated, cap_violations=len(cap_violations),
                      failed_tasks=failed_tasks, max_error_rate=config.limits.max_error_rate),
        )
    timing = violations(assessed, config.limits)
    missing = missing_timing(assessed, config.limits) if assessed else []
    if missing:
        metrics["missing_timing_metrics"] = missing
        if check != "tools" and status != "fail":
            status, summary, reason = (
                "inconclusive",
                "Configured workload timing limits cannot be checked with available measurements.",
                rc.reason("missing_timing", missing_metrics=missing),
            )
    if timing:
        metrics["timing_violations"] = timing
        qualified = qualified_violations(assessed, config.limits, quality)
        if qualified:
            metrics["qualified_timing_violations"] = qualified
            status, summary, reason = (
                "fail", "Workload exceeded configured timing limits without overlapping client scheduling delay.",
                rc.reason("timing_limit_exceeded", violations=len(qualified), qualified=True),
            )
        elif saturated and status != "fail":
            status, summary, reason = (
                "inconclusive",
                "Client scheduling delay prevents attributing timing violations to the endpoint.",
                rc.reason("client_delayed", violations=len(timing)),
            )
        elif not saturated:
            status, summary, reason = (
                "fail", "Workload exceeded configured timing limits.",
                rc.reason("timing_limit_exceeded", violations=len(timing), qualified=False),
            )
    if (
        saturated
        and check != "tools"
        and status != "fail"
        and any((config.limits.first_output_ms, config.limits.latency_ms,
                 config.limits.stream_gap_ms,
                 config.limits.min_output_tokens_per_second))
    ):
        status, summary, reason = (
            "inconclusive",
            "Client scheduling delay prevents qualifying configured workload timing limits.",
            rc.reason("client_delayed"),
        )
    if (unfinished or no_records) and status == "pass":
        status, summary, reason = (
            "inconclusive",
            "Requested workload coverage unfinished within shared budgets.",
            rc.reason("unfinished", no_records=no_records),
        )
    if prefix_rejected and status != "fail":
        status, summary, reason = (
            "inconclusive", "Server rejected a Giraffe-built prefix prompt for context length; token admission estimate did not fit.",
            rc.reason("context_length_rejected", rejected=len(prefix_rejected)),
        )
    return status, summary, reason


def evaluate_workload(check, records, config, quality, stats, violations, missing_timing, *,
                      unfinished, observation, delays, prefix, prefix_rejected, session_stop_codes):
    metrics = stats(records)
    metrics["timing_quality"] = quality
    scenarios = _scenario_records(records)
    groups = _buckets(scenarios, stats, check)
    metrics["buckets"] = groups
    minimum = config.limits.min_samples
    assessed = records
    verdict = "pass", _WORKLOAD_OBSERVED, None
    if check == "prefix":
        status, summary, reason, reuse_metrics = prefix
        metrics.update(reuse_metrics)
        verdict = status, summary, reason
    elif check == "consistency":
        verdict = _evaluate_consistency(records, scenarios, groups, config.consistency, minimum, metrics)
    elif check == "sessions":
        verdict = _evaluate_sessions(records, observation.get("sessions"), session_stop_codes,
                                     config.sessions, minimum, delays, stats, metrics)
    elif check == "tools":
        verdict = _evaluate_tools(records, observation.get("tool_conversations", []), config, metrics)
        assessed = [r for r in records if r.workload.get("selection") in {"automatic", "contract", "conversation"}
                    and not is_discovery_rejection(r)]
    status, summary, reason = _workload_limits(
        check, assessed, config, quality, stats, violations, missing_timing, metrics, verdict,
        unfinished=unfinished, no_records=not records, prefix_rejected=prefix_rejected,
    )
    if (check == "tools" and status == "inconclusive" and unfinished
            and not any(row["unverified"] for row in metrics["attempts"])):
        # Lets finalization name the budget, deadline or stop instead of the server's tool setup.
        metrics["reason_code"] = "unfinished"
    if check == "consistency" and config.consistency.logprobs:
        probability = metrics["logprobs"]
        if not probability["strict"] and any(
            row["token_divergences"] or row["top_k_membership_changes"] or
            (row["max_absolute_delta"] is not None and
             row["max_absolute_delta"] > (probability["tolerance"] or 0))
            for row in probability["conditions"] + probability["cross_conditions"]
        ):
            summary += " Probability variation observed; enable strict to enforce."
        delta = probability["max_cross_level_delta"]
        summary += (f" Maximum cross-level delta: {delta if delta is not None else 'unavailable'}; "
                    f"token divergences: {probability['cross_level_token_divergences']}.")
    if check == "consistency" and (correctness := metrics.get("correctness_observed")) is not None and correctness < 1:
        summary += f" correctness_observed: {correctness}."
    if check == "sessions" and status == "pass" and config.sessions.profile == "performance":
        summary = ("Concurrent conversation performance met configured limits." if any(value is not None for value in (
            config.limits.first_output_ms, config.limits.latency_ms, config.limits.stream_gap_ms,
            config.limits.min_output_tokens_per_second)) else
            "Concurrent conversations completed; performance was measured but no timing limits are configured.") + (
            " Answer quality was not assessed; capped replies are reported separately.")
    return status, summary, reason, metrics
