"""Assess captured interaction evidence independently of the request runner."""

from collections import Counter

from .fixtures import final_answer
from .logprob_workload import corpus_width, sample_count, summarize_logprobs
from .overlap import NEEDS_STREAM, evidenced_overlap
from .request_outcome import request_outcome
from .session_metrics import performance
from .states import REQUEST_OUTCOME_ERRORS
from .timing import qualified_violations
from .tool_checks import is_discovery_rejection, resolved_tool_fixtures, resolved_tool_modes


_WORKLOAD_OBSERVED = "Bounded workload observed; untested combinations remain unverified."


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
    status, summary = "pass", _WORKLOAD_OBSERVED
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
            status, summary = (
                "fail",
                "Configured strict consistency violated; correctness is reported independently.",
            )
        if len(hashes) > 1 and not settings.strict and status == "pass":
            status, summary = "inconclusive", "Answer variation observed; enable strict to enforce."
        if (
            len(items) < entry["expected_samples"]
            or sum(hashes.values()) < minimum
            or sum(r.valid and r.status == "completed" and r.finish_reason != "length"
                   and r.workload.get("load_qualified", False) for r in items) < minimum
        ):
            if status != "fail":
                status, summary = (
                    "inconclusive",
                    "Repetition/load coverage lacks sufficient samples or server-evidenced overlap (overlapping streamed output).",
                )

    if settings.logprobs:
        metrics["logprobs"] = summarize_logprobs(records, settings, min_samples=minimum)
        probability_status = metrics["logprobs"]["status"]
        reasons = list(dict.fromkeys(reason for row in metrics["logprobs"]["conditions"] for reason in row["coverage_reasons"]))
        if probability_status == "fail" or (probability_status == "inconclusive" and status == "pass"):
            status, summary = probability_status, "Token probability consistency or capability expectation is not satisfied; see independent probability outcomes."
        elif status == "pass":
            summary = "Token probability comparison completed (" + probability_status + "); answer correctness is separate."
        if probability_status == "inconclusive" and status != "fail" and reasons:
            summary += " " + " ".join(reason[:1].upper() + reason[1:].rstrip(".") + "." for reason in reasons)
        return status, summary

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
                status, summary = "fail", "Strict cross-level answer consistency violated against level-1 modal answer."
            elif status == "pass":
                status, summary = "inconclusive", "Cross-level answer variation observed; enable strict to enforce."
        if agreement is None and status != "fail":
            status, summary = "inconclusive", "Missing comparable level-1 answer baseline."
    metrics["cross_level"] = comparisons
    return status, summary


def _evaluate_sessions(records, observation, settings, minimum, delays, stats, metrics):
    status, summary = "pass", _WORKLOAD_OBSERVED
    metrics["sessions"] = observation
    metrics["conversation_performance"] = performance(metrics["sessions"], records, stats)
    if not metrics["sessions"] or any(
        s["stop_reason"] for s in metrics["sessions"]["sessions"]
    ):
        status, summary = (
            "inconclusive",
            "Sessions stopped at a failure or budget; complete conversation coverage not established.",
        )
    completed_sessions = {mode: sum(s["mode"] == mode and not s["stop_reason"]
        and s["completed_turns"] == s["planned_turns"]
        for s in (metrics["sessions"] or {}).get("sessions", []))
        for mode in settings.modes}
    metrics["completed_sessions_per_mode"] = completed_sessions
    if any(count < minimum for count in completed_sessions.values()) and status != "fail":
        status, summary = "inconclusive", "Insufficient completed independent sessions per mode."
    metrics["configured_session_concurrency"] = settings.concurrency
    metrics["evidenced_session_overlap"] = max((evidenced_overlap(r, [other for other in records
        if other is r or other.workload.get("session_id") != r.workload.get("session_id")], delays)
        for r in records), default=0)
    metrics["conversation_performance"]["evidenced_overlap"] = metrics["evidenced_session_overlap"]
    if status != "fail" and (settings.concurrency < 2 or metrics["evidenced_session_overlap"] < 2):
        status, summary = "inconclusive", (
            "Conversations were not observed concurrently: "
            + ("session concurrency is below two." if settings.concurrency < 2 else
               "no session turn's output overlapped another conversation's output; "
               + (NEEDS_STREAM if not any(r.stream for r in records) else "client overlap alone does not show server concurrency") + "."))
    return status, summary


def _evaluate_tools(records, conversations, config, metrics):
    status, summary = "pass", _WORKLOAD_OBSERVED
    auto = [r for r in records if r.workload.get("selection") in {"automatic", "contract"}]
    expected_cases = {(fixture.fixture_id, mode)
                      for fixture in resolved_tool_fixtures(config)
                      for mode in resolved_tool_modes(config)}
    expected_cases.update((fixture.fixture_id, mode)
                          for fixture in (config.tool_checks.conversations if config.tool_checks else [])
                          for mode in resolved_tool_modes(config))
    observed_cases = [(r.workload.get("tool_fixture_id"), r.workload.get("mode"))
                      for r in auto]
    observed_cases += [(session["fixture_id"], session["mode"]) for session in conversations
                       if session["status"] in {"pass", "fail"}]
    metrics["conversations"] = conversations
    complete_coverage = (len(observed_cases) == len(expected_cases)
                         and set(observed_cases) == expected_cases)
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
        for fixture_id, mode in sorted(expected_cases - set(observed_cases))
    ]
    metrics["capability_support"] = (
        "observed for configured fixtures"
        if complete_coverage and all(r.score is True for r in auto)
        and all(session["status"] == "pass" for session in conversations)
        else "rejected or unverified; see request outcomes"
    )
    if any(not is_discovery_rejection(r) and
           (r.score is False or request_outcome(r) in REQUEST_OUTCOME_ERRORS) for r in auto) or any(
               session["status"] == "fail" for session in conversations):
        status, summary = (
            "fail",
            "Required tool fixture failed; declared choice, text and calls must pass. "
            "No tools were executed.",
        )
    elif any(r.score is None for r in auto) or any(session["status"] == "inconclusive" for session in conversations):
        status, summary = "inconclusive", "Tool fixture evaluation could not establish correctness. See component outcomes."
    elif not complete_coverage:
        status, summary = (
            "inconclusive",
            "Tool fixture coverage unfinished. Legacy forced selection is separate diagnostic evidence.",
        )
    return status, summary


def _workload_limits(check, assessed, config, quality, stats, violations, missing_timing,
                     metrics, verdict, *, unfinished, prefix_rejected):
    status, summary = verdict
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
        status, summary = "inconclusive", "Too few successful samples for workload acceptance."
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
    if (
        cap_violations
        or (check != "consistency" and any(r.score is False for r in assessed))
        or (errors is not None and errors > config.limits.max_error_rate)
    ):
        status, summary = (
            "fail",
            "Workload task checks or request errors violated configured limits; variation and telemetry are assessed separately.",
        )
    timing = violations(assessed, config.limits)
    missing = missing_timing(assessed, config.limits) if assessed else []
    if missing:
        metrics["missing_timing_metrics"] = missing
        if check != "tools" and status != "fail":
            status, summary = (
                "inconclusive",
                "Configured workload timing limits cannot be checked with available measurements.",
            )
    if timing:
        metrics["timing_violations"] = timing
        qualified = qualified_violations(assessed, config.limits, quality)
        if qualified:
            metrics["qualified_timing_violations"] = qualified
            status, summary = "fail", "Workload exceeded configured timing limits without overlapping client scheduling delay."
        elif saturated and status != "fail":
            status, summary = (
                "inconclusive",
                "Client scheduling delay prevents attributing timing violations to the endpoint.",
            )
        elif not saturated:
            status, summary = "fail", "Workload exceeded configured timing limits."
    if (
        saturated
        and check != "tools"
        and status != "fail"
        and any((config.limits.first_output_ms, config.limits.latency_ms,
                 config.limits.stream_gap_ms,
                 config.limits.min_output_tokens_per_second))
    ):
        status, summary = (
            "inconclusive",
            "Client scheduling delay prevents qualifying configured workload timing limits.",
        )
    if unfinished and status == "pass":
        status, summary = (
            "inconclusive",
            "Requested workload coverage unfinished within shared budgets.",
        )
    if prefix_rejected and status != "fail":
        status, summary = "inconclusive", "Server rejected a Giraffe-built prefix prompt for context length; token admission estimate did not fit."
    return status, summary


def evaluate_workload(check, records, config, quality, stats, violations, missing_timing, *,
                      unfinished, observation, delays, prefix, prefix_rejected):
    metrics = stats(records)
    metrics["timing_quality"] = quality
    scenarios = _scenario_records(records)
    groups = _buckets(scenarios, stats, check)
    metrics["buckets"] = groups
    minimum = config.limits.min_samples
    assessed = records
    verdict = "pass", _WORKLOAD_OBSERVED
    if check == "prefix":
        status, summary, reuse_metrics = prefix
        metrics.update(reuse_metrics)
        verdict = status, summary
    elif check == "consistency":
        verdict = _evaluate_consistency(records, scenarios, groups, config.consistency, minimum, metrics)
    elif check == "sessions":
        verdict = _evaluate_sessions(records, observation.get("sessions"), config.sessions, minimum, delays, stats, metrics)
    elif check == "tools":
        verdict = _evaluate_tools(records, observation.get("tool_conversations", []), config, metrics)
        assessed = [r for r in records if r.workload.get("selection") in {"automatic", "contract", "conversation"}
                    and not is_discovery_rejection(r)]
    status, summary = _workload_limits(check, assessed, config, quality, stats, violations, missing_timing,
                                       metrics, verdict, unfinished=not records or unfinished,
                                       prefix_rejected=prefix_rejected)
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
    return status, summary, metrics
