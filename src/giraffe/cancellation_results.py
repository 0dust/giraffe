"""The cancellation check's five results and the overall verdict read from them.

Each section (client cancelled, output limits, follow-up, server stopped, answer) owns its
predicate. ``cancellation_verdict`` decides the overall status only from those sections, so a
section can never contradict the overall verdict.
"""
from __future__ import annotations

import re

from . import reason_codes as rc, states
from .backend_cancellation import (PROBE_PRECEDENCE, REPLY_FINISHED, followup_issue, followup_state,
                                   reply_finished, request_sent, server_stop_reason)
from .check_verdicts import cancellation_pass, fixture_attribution, followup_misses
from .models import Reason
from .request_outcome import request_outcome

ORDER = ("client_cancelled", "output_limits", "followup", "server_stopped", "answer")
ANSWER_GRADING_VERSION = 2
NOT_EXERCISED = "Client disconnect or follow-up inference could not be exercised."


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def client_cancelled(cancelled: list, chunks: int, stream: bool) -> dict:
    """Every client_cancel stream was cut after ``chunks`` generated chunks, with output seen first."""
    def cut(r) -> bool:
        return (r.status == "cancelled" and any(
                    value is not None and 0 <= value <= (r.client_cancelled_ms if r.client_cancelled_ms is not None else r.elapsed_ms)
                    for value in (r.first_output_ms, r.first_reasoning_ms))
                and r.client_cancelled_at_ns is not None and r.finish_reason is None
                and (r.generation_chunks or r.answer_chunks) >= chunks)

    done = sum(cut(r) for r in cancelled)
    result = {"title": "Cancellation — verify client cancelled", "cancelled": done,
              "attempted": len(cancelled), "cancel_after_chunks": chunks}
    if not stream:
        return result | {"status": "inconclusive", "reason": "no_stream", "summary": "Client cancellation requires streaming."}
    if not cancelled:
        return result | {"status": "inconclusive", "reason": "not_run", "summary": "No client cancellation request ran."}
    if done == len(cancelled):
        return result | {"status": "pass", "reason": "cancelled",
                         "summary": f"The client cancelled every stream after {chunks} generated chunks."}
    # A reply that ended on its own before the trigger: at the cap, coalesced by buffering, or short.
    finished = {reply_finished(r, chunks) for r in cancelled if not cut(r) and r.status == "completed" and r.finish_reason}
    if finished:
        reason = next(code for code in PROBE_PRECEDENCE if code in finished)
        return result | {"status": "inconclusive", "reason": reason, "summary": REPLY_FINISHED}
    return result | {"status": "inconclusive", "reason": "not_exercised",
                     "summary": "A client cancellation request ended before output was cut after the trigger."}


def output_limits(*, caps: list, bad_caps: list, unverified_caps: list, failed_limits: list, stop_status: str,
                  stop_spent: bool) -> dict:
    """Output cap and stop sequence held; ``stop_status`` is the stop_enforcement status.

    ``caps`` are the output-cap requests that ran: the cap passes only when at least one was
    checked and every one held.
    """
    cap = "fail" if bad_caps else "inconclusive" if unverified_caps or not caps else "pass"
    result = {"title": "Cancellation — verify output cap and stop sequence", "output_cap": cap,
              "stop_sequence": stop_status, "failed_requests": len(failed_limits)}
    facts = [(code, text) for present, code, text in (
        (bad_caps, "output_cap", "the server exceeded the requested output cap"),
        (stop_status == "fail", "stop_ignored", "the server did not stop at the configured stop sequence"),
        (failed_limits, "limit_requests_failed", "output-limit requests failed")) if present]
    if facts:
        return result | {"status": "fail", "reason": facts[0][0], "facts": facts,
                         "summary": _cap("; ".join(text for _, text in facts)) + "."}
    if stop_status != "pass":
        return result | ({"status": "inconclusive", "reason": "reasoning_budget",
                          "summary": "Reasoning exhausted the stop fixture's output budget before an answer; stop enforcement is unverified."}
                         if stop_spent else
                         {"status": "inconclusive", "reason": "stop_unverified",
                          "summary": "Server stop enforcement lacks a matching full-output control or stop finish reason."})
    if unverified_caps:
        return result | {"status": "inconclusive", "reason": "usage_missing", "unverified": len(unverified_caps),
                         "summary": "Output token usage or a usable token bound is missing; output cap compliance is unverified."}
    if not caps:
        return result | {"status": "inconclusive", "reason": "cap_not_run",
                         "summary": "No output-cap request ran, so output cap compliance is unverified."}
    return result | {"status": "pass", "reason": "held", "summary": "The server honoured the output cap and the stop sequence."}


def followup(*, probes: list, planned: int, budget: set, baseline, delayed: bool, compared: bool, backend: dict) -> dict:
    """Requests after cancellation completed, on time against the pre-cancellation baseline.

    Server-stop probes count here too: their uncancelled reference, their own generation and
    their follow-up are inference health, not server stop. A probe whose follow-up the run ended
    or never sent leaves follow-up inference after it unverified (``followup_state``).
    """
    outcomes = [request_outcome(r) for r in probes if request_sent(r)]
    probe_errors = any(outcome in states.REQUEST_OUTCOME_ERRORS for outcome in outcomes)
    missing = max(0, planned - len(outcomes))
    backend_probes = backend.get("probes", [])
    backend_failure = followup_issue(backend_probes, "failure")
    backend_followups = [probe for probe in backend_probes if probe.get("followup_id")]
    unfollowed = [probe for probe in backend_probes if followup_state(probe) == "not_run"]
    backend_missing = sum(not p.get("followup_id") for p in unfollowed)
    backend_budget = followup_issue(backend_probes, "budget")
    baseline_budget = bool(baseline and baseline.id in budget)
    result = {"title": "Cancellation — verify follow-up",
              "completed": outcomes.count("ok") + sum(bool(p.get("followup_valid")) for p in backend_followups),
              "attempted": len(outcomes) + len(backend_followups),
              "not_run": missing + backend_missing, "client_not_run": missing, "backend_not_run": backend_missing,
              "delayed": delayed, "baseline_budget": baseline_budget,
              "backend_issues": {outcome: {"stage": issue[0], "summary": issue[1]}
                                 for outcome, issue in (("failure", backend_failure), ("budget", backend_budget))
                                 if issue is not None}}
    if probe_errors or backend_failure is not None:
        if probe_errors:
            text = "follow-up requests failed after client cancellation"
        else:
            result["backend_stage"], summary = backend_failure
            text = summary[:1].lower() + summary[1:].rstrip(".")
        return result | {"status": "fail", "reason": "followup_failed", "facts": [("followup_failed", text)],
                         "summary": _cap(text) + "."}
    if not outcomes:
        return result | {"status": "inconclusive", "reason": "not_run", "summary": "No follow-up request ran after cancellation."}
    if unfollowed:
        cause = next((probe["interrupted_by"] for probe in unfollowed if probe.get("interrupted_by")), None)
        return result | {"status": "inconclusive", "reason": "followup_not_run",
                         "summary": "A server-stop probe's follow-up did not complete before the run ended"
                                    + (f" ({cause.rstrip('.')})" if cause else "")
                                    + ", so inference after that cancellation is unverified."}
    if backend_budget is not None:
        stage, summary = backend_budget
        return result | {"status": "inconclusive", "reason": "reasoning_budget", "backend_stage": stage,
                         "summary": summary}
    if any(r.id in budget for r in probes):
        return result | {"status": "inconclusive", "reason": "reasoning_budget",
                         "summary": "Reasoning exhausted the follow-up output budget before an answer; follow-up inference is unverified."}
    if baseline_budget:
        return result | {"status": "inconclusive", "reason": "reasoning_budget",
                         "budget_phase": rc.ANSWER_WINDOWS[baseline.scenario],
                         "summary": "Reasoning exhausted the pre-cancellation baseline's output budget before an answer; follow-up delay cannot be compared."}
    if missing or any(outcome != "ok" for outcome in outcomes):
        return result | {"status": "inconclusive", "reason": "followup_not_run",
                         "summary": "The run ended before all planned follow-ups after client cancellation completed."}
    if delayed:
        return result | {"status": "inconclusive", "reason": "followup_delayed",
                         "summary": "follow-up delayed after cancellation; server may still be generating cancelled requests."}
    if not compared:
        return result | {"status": "inconclusive", "reason": "no_baseline_compare",
                         "summary": "Follow-up first output could not be compared with a pre-cancellation baseline."}
    return result | {"status": "pass", "reason": "completed",
                     "summary": "Follow-up requests after cancellation completed without delay."}


def _reply_diagnostics(followups: list, sent: list, outcomes: dict[str, str], health: dict) -> tuple[str, dict[str, str]]:
    clients = [r for r in sent if r.scenario == "cancellation_probe"]
    backend = [r for r in sent if r.scenario == "backend_cancel_followup"]
    client_errors = sum(outcomes[r.id] in states.REQUEST_OUTCOME_ERRORS for r in clients)
    backend_errors = sum(outcomes[r.id] in states.REQUEST_OUTCOME_ERRORS for r in backend)
    client_budget = sum(outcomes[r.id] == "budget_exhausted" for r in clients)
    backend_budget = sum(outcomes[r.id] == "budget_exhausted" for r in backend)
    incomplete = sum(outcome in {"cancelled", "intentional_stop"} for outcome in outcomes.values())
    client_prep = sum(r.not_dispatched and r.scenario == "cancellation_probe" for r in followups)
    backend_prep = sum(r.not_dispatched and r.scenario == "backend_cancel_followup" for r in followups)
    prep = client_prep + backend_prep
    client_unsent = max(0, health["client_not_run"] - client_prep)
    backend_unsent = max(0, health["backend_not_run"] - backend_prep)
    details = {key: text for key, present, text in (
        ("client_error", client_errors, f"{client_errors} of {len(clients)} follow-up requests failed after client cancellation"),
        ("backend_error", backend_errors, f"{backend_errors} of {len(backend)} backend follow-up requests failed"),
        ("client_unsent", client_unsent, f"{client_unsent} of {len(clients) + health['client_not_run']} client follow-ups were not sent"),
        ("backend_unsent", backend_unsent, f"{backend_unsent} backend follow-up{'s were' if backend_unsent > 1 else ' was'} "
                                           "not sent; inference after cancellation is unverified"),
        ("not_dispatched", prep, f"{prep} follow-up{'s' if prep > 1 else ''} could not be prepared locally "
                                  f"and {'were' if prep > 1 else 'was'} not sent"),
        ("incomplete", incomplete, f"{incomplete} of {len(sent)} follow-up requests did not complete"),
        ("probe_budget", client_budget, f"{client_budget} of {len(clients)} follow-ups ran out of output budget before an answer"),
        ("backend_budget", backend_budget, f"{backend_budget} backend follow-up{'s' if backend_budget > 1 else ''} "
                                           "ran out of output budget before an answer"),
        ("delayed", health["delayed"],
         "follow-up first output was delayed after cancellation; the server may still be generating cancelled requests"),
        ("baseline_budget", health["baseline_budget"],
         "reasoning exhausted the pre-cancellation baseline's output budget before an answer; follow-up delay cannot be compared"),
        ("no_compare", health["reason"] == "no_baseline_compare",
         "follow-up first output could not be compared with a pre-cancellation baseline"),
    ) if present}
    if client_errors or backend_errors:
        label = "Follow-up request failed"
    elif client_unsent or backend_unsent or prep or incomplete:
        label = "Some follow-ups not completed"
    elif backend_budget:
        label = "Reply without an answer"
    elif health["delayed"]:
        label = "Reply delayed"
    elif any(outcome in {"ok", "budget_exhausted"} for outcome in outcomes.values()):
        label = "Reply received"
    else:
        label = "No reply received"
    return label, details


def answer(records: list, failures: list[dict], health: dict) -> tuple[dict, set[str]]:
    """Grade post-cancellation copies and retain the fixtures whose attribution is shown."""
    followups = [r for r in records if r.scenario in {"cancellation_probe", "backend_cancel_followup"}]
    sent = [r for r in followups if request_sent(r)]
    outcomes = {r.id: request_outcome(r) for r in sent}
    probes = [r for r in sent if r.scenario == "cancellation_probe"]
    scored = [r for r in probes if outcomes[r.id] == "ok" and r.score is not None]
    wrong = {r.fixture_id for r in scored if r.score is False}
    kinds = {row["fixture_id"]: fixture_attribution(row) for row in failures}
    caused = [row for row in failures if row["fixture_id"] in wrong and kinds[row["fixture_id"]] == "condition"]
    other = [row for row in failures if kinds[row["fixture_id"]] != "condition"
             and (row["fixture_id"] in wrong or kinds[row["fixture_id"]] == "baseline")]
    copy_kinds = {kinds[fixture] for fixture in wrong}
    copy_cause = (next(iter(copy_kinds)) if len(copy_kinds) == 1 else "mixed") if copy_kinds else None
    correct = sum(r.score is True for r in scored)
    answers = [r for r in records if request_sent(r)
               and r.scenario not in {"client_cancel", "client_deadline", "backend_cancel"}
               and (r.scenario in {"cancellation_baseline", "cancellation_probe"} or r.score is not None)]
    judgments = [r for r in answers if request_outcome(r) == "ok" and r.score is not None]
    other_unscored = len(answers) - len(judgments) - (len(probes) - len(scored))
    complete = bool(scored) and not health["client_not_run"] and len(judgments) == len(answers)
    status = "fail" if caused else "pass" if complete else "inconclusive"
    copy_label = ("copy score failed" if wrong else "copy score passed" if scored and len(scored) == len(probes) else
                  "copy score incomplete" if scored else "no scored answer")
    reply_label, facts = _reply_diagnostics(followups, sent, outcomes, health)
    faults = {key: facts.pop(key) for key in ("client_error", "backend_error") if key in facts}
    for outcome, issue in health["backend_issues"].items():
        stage = issue["stage"]
        if stage != "followup":
            destination = faults if outcome == "failure" else facts
            destination[f"backend_{stage}_{outcome}"] = issue["summary"].rstrip(".")
    if caused:
        faults["cancel_caused_miss"] = followup_misses(caused, probes)
    if unscored := sum(outcomes[r.id] == "ok" and r.score is None for r in probes):
        facts["unscored"] = f"{unscored} of {len(probes)} answers could not be scored"
    if other_unscored:
        facts["other_unscored"] = f"{other_unscored} answer{'s' if other_unscored > 1 else ''} outside the follow-up probes could not be scored"
    if other:
        facts["other_miss"] = followup_misses(other, probes)
    facts = faults | facts
    clauses = list(facts.values())
    if health["status"] == "pass" and status == "pass":
        clauses.insert(0, "follow-up replies received")
    elif health["status"] != "pass" and not clauses:
        clauses.append(health["summary"].rstrip("."))
    if not clauses:
        clauses.append(f"{correct} of {len(scored)} follow-up answers correct")
    summary = "; ".join(clauses)
    if re.match(r"[a-z][a-z-]* ", summary):
        summary = _cap(summary)
    return ({"title": "Follow-up answer", "grading_version": ANSWER_GRADING_VERSION,
             "status": status, "label": f"{reply_label}, {copy_label}" if sent else "No follow-up sent",
             "summary": summary + ".", "facts": list(facts),
             "copy_cause": copy_cause, "copy_correct": correct, "copy_scored": len(scored),
             "copy_attempted": len(probes), "correct": sum(r.score is True for r in judgments),
             "scored": len(judgments), "attempted": len(answers),
             "replies_received": sum(outcome in {"ok", "budget_exhausted"} for outcome in outcomes.values()),
             "replies_attempted": len(sent), "evidence_ids": [r.id for r in followups]},
            {row["fixture_id"] for row in caused + other})


def cancellation_verdict(sections: dict, metrics: dict, stream: bool) -> tuple[str, str, str | None, list[Reason]]:
    """Return the mechanism verdict and its typed reasons in the same order as the findings.

    The caller independently attributes wrong answers over this result.
    """
    client, limits, after, server, answered = (sections[key] for key in ORDER)
    facts = ([("server_failed", "the server kept generating a cancelled request")] if server["status"] == "fail" else []) + (
        limits.get("facts", []) + after.get("facts", []))
    if facts:
        summary = "Cancellation failed: " + "; ".join(text for _, text in facts) + "."
        return "fail", summary, facts[0][0], [
            rc.mapped_reason(rc.CANCELLATION_FACT_REASONS, code) for code, _ in facts]
    # Genuine server, limit or follow-up failures still count without streaming.
    if not stream:
        return "inconclusive", "client cancellation requires streaming", "no_stream", [rc.reason("no_stream")]
    if client["status"] != "pass" or after["reason"] == "not_run":
        unexercised = [part for absent, part in (
            (client["status"] != "pass", "client_disconnect"), (after["reason"] == "not_run", "followup")) if absent]
        finished = client["reason"].startswith("reply_finished_")
        summary = REPLY_FINISHED if finished else NOT_EXERCISED
        cause = client["reason"] if finished else "not_exercised"
        return "inconclusive", summary, cause, [rc.reason("client_disconnect_not_exercised", unexercised=unexercised)]
    if after["reason"] == "reasoning_budget":
        why = (rc.reason("reasoning_budget_exhausted", phase=after["budget_phase"]) if "budget_phase" in after
               else rc.reason("reasoning_budget_exhausted", fixture=after.get("backend_stage", "followup")))
        return "inconclusive", after["summary"], after["reason"], [why]
    if limits["status"] != "pass":
        if limits["reason"] == "reasoning_budget":
            why = rc.reason("reasoning_budget_exhausted", fixture="stop")
        elif limits["reason"] == "usage_missing":
            why = rc.reason("usage_missing", count=limits["unverified"])
        elif limits["reason"] == "cap_not_run":
            why = rc.reason("cap_not_run")
        else:
            why = rc.reason("stop_unverified")
        return "inconclusive", limits["summary"], limits["reason"], [why]
    if after["status"] != "pass":
        if after["reason"] == "followup_delayed":
            timing = metrics["followup_delay"]
            why = rc.reason("followup_delayed", baseline_ms=timing["baseline_first_output_ms"],
                            followup_ms=timing["followup_first_output_ms"], threshold_ms=timing["threshold_ms"])
        elif after["reason"] == "followup_not_run":
            why = rc.reason("followup_not_run")
        else:
            why = rc.reason("no_baseline_compare")
        return "inconclusive", after["summary"], after["reason"], [why]
    if answered["status"] == "inconclusive":
        why = (rc.reason("missing_judgments", scored=answered["scored"], attempted=answered["attempted"])
               if "other_unscored" in answered["facts"] else
               rc.reason("missing_judgments", scored=answered["copy_scored"], attempted=answered["copy_attempted"]))
        return "inconclusive", "Some completed answer fixtures could not be scored.", "unscored_answers", [why]
    if server["status"] != "pass":
        why = server_stop_reason(metrics["backend_cancellation"], server)
        return "inconclusive", cancellation_pass(metrics, server), "server_" + server["reason"], rc.lead(why, [])
    return "pass", cancellation_pass(metrics, server), None, []
