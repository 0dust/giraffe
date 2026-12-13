"""The cancellation check's five results and the overall verdict read from them.

Each section (client cancelled, output limits, follow-up, server stopped, answer) owns its
predicate. ``cancellation_verdict`` decides the overall status only from those sections, so a
section can never contradict the overall verdict.
"""
from __future__ import annotations

from . import reason_codes as rc, states
from .backend_cancellation import (PROBE_PRECEDENCE, REPLY_FINISHED, followup_issue, followup_state,
                                   reply_finished, request_sent, server_stop_reason)
from .check_verdicts import cancellation_pass
from .models import Reason
from .request_outcome import request_outcome

ORDER = ("client_cancelled", "output_limits", "followup", "server_stopped", "answer")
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
    result = {"title": "Cancellation — verify follow-up",
              "completed": outcomes.count("ok") + sum(bool(p.get("followup_valid")) for p in backend_followups),
              "attempted": len(outcomes) + len(backend_followups),
              "not_run": missing + sum(not p.get("followup_id") for p in unfollowed)}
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
    backend_budget = followup_issue(backend_probes, "budget")
    if backend_budget is not None:
        stage, summary = backend_budget
        return result | {"status": "inconclusive", "reason": "reasoning_budget", "backend_stage": stage,
                         "summary": summary}
    if any(r.id in budget for r in probes) or (baseline and baseline.id in budget):
        return result | {"status": "inconclusive", "reason": "reasoning_budget",
                         "summary": "Reasoning exhausted the follow-up output budget before an answer; follow-up inference is unverified."}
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


def answer(records: list, budget: set) -> dict:
    """Completed stop/follow-up answers, scored; interrupted partial outputs are never graded."""
    answers = [r for r in records
               if r.scenario not in {"client_cancel", "client_deadline", "backend_cancel"}
               and (r.scenario in {"cancellation_baseline", "cancellation_probe"} or r.score is not None)]
    scored = [r for r in answers if r.score is not None and r.id not in budget]
    wrong = [r for r in scored if r.score is False]
    status = "fail" if wrong else "pass" if scored and len(scored) == len(answers) else "inconclusive"
    return {"title": "Cancellation — verify answer", "status": status,
            "summary": "Completed stop/follow-up answers are scored separately; interrupted partial outputs are not graded.",
            "correct": sum(r.score is True for r in scored), "scored": len(scored),
            "attempted": len(answers), "evidence_ids": [r.id for r in answers]}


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
        return "inconclusive", after["summary"], after["reason"], [
            rc.reason("reasoning_budget_exhausted", fixture=after.get("backend_stage", "followup"))]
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
        why = rc.reason("missing_judgments", scored=answered["scored"], attempted=answered["attempted"])
        return "inconclusive", "Some completed answer fixtures could not be scored.", "unscored_answers", [why]
    if server["status"] != "pass":
        why = server_stop_reason(metrics["backend_cancellation"], server)
        return "inconclusive", cancellation_pass(metrics, server), "server_" + server["reason"], rc.lead(why, [])
    return "pass", cancellation_pass(metrics, server), None, []
