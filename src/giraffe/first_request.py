"""The saved question an operator chose as the first inference request after a restart.

One rule for sending it again, and one derivation of its report lines for the terminal, Markdown, run page and
HTML export. The lines rest only on saved records and on the restart observation.
"""
from __future__ import annotations

from . import reason_codes as rc, states
from .display_format import elapsed, number
from .models import RequestRecord, RunReport
from .request_outcome import request_outcome

MAX_ATTEMPTS = 2
FIRST_REQUEST_TITLE = "First request after restart"


def server_answered(record: RequestRecord | None) -> bool:
    """A complete reply proves readiness, including one that spent its output cap on reasoning."""
    return record is not None and request_outcome(record) in {"ok", "budget_exhausted"}


def may_retry(record: RequestRecord | None) -> bool:
    """Only a sent request that failed as a starting server's would: a timeout, lost connection, 429 or 5xx.

    A received error status decides alone: a rejection stays one even if reading its body then times out.
    """
    if record is None or not record.sent or record.not_dispatched:
        return False
    if _error_status(record):
        return record.http_status == 429 or record.http_status >= 500
    return record.status == "timeout" or record.error_code == rc.REQUEST_FAILED


def _error_status(record: RequestRecord) -> bool:
    """The client reads an answer from any 2xx reply."""
    return record.http_status is not None and not 200 <= record.http_status < 300


def first_request_lines(report: RunReport) -> dict[str, list[str]]:
    """Per target, what the chosen question measured; empty unless one was chosen for a requested restart."""
    records = {record.id: record for record in report.requests}
    result = {}
    for target, observation in (report.observations.get("targets") or {}).items():
        restart = (observation or {}).get("restart") or {}
        if not (first := restart.get("first_request")):
            continue
        attempts = [records[item] for item in observation.get("readiness_requests") or [] if item in records]
        attempts = [record for record in attempts if record.sent and not record.not_dispatched]
        lines = [f"Question: {first['case_id']}", _model_line(first.get("model_residency"))]
        lines += [f"{'Retry' if index else 'First attempt'}: {_attempt(record)}"
                  for index, record in enumerate(attempts)]
        if not attempts:
            lines.append("First attempt: not sent." + (f" {restart['reason']}." if restart.get("reason") else ""))
        if restart.get("readiness_ms") is not None:
            ready = restart.get("status") == states.RESTART_READY
            lines.append(f"{'Restart to ready' if ready else 'Restart to giving up'}: "
                         f"{_duration(restart['readiness_ms'])}, including the restart command, readiness polls "
                         "and the attempts above.")
        result[target] = lines
    return result


def _duration(milliseconds: float) -> str:
    return f"{number(milliseconds)} ms" if milliseconds < 1000 else elapsed(milliseconds / 1000)


def _model_line(residency: dict | None) -> str:
    state = (residency or {}).get("state")
    if state == states.RESIDENCY_NOT_RESIDENT:
        return "Model before the first attempt: not loaded, according to the server."
    if state == states.RESIDENCY_RESIDENT:
        return "Model before the first attempt: already loaded, according to the server."
    return "Model before the first attempt: unknown whether it was loaded."


def _attempt(record: RequestRecord) -> str:
    seconds = _duration(record.elapsed_ms)
    outcome = request_outcome(record)
    if outcome == "ok":
        result = f"answered. {_first_answer(record)}; complete after {seconds}."
    elif outcome == "budget_exhausted":
        result = f"no visible answer: reasoning used the whole output cap after {seconds}."
    elif record.termination_reason == "intentional_deadline":
        result = f"timed out after {seconds}, when readiness_timeout_seconds ran out."
    elif outcome == "timeout":
        result = f"timed out after {seconds}."
    elif outcome in {"cancelled", "intentional_stop"}:
        result = f"stopped after {seconds} ({record.error or 'run stopped'})."
    else:
        result = f"failed after {seconds} ({record.error or 'no usable answer'})."
    # A reply cut off while its body was read reports the cut, not the status that decided the retry.
    if _error_status(record) and f"HTTP {record.http_status}" not in result:
        result += f" The server had replied HTTP {record.http_status}."
    if outcome != "ok" and record.answer_read_timestamps_ms:
        result += f" {_first_answer(record)}."
    return result


def _first_answer(record: RequestRecord) -> str:
    # first_output_ms also starts at a tool call, which is not a visible answer.
    if record.answer_read_timestamps_ms:
        return f"First visible answer after {_duration(record.answer_read_timestamps_ms[0])}"
    why = ("streaming is off" if not record.stream else "the reply was a tool call" if record.tool_call_reply
           else "no answer text was timed")
    return f"First visible answer not observed ({why})"
