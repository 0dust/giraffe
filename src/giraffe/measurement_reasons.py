"""Missing performance measurements, recorded before response bodies are discarded."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .models import RequestRecord


MeasurementField = Literal[
    "outcome", "scheduled_ms", "arrival_first_output_ms", "arrival_elapsed_ms", "dispatch_lag_ms",
    "client_preparation_ms", "elapsed_ms",
    "first_output_ms", "last_output_ms", "first_token_ms", "first_reasoning_ms",
    "answer_streaming_ms", "read_gaps_ms", "reasoning_read_gaps_ms",
    "generation_pace", "token_timing", "input_tokens", "completion_tokens",
    "output_tokens", "cached_prompt_tokens", "reasoning_tokens",
]
MeasurementReason = Literal[
    "prepared_failed", "timed_out", "cancelled_by_stop", "cancelled", "intentional_stop",
    "client_failed", "request_failed", "http_error_status", "invalid_reply", "no_answer_text", "reasoning_budget_exhausted",
    "tool_only_reply", "tool_call", "not_streamed", "no_content_event", "no_reasoning",
    "reasoning_untimed", "single_reasoning_read", "read_timestamps_capped", "output_events_capped",
    "short_answer", "single_read", "single_arrival", "single_answer_read", "no_timing",
    "no_usage_counts", "no_prompt_tokens", "no_cached_tokens", "no_reasoning_tokens", "usage_rejected",
    "reasoning_unseparated", "reasoning_inline", "final_only_usage", "unproven_tokens",
    "logprobs_rejected", "logprobs_not_returned", "shape_unverified", "disabled_by_request",
    "no_logprobs_probe", "not_scheduled", "held_concurrency", "zero_elapsed",
]


def _outcome_reason(record: RequestRecord) -> MeasurementReason | None:
    from . import reason_codes as rc
    from .run_evidence import cancelled_by_stop

    if cancelled_by_stop(record):
        return "cancelled_by_stop"
    outcome = record.outcome
    if outcome == "failed":
        if record.error_code == rc.NO_ANSWER_OUTPUT:
            return "no_answer_text"
        if record.error_code == rc.CLIENT_FAILURE:
            return "client_failed"
        if record.termination_reason == "connect_timeout":
            return "timed_out"
        if (type(record.http_status) is int and 400 <= record.http_status <= 599
                and record.error_code in {None, rc.HTTP_ERROR_STATUS, rc.SERVER_REJECTED, rc.CONTEXT_LENGTH_REJECTED}):
            return "http_error_status"
        return "request_failed"
    return {"not_dispatched": "prepared_failed", "timeout": "timed_out", "cancelled": "cancelled",
            "intentional_stop": "intentional_stop", "budget_exhausted": "reasoning_budget_exhausted",
            "invalid": "invalid_reply"}.get(outcome)


def record_engine_reasons(record: RequestRecord) -> None:
    """The engine can override transport cancellation with the enclosing stop."""
    if reason := _outcome_reason(record):
        record.missing_reasons["outcome"] = reason
    if record.scheduled_ms is None:
        held = (record.load_point or {}).get("pattern") in {"concurrent", "interference"}
        record.missing_reasons["scheduled_ms"] = "held_concurrency" if held else "not_scheduled"
    elif record.workload.get("turn_id") is not None:
        # Turns have a due time for client wait but no arrival-rate schedule.
        for field in ("dispatch_lag_ms", "arrival_first_output_ms", "arrival_elapsed_ms"):
            record.missing_reasons[field] = "not_scheduled"
    elif reason := record.missing_reasons.get("first_output_ms"):
        record.missing_reasons["arrival_first_output_ms"] = reason


def record_client_reasons(record: RequestRecord, *, reads_truncated: bool = False,
                          reasoning_usage_seen: bool = False,
                          reasoning_reads_truncated: bool = False) -> None:
    """Finish a client observation while read limits and parsed content are still known."""
    from . import states

    missing = record.missing_reasons
    outcome = _outcome_reason(record)
    # A partial reply can establish reasoning presence, never its absence.
    reasoning = bool(reasoning_usage_seen or record.reasoning.strip() or record.reasoning_stripped or record.reasoning_tokens
                     or record.first_reasoning_ms is not None or record.reasoning_read_timestamps_ms)
    if reasoning or not outcome:
        if record.first_reasoning_ms is None:
            missing["first_reasoning_ms"] = "reasoning_untimed" if reasoning else "no_reasoning"
        reads = len(record.reasoning_read_timestamps_ms)
        if not record.stream:
            missing["reasoning_read_gaps_ms"] = "not_streamed"
        elif reasoning_reads_truncated or (record.read_timestamps_truncated and reads >= 2):
            missing["reasoning_read_gaps_ms"] = "read_timestamps_capped"
        elif reads < 2:
            missing["reasoning_read_gaps_ms"] = missing.get("first_reasoning_ms", "single_reasoning_read")
    if outcome:
        missing["outcome"] = outcome
        return

    if record.elapsed_ms <= 0:
        missing["elapsed_ms"] = "zero_elapsed"
    probe = record.workload.get("token_evidence", {})
    rejected = record.stream and probe.get("usage") == states.TOKEN_EVIDENCE_REJECTED
    if record.input_tokens is None:
        missing["input_tokens"] = "usage_rejected" if rejected else "no_prompt_tokens"
    if record.completion_tokens is None:
        missing["completion_tokens"] = "usage_rejected" if rejected else "no_usage_counts"
    if record.output_tokens is None:
        missing["output_tokens"] = missing.get("completion_tokens", "reasoning_unseparated")
    if record.cached_prompt_tokens is None:
        missing["cached_prompt_tokens"] = "no_cached_tokens"
    # A positive intermediate count establishes presence, never the final total.
    if record.reasoning_tokens is None:
        missing["reasoning_tokens"] = "no_reasoning_tokens" if reasoning else "no_reasoning"
    # Whitespace alongside a call is not an answer-bearing read. A capped
    # stream resets answer_reads, so its zero cannot establish a tool-only reply.
    tool_only = bool(record.tool_calls and not record.answer_reads and not reads_truncated)
    for key in ("first_output_ms", "last_output_ms"):
        if getattr(record, key) is None:
            missing[key] = ("read_timestamps_capped" if reads_truncated else
                            "tool_only_reply" if tool_only else "no_answer_text")
    if record.first_token_ms is None:
        missing["first_token_ms"] = "no_content_event" if record.stream else "not_streamed"
    if not record.stream:
        for key in ("answer_streaming_ms", "read_gaps_ms", "generation_pace", "token_timing"):
            missing[key] = "not_streamed"
        return
    if reason := missing.get("last_output_ms") or missing.get("first_output_ms"):
        missing["answer_streaming_ms"] = reason
    # A cap in either series suppresses both gap distributions. It does not
    # explain a missing interval when the other series never had two reads.
    if reads_truncated or (record.read_timestamps_truncated and record.answer_reads >= 2):
        missing["read_gaps_ms"] = "read_timestamps_capped"
    elif record.answer_reads == 0:
        missing["read_gaps_ms"] = "tool_only_reply" if tool_only else "no_answer_text"
    elif record.answer_reads == 1:
        missing["read_gaps_ms"] = "single_answer_read"

    # Keep the same eligibility and precedence as the value calculators. In
    # particular, a proven one-token answer has no interval even with capped reads.
    if pace := record.generation_pace_reason:
        code = pace[0]
        if tool_only:
            missing["generation_pace"] = "tool_only_reply"
        elif code == "single_read" and reads_truncated:
            missing["generation_pace"] = "read_timestamps_capped"
        elif code == "single_read" and not record.answer_reads:
            missing["generation_pace"] = "no_answer_text"
        elif code == "final_only_usage" and record.output_events_truncated and record.first_read_output_tokens is None:
            missing["generation_pace"] = "output_events_capped"
        elif code == "no_usage":
            missing["generation_pace"] = missing["completion_tokens"]
        else:
            missing["generation_pace"] = code
    if timing := record.token_timing_reason:
        code = timing[0]
        if tool_only:
            missing["token_timing"] = "tool_only_reply"
        # A single retained logprob can match a two-token completion under
        # the stop-token allowance. A capped event list cannot prove that.
        elif code == "truncated" or (code == "short_answer" and record.output_events_truncated
                                     and record.output_tokens > 1):
            missing["token_timing"] = "read_timestamps_capped" if record.read_timestamps_truncated else "output_events_capped"
        elif code == "no_usage":
            missing["token_timing"] = missing["completion_tokens"]
        elif code == "unproven_tokens":
            missing["token_timing"] = {
                states.TOKEN_EVIDENCE_REJECTED: "logprobs_rejected",
                states.TOKEN_EVIDENCE_NOT_RETURNED: "logprobs_not_returned",
                states.TOKEN_EVIDENCE_SUPPORTED: "unproven_tokens",
                "shape_unverified": "shape_unverified",
                "disabled_by_request": "disabled_by_request",
            }.get(probe.get("logprobs"), "unproven_tokens" if probe or record.requested_stream_logprobs
                  else "no_logprobs_probe")
        else:
            missing["token_timing"] = code
