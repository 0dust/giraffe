"""Closed lists of machine-readable diagnostic codes.

A code labels an existing branch. The code and its parameters come from the
recorded facts at that decision site.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import logging
import math
from typing import Any

from . import states

# Request-level diagnostics: ``RequestRecord.error_code``.
# Codes the readers use.
REASONING_BUDGET_EXHAUSTED = "reasoning_budget_exhausted"
NO_ANSWER_OUTPUT = "no_answer_output"
INTENTIONAL_CANCELLATION = "intentional_cancellation"
REQUEST_FAILED = "request_failed"
TRANSPORT_TIMEOUT = "transport_timeout"
CONTEXT_LENGTH_REJECTED = "context_length_rejected"
HTTP_ERROR_STATUS = "http_error_status"
SERVER_REJECTED = "server_rejected"
IDENTITY_UNAVAILABLE = "identity_unavailable"
IDENTITY_CHANGED = "identity_changed"
# Codes for the other assignment sites.
REQUEST_DEADLINE = "request_deadline"
INTENTIONAL_DEADLINE = "intentional_deadline"
RUN_DURATION_LIMIT = "run_duration_limit"
EXTERNAL_CANCELLATION = "external_cancellation"
USER_STOP = "user_stop"
SERVER_SHUTDOWN = "server_shutdown"
MEMORY_LIMIT = "memory_limit"
ERROR_THRESHOLD = "error_threshold"
RATE_LIMIT_THRESHOLD = "rate_limit_threshold"
ENDPOINT_UNRESPONSIVE = "endpoint_unresponsive"
NOT_PREPARED = "not_prepared"
CLIENT_FAILURE = "client_failure"
LOAD_STAGE_CANCELLED = "load_stage_cancelled"
# Protocol diagnostic groups.
RESPONSE_TOO_LARGE = "response_too_large"
MALFORMED_STREAM = "malformed_stream"
INVALID_JSON = "invalid_json"
INVALID_TEXT = "invalid_text"
ENDPOINT_ERROR_REPORTED = "endpoint_error_reported"
UNEXPECTED_CONTENT_ENCODING = "unexpected_content_encoding"
UNEXPECTED_CONTENT_TYPE = "unexpected_content_type"
INVALID_GATEWAY_USAGE = "invalid_gateway_usage"
INVALID_REQUEST_ID = "invalid_request_id"
INVALID_CHOICES = "invalid_choices"
INVALID_ASSISTANT_MESSAGE = "invalid_assistant_message"
GATEWAY_PROBE_REPLY_UNUSABLE = "gateway_probe_reply_unusable"
CONTENT_AFTER_FINISH = "content_after_finish"
INVALID_TOOL_CALL = "invalid_tool_call"
INVALID_FINISH_REASON = "invalid_finish_reason"
UNUSABLE_FINISH_REASON = "unusable_finish_reason"

REQUEST_ERROR_CODES: frozenset[str] = frozenset(
    {
        REASONING_BUDGET_EXHAUSTED,
        NO_ANSWER_OUTPUT,
        INTENTIONAL_CANCELLATION,
        REQUEST_FAILED,
        TRANSPORT_TIMEOUT,
        CONTEXT_LENGTH_REJECTED,
        HTTP_ERROR_STATUS,
        SERVER_REJECTED,
        IDENTITY_UNAVAILABLE,
        IDENTITY_CHANGED,
        REQUEST_DEADLINE,
        INTENTIONAL_DEADLINE,
        RUN_DURATION_LIMIT,
        EXTERNAL_CANCELLATION,
        USER_STOP,
        SERVER_SHUTDOWN,
        MEMORY_LIMIT,
        ERROR_THRESHOLD,
        RATE_LIMIT_THRESHOLD,
        ENDPOINT_UNRESPONSIVE,
        NOT_PREPARED,
        CLIENT_FAILURE,
        LOAD_STAGE_CANCELLED,
        RESPONSE_TOO_LARGE,
        MALFORMED_STREAM,
        INVALID_JSON,
        INVALID_TEXT,
        ENDPOINT_ERROR_REPORTED,
        UNEXPECTED_CONTENT_ENCODING,
        UNEXPECTED_CONTENT_TYPE,
        INVALID_GATEWAY_USAGE,
        INVALID_REQUEST_ID,
        INVALID_CHOICES,
        INVALID_ASSISTANT_MESSAGE,
        GATEWAY_PROBE_REPLY_UNUSABLE,
        CONTENT_AFTER_FINISH,
        INVALID_TOOL_CALL,
        INVALID_FINISH_REASON,
        UNUSABLE_FINISH_REASON,
    }
)

# Why an answer was not scored, or scored wrong for looping: ``RequestRecord.score_code``.
ANSWER_TRUNCATED = "truncated"
ANSWER_REASONING_ONLY = "reasoning_only"
ANSWER_REPEATED_TEXT = "repeated_text"
SCORE_CODES: frozenset[str] = frozenset({ANSWER_TRUNCATED, ANSWER_REASONING_ONLY, ANSWER_REPEATED_TEXT})

# Client-setup failures carried as ``.code`` on the ``ValueError`` raised while
# building a target's credential headers (read instead of the exception text).
API_KEY_ENV_NOT_SET = "api_key_env_not_set"
HEADER_ENV_NOT_SET = "header_env_not_set"
CLIENT_SETUP_ERROR_CODES: frozenset[str] = frozenset({API_KEY_ENV_NOT_SET, HEADER_ENV_NOT_SET})


# --- Verdict reasons: ``CheckResult.reasons`` -------------------------------------------------
# ``reasons[0]`` is the cause that set the verdict; it matches the check's final summary wherever that
# sentence states an established cause. Later entries are context.
# Each code labels existing branches. A scalar param is a count, limit, duration, boolean,
# closed-vocabulary string or a single Giraffe- or config-defined identifier of at most
# MAX_REASON_STR_CHARS characters (never URLs, paths, exception text, server text or model
# output). A list param is a set from a declared closed vocabulary; anything countable is a count.

PASS, FAIL, INCONCLUSIVE, SKIPPED, BLOCKED = "pass", "fail", "inconclusive", "skipped", "blocked"
NON_PASS = frozenset({FAIL, INCONCLUSIVE, SKIPPED, BLOCKED})
# Param types: "int", "float", "bool", "str", "list[str]".
PARAM_TYPES = frozenset({"int", "float", "bool", "str", "list[str]"})
MAX_REASON_STR_CHARS = 256


@dataclass(frozen=True)
class ReasonSpec:
    """Statuses a code allows when it leads, and its declared params."""
    statuses: frozenset[str]
    required: Mapping[str, str] = field(default_factory=dict)
    optional: Mapping[str, str] = field(default_factory=dict)
    # Closed vocabularies of ``str`` / ``list[str]`` params: a frozenset, the name of a
    # ``giraffe.states`` set, or a dotted ``"module.NAME"`` under ``giraffe``, read when
    # checking. Every ``list[str]`` param declares one.
    values: Mapping[str, frozenset[str] | str] = field(default_factory=dict)


# reporting.connection_summary's transport classes (a test keeps the two equal).
CONNECTION_ERROR_CLASSES = ("ConnectError", "ConnectTimeout", "SSLError", "ConnectionError",
                            "ConnectionRefusedError", "ProxyError", "UnsupportedProtocol")
CLIENT_SETUP_CAUSES = frozenset({"credential_env_missing", "http_client_error", "local_os_error",
                                 "tokenizer_unavailable"})
BLOCKERS = frozenset({"open_file_limit", "tokenizer_unavailable", "preflight_failed"})
UNMAPPED_CAUSE = "unmapped_cause"
# The ``phase`` of a recovery or scale-down window cause.
WINDOW_PHASES = frozenset({"recovery", "continuity", "drain_window", "post_removal"})
# Configured timing measurements a check can lack (runner._missing_timing).
# pack_results.repeat_pass_label: the request pack's repeat-pass names.
REPEAT_LABELS = frozenset({"Repeat requests", "One request at a time (repeat)", "Concurrent requests"})
# The recall fact positions of the built-in context fixtures (fixtures._context_request), in fixture order.
CONTEXT_POSITIONS = ("beginning", "middle", "end")
TIMING_METRICS = frozenset({"first_output_ms", "stream_gap_ms", "generation_tokens_per_second", "latency_ms"})
# workloads.execute_conversation: why a conversation stopped (one per stop_reason branch), and
# not_started when the sessions workload left no observation. run_limit: the run refused the next turn (any stop,
# deadline or allowance); it does not say which.
SESSION_STOPS = frozenset({"not_started", "run_limit", "measurement_window_closed", "input_not_prepared",
                           "history_over_context", "reasoning_budget_exhausted", "turn_failed",
                           "context_budget_reached", "interrupted"})
CONSISTENCY_SCOPES = frozenset({"within_level", "cross_level"})
# Verdict reasons name the refused next turn as run_refused. Saved session evidence
# records budget_exhausted for that branch regardless of which run limit refused it.
TOOL_CONVERSATION_REASONS = frozenset({
    "not_started", "run_refused", "history_limit", "unverified", "repeated_satisfied_call", "truncated",
    "protocol_or_api_failure", "not_dispatched", "validation_limit", "invalid_call", "unexpected_call",
    "expected_calls", "reasoning_without_answer", "final_answer_mismatch", *states.REQUEST_STATUSES,
})
# "none" means no stop cause was latched.
STOP_KIND_VALUES = frozenset({*states.STOP_KINDS, "none"})
# load_test.delivery_cause and the interference qualification branches in load_test.assess_point.
LOAD_DELIVERY_CAUSES = frozenset({
    "serialised", "server_limited", "no_stream", "client_limit", "client_stalled",
    "window_short", "client_unknown", "few_streams", "no_baseline", "no_queue_growth",
})
INTERFERENCE_CAUSES = frozenset({
    "input_not_exercised", "long_answers_not_exercised", "interference_not_exercised", "work_mismatch",
})
# gateway_access.observation: the evidence a case that observed allow or deny names.
GATEWAY_ACCESS_EVIDENCE = frozenset({
    states.GATEWAY_ACCESS_REASON_VALID_COMPLETION, states.GATEWAY_ACCESS_REASON_ASSISTANT_REFUSAL,
    states.GATEWAY_ACCESS_REASON_METERED_REASONING_COMPLETION, states.GATEWAY_ACCESS_REASON_GATEWAY_AUTHENTICATION,
    states.GATEWAY_ACCESS_REASON_GATEWAY_MODEL_ACCESS,
})
# models.GatewayPolicy.window_state.
POLICY_WINDOW_STATES = frozenset({"unknown", "isolated_fresh", "isolated_fresh_single_counter"})

VERDICT_REASONS: dict[str, ReasonSpec] = {
    # Cross-cutting overlays after the ladder (runner._checks, runner._run_suite).
    # run_stopped_by_user: sent = the run's own test requests that were sent, run-wide: the published request_counts
    # sent minus budget_exempt (preflight and restart-readiness probes), not the published sent itself, so it is in
    # the unit of planned = the planned charged total (else max_requests), raised to sent. The sentence counts
    # retained records instead, so it can differ from both.
    "run_stopped_by_user": ReasonSpec(frozenset({INCONCLUSIVE, BLOCKED}), optional={"sent": "int", "planned": "int"}),
    "budget_limited": ReasonSpec(frozenset({INCONCLUSIVE, BLOCKED}),
                                 optional={"minimum": "int", "observed": "int", "planned": "int"}),
    "time_limited": ReasonSpec(frozenset({INCONCLUSIVE, BLOCKED}), optional={
        "max_duration_seconds": "float", "minimum_seconds": "int", "settle_seconds": "float",
        "observed": "int", "planned": "int"}),
    "error_threshold_reached": ReasonSpec(frozenset({INCONCLUSIVE, BLOCKED}), required={"max_errors": "int"}),
    "endpoint_unavailable": ReasonSpec(frozenset({FAIL, INCONCLUSIVE, BLOCKED}),
                                       required={"error_classes": "list[str]"},
                                       values={"error_classes": frozenset(CONNECTION_ERROR_CLASSES)}),
    "not_dispatched": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"count": "int"}),
    "client_setup_failed": ReasonSpec(frozenset({BLOCKED}), required={"setup_cause": "str"},
                                      values={"setup_cause": CLIENT_SETUP_CAUSES}),
    "internal_error": ReasonSpec(frozenset({BLOCKED, INCONCLUSIVE})),
    "memory_limit_reached": ReasonSpec(frozenset({INCONCLUSIVE, BLOCKED}),
                                       required={"growth_mib": "int", "limit_mib": "int"}),
    "endpoint_unresponsive": ReasonSpec(frozenset({INCONCLUSIVE, BLOCKED}),
                                        required={"silence_seconds": "float", "consecutive_failures": "int"}),
    # A latched stop with no code of its own (runner._Run.stop_cause_reason: cancelled, rate_limit).
    "run_stopped": ReasonSpec(frozenset({INCONCLUSIVE, BLOCKED}), required={"stop_kind": "str"},
                              values={"stop_kind": STOP_KIND_VALUES}),
    # Journal recovery (evidence._recovered_report).
    "giraffe_stopped_before_finish": ReasonSpec(frozenset({INCONCLUSIVE}), required={"requests_recorded": "int"}),
    # Baseline comparison check (reporting.compare_baseline).
    # Imported run IDs can exceed the reason string limit. The full ID is always in metrics["baseline_run_id"].
    "baseline_regression": ReasonSpec(frozenset({FAIL}), required={
        "metric_regressions": "int", "load_regressions": "int", "uncompared_reason_codes": "list[str]"},
        optional={"baseline_run_id": "str"}, values={"uncompared_reason_codes": "BASELINE_REASON_CODES"}),
    "baseline_nothing_comparable": ReasonSpec(
        frozenset({INCONCLUSIVE}), required={"reason_codes": "list[str]", "missing_checks": "list[str]"},
        optional={"load_reason_code": "str", "min_samples": "int"},
        values={"reason_codes": "BASELINE_REASON_CODES", "load_reason_code": frozenset({"no_accepted_baseline"}),
                "missing_checks": "models.CHECK_NAMES"}),
    "baseline_partially_comparable": ReasonSpec(
        frozenset({INCONCLUSIVE}), required={"reason_codes": "list[str]", "missing_checks": "list[str]"},
        optional={"min_samples": "int"}, values={"reason_codes": "BASELINE_REASON_CODES",
                                                 "missing_checks": "models.CHECK_NAMES"}),
    "baseline_check_not_covered": ReasonSpec(frozenset({INCONCLUSIVE}), required={"missing_checks": "list[str]"},
                                             optional={"min_samples": "int"},
                                             values={"missing_checks": "models.CHECK_NAMES"}),
    "baseline_load_acceptance_unverified": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "not_established_in_current": "int", "not_tested_in_current": "int", "work_changed": "int",
        "unmatched_levels": "int"}),
    # Synthesised checks (cli._blocked_before_start, summary_model.checks_with_baseline_notes).
    "blocked_before_start": ReasonSpec(frozenset({BLOCKED}), required={"blocker": "str"},
                                       values={"blocker": BLOCKERS}),
    "run_blocked_before_check": ReasonSpec(frozenset({BLOCKED})),
    # mapped_reason's production fallback: the check keeps its branch's status and sentence.
    UNMAPPED_CAUSE: ReasonSpec(NON_PASS),
    # Runner ladder (runner._checks): cross-cutting causes.
    "not_selected": ReasonSpec(frozenset({SKIPPED})),
    "unfinished": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"no_records": "bool"}),
    "no_applicable_requests_completed": ReasonSpec(frozenset({INCONCLUSIVE})),
    "reasoning_budget_exhausted": ReasonSpec(frozenset({INCONCLUSIVE}), optional={
        "count": "int", "fixture": "str", "phase": "str"}, values={
        "fixture": frozenset({"followup", "generation", "reference", "stop"}),
        "phase": WINDOW_PHASES | {"baseline", "sustained"}}),
    "rate_limited": ReasonSpec(frozenset({INCONCLUSIVE}), required={"rate_limited": "int"}),
    "error_rate_exceeded": ReasonSpec(frozenset({FAIL}), optional={
        "error_rate": "float", "max_error_rate": "float", "phase": "str", "rate_limited": "int"},
        values={"phase": frozenset({"sustained"})}),
    # Ladder head: restart and client setup.
    "restart_command_missing": ReasonSpec(frozenset({BLOCKED})),
    "restart_hook_failed": ReasonSpec(frozenset({BLOCKED}), optional={"exit_status": "int"}),
    "restart_not_ready": ReasonSpec(frozenset({BLOCKED, INCONCLUSIVE})),
    # Context after the stop cause: the run refused the restart before its hook started.
    "restart_refused": ReasonSpec(frozenset({BLOCKED})),
    # access, serving.
    "auth_or_transport_failed": ReasonSpec(frozenset({BLOCKED, FAIL}), required={
        "failed": "list[str]", "denied": "int", "disconnected": "int"},
        values={"failed": frozenset({"auth_denied", "transport_failed"})}),
    "no_valid_access_response": ReasonSpec(frozenset({INCONCLUSIVE})),
    "no_evaluated_requests": ReasonSpec(frozenset({INCONCLUSIVE})),
    # Timing: first_output, generation (and recovery).
    "timing_limit_exceeded": ReasonSpec(frozenset({FAIL, INCONCLUSIVE}), optional={
        "violations": "int", "qualified": "bool", "phase": "str"},
        values={"phase": WINDOW_PHASES | {"baseline", "sustained"}}),
    "client_delayed": ReasonSpec(frozenset({INCONCLUSIVE}), optional={
        "violations": "int", "phase": "str", "slowdown": "float", "max_slowdown": "float"},
        values={"phase": WINDOW_PHASES}),
    "missing_acceptance_limit": ReasonSpec(frozenset({INCONCLUSIVE})),
    "too_few_samples": ReasonSpec(frozenset({INCONCLUSIVE}), optional={
        "completed": "int", "required": "int", "mode": "str", "phase": "str", "stopped": "bool"},
        values={"mode": frozenset({"fixed", "live"}), "phase": WINDOW_PHASES}),
    "missing_timing": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"missing_metrics": "list[str]", "phase": "str"},
                                 values={"missing_metrics": TIMING_METRICS, "phase": WINDOW_PHASES}),
    "unseparated_reasoning_tokens": ReasonSpec(frozenset({INCONCLUSIVE}), required={"missing_metrics": "list[str]"},
                                               values={"missing_metrics": TIMING_METRICS}),
    "too_few_streamed_samples": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "measure": "str", "samples": "int", "min_samples": "int"},
        values={"measure": frozenset({"generation_rate", "stream_gaps"})}),
    # Answers: context, correctness, json (incl. request-pack overrides), cancellation, recovery.
    # phase is omitted when the failed requests span several windows (the answer overlay).
    "requests_failed": ReasonSpec(frozenset({FAIL}), optional={
        "phase": "str", "failed": "int", "measured": "int", "strict": "bool"}, values={"phase": frozenset({
            "context", "output_limit", "baseline", "recovery", "continuity", "drain_window", "post_removal",
            "pack_serial", "sustained", "after_cancellation"})}),
    "missing_judgments": ReasonSpec(frozenset({INCONCLUSIVE}), optional={
        "scored": "int", "unscored": "int", "attempted": "int", "completed": "int", "phase": "str"},
        values={"phase": WINDOW_PHASES}),
    "cancelled": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"cancelled": "int", "phase": "str"},
                            values={"phase": WINDOW_PHASES | {"baseline", "sustained"}}),
    "correctness_below_limit": ReasonSpec(frozenset({FAIL}), optional={
        "correct": "int", "scored": "int", "min_correctness": "float", "phase": "str", "attribution": "str",
        "answer_kind": "str"}, values={
        "phase": frozenset({"pack_serial", "pack_repeat", "after_cancellation", "recovery", "baseline", "sustained",
                            "output_limit"}),
        "attribution": frozenset({"unchecked", "not_load", "open", "overlapped", "queued", "unknown"}),
        "answer_kind": frozenset({"model", "condition", "baseline", "uncertain", "uncontrolled", "mixed", "mechanism"})}),
    "missing_concurrent_answers": ReasonSpec(frozenset({INCONCLUSIVE}), required={"stream": "bool"}, optional={
        "configured_concurrency": "int", "evidenced_overlap": "int", "repeat_label": "str"},
        values={"repeat_label": REPEAT_LABELS}),
    "context_preparation_unavailable": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"calibration_code": "str"},
                                                  values={"calibration_code":
                                                          "response_evaluation.CONTEXT_PREPARATION_FAILURE_CODES"}),
    "context_rejected_below_limit": ReasonSpec(frozenset({FAIL}), required={"rejected_tokens": "int", "context_limit": "int"}),
    "near_limit_recall_missed": ReasonSpec(frozenset({FAIL}), required={"positions": "list[str]"},
                                           values={"positions": frozenset(CONTEXT_POSITIONS)}),
    "context_rejection_unverified": ReasonSpec(frozenset({INCONCLUSIVE}), required={"rejected": "int"}),
    "scoring_disabled": ReasonSpec(frozenset({INCONCLUSIVE})),
    "context_output_reservation": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "max_output_tokens": "int", "available_input_tokens": "int", "required_input_tokens": "int"}),
    "reduced_position_coverage": ReasonSpec(frozenset({INCONCLUSIVE})),
    "near_limit_unverified": ReasonSpec(frozenset({INCONCLUSIVE}), required={"context_limit": "int"}, optional={
        "positions": "list[str]", "observed_max_input_tokens": "int"}, values={"positions": frozenset(CONTEXT_POSITIONS)}),
    "pack_coverage_incomplete": ReasonSpec(frozenset({INCONCLUSIVE}), required={"phase": "str"},
                                           optional={"repeat_label": "str"},
                                           values={"phase": frozenset({"serial", "repeat"}), "repeat_label": REPEAT_LABELS}),
    # cancellation.
    "output_cap_exceeded": ReasonSpec(frozenset({FAIL}), optional={"violations": "int"}),
    "stop_ignored": ReasonSpec(frozenset({FAIL})),
    "followup_failed": ReasonSpec(frozenset({FAIL}), optional={"user_id": "str"},
                                  values={"user_id": "multi_user.SIMULATED_USER_IDS"}),
    # unexercised: each condition that held, in this order: the client disconnect, the follow-up probes.
    "client_disconnect_not_exercised": ReasonSpec(frozenset({INCONCLUSIVE}), required={"unexercised": "list[str]"},
                                                  values={"unexercised": frozenset({"client_disconnect", "followup"})}),
    "stop_unverified": ReasonSpec(frozenset({INCONCLUSIVE})),
    "usage_missing": ReasonSpec(frozenset({INCONCLUSIVE}), required={"count": "int"}),
    "followup_delayed": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "baseline_ms": "float", "followup_ms": "float", "threshold_ms": "float"}),
    "no_baseline_compare": ReasonSpec(frozenset({INCONCLUSIVE})),
    "no_stream": ReasonSpec(frozenset({INCONCLUSIVE})),
    "cap_not_run": ReasonSpec(frozenset({INCONCLUSIVE})),
    "followup_not_run": ReasonSpec(frozenset({INCONCLUSIVE})),
    # The open-failure causes come from TraceUnusable.cause.
    "backend_unverified": ReasonSpec(frozenset({INCONCLUSIVE}), required={"backend_cause": "str"},
                                     optional={"runtime": "str"}, values={
        "backend_cause": frozenset({"trace_not_configured", "runtime_unsupported", "runtime_unconfirmed",
                                    "runtime_unrecognized", "target_not_same_host", "trace_unreadable",
                                    "trace_too_large", "load_record_not_in_log", "runtime_not_single_slot",
                                    "target_address_not_in_log", "single_slot_not_declared", "probes_unverified",
                                    "probes_incomplete", "termination_unconfirmed", "capacity_release_only",
                                    "verification_interrupted"}),
        "runtime": frozenset({"sglang", "vllm", "ollama", "llamacpp", "tensorrt-llm", "lmdeploy", "tgi", "mlx-lm"})}),
    "server_stop_failed": ReasonSpec(frozenset({FAIL})),
    # recovery.
    "sustained_not_fully_observed": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "sustained_completed": "int", "min_samples": "int", "recovery_completed": "int", "baseline_completed": "int"}),
    "recovery_ratio_evidence_missing": ReasonSpec(frozenset({INCONCLUSIVE})),
    # gpu: telemetry.assess_gpu, then the runner's observation-window override.
    "gpu_device_disappeared": ReasonSpec(frozenset({FAIL})),
    "gpu_device_errors": ReasonSpec(frozenset({FAIL}), required={"alerts": "list[str]"},
                                    values={"alerts": frozenset({"device_errors", "throttling", "temperature"})}),
    "gpu_xid_history_unknown": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gpu_clock_history_unknown": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gpu_telemetry_truncated": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gpu_telemetry_malformed": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gpu_no_successful_scrape": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gpu_clock_rows_only": ReasonSpec(frozenset({INCONCLUSIVE}), required={"device_count": "int"}),
    "gpu_measurements_absent": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gpu_coverage_short": ReasonSpec(frozenset({INCONCLUSIVE}), required={"observed": "int", "declared": "int"}),
    "gpu_samples_stale": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gpu_coverage_unverified": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gpu_observation_window_incomplete": ReasonSpec(frozenset({INCONCLUSIVE}), optional={
        "end_scrape_fresh": "bool", "window_seconds": "float"}),
    # placement: deployment.expected_placement against the runtime's report.
    "placement_mismatch": ReasonSpec(frozenset({FAIL}), required={"expected": "str", "observed": "str"}, values={
        "expected": frozenset({"gpu", "partial", "cpu"}), "observed": frozenset({"gpu", "mixed", "cpu"})}),
    "placement_unverified": ReasonSpec(frozenset({INCONCLUSIVE}), required={"expected": "str", "cause": "str"}, values={
        "expected": frozenset({"gpu", "partial", "cpu"}),
        "cause": frozenset({"not_observed", "replicas_unresolved", "identity_mismatch", "split_not_conclusive"})}),
    # Prefix is observational. CheckResult.observation_defaults records failed
    # evaluations as inconclusive.
    "cache_reporting_not_discriminative": ReasonSpec(frozenset({INCONCLUSIVE}),
                                                     required={"misses": "int", "observed": "int"}),
    "cache_evidence_missing": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "side": "str", "misses": "int", "observed": "int"}, optional={"controls": "int", "required": "int"},
        values={"side": frozenset({"controls", "repeats"})}),
    "prefix_below_cache_block": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "max_prefix_tokens": "float", "misses": "int", "observed": "int"}),
    "prefix_reuse_not_observed": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "misses": "int", "observed": "int", "planned": "int"}),
    "insufficient_cache_reuse": ReasonSpec(frozenset({INCONCLUSIVE}), required={"verified": "int", "required": "int"}),
    "context_length_rejected": ReasonSpec(frozenset({INCONCLUSIVE}), required={"rejected": "int"}),
    # sessions.
    "sessions_stopped_early": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "session_stops": "list[str]", "sessions_stopped": "int"}, values={"session_stops": SESSION_STOPS}),
    "session_concurrency_below_two": ReasonSpec(frozenset({INCONCLUSIVE}), required={"concurrency": "int"}),
    # consistency.
    "strict_consistency_violated": ReasonSpec(frozenset({FAIL}), required={"scope": "str", "scenario": "str"}, optional={
        "distinct_answers": "int", "level": "int", "agreement_rate": "float"}, values={"scope": CONSISTENCY_SCOPES}),
    "answer_variation_not_enforced": ReasonSpec(frozenset({INCONCLUSIVE}), required={"scope": "str"}, optional={
        "distinct_answers": "int", "level": "int", "agreement_rate": "float"}, values={"scope": CONSISTENCY_SCOPES}),
    "repetition_coverage_insufficient": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "issued": "int", "expected": "int", "answers": "int", "qualified": "int", "required": "int"}),
    "cross_level_comparison_unavailable": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "level": "int", "scenario": "str", "baseline_found": "bool"}),
    "logprob_consistency_failed": ReasonSpec(frozenset({FAIL}), required={"fail_causes": "list[str]"}, values={
        "fail_causes": "logprob_workload.LOGPROB_FAIL_CAUSES"}),
    "logprob_comparison_incomplete": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"coverage_gaps": "list[str]"},
                                                values={"coverage_gaps": frozenset({
                                                    "output_budget_exhausted", "streaming_off",
                                                    "overlap_not_evidenced", "too_few_positions"})}),
    # The shared tail of every workload check.
    "workload_limits_violated": ReasonSpec(frozenset({FAIL, INCONCLUSIVE}), required={
        "violated": "list[str]", "cap_violations": "int", "failed_tasks": "int", "max_error_rate": "float"},
        optional={"error_rate": "float"}, values={"violated": frozenset({"output_cap", "task_check", "error_rate"})}),
    # Tools: the fixture components (ToolEvaluation, in model order) and conversation reasons.
    # count: the distinct failed fixture/mode cases (configured fixture ids; the list stays in metrics["outcomes"]).
    "tool_fixture_failed": ReasonSpec(frozenset({FAIL}), required={
        "failed_components": "list[str]", "count": "int"}, optional={"conversation_reasons": "list[str]"},
        values={"failed_components": "interaction_evaluation.TOOL_FAILED_COMPONENTS",
                "conversation_reasons": TOOL_CONVERSATION_REASONS}),
    "tool_evaluation_unverified": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"conversation_reasons": "list[str]"},
                                             values={"conversation_reasons": TOOL_CONVERSATION_REASONS}),
    # count: the fixture/mode cases with fewer observations than planned attempts (the list stays in metrics["missing_cases"]).
    "tool_coverage_incomplete": ReasonSpec(frozenset({INCONCLUSIVE}), required={"count": "int"}),
    # Multi-user reasons follow the established criteria in summary order.
    "user_criteria_failed": ReasonSpec(frozenset({FAIL}), required={
        "failed_user_windows": "int", "user_id": "str", "population": "int"},
        values={"user_id": "multi_user.SIMULATED_USER_IDS"}),
    "delivery_fairness_failed": ReasonSpec(frozenset({FAIL}), required={"ratio": "float", "limit": "float"},
                                           optional={"role": "str"},
                                           values={"role": frozenset({"arrivals", "control", "sustained", "lighter"})}),
    "noisy_neighbor_interference_failed": ReasonSpec(frozenset({FAIL}), required={
        "user_ids": "list[str]", "slowdown": "float", "limit": "float"},
        values={"user_ids": "multi_user.SIMULATED_USER_IDS"}),
    "multi_user_evidence_incomplete": ReasonSpec(frozenset({INCONCLUSIVE})),
    # Load (load_test._result_text): the causes of non-passing conditions.
    "load_not_delivered": ReasonSpec(frozenset({INCONCLUSIVE}), required={"delivery_cause": "str", "level": "int"},
                                     optional={"peak": "int"}, values={"delivery_cause": LOAD_DELIVERY_CAUSES}),
    "context_exceeded": ReasonSpec(frozenset({BLOCKED}), required={"context": "int"}),
    "calibration_failed": ReasonSpec(frozenset({FAIL})),
    "incomplete_delivery": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "not_sent": "int", "local_drops": "int", "late_arrivals": "int", "not_offered": "int"}),
    "input_not_calibrated": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"preparation_code": "str"}, values={
        "preparation_code": frozenset({states.TOKENIZER_CALIBRATION_REASON_TOKENIZER_UNAVAILABLE,
                                       states.TOKENIZER_CALIBRATION_REASON_INPUT_SIZING_UNAVAILABLE})}),
    # Count of saved question cases with no scored evidence in the result group.
    "missing_case_coverage": ReasonSpec(frozenset({INCONCLUSIVE}), required={"count": "int"}),
    "cached_input": ReasonSpec(frozenset({INCONCLUSIVE})),
    "insufficient_coverage": ReasonSpec(frozenset({INCONCLUSIVE}), required={"coverage_cause": "str"}, optional={
        "budget": "int", "floor": "int", "covered": "int", "valid": "int"},
        values={"coverage_cause": frozenset({"saved_budget", "answer_length"})}),
    "input_not_verified": ReasonSpec(frozenset({INCONCLUSIVE}), required={"input_cause": "str"}, optional={
        "size": "str", "actual_median": "float", "target": "int"}, values={
        "input_cause": frozenset({"tokens_not_reported", "out_of_class", "unverified_share"}),
        "size": frozenset({"short", "medium", "long"})}),
    "interference_comparison": ReasonSpec(frozenset({INCONCLUSIVE}), required={"causes": "list[str]"},
                                           values={"causes": INTERFERENCE_CAUSES}),
    "interference_slowdown_exceeded": ReasonSpec(frozenset({FAIL}), optional={
        "slowdown": "float", "max_slowdown": "float"}),
    # Gateway access (gateway_access.evaluate_access): the case rows' causes, table GATEWAY_ACCESS_CASE_REASONS.
    # count: the failed configured access cases (their names stay in the gateway case rows).
    "access_policy_mismatch": ReasonSpec(frozenset({FAIL}), required={"count": "int", "evidence": "list[str]"},
                                         values={"evidence": GATEWAY_ACCESS_EVIDENCE}),
    "gateway_not_configured": ReasonSpec(frozenset({INCONCLUSIVE})),
    "access_matrix_incomplete": ReasonSpec(frozenset({INCONCLUSIVE}), required={"expected_values": "list[str]"},
                                           values={"expected_values": "GATEWAY_ACCESS_EXPECTED"}),
    "identity_credentials_unavailable": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"identity": "str", "reader": "bool"}),
    "identity_changed": ReasonSpec(frozenset({INCONCLUSIVE}), required={"identity": "str"}),
    # header_names (row A16) is not declared: header names are never params.
    "auth_header_unverified": ReasonSpec(frozenset({INCONCLUSIVE}), required={"identity": "str"}),
    "credentials_not_distinct": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gateway_profile_unsupported": ReasonSpec(frozenset({INCONCLUSIVE})),
    "fallback_reported": ReasonSpec(frozenset({INCONCLUSIVE}), required={"request_id": "str"}),
    "model_group_mismatch": ReasonSpec(frozenset({INCONCLUSIVE}), required={"request_id": "str"}),
    "incomplete_or_unsupported_response": ReasonSpec(frozenset({INCONCLUSIVE}), required={"request_id": "str"},
                                                     optional={"http_status": "int"}),
    # Gateway policy (gateway_policy.summarize): one label per outcome sentence, in summary["reasons"] order.
    "gateway_not_exercised": ReasonSpec(frozenset({INCONCLUSIVE}), required={"stopped_by": "str"},
                                        optional={"planned": "int"}, values={"stopped_by": STOP_KIND_VALUES}),
    "gateway_capability_unsupported": ReasonSpec(frozenset({INCONCLUSIVE})),
    "priority_default_pool_declared": ReasonSpec(frozenset({INCONCLUSIVE})),
    "gateway_cache_hit_reported": ReasonSpec(frozenset({INCONCLUSIVE}), required={"cached_requests": "int"}),
    "policy_run_not_isolated": ReasonSpec(frozenset({INCONCLUSIVE})),
    # retry_after_seconds (row A17, list[float]) is not declared: no list[float] param type exists.
    "policy_window_not_established": ReasonSpec(frozenset({INCONCLUSIVE}), optional={
        "window_state": "str", "gateway_version_missing": "bool"}, values={"window_state": POLICY_WINDOW_STATES}),
    "operator_confirmation_missing": ReasonSpec(frozenset({INCONCLUSIVE}), required={"confirmation": "str"},
                                                values={"confirmation": frozenset({"limiter_counter",
                                                                                   "named_reservations"})}),
    "policy_timing_unavailable": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"records_outside_window": "int"}),
    "rejection_not_attributed_to_policy": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "unattributed": "int", "some_attributed": "bool"}),
    "no_policy_rejection_observed": ReasonSpec(frozenset({INCONCLUSIVE})),
    "saturation_cache_nonzero": ReasonSpec(frozenset({INCONCLUSIVE}), required={"saturation_cache_seconds": "float"}),
    "declared_limits_contradicted": ReasonSpec(frozenset({INCONCLUSIVE}), required={"limit": "str"},
                                               optional={"declared_rpm": "int"}, values={"limit": frozenset({
                                                   "priority_tier_rpm", "model_tpm", "scoped_model_limits",
                                                   "scoped_priority_rpm", "priority_limits_v3", "key_rpm"})}),
    "priority_evidence_incomplete": ReasonSpec(frozenset({INCONCLUSIVE}), required={"missing": "str"}, values={
        "missing": frozenset({"comparable_work", "overlap", "tier_confirmation", "model_pool"})}),
    "saturation_not_established": ReasonSpec(frozenset({INCONCLUSIVE}), required={"cause": "str"},
                                             optional={"saturation_threshold": "float"},
                                             values={"cause": frozenset({"strict_bounds", "below_crossing", "overlap"})}),
    "saturation_evidence_contradictory": ReasonSpec(frozenset({INCONCLUSIVE}), required={"contradiction": "str"}, values={
        "contradiction": frozenset({"admissions", "earlier_evidence", "infeasible_count"})}),
    "model_tpm_confounds_rpm": ReasonSpec(frozenset({INCONCLUSIVE}), required={"context": "str"},
                                          values={"context": frozenset({"saturation", "borrowing"})}),
    "policy_limit_exceeded": ReasonSpec(frozenset({FAIL}), required={"limit": "str"}, optional={
        "admitted": "int", "allowance": "int"}, values={"limit": frozenset({
            "model_rpm", "rpm_allowance", "priority_pool", "reserved_rpm"})}),
    "rejected_before_allowance": ReasonSpec(frozenset({FAIL}), required={"prior_admissions": "int", "declared_rpm": "int"}),
    "prior_admissions_uncertain": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "prior_admissions": "int", "uncertain_prior": "int"}),
    "traffic_interrupted_or_failed": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "cancelled": "int", "other_failures": "int", "complete": "bool"}),
    "peer_continuation_not_observed": ReasonSpec(frozenset({INCONCLUSIVE})),
    # count: the configured peer users that were rejected (the users stay in metrics["gateway_policy"]["users"]).
    "peer_rejected": ReasonSpec(frozenset({INCONCLUSIVE}), required={"count": "int"}),
    # Gateway attribution (gateway_attribution._execute / _assess): the label of the sentence last written.
    "attribution_evidence_incomplete": ReasonSpec(frozenset({INCONCLUSIVE}), required={
        "unverified_requests": "int", "observed": "int", "planned": "int"}),
    "attribution_mismatch": ReasonSpec(frozenset({FAIL}), required={"mismatched_requests": "int"}),
    "spend_log_row_limit": ReasonSpec(frozenset({INCONCLUSIVE}), required={"planned": "int", "row_limit": "int"}),
    "reader_url_invalid": ReasonSpec(frozenset({INCONCLUSIVE})),
    "spend_logs_unsupported": ReasonSpec(frozenset({INCONCLUSIVE}), optional={"http_status": "int"}),
    # run_budget: the run's remaining allowance bounded the read.
    "spend_logs_unavailable": ReasonSpec(frozenset({INCONCLUSIVE}), optional={
        "http_status": "int", "run_budget": "bool"}),
    "spend_log_collection_incomplete": ReasonSpec(frozenset({INCONCLUSIVE}), optional={
        "attempts": "int", "run_budget": "bool"}),
}

# Named ``source literal -> code`` tables for codes that come from a runtime value.
# A value is a code, or ``(code, fixed params)``.
# The cancellation and recovery ladders' ``facts`` codes, in sentence order.
CANCELLATION_FACT_REASONS = {
    "server_failed": "server_stop_failed",
    "output_cap": "output_cap_exceeded",
    "stop_ignored": "stop_ignored",
    "limit_requests_failed": ("requests_failed", {"phase": "output_limit"}),
    "followup_failed": "followup_failed",
}
RECOVERY_FACT_REASONS = {
    "baseline_errors": ("requests_failed", {"phase": "baseline"}),
    "sustained_errors": ("error_rate_exceeded", {"phase": "sustained"}),
    "probe_errors": ("requests_failed", {"phase": "recovery"}),
    "probe_timing": ("timing_limit_exceeded", {"phase": "recovery"}),
}
# check_verdicts.PROBLEMS: faults seen outside a passed mechanism, named before wrong answers. Bare codes:
# runner._checks passes the phase of the records behind each problem (runner._window_phase), or none.
ANSWER_PROBLEM_REASONS = {
    "request_errors": "requests_failed",
    "timing_exceeded": "timing_limit_exceeded",
}
# Request scenario -> window, for the records the cancellation and recovery answer overlays and the recovery
# ladder read (runner._window_phase). baseline: the check's own control window, before any cancellation or
# sustained traffic. client_cancel, client_deadline and backend_cancel are never read as answers.
ANSWER_WINDOWS = {
    "cancellation_baseline": "baseline", "cancellation_probe": "after_cancellation",
    "limits": "output_limit", "stop_control": "output_limit",
    "backend_cancel_control": "after_cancellation", "backend_cancel_followup": "after_cancellation",
    "recovery_baseline": "baseline", "sustained": "sustained", "recovery": "recovery",
}
# Load condition codes after load_test._point_code resolves the window cause.
LOAD_POINT_REASONS = {
    "budget_limited": "budget_limited",
    "time_limited": "time_limited",
    "run_stopped": "run_stopped",
    "client_delay": "client_delayed",
    "incomplete_delivery": "incomplete_delivery",
    "cancelled": "cancelled",
    "input_not_calibrated": "input_not_calibrated",
    "insufficient_responses": "too_few_samples",
    "missing_judgments": "missing_judgments",
    "load_not_delivered": "load_not_delivered",
    "not_dispatched": "not_dispatched",
    "internal_error": "internal_error",
    "missing_case_coverage": "missing_case_coverage",
    "missing_timing": "missing_timing",
    "cached_input": "cached_input",
    "insufficient_coverage": "insufficient_coverage",
    "input_not_verified": "input_not_verified",
    "measure_only": "missing_acceptance_limit",
    "comparison": "interference_comparison",
    "incomparable_short_work": ("interference_comparison", {"causes": ["work_mismatch"]}),
    "interference_slowdown": "interference_slowdown_exceeded",
    "context_exceeded": "context_exceeded",
    "calibration_failed": "calibration_failed",
    "error_rate": "error_rate_exceeded",
    "output_cap": "output_cap_exceeded",
    "correctness": "correctness_below_limit",
    "timing": "timing_limit_exceeded",
}
# gateway_access case ``reason`` of an unverified row (gateway_access.evaluate_access); the five evidence
# literals of allow / deny rows never reach it, and run_stopped carries the target's own stop reason.
GATEWAY_ACCESS_CASE_REASONS = {
    "not_run": "unfinished",
    "request_cancelled": "cancelled",
    "identity_changed": "identity_changed",
    "identity_unavailable": "identity_credentials_unavailable",
    "fallback_reported": "fallback_reported",
    "model_group_mismatch": "model_group_mismatch",
    "incomplete_or_unsupported_response": "incomplete_or_unsupported_response",
    "auth_header_unverified": "auth_header_unverified",
    "identity_conflict": "credentials_not_distinct",
    "unsupported_profile": "gateway_profile_unsupported",
    "run_deadline": "time_limited",
    "request_budget_exhausted": "budget_limited",
    "request_not_dispatched": "not_dispatched",
}
# Table B5: the reader state _pages returns (states.GATEWAY_ATTRIBUTION_*) → the attribution code.
ATTRIBUTION_READER_STATES = {"unsupported": "spend_logs_unsupported", "unavailable": "spend_logs_unavailable"}
VERDICT_REASON_MAPS: dict[str, Mapping[str, str | tuple[str, Mapping[str, Any]]]] = {
    "CANCELLATION_FACT_REASONS": CANCELLATION_FACT_REASONS,
    "RECOVERY_FACT_REASONS": RECOVERY_FACT_REASONS,
    "ANSWER_PROBLEM_REASONS": ANSWER_PROBLEM_REASONS,
    "LOAD_POINT_REASONS": LOAD_POINT_REASONS,
    "GATEWAY_ACCESS_CASE_REASONS": GATEWAY_ACCESS_CASE_REASONS,
    "ATTRIBUTION_READER_STATES": ATTRIBUTION_READER_STATES,
}

# Rollout switch: G1 requires reasons only on these check ids (every non-pass branch labelled).
LABELLED_CHECKS: frozenset[str] = frozenset({"baseline", "access", "serving", "first_output", "generation", "context",
                                             "correctness", "json", "cancellation", "recovery", "gpu", "prefix",
                                             "sessions", "consistency", "tools", "multi_user", "load",
                                             "gateway_access", "gateway_policy",
                                             "gateway_attribution", "placement"})

_logger = logging.getLogger(__name__)


class ReasonViolation(AssertionError):
    """A strict verdict reason assertion that a target may contain."""


def _violation(message: str) -> None:
    # The states.check_* pattern: raise in tests, warn in production (a labelling
    # bug must not cost a user a finished run).
    if states.STRICT_TRANSITIONS:
        raise ReasonViolation(message)
    _logger.warning(message)


def reason(code: str, **params: Any):
    """A verdict reason; ``code`` and ``params`` are checked statically (G3) and at runtime (G1).

    The one constructor keeps only params its row allows, so a reason's size is bounded by the
    registry alone: an undeclared param, a value of the wrong type, a string over
    ``MAX_REASON_STR_CHARS`` or outside its vocabulary is dropped (never cut), and a list keeps
    its in-vocabulary items once each, in a new list (the argument is never changed). Anything
    dropped is a labelling bug, reported first (raised in tests, warned in production).
    """
    from .models import Reason
    spec = VERDICT_REASONS.get(code)
    if spec is None:
        _violation(f"Verdict reason {code!r} is unregistered; its params are dropped")
        return Reason(code=code)
    kept, dropped = {}, []
    for name, value in params.items():
        kind = spec.required.get(name) or spec.optional.get(name)
        allowed = _allowed(spec.values[name]) if name in spec.values else None
        if kind is None or not _type_ok(kind, value):
            dropped.append(name)
        elif kind == "list[str]":
            kept[name] = list(dict.fromkeys(item for item in value if allowed is not None and item in allowed))
            if kept[name] != value:
                dropped.append(f"{name} items")
        elif kind == "str" and (len(value) > MAX_REASON_STR_CHARS or allowed is not None and value not in allowed):
            dropped.append(name)
        else:
            kept[name] = value
    if dropped:
        _violation(f"Verdict reason {code!r} does not conform to its row; dropped: {', '.join(dropped)}")
    return Reason(code=code, params=kept)


def mapped_reason(table: Mapping[str, Any], key: Any, **params: Any):
    """The reason a ``VERDICT_REASON_MAPS`` table gives ``key``; ``unmapped_cause`` when it has none."""
    value = table.get(key)
    if value is None:
        _violation(f"Unmapped verdict cause {key!r}")
        return reason(UNMAPPED_CAUSE)
    code, fixed = (value, {}) if isinstance(value, str) else value
    return reason(code, **fixed, **params)


def lead(first, reasons) -> list:
    """An overlay's reason first, earlier reasons after it; a new list, first ``(code, params)`` kept.

    ``first`` is None when the overlay's cause was not recorded where it was decided: the
    reasons stay as they were and the labelling bug is reported (raised in tests, warned
    in production) instead of costing the run.
    """
    if first is None:
        _violation("Overlay reason missing; reasons left unchanged")
        return list(reasons)
    result = []
    for item in [first, *reasons]:
        if not any(item.code == kept.code and item.params == kept.params for kept in result):
            result.append(item)
    return result


def _allowed(values: frozenset[str] | str) -> frozenset[str]:
    if isinstance(values, str):
        from importlib import import_module
        module, _, name = values.rpartition(".")
        return frozenset(getattr(import_module(f".{module or 'states'}", __package__), name))
    return values


def _type_ok(kind: str, value: Any) -> bool:
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "str":
        return isinstance(value, str)
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def reason_problems(check, *, labelled: bool | None = None) -> list[str]:
    """Every way ``check.reasons`` breaks the verdict-reason rules (empty when it follows them)."""
    if labelled is None:
        labelled = check.id in LABELLED_CHECKS
    where = f"{check.target}/{check.id} ({check.status})"
    reasons = check.reasons
    if check.status == PASS:
        return [f"{where}: a pass check carries reasons"] if reasons else []
    if not reasons:
        return [f"{where}: a non-pass check has no reason"] if labelled else []
    problems = []
    for index, item in enumerate(reasons):
        spec = VERDICT_REASONS.get(item.code)
        if spec is None:
            problems.append(f"{where}: unregistered code {item.code!r}")
            continue
        if index == 0 and check.status not in spec.statuses:
            problems.append(f"{where}: {item.code!r} does not allow status {check.status!r}")
        params = item.params if isinstance(item.params, dict) else {}
        for name in spec.required:
            if name not in params:
                problems.append(f"{where}: {item.code!r} lacks required param {name!r}")
        for name, value in params.items():
            kind = spec.required.get(name) or spec.optional.get(name)
            if kind is None:
                problems.append(f"{where}: {item.code!r} has undeclared param {name!r}")
            elif not _type_ok(kind, value):
                problems.append(f"{where}: {item.code!r} param {name!r} is not a finite {kind}")
            elif name in spec.values:
                allowed = _allowed(spec.values[name])
                if any(part not in allowed for part in (value if isinstance(value, list) else [value])):
                    problems.append(f"{where}: {item.code!r} param {name!r} has a value outside its vocabulary")
            if kind == "list[str]" and _type_ok(kind, value) and len(set(value)) != len(value):
                problems.append(f"{where}: {item.code!r} param {name!r} repeats an item")
    return problems


def check_reasons(check, *, labelled: bool | None = None) -> None:
    """G1: warn in production, raise in tests, when ``check.reasons`` breaks the rules.

    Reasons that are present are always checked; a missing reason only for ids in
    ``LABELLED_CHECKS`` or when the caller says every branch of its site is labelled.
    """
    problems = reason_problems(check, labelled=labelled)
    if problems:
        _violation("Invalid verdict reasons: " + "; ".join(problems))
