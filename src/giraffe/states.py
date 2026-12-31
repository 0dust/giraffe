"""Single source of truth for lifecycle vocabularies whose values are a public contract; see docs/states.md."""

import logging
from collections.abc import Collection
from typing import Final

from .availability import CAUSES

logger = logging.getLogger(__name__)
# Tests turn this on so undeclared lifecycle states and comparison reasons fail instead of logging.
STRICT_TRANSITIONS = False
# Guards that run inside workload tasks record violations in strict mode so tests fail at teardown.
STRICT_VIOLATIONS: list[str] = []


# Tokenizer provenance, preparation observations, plan estimates, and judging evidence.
TOKENIZER_SOURCE_TARGET_MODEL: Final = "target_model"
TOKENIZER_SOURCE_REMEMBERED_MAPPING: Final = "remembered_mapping"
TOKENIZER_SOURCE_SERVER_MODEL_ROOT: Final = "server_model_root"
TOKENIZER_SOURCE_HUB_RESOLUTION: Final = "hub_resolution"
TOKENIZER_SOURCE_BUILTIN_FALLBACK: Final = "builtin_fallback"
TOKENIZER_SOURCE_CONFIGURED: Final = "configured"
TOKENIZER_SOURCE_BUILTIN: Final = "builtin"
TOKENIZER_SOURCES: Final = (
    TOKENIZER_SOURCE_TARGET_MODEL,
    TOKENIZER_SOURCE_REMEMBERED_MAPPING,
    TOKENIZER_SOURCE_SERVER_MODEL_ROOT,
    TOKENIZER_SOURCE_HUB_RESOLUTION,
    TOKENIZER_SOURCE_BUILTIN_FALLBACK,
    TOKENIZER_SOURCE_CONFIGURED,
    TOKENIZER_SOURCE_BUILTIN,
)

TOKENIZER_CALIBRATION_CALIBRATED: Final = "calibrated"
TOKENIZER_CALIBRATION_UNAVAILABLE: Final = "unavailable"
TOKENIZER_CALIBRATION_STATUSES: Final = (
    TOKENIZER_CALIBRATION_CALIBRATED,
    TOKENIZER_CALIBRATION_UNAVAILABLE,
)

TOKENIZER_CALIBRATION_REASON_TOKENIZER_UNAVAILABLE: Final = "tokenizer_unavailable"
TOKENIZER_CALIBRATION_REASON_MINIMUM_PROMPT_LENGTH: Final = "minimum_prompt_length"
TOKENIZER_CALIBRATION_REASON_INPUT_SIZING_UNAVAILABLE: Final = "input_sizing_unavailable"
TOKENIZER_CALIBRATION_REASON_CONTEXT_WINDOW_EXCEEDED: Final = "context_window_exceeded"
TOKENIZER_CALIBRATION_REASONS: Final = (
    TOKENIZER_CALIBRATION_REASON_TOKENIZER_UNAVAILABLE,
    TOKENIZER_CALIBRATION_REASON_MINIMUM_PROMPT_LENGTH,
    TOKENIZER_CALIBRATION_REASON_INPUT_SIZING_UNAVAILABLE,
    TOKENIZER_CALIBRATION_REASON_CONTEXT_WINDOW_EXCEEDED,
)

RESIDENCY_UNKNOWN: Final = "unknown"
RESIDENCY_RESIDENT: Final = "resident"
RESIDENCY_NOT_RESIDENT: Final = "not_resident"
RESIDENCY_STATES: Final = (
    RESIDENCY_UNKNOWN,
    RESIDENCY_RESIDENT,
    RESIDENCY_NOT_RESIDENT,
)

RESIDENCY_BEFORE_PREPARATION: Final = "before_preparation"
RESIDENCY_AFTER_PREPARATION: Final = "after_preparation"
RESIDENCY_PHASES: Final = (
    RESIDENCY_BEFORE_PREPARATION,
    RESIDENCY_AFTER_PREPARATION,
)

PLAN_CONFIDENCE_LOW: Final = "low"
PLAN_CONFIDENCE_MEDIUM: Final = "medium"
PLAN_CONFIDENCE_HIGH: Final = "high"
PLAN_CONFIDENCE: Final = (
    PLAN_CONFIDENCE_LOW,
    PLAN_CONFIDENCE_MEDIUM,
    PLAN_CONFIDENCE_HIGH,
)

JUDGING_STOP_CANCELLED: Final = "cancelled"
JUDGING_STOP_PHASE_DEADLINE: Final = "phase_deadline"
JUDGING_STOP_REASONS: Final = (
    JUDGING_STOP_CANCELLED,
    JUDGING_STOP_PHASE_DEADLINE,
)

JUDGE_VOTE_ERROR_CANCELLED: Final = JUDGING_STOP_CANCELLED
JUDGE_VOTE_ERROR_PHASE_DEADLINE: Final = JUDGING_STOP_PHASE_DEADLINE
JUDGE_VOTE_ERROR_NOT_EVALUATED: Final = "not_evaluated"
JUDGE_VOTE_ERROR_TIMEOUT: Final = "timeout"
JUDGE_VOTE_ERROR_HTTP_ERROR: Final = "http_error"
JUDGE_VOTE_ERROR_REQUEST_FAILED: Final = "request_failed"
JUDGE_VOTE_ERROR_TRUNCATED_RESPONSE: Final = "truncated_response"
JUDGE_VOTE_ERROR_INVALID_COMPLETION: Final = "invalid_completion"
JUDGE_VOTE_ERROR_INVALID_VERDICT: Final = "invalid_verdict"
JUDGE_VOTE_ERROR_CLIENT_INITIALIZATION: Final = "client_initialization"
JUDGE_VOTE_ERROR_REASONS: Final = (
    JUDGE_VOTE_ERROR_CANCELLED,
    JUDGE_VOTE_ERROR_PHASE_DEADLINE,
    JUDGE_VOTE_ERROR_NOT_EVALUATED,
    JUDGE_VOTE_ERROR_TIMEOUT,
    JUDGE_VOTE_ERROR_HTTP_ERROR,
    JUDGE_VOTE_ERROR_REQUEST_FAILED,
    JUDGE_VOTE_ERROR_TRUNCATED_RESPONSE,
    JUDGE_VOTE_ERROR_INVALID_COMPLETION,
    JUDGE_VOTE_ERROR_INVALID_VERDICT,
    JUDGE_VOTE_ERROR_CLIENT_INITIALIZATION,
)

# Check / run verdict: report.json overall/checks[].status and CLI JSON outcome (models.Status).
CHECK_PASS: Final = "pass"
CHECK_FAIL: Final = "fail"
CHECK_INCONCLUSIVE: Final = "inconclusive"
CHECK_SKIPPED: Final = "skipped"
CHECK_BLOCKED: Final = "blocked"
CHECK_STATUSES: Final = (CHECK_PASS, CHECK_FAIL, CHECK_INCONCLUSIVE, CHECK_SKIPPED, CHECK_BLOCKED)
PROBLEM_STATUSES: Final = frozenset({CHECK_FAIL, CHECK_INCONCLUSIVE, CHECK_BLOCKED})
# Report check id of the baseline comparison verdict, and request scenarios the CLI names specially.
CHECK_ID_BASELINE: Final = "baseline"
# Report check id of the expected placement verdict, present only for targets that declare one.
CHECK_ID_PLACEMENT: Final = "placement"
SCENARIO_INITIAL: Final = "initial"
SCENARIO_WARM: Final = "warm"
PREPARATION_RUNTIME_METRICS_DISCOVERY: Final = "runtime_metrics_discovery"
EXIT_CODES: Final = {"pass": 0, "fail": 1, "inconclusive": 2, "blocked": 3}
EXIT_CODE_BLOCKED: Final = EXIT_CODES["blocked"]
EXIT_CODE_DEFAULT: Final = 2
EXIT_CODE_CANCELLED: Final = 130
EXIT_CODE_USAGE: Final = 4

# Performance metric availability: report.json performance summaries.
METRIC_STATES: Final = ("measured", "estimated", "not_measured", "not_collected", "not_applicable",
                        "insufficient_evidence", "not_supported", "not_observed", "no_baseline")
# Only these states carry a value; every other state has value None (check_metric_state).
METRIC_VALUE_STATES: Final = frozenset({"measured", "estimated"})
UNAVAILABLE_CAUSES: Final = CAUSES

# Baseline workload comparability is independent of regression/acceptance status.
BASELINE_COMPARABLE: Final = "comparable"
BASELINE_NOT_COMPARABLE: Final = "not_comparable"
BASELINE_UNKNOWN: Final = "unknown"
BASELINE_COMPARABILITY: Final = (BASELINE_COMPARABLE, BASELINE_NOT_COMPARABLE, BASELINE_UNKNOWN)
BASELINE_REASON_CODES: Final = {
    "setting_missing": BASELINE_UNKNOWN,
    "setting_unknown": BASELINE_UNKNOWN,
    "target_unknown": BASELINE_UNKNOWN,
    "config_invalid": BASELINE_UNKNOWN,
    "request_pack_unknown": BASELINE_UNKNOWN,
    "multi_user_policy_unknown": BASELINE_UNKNOWN,
    "fixture_pack_unknown": BASELINE_UNKNOWN,
    "custom_fixtures_unhashed": BASELINE_UNKNOWN,
    "gateway_access_missing": BASELINE_UNKNOWN,
    "gateway_access_settings_unknown": BASELINE_UNKNOWN,
    "gateway_access_workload_version_unknown": BASELINE_UNKNOWN,
    "load_samples_missing": BASELINE_UNKNOWN,
    "user_fairness_unknown": BASELINE_UNKNOWN,
    "user_delivery_incomplete": BASELINE_UNKNOWN,
    "comparison_unavailable": BASELINE_UNKNOWN,
    "setting_differs": BASELINE_NOT_COMPARABLE,
    "limit_constrained": BASELINE_NOT_COMPARABLE,
    "target_differs": BASELINE_NOT_COMPARABLE,
    "schema_differs": BASELINE_NOT_COMPARABLE,
    "timing_method_differs": BASELINE_NOT_COMPARABLE,
    "outcome_counting_differs": BASELINE_NOT_COMPARABLE,
    "outcome_counting_outdated": BASELINE_NOT_COMPARABLE,
    "run_aborted": BASELINE_NOT_COMPARABLE,
    "evaluation_failed": BASELINE_NOT_COMPARABLE,
    "config_unsupported": BASELINE_NOT_COMPARABLE,
    "request_source_differs": BASELINE_NOT_COMPARABLE,
    "request_pack_differs": BASELINE_NOT_COMPARABLE,
    "judge_incomplete": BASELINE_UNKNOWN,
    "multi_user_policy_differs": BASELINE_NOT_COMPARABLE,
    "cancellation_grading_differs": BASELINE_NOT_COMPARABLE,
    "grading_differs": BASELINE_NOT_COMPARABLE,
    "answer_scoring_differs": BASELINE_NOT_COMPARABLE,
    "fixture_pack_differs": BASELINE_NOT_COMPARABLE,
    "target_absent": BASELINE_NOT_COMPARABLE,
    "gateway_access_settings_differs": BASELINE_NOT_COMPARABLE,
    "gateway_access_transport_differs": BASELINE_NOT_COMPARABLE,
    "gateway_access_workload_version_differs": BASELINE_NOT_COMPARABLE,
    "user_delivery_differs": BASELINE_NOT_COMPARABLE,
    "user_delivery_zero_baseline": BASELINE_UNKNOWN,
    "user_fairness_differs": BASELINE_NOT_COMPARABLE,
    "user_slots_differs": BASELINE_NOT_COMPARABLE,
    "load_work_excluded": BASELINE_NOT_COMPARABLE,
    "scale_down_unsupported": BASELINE_NOT_COMPARABLE,
    "knee_unsupported": BASELINE_NOT_COMPARABLE,
}

LOAD_ACCEPTANCE_NOT_ESTABLISHED: Final = "not_established"
LOAD_ACCEPTANCE_NOT_TESTED_IN_CURRENT: Final = "not_tested_in_current"
LOAD_ACCEPTANCE_NOT_TESTED_IN_BASELINE: Final = "not_tested_in_baseline"
LOAD_ACCEPTANCE_WORK_CHANGED: Final = "work_changed"
LOAD_ACCEPTANCE_UNCHANGED_ACCEPTED: Final = "unchanged_accepted"
LOAD_ACCEPTANCE_UNCHANGED_NOT_ACCEPTED: Final = "unchanged_not_accepted"
LOAD_ACCEPTANCE_LOST: Final = "lost"
LOAD_ACCEPTANCE_GAINED: Final = "gained"
LOAD_ACCEPTANCE_ACCEPTED_BASELINE_NOT_ESTABLISHED: Final = "accepted_baseline_not_established"
LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_CURRENT: Final = "not_established_in_current"
LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_BASELINE: Final = "not_established_in_baseline"
LOAD_ACCEPTANCE_CHANGES: Final = (
    LOAD_ACCEPTANCE_NOT_ESTABLISHED,
    LOAD_ACCEPTANCE_NOT_TESTED_IN_CURRENT,
    LOAD_ACCEPTANCE_NOT_TESTED_IN_BASELINE,
    LOAD_ACCEPTANCE_WORK_CHANGED,
    LOAD_ACCEPTANCE_UNCHANGED_ACCEPTED,
    LOAD_ACCEPTANCE_UNCHANGED_NOT_ACCEPTED,
    LOAD_ACCEPTANCE_LOST,
    LOAD_ACCEPTANCE_GAINED,
    LOAD_ACCEPTANCE_ACCEPTED_BASELINE_NOT_ESTABLISHED,
    LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_CURRENT,
    LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_BASELINE,
)
LOAD_LEVEL_COMPARED: Final = "compared"
LOAD_LEVEL_PARTIAL: Final = "partial"
LOAD_LEVEL_ACCEPTANCE_ONLY: Final = "acceptance_only"
LOAD_LEVEL_EXCLUDED: Final = "excluded"
LOAD_LEVEL_INSUFFICIENT: Final = "insufficient"
LOAD_LEVEL_COMPARISONS: Final = (
    LOAD_LEVEL_COMPARED,
    LOAD_LEVEL_PARTIAL,
    LOAD_LEVEL_ACCEPTANCE_ONLY,
    LOAD_LEVEL_EXCLUDED,
    LOAD_LEVEL_INSUFFICIENT,
)


# Request record: report.json requests[].status and evidence.jsonl (models.RequestRecord.status).
REQUEST_COMPLETED: Final = "completed"
REQUEST_FAILED: Final = "failed"
REQUEST_TIMEOUT: Final = "timeout"
REQUEST_CANCELLED: Final = "cancelled"
REQUEST_STATUSES: Final = (REQUEST_COMPLETED, REQUEST_FAILED, REQUEST_TIMEOUT, REQUEST_CANCELLED)

# Inference accounting: exemptions are independent of request scenario names.
REQUEST_BUDGET_EXEMPTION_PREFLIGHT: Final = "preflight"
REQUEST_BUDGET_EXEMPTION_RESTART_READINESS: Final = "restart_readiness"
REQUEST_BUDGET_EXEMPTIONS: Final = (
    REQUEST_BUDGET_EXEMPTION_PREFLIGHT, REQUEST_BUDGET_EXEMPTION_RESTART_READINESS,
)
SETUP_PROBE_READINESS: Final = "readiness"
SETUP_PROBE_PERFORMANCE_EVIDENCE: Final = "performance_evidence_probe"
SETUP_PROBE_SCENARIOS: Final = (SETUP_PROBE_READINESS, SETUP_PROBE_PERFORMANCE_EVIDENCE)

# Derived request outcome, in first-match precedence order (request_outcome.py).
REQUEST_OUTCOMES: Final = (
    "not_dispatched", "intentional_stop", "cancelled", "timeout",
    "budget_exhausted", "failed", "invalid", "ok",
)
REQUEST_OUTCOME_ERRORS: Final = frozenset({"invalid", "failed", "timeout"})
# Manifests without the key were counted with version 1. Comparisons need both
# sides on this version: older counts cannot be reclassified after retention.
OUTCOME_COUNTING_VERSION: Final = 2
# Manifests without the key used version 1, which left every unmatched exact or
# contains answer at the output cap unscored. Version 2 scores replies that only repeat text as wrong.
ANSWER_SCORING_VERSION: Final = 2
REQUEST_OUTCOME_EXCLUDED: Final = frozenset({
    "intentional_stop", "cancelled", "budget_exhausted", "not_dispatched",
})

# Gateway policy: check metrics.gateway_policy.qualification and its check status.
GATEWAY_POLICY_UNVERIFIED: Final = "unverified"
GATEWAY_POLICY_UNAVAILABLE: Final = "unavailable"
GATEWAY_POLICY_OBSERVED_FAILURE: Final = "observed_failure"
GATEWAY_POLICY_OBSERVED: Final = "observed"
GATEWAY_POLICY_UNEXERCISED: Final = "unexercised"
GATEWAY_POLICY_QUALIFICATIONS: Final = (
    GATEWAY_POLICY_UNVERIFIED,
    GATEWAY_POLICY_UNAVAILABLE,
    GATEWAY_POLICY_OBSERVED_FAILURE,
    GATEWAY_POLICY_OBSERVED,
    GATEWAY_POLICY_UNEXERCISED,
)
GATEWAY_POLICY_STATUSES: Final = {
    GATEWAY_POLICY_UNVERIFIED: frozenset({"inconclusive"}),
    GATEWAY_POLICY_UNAVAILABLE: frozenset({"inconclusive"}),
    GATEWAY_POLICY_OBSERVED_FAILURE: frozenset({"fail"}),
    GATEWAY_POLICY_OBSERVED: frozenset({"pass"}),
    GATEWAY_POLICY_UNEXERCISED: frozenset({"inconclusive"}),
}

# Gateway access: declared policy, observed decisions, and fixed reason codes.
GATEWAY_ACCESS_ALLOW: Final = "allow"
GATEWAY_ACCESS_DENY: Final = "deny"
GATEWAY_ACCESS_UNVERIFIED: Final = "unverified"
GATEWAY_ACCESS_EXPECTED: Final = (
    GATEWAY_ACCESS_ALLOW,
    GATEWAY_ACCESS_DENY,
)
GATEWAY_ACCESS_OBSERVATIONS: Final = (
    GATEWAY_ACCESS_ALLOW,
    GATEWAY_ACCESS_DENY,
    GATEWAY_ACCESS_UNVERIFIED,
)
GATEWAY_ACCESS_REASON_NOT_RUN: Final = "not_run"
GATEWAY_ACCESS_REASON_REQUEST_CANCELLED: Final = "request_cancelled"
GATEWAY_ACCESS_REASON_IDENTITY_CHANGED: Final = "identity_changed"
GATEWAY_ACCESS_REASON_IDENTITY_UNAVAILABLE: Final = "identity_unavailable"
GATEWAY_ACCESS_REASON_FALLBACK_REPORTED: Final = "fallback_reported"
GATEWAY_ACCESS_REASON_MODEL_GROUP_MISMATCH: Final = "model_group_mismatch"
GATEWAY_ACCESS_REASON_VALID_COMPLETION: Final = "valid_completion"
GATEWAY_ACCESS_REASON_ASSISTANT_REFUSAL: Final = "assistant_refusal"
GATEWAY_ACCESS_REASON_METERED_REASONING_COMPLETION: Final = "metered_reasoning_completion"
GATEWAY_ACCESS_REASON_GATEWAY_AUTHENTICATION: Final = "gateway_authentication"
GATEWAY_ACCESS_REASON_GATEWAY_MODEL_ACCESS: Final = "gateway_model_access"
GATEWAY_ACCESS_REASON_INCOMPLETE_OR_UNSUPPORTED_RESPONSE: Final = "incomplete_or_unsupported_response"
GATEWAY_ACCESS_REASON_REQUEST_NOT_DISPATCHED: Final = "request_not_dispatched"
GATEWAY_ACCESS_REASON_AUTH_HEADER_UNVERIFIED: Final = "auth_header_unverified"
GATEWAY_ACCESS_REASON_IDENTITY_CONFLICT: Final = "identity_conflict"
GATEWAY_ACCESS_REASON_UNSUPPORTED_PROFILE: Final = "unsupported_profile"
GATEWAY_ACCESS_REASON_RUN_DEADLINE: Final = "run_deadline"
GATEWAY_ACCESS_REASON_RUN_STOPPED: Final = "run_stopped"
GATEWAY_ACCESS_REASON_REQUEST_BUDGET_EXHAUSTED: Final = "request_budget_exhausted"
GATEWAY_ACCESS_REASONS: Final = (
    GATEWAY_ACCESS_REASON_NOT_RUN,
    GATEWAY_ACCESS_REASON_REQUEST_CANCELLED,
    GATEWAY_ACCESS_REASON_IDENTITY_CHANGED,
    GATEWAY_ACCESS_REASON_IDENTITY_UNAVAILABLE,
    GATEWAY_ACCESS_REASON_FALLBACK_REPORTED,
    GATEWAY_ACCESS_REASON_MODEL_GROUP_MISMATCH,
    GATEWAY_ACCESS_REASON_VALID_COMPLETION,
    GATEWAY_ACCESS_REASON_ASSISTANT_REFUSAL,
    GATEWAY_ACCESS_REASON_METERED_REASONING_COMPLETION,
    GATEWAY_ACCESS_REASON_GATEWAY_AUTHENTICATION,
    GATEWAY_ACCESS_REASON_GATEWAY_MODEL_ACCESS,
    GATEWAY_ACCESS_REASON_INCOMPLETE_OR_UNSUPPORTED_RESPONSE,
    GATEWAY_ACCESS_REASON_REQUEST_NOT_DISPATCHED,
    GATEWAY_ACCESS_REASON_AUTH_HEADER_UNVERIFIED,
    GATEWAY_ACCESS_REASON_IDENTITY_CONFLICT,
    GATEWAY_ACCESS_REASON_UNSUPPORTED_PROFILE,
    GATEWAY_ACCESS_REASON_RUN_DEADLINE,
    GATEWAY_ACCESS_REASON_RUN_STOPPED,
    GATEWAY_ACCESS_REASON_REQUEST_BUDGET_EXHAUSTED,
)
GATEWAY_ACCESS_DENIAL_UNKNOWN: Final = "unknown"
GATEWAY_ACCESS_DENIAL_AUTHENTICATION: Final = "authentication"
GATEWAY_ACCESS_DENIAL_MODEL_ACCESS: Final = "model_access"
GATEWAY_ACCESS_DENIAL_KINDS: Final = (
    GATEWAY_ACCESS_DENIAL_UNKNOWN,
    GATEWAY_ACCESS_DENIAL_AUTHENTICATION,
    GATEWAY_ACCESS_DENIAL_MODEL_ACCESS,
)
# Observed decision -> expected decision -> check status.
GATEWAY_ACCESS_CASE_STATUSES: Final = {
    GATEWAY_ACCESS_UNVERIFIED: {GATEWAY_ACCESS_ALLOW: "inconclusive", GATEWAY_ACCESS_DENY: "inconclusive"},
    GATEWAY_ACCESS_ALLOW: {GATEWAY_ACCESS_ALLOW: "pass", GATEWAY_ACCESS_DENY: "fail"},
    GATEWAY_ACCESS_DENY: {GATEWAY_ACCESS_ALLOW: "fail", GATEWAY_ACCESS_DENY: "pass"},
}

# Offer ledgers are independent of request outcomes; see docs/states.md for counting.
OFFER_NOT_OFFERED: Final = "not_offered"
OFFER_DISPATCHING: Final = "dispatching"
OFFER_STARTED: Final = "started"
OFFER_CANCELLED: Final = "cancelled"
OFFER_DROPPED_LOCAL: Final = "dropped_local"
OFFER_DROPPED_LATE: Final = "dropped_late"
OFFER_DISPATCHED: Final = "dispatched"
OFFER_UNISSUED: Final = "unissued"
OFFER_OUTCOMES: Final = (
    OFFER_NOT_OFFERED,
    OFFER_DISPATCHING,
    OFFER_STARTED,
    OFFER_CANCELLED,
    OFFER_DROPPED_LOCAL,
    OFFER_DROPPED_LATE,
    OFFER_DISPATCHED,
    OFFER_UNISSUED,
)
TRAFFIC_OFFER_OUTCOMES: Final = (
    OFFER_NOT_OFFERED,
    OFFER_DISPATCHING,
    OFFER_STARTED,
    OFFER_CANCELLED,
    OFFER_DROPPED_LOCAL,
    OFFER_DROPPED_LATE,
)
MULTI_USER_OFFER_OUTCOMES: Final = (
    OFFER_DISPATCHED,
    OFFER_DROPPED_LOCAL,
    OFFER_DROPPED_LATE,
    OFFER_UNISSUED,
    OFFER_NOT_OFFERED,
)
# Terminal here means eligible for final accounting, not immutable during dispatch.
OFFER_TRANSIENT_OUTCOMES: Final = frozenset({OFFER_DISPATCHING})
OFFER_TERMINAL_OUTCOMES: Final = frozenset(OFFER_OUTCOMES) - OFFER_TRANSIENT_OUTCOMES
OFFER_TRANSITIONS: Final = {
    OFFER_NOT_OFFERED: frozenset({OFFER_NOT_OFFERED, OFFER_DISPATCHING, OFFER_DROPPED_LOCAL, OFFER_DROPPED_LATE}),
    OFFER_DISPATCHING: frozenset({OFFER_STARTED, OFFER_DROPPED_LATE, OFFER_NOT_OFFERED}),
    OFFER_STARTED: frozenset({OFFER_CANCELLED, OFFER_DROPPED_LATE, OFFER_NOT_OFFERED}),
    OFFER_CANCELLED: frozenset({OFFER_NOT_OFFERED}),
    OFFER_DROPPED_LOCAL: frozenset(),
    OFFER_DROPPED_LATE: frozenset(),
}


# Per-check phase: internal runner state, not a public contract; not in describe().
CHECK_PHASE_INFERENCE: Final = "inference"
CHECK_PHASE_JUDGING: Final = "judging"
CHECK_PHASE_DONE: Final = "done"
CHECK_PHASES: Final = (CHECK_PHASE_INFERENCE, CHECK_PHASE_JUDGING, CHECK_PHASE_DONE)
CHECK_PHASE_TRANSITIONS: Final = {
    CHECK_PHASE_INFERENCE: frozenset({CHECK_PHASE_INFERENCE, CHECK_PHASE_JUDGING, CHECK_PHASE_DONE}),
    CHECK_PHASE_JUDGING: frozenset({CHECK_PHASE_JUDGING, CHECK_PHASE_DONE}),
    CHECK_PHASE_DONE: frozenset({CHECK_PHASE_DONE}),
}
# These checks wait for judging when the request pack contains judge-scored specs.
JUDGED_CHECKS: Final = frozenset({"correctness", "load"})

# Run lifecycle: .web.json state and run API state.
RUN_QUEUED: Final = "queued"
RUN_RUNNING: Final = "running"
RUN_STOPPING: Final = "stopping"
RUN_COMPLETED: Final = "completed"
RUN_INTERRUPTED: Final = "interrupted"
RUN_ERROR: Final = "error"
RUN_STATES: Final = (RUN_QUEUED, RUN_RUNNING, RUN_STOPPING, RUN_COMPLETED, RUN_INTERRUPTED, RUN_ERROR)
RUN_OWNED_STATES: Final = frozenset({RUN_RUNNING, RUN_STOPPING})
RUN_IN_PROGRESS_STATES: Final = frozenset({RUN_RUNNING, RUN_QUEUED, RUN_STOPPING})
RUN_TERMINAL_STATES: Final = frozenset({RUN_COMPLETED, RUN_INTERRUPTED, RUN_ERROR})
RUN_TRANSITIONS: Final = {
    RUN_QUEUED: frozenset({RUN_RUNNING, RUN_STOPPING, RUN_COMPLETED, RUN_INTERRUPTED, RUN_ERROR}),
    RUN_RUNNING: frozenset({RUN_STOPPING, RUN_COMPLETED, RUN_INTERRUPTED, RUN_ERROR}),
    RUN_STOPPING: frozenset({RUN_COMPLETED, RUN_INTERRUPTED, RUN_ERROR}),
    RUN_COMPLETED: frozenset({RUN_ERROR}),  # run_detail exposes unreadable saved reports as error.
    RUN_INTERRUPTED: frozenset({RUN_COMPLETED, RUN_ERROR}),
    RUN_ERROR: frozenset({RUN_INTERRUPTED}),  # Manual evidence recovery of a given-up run only.
}

# Server activity: admission blockers, also exposed as X-Giraffe-Error-Code.
SERVER_RUN_ACTIVE: Final = "run_active"
SERVER_RUN_STARTING: Final = "run_starting"
SERVER_RUN_STOPPING: Final = "run_stopping"
SERVER_CONNECTION_TEST: Final = "connection_test_running"
SERVER_ACTIVITIES: Final = (SERVER_RUN_ACTIVE, SERVER_RUN_STARTING, SERVER_RUN_STOPPING,
                            SERVER_CONNECTION_TEST)
ADMISSION_BLOCKERS: Final = {
    "start_run": (SERVER_RUN_ACTIVE, SERVER_RUN_STOPPING, SERVER_CONNECTION_TEST),
    "test_connection": (SERVER_RUN_ACTIVE, SERVER_RUN_STARTING, SERVER_CONNECTION_TEST),
    "tokenizer_preview": (SERVER_RUN_ACTIVE,),
    "compare": (SERVER_RUN_ACTIVE,),
    "recovery": (SERVER_RUN_ACTIVE, SERVER_RUN_STARTING, SERVER_RUN_STOPPING),
}


def admission_conflict(operation: str, activities: Collection[str]) -> str | None:
    """Return the first listed blocker; unknown operations raise KeyError."""
    return next((code for code in ADMISSION_BLOCKERS[operation] if code in activities), None)


# Run error kinds: .web.json error_kind, set by every writer of .web.json error so
# reconciliation never matches on message text. Not a public contract; not in describe().
ERROR_KIND_RECOVERY_FAILED: Final = "recovery_failed"      # evidence recovery attempt failed
ERROR_KIND_WRITER_STOPPED: Final = "writer_stopped"        # owner died before a report was saved
ERROR_KIND_SERVER_STOPPED: Final = "server_stopped"        # local server shut down mid-run
ERROR_KIND_STATUS_UNSAVED: Final = "status_unsaved"        # final .web.json write failed
ERROR_KIND_HTML_EXPORT: Final = "html_export"              # report.html failed; report.json complete
ERROR_KIND_REPORT_CLEANUP: Final = "report_cleanup"        # post-publish cleanup failed; report.json complete
ERROR_KIND_REPORT_UNSAVED: Final = "report_unsaved"        # report.json failed; summary.json written
ERROR_KIND_RUN_FAILED: Final = "run_failed"                # run raised before export ("Run could not finish")
ERROR_KIND_FINALIZATION_FAILED: Final = "finalization_failed"  # web finalization raised
ERROR_KINDS: Final = (
    ERROR_KIND_RECOVERY_FAILED, ERROR_KIND_WRITER_STOPPED, ERROR_KIND_SERVER_STOPPED,
    ERROR_KIND_STATUS_UNSAVED, ERROR_KIND_HTML_EXPORT, ERROR_KIND_REPORT_CLEANUP,
    ERROR_KIND_REPORT_UNSAVED, ERROR_KIND_RUN_FAILED, ERROR_KIND_FINALIZATION_FAILED,
)
# Kinds a valid report.json makes stale; html_export only once report.html exists.
ERROR_KINDS_RESOLVED_BY_REPORT: Final = frozenset({
    ERROR_KIND_RECOVERY_FAILED, ERROR_KIND_WRITER_STOPPED, ERROR_KIND_SERVER_STOPPED,
    ERROR_KIND_STATUS_UNSAVED, ERROR_KIND_REPORT_UNSAVED,
})
ERROR_WRITER_STOPPED: Final = "The writer stopped before a complete report was saved."
RUN_ERROR_KEYS: Final = ("error", "error_id", "error_kind")
RUN_RECOVERY_KEYS: Final = ("recovery_attempts", "recovery_retry_at")

# Evidence recovery is independent of the run lifecycle, one state per run directory.
RECOVERY_NONE: Final = "none"
RECOVERY_PENDING: Final = "pending"
RECOVERY_RETRYING: Final = "retrying"
RECOVERY_GIVEN_UP: Final = "given_up"
RECOVERY_STATES: Final = (RECOVERY_NONE, RECOVERY_PENDING, RECOVERY_RETRYING, RECOVERY_GIVEN_UP)
RECOVERY_ACTIVE_STATES: Final = frozenset({RECOVERY_PENDING, RECOVERY_RETRYING})
RECOVERY_MAX_ATTEMPTS: Final = 5

# Run stop reasons: RunState.reason and report.json abort_reason (fixed text only).
STOP_CANCELLED_BY_USER: Final = "cancelled by user"
STOP_SHUTDOWN: Final = "server shut down"
STOP_RUN_CANCELLED: Final = "run cancelled"
STOP_MAX_DURATION: Final = "maximum run duration reached"
STOP_REQUEST_BUDGET: Final = "maximum request budget reached"
STOP_ERROR_THRESHOLD: Final = "error threshold reached"
STOP_RATE_LIMIT: Final = "rate limit threshold reached"
STOP_REASONS: Final = (STOP_CANCELLED_BY_USER, STOP_SHUTDOWN, STOP_RUN_CANCELLED, STOP_MAX_DURATION,
                       STOP_REQUEST_BUDGET, STOP_ERROR_THRESHOLD, STOP_RATE_LIMIT)
# Stops somebody asked for: no limit was reached, so no limit advice applies.
STOP_REQUEST_REASONS: Final = frozenset({STOP_CANCELLED_BY_USER, STOP_SHUTDOWN})

# Run stop causes: raw latched state, including free-text reasons.
STOP_KIND_USER: Final = "user"
STOP_KIND_SHUTDOWN: Final = "shutdown"
STOP_KIND_CANCELLED: Final = "cancelled"
STOP_KIND_DURATION: Final = "duration"
STOP_KIND_REQUEST_BUDGET: Final = "request_budget"
STOP_KIND_ERROR_THRESHOLD: Final = "error_threshold"
STOP_KIND_RATE_LIMIT: Final = "rate_limit"
STOP_KIND_ENDPOINTS_UNRESPONSIVE: Final = "endpoints_unresponsive"
STOP_KIND_MEMORY: Final = "memory"
STOP_KINDS: Final = (STOP_KIND_USER, STOP_KIND_SHUTDOWN, STOP_KIND_CANCELLED, STOP_KIND_DURATION,
                     STOP_KIND_REQUEST_BUDGET, STOP_KIND_ERROR_THRESHOLD,
                     STOP_KIND_RATE_LIMIT, STOP_KIND_ENDPOINTS_UNRESPONSIVE, STOP_KIND_MEMORY)
STOP_SOFT_KINDS: Final = frozenset({STOP_KIND_REQUEST_BUDGET})
STOP_REASON_KIND: Final = {
    STOP_CANCELLED_BY_USER: STOP_KIND_USER, STOP_SHUTDOWN: STOP_KIND_SHUTDOWN,
    STOP_RUN_CANCELLED: STOP_KIND_CANCELLED,
    STOP_MAX_DURATION: STOP_KIND_DURATION, STOP_REQUEST_BUDGET: STOP_KIND_REQUEST_BUDGET,
    STOP_ERROR_THRESHOLD: STOP_KIND_ERROR_THRESHOLD, STOP_RATE_LIMIT: STOP_KIND_RATE_LIMIT,
}

# Condition lifecycle: observations.targets.*.conditions[].status before aggregation.
CONDITION_LIFECYCLE: Final = ("waiting", "running", "finished")
CONDITION_UNFINISHED: Final = frozenset({"waiting", "running"})
CONDITION_RECOVERED: Final = "interrupted"
CONDITION_TRANSITIONS: Final = {
    "waiting": frozenset({"running", "finished"}),
    "running": frozenset({"running", "finished"}),
    "finished": frozenset({"running"}),
}

# Scale-down control phase: .scale-down-status.json phase.
SCALE_DOWN_PHASES: Final = ("baseline", "waiting_for_output", "armed", "observing",
                          "post_removal", "finalizing", "finished")
SCALE_DOWN_CLOSING_PHASES: Final = frozenset({"finalizing", "finished"})
SCALE_DOWN_TRANSITIONS: Final = {
    "baseline": frozenset({"waiting_for_output", "finalizing", "finished"}),
    "waiting_for_output": frozenset({"armed", "finalizing", "finished"}),
    "armed": frozenset({"observing", "finalizing", "finished"}),
    "observing": frozenset({"post_removal", "finalizing", "finished"}),
    "post_removal": frozenset({"finalizing", "finished"}),
    "finalizing": frozenset({"finished"}),
    "finished": frozenset(),
}


# Connection test: /api/targets/test-connection status.
CONNECTION_CONNECTED: Final = "connected"
CONNECTION_UNVERIFIED: Final = "unverified"
CONNECTION_NEEDS_MODEL: Final = "needs_model"
CONNECTION_TEST_STATUSES: Final = (
    CONNECTION_CONNECTED, CONNECTION_UNVERIFIED, CONNECTION_NEEDS_MODEL,
)

CONNECTION_USABLE_STATUSES: Final = frozenset({CONNECTION_CONNECTED, CONNECTION_UNVERIFIED})

# Connection context discovery: /api/targets/test-connection context_window_reason (None on success).
CONNECTION_CONTEXT_UNAVAILABLE: Final = "unavailable"
CONNECTION_CONTEXT_NO_WINDOW: Final = "no_window"
CONNECTION_CONTEXT_WINDOW_REASONS: Final = (
    CONNECTION_CONTEXT_UNAVAILABLE, CONNECTION_CONTEXT_NO_WINDOW,
)

# Token-evidence probe: observations.targets.*.token_evidence.status.
TOKEN_EVIDENCE_NOT_PROBED: Final = "not_probed"
TOKEN_EVIDENCE_PROBING: Final = "probing"
TOKEN_EVIDENCE_OBSERVED: Final = "observed"
TOKEN_EVIDENCE_UNAVAILABLE: Final = "unavailable"
TOKEN_EVIDENCE_STATUSES: Final = (
    TOKEN_EVIDENCE_NOT_PROBED, TOKEN_EVIDENCE_PROBING, TOKEN_EVIDENCE_OBSERVED, TOKEN_EVIDENCE_UNAVAILABLE,
)

# Token-evidence probe fields: observations.targets.*.token_evidence.logprobs and usage.
TOKEN_EVIDENCE_UNVERIFIED: Final = "unverified"
TOKEN_EVIDENCE_SUPPORTED: Final = "supported"
TOKEN_EVIDENCE_PARTIAL: Final = "partial"
TOKEN_EVIDENCE_NOT_RETURNED: Final = "not_returned"
TOKEN_EVIDENCE_REJECTED: Final = "rejected"
TOKEN_EVIDENCE_FIELD_STATES: Final = (
    TOKEN_EVIDENCE_UNVERIFIED, TOKEN_EVIDENCE_SUPPORTED, TOKEN_EVIDENCE_PARTIAL,
    TOKEN_EVIDENCE_NOT_RETURNED, TOKEN_EVIDENCE_REJECTED,
)

TOKEN_EVIDENCE_TRANSITIONS: Final = {
    TOKEN_EVIDENCE_NOT_PROBED: frozenset({TOKEN_EVIDENCE_PROBING, TOKEN_EVIDENCE_OBSERVED, TOKEN_EVIDENCE_UNAVAILABLE}),
    TOKEN_EVIDENCE_PROBING: frozenset({TOKEN_EVIDENCE_PROBING, TOKEN_EVIDENCE_OBSERVED, TOKEN_EVIDENCE_UNAVAILABLE}),
    TOKEN_EVIDENCE_OBSERVED: frozenset({TOKEN_EVIDENCE_OBSERVED}),
    TOKEN_EVIDENCE_UNAVAILABLE: frozenset({TOKEN_EVIDENCE_UNAVAILABLE}),
}

# Restart observation: observations.targets.*.restart.status.
RESTART_BLOCKED: Final = "blocked"
RESTART_HOOK_COMPLETED: Final = "hook_completed"
RESTART_READY: Final = "ready"
RESTART_STATUSES: Final = (
    RESTART_BLOCKED, RESTART_HOOK_COMPLETED, RESTART_READY,
)

RESTART_TRANSITIONS: Final = {
    RESTART_BLOCKED: frozenset({RESTART_HOOK_COMPLETED}),
    RESTART_HOOK_COMPLETED: frozenset({RESTART_READY, RESTART_BLOCKED}),
    RESTART_READY: frozenset(),
}

# Telemetry snapshot: observations.targets.*.serving_telemetry.snapshots[].status, including host scrapes.
TELEMETRY_AVAILABLE: Final = "available"
TELEMETRY_STALE_SAMPLES: Final = "stale_samples"
TELEMETRY_ABSENT_FAMILIES: Final = "absent_families"
TELEMETRY_UNSUPPORTED_FORMAT: Final = "unsupported_format"
TELEMETRY_EMPTY_RESPONSE: Final = "empty_response"
TELEMETRY_CONNECTION_FAILURE: Final = "connection_failure"
TELEMETRY_RUN_STOPPED: Final = "run_stopped"
TELEMETRY_AUTHENTICATION_DENIED: Final = "authentication_denied"
TELEMETRY_ENDPOINT_ABSENT: Final = "endpoint_absent"
TELEMETRY_RESPONSE_LIMIT: Final = "response_limit"
TELEMETRY_SNAPSHOT_STATUSES: Final = (
    TELEMETRY_AVAILABLE, TELEMETRY_STALE_SAMPLES, TELEMETRY_ABSENT_FAMILIES, TELEMETRY_UNSUPPORTED_FORMAT,
    TELEMETRY_EMPTY_RESPONSE, TELEMETRY_CONNECTION_FAILURE, TELEMETRY_RUN_STOPPED,
    TELEMETRY_AUTHENTICATION_DENIED, TELEMETRY_ENDPOINT_ABSENT, TELEMETRY_RESPONSE_LIMIT,
)

# Discovery remembers runtime scrape results; stopped scrapes return before recording discovery.
TELEMETRY_DISCOVERY_STATUSES: Final = tuple(
    status for status in TELEMETRY_SNAPSHOT_STATUSES if status != TELEMETRY_RUN_STOPPED)
TELEMETRY_USABLE_STATUSES: Final = frozenset({TELEMETRY_AVAILABLE, TELEMETRY_STALE_SAMPLES, TELEMETRY_ABSENT_FAMILIES})
TELEMETRY_DISCOVERY_REUSABLE_STATUSES: Final = frozenset({TELEMETRY_AVAILABLE, TELEMETRY_STALE_SAMPLES})

# Gateway attribution: observations.targets.*.gateway_attribution.state and check metrics.state.
GATEWAY_ATTRIBUTION_NOT_SELECTED: Final = "not_selected"
GATEWAY_ATTRIBUTION_UNAVAILABLE: Final = "unavailable"
GATEWAY_ATTRIBUTION_UNSUPPORTED: Final = "unsupported"
GATEWAY_ATTRIBUTION_UNVERIFIED: Final = "unverified"
GATEWAY_ATTRIBUTION_VERIFIED: Final = "verified"
GATEWAY_ATTRIBUTION_MISMATCH: Final = "mismatch"
GATEWAY_ATTRIBUTION_STATES: Final = (
    GATEWAY_ATTRIBUTION_NOT_SELECTED, GATEWAY_ATTRIBUTION_UNAVAILABLE, GATEWAY_ATTRIBUTION_UNSUPPORTED,
    GATEWAY_ATTRIBUTION_UNVERIFIED, GATEWAY_ATTRIBUTION_VERIFIED, GATEWAY_ATTRIBUTION_MISMATCH,
)

GATEWAY_ATTRIBUTION_CHECK_STATUS: Final = {
    GATEWAY_ATTRIBUTION_NOT_SELECTED: "skipped", GATEWAY_ATTRIBUTION_VERIFIED: "pass",
    GATEWAY_ATTRIBUTION_MISMATCH: "fail", GATEWAY_ATTRIBUTION_UNAVAILABLE: "inconclusive",
    GATEWAY_ATTRIBUTION_UNSUPPORTED: "inconclusive", GATEWAY_ATTRIBUTION_UNVERIFIED: "inconclusive",
}

# Prompt processing speed: check metrics.prefill lengths[].conditions.*.state.
PREFILL_MEASURED: Final = "measured"
PREFILL_UNAVAILABLE: Final = "unavailable"
PREFILL_STATES: Final = (PREFILL_MEASURED, PREFILL_UNAVAILABLE)
# Why a request is excluded from a condition's measured cohort.
PREFILL_EXCLUSIONS: Final = ("no_engine_timing", "inconsistent_timing", "partial_reuse",
                             "failed", "context_rejected", "context_truncated", "window_exceeded", "not_sent")

# Condition aggregate: report conditions and condition_summary.aggregate_status.
CONDITION_AGGREGATE_WAITING: Final = "waiting"
CONDITION_AGGREGATE_RUNNING: Final = "running"
CONDITION_AGGREGATE_PASSED: Final = "passed"
CONDITION_AGGREGATE_FAILED: Final = "failed"
CONDITION_AGGREGATE_INCONCLUSIVE: Final = "inconclusive"
CONDITION_AGGREGATE_SKIPPED: Final = "skipped"
CONDITION_AGGREGATE_STOPPED: Final = "stopped"
CONDITION_AGGREGATE_STATUSES: Final = (
    CONDITION_AGGREGATE_WAITING, CONDITION_AGGREGATE_RUNNING, CONDITION_AGGREGATE_PASSED,
    CONDITION_AGGREGATE_FAILED, CONDITION_AGGREGATE_INCONCLUSIVE, CONDITION_AGGREGATE_SKIPPED,
    CONDITION_AGGREGATE_STOPPED,
)


CONDITION_VERDICT_STATUS: Final = {
    "pass": CONDITION_AGGREGATE_PASSED, "fail": CONDITION_AGGREGATE_FAILED,
    "blocked": CONDITION_AGGREGATE_INCONCLUSIVE, "inconclusive": CONDITION_AGGREGATE_INCONCLUSIVE,
    "skipped": CONDITION_AGGREGATE_SKIPPED,
}

# Condition stop causes: condition rows and condition_summary.reason; hashed workloads also use prose.
CONDITION_STOP_RUN: Final = "run stopped"
CONDITION_STOP_TIME_LIMIT: Final = "time limit reached"
CONDITION_STOP_REQUEST_BUDGET: Final = "request budget reached"
CONDITION_STOP_EARLY: Final = "check stopped early"
CONDITION_STOP_REASONS: Final = (CONDITION_STOP_RUN, CONDITION_STOP_TIME_LIMIT,
                               CONDITION_STOP_REQUEST_BUDGET, CONDITION_STOP_EARLY)
CONDITION_STOP_REASON_MARKERS: Final = ("run stopped", "time limit", "request budget", "cancelled", "shut down",
                                        "aborted")


def _undeclared(message: str) -> None:
    # These guards run inside workload tasks that contain exceptions on purpose,
    # so tests record the violation and fail at teardown instead of raising.
    logger.warning(message)
    if STRICT_TRANSITIONS:
        STRICT_VIOLATIONS.append(message)


def check_tokenizer_source(source: str) -> None:
    """Flag an undeclared tokenizer source."""
    if source not in TOKENIZER_SOURCES:
        _undeclared(f"Undeclared tokenizer source: {source!r}")


def check_residency_state(state: str) -> None:
    """Flag an undeclared residency state."""
    if state not in RESIDENCY_STATES:
        _undeclared(f"Undeclared residency state: {state!r}")


def check_plan_confidence(confidence: str) -> None:
    """Flag an undeclared plan confidence."""
    if confidence not in PLAN_CONFIDENCE:
        _undeclared(f"Undeclared plan confidence: {confidence!r}")


def check_judging_stop_reason(reason: str | None) -> None:
    """Flag an undeclared judging stop reason when judging stopped early."""
    if reason is not None and reason not in JUDGING_STOP_REASONS:
        _undeclared(f"Undeclared judging stop reason: {reason!r}")


def check_judge_vote_error_reason(reason: str) -> None:
    """Flag an undeclared judge vote error reason."""
    if reason not in JUDGE_VOTE_ERROR_REASONS:
        _undeclared(f"Undeclared judge vote error reason: {reason!r}")


def check_tokenizer_calibration(status: str, reason: str | None) -> None:
    """Check the saved calibration vocabulary, including success without a reason."""
    if status not in TOKENIZER_CALIBRATION_STATUSES or (reason is not None and reason not in TOKENIZER_CALIBRATION_REASONS):
        _undeclared(f"Undeclared tokenizer calibration: {status!r} / {reason!r}")


def check_gateway_policy_outcome(qualification: str, status: str) -> None:
    """Flag an undeclared qualification or qualification/status pair."""
    if status in GATEWAY_POLICY_STATUSES.get(qualification, ()):
        return
    message = f"Undeclared gateway policy outcome: {qualification!r} / {status!r}"
    _undeclared(message)


def check_gateway_access_observation(observed: str, reason: str) -> None:
    """Flag undeclared access observations or reason codes, including unrun cases."""
    if observed in GATEWAY_ACCESS_OBSERVATIONS and reason in GATEWAY_ACCESS_REASONS:
        return
    message = f"Undeclared gateway access observation: {observed!r} / {reason!r}"
    _undeclared(message)


def gateway_access_case_status(expected: str, observed: str) -> str:
    """Apply the declared observation/expectation rule without changing unknown-value fallback."""
    status = GATEWAY_ACCESS_CASE_STATUSES.get(observed, {}).get(expected)
    if status is not None:
        return status
    message = f"Undeclared gateway access case: expected {expected!r}, observed {observed!r}"
    _undeclared(message)
    return "inconclusive" if observed == GATEWAY_ACCESS_UNVERIFIED else "pass" if observed == expected else "fail"


def check_offer_transition(old: str, new: str) -> None:
    """Flag traffic ledger writes outside the declared transition table."""
    if new in OFFER_TRANSITIONS.get(old, ()):
        return
    message = f"Undeclared offer transition: {old!r} -> {new!r}"
    _undeclared(message)


def check_multi_user_offer_outcome(outcome: str) -> None:
    """Flag a final multi-user offer value outside its own accounting vocabulary."""
    if outcome in MULTI_USER_OFFER_OUTCOMES:
        return
    message = f"Undeclared multi-user offer outcome: {outcome!r}"
    _undeclared(message)


def run_transition_allowed(current: str | None, new: str) -> bool:
    return current not in RUN_TRANSITIONS or current == new or new in RUN_TRANSITIONS[current]


def check_run_transition(current: str | None, new: str | None) -> None:
    """Warn about an undeclared run-state write, or raise under STRICT_TRANSITIONS."""
    if new is None or run_transition_allowed(current, new) and new in RUN_TRANSITIONS:
        return
    message = f"Undeclared run state transition: {current!r} -> {new!r}"
    if STRICT_TRANSITIONS:
        raise AssertionError(message)
    logger.warning(message)


def check_scale_down_transition(current: str, new: str) -> None:
    """Flag a phase write that SCALE_DOWN_TRANSITIONS does not declare."""
    if new not in SCALE_DOWN_PHASES:
        raise ValueError("Unknown scale-down phase")
    if current == new or new in SCALE_DOWN_TRANSITIONS[current]:
        return
    message = f"Undeclared scale-down transition: {current!r} -> {new!r}"
    if STRICT_TRANSITIONS:
        raise AssertionError(message)
    logger.warning(message)


def check_token_evidence_transition(current: str, new: str) -> None:
    if new in TOKEN_EVIDENCE_TRANSITIONS.get(current, ()):
        return
    message = f"Undeclared token evidence transition: {current!r} -> {new!r}"
    if STRICT_TRANSITIONS:
        raise AssertionError(message)
    logger.warning(message)


def check_check_phase_transition(current: str, new: str) -> None:
    """Warn about an undeclared check-phase write, or raise under STRICT_TRANSITIONS."""
    if new in CHECK_PHASE_TRANSITIONS and (
            current not in CHECK_PHASE_TRANSITIONS or new in CHECK_PHASE_TRANSITIONS[current]):
        return
    message = f"Undeclared check phase transition: {current!r} -> {new!r}"
    if STRICT_TRANSITIONS:
        raise AssertionError(message)
    logger.warning(message)


def check_metric_state(state: str, value: object) -> None:
    """Reject an undeclared metric state or a value that disagrees with it in tests; warn in production."""
    if state in METRIC_STATES and (value is not None) == (state in METRIC_VALUE_STATES):
        return
    message = f"Invalid metric state: {state!r} (value present: {value is not None})"
    if STRICT_TRANSITIONS:
        raise AssertionError(message)
    logger.warning(message)


def check_reason_code(code: str | None, *, text: str = "") -> None:
    """Reject missing/undeclared reason coverage in tests; warn in production."""
    if code in BASELINE_REASON_CODES:
        return
    message = f"Undeclared baseline reason code: {code!r} ({text})"
    if STRICT_TRANSITIONS:
        raise AssertionError(message)
    logger.warning(message)


def worst_baseline_comparability(verdicts: Collection[str]) -> str:
    """Combine target verdicts in severity order, including an empty comparison."""
    if BASELINE_NOT_COMPARABLE in verdicts:
        return BASELINE_NOT_COMPARABLE
    if BASELINE_UNKNOWN in verdicts:
        return BASELINE_UNKNOWN
    return BASELINE_COMPARABLE


def baseline_comparability(codes: Collection[str]) -> str:
    for code in codes:
        check_reason_code(code)
    return worst_baseline_comparability([
        BASELINE_REASON_CODES.get(code, BASELINE_UNKNOWN) for code in codes])


def recovery_state(state: str | None, *, error_kind: str | None, journal_intact: bool, report_complete: bool,
                   released: bool, attempts: int, adoptable: bool) -> str:
    """The one evidence-recovery decision, for the server's recovery sweep and every reader.

    ``state`` is the run's derived metadata state (``storage.derive_run_metadata``
    applied), so a dead writer still labelled running already reads ``interrupted``
    and an in-progress state means a live writer owns the run. ``journal_intact``:
    an intact journal, or one that cannot be read now (each failed read of it is a
    failed attempt). ``report_complete``: report.json owns the evidence or cannot be
    read now. ``released``: the current journal version was released with
    ``set_kept(False)``. ``attempts``: normalized failed attempts. ``adoptable``: the
    server reconciles this folder (``storage.is_giraffe_run``).

    - none: no intact unreleased journal needs a report, or a live writer owns it.
    - pending / retrying: the sweep will rebuild the report (retrying after a failure).
    - given_up: an intact, unreleased journal the sweep will not rebuild: the maximum
      attempts failed, the folder is not one the server adopts, or the run is in a
      state recovery never starts from (for example a completed run whose report.json
      is corrupt). Manual recovery still works.
    """
    if (not journal_intact or report_complete or released or state is None
            or state in RUN_IN_PROGRESS_STATES):
        return RECOVERY_NONE
    if adoptable and attempts < RECOVERY_MAX_ATTEMPTS and (
            state == RUN_INTERRUPTED or (state == RUN_ERROR and error_kind == ERROR_KIND_REPORT_UNSAVED)):
        return RECOVERY_RETRYING if attempts else RECOVERY_PENDING
    return RECOVERY_GIVEN_UP


def describe() -> dict:
    return {
        "tokenizer_sources": list(TOKENIZER_SOURCES),
        "tokenizer_calibration_statuses": list(TOKENIZER_CALIBRATION_STATUSES),
        "tokenizer_calibration_reasons": list(TOKENIZER_CALIBRATION_REASONS),
        "residency_states": list(RESIDENCY_STATES),
        "residency_phases": list(RESIDENCY_PHASES),
        "plan_confidence": list(PLAN_CONFIDENCE),
        "judging_stop_reasons": list(JUDGING_STOP_REASONS),
        "judge_vote_error_reasons": list(JUDGE_VOTE_ERROR_REASONS),
        "gateway_policy_qualifications": sorted(GATEWAY_POLICY_QUALIFICATIONS),
        "gateway_access_expected": sorted(GATEWAY_ACCESS_EXPECTED),
        "gateway_access_observations": sorted(GATEWAY_ACCESS_OBSERVATIONS),
        "gateway_access_reasons": sorted(GATEWAY_ACCESS_REASONS),
        "gateway_access_denial_kinds": sorted(GATEWAY_ACCESS_DENIAL_KINDS),
        "offer_outcomes": sorted(OFFER_OUTCOMES),
        "traffic_offer_outcomes": sorted(TRAFFIC_OFFER_OUTCOMES),
        "multi_user_offer_outcomes": sorted(MULTI_USER_OFFER_OUTCOMES),
        "offer_terminal_outcomes": sorted(OFFER_TERMINAL_OUTCOMES),
        "offer_transient_outcomes": sorted(OFFER_TRANSIENT_OUTCOMES),
        "gateway_policy_statuses": {key: sorted(value) for key, value in GATEWAY_POLICY_STATUSES.items()},
        "gateway_access_case_statuses": {key: dict(value) for key, value in GATEWAY_ACCESS_CASE_STATUSES.items()},
        "offer_transitions": {key: sorted(value) for key, value in OFFER_TRANSITIONS.items()},
        "check_statuses": list(CHECK_STATUSES), "problem_statuses": sorted(PROBLEM_STATUSES),
        "exit_codes": {**EXIT_CODES, "cancelled": EXIT_CODE_CANCELLED,
                       "usage_error": EXIT_CODE_USAGE, "default": EXIT_CODE_DEFAULT},
        "metric_states": list(METRIC_STATES),
        "metric_value_states": [s for s in METRIC_STATES if s in METRIC_VALUE_STATES],
        "unavailable_causes": list(UNAVAILABLE_CAUSES),
        "request_statuses": list(REQUEST_STATUSES), "run_states": list(RUN_STATES),
        "recovery_states": list(RECOVERY_STATES), "recovery_max_attempts": RECOVERY_MAX_ATTEMPTS,
        "request_budget_exemptions": list(REQUEST_BUDGET_EXEMPTIONS),
        "setup_probe_scenarios": list(SETUP_PROBE_SCENARIOS),
        "request_outcomes": list(REQUEST_OUTCOMES),
        "request_outcome_errors": sorted(REQUEST_OUTCOME_ERRORS),
        "request_outcome_excluded": sorted(REQUEST_OUTCOME_EXCLUDED),
        "judged_checks": sorted(JUDGED_CHECKS),
        "baseline_comparability": list(BASELINE_COMPARABILITY),
        "baseline_reason_codes": dict(BASELINE_REASON_CODES),
        "load_acceptance_changes": list(LOAD_ACCEPTANCE_CHANGES),
        "load_level_comparisons": list(LOAD_LEVEL_COMPARISONS),
        "server_activities": list(SERVER_ACTIVITIES),
        "admission": {operation: list(blockers) for operation, blockers in ADMISSION_BLOCKERS.items()},
        "run_in_progress_states": sorted(RUN_IN_PROGRESS_STATES),
        "run_terminal_states": sorted(RUN_TERMINAL_STATES),
        "run_transitions": {state: sorted(successors) for state, successors in RUN_TRANSITIONS.items()},
        "stop_reasons": list(STOP_REASONS), "stop_reasons_open": True,
        "stop_kinds": list(STOP_KINDS), "stop_soft_kinds": sorted(STOP_SOFT_KINDS),
        "stop_reason_kinds": dict(STOP_REASON_KIND),
        "condition_lifecycle": list(CONDITION_LIFECYCLE),
        "condition_transitions": {state: sorted(successors) for state, successors in CONDITION_TRANSITIONS.items()},
        "connection_test_statuses": list(CONNECTION_TEST_STATUSES),
        "connection_context_window_reasons": list(CONNECTION_CONTEXT_WINDOW_REASONS),
        "token_evidence_statuses": list(TOKEN_EVIDENCE_STATUSES),
        "token_evidence_field_states": list(TOKEN_EVIDENCE_FIELD_STATES),
        "restart_statuses": list(RESTART_STATUSES),
        "telemetry_snapshot_statuses": list(TELEMETRY_SNAPSHOT_STATUSES),
        "gateway_attribution_states": list(GATEWAY_ATTRIBUTION_STATES),
        "prefill_states": list(PREFILL_STATES), "prefill_exclusions": list(PREFILL_EXCLUSIONS),
        "condition_aggregate_statuses": list(CONDITION_AGGREGATE_STATUSES),
        "connection_usable_statuses": sorted(CONNECTION_USABLE_STATUSES),
        "telemetry_discovery_statuses": list(TELEMETRY_DISCOVERY_STATUSES),
        "telemetry_usable_statuses": sorted(TELEMETRY_USABLE_STATUSES),
        "telemetry_discovery_reusable_statuses": sorted(TELEMETRY_DISCOVERY_REUSABLE_STATUSES),
        "condition_stop_reasons": list(CONDITION_STOP_REASONS),
        "condition_stop_reason_markers": list(CONDITION_STOP_REASON_MARKERS),
        "token_evidence_transitions": {state: sorted(successors) for state, successors in TOKEN_EVIDENCE_TRANSITIONS.items()},
        "restart_transitions": {state: sorted(successors) for state, successors in RESTART_TRANSITIONS.items()},
        "gateway_attribution_check_status": dict(GATEWAY_ATTRIBUTION_CHECK_STATUS),
        "condition_verdict_status": dict(CONDITION_VERDICT_STATUS),
        "scale_down_phases": list(SCALE_DOWN_PHASES),
        "scale_down_transitions": {phase: sorted(successors) for phase, successors in SCALE_DOWN_TRANSITIONS.items()},
    }
