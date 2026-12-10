"""Closed lists of machine-readable diagnostic codes.

Leaf module: it imports nothing from ``giraffe``. A code labels an existing
branch; the English sentence written beside it is never parsed.
"""

from __future__ import annotations

# Request-level diagnostics: ``RequestRecord.error_code``.
# Codes the readers use.
REASONING_BUDGET_EXHAUSTED = "reasoning_budget_exhausted"
NO_ANSWER_OUTPUT = "no_answer_output"
INTENTIONAL_CANCELLATION = "intentional_cancellation"
REQUEST_FAILED = "request_failed"
TRANSPORT_TIMEOUT = "transport_timeout"
CONTEXT_LENGTH_REJECTED = "context_length_rejected"
HTTP_ERROR_STATUS = "http_error_status"
IDENTITY_UNAVAILABLE = "identity_unavailable"
IDENTITY_CHANGED = "identity_changed"
# Codes for the other assignment sites.
REQUEST_DEADLINE = "request_deadline"
INTENTIONAL_DEADLINE = "intentional_deadline"
RUN_DURATION_LIMIT = "run_duration_limit"
EXTERNAL_CANCELLATION = "external_cancellation"
USER_STOP = "user_stop"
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
        IDENTITY_UNAVAILABLE,
        IDENTITY_CHANGED,
        REQUEST_DEADLINE,
        INTENTIONAL_DEADLINE,
        RUN_DURATION_LIMIT,
        EXTERNAL_CANCELLATION,
        USER_STOP,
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

# Client-setup failures carried as ``.code`` on the ``ValueError`` raised while
# building a target's credential headers (read instead of the exception text).
API_KEY_ENV_NOT_SET = "api_key_env_not_set"
HEADER_ENV_NOT_SET = "header_env_not_set"
CLIENT_SETUP_ERROR_CODES: frozenset[str] = frozenset({API_KEY_ENV_NOT_SET, HEADER_ENV_NOT_SET})
