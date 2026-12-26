"""Allowlisted LiteLLM response evidence; raw errors never leave this parser."""
from datetime import datetime
from decimal import Decimal
import re

from .gateway_json import parse_gateway_json
from .models import GatewayResponseEvidence, ServiceTiming


_LIMITER_VERSION_HEADER = "x-litellm-rate-limiter-version"
_KEY_RESET_FORMAT = "%Y-%m-%d %H:%M:%S UTC"
_SCOPED_LIMIT_HEADERS = {
    "api_key_rpm": "x-ratelimit-api_key-limit-requests",
    "model_rpm": "x-ratelimit-model_saturation_check-limit-requests",
    "model_tpm": "x-ratelimit-model_saturation_check-limit-tokens",
    "priority_rpm": "x-ratelimit-priority_model-limit-requests",
}

_DYNAMIC_FIELDS = (r", Rate limit type: (?P<unit>requests|tokens), "
                   r"Model TPM: (?P<tpm>not configured|[1-9][0-9]{0,11}), "
                   r"Model RPM: (?P<rpm>[0-9]{1,12}), Remaining: 0")
_PRIORITY_REJECTION = re.compile(
    r"Priority-based rate limit exceeded\. Model: (?P<model>[^,\r\n]{1,256}), "
    r"Priority: (?P<tier>[^,\r\n]{1,64})" + _DYNAMIC_FIELDS
    + r"(?P<saturation>, Model saturation: [0-9]{1,3}\.[0-9]%)"
)
_CAPACITY_REJECTION = re.compile(
    r"Model capacity reached for (?P<model>[^,\r\n]{1,256})\. "
    r"Priority: (?P<tier>[^,\r\n]{1,64})" + _DYNAMIC_FIELDS
)


def service_timing(headers, receipt_ms: float) -> ServiceTiming | None:
    """LiteLLM forwards the provider's own processing measurement on this response."""
    overhead = headers.get("x-litellm-overhead-duration-ms")
    processing = headers.get("llm_provider-openai-processing-ms")
    if overhead is None or processing is None:
        return None
    if (any(name in headers for name in ("x-litellm-cache-key", "x-litellm-max-retries",
                                         "x-litellm-fallback-reason"))
            or headers.get("x-litellm-attempted-retries", "0") != "0"
            or headers.get("x-litellm-recovered-provider-errors", "0") != "0"
            or headers.get("x-litellm-attempted-fallbacks", "0") != "0"):
        return None
    # HTTPX combines repeated fields with commas. Reject those along with
    # signs, units, non-finite values and unbounded numbers.
    total = headers.get("x-litellm-response-duration-ms")
    if any(not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,24})?", value)
           for value in (overhead, processing, total) if value is not None):
        return None
    # Gateway total includes the upstream round trip. It only bounds the pair.
    if total is not None and not Decimal(overhead) + Decimal(processing) <= Decimal(total) <= Decimal(str(receipt_ms)):
        return None
    return ServiceTiming(source="litellm.openai_headers", scope="non_streaming_response",
                         gateway_overhead_ms=float(overhead), provider_processing_ms=float(processing))


def _bounded_limit(value):
    return int(value) if isinstance(value, str) and re.fullmatch(r"[0-9]{1,12}", value) else None


def _scoped_remaining_matches(headers, scope, unit, expected, *, clamp=False):
    name = f"x-ratelimit-{scope}-remaining-{unit}"
    if name not in headers:
        return True
    value = headers[name]
    if not isinstance(value, str) or not re.fullmatch(r"-?[0-9]{1,12}", value):
        return False
    remaining = int(value)
    return (max(0, remaining) if clamp else remaining) == expected


def _valid_key_reset(headers, reported_reset):
    if "reset_at" in headers and headers["reset_at"] != reported_reset:
        return False
    try:
        return datetime.strptime(reported_reset, _KEY_RESET_FORMAT).strftime(_KEY_RESET_FORMAT) == reported_reset
    except ValueError:
        return False


def _model_group(value):
    if (isinstance(value, str) and 0 < len(value) <= 256 and value.isprintable()
            and "," not in value and value == value.strip()):
        return value
    return None


def _saturation_evidence(suffix, header):
    match = re.fullmatch(r", Model saturation: ([0-9]{1,3}(?:\.[0-9]{1,6})?)%", suffix)
    if not match or (body := Decimal(match[1])) > 100:
        return (), None
    body_places = body.as_tuple().exponent
    body_radius = Decimal(5).scaleb(body_places - 1)
    lower, upper = max(Decimal(0), body - body_radius), min(Decimal(100), body + body_radius)
    if header is None:
        return (body,), (lower, upper)
    match = re.fullmatch(r"([0-9]{1,3}\.[0-9]{2})%", header) if isinstance(header, str) else None
    if not match or (precise := Decimal(match[1])) > 100:
        return (), None
    # LiteLLM rounds the same value separately for the body and header.
    header_radius = Decimal("0.005")
    lower, upper = max(lower, precise - header_radius), min(upper, precise + header_radius)
    if lower >= upper:
        return (), None
    return (body, precise), (lower, upper)


def response_evidence(status, body=b"", headers=None, *, declared_priority=None, expected_key_hash=None):
    kind = None if 200 <= status < 300 else "unknown"
    if status in {401, 403}:
        data = parse_gateway_json(body)
        error = data.get("error") if isinstance(data, dict) else None
        if isinstance(error, dict):
            error_type, message = error.get("type"), error.get("message", "")
            provider_error = not isinstance(message, str) or re.search(r"\b\w+Exception\b", message)
            if isinstance(error_type, str) and not provider_error:
                if status == 401 and error_type in {"token_not_found_in_db", "expired_key", "auth_error"}:
                    kind = "authentication"
                if status == 403 and error_type in {
                    "key_model_access_denied", "team_model_access_denied", "user_model_access_denied",
                    "org_model_access_denied", "project_model_access_denied",
                }:
                    kind = "model_access"
    evidence = GatewayResponseEvidence(error_kind=kind)
    headers = headers or {}
    evidence._response_cache_hit_reported = 200 <= status < 300 and "x-litellm-cache-key" in headers
    for name, field in (("x-ratelimit-limit-requests", "request_limit"),
                        ("x-ratelimit-remaining-requests", "request_remaining"),
                        ("x-ratelimit-limit-tokens", "token_limit"),
                        ("x-ratelimit-remaining-tokens", "token_remaining")):
        if (value := _bounded_limit(headers.get(name))) is not None:
            setattr(evidence, field, value)
    evidence._scoped_limits = {scope: _bounded_limit(headers[name])
                               for scope, name in _SCOPED_LIMIT_HEADERS.items() if name in headers}
    if headers.get(_LIMITER_VERSION_HEADER) == "v3":
        evidence.limiter_version = "v3"
        evidence.priority_request_limit = evidence._scoped_limits.get("priority_rpm")
    retry = headers.get("retry-after")
    if isinstance(retry, str) and re.fullmatch(r"[0-9]{1,8}(?:\.[0-9]{1,6})?", retry):
        evidence.retry_after_seconds = float(retry)
    if declared_priority and "x-litellm-priority" in headers:
        evidence.priority_matches = headers["x-litellm-priority"] == declared_priority
    no_reported_fallback = headers.get("x-litellm-attempted-fallbacks") in (None, "0")
    if status != 429:
        if 200 <= status < 300 and evidence.priority_request_limit is not None and no_reported_fallback:
            evidence._priority_model_group = _model_group(headers.get("x-litellm-model-group"))
        return evidence
    evidence.policy_rejection = "unknown"
    if _LIMITER_VERSION_HEADER in headers and evidence.limiter_version is None:
        return evidence
    data = parse_gateway_json(body)
    error = data.get("error") if isinstance(data, dict) else None
    if not isinstance(error, dict) or error.get("type") != "throttling_error" or error.get("code") not in (429, "429"):
        return evidence
    message = error.get("message")
    if not isinstance(message, str) or len(message) > 8192 or re.search(r"\b\w+Exception\b", message):
        return evidence
    key = re.fullmatch(r"Rate limit exceeded for api_key: ([0-9a-f]{64})\. Limit type: requests\. Current limit: ([0-9]{1,12}), Remaining: ([0-9]{1,12})\. Limit resets at: (?P<reset>[^\r\n]{1,128})", message)
    if key and key[1] == expected_key_hash:
        remaining = int(key[3])
        if (headers.get("rate_limit_type") not in (None, "requests")
                or not _scoped_remaining_matches(headers, "api_key", "requests", remaining, clamp=True)
                or not _valid_key_reset(headers, key["reset"])):
            return evidence
        evidence.error_kind, evidence.policy_rejection = "rate_limit", "key_rpm"
        evidence.rate_limit_unit = "requests"
        evidence.request_limit, evidence.request_remaining = int(key[2]), remaining
    elif match := _PRIORITY_REJECTION.fullmatch(message) or _CAPACITY_REJECTION.fullmatch(message):
        priority_pool = match.re is _PRIORITY_REJECTION
        scope = "priority_model" if priority_pool else "model_saturation_check"
        if (headers.get("rate_limit_type") not in (None, match["unit"])
                or not _scoped_remaining_matches(headers, scope, match["unit"], 0)):
            return evidence
        evidence.error_kind = "rate_limit"
        evidence.policy_rejection = "priority_pool" if priority_pool else "model_capacity"
        evidence.rate_limit_unit, evidence.model_rpm = match["unit"], int(match["rpm"])
        if (priority_pool and no_reported_fallback
                and headers.get("x-litellm-model-group") in (None, match["model"])):
            evidence._priority_model_group = _model_group(match["model"])
        if declared_priority:
            evidence.priority_matches = (match["tier"] == declared_priority
                                         and evidence.priority_matches is not False)
        evidence._model_tpm_unconfigured = match["tpm"] == "not configured"
        if not evidence._model_tpm_unconfigured:
            evidence._model_tpm = int(match["tpm"])
        evidence._reported_saturation, evidence._saturation_bounds = _saturation_evidence(
            match.groupdict().get("saturation", ""), headers.get("x-litellm-saturation"))
        if evidence._reported_saturation:
            evidence.saturation_percent = float(min(evidence._reported_saturation, key=lambda value: value.as_tuple().exponent))
    return evidence
