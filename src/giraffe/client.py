"""Bounded OpenAI-compatible requests and observable answer-stream measurements."""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import codecs
import html
import io
import json
import hashlib
from collections import defaultdict
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from http.cookiejar import CookieJar
import os
import re
import ssl
import uuid
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable, Literal
from urllib.parse import quote, urlsplit
import unicodedata

import httpx
from pydantic import ValidationError

from giraffe import clock, outbound
from . import reason_codes as rc, states
from .deployment import REDACTED, SERVER_ID_HEADERS, sanitize
from .measurement_reasons import record_client_reasons
from .caps import (
    MAX_GATEWAY_USAGE_TOKENS, MAX_SERVER_ID_CHARS, MAX_SERVER_MESSAGE_CHARS,
    MAX_TOKEN_EVIDENCE_PROBE_ATTEMPTS, MAX_TOOL_CALLS,
)
from giraffe.message_content import IMAGE_DATA_OMITTED, ImageData, without_quoted_images
from giraffe.models import PrefillEvidence, PrefillPromptCounts, ReasoningOff, ReasoningOffResult, RequestRecord, RequestSpec, RunConfig, Target
from .probe_questions import probe_messages
from .scoring_facts import response_constraint_digest
from giraffe.logprobs import LogprobBudget, LogprobCollector
from giraffe.token_comparison import answer_tokens, compares_tokens, separate_ids
from giraffe.transport import HTTPClientPool, _finish_cleanup, inference_header_bindings

logger = logging.getLogger(__name__)


# A non-cooperative endpoint must not grow the test process's memory indefinitely.
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_RESPONSE_EVENTS = 256
_RESERVED_OPTIONS = {"model", "messages", "stream", "max_tokens", "max_completion_tokens", "n"}
_MAX_CONTENT_READS = 65536
_MAX_OUTPUT_EVENTS = 4096
# Reuse completed HTTP/1.1 streams without waiting on servers that never send EOF.
_STREAM_DRAIN_SECONDS = 0.1
_REASONING_TAG_NAMES = ("think", "thinking", "reasoning")
_REASONING_TAG = re.compile(r"<(/?)(" + "|".join(_REASONING_TAG_NAMES) + ")>", re.IGNORECASE)
_REASONING_TAG_PREFIXES = {tag[:size] for name in _REASONING_TAG_NAMES
                          for tag in (f"<{name}>", f"</{name}>") for size in range(1, len(tag))}
_REASONING_TAG_PREFIX = re.compile("|".join(sorted(_REASONING_TAG_PREFIXES)), re.IGNORECASE)
_MAX_REASONING_TAG_PREFIX = max(map(len, _REASONING_TAG_PREFIXES))
_SURROGATE = re.compile(r"[\ud800-\udfff]")
REASONING_BUDGET_ERROR = "reasoning exhausted the output budget before an answer"
NO_ANSWER_ERROR = "response contained no useful answer output"
# Statuses that keep their own meaning (auth, rate limit, unavailable) rather than a rejection.
_NOT_REJECTIONS = frozenset({401, 403, 408, 429, 502, 503, 504})
_SERVER_MESSAGE_SCAN_CHARS = 8192
_SERVER_MESSAGE_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_NON_TEXT_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_HTML_TITLE = re.compile(r"<title[^>]*>(.*?)</title\s*>", re.IGNORECASE | re.DOTALL)
# Masked or labelled keys that gateways echo (LiteLLM "API Key = sk-...wxyz, Key Hash (Token)=<hex>").
# A value of 8+ characters: "Invalid api key: please check" and "Token: expired" stay readable.
_LABELLED_KEY = re.compile(r"(?i)(?:api[-_ ]?key|key[-_ ]?hash|token)(?:\s*\(token\))?\s*[=:]\s*[^\s,;]{8,}")
_LABELLED_AUTH = re.compile(r"(?i)\b(?:proxy-)?authorization\s*[:=]\s*\w+\s+[^\s,;]+")
_LABELLED_COOKIE = re.compile(r"(?i)\b(?:set-)?cookie\s*[:=]\s*[^;\s=]+=.*")
_EMBEDDED_JSON = re.compile(r'[\[{]\s*["\[{]')
_SSE_LINE = re.compile(r"^(?:(?:data|event|id|retry)[^\S\r\n]*)?:", re.MULTILINE)
_PERCENT_ESCAPE = re.compile(r"%[0-9a-fA-F]{2}")


@dataclass(frozen=True)
class RequestLifecycleEvent:
    """Transport observation; terminal scoring and run limits belong to the runner."""

    kind: Literal["started", "answer", "attribution", "terminal"]
    request_id: str
    target: str
    monotonic_seconds: float
    stream: bool
    backend_id: str | None = None
    server_request_id: str | None = None
    status: str | None = None
    valid: bool | None = None
    error: str | None = None
    finish_reason: str | None = None
    stream_terminated: bool | None = None
    termination_reason: str | None = None


def no_response_failure(record: RequestRecord, *, include_timeouts=True) -> bool:
    """Headers do not prove the engine responded; body activity does."""
    if record.response_body_bytes or record.chunks or record.output or record.reasoning:
        return False
    if record.status == "timeout":
        return include_timeouts and not (record.error_code == rc.TRANSPORT_TIMEOUT
                                         and record.exception_class == "PoolTimeout")
    network_errors = (httpx.NetworkError, httpx.ConnectError, httpx.ReadError, httpx.WriteError,
                      httpx.CloseError, httpx.ConnectTimeout, httpx.RemoteProtocolError,
                      OSError, ConnectionError, ConnectionResetError, ConnectionRefusedError,
                      BrokenPipeError)
    return (record.status == "failed" and record.error_code == rc.REQUEST_FAILED
            and record.exception_class in {kind.__name__ for kind in network_errors})


class _ProtocolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class _IntentionalCancellation(Exception):
    pass


def completion_url(url: str) -> str:
    """Accept a server origin, API base, or complete chat-completions endpoint."""
    parsed = urlsplit(url)
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = (path or "/v1") + "/chat/completions"
    return parsed._replace(path=path).geturl()


def models_url(url: str) -> str:
    """Use the inference API base and preserve its query when listing models."""
    parsed = urlsplit(completion_url(url))
    path = parsed.path.removesuffix("/chat/completions") + "/models"
    return parsed._replace(path=path).geturl()


def _headers(target: Target) -> dict[str, str]:
    key, custom = inference_header_bindings(target.api_key_env, target.headers_env)
    headers = {"Accept": "application/json, text/event-stream"}
    if target._api_key is not None:
        headers["Authorization"] = f"Bearer {target._api_key.get_secret_value()}"
    elif key:
        value = os.environ.get(key)
        if not value:
            error = ValueError(f"API key environment variable {key} is not set")
            error.code = rc.API_KEY_ENV_NOT_SET
            raise error
        headers["Authorization"] = f"Bearer {value}"
    for header, name in custom.items():
        value = os.environ.get(name)
        if not value:
            error = ValueError(f"Missing header environment variable: {name}")
            error.code = rc.HEADER_ENV_NOT_SET
            raise error
        headers[header] = value
    return headers


def _credential_values(target: Target, headers: httpx.Headers) -> list[str]:
    """Find credential values on the sent request, including HTTPX-added cookies."""
    values = set()
    for name in {"authorization", "proxy-authorization", *target.headers_env}:
        for value in headers.get_list(name):
            values.add(value.strip())
            parts = value.split(None, 1)
            if len(parts) == 2:
                scheme, token = parts
                values.add(token)
                if name.lower() in {"authorization", "proxy-authorization"} and scheme.lower() == "basic":
                    try:
                        decoded = base64.b64decode(token, validate=True).decode("utf-8")
                    except ValueError:
                        continue
                    username, _, password = decoded.partition(":")
                    values.update((decoded, username, password))
    for cookie in headers.get_list("cookie"):
        values.add(cookie)
        for entry in cookie.split(";"):
            name, separator, value = entry.strip().partition("=")
            if separator and name:
                values.update((entry.strip(), value.strip().strip('"')))
    values.discard("")
    return list(values | {quote(value, safe="") for value in values})


def _json_error_message(value: Any) -> str | None:
    """Only documented message fields; never request echoes such as FastAPI ``input``/``ctx``/``loc``."""
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        value = value[0]  # Gemini wraps its error object in a list
    if isinstance(value, str):
        return value
    if not isinstance(value, dict):
        return None
    error, detail, message = value.get("error"), value.get("detail"), value.get("message")
    candidates = [error.get("message") if isinstance(error, dict) else None,
                  # NestJS/Spring: "error" is the status phrase, "message" the reason.
                  message if isinstance(error, str) else None, error, detail,
                  "; ".join(item["msg"] for item in detail if isinstance(item, dict) and isinstance(item.get("msg"), str))
                  if isinstance(detail, list) else None, message]
    return next((item for item in candidates if isinstance(item, str) and item.strip()), None)


def _json_message(text: str) -> str | None:
    try:
        return _json_error_message(json.loads(text))
    except (ValueError, RecursionError):
        return None


def _sse_error_message(text: str) -> str | None:
    data = []
    with io.StringIO(text, newline=None) as lines:
        for line in lines:
            line = line.removesuffix("\n")
            if not line and data:
                break
            field, _, value = line.partition(":")
            if field == "data":
                data.append(value.removeprefix(" "))
    return _json_message("\n".join(data)) if data else None


def _single_line(message: str) -> str:
    if not message.isascii():
        message = _SURROGATE.sub("\ufffd", message)
        message = "".join(char for char in message if unicodedata.category(char) != "Cf")
    return " ".join(_SERVER_MESSAGE_CONTROL.sub(" ", message).split(None, _SERVER_MESSAGE_SCAN_CHARS))


def _canonical_percent_escapes(text: str) -> str:
    return _PERCENT_ESCAPE.sub(lambda match: match[0].upper(), text)


def _redact_credential_echoes(message: str, secrets: Iterable[str]) -> str | None:
    values = {_canonical_percent_escapes(_single_line(secret)) for secret in secrets}
    values.discard("")
    longest = max(map(len, values), default=0)
    if longest > _SERVER_MESSAGE_SCAN_CHARS:
        return None
    # Keep lookahead for any credential that starts before the scan limit.
    # Never cut one in half and then try to match its original value.
    scan = _SERVER_MESSAGE_SCAN_CHARS
    canonical = _canonical_percent_escapes(message[:scan + longest])
    spans = []
    for value in values:
        start = canonical.find(value)
        while 0 <= start < scan:
            spans.append((start, start + len(value)))
            start = canonical.find(value, start + 1)
    parts = []
    end = 0
    for start, stop in sorted(spans):
        if start >= end:
            parts.extend((message[end:start], REDACTED))
        end = max(end, stop)
    parts.append(message[end:scan])
    return "".join(parts)


def server_error_message(body: bytes, content_type: str | None, *, secrets: Iterable[str] = (),
                         images: ImageData | None = None) -> str | None:
    """A one-line excerpt of a non-2xx response's own error message, or None.

    Credentials and data quoted from these images are redacted."""
    media_type = (content_type or "").partition(";")[0].strip().lower()
    is_json = media_type == "application/json" or media_type.endswith("+json")
    if not is_json and media_type not in {"", "text/plain", "text/html", "text/event-stream"}:
        return None
    try:
        text = body.decode("utf-8-sig").strip(" \t\r\n")
    except UnicodeDecodeError:
        return None
    if media_type == "text/event-stream" or _SSE_LINE.search(text):
        message = _sse_error_message(text)
    elif is_json or text[:1] in {"{", "[", '"'}:
        # A JSON-looking body is never shown as plain text, even when it does not parse.
        message = _json_message(text)
    elif media_type == "text/html" or (media_type in {"", "text/plain"} and text.startswith("<")):
        title = _HTML_TITLE.search(text, 0, _SERVER_MESSAGE_SCAN_CHARS)
        message = html.unescape(title[1]) if title else None
    elif (media_type in {"", "text/plain"} and not _NON_TEXT_CONTROL.search(text)
          and not _EMBEDDED_JSON.search(text)):
        message = text
    else:
        return None
    if message is None:
        return None
    message = _redact_credential_echoes(_single_line(message), secrets)
    if message is None:
        return None
    message = _LABELLED_AUTH.sub(REDACTED, message)
    message = _LABELLED_COOKIE.sub(REDACTED, message)
    message = sanitize(_LABELLED_KEY.sub(REDACTED, message))
    # After every credential step: a credential must be matched whole.
    message = without_quoted_images(message, images)
    if len(message) > MAX_SERVER_MESSAGE_CHARS:
        cut = MAX_SERVER_MESSAGE_CHARS - 1
        # Never leave a partial marker that reads like server text.
        cut = next((match.start() for match in re.finditer(f"{re.escape(REDACTED)}|{IMAGE_DATA_OMITTED.pattern}", message)
                    if match.start() < cut < match.end()), cut)
        message = message[:cut].rstrip() + "…"
    return message or None


async def _limited_body(response: httpx.Response, *, on_read=None, on_body=None) -> bytes:
    body = bytearray()
    async with aclosing(response.aiter_bytes()) as chunks:
        async for chunk in chunks:
            if chunk and on_body is not None:
                on_body(len(chunk))
            if on_read is not None:
                on_read(clock.perf_counter())
            if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
                raise _ProtocolError(rc.RESPONSE_TOO_LARGE, "response exceeded the 4 MiB safety limit")
            body.extend(chunk)
    return bytes(body)


async def _sse_events(
    response: httpx.Response, *, on_read=None, mark_read_end=False,
) -> AsyncIterator[tuple[str | None, str, float]]:
    """Decode SSE events and optionally mark the end of each transport read."""
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    buffer = ""
    data: list[str] = []
    event_type = "message"
    consumed = 0
    skip_lf = False

    async def chunks_with_eof() -> AsyncIterator[tuple[bytes, bool]]:
        async with aclosing(response.aiter_bytes()) as chunks:
            async for chunk in chunks:
                if chunk and on_read is not None:
                    on_read(len(chunk))
                yield chunk, False
        yield b"", True

    async with aclosing(chunks_with_eof()) as chunks:
        async for chunk, final in chunks:
            observed_at = clock.perf_counter()
            consumed += len(chunk)
            if consumed > _MAX_RESPONSE_BYTES:
                raise _ProtocolError(rc.RESPONSE_TOO_LARGE, "response exceeded the 4 MiB safety limit")
            decoded = decoder.decode(chunk, final=final)
            if skip_lf and decoded:
                decoded = decoded.removeprefix("\n")
                skip_lf = False
            buffer += decoded
            while (match := re.search(r"[\r\n]", buffer)) is not None:
                end = match.start()
                # A CR already ends the line. Skip an optional LF in the next read.
                skip_lf = buffer[end] == "\r" and end == len(buffer) - 1
                width = 2 if buffer[end:end + 2] == "\r\n" else 1
                line, buffer = buffer[:end], buffer[end + width:]
                if not line:
                    if data:
                        yield event_type, "\n".join(data), observed_at
                    data, event_type = [], "message"
                elif not line.startswith(":"):
                    field, _, value = line.partition(":")
                    value = value[1:] if value.startswith(" ") else value
                    if field == "data":
                        data.append(value)
                    elif field == "event":
                        event_type = value
            if mark_read_end and not final:
                yield None, "", observed_at
    # Some compatible endpoints omit only the terminal sentinel's blank line.
    # Never dispatch arbitrary partial JSON at EOF.
    if event_type == "message" and ((not buffer and data == ["[DONE]"])
            or (not data and buffer in {"data: [DONE]", "data:[DONE]"})):
        yield "message", "[DONE]", observed_at
    elif buffer or data:
        raise _ProtocolError(rc.MALFORMED_STREAM, "unterminated SSE event at end of response")


def _object(payload: str | bytes, *, strict_gateway_json: bool = False) -> dict[str, Any]:
    if strict_gateway_json:
        from .gateway_json import parse_gateway_json

        value = parse_gateway_json(payload)
        if value is None:
            raise _ProtocolError(rc.INVALID_JSON, "malformed JSON in response")
    else:
        try:
            value = json.loads(payload)
        except (ValueError, RecursionError) as exc:
            raise _ProtocolError(rc.INVALID_JSON, "malformed JSON in response") from exc
    if not isinstance(value, dict):
        raise _ProtocolError(rc.INVALID_JSON, "response must contain a JSON object")
    if value.get("error") is not None:
        # Arbitrary endpoint messages can include prompt content or credentials.
        raise _ProtocolError(rc.ENDPOINT_ERROR_REPORTED, "endpoint returned an API error in the response body")
    return value


@asynccontextmanager
async def json_probe_client(headers: dict[str, str]) -> AsyncIterator[HTTPClientPool]:
    """Keep one credential-scoped connection for a sequence of bounded JSON probes."""
    from .identities import IdentityCookieJar, identity_scope

    def factory():
        return outbound.attach(httpx.AsyncClient(
            headers=headers, cookies=IdentityCookieJar(), follow_redirects=False, timeout=None,
        ))

    task = asyncio.current_task()
    cancellations = task.cancelling()
    try:
        with identity_scope(True):
            async with aclosing(HTTPClientPool(factory, max_connections=1)) as client:
                yield client
    except Exception as exc:
        # A failing stream close can replace CancelledError. Preserve caller cancellation
        # across targets. Each request deadline has already withdrawn its own cancellation.
        if task.cancelling() > cancellations:
            raise asyncio.CancelledError from exc
        raise


async def post_bounded_json(client: HTTPClientPool, url: str, payload: dict, timeout: float) -> dict:
    """Read one non-streaming JSON response within a single deadline and byte budget."""
    async with asyncio.timeout(timeout):
        async with client.stream("POST", url, json=payload,
                                 headers={"Accept": "application/json", "Accept-Encoding": "identity"}) as response:
            if response.status_code != 200:
                raise _ProtocolError(rc.HTTP_ERROR_STATUS, f"HTTP {response.status_code}")
            # Avoid inflating a compressed body before the byte limit can be checked.
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                raise _ProtocolError(rc.UNEXPECTED_CONTENT_ENCODING, "Compressed JSON responses are unsupported")
            return _object(await _limited_body(response), strict_gateway_json=True)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise _ProtocolError(rc.INVALID_TEXT, "response content must be text")
    if not value.isascii() and _SURROGATE.search(value):
        raise _ProtocolError(rc.INVALID_TEXT, "response text contains invalid Unicode")
    return value


def _has_post_finish_delta_payload(delta: dict[str, Any]) -> bool:
    """Qualify marked usage only when later choice deltas carry no new output."""
    metadata = {"audio": {"id", "expires_at"}, "function_call": set(),
                "provider_specific_fields": {"annotations", "citations"}}
    empty = (None, "", [], {})
    for field, value in delta.items():
        if field in {"annotations", "citations"} or (field == "role" and value == "assistant"):
            continue
        if field in metadata and isinstance(value, dict):
            if any(name not in metadata[field] and part not in empty for name, part in value.items()):
                return True
        elif value not in empty:
            return True
    return False


def _token_count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _gateway_token_count(value: Any) -> int | None:
    count = _token_count(value)
    if count is not None and count > MAX_GATEWAY_USAGE_TOKENS:
        raise _ProtocolError(rc.INVALID_GATEWAY_USAGE, "token usage exceeded the gateway evidence limit")
    return count


def _gateway_usage_total(usage: dict[str, Any]) -> int | None:
    if "total_tokens" not in usage:
        return None
    total = _gateway_token_count(usage["total_tokens"])
    if total is None:
        raise _ProtocolError(rc.INVALID_GATEWAY_USAGE, "invalid total usage in gateway response")
    return total


def _check_gateway_usage_total(prompt: int | None, completion: int | None, total: int | None) -> None:
    if total is not None and prompt is not None and completion is not None and total != prompt + completion:
        raise _ProtocolError(rc.INVALID_GATEWAY_USAGE, "inconsistent total usage in gateway response")


def _rejected_evidence_field(body: bytes) -> str | None:
    """Retain a known field name only, never arbitrary endpoint error content."""
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    error = data.get("error")
    allowed = {"logprobs", "top_logprobs", "stream_options"}
    if isinstance(error, dict) and isinstance(error.get("param"), str) and error["param"] in allowed:
        return error["param"]
    for item in data.get("detail", []) if isinstance(data.get("detail"), list) else []:
        if isinstance(item, dict) and item.get("type") == "extra_forbidden":
            for field in item.get("loc", []) if isinstance(item.get("loc"), list) else []:
                if isinstance(field, str) and field in allowed:
                    return field
    message = error.get("message") if isinstance(error, dict) else error
    if isinstance(message, str) and any(word in message.lower() for word in ("not support", "unsupported", "unknown field")):
        named = [field for field in sorted(allowed) if re.search(r"\b" + field + r"\b", message)]
        # Text naming both options does not say which one was refused.
        if named and ("stream_options" not in named or len(named) == 1):
            return named[0]
    return None


def _rejected_request_option(body: bytes, keys: Iterable[str]) -> tuple[str | None, bool]:
    """Retain a configured key or an other-field flag only from structured fields."""
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None, False
    if not isinstance(data, dict):
        return None, False
    error = data.get("error")
    detail = data.get("detail")
    keys = set(keys)
    if isinstance(error, dict) and isinstance(error.get("param"), str) and error["param"]:
        return (error["param"], False) if error["param"] in keys else (None, True)
    if isinstance(detail, list) and any(
            isinstance(item, dict) and isinstance(item.get("loc"), list) for item in detail):
        matches = {key for key in keys if any(
            isinstance(item, dict) and isinstance(item.get("loc"), list) and key in item["loc"]
            for item in detail)}
        return (next(iter(matches)) if len(matches) == 1 else None), not matches
    return None, False


def _answer_spans(
    output: str, *, stream_stack: list[str] | None = None,
) -> tuple[list[tuple[int, int]] | None, bool]:
    """Locate answer text and report whether an orphan close revoked earlier spans."""
    cursor, spans, answer_reset = 0, [], False
    stack = [] if stream_stack is None else stream_stack
    for tag in _REASONING_TAG.finditer(output):
        name = tag[2].lower()
        if not tag[1]:
            if not stack:
                spans.append((cursor, tag.start()))
            stack.append(name)
        elif stack:
            if stack[-1] == name:
                stack.pop()
                if not stack:
                    cursor = tag.end()
        else:
            spans, cursor, answer_reset = [], tag.end(), True
    if stack:
        return (None if stream_stack is None else spans), answer_reset
    return [*spans, (cursor, len(output))], answer_reset


def _reasoning_spans(spans: list[tuple[int, int]] | None, length: int) -> list[tuple[int, int]]:
    start, result = 0, []
    for a, b in spans or ():
        result.append((start, a))
        start = b
    return [*result, (start, length)]


def _mask_reasoning_tags(text: str) -> str:
    return _REASONING_TAG.sub(lambda tag: " " * len(tag[0]), text)


# Request settings that ask for no reasoning: path, value, and whether the setting is recognized.
# OpenAI, vLLM, SGLang, Ollama and llama.cpp document the first for chat completions; vLLM, SGLang
# and llama.cpp document the second. The others depend on the server or chat template.
_REASONING_OFF_SETTINGS: tuple[tuple[tuple[str, ...], str | bool, bool], ...] = (
    (("reasoning_effort",), "none", True),
    (("chat_template_kwargs", "enable_thinking"), False, True),
    (("chat_template_kwargs", "thinking"), False, False),
    (("chat_template_kwargs", "reasoning_effort"), "none", False),
    (("reasoning_effort",), "off", False),
    (("enable_thinking",), False, False),
    (("think",), False, False),
    (("thinking", "type"), "disabled", False),
    (("reasoning", "effort"), "none", False),
    (("reasoning", "reasoning_effort"), "none", False),
    (("reasoning", "enabled"), False, False),
    (("reasoning", "enable"), False, False),
)


def _reasoning_settings(options: dict[str, Any]) -> dict[tuple[str, ...], Any]:
    """Every setting sent whose name mentions reasoning or thinking, by its path in the request."""
    template = options.get("chat_template_kwargs")
    sent = {(name,): value for name, value in options.items()}
    if isinstance(template, dict):
        sent |= {("chat_template_kwargs", str(name)): value for name, value in template.items()}
    settings: dict[tuple[str, ...], Any] = {}
    for path, value in sent.items():
        if "reason" in path[-1] or "think" in path[-1]:
            # Empty objects and null members count: Ollama lets any reasoning object replace reasoning_effort.
            settings |= {(*path, name): part for name, part in value.items()} if value and isinstance(value, dict) else {path: value}
    return settings


def _reasoning_off_setting(options: dict[str, Any]) -> tuple[str, bool] | None:
    """The setting that asks for no reasoning and whether it is recognized, or None without one."""
    settings = _reasoning_settings(options)
    off = [(path, value, recognized) for path, value, recognized in _REASONING_OFF_SETTINGS
           if type(settings.get(path)) is type(value) and settings[path] == value]
    if not off:
        return None
    path, value, recognized = off[0]
    # Any other reasoning setting may ask for reasoning, and servers disagree on which one wins.
    # A list of those settings would miss some and turn them into false mismatches.
    return f"{'.'.join(path)}: {json.dumps(value)}", recognized and len(off) == len(settings)


def _readable_texts(value: Any) -> list[str]:
    """The text in a reply field: a string, or a list of typed parts such as OpenRouter's reasoning_details."""
    if isinstance(value, str):
        return [value]
    parts = value if isinstance(value, list) else []
    return [text for part in parts if isinstance(part, dict)
            for text in (part.get("text"), part.get("summary")) if isinstance(text, str)]


# Where servers return reasoning apart from the answer.
REASONING_FIELDS = ("reasoning_content", "reasoning", "reasoning_details")


def _counts_reasoning(data: dict[str, Any]) -> bool:
    """Whether a reply event reports reasoning tokens. SGLang gives the count directly under usage."""
    usage = data.get("usage")
    return isinstance(usage, dict) and any(
        isinstance(counts, dict) and bool(_token_count(counts.get("reasoning_tokens")))
        for counts in (usage, usage.get("completion_tokens_details")))


class _ReasoningOffCheck:
    """Compare a request for no reasoning with the reasoning the raw reply shows.

    It reads each reply event before validation, so a rejected reply keeps its evidence.
    """

    _ANSWER_FIELDS = ("content", "refusal")

    def __init__(self, setting: str, recognized: bool):
        self.setting, self.recognized = setting, recognized
        # Whole texts by choice and field: a tag can span events, and one field can be blank
        # while another has text.
        self.texts: defaultdict[tuple[int, str], list[str]] = defaultdict(list)
        self.tokens_reported = False

    def observe(self, data: dict[str, Any], *, streaming: bool) -> None:
        self.tokens_reported |= _counts_reasoning(data)  # Any count in any event is a report.
        choices = data.get("choices")
        for position, choice in enumerate(choices if isinstance(choices, list) else []):
            message = choice.get("delta" if streaming else "message") if isinstance(choice, dict) else None
            if isinstance(message, dict):
                for field in (*REASONING_FIELDS, *self._ANSWER_FIELDS):
                    self.texts[position, field].extend(_readable_texts(message.get(field)))

    def result(self, *, valid: bool) -> ReasoningOff:
        found: set[str] = set()
        for (_, field), parts in self.texts.items():
            text = "".join(parts)
            readable = _mask_reasoning_tags(text)
            if field in REASONING_FIELDS:
                if readable.strip():
                    found.add("field")
                continue
            # Text before an unclosed tag is not reasoning, although it is not a final answer either.
            spans, _ = _answer_spans(text, stream_stack=[])
            if any(readable[a:b].strip() for a, b in _reasoning_spans(spans, len(text))):
                found.add("inline")
        evidence: list[Literal["field", "inline"]] = [place for place in ("field", "inline") if place in found]
        result: ReasoningOffResult
        if not self.recognized:
            result = "unverified_setting"
        elif evidence:
            result = "mismatch"
        elif self.tokens_reported:
            result = "unverified_usage"
        elif not valid:
            result = "unverified_reply"
        else:
            result = "not_observed"
        return ReasoningOff(setting=self.setting, result=result, evidence=evidence)


class _StreamGeneration:
    """Classify complete text while retaining a possible split inline delimiter."""

    def __init__(self):
        self.pending: list[tuple[str, float, int, bool, bool]] = []
        self.stack: list[str] = []
        self.start_read(0)

    def start_read(self, read_id: int) -> None:
        self.read_id = read_id
        self.read_chunks = 0

    def receive(self, at: float, answer: str = "", reasoning: str = "", *,
                final: bool = False) -> tuple[int, int, float | None, bool]:
        """Return chunk counts, first generated-content receipt, and answer revocation."""
        counted = bool(reasoning.strip())
        if not self.pending and "<" not in answer:
            useful = bool(answer.strip())
            chunks = int(counted or useful)
            self.read_chunks += chunks
            return (chunks, int(useful and not self.stack),
                    at if answer or reasoning else None, False)

        parts = [*self.pending, (answer, at, self.read_id, counted, False)]
        text = "".join(part[0] for part in parts)
        end = len(text)
        if not final:
            start = text.rfind("<", max(0, end - _MAX_REASONING_TAG_PREFIX))
            if start >= 0 and _REASONING_TAG_PREFIX.fullmatch(text[start:]):
                end = start
        confirmed = text[:end]
        # Preserve offsets so a split literal contributes at most once per SSE delta.
        generated = _mask_reasoning_tags(confirmed)
        # Whitespace qualifies for TTFT. Skip only complete leading delimiters.
        token_offset = 0
        while match := _REASONING_TAG.match(confirmed, token_offset):
            token_offset = match.end()
        token_at = at if reasoning else None
        visible, cursor = [], 0
        spans, answer_reset = _answer_spans(confirmed, stream_stack=self.stack)
        for start, stop in spans:
            visible.extend((" " * (start - cursor), confirmed[start:stop]))
            cursor = stop
        answer_text = "".join(visible)

        count, answers, offset = int(counted), 0, 0
        self.read_chunks += count
        self.pending = []
        for part, received_at, read_id, already_counted, already_answered in parts:
            next_offset = offset + len(part)
            if offset <= token_offset < min(next_offset, end):
                token_at = received_at
            if not already_counted and generated[offset:next_offset].strip():
                count += 1
                # A literal may only become distinguishable from a tag in a later read.
                if read_id == self.read_id:
                    self.read_chunks += 1
                already_counted = True
            if answer_reset:
                already_answered = False
            if not already_answered and answer_text[offset:next_offset].strip():
                answers += 1
                already_answered = True
            if next_offset > max(end, offset):
                self.pending.append((part[max(0, end - offset):], received_at, read_id, already_counted, already_answered))
            offset = next_offset
        return count, answers, token_at, answer_reset


def _retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    # HTTP specifies whole seconds. Some gateways also send fractional seconds.
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
        seconds = float(value)
        return seconds if math.isfinite(seconds) else None
    try:
        date = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    # RFC 850 and asctime date formats are accepted for legacy servers.
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())


class LLMClient:
    _supports_rate_limit_control = True
    reports_response_activity = True
    _supports_dispatch_guard = True
    _supports_sent_observer = True

    def __init__(self, target: Target, config: RunConfig, *, max_connections: int | None = None,
                 _tls_context: ssl.SSLContext | None = None):
        self.target = target
        self.config = config
        if max_connections is None:
            from .models import required_concurrency
            required = required_concurrency(config)
            pool = min(required["peak"], config.concurrency) if config.concurrency is not None else required["peak"]
            max_connections = min(required["per_target_peak"], pool)
        self.max_connections = max_connections
        self.logprob_budget = LogprobBudget()
        # Of every image the run sends, to remove from server errors.
        self.images: ImageData | None = None
        self._client: httpx.AsyncClient | HTTPClientPool | None = None
        self._tls_context = _tls_context
        self._stream_drains: set[asyncio.Task[None]] = set()
        self.on_response = None
        self.on_sent: Callable[[], None] | None = None
        # Usage feeds more metrics than token boundaries, so it is tried alone first.
        # Options set in request_options go on every request, so no probe can leave them out.
        explicit = {"logprobs"} if config.request_options.get("logprobs") else set()
        configured = config.request_options.get("stream_options")
        # Continuous usage implies include_usage unless the caller disables it.
        if (isinstance(configured, dict)
                and configured.get("include_usage", configured.get("continuous_usage_stats")) is True):
            explicit.add("stream_options")
        self._evidence_candidates = []
        for fields in ({"logprobs", "stream_options"}, {"stream_options"}, {"logprobs"}):
            if fields | explicit not in self._evidence_candidates:
                self._evidence_candidates.append(fields | explicit)
        self._evidence_probe_attempts = 0
        self._evidence_probe_finished = False
        self.token_evidence = {"status": states.TOKEN_EVIDENCE_NOT_PROBED,
                               "logprobs": states.TOKEN_EVIDENCE_UNVERIFIED,
                               "usage": states.TOKEN_EVIDENCE_UNVERIFIED}

    def token_evidence_probe(self) -> RequestSpec | None:
        """Return bounded setup traffic; callers account for it outside timed workloads.

        Only a refused probe (HTTP 400 or 422) permits another, with a different option set.
        Measured requests are never retried or used to discover compatibility.
        """
        if (self._evidence_probe_finished or self._evidence_probe_attempts >= MAX_TOKEN_EVIDENCE_PROBE_ATTEMPTS
                or not self.config.stream):
            return None
        fields = self._evidence_candidates[0]
        options = {}
        if "logprobs" in fields and not self.config.request_options.get("logprobs"):
            options.update(logprobs=True, top_logprobs=0)
        if "stream_options" in fields:
            options["stream_options"] = {"include_usage": True}
        # A single token can be a hidden reasoning delimiter. Give the bounded
        # probe room to observe visible output, without waiting for a full answer.
        return RequestSpec(fixture_id="performance-evidence", scenario=states.SETUP_PROBE_PERFORMANCE_EVIDENCE,
            check_ids=[], messages=probe_messages("performance-evidence"), max_tokens=16,
            request_timeout_seconds=self.config.request_timeout_seconds, options=options,
            workload={"performance_evidence_probe": True, "role": "setup", "phase": "preparation",
                      "evidence_fields": sorted(fields)})

    def observe_token_evidence_probe(self, record: RequestRecord) -> dict:
        previous = self.token_evidence["status"]
        tried = self._evidence_candidates.pop(0)
        if record.http_status in {400, 422}:
            rejected = record.workload.get("rejected_evidence_field")
            field = "logprobs" if rejected == "top_logprobs" else rejected
            if field in tried:
                self._evidence_candidates = [fields for fields in self._evidence_candidates if field not in fields]
                self.token_evidence["logprobs" if field == "logprobs" else "usage"] = states.TOKEN_EVIDENCE_REJECTED
                reason = f"Endpoint rejected {rejected} (HTTP {record.http_status})."
            else:
                reason = f"Endpoint refused a probe with {' and '.join(sorted(tried))} (HTTP {record.http_status})."
            if previous == states.TOKEN_EVIDENCE_PROBING:
                reason = f"{self.token_evidence['reason']} {reason}"
            self.token_evidence.update(status=states.TOKEN_EVIDENCE_PROBING, reason=reason)
            self._evidence_probe_finished = not self._evidence_candidates
        else:
            self._evidence_probe_finished = True
            # The probe judges the options, so a finished response without visible output still counts.
            completed = (record.http_status == 200 and record.stream_terminated
                         and (record.status == "completed" or record.error_code == rc.NO_ANSWER_OUTPUT))
            if completed:
                # An option is left out only after a refusal, so completing without it pins the refusal on it.
                for key, field in (("logprobs", "logprobs"), ("usage", "stream_options")):
                    if field not in tried:
                        self.token_evidence[key] = states.TOKEN_EVIDENCE_REJECTED
            returned_tokens = any(event.get("token_count") is not None for event in record.output_events)
            returned_usage = record.input_tokens is not None and record.completion_tokens is not None
            for key, available in (("logprobs", returned_tokens), ("usage", returned_usage)):
                if self.token_evidence[key] != states.TOKEN_EVIDENCE_REJECTED:
                    self.token_evidence[key] = (states.TOKEN_EVIDENCE_UNVERIFIED if not completed else
                        states.TOKEN_EVIDENCE_SUPPORTED if available else states.TOKEN_EVIDENCE_NOT_RETURNED)
            if (completed and self.token_evidence["usage"] != states.TOKEN_EVIDENCE_REJECTED
                    and (record.input_tokens is not None) != (record.completion_tokens is not None)):
                self.token_evidence["usage"] = states.TOKEN_EVIDENCE_PARTIAL
            if completed:
                notes = []
                if self.token_evidence["logprobs"] == states.TOKEN_EVIDENCE_REJECTED:
                    notes.append("Endpoint rejected the logprobs options.")
                elif not returned_tokens:
                    notes.append("The stream did not provide token boundaries (logprobs.content).")
                missing_usage_fields = []
                if self.token_evidence["usage"] == states.TOKEN_EVIDENCE_REJECTED:
                    notes.append("Endpoint rejected stream_options for requesting usage counts.")
                else:
                    missing_usage_fields = [field for field, count in (
                        ("usage.prompt_tokens", record.input_tokens),
                        ("usage.completion_tokens", record.completion_tokens),
                    ) if count is None]
                    if missing_usage_fields:
                        notes.append(f"The stream did not provide usable {' and '.join(missing_usage_fields)}.")
                self.token_evidence.update(status=states.TOKEN_EVIDENCE_OBSERVED, missing_usage_fields=missing_usage_fields,
                    reason=" ".join(notes) or "Returned streamed token boundaries and both usage counts.")
            else:
                reason = f"Compatibility probe did not complete ({record.error or record.status})."
                if previous == states.TOKEN_EVIDENCE_PROBING:
                    reason = f"{self.token_evidence['reason']} {reason}"
                self.token_evidence.update(status=states.TOKEN_EVIDENCE_UNAVAILABLE,
                    reason=reason)
        self.token_evidence["probe_requests"] = self._evidence_probe_attempts
        if self._evidence_probe_finished and self.token_evidence["status"] == states.TOKEN_EVIDENCE_PROBING:
            self.token_evidence["status"] = states.TOKEN_EVIDENCE_UNAVAILABLE
        states.check_token_evidence_transition(previous, self.token_evidence["status"])
        return dict(self.token_evidence)

    def finish_token_evidence_probe(self, reason: str, *, interrupted: bool = False) -> dict:
        previous = self.token_evidence["status"]
        if (previous in {states.TOKEN_EVIDENCE_NOT_PROBED, states.TOKEN_EVIDENCE_PROBING}
                or interrupted and previous == states.TOKEN_EVIDENCE_UNAVAILABLE):
            states.check_token_evidence_transition(previous, states.TOKEN_EVIDENCE_UNAVAILABLE)
            original = self.token_evidence.get("reason")
            self.token_evidence.update(status=states.TOKEN_EVIDENCE_UNAVAILABLE,
                                       reason=f"{original} {reason}" if original else reason)
        self.token_evidence["probe_requests"] = self._evidence_probe_attempts
        self._evidence_probe_finished = True
        return dict(self.token_evidence)

    def _request_headers(self) -> dict[str, str]:
        return _headers(self.target)

    @property
    def tls_context(self) -> ssl.SSLContext:
        if self._client is None or self._tls_context is None:
            raise RuntimeError("Use LLMClient as an async context manager")
        return self._tls_context

    def _create_client(self) -> HTTPClientPool:
        # HTTPX loads TLS certificates even for HTTP endpoints. Keep that
        # synchronous setup away from concurrent inference and the heartbeat.
        headers = self._request_headers()
        verify = self._tls_context
        if verify is None:
            verify = (ssl.create_default_context(cafile=self.config.ca_bundle)
                      if self.config.ca_bundle else
                      httpx.create_ssl_context(verify=True, trust_env=True))
            self._tls_context = verify
        if self.target.test_identities:
            from .identities import IdentityCookieJar
            cookies = IdentityCookieJar()
        else:
            cookies = CookieJar()

        def factory():
            return outbound.attach(httpx.AsyncClient(
                headers=headers, cookies=cookies,
                timeout=httpx.Timeout(None, connect=min(self.config.request_timeout_seconds * .9, 10)),
                verify=verify, proxy=self.config.proxy,
                trust_env=True, follow_redirects=False,
                limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
            ))

        return HTTPClientPool(factory, self.max_connections)

    async def __aenter__(self) -> LLMClient:
        setup = asyncio.create_task(asyncio.to_thread(self._create_client))
        try:
            self._client = await asyncio.shield(setup)
        except asyncio.CancelledError:
            async def close_after_setup():
                try:
                    client = await setup
                except Exception:
                    logger.exception("Request client cleanup failed")
                    return
                await client.aclose()

            try:
                await _finish_cleanup(asyncio.create_task(close_after_setup()))
            finally:
                raise
        return self

    async def __aexit__(self, *_: Any) -> None:
        try:
            if self._stream_drains:
                async def join_drains():
                    await asyncio.gather(*self._stream_drains, return_exceptions=True)

                # A drain cancelled before its first step cannot close its response.
                await _finish_cleanup(asyncio.create_task(join_drains()))
        finally:
            if self._client is not None:
                await self._client.aclose()
                self._client = None
                self._tls_context = None

    @staticmethod
    async def _drain_stream(
        response: httpx.Response, events: AsyncIterator[tuple[str | None, str, float]],
    ) -> None:
        # [DONE] completes the measured response. Consume only the transport tail
        # in the background so HTTPX can return the connection to its pool.
        try:
            async with asyncio.timeout(_STREAM_DRAIN_SECONDS), aclosing(events):
                async for _ in events:
                    pass
        except (TimeoutError, httpx.HTTPError, OSError, _ProtocolError, UnicodeDecodeError):
            pass
        finally:
            try:
                await response.aclose()
            except (httpx.HTTPError, OSError):
                pass  # Transport cleanup cannot invalidate a completed response.

    async def ready(self, deadline: float) -> bool:
        """Poll the advertised model route without spending an inference request."""
        if self._client is None:
            raise RuntimeError("Use LLMClient as an async context manager")
        remaining = deadline - clock.monotonic()
        if remaining <= 0:
            return False
        try:
            async with asyncio.timeout(remaining):
                url = models_url(self.target.url)
                async with self._client.stream("GET", url, timeout=min(5, remaining)) as response:
                    status = response.status_code
                if status == 404:
                    origin = httpx.URL(self.target.url).copy_with(path="/health")
                    async with self._client.stream("GET", origin, timeout=min(5, remaining)) as response:
                        status = response.status_code
                return 200 <= status < 300
        except (httpx.HTTPError, OSError, TimeoutError):
            return False

    async def execute(
        self, spec: RequestSpec, *, first_output_event: asyncio.Event | None = None,
        lifecycle_observer: Callable[[RequestLifecycleEvent], None] | None = None,
        _before_send: Callable[[], None] | None = None,
        _wait_to_send: Callable[[], Awaitable[None]] | None = None,
        _on_http_status: Callable[[int, float | None], None] | None = None,
    ) -> RequestRecord:
        from .identities import identity_scope
        with identity_scope(spec.identity is not None):
            return await self._execute(spec, first_output_event=first_output_event,
                                       lifecycle_observer=lifecycle_observer, _before_send=_before_send,
                                       _wait_to_send=_wait_to_send, _on_http_status=_on_http_status)

    async def _execute(
        self, spec: RequestSpec, *, first_output_event: asyncio.Event | None = None,
        _before_send: Callable[[], None] | None = None,
        _wait_to_send: Callable[[], Awaitable[None]] | None = None,
        _on_http_status: Callable[[int, float | None], None] | None = None,
        lifecycle_observer: Callable[[RequestLifecycleEvent], None] | None = None,
    ) -> RequestRecord:
        if self._client is None:
            raise RuntimeError("Use LLMClient as an async context manager")
        preparation_start = clock.perf_counter()
        stream = spec.stream if spec.workload.get("logprobs") else self.config.stream and spec.stream
        budget = spec.max_tokens if spec.max_tokens is not None else self.config.max_output_tokens
        record = RequestRecord(
            identity=spec.identity,
            id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
            scenario=spec.scenario, check_ids=spec.check_ids,
            started_at=datetime.now(timezone.utc).isoformat(), status="failed", sent=False,
            input_chars=spec.input_chars, requested_max_tokens=budget, stream=stream, answer_reads=0,
            timing_schema=1, first_token_reason=(
                "No qualifying streamed generated-content event was observed." if stream else
                "Non-streamed replies do not provide first-token arrival timing."),
        )
        selected_headers = None
        attribution = spec.identity is not None and "gateway_attribution" in spec.check_ids
        access_probe = spec.identity is not None and "gateway_access" in spec.check_ids
        policy_probe = spec.identity is not None and "gateway_policy" in spec.check_ids
        priority_probe = (policy_probe and self.config.gateway_policy is not None
                          and self.config.gateway_policy.capability == "priority_rpm")
        if spec.identity is not None:
            from .identities import identity_headers
            try:
                selected_headers = identity_headers(self.target, spec.identity)
            except ValueError:
                record.error, record.error_code, record.exception_class, record.not_dispatched = (
                    "Test identity credentials are unavailable.", rc.IDENTITY_UNAVAILABLE, None, True)
                record_client_reasons(record)
                return record
            if access_probe:
                from .gateway_access import IDENTITY_CHANGED, credential_digest, denial_kind, routing_issue

                if credential_digest(selected_headers) != spec._gateway_access_credential_digest:
                    record.error, record.error_code, record.exception_class, record.not_dispatched = (
                        IDENTITY_CHANGED, rc.IDENTITY_CHANGED, None, True)
                    record_client_reasons(record)
                    return record
            if attribution:
                from .identities import litellm_key_fingerprint

                record._gateway_key_hash = litellm_key_fingerprint(selected_headers)
                selected_headers = dict(httpx.Headers(selected_headers))
                selected_headers["x-litellm-trace-id"] = spec.workload["gateway_run"]
                selected_headers["x-litellm-session-id"] = spec.workload["gateway_run"]
                selected_headers["x-litellm-spend-logs-metadata"] = json.dumps({
                    "giraffe_run": spec.workload["gateway_run"], "giraffe_request": record.id})
        options = spec.options if access_probe else self.config.request_options | spec.options
        payload = {
            key: value for key, value in options.items()
            if key not in _RESERVED_OPTIONS and value is not None
        }
        if attribution:
            # LiteLLM can log an explicit caller session instead of the trace header.
            payload["litellm_session_id"] = spec.workload["gateway_run"]
        payload.update(model=self.target.model, messages=spec.messages, stream=stream,
                       max_tokens=budget, n=1)
        if not stream:
            payload.pop("stream_options", None)
        if spec.scorer == "tool":
            if spec.tool_expectation and spec.tool_expectation.choice:
                payload["tools"] = spec.tool_expectation.tools
                payload.pop("parallel_tool_calls", None)
                payload.update(spec.tool_expectation.choice.request_options())
            record.tool_request_options = {key: payload[key] for key in
                ("tools", "tool_choice", "parallel_tool_calls") if key in payload}
        request_option_keys = sorted(
            key for key, value in self.config.request_options.items()
            if key in payload and key not in _RESERVED_OPTIONS and value is not None
        ) if spec.scenario == "connection" and not access_probe else []
        # Continuous usage is a server-specific, explicit opt-in. It requires
        # include_usage on compatible endpoints, unless the caller disables it.
        options = payload.get("stream_options")
        if stream and isinstance(options, dict) and options.get("continuous_usage_stats") is True:
            payload["stream_options"] = {"include_usage": True, **options}
        probing = spec.workload.get("performance_evidence_probe")
        # The shared key may route to a different backend from marked identities.
        if stream and not probing and not attribution:
            if self.token_evidence["usage"] in {states.TOKEN_EVIDENCE_SUPPORTED, states.TOKEN_EVIDENCE_PARTIAL}:
                options = payload.setdefault("stream_options", {})
                if isinstance(options, dict):
                    payload["stream_options"] = {"include_usage": True, **options}
            if self._evidence_probe_attempts:
                # Explicit caller options still take precedence over automatic evidence.
                # A plain-text probe does not certify combinations with tools or
                # constrained output. Explicit workload options remain authoritative.
                compatible_shape = spec.scorer != "tool" and not payload.get("tools") and not payload.get("response_format")
                if (self.token_evidence["logprobs"] == states.TOKEN_EVIDENCE_SUPPORTED
                        and "logprobs" not in payload and compatible_shape):
                    payload["logprobs"] = True
                    payload.setdefault("top_logprobs", 0)
        record.workload = dict(spec.workload)
        requested_logprobs = payload.get("logprobs") is True
        stream_options = payload.get("stream_options")
        requested_usage = isinstance(stream_options, dict) and stream_options.get("include_usage") is True
        if stream and not probing and not attribution:
            record.requested_stream_logprobs = requested_logprobs
            record.requested_stream_usage = requested_usage
        if not probing and not attribution and self._evidence_probe_attempts:
            record.workload["token_evidence"] = dict(self.token_evidence)
            evidence = record.workload["token_evidence"]
            evidence["requested_logprobs"] = requested_logprobs
            evidence["requested_usage"] = requested_usage
            if not stream:
                evidence["logprobs"] = "non_streamed"
            if stream and not evidence["requested_logprobs"] and evidence["logprobs"] == states.TOKEN_EVIDENCE_SUPPORTED:
                evidence["logprobs"] = "disabled_by_request" if "logprobs" in payload else "shape_unverified"
                evidence["reason"] = ("Explicit request options disabled logprobs." if "logprobs" in payload else
                    "Plain-text probe does not establish logprobs compatibility with tools or structured-output options; no automatic logprobs were added.")

        def body_received(size):
            record.response_body_bytes += size
            if self.on_response is not None and spec.identity is None:
                self.on_response()
        request_options = {k: v for k, v in payload.items() if k not in {"model", "messages"}}
        record.request_hash = hashlib.sha256(json.dumps({
            "messages": spec.messages, "options": request_options,
        }, sort_keys=True).encode()).hexdigest()
        off_setting = _reasoning_off_setting(request_options)
        reasoning_off = _ReasoningOffCheck(*off_setting) if off_setting else None
        if spec.check_ids == ["prefill"]:
            from .prefill import shape_messages

            if (normalized_messages := shape_messages(spec)) is not None:
                record.workload["prefill_shape_hash"] = hashlib.sha256(json.dumps({
                    "messages": normalized_messages, "options": request_options,
                }, sort_keys=True).encode()).hexdigest()
        record.history_hash = hashlib.sha256(json.dumps(spec.messages[:-1], sort_keys=True).encode()).hexdigest()
        start = preparation_start
        tool_parts: dict[int, dict] = {}
        last_answer: float | None = None
        tool_output: float | None = None
        # Last content event's cumulative counts per read; trailers cannot backfill.
        # (output offset, read time, read ID, completion tokens, reasoning tokens).
        content_reads: list[tuple[int, float, int, int | None, int | None]] = []
        usage_consistent = True
        reasoning_seen = False
        reasoning_details: list[str] = []
        fingerprint_conflict = False
        prefill_candidate = None
        observe_prefill = spec.identity is None and spec.scenario not in states.SETUP_PROBE_SCENARIOS
        previous_completion = previous_reasoning = previous_output = None
        first_omitted_offset: int | None = None
        read_id = 0
        finish_read_id = None
        reasoning_read_ids: set[int] = set()
        content_event_spans: list[tuple[dict[str, Any], int, int]] = []
        response_sequence = -1
        generation = _StreamGeneration()
        confirmed_progress = getattr(first_output_event, "requires_confirmed_answer", False)
        pending_live_first = False
        pending_live_chunks = 0
        conversation = spec.workload.get("selection") == "conversation"
        logprob_collector = LogprobCollector(spec.workload["top_logprobs"], self.logprob_budget) if spec.workload.get("logprobs") and stream else None
        reported_tokens: list[Any] | None = [] if compares_tokens(spec) else None
        returned_ids: dict[str, list[Any]] = {}
        unread_content = separate_reasoning = False
        assistant_content_present = False
        assistant_extras: dict[str, list[str]] = {}
        answer_observed = False
        answer_tail = ""
        reasoning_stack: list[str] = []
        lifecycle_attribution = (None, None)

        def observe(kind):
            if lifecycle_observer is not None:
                terminal = kind == "terminal"
                lifecycle_observer(RequestLifecycleEvent(
                    kind=kind, request_id=record.id, target=record.target,
                    monotonic_seconds=clock.monotonic(), stream=stream,
                    backend_id=record.backend_id, server_request_id=record.server_request_id,
                    status=record.status if terminal else None,
                    valid=record.valid if terminal else None,
                    error=record.error if terminal else None,
                    finish_reason=record.finish_reason if terminal else None,
                    stream_terminated=record.stream_terminated if terminal else None,
                    termination_reason=record.termination_reason if terminal else None))

        def note_name(source, name):
            if self.target.deployment.expected_placement:
                record._named.setdefault(source, set()).add(name)

        def observe_attribution():
            nonlocal lifecycle_attribution
            current = (record.backend_id, record.server_request_id)
            if lifecycle_observer is not None and current != lifecycle_attribution:
                lifecycle_attribution = current
                observe("attribution")

        def observe_answer(text):
            nonlocal answer_observed, answer_tail
            if lifecycle_observer is None or answer_observed or not stream:
                return
            # Parse only new content, retaining at most one incomplete tag. Do
            # not rescan an ever-growing reasoning response on every token.
            text = answer_tail + text
            answer_tail = ""
            last_open = text.rfind("<")
            if last_open >= 0 and any(tag.startswith(text[last_open:].lower()) for tag in (
                "<think>", "</think>", "<thinking>", "</thinking>",
                "<reasoning>", "</reasoning>")):
                answer_tail, text = text[last_open:], text[:last_open]
            cursor = 0
            useful = False
            for tag in _REASONING_TAG.finditer(text):
                if not reasoning_stack and text[cursor:tag.start()].strip():
                    useful = True
                name = tag[2].lower()
                if not tag[1]:
                    reasoning_stack.append(name)
                elif reasoning_stack and reasoning_stack[-1] == name:
                    reasoning_stack.pop()
                elif not reasoning_stack:
                    useful = False  # Closing prompt-opened reasoning.
                cursor = tag.end()
            if not reasoning_stack and text[cursor:].strip():
                useful = True
            if useful and not reasoning_stack:
                answer_observed = True
                observe("answer")

        def settle_finish_read():
            # The read that carried finish_reason is complete: record how many generation chunks it held.
            if finish_read_id == read_id and record.final_read_generation_chunks is None:
                record.final_read_generation_chunks = generation.read_chunks

        def stream_body_received(size):
            nonlocal read_id
            if not record.stream_terminated:
                settle_finish_read()
                read_id += 1
                generation.start_read(read_id)
                body_received(size)

        def first_token(at: float, *, notify=True):
            at_ms = (at - start) * 1000
            previous = record.first_token_ms
            if previous is None or at_ms < previous:
                record.first_token_ms = at_ms
                record.first_token_reason = None
            if previous is None and notify and hasattr(first_output_event, "on_first_token"):
                first_output_event.on_first_token()

        def notify_answer_chunks(chunks: int):
            if hasattr(first_output_event, "on_answer_chunk"):
                for _ in range(chunks):
                    first_output_event.on_answer_chunk()

        def observe_generation(at: float, answer: str = "", reasoning: str = "", *, final=False):
            nonlocal pending_live_first, pending_live_chunks
            chunks, answers, token_at, answer_reset = generation.receive(at, answer, reasoning, final=final)
            if token_at is not None:
                first_token(token_at, notify=not final)
            record.generation_chunks += chunks
            if answer_reset:
                record.answer_chunks = 0
                if confirmed_progress:
                    # An orphan close makes earlier apparent answers reasoning,
                    # including any queued in the current read.
                    pending_live_first = tool_output is not None
                    pending_live_chunks = 0
                    first_output_event.on_answer_reset()
            if confirmed_progress and answers and not final:
                pending_live_first |= record.answer_chunks == 0 and tool_output is None
                pending_live_chunks += answers
            record.answer_chunks += answers

        def finish_progress(at: float):
            observe_generation(at, final=True)
            if hasattr(first_output_event, "on_stream_finished"):
                first_output_event.on_stream_finished()

        def output_event(kind: str, text: str, at: float, *, tokens=None):
            # Tool-only TTFT starts at generated arguments, rather than call metadata.
            # Content TTFT comes from delimiter-aware classification.
            if not stream or not text:
                return
            if kind == "tool_arguments":
                first_token(at)
            if kind == "reasoning" and read_id not in reasoning_read_ids:
                if len(record.reasoning_read_timestamps_ms) < _MAX_CONTENT_READS:
                    record.reasoning_read_timestamps_ms.append((at - start) * 1000)
                    reasoning_read_ids.add(read_id)
                else:
                    record.read_timestamps_truncated = True
            if len(record.output_events) >= _MAX_OUTPUT_EVENTS:
                record.output_events_truncated = True
                return
            event = {"sequence": response_sequence, "read_id": read_id,
                "at_ms": (at - start) * 1000, "kind": kind, "chars": len(text),
                "token_count": tokens,
                "token_count_source": "choice.logprobs.content" if tokens is not None else None}
            record.output_events.append(event)
            return event

        def trace(kind: str, **metadata: int | bool) -> None:
            # Sequence identifies a response choice, not field order within its JSON.
            # Text and calls in the same delta have the same sequence. Retain only
            # bounded structural metadata; prompt/answer fragments and IDs stay out.
            if spec.scorer != "tool":
                return
            if len(record.response_events) >= _MAX_RESPONSE_EVENTS:
                record.response_events_truncated = True
                return
            record.response_events.append({"sequence": response_sequence, "kind": kind, **metadata})

        def receive(data: dict[str, Any], *, streaming: bool, observed_at: float) -> None:
            nonlocal last_answer, response_sequence, assistant_content_present, tool_output, first_omitted_offset
            nonlocal pending_live_first, finish_read_id, fingerprint_conflict, prefill_candidate
            nonlocal usage_consistent, previous_completion, previous_reasoning, previous_output
            nonlocal reasoning_seen, unread_content, separate_reasoning
            if reasoning_off is not None:
                reasoning_off.observe(data, streaming=streaming)
            separate_reasoning |= _counts_reasoning(data)
            server_id = data.get("id")
            if (spec.cancel_after_chunks is not None and isinstance(server_id, str)
                    and len(server_id) > MAX_SERVER_ID_CHARS):
                raise _ProtocolError(rc.INVALID_REQUEST_ID, "completion request ID exceeded the safety limit")
            if isinstance(server_id, str) and 0 < len(server_id) <= MAX_SERVER_ID_CHARS:
                if (spec.cancel_after_chunks is not None and record.server_request_id is not None
                        and server_id != record.server_request_id):
                    raise _ProtocolError(rc.INVALID_REQUEST_ID, "completion request ID changed during the response")
                record.server_request_id = server_id
            model = data.get("model")
            if isinstance(model, str) and model and model != record.observed_model:
                record.observed_model = model
                record._observed_models.add(model)
                note_name("model", model)
            fingerprint = data.get("system_fingerprint")
            if isinstance(fingerprint, str) and fingerprint:
                if len(fingerprint) > MAX_SERVER_ID_CHARS:
                    fingerprint_conflict = True
                else:
                    if record._system_fingerprint is not None and record._system_fingerprint != fingerprint:
                        fingerprint_conflict = True
                    record._system_fingerprint = fingerprint
            elif "system_fingerprint" in data and record.check_ids == ["prefill"]:
                record._prefill_build_invalid = True
            timings = data.get("timings")
            if observe_prefill and isinstance(timings, dict):
                # Servers can put these fields in a final event with empty choices.
                processed = timings.get("prompt_n")
                cached = timings.get("cache_n")
                try:
                    prefill_candidate = PrefillEvidence(
                        source="llamacpp.timings", scope="per_request", duration_ms=timings.get("prompt_ms"),
                        processed_tokens=processed, cached_tokens=cached,
                    )
                except ValidationError:
                    prefill_candidate = None
                    if record.check_ids == ["prefill"]:
                        counts = PrefillPromptCounts(processed_tokens=processed, cached_tokens=cached)
                        if counts.has_evidence:
                            prefill_candidate = counts
            backend = data.get("backend_id")
            if isinstance(backend, str) and backend:
                record.backend_id = backend
            observe_attribution()
            usage = data.get("usage")
            completion_tokens = reasoning_tokens = None
            if isinstance(usage, dict):
                gateway_probe = attribution or policy_probe or access_probe
                count = _gateway_token_count if gateway_probe else _token_count
                prompt_tokens = count(usage.get("prompt_tokens"))
                completion_tokens = count(usage.get("completion_tokens"))
                cached = usage.get("prompt_tokens_details")
                cached_tokens = count(cached.get("cached_tokens")) if isinstance(cached, dict) else None
                details = usage.get("completion_tokens_details")
                if priority_probe and details is not None and not isinstance(details, dict):
                    raise _ProtocolError(rc.INVALID_GATEWAY_USAGE, "invalid completion token details in gateway response")
                raw_reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
                reasoning_tokens = count(raw_reasoning_tokens)
                if priority_probe:
                    if raw_reasoning_tokens is not None and reasoning_tokens is None:
                        raise _ProtocolError(rc.INVALID_GATEWAY_USAGE, "invalid reasoning token usage in gateway response")
                    _check_gateway_usage_total(prompt_tokens, completion_tokens, _gateway_usage_total(usage))
                elif gateway_probe:
                    _gateway_token_count(usage.get("total_tokens"))
                record.input_tokens = prompt_tokens
                record.completion_tokens = record.output_tokens = completion_tokens
                if isinstance(cached, dict):
                    record.cached_prompt_tokens = cached_tokens
                    if cached_tokens is not None:
                        record.cache_source = "usage.prompt_tokens_details.cached_tokens"
                record.reasoning_tokens = reasoning_tokens
                # A partial count or a top-level count establishes presence, not a final breakdown.
                if reasoning_tokens or _token_count(usage.get("reasoning_tokens")):
                    reasoning_seen = True
                if record.output_tokens is not None and reasoning_tokens is not None:
                    record.output_tokens = max(0, record.output_tokens - reasoning_tokens)
                if completion_tokens is None:
                    usage_consistent = False
                else:
                    if previous_completion is not None and completion_tokens < previous_completion:
                        usage_consistent = False
                    previous_completion = completion_tokens
                if details is not None and not isinstance(details, dict):
                    usage_consistent = False
                if isinstance(details, dict) and "reasoning_tokens" in details:
                    if (reasoning_tokens is None or completion_tokens is None
                            or reasoning_tokens > completion_tokens
                            or (previous_reasoning is not None and reasoning_tokens < previous_reasoning)):
                        usage_consistent = False
                    else:
                        output_tokens = completion_tokens - reasoning_tokens
                        if previous_output is not None and output_tokens < previous_output:
                            usage_consistent = False
                        previous_reasoning, previous_output = reasoning_tokens, output_tokens
            elif usage is not None:
                usage_consistent = False
            choices = data.get("choices")
            if not isinstance(choices, list) or (not choices and not streaming):
                raise _ProtocolError(rc.INVALID_CHOICES, "response is missing completion choices")
            if reported_tokens is not None:
                for field, event_ids in separate_ids(data).items():
                    returned_ids.setdefault(field, []).extend(event_ids)
            if not choices:
                return
            if len(choices) != 1 or not isinstance(choices[0], dict):
                raise _ProtocolError(rc.INVALID_CHOICES, "response must contain one completion choice")
            choice = choices[0]
            if "index" in choice and (type(choice["index"]) is not int or choice["index"] != 0):
                raise _ProtocolError(rc.INVALID_CHOICES, "invalid completion choice index")
            response_sequence += 1
            content = choice.get("delta" if streaming else "message")
            if not isinstance(content, dict):
                raise _ProtocolError(rc.INVALID_ASSISTANT_MESSAGE, "response is missing assistant content")
            if reasoning_off is None:
                if "reasoning_details" in content:
                    reasoning_details.extend(_readable_texts(content["reasoning_details"]))
                # A blank primary field can hide readable reasoning. In a stream
                # the nonempty primary already records a reasoning read.
                if not streaming and content.get("reasoning_content") and "reasoning" in content:
                    secondary = "".join(_readable_texts(content["reasoning"]))
                    if _mask_reasoning_tags(secondary).strip():
                        reasoning_seen = True
            if conversation:
                if content.get("role", "assistant") != "assistant":
                    raise _ProtocolError(rc.INVALID_ASSISTANT_MESSAGE, "conversation response must have assistant role")
                if set(content) - {"role", "content", "tool_calls", "reasoning_content", "reasoning", "refusal"}:
                    raise _ProtocolError(rc.INVALID_ASSISTANT_MESSAGE, "unsupported assistant field in conversation")
                for key in ("reasoning_content", "reasoning", "refusal"):
                    if content.get(key) is not None:
                        value = _text(content[key])
                        if streaming:
                            assistant_extras.setdefault(key, []).append(value)
                if not streaming:
                    record.assistant_message = {"role": "assistant", **content}
                else:
                    assistant_content_present |= isinstance(content.get("content"), str)
            if policy_probe:
                if (content.get("role") != "assistant" or choice.get("finish_reason") not in ("stop", "length")
                        or content.get("tool_calls") not in (None, []) or content.get("function_call") is not None):
                    raise _ProtocolError(rc.GATEWAY_PROBE_REPLY_UNUSABLE, "gateway policy probe requires a completed assistant answer")
                for field in ("reasoning_content", "reasoning", "refusal"):
                    _text(content.get(field))
            if (attribution and streaming and record.finish_reason is not None
                    and _has_post_finish_delta_payload(content)):
                record._gateway_terminal_usage = False
                kind = "reasoning" if content.get("reasoning_content") or content.get("reasoning") else "generated"
                raise _ProtocolError(rc.CONTENT_AFTER_FINISH, f"{kind} content arrived after the finish reason")
            if access_probe:
                from .gateway_access import assistant_reply

                answer, reasoning, record._gateway_access_refusal, record._gateway_access_metered_reasoning = (
                    assistant_reply(content, choice.get("finish_reason"), usage, record)
                )
                if record._gateway_access_refusal:
                    record.refused = True
            else:
                answer = _text(content.get("content"))
                refusal = content.get("refusal")
                if isinstance(refusal, str) and refusal.strip():
                    record.refused = True
                    if not answer.strip():
                        answer = _text(refusal)
            if logprob_collector is not None:
                logprob_collector.add(choice.get("logprobs"))
            separate_reasoning |= any(content.get(field) for field in REASONING_FIELDS)
            if reported_tokens is not None:
                token_data = choice.get("logprobs")
                token_data = token_data.get("content") if isinstance(token_data, dict) else None
                if isinstance(token_data, list):
                    reported_tokens.extend(token_data)
                # The record keeps none of these, except a refusal sent in place of an answer.
                unread_content |= bool(content.get("function_call") or content.get("audio")
                                       or record.refused and content.get("content") and content.get("refusal"))
            if spec.workload.get("logprobs") and not streaming:
                record.logprob_evidence = self.logprob_budget.collect(choice.get("logprobs"), answer,
                                                          spec.workload["top_logprobs"])
            if not access_probe:
                reasoning = _text(content.get("reasoning_content") or content.get("reasoning"))
            now = observed_at
            if streaming:
                token_evidence = choice.get("logprobs")
                token_parts = token_evidence.get("content") if isinstance(token_evidence, dict) else None
                tokens = reasoning_token_count = None
                if (isinstance(token_parts, list) and token_parts
                        and all(isinstance(part, dict) and isinstance(part.get("token"), str)
                                for part in token_parts)):
                    token_text = "".join(part["token"] for part in token_parts)
                    # Some endpoints attach a mixed reasoning/answer token batch
                    # to the reasoning delta. Count only exact, unambiguous text
                    # matches; observed tokens do not establish final usage.
                    # Speculative decoding can accept the stop token in the answer's last step: vLLM
                    # lists its logprob but omits its text, and usage counts it. The trailing stop
                    # entry may render as "" or as special-token text (e.g. "<|im_end|>"), so test
                    # for it before the exact join; otherwise an empty stop entry would be counted.
                    if (answer and not reasoning and choice.get("finish_reason") == "stop"
                            and "".join(part["token"] for part in token_parts[:-1]) == answer):
                        tokens = len(token_parts) - 1
                    elif answer and not reasoning and token_text == answer:
                        tokens = len(token_parts)
                    elif reasoning and not answer and token_text == reasoning:
                        reasoning_token_count = len(token_parts)
                content_event = output_event("answer", _REASONING_TAG.sub("", answer), now, tokens=tokens)
                if content_event is not None:
                    content_event_spans.append((content_event, len(record.output), len(record.output) + len(answer)))
                output_event("reasoning", reasoning, now, tokens=reasoning_token_count)
                observe_generation(now, answer, reasoning)
            calls = content.get("tool_calls")
            if calls is not None:
                if not isinstance(calls, list) or len(calls) > MAX_TOOL_CALLS:
                    raise _ProtocolError(rc.INVALID_TOOL_CALL, "invalid tool-call structure or count")
                for ordinal, call in enumerate(calls):
                    if not isinstance(call, dict):
                        raise _ProtocolError(rc.INVALID_TOOL_CALL, "invalid tool-call structure")
                    if conversation and set(call) - {"id", "type", "index", "function"}:
                        raise _ProtocolError(rc.INVALID_TOOL_CALL, "unsupported tool-call field in conversation")
                    index = call.get("index") if streaming else ordinal
                    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < 16:
                        raise _ProtocolError(rc.INVALID_TOOL_CALL, "invalid tool-call index")
                    part = tool_parts.setdefault(index, {"id": "", "type": "", "function": {"name": "", "arguments": ""}})
                    if record.finish_reason is not None:
                        raise _ProtocolError(rc.CONTENT_AFTER_FINISH, "tool-call content arrived after finish reason")
                    for key in ("id", "type"):
                        if call.get(key) is not None:
                            value = _text(call[key])
                            if part[key] and part[key] != value:
                                raise _ProtocolError(rc.INVALID_TOOL_CALL, "conflicting tool-call ID/type")
                            part[key] = value
                    function = call.get("function", {})
                    if not isinstance(function, dict):
                        raise _ProtocolError(rc.INVALID_TOOL_CALL, "invalid tool-call function")
                    if conversation and set(function) - {"name", "arguments"}:
                        raise _ProtocolError(rc.INVALID_TOOL_CALL, "unsupported tool function field in conversation")
                    name = _text(function.get("name"))
                    arguments = _text(function.get("arguments"))
                    trace("tool_call", index=index, name_length=len(name),
                          arguments_length=len(arguments), id_present=call.get("id") is not None,
                          type_present=call.get("type") is not None)
                    part["function"]["name"] += name
                    part["function"]["arguments"] += arguments
                    if streaming:
                        output_event("tool_arguments", arguments, now)
                    if tool_output is None and (name or arguments):
                        tool_output = now
                        if record.first_output_ms is None:
                            record.first_output_ms = (now - start) * 1000
                            if first_output_event is not None and (not confirmed_progress or not streaming):
                                first_output_event.set()
                        if streaming and confirmed_progress and record.answer_chunks == 0:
                            pending_live_first = True
            if answer:
                if record.finish_reason is not None:
                    raise _ProtocolError(rc.CONTENT_AFTER_FINISH, "answer content arrived after the finish reason")
                trace("content", offset=len(record.output), length=len(answer))
                if not content_reads or content_reads[-1][2] != read_id:
                    if len(content_reads) < _MAX_CONTENT_READS:
                        content_reads.append((len(record.output), now, read_id, completion_tokens, reasoning_tokens))
                    elif first_omitted_offset is None:
                        first_omitted_offset = len(record.output)
                else:
                    # Missing usage on a later content event invalidates this boundary.
                    content_reads[-1] = (content_reads[-1][0], now, read_id, completion_tokens, reasoning_tokens)
                record.output += answer
                if streaming:
                    observe_answer(answer)
                if answer.strip():
                    if record.first_output_ms is None:
                        record.first_output_ms = (now - start) * 1000
                        if first_output_event is not None and (not confirmed_progress or not streaming):
                            first_output_event.set()
                    if streaming and last_answer is not None:
                        record.max_stream_gap_ms = max(
                            record.max_stream_gap_ms or 0, (now - last_answer) * 1000,
                        )
                    last_answer = now
                    if streaming and not confirmed_progress:
                        notify_answer_chunks(1)
                if record.first_output_ms is not None:
                    record.last_output_ms = (now - start) * 1000
            if reasoning:
                record.reasoning += reasoning
                if reasoning.strip() and record.first_reasoning_ms is None:
                    record.first_reasoning_ms = (now - start) * 1000
            if streaming:
                record.chunks += 1
            finish = choice.get("finish_reason")
            if streaming and finish == "":
                finish = None
            if finish is not None:
                if not isinstance(finish, str) or not finish:
                    raise _ProtocolError(rc.INVALID_FINISH_REASON, "invalid completion finish reason")
                if record.finish_reason is not None:
                    raise _ProtocolError(rc.INVALID_FINISH_REASON, "repeated completion finish reason")
                record.finish_reason = finish
                if streaming:
                    finish_read_id = read_id
                    finish_progress(now)

        request_timeout = (spec.request_timeout_seconds if spec.request_timeout_seconds is not None
                           else self.config.request_timeout_seconds)
        record.request_timeout_seconds = request_timeout
        intentional = spec.cancel_after_ms is not None and (
            spec.cancel_after_ms / 1000 < request_timeout
        )
        timeout = min(request_timeout,
                      spec.cancel_after_ms / 1000 if spec.cancel_after_ms else float("inf"))
        transport_started = prepared = False
        try:
            observe("started")
            async with asyncio.timeout(None if _before_send is not None else timeout) as request_deadline:
                request = self._client.build_request(
                    "POST", completion_url(self.target.url), json=payload,
                    timeout=httpx.Timeout(None, connect=min(request_timeout * .9, 10)))
                if selected_headers is not None:
                    # Building through HTTPX merges default headers and cookies.
                    # Rebuild the complete headers from this identity instead.
                    request.headers = httpx.Request("POST", request.url, json=payload,
                                                    headers=selected_headers).headers
                if spec.workload.get("scenario") == "noisy_neighbors" and spec.workload.get("role") == "probe":
                    sending_post = False

                    async def observe_send(event: str, info: dict) -> None:
                        nonlocal sending_post
                        protocol, _, name = event.partition(".")
                        if protocol not in {"http11", "http2"}:
                            return
                        if name == "send_request_body.started":
                            traced = info["request"]
                            # CONNECT inherits the trace. An absolute-form POST
                            # can be buffered by a forwarding proxy before the origin sees it.
                            sending_post = traced.method == b"POST" and traced.url.target.startswith(b"/")
                        elif name == "send_request_body.complete" and sending_post:
                            record._request_body_sent_monotonic = clock.monotonic()
                            sending_post = False

                    request.extensions["trace"] = observe_send
                # Only a failure before this point is a local preparation failure;
                # waits for a pool lane or 429 cooldown keep a prepared request.
                prepared = True

                async def begin_transport():
                    nonlocal start, transport_started
                    if _wait_to_send is not None:
                        await _wait_to_send()
                    if _before_send is not None:
                        _before_send()
                        request_deadline.reschedule(asyncio.get_running_loop().time() + timeout)
                    # The pool calls this after leasing a connection lane.
                    start = clock.perf_counter()
                    record._timing_started_monotonic = clock.monotonic()
                    record.started_at = datetime.now(timezone.utc).isoformat()
                    record.client_preparation_ms = (start - preparation_start) * 1000
                    transport_started = True
                    record.sent = True
                    if self.on_sent is not None:
                        self.on_sent()
                    if probing:
                        self._evidence_probe_attempts += 1
                        self.token_evidence["probe_requests"] = self._evidence_probe_attempts

                if isinstance(self._client, HTTPClientPool):
                    response = await self._client.send(request, stream=True, _before_send=begin_transport)
                else:
                    await begin_transport()
                    response = await self._client.send(request, stream=True)
                events = None
                try:
                    record.http_status = response.status_code
                    if response.status_code == 429:
                        record.retry_after_seconds = _retry_after_seconds(response.headers.get("Retry-After"))
                    if _on_http_status is not None:
                        _on_http_status(response.status_code, record.retry_after_seconds)
                    if access_probe:
                        record._gateway_access_routing_issue = routing_issue(response.headers, payload["model"])
                    if spec.identity is not None:
                        from .gateway_response import response_evidence
                        record.gateway_evidence = response_evidence(response.status_code, headers=response.headers,
                            declared_priority=spec.workload.get("declared_priority"))
                    record.backend_id = response.headers.get("x-backend-id") or response.headers.get(
                        "x-replica-id",
                    )
                    for header in SERVER_ID_HEADERS:
                        if response.headers.get(header):
                            note_name(header, response.headers[header])
                    observe_attribution()
                    if not 200 <= response.status_code < 300:
                        error_body = await _limited_body(response, on_body=body_received)
                        if spec.identity is None and spec.scenario != "judging" and not probing:
                            secrets = _credential_values(self.target, request.headers)
                            # An unauthenticated denial may still echo a credential
                            # from the server's own state.
                            if secrets or response.status_code not in {401, 403}:
                                record.server_message = server_error_message(
                                    error_body, response.headers.get("content-type"), secrets=secrets,
                                    images=self.images)
                        if access_probe and response.status_code in (401, 403):
                            custom_header = self.config.gateway_access.auth_header
                            anonymous = (selected_headers.keys() == {"Accept"}
                                         and (custom_header is None or custom_header not in request.headers))
                            record.gateway_evidence.error_kind = denial_kind(
                                response.status_code, error_body, anonymous=anonymous)
                        elif spec.identity is not None:
                            expected_key_hash = None
                            policy = self.config.gateway_policy
                            if (response.status_code == 429 and policy_probe
                                    and policy is not None and policy.capability == "key_rpm"):
                                from .identities import litellm_key_fingerprint

                                expected_key_hash = litellm_key_fingerprint(
                                    request.headers, auth_header=policy.custom_key_header,
                                )
                            record.gateway_evidence = response_evidence(response.status_code, error_body, response.headers,
                                declared_priority=spec.workload.get("declared_priority"), expected_key_hash=expected_key_hash)
                        if spec.scenario == "connection" and response.status_code in {400, 404, 422}:
                            if response.status_code in {400, 422} and request_option_keys:
                                record.workload["request_option_keys"] = request_option_keys
                                rejected_option, other_field_named = _rejected_request_option(error_body, request_option_keys)
                                if rejected_option:
                                    record.workload["rejected_request_option"] = rejected_option
                                if other_field_named:
                                    record.workload["rejected_other_field"] = True
                            # Classify from the full body, independently of the display excerpt.
                            body = error_body.decode("utf-8", errors="replace").lower()
                            try:
                                payload = json.loads(body)
                            except (ValueError, UnicodeError):
                                payload = None
                            detail = payload.get("error", payload.get("detail", payload.get("message"))) if isinstance(payload, dict) else None
                            message = (detail.get("message", "") if isinstance(detail, dict) else
                                       detail if isinstance(detail, str) else body if payload is None else "")
                            message = message if isinstance(message, str) else ""
                            code = detail.get("code") if isinstance(detail, dict) else None
                            missing = any(term in message for term in ("not found", "does not exist"))
                            record.workload["model_not_served"] = ((isinstance(code, str) and code in {"model_not_found", "unknown_model"})
                                or "unknown model" in message or "model does not exist" in message or "model not found" in message
                                or (self.target.model.lower() in message and missing))
                        if probing and response.status_code in {400, 422}:
                            rejected_field = _rejected_evidence_field(error_body)
                            if rejected_field in payload:
                                record.workload["rejected_evidence_field"] = rejected_field
                        if spec.workload.get("logprobs"):
                            from giraffe.models import LogprobEvidence
                            try:
                                error_data = json.loads(error_body).get("error", {})
                                rejected = response.status_code in {400, 422} and isinstance(error_data, dict) and error_data.get("param") in {"logprobs", "top_logprobs"}
                            except (ValueError, AttributeError, TypeError):
                                rejected = False
                            record.logprob_evidence = LogprobEvidence(status="rejected" if rejected else "incomplete",
                                reason="Logprob request field rejected." if rejected else "HTTP request failed; logprob support unverified.",
                                requested_top_logprobs=spec.workload["top_logprobs"])
                        if response.status_code in {400, 413, 422} and spec.scenario.startswith(("context", "prefix_", "prefill_")):
                            # Classify documented engine rejections from vLLM/SGLang, TGI and llama.cpp.
                            body = error_body.decode("utf-8", errors="replace").lower()
                            if any(term in body for term in (
                                    "context length", "context_length", "maximum context", "too many tokens",
                                    "context size", "context window", "max_model_len",
                                    "inputs` tokens + `max_new_tokens`", "inputs` must have less than")):
                                raise _ProtocolError(rc.CONTEXT_LENGTH_REJECTED, f"HTTP {response.status_code}: context length rejection")
                        if (spec.workload.get("request_source") == "request_pack"
                                and response.status_code not in _NOT_REJECTIONS):
                            raise _ProtocolError(rc.SERVER_REJECTED, f"Server rejected the request: HTTP {response.status_code}")
                        raise _ProtocolError(rc.HTTP_ERROR_STATUS, f"HTTP {response.status_code}")
                    if stream:
                        if "application/json" in response.headers.get("content-type", ""):
                            _object(await _limited_body(response, on_body=body_received))
                            raise _ProtocolError(rc.UNEXPECTED_CONTENT_TYPE, "endpoint returned JSON instead of an SSE stream")
                        chunk_limit = spec.cancel_after_chunks
                        terminal_usage = (None, None, None)
                        events = _sse_events(response, on_read=stream_body_received,
                                             mark_read_end=chunk_limit is not None or confirmed_progress)
                        async for event_type, event, observed_at in events:
                            if event_type is None:
                                # A finish in this read vetoes new Multi-user answer triggers.
                                if confirmed_progress and record.finish_reason is None:
                                    if pending_live_first:
                                        first_output_event.set()
                                    notify_answer_chunks(pending_live_chunks)
                                    pending_live_first = False
                                    pending_live_chunks = 0
                                # Finish and [DONE] may already have arrived in this read.
                                if (chunk_limit is not None and record.generation_chunks >= chunk_limit
                                        and record.finish_reason is None):
                                    record.client_cancelled_ms = (clock.perf_counter() - start) * 1000
                                    record.client_cancelled_at_ns = clock.time_ns()
                                    record.client_cancelled_monotonic_ns = clock.monotonic_ns()
                                    raise _IntentionalCancellation
                                continue
                            if event_type == "error":
                                raise _ProtocolError(rc.ENDPOINT_ERROR_REPORTED, "endpoint returned an SSE error event")
                            if event_type == "ping" and not event.strip():
                                continue
                            if event.strip() == "[DONE]":
                                if record.finish_reason is None:
                                    finish_progress(observed_at)
                                record.stream_end_ms = (observed_at - start) * 1000
                                record.stream_terminated = True
                                break
                            data = _object(event, strict_gateway_json=True) if attribution else _object(event)
                            if event_type == "ping" and not data:
                                continue
                            receive(data, streaming=True, observed_at=observed_at)
                            usage = data.get("usage")
                            if attribution and record.finish_reason is not None and isinstance(usage, dict):
                                counts = (record.input_tokens, record.completion_tokens, _gateway_usage_total(usage))
                                if any(previous is not None and current is not None and previous != current
                                       for previous, current in zip(terminal_usage, counts)):
                                    record._gateway_terminal_usage = False
                                    raise _ProtocolError(rc.INVALID_GATEWAY_USAGE, "conflicting terminal usage in gateway response")
                                terminal_usage = tuple(current if current is not None else previous
                                                       for previous, current in zip(terminal_usage, counts))
                                _check_gateway_usage_total(*terminal_usage)
                                record._gateway_terminal_usage = None not in counts[:2]
                        if not record.stream_terminated:
                            raise _ProtocolError(rc.MALFORMED_STREAM, "SSE stream ended without [DONE]")
                        settle_finish_read()
                    else:
                        def body_read(at):
                            record.stream_end_ms = (at - start) * 1000
                        body = await _limited_body(response, on_read=body_read, on_body=body_received)
                        observed_at = start + record.stream_end_ms / 1000 if record.stream_end_ms is not None else clock.perf_counter()
                        data = (_object(body, strict_gateway_json=True)
                                if attribution or policy_probe or access_probe else _object(body))
                        receive(data, streaming=False, observed_at=observed_at)
                        usage = data.get("usage")
                        if attribution and isinstance(usage, dict):
                            _check_gateway_usage_total(record.input_tokens, record.completion_tokens, _gateway_usage_total(usage))
                        record.stream_terminated = True
                    if record.finish_reason is None:
                        raise _ProtocolError(rc.INVALID_FINISH_REASON, "response ended without a completion finish reason")
                    if record.finish_reason not in {"stop", "length", "tool_calls", "function_call"}:
                        message = "endpoint did not finish a usable answer"
                        if spec.identity is None:
                            reason = ascii(record.finish_reason[:80])
                            if len(record.finish_reason) > 80:
                                reason += "..."
                            message += f" (finish_reason={reason})"
                        raise _ProtocolError(rc.UNUSABLE_FINISH_REASON, message)
                    record.tool_calls = [tool_parts[index] for index in sorted(tool_parts)]
                    def check_tool_calls():
                        ids = [call["id"] for call in record.tool_calls]
                        if any(not call["id"] or call["type"] != "function" or not call["function"]["name"] for call in record.tool_calls) or len(set(ids)) != len(ids):
                            raise _ProtocolError(rc.INVALID_TOOL_CALL, "incomplete tool-call ID/type/function structure")
                    if spec.scorer == "tool" and record.tool_calls:
                        check_tool_calls()
                    from .fixtures import final_answer
                    final, stripped, _ = final_answer(record.output)
                    if (spec.scorer != "tool" and record.tool_calls
                            and record.finish_reason != "length"
                            and spec.workload.get("request_source") == "request_pack"):
                        # A saved question answered with a complete tool call, with or without
                        # text beside it. A call cut off by the output budget follows the
                        # truncation rules below.
                        check_tool_calls()
                        record.tool_call_reply = True
                        record.status, record.valid = "completed", True
                        return record
                    if spec.scorer != "tool" and not final.strip():
                        if record._gateway_access_refusal:
                            record.status = "completed"
                            return record
                        if record.finish_reason == "length" and (record.reasoning.strip() or stripped
                                                                  or (record.reasoning_tokens or 0) > 0):
                            # The endpoint honoured Giraffe's own output budget: not a
                            # serving failure, but also not an answer.
                            record.status, record.error, record.error_code, record.exception_class = (
                                "completed", REASONING_BUDGET_ERROR, rc.REASONING_BUDGET_EXHAUSTED, None)
                            return record
                        raise _ProtocolError(rc.NO_ANSWER_OUTPUT, NO_ANSWER_ERROR)
                    if record.first_output_ms is None:
                        raise _ProtocolError(rc.NO_ANSWER_OUTPUT, NO_ANSWER_ERROR)
                    if conversation and stream:
                        record.assistant_message = {"role": "assistant",
                            "content": record.output if assistant_content_present else None,
                            **{key: "".join(parts) for key, parts in assistant_extras.items()}}
                    if conversation and record.tool_calls:
                        record.assistant_message["tool_calls"] = record.tool_calls
                    record.status, record.valid = "completed", True
                finally:
                    if events is not None and record.stream_terminated and response.http_version == "HTTP/1.1":
                        task = asyncio.create_task(self._drain_stream(response, events))
                        self._stream_drains.add(task)
                        task.add_done_callback(self._stream_drains.discard)
                    else:
                        try:
                            if events is not None:
                                await events.aclose()
                        finally:
                            await response.aclose()
        except _IntentionalCancellation:
            record.intentional = True
            record.status, record.error, record.error_code, record.exception_class = (
                "cancelled", "intentional cancellation after generation chunks", rc.INTENTIONAL_CANCELLATION, None)
            record.termination_reason = "generation_chunk_limit"
        except TimeoutError:
            record.intentional = intentional
            record.status = "cancelled" if intentional else "timeout"
            record.error, record.error_code, record.exception_class = (
                ("intentional cancellation", rc.INTENTIONAL_CANCELLATION, None) if intentional
                else ("request deadline exceeded", rc.REQUEST_DEADLINE, None))
            record.termination_reason = "intentional_cancellation_deadline" if intentional else "request_deadline"
            record.termination_limit_seconds = timeout
        except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
            record.status, record.error, record.error_code, record.exception_class = (
                "failed", f"request failed ({type(exc).__name__})", rc.REQUEST_FAILED, type(exc).__name__)
            if isinstance(exc, httpx.ConnectTimeout):
                record.termination_reason = "connect_timeout"
                record.termination_limit_seconds = min(request_timeout * .9, 10)
        except httpx.TimeoutException as exc:
            record.status, record.error, record.error_code, record.exception_class = (
                "timeout", f"request timeout ({type(exc).__name__})", rc.TRANSPORT_TIMEOUT, type(exc).__name__)
            record.termination_reason = {httpx.ReadTimeout: "read_timeout", httpx.WriteTimeout: "write_timeout",
                                         httpx.PoolTimeout: "pool_timeout"}.get(type(exc), "transport_timeout")
        except asyncio.CancelledError:
            record.status, record.error, record.error_code, record.exception_class = (
                "cancelled", "run cancelled", rc.EXTERNAL_CANCELLATION, None)
            # The runner supplies the authoritative stop reason and enclosing limit.
            # Cancellation payloads may contain arbitrary text; never persist them.
            record.termination_reason = "external_cancellation"
        except _ProtocolError as exc:
            record.error, record.error_code, record.exception_class = str(exc), exc.code, None
        except UnicodeDecodeError:
            record.error, record.error_code, record.exception_class = (
                "response contains invalid UTF-8", rc.INVALID_TEXT, None)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            if spec.identity is None:
                logger.debug("Endpoint request failed", exc_info=True)
            record.error, record.error_code, record.exception_class = (
                f"request failed ({type(exc).__name__})", rc.REQUEST_FAILED, type(exc).__name__)
        finally:
            if not prepared and record.status == "failed":
                record.not_dispatched = True
            if record.status != "completed":
                record.valid = False
            if transport_started and logprob_collector is not None and record.logprob_evidence is None:
                evidence = logprob_collector.finish(record.output)
                if not record.valid and evidence.status == "available":
                    evidence = evidence.model_copy(update={"status": "incomplete", "reason": "Response did not complete validly."})
                record.logprob_evidence = self.logprob_budget.retain(evidence)
            now = clock.perf_counter()
            if transport_started:
                record.elapsed_ms = (now - start) * 1000
            else:
                record.client_preparation_ms = (now - preparation_start) * 1000
            record.output_chars = len(record.output)
            record.tool_calls = [tool_parts[index] for index in sorted(tool_parts)]
            # Answer timing excludes inline reasoning and counts network reads,
            # not SSE events: one buffered read carries no gap or pace evidence.
            from .fixtures import final_answer
            final, stripped, _ = final_answer(record.output)
            record.answer_chars = len(final)
            spans, _ = _answer_spans(record.output)
            if spans is None:
                record.answer_chunks = 0
            if (((record.reasoning.strip() or stripped) and not record.reasoning_tokens
                    and record.completion_tokens != 0)
                    or (previous_reasoning and record.reasoning_tokens is None)):
                record.output_tokens = None
            record.reasoning_stripped = record.reasoning_stripped or stripped
            reasoning_spans = _reasoning_spans(spans, len(record.output))
            reasoning_output = _mask_reasoning_tags(record.output) if stripped else ""
            if reasoning_off is not None:
                record.reasoning_off = reasoning_off.result(valid=record.valid)
                if reasoning_off.tokens_reported or record.reasoning_off.evidence:
                    reasoning_seen = True
            elif reasoning_details and _mask_reasoning_tags("".join(reasoning_details)).strip():
                reasoning_seen = True
            # Inline reasoning is known only once all fragments/tags have been
            # parsed. Reclassify bounded metadata without retaining extra text.
            answer_events = 0
            for event, offset, end in content_event_spans:
                answer_text = ("".join(record.output[max(a, offset):min(b, end)] for a, b in spans or ())
                               if stripped else record.output[offset:end])
                has_answer = bool(answer_text.strip())
                if has_answer:
                    answer_events += 1
                    if answer_events == 2:
                        record.second_answer_event_ms = event["at_ms"]
                        if not stripped:
                            break
                if stripped:
                    has_reasoning = any(reasoning_output[max(a, offset):min(b, end)].strip()
                                        for a, b in reasoning_spans)
                    event["kind"] = ("answer_and_reasoning" if has_answer and has_reasoning else
                                     "answer" if has_answer else "reasoning")
                    event["token_count"] = event["token_count_source"] = None
            first_read = last_read = None
            first_read_id = last_read_id = None
            gap = None
            first_counts = last_counts = None
            for index, (offset, at, content_read_id, completion_count, reasoning_count) in enumerate(content_reads):
                end = content_reads[index + 1][0] if index + 1 < len(content_reads) else len(record.output)
                text = "".join(record.output[max(a, offset):min(b, end)] for a, b in spans or ())
                has_reasoning = stripped and any(
                    reasoning_output[max(offset, a):min(end, b)].strip()
                    for a, b in reasoning_spans)
                if has_reasoning and stream and content_read_id not in reasoning_read_ids:
                    if len(record.reasoning_read_timestamps_ms) < _MAX_CONTENT_READS:
                        record.reasoning_read_timestamps_ms.append((at - start) * 1000)
                        reasoning_read_ids.add(content_read_id)
                    else:
                        record.read_timestamps_truncated = True
                if (stripped and record.first_reasoning_ms is None
                        and has_reasoning):
                    record.first_reasoning_ms = (at - start) * 1000
                if not text.strip():
                    continue
                if stream:
                    record.answer_read_timestamps_ms.append((at - start) * 1000)
                record.answer_reads += 1
                if first_read is None:
                    first_read, record.first_read_answer_chars = at, len(text)
                    first_read_id = content_read_id
                    first_counts = (completion_count, reasoning_count)
                else:
                    gap = max(gap or 0, (at - last_read) * 1000)
                last_read = at
                last_read_id = content_read_id
                last_counts = (completion_count, reasoning_count)
            reads_truncated = first_omitted_offset is not None
            if usage_consistent and not reads_truncated and not tool_parts:
                needs_reasoning = bool(record.reasoning.strip() or stripped or previous_reasoning)
                def answer_count(counts):
                    if counts is None or counts[0] is None or (needs_reasoning and counts[1] is None):
                        return None
                    return counts[0] - (counts[1] or 0)
                record.first_read_output_tokens = answer_count(first_counts)
                record.last_read_output_tokens = answer_count(last_counts)
            if record.first_read_output_tokens is not None and record.last_read_output_tokens is not None:
                record.read_output_tokens_source = "usage"
            else:
                record.first_read_output_tokens = record.last_read_output_tokens = None
                events = [event for event in record.output_events if event["kind"] == "answer"]
                if (not reads_truncated and not record.output_events_truncated and not tool_parts
                        and first_read_id is not None and last_read_id is not None and events
                        and all(event.get("token_count") is not None for event in events)):
                    record.first_read_output_tokens = sum(event["token_count"] for event in events
                        if event["read_id"] <= first_read_id)
                    record.last_read_output_tokens = sum(event["token_count"] for event in events
                        if event["read_id"] <= last_read_id)
                    record.read_output_tokens_source = "logprobs"
            reasoning_reads_truncated = record.read_timestamps_truncated
            # Inline reasoning shares the content read limit. Only reasoning
            # text beyond it loses timestamps, not a closing tag or answer.
            if stripped and first_omitted_offset is not None:
                reasoning_reads_truncated |= any(
                    reasoning_output[max(a, first_omitted_offset):b].strip() for a, b in reasoning_spans)
            if reads_truncated:
                record.read_timestamps_truncated = True
                record.answer_reads = 0
                record.first_read_answer_chars = 0
                record.last_output_ms = record.max_stream_gap_ms = None
                if stripped:
                    record.first_output_ms = None
            else:
                if stream:
                    record.max_stream_gap_ms = gap
                if stripped:
                    candidates = [value for value in (tool_output, first_read) if value is not None]
                    record.first_output_ms = (min(candidates) - start) * 1000 if candidates else None
                if tool_output is None:
                    record.last_output_ms = (last_read - start) * 1000 if last_read is not None else None
            record.reasoning_read_timestamps_ms.sort()
            if record.valid and record.status == "completed":
                answer = final
                if record.workload.get("equality") == "whitespace":
                    answer = " ".join(answer.split())
                record.answer_hash = hashlib.sha256(answer.encode()).hexdigest()
            if reported_tokens is not None:
                record.answer_tokens = answer_tokens(
                    record, payload, reported_tokens, returned_ids=returned_ids, unread_content=unread_content,
                    usage_consistent=usage_consistent, separate_reasoning=separate_reasoning)
            if not fingerprint_conflict:
                record._prefill_candidate = prefill_candidate
            if record.valid and not stream and record.stream_end_ms is not None:
                from .gateway_response import service_timing
                record._service_timing_candidate = service_timing(response.headers, record.stream_end_ms)
            record_client_reasons(record, reads_truncated=reads_truncated,
                                  reasoning_seen=reasoning_seen,
                                  reasoning_reads_truncated=reasoning_reads_truncated)
            observe("terminal")
            if spec.answer_checked:
                record.response_constraints_sha256 = response_constraint_digest(request_options)
                # Truncation can remove part of the question, so only the exact messages identify it.
                if "truncate_prompt_tokens" not in request_options:
                    record._generated_question = spec._generated_question
            if spec.identity is not None:
                from .identities import discard_identity_response
                discard_identity_response(record)
        return record
