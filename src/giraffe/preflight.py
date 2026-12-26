"""Shared bounded endpoint/model checks without run artifacts."""

from __future__ import annotations

import asyncio
import logging
import json
import ssl
from pathlib import Path
from collections.abc import Callable

import httpx
from pydantic import Field, SecretStr, field_validator, model_validator

from . import outbound, reason_codes as rc, states
from .check_verdicts import FAILURE_ADVICE, LOADING_ADVICE, access_failure_cause, may_be_loading
from .caps import (
    MAX_PREFLIGHT_BODY_BYTES, MAX_PREFLIGHT_HEADER_CHARS,
)
from giraffe.client import LLMClient, _headers, _mask_reasoning_tags, models_url
from giraffe.models import Deployment, Model, RequestSpec, RunConfig, Target
from .probe_questions import probe_messages


logger = logging.getLogger(__name__)


class PreflightError(Exception):
    def __init__(self, message: str, *, blocking: bool = True, no_answer: bool = False,
                 code: str | None = None, server_message: str | None = None):
        super().__init__(message)
        self.blocking = blocking
        # The server's sanitized error message, kept apart from the message: it is shown beside it (stderr,
        # setup form) but never enters check summaries, abort reasons, CI files or --json.
        self.server_message = server_message
        # Client-setup code of the wrapped error (reason_codes.CLIENT_SETUP_ERROR_CODES), if any.
        self.code = code
        self.inference_requests_sent = 0
        # The server completed a well-formed response, but it carried no visible answer.
        self.no_answer = no_answer


class _PreflightClient(LLMClient):
    def _request_headers(self) -> dict[str, str]:
        headers = httpx.Headers(super()._request_headers())
        headers["X-Giraffe-Preflight"] = "1"
        return dict(headers)


class APIKeyInput(Model):
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)

    @field_validator("api_key", mode="before")
    @classmethod
    def validate_api_key(cls, value):
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        if not isinstance(raw, str):
            raise ValueError("API key must be text")
        raw = raw.strip()
        if not raw:
            return None
        if len(raw) > MAX_PREFLIGHT_HEADER_CHARS or any(ord(c) < 33 or ord(c) > 126 for c in raw):
            raise ValueError("API key must contain printable ASCII characters without whitespace")
        return raw


def attach_api_key(target: Target, key: SecretStr | None) -> None:
    if key is None:
        return
    if any(header.lower() == "authorization" for header in target.headers_env):
        raise ValueError("Use either a pasted API key or a custom Authorization header.")
    target._api_key = key
    # Export a usable reference, never silently turn an authenticated setup into an open one.
    target.api_key_env = target.api_key_env or "GIRAFFE_API_KEY"


class ModelDiscovery(APIKeyInput):
    url: str
    api_key_env: str | None = None
    headers_env: dict[str, str] = Field(default_factory=dict)
    ca_bundle: str | None = None
    proxy: str | None = None
    deployment: Deployment = Field(default_factory=Deployment)

    def target(self, model: str = "discovery") -> Target:
        target = Target(name="connection", model=model, url=self.url.strip(),
                        api_key_env=self.api_key_env, headers_env=self.headers_env,
                        deployment=self.deployment)
        attach_api_key(target, self.api_key)
        return target

    def configuration(self, model: str, *, request_options: dict | None = None) -> RunConfig:
        return RunConfig(targets=[self.target(model)], checks=["access"], concurrency=1,
                         max_requests=1, max_duration_seconds=15, request_timeout_seconds=15,
                         max_output_tokens=32, samples=1, stream=False,
                         ca_bundle=self.ca_bundle, proxy=self.proxy,
                         request_options=request_options or {})

    @model_validator(mode="after")
    def validate_endpoint(self) -> ModelDiscovery:
        self.configuration("discovery")
        return self


class TokenizerSelection(Model):
    model: str = Field(default="", max_length=512)
    token_id: str = Field(default="auto", max_length=512)


class ConnectionTest(ModelDiscovery):
    model: str | None = None
    # True when the model name was filled in by an earlier discovery, not typed.
    discovered: bool = False
    request_options: dict = Field(default_factory=dict)

    @field_validator("model", "api_key_env", mode="before")
    @classmethod
    def trim_optional(cls, value):
        return value.strip() or None if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_request_options(self) -> ConnectionTest:
        self.configuration(self.model or "connection", request_options=self.request_options)
        return self


async def discover_models(body: ModelDiscovery, *, allow_manual: bool = False,
                          include_tokenizers: bool = False) -> dict:
    """Read model IDs on explicit request; never send a completion or follow redirects."""
    target = body.target()
    try:
        headers = _headers(target)
    except ValueError as error:
        raise PreflightError(str(error), code=getattr(error, "code", None)) from None
    url = models_url(target.url)
    try:
        verify = ssl.create_default_context(cafile=body.ca_bundle) if body.ca_bundle else True
        client = outbound.attach(httpx.AsyncClient(
            timeout=6, follow_redirects=False, verify=verify, proxy=body.proxy, trust_env=True,
        ))
    except OSError:
        raise PreflightError("Could not load the TLS trust file. Check ca_bundle "
                            "on the machine running Giraffe.") from None
    except (ValueError, ImportError, httpx.InvalidURL):
        raise PreflightError("Could not use the connection settings. "
                            "Check the endpoint and proxy configuration.") from None
    try:
        async with asyncio.timeout(8), client:
            async with client.stream("GET", url, headers=headers) as response:
                if response.status_code in {401, 403}:
                    raise PreflightError("Server denied access. Check your authentication: "
                                        "the API key or environment variable in the API key section.")
                if response.status_code != 200:
                    if allow_manual:
                        return {"models": [], "message": "The server does not provide a model list. "
                                "Enter its model name to test the connection."}
                    raise PreflightError("This server did not return a model list. "
                                        "Check the endpoint or enter the model name manually.")
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    content.extend(chunk)
                    if len(content) > MAX_PREFLIGHT_BODY_BYTES:
                        if allow_manual:
                            return {"models": [], "message": "The model list is too large. "
                                    "Enter the model name to test the connection."}
                        raise PreflightError("The model list is too large. Enter the model name manually.")
        payload = json.loads(content)
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise ValueError("Unexpected model list")
        models = list(dict.fromkeys(item["id"] for item in data if isinstance(item, dict)
                                   and isinstance(item.get("id"), str) and item["id"].strip()))
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError):
        logger.debug("Model discovery failed", exc_info=True)
        raise PreflightError("Could not reach the model list. Check that the server is running "
                            "and check the address, TLS trust and proxy settings.") from None
    except (ValueError, UnicodeError):
        logger.debug("Model discovery response could not be read", exc_info=True)
        if allow_manual:
            return {"models": [], "message": "The server's model list could not be read. "
                    "Enter the model name to test the connection."}
        raise PreflightError("The server returned an unreadable model list. "
                            "You can still enter the model name manually.") from None
    from giraffe.deployment import _models_context_limit

    context_windows = {model: value for model in models
                       if (value := _models_context_limit(payload, model)) is not None}
    extra = {}
    if include_tokenizers:
        import re
        roots = {}
        for item in data:
            if not isinstance(item, dict) or item.get("id") not in models:
                continue
            root = item.get("root")
            # A remote filesystem path must never become a local file lookup.
            if (isinstance(root, str) and re.fullmatch(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}", root)
                    and ".." not in root and not Path(root).exists()):
                roots.setdefault(item["id"], set()).add(root)
        extra["tokenizers"] = {model: next(iter(values)) for model, values in roots.items() if len(values) == 1}
    return {**extra, "models": models, "context_windows": context_windows, "message": "Model list received. No inference requests were sent."
            if models else "The server returned no models. Enter an installed model name manually."}


async def check_connection(body: ConnectionTest) -> dict:
    """Resolve a model, then send at most one bounded inference without saving a run."""
    model = body.model
    result = None
    discovered = None
    try:
        async with asyncio.timeout(15) as budget:
            if not model:
                discovered = await discover_models(body, allow_manual=True)
                models = discovered["models"]
                if len(models) != 1:
                    return {"status": states.CONNECTION_NEEDS_MODEL, "models": models,
                            "message": "Choose a model, then test its connection."
                            if models else discovered["message"]}
                model = models[0]
            config = body.configuration(model, request_options=body.request_options)
            try:
                result = await check_target(config.targets[0], config)
                result.pop("inference_requests_sent", None)
            except PreflightError as error:
                if not error.no_answer or (body.model and not body.discovered):
                    raise
                # Discovery succeeded, now or before a retry; an answerless test must not
                # discard its result.
                result = {"status": states.CONNECTION_UNVERIFIED, "model": model, "models": [model],
                        "message": f'Found "{model}". The 32-token test ended before the model '
                                   "produced a visible answer. Choose checks to continue, "
                                   "or retry the connection test."}
            from giraffe.deployment import now, probe_context_window
            remaining = budget.when() - asyncio.get_running_loop().time()
            result["context_window"] = None
            result["context_window_reason"] = states.CONNECTION_CONTEXT_UNAVAILABLE
            if discovered is not None:
                value = discovered.get("context_windows", {}).get(model)
                if value is not None:
                    result["context_window"] = {"value": value, "source": "/v1/models max_model_len", "collected_at": now()}
                    result["context_window_reason"] = None
                else:
                    result["context_window_reason"] = states.CONNECTION_CONTEXT_NO_WINDOW
            if (result["context_window"] is None and remaining > 0
                    and (discovered is None or config.targets[0].deployment.discovery
                         in {"ollama", "llamacpp", "tgi", "sglang"})):
                result["context_window_reason"] = states.CONNECTION_CONTEXT_UNAVAILABLE
                result["context_window"], result["context_window_reason"] = await probe_context_window(
                    config.targets[0], config, timeout=min(6, remaining), detail=True)
            return result
    except TimeoutError:
        if result is not None:
            result.setdefault("context_window", None)
            result.setdefault("context_window_reason", states.CONNECTION_CONTEXT_UNAVAILABLE)
            return result
        raise PreflightError("Connection test timed out after 15 seconds. "
                            "Check that the model is loaded, then try again.") from None
    except OSError:
        raise PreflightError("Could not load the TLS trust file. "
                            "Check ca_bundle on the machine running Giraffe.") from None
    except (ValueError, ImportError, httpx.HTTPError, httpx.InvalidURL):
        logger.debug("Connection preflight failed", exc_info=True)
        raise PreflightError("Could not connect. Check the endpoint, authentication, "
                            "TLS trust and proxy settings.") from None


async def check_target(target: Target, config: RunConfig) -> dict:
    """Return connection evidence and the number of inference transport hand-offs."""
    sent = 0

    def note_sent():
        nonlocal sent
        sent += 1

    try:
        result = await _check_target(target, config, on_sent=note_sent)
    except PreflightError as error:
        error.inference_requests_sent = sent
        raise
    return {**result, "inference_requests_sent": sent}


async def _check_target(target: Target, config: RunConfig, *,
                       on_sent: Callable[[], None] | None = None) -> dict:
    """Send one bounded inference using the run's target and transport settings."""
    config = config.model_copy(update={"request_timeout_seconds": 15, "max_output_tokens": 32,
                                       "stream": False})
    try:
        async with asyncio.timeout(15):
            try:
                _headers(target)
            except ValueError as error:
                raise PreflightError(str(error), code=getattr(error, "code", None)) from None
            async with _PreflightClient(target, config) as client:
                client.on_sent = on_sent
                record = await client.execute(RequestSpec(
                    fixture_id="connection", scenario="connection", check_ids=["access"],
                    messages=probe_messages("connection"),
                    max_tokens=32, stream=False,
                ))
                if record.status == "cancelled":
                    raise asyncio.CancelledError
    except (TimeoutError, httpx.TimeoutException):
        raise PreflightError("Connection test timed out after 15 seconds. "
                            "Check that the model is loaded, then try again.", blocking=False) from None
    except OSError:
        raise PreflightError("Could not load the TLS trust file. "
                            "Check ca_bundle on the machine running Giraffe.") from None
    except (ValueError, ImportError, httpx.InvalidURL):
        raise PreflightError("Could not connect. Check the endpoint, authentication, "
                            "TLS trust and proxy settings.") from None
    except httpx.HTTPError as error:
        logger.debug("Target preflight failed", exc_info=True)
        raise PreflightError("Could not connect. Check the endpoint, authentication, "
                            "TLS trust and proxy settings.",
                            blocking=isinstance(error, (httpx.ConnectError, httpx.UnsupportedProtocol))) from None
    if record.status == "timeout":
        raise PreflightError("Connection test timed out after 15 seconds. "
                            "Check that the model is loaded, then try again.", blocking=False)
    # A response body like any other, so it follows the run's retention setting.
    server_message = record.server_message if config.retention != "none" else None
    if record.http_status in {401, 403}:
        raise PreflightError("Server denied access. Check your authentication: the API key, "
                            "environment variable and header settings.", server_message=server_message)
    # Empty reasoning tags alone do not show that the model generated anything.
    if record.error_code == rc.REASONING_BUDGET_EXHAUSTED and (
            record.reasoning.strip() or record.reasoning_tokens or _mask_reasoning_tags(record.output).strip()):
        return {"status": states.CONNECTION_CONNECTED, "model": target.model, "latency_ms": round(record.elapsed_ms, 1),
                "message": "The model was still reasoning when the 32-token test ended. Your endpoint is ready for checks."}
    if not record.valid:
        if record.http_status in {400, 404, 422} and record.workload.get("model_not_served"):
            discovery = ModelDiscovery(url=target.url, api_key_env=target.api_key_env,
                                       headers_env=target.headers_env, ca_bundle=config.ca_bundle,
                                       proxy=config.proxy, api_key=target._api_key)
            try:
                available = (await discover_models(discovery, allow_manual=True))["models"]
            except PreflightError:
                available = []
            message = f'Model "{target.model}" not served at {target.url}.'
            if target.model not in available:
                if available:
                    message += " Available: " + ", ".join(available) + "."
                raise PreflightError(message, server_message=server_message)
        blocking = record.http_status == 404 and not record.workload.get("model_not_served")
        if record.http_status is None:
            error = record.exception_class or ""
            timeout = "Timeout" in error
            blocking = not timeout and any(name in error for name in (
                "ConnectError", "SSLError", "ConnectionError", "ConnectionRefusedError",
                "ProxyError", "UnsupportedProtocol", "InvalidURL"))
            message = ("Connection test timed out after 15 seconds. Check that the model is loaded, then try again."
                       if timeout else "Could not reach the model. Check the endpoint, TLS trust and proxy settings.")
        elif not 200 <= record.http_status < 300:
            rejected_option = record.workload.get("rejected_request_option")
            option_keys = record.workload.get("request_option_keys")
            if record.http_status in {400, 422} and rejected_option:
                message = (f"The server returned HTTP {record.http_status} and rejected "
                           f"request_options.{rejected_option}. Check that field's value or remove it "
                           "from the configuration.")
            elif record.workload.get("rejected_other_field"):
                message = (f"The server returned HTTP {record.http_status}. "
                           "Check the model name and OpenAI-compatible endpoint.")
            elif record.http_status in {400, 422} and option_keys:
                option_names = ", ".join(option_keys[:5])
                if len(option_keys) > 5:
                    option_names += f" and {len(option_keys) - 5} more"
                message = (f"The server returned HTTP {record.http_status}. Check the model name, "
                           "the OpenAI-compatible endpoint and request_options "
                           f"({option_names}).")
            elif record.http_status >= 500 or record.http_status == 429:
                cause = access_failure_cause(record)
                advice = FAILURE_ADVICE.get(cause, "check the logs for the model server and any gateway")
                message = f"The server returned HTTP {record.http_status}. {advice[:1].upper()}{advice[1:]}" + (
                    f". {LOADING_ADVICE[:1].upper()}{LOADING_ADVICE[1:]}, then try again." if may_be_loading(record)
                    else ", then try again." if record.http_status == 429 else ".")
            else:
                message = (f"The server returned HTTP {record.http_status}. "
                           "Check the model name and OpenAI-compatible endpoint.")
        else:
            message = ("The server responded but did not return a usable answer within the "
                       "32-token test. Check the model's settings or continue with its name.")
        raise PreflightError(message, blocking=blocking, server_message=server_message,
                             no_answer=record.http_status is not None and 200 <= record.http_status < 300
                             and record.error_code in {rc.REASONING_BUDGET_EXHAUSTED, rc.NO_ANSWER_OUTPUT})
    return {"status": states.CONNECTION_CONNECTED, "model": target.model, "latency_ms": round(record.elapsed_ms, 1),
            "message": "The model returned an answer. Your endpoint is ready for checks."}
