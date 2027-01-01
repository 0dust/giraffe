"""Bounded, read-only deployment evidence. A chat URL is not a host inventory."""

from __future__ import annotations

import asyncio
from collections import Counter
import logging
import hashlib
import json
import math
import re
import shlex
from contextlib import aclosing, suppress
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx

from giraffe import clock, outbound
from . import states
from .launch_settings import (
    LAUNCH_FIELD, LAUNCH_SIZE_LIMIT, TENSOR_PARALLEL_FLAG, compare_launch_settings,
    launch_evidence_at_limit, launch_option_name, looks_like_launch_option, positive_launch_integer,
    safe_speculation,
)

from .message_content import without_pack_images
from .caps import (
    MAX_DEPLOYMENT_BODY_BYTES, MAX_DEPLOYMENT_SCOPE_CHARS, MAX_PLACEMENT_BODY_BYTES, MAX_LAUNCH_ARGUMENTS,
    MAX_REPORT_SANITIZE_DEPTH, MAX_SANITIZE_DEPTH, MAX_SANITIZE_ITEMS,
    MAX_SANITIZE_KEYS, MAX_SANITIZE_KEY_CHARS, MAX_SANITIZE_STRING_CHARS,
)

logger = logging.getLogger(__name__)


CATEGORIES = {
    "model": {
        "requested",
        "served",
        "revision",
        "digest",
        "quantization",
        "tokenizer",
        "chat_template",
    },
    "runtime": {"engine", "version", "commit", "image", "image_digest"},
    "serving": {
        "launch_arguments",
        "context_limit",
        "max_num_seqs",
        "max_num_batched_tokens",
        "scheduler",
        "gpu_memory_utilization",
        "kv_cache",
        "prefix_caching",
        "resolved_settings",
        "configuration",
        "instrumentation",
        # Declared single-slot isolation: Ollama server-stop eligibility reads it from saved reports too.
        "parallelism",
        "exclusive",
    },
    "backend": {"attention", "kernel", "graphs", "compilation"},
    "hardware": {
        "gpu_type",
        "gpu_count",
        "tensor_parallel",
        "pipeline_parallel",
        "layout",
        "interconnect",
    },
    "software": {"driver", "cuda", "rocm", "libraries"},
}
SECRET = re.compile(
    r"(?i)(api[ _-]?key|authorization|password|passwd|credential|secret|access[ _-]?token|bearer|cookie)"
)
_SECRET_TEXT = re.compile(
    r"(?i)(?:bearer\s+\S+|(?:api[-_]?key|password|secret|access[-_]?token)\s*[=:]\s*[^\s,;]+|"
    r"\bsk-[a-zA-Z0-9_-]+|\bgh[pousr]_[a-zA-Z0-9]+|\$\{?\w+\}?)"
)
_URL = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
REDACTED = "[redacted]"


def redact_url(value: str) -> str:
    """Keep a configured route, removing userinfo, query and fragment in full."""
    # Parse the complete value: text matching can stop inside quoted userinfo.
    try:
        parsed = urlsplit(value)
        if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
            return urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", "")) + REDACTED
        return value
    except ValueError:
        return REDACTED


def now():
    return datetime.now(timezone.utc).isoformat()


def sanitize(value, *, depth=0, bounded=True):
    """Redact structured credentials and credential-bearing text before any persistence."""
    if depth > (MAX_SANITIZE_DEPTH if bounded else MAX_REPORT_SANITIZE_DEPTH):
        return "[depth limit]"
    if isinstance(value, dict):
        result = {}
        for key, child in list(value.items())[:MAX_SANITIZE_KEYS] if bounded else value.items():
            key = str(key)[:MAX_SANITIZE_KEY_CHARS]
            result[key] = (
                REDACTED
                if SECRET.search(key)
                or key.lower() in {"token", "tokens", "headers", "env", "environment"}
                else sanitize(child, depth=depth + 1, bounded=bounded)
            )
        return result
    if isinstance(value, list):
        return [
            sanitize(v, depth=depth + 1, bounded=bounded)
            for v in (value[:MAX_SANITIZE_ITEMS] if bounded else value)
        ]
    if isinstance(value, str):
        return _SECRET_TEXT.sub(REDACTED, _URL.sub(lambda match: redact_url(match.group()), value))[:MAX_SANITIZE_STRING_CHARS]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return "[unsupported value]"


# Keep ordered safe argv only: arbitrary positional shell code/environment is never retained.
LAUNCH_FLAGS = {
    "--model",
    "--served-model-name",
    "--revision",
    "--tokenizer",
    "--tokenizer-revision",
    "--quantization",
    "--dtype",
    "--max-model-len",
    "--max-num-seqs",
    "--max-num-batched-tokens",
    "--gpu-memory-utilization",
    "--num-gpu-blocks-override",
    "--kv-cache-dtype",
    TENSOR_PARALLEL_FLAG,
    "--pipeline-parallel-size",
    "--attention-backend",
    "--scheduling-policy",
    "--enable-prefix-caching",
    "--no-enable-prefix-caching",
    "--enforce-eager",
    "--compilation-config",
    "--host",
    "--port",
    "--config",
}
LAUNCH_DTYPES = {"auto", "bfloat16", "float", "float16", "float32", "half"}


def safe_launch(command, *, structured=False):
    return _safe_launch(command, structured=structured)[0]


def _safe_launch(command, *, structured):
    """Return safe launch evidence and whether it lost any information."""
    if isinstance(command, str) and launch_evidence_at_limit(command):
        return [LAUNCH_SIZE_LIMIT], True
    if structured and not isinstance(command, (str, list)):
        return [REDACTED], True
    try:
        args = shlex.split(command) if isinstance(command, str) else list(command)
    except ValueError:
        if structured:
            return [REDACTED], True
        raise
    if not structured and len(args) > MAX_LAUNCH_ARGUMENTS:
        raise ValueError("launch command exceeds 256 arguments")
    if launch_evidence_at_limit(args):
        return [LAUNCH_SIZE_LIMIT], args != [LAUNCH_SIZE_LIMIT]
    if structured and not all(isinstance(arg, str) for arg in args):
        return [REDACTED], True
    result, index = [], 0
    masked = False
    vllm = args[:2] == ["vllm", "serve"]
    normalized_tensor_parallel = False
    while index < len(args):
        start, output_start = index, len(result)
        normalized = False
        arg = str(args[index])
        name, equals, value = arg.partition("=")
        flag = launch_option_name(name, vllm=vllm)
        has_next_value = not equals and index + 1 < len(args) and not looks_like_launch_option(
            str(args[index + 1]), vllm=vllm)
        if flag in {"--speculative-config", "--dtype"} or (vllm and flag == TENSOR_PARALLEL_FLAG):
            if has_next_value:
                index += 1
                value = str(args[index])
            if flag == "--speculative-config":
                speculation = safe_speculation(value)
                result.append(flag + "=" + speculation)
                normalized = speculation != REDACTED
            elif flag == TENSOR_PARALLEL_FLAG:
                try:
                    result.append(f"{flag}={positive_launch_integer(value)}")
                    normalized_tensor_parallel = normalized = True
                except ValueError:
                    result.append(flag + "=" + REDACTED)
            elif value in LAUNCH_DTYPES:
                result.extend([arg] if equals else [arg, value])
            else:
                result.append(flag + "=" + REDACTED)
        elif flag in LAUNCH_FLAGS:
            result.append(sanitize(arg))
            if has_next_value:
                index += 1
                result.append(sanitize(str(args[index])))
        elif flag is not None:
            result.append(flag + "=" + REDACTED)
            if has_next_value:
                index += 1
        elif looks_like_launch_option(arg, vllm=vllm):
            result.append(REDACTED)
        elif index < 3 and arg in {"vllm", "serve", "ollama", "run"}:
            result.append(arg)
        elif structured and index == 2 and args[:2] in (["vllm", "serve"], ["ollama", "run"]):
            result.append(sanitize(arg))
        else:
            result.append(REDACTED)
        masked |= not normalized and result[output_start:] != args[start:index + 1]
        index += 1
    if structured and isinstance(command, str):
        result = command if result == args and not normalized_tensor_parallel else shlex.join(result)
    if launch_evidence_at_limit(result):
        return [LAUNCH_SIZE_LIMIT], True
    return result, masked


def sanitize_serving(values):
    """Apply the launch evidence policy before generic sanitization can slice its input."""
    if values.get("launch_arguments") is not None:
        values = {**values, "launch_arguments": safe_launch(values["launch_arguments"], structured=True)}
    return sanitize(values)


def safe_metadata(data):
    if not isinstance(data, dict) or len(json.dumps(data, allow_nan=False)) > 65536:
        raise ValueError("deployment metadata must be an object of at most 64 KiB")
    result = {}
    for category, fields in CATEGORIES.items():
        source = data.get(category, {})
        if isinstance(source, dict):
            selected = {k: v for k, v in source.items() if k in fields}
            result[category] = sanitize_serving(selected) if category == "serving" else sanitize(selected)
    aliases = {
        "model": ("model", "requested"),
        "revision": ("model", "revision"),
        "quantization": ("model", "quantization"),
        "served_model_name": ("model", "served"),
        "max_model_len": ("serving", "context_limit"),
        "max_num_seqs": ("serving", "max_num_seqs"),
        "max_num_batched_tokens": ("serving", "max_num_batched_tokens"),
        "gpu_memory_utilization": ("serving", "gpu_memory_utilization"),
        "enable_prefix_caching": ("serving", "prefix_caching"),
        "scheduling_policy": ("serving", "scheduler"),
        "attention_backend": ("backend", "attention"),
        "tensor_parallel_size": ("hardware", "tensor_parallel"),
        "pipeline_parallel_size": ("hardware", "pipeline_parallel"),
    }
    for key, (category, field) in aliases.items():
        if key in data and not isinstance(data[key], dict):
            result.setdefault(category, {})[field] = sanitize(data[key])
    if data.get("launch_command"):
        result.setdefault("serving", {})["launch_arguments"] = safe_launch(data["launch_command"])
    # An explicitly named, bounded extension is the only arbitrary metadata channel.
    result["extension"] = (
        sanitize(data.get("extension", {})) if isinstance(data.get("extension", {}), dict) else {}
    )
    return result


def load_metadata(path):
    path = Path(path)
    if path.stat().st_size > MAX_DEPLOYMENT_BODY_BYTES:
        raise ValueError("deployment metadata file exceeds 64 KiB")
    try:
        data = json.loads(path.read_bytes())
        result = safe_metadata(data)
        for key in ("scope", "collected_at"):
            if key in data and data[key] is not None:
                if not isinstance(data[key], str):
                    raise ValueError("metadata scope and collection time must be strings")
                result[key] = sanitize(data[key])[:MAX_DEPLOYMENT_SCOPE_CHARS]
        return result
    except (OSError, ValueError, UnicodeError) as exc:
        logger.debug("Deployment metadata could not be loaded", exc_info=True)
        raise ValueError("deployment metadata file is not valid bounded JSON") from exc


def _fact(value, source, scope, stamp, status=None):
    stamp = sanitize(stamp) if isinstance(stamp, str) else None
    try:
        age = (
            datetime.now(timezone.utc) - datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        ).total_seconds()
    except (ValueError, TypeError, AttributeError):
        age = None
    return {
        "value": sanitize(value),
        "provenance": source,
        "scope": sanitize(scope),
        "collected_at": stamp,
        "status": status
        or (
            "stale"
            if age is not None and age > 3600
            else "runtime_reported"
            if source in {"runtime-reported", "configured-collector"}
            else "unverified"
        ),
        "freshness": "unknown"
        if age is None
        else "collection time; underlying update time unknown",
    }


class _ResponseTooLarge(ValueError):
    """A discovery response body exceeded its byte bound."""


async def _read(client, url, *, body=None, limit=MAX_DEPLOYMENT_BODY_BYTES, headers=None):
    """The JSON body; ``headers``, when given, is filled with the response's own."""
    async with client.stream("POST" if body is not None else "GET", url, json=body) as response:
        response.raise_for_status()
        if headers is not None:
            headers.update(response.headers)
        data = bytearray()
        async with aclosing(response.aiter_bytes()) as chunks:
            async for chunk in chunks:
                if len(data) + len(chunk) > limit:
                    raise _ResponseTooLarge(f"discovery response exceeds {limit // 1024} KiB")
                data.extend(chunk)
    return json.loads(data)


def _sglang_metadata(info):
    """Select known fields; /get_server_info also contains credentials and paths."""
    if not isinstance(info, dict):
        raise ValueError("SGLang server info must be an object")
    args = info.get("server_args", info)
    if not isinstance(args, dict):
        raise ValueError("SGLang server args must be an object")
    reported = {
        "runtime": {"engine": "sglang", "version": info.get("version")},
        "model": {
            key: args[source] for source, key in (
                ("revision", "revision"), ("quantization", "quantization"),
                ("tokenizer_path", "tokenizer"),
            ) if isinstance(args.get(source), str)
        },
        "serving": {
            "resolved_settings": {
                key: args[key] for key in (
                    "context_length", "max_running_requests", "max_total_tokens",
                    "chunked_prefill_size", "mem_fraction_static", "schedule_policy",
                    "disable_radix_cache", "disable_overlap_schedule", "mlx_enable_sampling",
                    "grammar_backend", "tool_call_parser",
                ) if key in args and isinstance(args[key], (str, int, float, bool))
            },
        },
        "backend": {},
        "hardware": {},
    }
    for source, category, key in (
        ("context_length", "serving", "context_limit"),
        ("schedule_policy", "serving", "scheduler"),
        ("attention_backend", "backend", "attention"),
        ("tp_size", "hardware", "tensor_parallel"),
        ("pp_size", "hardware", "pipeline_parallel"),
    ):
        if isinstance(args.get(source), (str, int, float)) and not isinstance(args[source], bool):
            reported[category][key] = args[source]
    if isinstance(args.get("disable_radix_cache"), bool):
        reported["serving"]["prefix_caching"] = not args["disable_radix_cache"]
    if isinstance(args.get("enable_metrics"), bool):
        reported["serving"]["instrumentation"] = "enabled" if args["enable_metrics"] else "disabled"
    return reported


ENGINE_DISCOVERY_ROUTES = {
    "llamacpp": "/props", "tensorrt-llm": "/version",
    "lmdeploy": "/v1/models", "tgi": "/info",
}


def _models_context_limit(info, model):
    """Read only the requested model's positive integer context limit."""
    if not isinstance(info, dict) or not isinstance(info.get("data"), list):
        raise ValueError("invalid model list")
    for item in info["data"]:
        if isinstance(item, dict) and item.get("id") == model:
            value = item.get("max_model_len")
            if type(value) is int and value > 0:
                return value
    return None


def _vllm_models_metadata(info, model):
    """Select the served model and context window; model paths stay private."""
    value = _models_context_limit(info, model)
    reported = {"model": {}, "serving": {}}
    if any(isinstance(item, dict) and item.get("id") == model for item in info["data"]):
        reported["model"]["served"] = model
    if value is not None:
        reported["serving"]["context_limit"] = value
    return reported


def _engine_metadata(engine, info, model):
    """Select documented fields; model paths and arbitrary server settings stay private."""
    if not isinstance(info, dict):
        raise ValueError("runtime discovery must be an object")
    reported = {"runtime": {"engine": engine}, "model": {}, "serving": {}}
    if engine == "llamacpp":
        settings = info.get("default_generation_settings")
        if not isinstance(settings, dict) or type(info.get("total_slots")) is not int:
            raise ValueError("invalid llama.cpp properties")
        if isinstance(info.get("build_info"), str):
            reported["runtime"]["version"] = info["build_info"]
        for key, value in (("context_limit", settings.get("n_ctx")),
                           ("max_num_seqs", info["total_slots"])):
            if type(value) is int and value > 0:
                reported["serving"][key] = value
        if isinstance(info.get("chat_template"), str):
            reported["model"]["chat_template"] = (
                "sha256:" + hashlib.sha256(info["chat_template"].encode()).hexdigest())
    elif engine == "tensorrt-llm":
        if not isinstance(info.get("version"), str) or not info["version"]:
            raise ValueError("invalid TensorRT-LLM version")
        reported["runtime"]["version"] = info["version"]
    elif engine == "lmdeploy":
        models = info.get("data")
        if not isinstance(models, list) or not any(
            isinstance(item, dict) and item.get("id") == model
            and item.get("owned_by") == "lmdeploy" for item in models
        ):
            raise ValueError("requested model not reported by LMDeploy")
        reported["model"]["served"] = model
        # /v1/models does not publish a runtime version or resolved settings.
    elif engine == "tgi":
        if info.get("router") != "text-generation-router" or not isinstance(info.get("model_id"), str):
            raise ValueError("invalid TGI server info")
        for source, category, key in (
            ("version", "runtime", "version"), ("sha", "runtime", "commit"),
            ("model_id", "model", "served"), ("model_sha", "model", "revision"),
        ):
            if isinstance(info.get(source), str):
                reported[category][key] = info[source]
        if type(info.get("max_total_tokens")) is int and info["max_total_tokens"] > 0:
            reported["serving"]["context_limit"] = info["max_total_tokens"]
        reported["serving"]["resolved_settings"] = {
            key: info[key] for key in ("max_input_tokens", "max_total_tokens", "max_concurrent_requests")
            if type(info.get(key)) is int and info[key] > 0
        }
    return reported


async def probe_context_window(target, config, timeout=6, *, detail=False):
    from giraffe.client import _headers, models_url

    errors = (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, AttributeError, OSError, TimeoutError)
    reason = states.CONNECTION_CONTEXT_UNAVAILABLE
    try:
        async with asyncio.timeout(timeout):
            client = await asyncio.to_thread(_discovery_client, config, timeout)
            async with client:
                client.headers.update(_headers(target))
                parsed = urlsplit(target.url)
                origin = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
                engine = target.deployment.discovery
                value, source = None, None
                try:
                    if engine in {"llamacpp", "tgi", "sglang"}:
                        route = "/get_server_info" if engine == "sglang" else ENGINE_DISCOVERY_ROUTES[engine]
                        info = await _read(client, origin + route)
                        metadata = (_sglang_metadata(info) if engine == "sglang" else
                                    _engine_metadata(engine, info, target.model))
                        value = metadata.get("serving", {}).get("context_limit")
                        source = engine + " " + route
                    elif engine == "ollama":
                        info = await _read(client, origin + "/api/ps")
                        requested = _ollama_model_name(target.model)
                        for item in info.get("models", []):
                            if not isinstance(item, dict):
                                continue
                            name = item.get("model", item.get("name"))
                            if not isinstance(name, str):
                                continue
                            try:
                                normalized = _ollama_model_name(name)
                            except ValueError:
                                continue
                            if normalized == requested:
                                context = item.get("context_length")
                                if type(context) is int and context > 0:
                                    value = context
                        source = "ollama /api/ps"
                except errors as exc:
                    logger.debug("Context window discovery route unavailable: %s", type(exc).__name__)
                if type(value) is not int or value <= 0:
                    info = await _read(client, models_url(target.url))
                    value = _models_context_limit(info, target.model)
                    source = "/v1/models max_model_len"
                    reason = states.CONNECTION_CONTEXT_NO_WINDOW if value is None else None
                if value is not None:
                    entry = {"value": value, "source": source, "collected_at": now()}
                    return (entry, None) if detail else entry
    except errors as exc:
        reason = states.CONNECTION_CONTEXT_UNAVAILABLE
        logger.debug("Context window probe unavailable: %s", type(exc).__name__)
    return (None, reason) if detail else None


async def probe_context_windows(config) -> dict[str, dict]:
    values = await asyncio.gather(*(probe_context_window(target, config) for target in config.targets),
                                  return_exceptions=True)
    for value in values:
        if isinstance(value, BaseException):
            logger.debug("Context window probe unavailable: %s", type(value).__name__)
    return {target.name: value for target, value in zip(config.targets, values) if isinstance(value, dict)}


def unknown_residency(target, reason):
    states.check_residency_state(states.RESIDENCY_UNKNOWN)
    return {"state": states.RESIDENCY_UNKNOWN,
            "source": "ollama /api/ps" if target.deployment.discovery == "ollama" else None,
            "target": target.name, "model": sanitize(target.model),
            "scope": "configured endpoint; other replicas unverified",
            "collected_at": None, "reason": reason}


def _ollama_model_name(name):
    """Match Ollama ParseName defaults and Name.EqualFold, ignoring transport scheme."""
    parts = name.rsplit("/", 2)
    model, separator, tag = parts[-1].partition(":")
    host = parts[0].split("://", 1)[-1] if len(parts) == 3 else "registry.ollama.ai"
    namespace = parts[-2] if len(parts) >= 2 else "library"
    tag = tag if separator else "latest"
    values = (host, namespace, model, tag)
    patterns = (r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,349}", r"[A-Za-z0-9_][A-Za-z0-9_-]{0,79}",
                r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}", r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}")
    if not all(re.fullmatch(pattern, value) for pattern, value in zip(patterns, values, strict=True)):
        raise ValueError("Invalid Ollama model name")
    return tuple(value.lower() for value in values)


class _RunStopped(Exception):
    """The run stopped or its deadline passed before a runtime route could be read."""


async def _read_runtime_route(target, config, route, *, deadline=None, stop=None, limit=MAX_DEPLOYMENT_BODY_BYTES,
                              headers=None):
    """GET one route on the target's origin within the run budget; no inference request."""
    from .client import _headers

    remaining = config.metrics_timeout_seconds
    if deadline is not None:
        remaining = min(remaining, deadline - clock.monotonic())
    if remaining <= 0 or stop is not None and stop.is_set():
        raise _RunStopped
    parsed = urlsplit(target.url)
    url = urlunsplit((parsed.scheme, parsed.netloc, route, "", ""))
    async with asyncio.timeout(remaining):
        client = await asyncio.to_thread(_discovery_client, config, remaining)
        async with client:
            client.headers.update(_headers(target))
            return await _read(client, url, limit=limit, headers=headers)


async def model_residency(target, config, *, deadline=None, stop=None):
    """Observe residency without issuing an inference request."""
    result = unknown_residency(target, "Residency discovery is not enabled for this runtime.")
    if target.deployment.discovery != "ollama":
        return result
    try:
        payload = await _read_runtime_route(target, config, "/api/ps", deadline=deadline, stop=stop)
        entries = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(entries, list) or any(
            not isinstance(entry, dict) or not isinstance(entry.get("model", entry.get("name")), str)
            for entry in entries
        ):
            raise ValueError("Invalid residency inventory")
        requested = _ollama_model_name(target.model)
        names = [_ollama_model_name(entry.get("model", entry.get("name"))) for entry in entries]
        resident = requested in names
        result.update(state=states.RESIDENCY_RESIDENT if resident else states.RESIDENCY_NOT_RESIDENT,
                      collected_at=now(),
                      reason="Requested model listed by runtime." if resident else "Requested model absent from runtime inventory.")
    except _RunStopped:
        result["reason"] = "Run stopped before residency could be observed."
    except (httpx.HTTPError, ValueError, OSError, TimeoutError):
        result["reason"] = "Runtime residency inventory unavailable or invalid."
    states.check_residency_state(result["state"])
    return result


SERVER_ID_HEADERS = ("x-backend-id", "x-replica-id")
PLACEMENT_RUNTIMES = {"ollama": "/api/ps", "llamacpp": "/models", "sglang": "/get_server_info"}
_PLACEMENT_UNREPORTED = {
    "vllm": "vLLM reports KV-cache usage only as a fraction, not where it loaded the model.",
    "tensorrt-llm": "TensorRT-LLM reports model memory only through its opt-in signed /memory_report, which Giraffe does not read.",
    "tgi": "TGI /info names the model but reports no device or memory.",
    "lmdeploy": "LMDeploy reports model identity only, not device or memory.",
}


def placement_visible(record):
    """Shown when observed or when runtime discovery is configured (``placementVisible`` in run-view.mjs)."""
    return isinstance(record, dict) and (record.get("state") == "observed" or record.get("runtime") is not None)


_PLACEMENT_INVALID_INVENTORY = "Runtime placement inventory unavailable or invalid."
_PLACEMENT_INVALID_VALUES = "Runtime reported invalid placement values."
_PLACEMENT_NOT_LOADED = "Requested model was not loaded when placement was observed."
_PLACEMENT_AMBIGUOUS = "Runtime listed the requested model more than once; placement is ambiguous."
_PLACEMENT_OBSERVED = "Runtime reported placement for the requested model."
_PLACEMENT_CACHED = "Runtime placement came from an HTTP cache, so it may predate this run."


def _server_names(headers):
    """The server IDs a response's headers carry, unredacted, by header."""
    return {header: {headers[header]} for header in SERVER_ID_HEADERS if headers.get(header)}


def _from_cache(headers):
    """Only a cache sends Age, and zero means it just fetched the answer."""
    return bool(headers.get("age", "").strip("0, "))


class _PlacementUnavailable(Exception):
    """Carries the neutral reason a placement could not be classified."""


def unknown_placement(target, reason):
    discovery = target.deployment.discovery
    return {"target": target.name, "state": "unavailable", "placement": None, "gpu_share": None,
            "share_basis": None, "runtime": None if discovery == "none" else discovery, "model": None,
            "requested_model": sanitize(target.model), "source": None, "collected_at": None,
            "scope": "configured endpoint; other replicas unverified", "memory": [], "reason": reason}


def _byte_count(value):
    # Runtimes report signed 64-bit sizes; anything larger is not a measurement and cannot be displayed.
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 1 << 63


def _single_match(matches):
    if not matches:
        raise _PlacementUnavailable(_PLACEMENT_NOT_LOADED)
    if len(matches) > 1:
        raise _PlacementUnavailable(_PLACEMENT_AMBIGUOUS)
    return matches[0]


def _ollama_loaded(payload, target):
    """Every loaded entry of the target's model; Ollama lists two after its tag is pulled again and reloaded."""
    entries = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict) or not isinstance(entry.get("model", entry.get("name")), str)
        for entry in entries
    ):
        raise _PlacementUnavailable(_PLACEMENT_INVALID_INVENTORY)
    try:
        requested = _ollama_model_name(target.model)
        names = [_ollama_model_name(entry.get("model", entry.get("name"))) for entry in entries]
    except ValueError:
        raise _PlacementUnavailable(_PLACEMENT_INVALID_INVENTORY) from None
    return [entry for entry, name in zip(entries, names) if name == requested]


def _ollama_placement(payload, target):
    entry = _single_match(_ollama_loaded(payload, target))
    size, vram = entry.get("size"), entry.get("size_vram")
    if not _byte_count(size) or size == 0 or not _byte_count(vram) or vram > size:
        raise _PlacementUnavailable(_PLACEMENT_INVALID_VALUES)
    placement = "cpu" if vram == 0 else "gpu" if vram == size else "mixed"
    digest = entry.get("digest") if target.deployment.expected_placement else None
    return {"state": "observed", "reason": _PLACEMENT_OBSERVED,
            **({"digest": sanitize(digest)} if isinstance(digest, str) else {}),
            "placement": placement, "gpu_share": vram / size, "share_basis": "total_allocation",
            "model": entry.get("model", entry.get("name")),
            "memory": [{"measure": "total_allocation", "device": None, "location": None, "bytes": size},
                       {"measure": "gpu_allocation", "device": None, "location": "gpu", "bytes": vram}]}


_LLAMACPP_MEASURES = (("model", "weights"), ("context", "context_cache"), ("compute", "compute_buffers"))


def _llamacpp_placement(payload, target):
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise _PlacementUnavailable(_PLACEMENT_INVALID_INVENTORY)
    # Same lookup as llama-server's router: canonical id first, then aliases.
    matches = [item for item in items if item.get("id") == target.model]
    if not matches:
        matches = [item for item in items if isinstance(item.get("aliases"), list)
                   and any(isinstance(alias, str) and alias == target.model for alias in item["aliases"])]
    if not matches:
        raise _PlacementUnavailable("Runtime did not list the requested model.")
    item = _single_match(matches)
    if not isinstance(item.get("id"), str):
        raise _PlacementUnavailable(_PLACEMENT_INVALID_VALUES)
    status = item.get("status")
    if not isinstance(status, dict) or status.get("value") != "loaded":
        raise _PlacementUnavailable(_PLACEMENT_NOT_LOADED)
    memory = item.get("memory")
    effective = memory.get("effective") if isinstance(memory, dict) else None
    devices = effective.get("devices") if isinstance(effective, dict) else None
    if not isinstance(devices, list) or not devices:
        raise _PlacementUnavailable(
            "Runtime did not report the loaded model's device memory (llama.cpp router with --models-memory-margin).")
    weights, rows = {"device": 0, "host": 0}, []
    for device in devices:
        if (not isinstance(device, dict) or not isinstance(device.get("kind"), str) or device["kind"] not in weights
                or not isinstance(device.get("name"), str) or not _byte_count(device.get("model"))
                or any(key in device and not _byte_count(device[key]) for key in ("context", "compute"))):
            raise _PlacementUnavailable(_PLACEMENT_INVALID_VALUES)
        weights[device["kind"]] += device["model"]
        location = "gpu" if device["kind"] == "device" else "cpu"
        rows.extend({"measure": measure, "device": sanitize(device["name"]), "location": location,
                     "bytes": device[key]} for key, measure in _LLAMACPP_MEASURES if key in device)
    gpu, host = weights["device"], weights["host"]
    if gpu == 0 and host == 0:
        raise _PlacementUnavailable(_PLACEMENT_INVALID_VALUES)
    placement = "gpu" if host == 0 else "cpu" if gpu == 0 else "mixed"
    return {"state": "observed", "reason": _PLACEMENT_OBSERVED,
            "placement": placement, "gpu_share": gpu / (gpu + host), "share_basis": "weights",
            "model": item["id"], "memory": rows}


_SGLANG_GPU_DEVICES = {"cuda", "xpu", "musa", "mps"}
_GIB = 1 << 30  # SGLang memory_usage is in GiB (get_available_gpu_memory divides by 1 << 30).


def _gib_amount(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


_SGLANG_MEASURES = (("weight", "weight_load_delta"), ("kvcache", "kv_cache_pool"))


def _sglang_placement(payload, target):
    # /get_server_info also carries server args (keys, paths): read only the fields below.
    if not isinstance(payload, dict) or not isinstance(payload.get("served_model_name"), str):
        raise _PlacementUnavailable(_PLACEMENT_INVALID_INVENTORY)
    if payload["served_model_name"] != target.model:
        raise _PlacementUnavailable("Runtime serves a different model than the one tested.")
    device, states = payload.get("device"), payload.get("internal_states")
    if not isinstance(device, str) or not isinstance(states, list) or not states:
        raise _PlacementUnavailable(_PLACEMENT_INVALID_VALUES)
    usages = [state.get("memory_usage") if isinstance(state, dict) else None for state in states]
    if any(not isinstance(usage, dict) or not all(_gib_amount(usage.get(key)) for key, _ in _SGLANG_MEASURES)
           for usage in usages):
        raise _PlacementUnavailable(_PLACEMENT_INVALID_VALUES)
    location = "cpu" if device == "cpu" else "gpu" if device in _SGLANG_GPU_DEVICES else None
    label = sanitize(device)
    # Entries arrive in reply order without a rank, so rows carry the device only. A weight
    # delta can be <= 0 where free memory is system-wide; non-positive readings are not usable.
    rows = [{"measure": measure, "device": label, "location": location, "bytes": round(usage[key] * _GIB)}
            for usage in usages for key, measure in _SGLANG_MEASURES if usage[key] > 0]
    if not rows:
        raise _PlacementUnavailable("Runtime reported no usable memory readings for the model.")
    if len(usages) > 1:
        # Several unranked entries: even a key that ends up unique cannot be tied to one worker.
        rows = [row | {"identified": False} for row in rows]
    return {"state": "partial", "reason": "SGLang reports device memory for the model but not a CPU/GPU split.",
            "scope": "configured endpoint; one reading per data-parallel rank in reply order, ranks not identified, "
                     "each measured on that rank's first tensor-parallel device; other replicas unverified",
            "model": payload["served_model_name"], "memory": rows}


_PLACEMENT_PARSERS = {"ollama": _ollama_placement, "llamacpp": _llamacpp_placement, "sglang": _sglang_placement}


async def model_placement(target, config, *, deadline=None, stop=None, named=None):
    """Observe where the runtime loaded the tested model, once, without an inference request.

    ``named``, given for a declared expectation, receives the model and server names behind the reading as the
    runtime sent them. They are compared with those in the responses and stay out of the report: redaction can make
    different names equal.
    """
    discovery = target.deployment.discovery
    if discovery == "none":
        return unknown_placement(target, "Runtime discovery is not enabled.")
    route = PLACEMENT_RUNTIMES.get(discovery)
    if route is None:
        return unknown_placement(target, _PLACEMENT_UNREPORTED[discovery])
    result = unknown_placement(target, _PLACEMENT_INVALID_INVENTORY)
    result["source"] = f"{discovery} {route}"
    headers = {}
    try:
        payload = await _read_runtime_route(target, config, route, deadline=deadline, stop=stop,
                                            limit=MAX_PLACEMENT_BODY_BYTES, headers=headers)
        result["collected_at"] = now()
        if named is not None:
            named.update(_server_names(headers))
            if _from_cache(headers):
                raise _PlacementUnavailable(_PLACEMENT_CACHED)
        try:
            parsed = _PLACEMENT_PARSERS[discovery](payload, target)
        except (TypeError, AttributeError, KeyError):
            raise _PlacementUnavailable(_PLACEMENT_INVALID_VALUES) from None
        if named is not None:
            named["model"] = {parsed["model"]}
        result.update(parsed, model=sanitize(parsed["model"]))
    except _RunStopped:
        result.update(source=None, reason="Run stopped before placement could be observed.")
    except _PlacementUnavailable as error:
        result["reason"] = str(error)
    except _ResponseTooLarge:
        result["reason"] = f"Runtime placement response exceeds {MAX_PLACEMENT_BODY_BYTES >> 20} MiB."
    except (httpx.TimeoutException, TimeoutError):
        if deadline is not None and clock.monotonic() >= deadline:
            result.update(source=None, reason="Run stopped before placement could be observed.")
    except (httpx.HTTPError, ValueError, OSError):
        pass
    return result


async def preparation_residency(config, *, stop=None):
    observations = await asyncio.gather(*(model_residency(target, config, stop=stop) for target in config.targets))
    return dict(zip((target.name for target in config.targets), observations, strict=True))


def scale_down_enabled(target, config):
    return ("scale_down" in config.checks and config.scale_down is not None
            and config.scale_down.target == target.name)


def _lifecycle_snapshot(payload, target, run_start, start, end, wall_start, wall_end):
    """Validate source claims without turning receipt time into source freshness."""
    from .models import ScaleDownLifecycleExport, ScaleDownSnapshot

    if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int:
        raise ValueError("Lifecycle export requires an explicit integer schema version")
    export = ScaleDownLifecycleExport.model_validate(payload, strict=True)
    if export.target != target.name:
        raise ValueError("Lifecycle export target differs")
    # Redacting identity strings would merge distinct events/attempts. Reject the
    # export if existing credential sanitization would alter any source string.
    def safe_strings(value):
        if isinstance(value, str):
            return sanitize(value) == value
        if isinstance(value, list):
            return all(safe_strings(child) for child in value)
        if isinstance(value, dict):
            return all(safe_strings(child) for child in value.values())
        return True

    if not safe_strings(export.model_dump()):
        raise ValueError("Lifecycle export contains unsafe text")
    if run_start is None or not math.isfinite(run_start) or run_start > start:
        raise ValueError("Lifecycle export requires runner time origin")
    capture_start = capture_end = None
    limitations = []
    try:
        captured = datetime.fromisoformat(export.captured_at.replace("Z", "+00:00"))
        if captured.utcoffset() is None or captured.utcoffset().total_seconds() != 0:
            raise ValueError("Capture timestamp must be UTC")
        if export.clock_uncertainty_ms is None:
            raise ValueError("Source clock uncertainty is absent")
        uncertainty = export.clock_uncertainty_ms / 1000
        stamp = captured.timestamp()
        if stamp + uncertainty < wall_start or stamp - uncertainty > wall_end:
            raise ValueError("Source capture does not overlap this collection")
        if abs((wall_end - wall_start) - (end - start)) > .005:
            raise ValueError("Local UTC clock changed during collection")
        # Two anchors conservatively include local clock sampling error. Never
        # trim the source's uncertainty to the HTTP interval or the run start.
        capture_start = min(start - run_start + stamp - uncertainty - wall_start,
                            end - run_start + stamp - uncertainty - wall_end) * 1000
        capture_end = max(start - run_start + stamp + uncertainty - wall_start,
                          end - run_start + stamp + uncertainty - wall_end) * 1000
        if capture_start < 0:
            raise ValueError("Source capture uncertainty precedes the run")
    except (ValueError, TypeError, AttributeError, OverflowError):
        capture_start = capture_end = None
        limitations.append("Lifecycle source capture time cannot be mapped to this collection; "
                            "receipt time does not establish source freshness.")
    snap = ScaleDownSnapshot(collected_start_ms=(start - run_start) * 1000,
                             collected_end_ms=(end - run_start) * 1000,
                             capture_start_ms=capture_start, capture_end_ms=capture_end, export=export)
    return snap.model_dump(mode="json"), limitations


def _same_ollama_model(name, model):
    try:
        return _ollama_model_name(name) == _ollama_model_name(model)
    except (ValueError, AttributeError):
        return False


async def snapshot(target, config, deadline, stop, *, run_start=None, runtime_facts=None):
    """``runtime_facts``, given for a declared placement, receives the runtime's own version and loaded digests.

    Each comes with the server IDs of the response that reported it, and cached responses are left out. They stay
    out of the report, where a collector's value can replace the runtime's.
    """
    import time
    from giraffe.client import _headers, models_url

    def note_fact(path, value, headers):
        if runtime_facts is not None and value is not None and not _from_cache(headers):
            runtime_facts.append({"path": path, "value": sanitize(value), "named": _server_names(headers)})

    deployment = target.deployment
    lifecycle_enabled = scale_down_enabled(target, config)
    result = {
        "schema_version": "1",
        "target": target.name,
        "route": target.route,
        "parent": target.parent,
        "scope": sanitize(deployment.scope),
        "collected_at": now(),
        "fields": {},
        "continuity": "unverified",
        "discovery": [],
        "limitations": [
            "One configured endpoint/collector; other replicas unverified.",
            "Chat APIs do not establish host layout, containers, launch settings or kernels.",
        ],
    }
    if lifecycle_enabled and not deployment.collector_url:
        result["scale_down_limitations"] = ["Lifecycle collector is not configured."]
    intended = safe_metadata(deployment.model_dump())
    imported_fields = set()
    imported_scope, imported_time = None, None
    if deployment.metadata_file:
        try:
            imported = load_metadata(deployment.metadata_file)
            imported_scope = imported.pop("scope", None)
            imported_time = imported.pop("collected_at", None)
            for category, values in imported.items():
                intended.setdefault(category, {}).update(values)
                imported_fields.update(f"{category}.{key}" for key in values)
            result["discovery"].append({"status": "available", "source": "local metadata file"})
        except (ValueError, OSError):
            result["discovery"].append(
                {
                    "status": "metadata_file_unavailable",
                    "reason": "Local metadata missing or invalid; endpoint testing remains available.",
                }
            )
    if deployment.launch_command:
        intended.setdefault("serving", {})["launch_arguments"] = safe_launch(
            deployment.launch_command
        )
        imported_fields.discard(LAUNCH_FIELD)
    for category, values in intended.items():
        for key, value in values.items():
            path = f"{category}.{key}"
            result["fields"][path] = {
                "configured": _fact(
                    value,
                    "user-supplied metadata file" if path in imported_fields else "user-supplied",
                    imported_scope or deployment.scope
                    if path in imported_fields
                    else deployment.scope,
                    (imported_time or deployment.collected_at or result["collected_at"])
                    if path in imported_fields
                    else deployment.collected_at or result["collected_at"],
                )
            }
    result["fields"]["model.requested"] = {
        "configured": _fact(target.model, "user-supplied", deployment.scope, result["collected_at"])
    }
    result["identity"] = sanitize(target.identity)
    result["intended_change"] = sanitize(deployment.intended_change)
    result["unknown_fields"] = sorted(
        f"{c}.{f}"
        for c, fields in CATEGORIES.items()
        for f in fields
        if f"{c}.{f}" not in result["fields"]
    )
    if deployment.discovery == "none" and not deployment.collector_url:
        result["discovery"].append({"status": "not_enabled"})
        return _finish_snapshot(result, target, config)
    parsed = urlsplit(target.url)
    origin = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
    remaining = min(config.metrics_timeout_seconds, deadline - clock.monotonic())
    if stop.is_set() or remaining <= 0:
        if lifecycle_enabled:
            result["scale_down_limitations"] = ["Run stopped before lifecycle collection."]
        result["discovery"].append({"status": "run_stopped"})
        return _finish_snapshot(result, target, config)
    try:
        async with asyncio.timeout(remaining) as budget:
            client = await asyncio.to_thread(_discovery_client, config, remaining)
            async with client:
                reported, version_headers = {}, {}
                if deployment.discovery != "none":
                    client.headers.update(_headers(target))
                    if deployment.discovery == "ollama":
                        version = await _read(client, origin + "/api/version", headers=version_headers)
                        model = await _read(
                            client, origin + "/api/show", body={"model": target.model}
                        )
                        reported = {
                            "runtime": {"engine": "ollama", "version": version.get("version")},
                            "model": {
                                "quantization": model.get("details", {}).get("quantization_level")
                            },
                        }
                        if isinstance(model.get("template"), str):
                            reported["model"]["chat_template"] = (
                                "sha256:" + hashlib.sha256(model["template"].encode()).hexdigest()
                            )
                        for route in ("/api/tags", "/api/ps"):
                            try:
                                headers = {}
                                inventory = await _read(client, origin + route, headers=headers)
                                if route == "/api/ps":
                                    with suppress(_PlacementUnavailable):
                                        note_fact("model.digest", [entry["digest"] for entry in _ollama_loaded(inventory, target)
                                                                   if isinstance(entry.get("digest"), str)], headers)
                                for entry in inventory.get("models", []):
                                    name = entry.get("model", entry.get("name"))
                                    if name != target.model:
                                        continue
                                    if isinstance(entry.get("digest"), str):
                                        reported["model"]["digest"] = entry["digest"]
                                    context = entry.get("context_length")
                                    if (
                                        route == "/api/ps"
                                        and isinstance(context, int)
                                        and not isinstance(context, bool)
                                        and context > 0
                                    ):
                                        reported.setdefault("serving", {})["context_limit"] = (
                                            context
                                        )
                                result["discovery"].append(
                                    {"status": "available", "source": "ollama " + route}
                                )
                            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                                result["discovery"].append(
                                    {"status": "unavailable", "source": "ollama " + route}
                                )
                        result["discovery"].append(
                            {"status": "available", "source": "ollama /api/version and /api/show"}
                        )
                    elif deployment.discovery == "sglang":
                        info = await _read(client, origin + "/get_server_info", headers=version_headers)
                        reported = _sglang_metadata(info)
                        result["discovery"].append(
                            {"status": "available", "source": "sglang /get_server_info"}
                        )
                    elif deployment.discovery in ENGINE_DISCOVERY_ROUTES:
                        route = ENGINE_DISCOVERY_ROUTES[deployment.discovery]
                        info = await _read(client, origin + route, headers=version_headers)
                        reported = _engine_metadata(deployment.discovery, info, target.model)
                        result["discovery"].append(
                            {"status": "available", "source": deployment.discovery + " " + route}
                        )
                    elif deployment.discovery == "vllm":
                        version = await _read(client, origin + "/version", headers=version_headers)
                        reported = {
                            "runtime": {"engine": "vllm", "version": version.get("version")}
                        }
                        result["discovery"].append(
                            {"status": "available", "source": "vllm /version"}
                        )
                        try:
                            remaining_models = budget.when() - asyncio.get_running_loop().time()
                            async with asyncio.timeout(min(3, max(0, remaining_models / 2))):
                                info = await _read(client, models_url(target.url))
                            reported.update(_vllm_models_metadata(info, target.model))
                            result["discovery"].append(
                                {"status": "available", "source": "vllm /v1/models"}
                            )
                        except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, AttributeError, TimeoutError):
                            result["discovery"].append(
                                {"status": "unavailable", "source": "vllm /v1/models"}
                            )
                    else:
                        # Not caught below: a missing branch is a programming error, not an unavailable server.
                        raise NotImplementedError(
                            f"deployment.discovery {deployment.discovery!r} has no discovery branch")
                    for category, values in reported.items():
                        for key, value in values.items():
                            if value is not None:
                                result["fields"].setdefault(f"{category}.{key}", {})["reported"] = (
                                    _fact(value, "runtime-reported", deployment.scope, now())
                                )
                    note_fact("runtime.version", reported.get("runtime", {}).get("version"), version_headers)
                if deployment.collector_url:
                    # Separate configured collector never inherits inference credentials.
                    client.headers.clear()
                    client.cookies.clear()
                    collected_start, wall_start = clock.monotonic(), time.time()
                    export = await _read(client, deployment.collector_url)
                    collected_end, wall_end = clock.monotonic(), time.time()
                    if not isinstance(export, dict):
                        raise ValueError("Collector export must be an object")
                    if lifecycle_enabled:
                        try:
                            lifecycle, limitations = _lifecycle_snapshot(
                                export.get("scale_down_lifecycle"),
                                target, run_start, collected_start, collected_end, wall_start, wall_end)
                            result["scale_down_lifecycle"] = lifecycle
                            result["scale_down_limitations"] = limitations
                        except (ValueError, TypeError):
                            result["scale_down_limitations"] = [
                                "Lifecycle collector export is missing, invalid, unsafe, or for another target."]
                    safe = safe_metadata(export)
                    scope = export.get("scope", "configured collector; replica coverage unverified")
                    for category, values in safe.items():
                        for key, value in values.items():
                            result["fields"].setdefault(f"{category}.{key}", {})["reported"] = (
                                _fact(
                                    value,
                                    "configured-collector",
                                    scope,
                                    export.get("collected_at", now()),
                                )
                            )
                    result["discovery"].append(
                        {"status": "available", "source": "configured-collector"}
                    )
    except (httpx.HTTPError, ValueError, OSError, TimeoutError) as exc:
        logger.debug("Deployment evidence collection failed: %s", type(exc).__name__)
        result["discovery"].append({"status": "unavailable", "reason": type(exc).__name__})
        if lifecycle_enabled and "scale_down_lifecycle" not in result:
            result.setdefault("scale_down_limitations", [
                "Lifecycle collection unavailable, invalid, oversized, or timed out."])
    return _finish_snapshot(result, target, config)


def _finish_snapshot(result, target, config):
    entry = getattr(config, "_preflight_context_windows", {}).get(target.name)
    if entry and "reported" not in result["fields"].get("serving.context_limit", {}):
        source = "preflight " + entry["source"]
        result["fields"].setdefault("serving.context_limit", {})["reported"] = _fact(
            entry["value"], source, target.deployment.scope, entry["collected_at"])
        result["discovery"].append({"status": "available", "source": source})
    for row in result["fields"].values():
        if (
            "configured" in row
            and "reported" in row
            and row["configured"]["value"] != row["reported"]["value"]
        ):
            row["status"] = "conflicting"
    known = set(result["fields"])
    result["unknown_fields"] = sorted(
        f"{c}.{f}" for c, fields in CATEGORIES.items() for f in fields if f"{c}.{f}" not in known
    )
    return result


def _discovery_client(config, timeout):
    import ssl

    # Discovery can run beside inference on other targets. TLS setup is blocking.
    verify = ssl.create_default_context(cafile=config.ca_bundle) if config.ca_bundle else True
    return outbound.attach(httpx.AsyncClient(
        timeout=timeout, verify=verify, proxy=config.proxy, follow_redirects=False,
    ))


def observed_signature(snapshot):
    return {
        key: {"value": row["reported"]["value"], "scope": row["reported"]["scope"]}
        for key, row in snapshot.get("fields", {}).items()
        if "reported" in row
    }


def _comparison_launch_facts(snapshot):
    fields = snapshot.get("fields", {})
    launch = fields.get(LAUNCH_FIELD)
    if not isinstance(launch, dict):
        return snapshot, set()
    copied, masked = dict(launch), set()
    for source, fact in launch.items():
        if isinstance(fact, dict) and fact.get("value") is not None:
            value, content_masked = _safe_launch(fact["value"], structured=True)
            copied[source] = {**fact, "value": value}
            if content_masked:
                masked.add(source)
    return {**snapshot, "fields": {**fields, LAUNCH_FIELD: copied}}, masked


def deployment_diff(current, baseline):
    rows = []
    current, baseline = current or {}, baseline or {}
    old_launch = baseline.get("fields", {}).get(LAUNCH_FIELD) or {}
    new_launch = current.get("fields", {}).get(LAUNCH_FIELD) or {}
    current, current_masked = _comparison_launch_facts(current)
    baseline, baseline_masked = _comparison_launch_facts(baseline)
    # Redaction can make distinct old arguments look identical, so it cannot establish equality.
    masked_launch_change = any(
        isinstance(old_launch.get(source), dict) and isinstance(new_launch.get(source), dict)
        and old_launch[source].get("value") != new_launch[source].get("value")
        for source in current_masked | baseline_masked
    )
    fields, previous = current.get("fields", {}), baseline.get("fields", {})
    for key in sorted(set(fields) | set(previous)):
        c, b = fields.get(key), previous.get(key)

        def values(row):
            return {
                source: {k: value.get(k) for k in ("value", "provenance", "scope", "status")}
                for source, value in (row or {}).items()
                if isinstance(value, dict)
            }

        change = (
            "added"
            if b is None
            else "removed"
            if c is None
            else "changed"
            if values(c) != values(b) or (key == LAUNCH_FIELD and masked_launch_change)
            else "no_observed_change"
        )
        rows.append({"field": key, "change": change, "baseline": b, "current": c})
    changed = [r["field"] for r in rows if r["change"] != "no_observed_change"]
    intended = current.get("intended_change")
    intended_fields = intended if isinstance(intended, list) else [intended]
    launch_comparison, covered, extra_settings = compare_launch_settings(
        current, baseline, intended_fields, LAUNCH_FLAGS, masked_launch_change=masked_launch_change)
    return {
        "fields": rows,
        "unknown_baseline": not bool(baseline),
        "unknown_fields": sorted(
            set(current.get("unknown_fields", [])) | set(baseline.get("unknown_fields", []))
        ),
        "continuity": {
            "baseline": baseline.get("continuity", "unverified"),
            "current": current.get("continuity", "unverified"),
        },
        "intended_change": intended,
        "confounded": bool(intended and (extra_settings or any(
            f not in intended_fields and f not in covered for f in changed))),
        "launch_comparison": launch_comparison,
        "interpretation": "Changes are investigation context, not evidence of causality. Missing/stale/unobserved fields cannot establish unchanged configuration.",
    }


def placement_comparison(current, baseline):
    """Both sides' placement records; memory differs only for the same source, measure and device."""
    current = current if isinstance(current, dict) else None
    baseline = baseline if isinstance(baseline, dict) else None
    if not (placement_visible(current) or placement_visible(baseline)):
        return None
    observed = bool(current and baseline and current.get("state") == baseline.get("state") == "observed")
    measured = bool(current and baseline and {current.get("state"), baseline.get("state")} <= {"observed", "partial"})
    memory, note = [], None
    if measured and current.get("source") == baseline.get("source"):
        unidentified = False

        def readings(record):
            nonlocal unidentified
            rows = record.get("memory") or []
            identified = [row for row in rows if row.get("identified") is not False]
            unidentified = unidentified or len(identified) < len(rows)
            return identified, Counter((row.get("measure"), row.get("device")) for row in identified)
        old_rows, old_counts = readings(baseline)
        new_rows, new_counts = readings(current)
        # A repeated (measure, device) key has no worker identity: pairing by position would invent differences.
        old = {key: row.get("bytes") for row in old_rows
               if old_counts[key := (row.get("measure"), row.get("device"))] == 1}
        for row in new_rows:
            key = (row.get("measure"), row.get("device"))
            if new_counts[key] == 1 and key in old:
                memory.append({"measure": key[0], "device": key[1], "baseline": old[key],
                               "current": row.get("bytes"), "difference": row.get("bytes") - old[key]})
        if unidentified or any(count > 1 for count in (*old_counts.values(), *new_counts.values())):
            note = "Memory readings without a worker identity are not compared."
    elif measured:
        note = "Memory values come from different sources and are not compared."
    return {"baseline": baseline, "current": current,
            "changed": (baseline.get("placement") != current.get("placement")
                        or baseline.get("gpu_share") != current.get("gpu_share")) if observed else None,
            "memory": memory, "memory_note": note,
            "interpretation": "Placement is a runtime observation; it does not change the comparison outcome."}


def fixture_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def safe_config(config):
    """Persist secret reference names, never their values or arbitrary launch inputs."""
    result = dict(without_pack_images(config))
    options = config.get("request_options", {})
    if config.get("request_source") == "request_pack":
        from .models import validate_pack_options
        validate_pack_options(options)
        result["request_options"] = options
    else:
        result["request_options"] = sanitize(options)
    result["targets"] = []
    for original in config.get("targets", []):
        target = dict(original)
        target["identity"] = sanitize(target.get("identity", {}))
        if target.get("restart_command"):
            target["restart_command"] = safe_launch(target["restart_command"])
        deployment = dict(target.get("deployment", {}))
        for category in (*CATEGORIES, "extension"):
            deployment[category] = safe_metadata(deployment).get(category, {})
        if deployment.get("launch_command"):
            deployment["launch_command"] = safe_launch(deployment["launch_command"])
        for key in ("scope", "collected_at", "intended_change", "metadata_file", "collector_url"):
            deployment[key] = sanitize(deployment.get(key))
        target["deployment"] = deployment
        result["targets"].append(target)
    return result
