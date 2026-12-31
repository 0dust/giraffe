"""Shared on-disk and in-process contracts. No server or database is required."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from decimal import Decimal, ROUND_FLOOR
from fractions import Fraction
from functools import cache, cached_property
import math
import re
import sys
from typing import Annotated, Any, Literal, get_args, get_origin
from urllib.parse import SplitResult, urlsplit

from typing_extensions import TypedDict

from pydantic_core import PydanticCustomError
from pydantic import AfterValidator, BeforeValidator, TypeAdapter, ValidationError, StrictInt, field_validator, BaseModel, ConfigDict, Field, PrivateAttr, SecretStr, StrictBool, ValidationInfo, field_serializer, model_serializer, model_validator, computed_field


from . import __version__, states
from .message_content import accepted_content, image_count, images_omitted, without_images
from .caps import (MAX_SIMULTANEOUS_REQUESTS, MAX_ARRIVAL_REQUESTS, MAX_BURST_SIZE,
                   MAX_TRAFFIC_RATE, MAX_STAGES,
                   MAX_STAGE_SECONDS, MAX_SESSIONS, MAX_SIMULATED_USERS,
                   MAX_SESSION_TURNS, MAX_SESSION_TURN_CHARS, MAX_TOOL_CONFIG_BYTES, MAX_TOOL_RESULT_BYTES,
                   MAX_STORED_TOOL_CALLS, MAX_TOOL_CALLS, MAX_TOOL_NAME_CHARS, MAX_DEPLOYMENT_SCOPE_CHARS, MAX_PLANNED_ARRIVALS, MAX_REQUEST_PACK_BYTES, MAX_REQUEST_PACK_CASES,
                    MAX_FORBIDDEN_TEXTS, MAX_FORBIDDEN_TEXT_CHARS,
                    MAX_SANITIZE_ITEMS, MAX_SANITIZE_STRING_CHARS, MAX_METRICS_LABEL_CHARS,
                    MAX_SERVER_MESSAGE_CHARS)


Status = Literal["pass", "fail", "inconclusive", "skipped", "blocked"]
# Public display names have one source; compatibility imports share this object.
CHECK_NAMES = {
    "access": "Endpoint response",
    "serving": "Response validity",
    "first_output": "First answer",
    "generation": "Generation",
    "load": "Load test",
    "scale_down": "Scale-down continuity",
    "context": "Context recall",
    "correctness": "Answer correctness",
    "json": "JSON correctness",
    "cancellation": "Cancellation & timeouts",
    "recovery": "Recovery after load",
    "gpu": "GPU metrics",
    "prefix": "Prompt cache evidence",
    "prefill": "Prompt processing speed",
    "sessions": "Concurrent conversations",
    "multi_user": "Multi-user",
    "gateway_access": "Gateway access policy",
    "gateway_policy": "Gateway quotas & priorities",
    "gateway_attribution": "Gateway usage attribution",
    "consistency": "Answer consistency",
    "tools": "Tool-call correctness",
}
CATALOGUE_NAMES = INTERNAL_CHECK_NAMES = CHECK_NAMES
PLACEMENT_TITLE = "Expected placement"


def planned_results(checks, expected_placement) -> dict[str, str]:
    """ID and title of every result a target owes: its checks, then the placement it declares."""
    names = {check: CHECK_NAMES.get(check, check) for check in checks}
    return names | {states.CHECK_ID_PLACEMENT: PLACEMENT_TITLE} if expected_placement else names


# These checks compare their own declared workload and evidence.
SHARED_BASELINE_EXCLUDED_WORKLOADS = frozenset({"gateway_access", "gateway_attribution", "gateway_policy"})
CORE_CHECKS = ("access", "serving", "first_output", "generation", "load", "context",
               "correctness", "json", "cancellation", "recovery", "gpu", "scale_down")
DEFAULT_CHECKS = ("access", "serving", "correctness", "first_output")


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PersistedModel(Model):
    """Saved evidence tolerates fields introduced by other Giraffe versions."""
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


CURRENT_SCHEMA = "8"
SUPPORTED_SCHEMAS = frozenset({CURRENT_SCHEMA})
# Every report schema an earlier Giraffe wrote; matched as text, never parsed as a number.
EARLIER_SCHEMAS = frozenset({"1", "2", "3", "4", "5", "6", "7"})


def _schema_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    # Schema integers are tiny; skip str() on huge ones (it raises past Python's digit limit).
    return str(value) if type(value) is int and -10 ** 6 < value < 10 ** 6 else None


def is_supported_schema(value: Any) -> bool:
    return _schema_text(value) in SUPPORTED_SCHEMAS


def report_schema_error(value: Any) -> str | None:
    """Reports from other schemas are not migrated; older runs must be rerun."""
    if is_supported_schema(value):
        return None
    if _schema_text(value) in EARLIER_SCHEMAS:
        return f"This run was saved by an older Giraffe (report schema {value}); rerun it."
    try:
        shown = str(value)
    except (ValueError, RecursionError):  # Oversized integer or deeply nested value.
        shown = "an oversized integer"
    if len(shown) > 32:
        shown = shown[:32] + "…"
    return f"Unsupported report schema version: {shown}"


class CleanupCriteria(Model):
    older_than_days: int | None = Field(default=None, ge=0, strict=True)
    keep_latest: int | None = Field(default=None, ge=0, strict=True)
    max_total_bytes: int | None = Field(default=None, strict=True, json_schema_extra={"minimum": 1})

    @field_validator("max_total_bytes")
    @classmethod
    def positive_total(cls, value):
        if value is not None and value <= 0:
            raise ValueError("Cleanup max total must be greater than 0; use --older-than 0 to remove all unprotected runs")
        return value


class Deployment(Model):
    # Explicit categories; arbitrary imports are filtered by deployment.py.
    model: dict[str, Any] = Field(default_factory=dict)
    runtime: dict[str, Any] = Field(default_factory=dict)
    serving: dict[str, Any] = Field(default_factory=dict)
    backend: dict[str, Any] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)
    software: dict[str, Any] = Field(default_factory=dict)
    extension: dict[str, Any] = Field(default_factory=dict)
    scope: str = Field(default="configured endpoint; other replicas unverified", max_length=MAX_DEPLOYMENT_SCOPE_CHARS)
    collected_at: str | None = None
    metadata_file: str | None = None
    launch_command: str | list[str] | None = None
    discovery: Literal["none", "ollama", "vllm", "sglang", "llamacpp", "tensorrt-llm", "lmdeploy", "tgi"] = "none"
    expected_placement: Literal["gpu", "partial", "cpu"] | None = Field(default=None, description=(
        "Where the runtime must report the tested model: gpu needs the entire model on GPU; partial needs any amount "
        "on GPU, and full GPU also passes; cpu needs CPU only. Verifiable only with Ollama and with llama.cpp's "
        "router started with --models-memory-margin. llama.cpp normally keeps some weights on the host, so use "
        "partial there."))
    collector_url: str | None = None
    intended_change: str | Annotated[
        list[Annotated[str, Field(min_length=1, max_length=MAX_SANITIZE_STRING_CHARS)]],
        Field(min_length=1, max_length=MAX_SANITIZE_ITEMS),
    ] | None = None

    @model_serializer(mode="wrap")
    def serialize_optional_settings(self, handler):
        result = handler(self)
        if self.expected_placement is None:
            result.pop("expected_placement", None)
        return result

    @model_validator(mode="after")
    def placement_needs_a_source(self) -> Deployment:
        if self.expected_placement is not None and self.discovery == "none":
            raise ValueError("Expected model placement needs a model server that reports it: choose Ollama or llama.cpp "
                             "(deployment.discovery, --runtime-discovery ollama or llamacpp).")
        return self


class Prefix(Model):
    prefix_chars: int = Field(default=8192, ge=32, le=65536)
    repeats: int = Field(default=6, ge=2, le=100)
    history_turns: int = Field(default=3, ge=2, le=32)


class Prefill(Model):
    input_tokens: list[Annotated[StrictInt, Field(ge=1024, le=262144)]] = Field(
        default_factory=lambda: [2048, 8192], min_length=1, max_length=8,
        description="Prompt lengths to measure, in tokens counted by the selected tokenizer; strictly increasing.")
    cold_repeats: StrictInt = Field(default=5, ge=1, le=20,
        description="Requests with a fresh opening line per length; one exact repeat of the last follows.")
    max_tokens: StrictInt = Field(default=8, ge=1, le=256, description="Output cap per request.")

    @field_validator("input_tokens")
    @classmethod
    def increasing(cls, values):
        if any(later <= earlier for earlier, later in zip(values, values[1:])):
            raise ValueError("List each prompt length once, in increasing order.")
        return values


SIZES = ("short", "medium", "long")
SHAPES = tuple(f"{a}_{b}" for a in SIZES for b in SIZES)


def load_shape_label(shape):
    a, b = shape.split("_")
    return f"{a.capitalize()} input → {b.capitalize()} output"


def load_validation_error(fields, message, values=None, actions=None):
    raise ValidationError.from_exception_data("Load test", [{
        "type": PydanticCustomError("load_test", message, {"fields": fields,
            **({"values": values} if values is not None else {}), **({"actions": actions} if actions is not None else {})}),
        "loc": tuple(fields[0].split(".")), "input": None}])


class LoadSize(Model):
    input_tokens: StrictInt = Field(ge=1, le=131072)
    output_tokens: StrictInt = Field(ge=1, le=65536)


class DataProfile(Model):
    short: LoadSize = Field(default_factory=lambda: LoadSize(input_tokens=128, output_tokens=32))
    medium: LoadSize = Field(default_factory=lambda: LoadSize(input_tokens=512, output_tokens=64))
    long: LoadSize = Field(default_factory=lambda: LoadSize(input_tokens=2048, output_tokens=128))

    @model_validator(mode="after")
    def ordered(self):
        for field in ("input_tokens", "output_tokens"):
            for previous, size in zip(SIZES, SIZES[1:]):
                if getattr(getattr(self, size), field) < getattr(getattr(self, previous), field):
                    label = "input target" if field == "input_tokens" else "output cap"
                    load_validation_error([f"{size}.{field}"], f"{size.capitalize()} {label} must be at least the {previous.capitalize()} {label} ({getattr(getattr(self, previous), field)} tokens).")
        return self


class LoadCombinations(Model):
    enabled: bool = True
    selected: list[str] = Field(default_factory=lambda: ["short_short", "long_short", "short_long"])

    @field_validator("selected")
    @classmethod
    def valid_shapes(cls, values):
        if len(values) != len(set(values)) or set(values) - set(SHAPES):
            raise ValueError("Choose each input/output combination at most once, using Short, Medium or Long sizes.")
        return values

    @model_validator(mode="after")
    def nonempty(self):
        if self.enabled and not self.selected:
            load_validation_error(["selected"], "Select at least one input/output combination.")
        return self


class LoadTestProfile(DataProfile):
    short: LoadSize = Field(default_factory=lambda: LoadSize(input_tokens=128, output_tokens=64))
    medium: LoadSize = Field(default_factory=lambda: LoadSize(input_tokens=512, output_tokens=256))
    long: LoadSize = Field(default_factory=lambda: LoadSize(input_tokens=2048, output_tokens=512))

    @model_validator(mode="after")
    def strictly_increasing(self):
        for field in ("input_tokens", "output_tokens"):
            for previous, size in zip(SIZES, SIZES[1:]):
                if getattr(getattr(self, size), field) <= getattr(getattr(self, previous), field):
                    load_validation_error([f"{size}.{field}"], "Use increasing Short, Medium and Long token sizes.")
        return self


class MixedTraffic(Model):
    enabled: bool = False
    selected: list[Literal[*SHAPES]] = Field(default_factory=lambda: list(SHAPES))
    share_mode: Literal["equal", "custom"] = "equal"
    shares: dict[Literal[*SHAPES], float] = Field(default_factory=lambda: {s: 12 if i == 8 else 11 for i,s in enumerate(SHAPES)})

    @model_validator(mode="after")
    def selections(self):
        if self.enabled:
            if len(set(self.selected)) < 2 or len(set(self.selected)) != len(self.selected):
                load_validation_error(["selected"], "Select at least two distinct request types for mixed traffic.")
            if self.share_mode == "custom" and (any(self.shares.get(s, 0) <= 0 or self.shares.get(s, 0) > 100 for s in self.selected)
                    or sum(Decimal(str(self.shares.get(s, 0))) for s in self.selected) != Decimal(100)):
                load_validation_error(["shares", "share_mode"], "Give each selected mix type a positive share, totaling exactly 100%.")
        return self

    def weights(self):
        return {s: 100 / len(self.selected) if self.share_mode == "equal" else self.shares[s] for s in self.selected}


class StreamInterference(Model):
    enabled: bool = False
    mode: Literal["long_input_during_short", "short_during_long"] = "long_input_during_short"
    trigger: Literal["streaming_started", "after_five_chunks"] = "streaming_started"
    max_slowdown: float = Field(default=1.5, gt=1)


class TokenStress(Model):
    enabled: bool = False
    cases: list[Literal["long_short", "short_long", "long_long"]] = Field(default_factory=lambda: ["long_short", "short_long", "long_long"])
    min_output_percent: float = Field(default=80, ge=1, le=100)

    @model_validator(mode="after")
    def selected_cases(self):
        if self.enabled and (not self.cases or len(set(self.cases)) != len(self.cases)):
            load_validation_error(["cases"], "Select at least one distinct token-stress case.")
        return self


class LoadWorkloads(Model):
    combinations: LoadCombinations = Field(default_factory=LoadCombinations)
    mixed: MixedTraffic = Field(default_factory=MixedTraffic)
    interference: StreamInterference = Field(default_factory=StreamInterference)
    stress: TokenStress = Field(default_factory=TokenStress)


class PatternToggle(Model):
    enabled: bool = False


class ConcurrentPattern(Model):
    enabled: bool = True
    levels: list[Annotated[StrictInt, Field(ge=1, le=MAX_SIMULTANEOUS_REQUESTS)]] = Field(default_factory=lambda: [1, 4], min_length=1, max_length=MAX_STAGES)

    @field_validator("levels")
    @classmethod
    def increasing(cls, values):
        if any(a >= b for a, b in zip(values, values[1:])):
            raise ValueError("Enter positive, increasing whole-number levels.")
        return values


class PoissonPattern(PatternToggle):
    seed: StrictInt = Field(default=42, ge=0, le=2**53 - 1)


class BurstPattern(PatternToggle):
    size: StrictInt = Field(default=32, ge=1, le=MAX_BURST_SIZE)
    first_seconds: float = Field(default=10, ge=0)
    gap_seconds: float = Field(default=10, gt=0)


class LoadPatterns(Model):
    concurrent: ConcurrentPattern = Field(default_factory=ConcurrentPattern)
    constant: PatternToggle = Field(default_factory=lambda: PatternToggle(enabled=True))
    poisson: PoissonPattern = Field(default_factory=PoissonPattern)
    rates: list[Annotated[float, Field(gt=0, le=MAX_TRAFFIC_RATE)]] = Field(default_factory=lambda: [1, 2], min_length=1, max_length=MAX_STAGES)
    bursts: BurstPattern = Field(default_factory=BurstPattern)

    @field_validator("rates")
    @classmethod
    def increasing(cls, values):
        if any(a >= b for a, b in zip(values, values[1:])):
            raise ValueError("Enter positive, increasing rates.")
        return values


REMOVED_TARGET_SETTINGS = {"restart_script": "'restart_script' was removed; "
                                             "to use cold start, set restart_command for this endpoint."}
REMOVED_SCHEDULE_SETTINGS = {"finish_seconds": "'finish_seconds' was removed; there is no replacement: "
                                               "each request finishes or reaches its own timeout."}


class LoadWindow(Model):
    duration_seconds: StrictInt = Field(default=15, ge=1, le=MAX_STAGE_SECONDS)

    @model_validator(mode="before")
    @classmethod
    def reject_removed_settings(cls, value):
        return reject_removed_keys(value, REMOVED_SCHEDULE_SETTINGS)


class ResponseCriteria(Model):
    max_first_answer_ms: float | None = Field(default=2000, gt=0)
    max_completion_ms: float | None = Field(default=30000, gt=0)
    max_error_percent: float = Field(default=0, ge=0, le=100)
    min_correct_percent: float = Field(default=100, ge=0, le=100)
    max_stream_pause_ms: float | None = Field(default=None, gt=0)
    min_generation_tokens_per_second: float | None = Field(default=None, gt=0)
    min_valid_responses: StrictInt = Field(default=5, ge=1)

    def timing_limits(self):
        return Limits(first_output_ms=self.max_first_answer_ms, latency_ms=self.max_completion_ms,
                      stream_gap_ms=self.max_stream_pause_ms, min_output_tokens_per_second=self.min_generation_tokens_per_second)


class LoadTestSettings(Model):
    profile: LoadTestProfile = Field(default_factory=LoadTestProfile)
    workloads: LoadWorkloads = Field(default_factory=LoadWorkloads)
    patterns: LoadPatterns = Field(default_factory=LoadPatterns)
    schedule: LoadWindow = Field(default_factory=LoadWindow)
    request_timeout_seconds: float = Field(default=300, gt=0)
    pass_criteria: ResponseCriteria = Field(default_factory=ResponseCriteria)

    @model_validator(mode="before")
    @classmethod
    def sparse_profile(cls, value):
        if isinstance(value, dict) and isinstance(value.get("profile"), dict):
            defaults = LoadTestProfile().model_dump()
            value = {**value, "profile": {size: {**defaults.get(size, {}), **dimensions} if isinstance(dimensions, dict) else dimensions for size,dimensions in value["profile"].items()}}
        return value

    # Calibration remains an internal generator policy, not duplicate UI controls.
    @property
    def calibration_attempts(self):
        return 3

    @property
    def input_token_tolerance(self):
        return .1

    @model_validator(mode="after")
    def selected_work(self):
        w, p = self.workloads, self.patterns
        if not any(getattr(w, k).enabled for k in ("combinations", "mixed", "stress", "interference")):
            load_validation_error(["workloads.combinations.enabled"], "Select at least one workload.")
        standard = any(getattr(w, k).enabled for k in ("combinations", "mixed", "stress"))
        if standard and not any(getattr(p, k).enabled for k in ("concurrent", "constant", "poisson", "bursts")):
            load_validation_error(["patterns.constant.enabled"], "Select a traffic pattern for the selected workloads.")
        if w.interference.enabled and not any(n >= 2 for n in p.concurrent.levels):
            load_validation_error(["patterns.concurrent.levels"], "The long-input / short-answer test needs a concurrency level of at least 2.")
        if standard and p.bursts.enabled and p.bursts.first_seconds >= self.schedule.duration_seconds:
            load_validation_error(["patterns.bursts.first_seconds", "schedule.duration_seconds"], "The first burst must start before the sending window ends.")
        return self


def scheduled_multi_user_slots(config) -> int:
    """Return the local slot limit for a scheduled multi-user window."""
    return config.concurrency or config.inherited_concurrency(config.default_concurrency)


def required_concurrency(config) -> dict[str, Any]:
    """Conservative simultaneous target-request peak, independent of suite limits."""
    by_check = {}
    for check in config.checks:
        peak = 1
        if check in {"correctness", "json", "recovery"}:
            peak = config.effective_check(check)["concurrency"]
        elif check == "multi_user":
            scenarios = set(config.multi_user.scenarios)
            scheduled = {"arrivals", "recovery"}
            if scenarios - scheduled:
                peak = max(config.multi_user.levels)
            if scenarios & scheduled:
                peak = max(peak, scheduled_multi_user_slots(config))
        elif check == "gateway_policy":
            peak = len(config.gateway_policy.users) if config.gateway_policy and config.gateway_policy.supported else 0
        elif check == "sessions":
            peak = min(config.sessions.concurrency, config.sessions.sessions)
        elif check == "consistency":
            peak = max([1, *config.consistency.levels])
        elif check == "scale_down" and config.scale_down:
            peak = config.scale_down.concurrency
        elif check == "load":
            from giraffe.load_test import required_slots
            peak = required_slots(config)
        by_check[check] = peak
    per_target = max(by_check.values(), default=1)
    return {"per_target_peak": per_target,
            "peak": per_target * (len(config.targets) if config.overlap_models else 1),
            "by_check": by_check}


class SessionDistribution(Model):
    """A finite distribution; omitted weights give every value equal probability."""

    values: list[Annotated[float, Field(strict=True, ge=0, le=131072)]] = Field(min_length=1, max_length=64)
    weights: list[Annotated[float, Field(strict=True, ge=0, le=10000)]] | None = Field(default=None, min_length=1, max_length=64)

    @model_validator(mode="after")
    def valid_weights(self):
        if self.weights is not None and (len(self.weights) != len(self.values) or not any(self.weights)):
            raise ValueError("distribution weights must match the values and include a positive weight")
        return self


class MultiUserCriteria(Model):
    max_first_answer_ms: float | None = Field(default=None, gt=0)
    max_completion_ms: float | None = Field(default=None, gt=0)
    max_error_percent: float | None = Field(default=0, ge=0, le=100)
    min_output_tokens_per_second: float | None = Field(default=None, gt=0)
    max_throughput_ratio: float | None = Field(default=None, ge=1)
    min_samples: StrictInt = Field(default=1, ge=1)


class GatewayPolicyUser(Model):
    identity: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    requests: StrictInt = Field(ge=1, le=100)
    rpm: StrictInt = Field(ge=1, le=1000000)
    priority: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


class GatewayPolicy(Model):
    auth_header: str = Field(default="Authorization", pattern=r"^[A-Za-z][A-Za-z0-9-]{0,63}$")
    gateway: str = Field(default="litellm", min_length=1, max_length=64)
    capability: str = Field(default="key_rpm", min_length=1, max_length=64)
    gateway_version: str | None = Field(default=None, max_length=64)
    affected_identity: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    users: list[GatewayPolicyUser] = Field(min_length=2, max_length=8)
    duration_seconds: float = Field(default=15, gt=0, le=55)
    interval_seconds: float = Field(default=.1, ge=.001, le=10)
    max_output_tokens: StrictInt = Field(default=16, ge=1, le=256)
    window_state: Literal["unknown", "isolated_fresh", "isolated_fresh_single_counter"] = "unknown"
    model_rpm: StrictInt | None = Field(default=None, ge=1, le=1000000)
    saturation_threshold: float | None = Field(default=None, ge=0, le=1)
    saturation_cache_seconds: float | None = Field(default=None, ge=0, le=60)
    named_reservations_confirmed: StrictBool = False

    @property
    def supported(self) -> bool:
        return self.gateway == "litellm" and self.capability in {"key_rpm", "priority_rpm"}

    @property
    def custom_key_header(self) -> str | None:
        return None if self.auth_header.lower() == "authorization" else self.auth_header

    @model_validator(mode="after")
    def valid_policy(self):
        aliases = [user.identity for user in self.users]
        if len(set(aliases)) != len(aliases) or self.affected_identity not in aliases:
            raise ValueError("Policy users must be distinct and include the affected identity")
        if not self.supported:
            return self
        if any(user.requests > user.rpm for user in self.users if user.identity != self.affected_identity):
            raise ValueError("Peer offered request caps must stay within their declared RPM")
        if self.capability == "priority_rpm":
            tiers = [user.priority for user in self.users]
            if None in tiers or len(set(tiers)) != len(tiers):
                raise ValueError("Priority probes require a distinct declared tier for each identity")
            if any(value is None for value in (self.model_rpm, self.saturation_threshold, self.saturation_cache_seconds)):
                raise ValueError("Declare model RPM, saturation threshold and saturation cache seconds")
            if sum(user.rpm for user in self.users) > self.model_rpm:
                raise ValueError("Reserved RPM shares must not exceed model RPM")
        return self


class SessionSampling(Model):
    seed: StrictInt = Field(default=42, ge=0, le=2**32 - 1)
    think_time_seconds: SessionDistribution | None = None
    input_tokens: SessionDistribution | None = None
    output_tokens: SessionDistribution | None = None
    turn_count: SessionDistribution | None = None

    @field_validator("think_time_seconds", "input_tokens", "output_tokens", "turn_count")
    @classmethod
    def valid_range(cls, distribution, info: ValidationInfo):
        field = info.field_name
        minimum, maximum = {"think_time_seconds": (0, 60), "input_tokens": (1, 131072),
                            "output_tokens": (1, 65536), "turn_count": (2, MAX_SESSION_TURNS)}[field]
        if distribution and any(not minimum <= value <= maximum or
                (field != "think_time_seconds" and not value.is_integer()) for value in distribution.values):
            unit = "numbers" if field == "think_time_seconds" else "whole numbers"
            raise ValueError(f"{field} values must be {unit} from {minimum} to {maximum}")
        return distribution


class SessionWorkload(Model):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    weight: float = Field(default=1, gt=0, le=10000)
    turns: list[Annotated[str, Field(min_length=1, max_length=MAX_SESSION_TURN_CHARS)]] = Field(min_length=2, max_length=MAX_SESSION_TURNS)
    max_tokens: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def bounded_turns(self):
        if any(not turn.strip() or len(turn) > MAX_SESSION_TURN_CHARS for turn in self.turns):
            raise ValueError(f"workloads need non-empty user turns of at most {MAX_SESSION_TURN_CHARS} characters")
        return self


@cache
def _builtin_session_settings() -> tuple[tuple[str, ...], tuple[SessionWorkload, ...]]:
    from .question_data import data

    source = data("sessions.json")
    defaults = SessionWorkload(name="default", turns=source["turns"])
    presets = tuple(SessionWorkload.model_validate(item) for item in source["workloads"])
    if len({preset.name for preset in presets}) != len(presets):
        raise ValueError("Built-in session preset names must be unique")
    return tuple(defaults.turns), presets


def session_workload_presets() -> list[SessionWorkload]:
    return [preset.model_copy(deep=True) for preset in _builtin_session_settings()[1]]


def _default_session_turns() -> list[str]:
    return list(_builtin_session_settings()[0])


class ConversationSettings(Model):
    profile: Literal["correctness", "performance"] = "correctness"
    modes: list[Literal["fixed", "live"]] = Field(default_factory=lambda: ["fixed", "live"])
    turns: list[Annotated[str, Field(min_length=1, max_length=MAX_SESSION_TURN_CHARS)]] = Field(
        min_length=2, max_length=MAX_SESSION_TURNS, default_factory=_default_session_turns)
    saved_answers: list[str] = Field(default_factory=list,
        description="Retained for config compatibility; seeded name-recall histories use the session name at every turn.")
    delay_seconds: float = Field(default=0, ge=0, le=60)
    max_tokens: int = Field(default=32, ge=1)
    # Non-empty workloads select live performance conversations. Empty retains
    # the existing fixed/live exact-repeat correctness test and its saved config.
    workloads: list[SessionWorkload] = Field(default_factory=list, max_length=16)
    sampling: SessionSampling | None = None
    # Stop rather than inventing an answer or silently cropping required history.
    failure_policy: Literal["stop"] = "stop"

    @model_validator(mode="after")
    def valid_session(self):
        if self.sampling is not None and self.profile != "performance" and any(
                getattr(self.sampling, field) is not None for field in ("input_tokens", "output_tokens", "turn_count")):
            raise ValueError("input, output and turn-count sampling require the performance profile; pause sampling supports both profiles")
        if self.profile == "performance":
            if not self.workloads:
                raise ValueError("select at least one performance workload")
            if self.modes != ["live"]:
                raise ValueError("mixed performance workloads require modes: [live]")
            names = [workload.name for workload in self.workloads]
            if len(names) != len(set(names)):
                raise ValueError("session workload names must be unique")
            if self.sampling and self.sampling.turn_count and any(
                    max(self.sampling.turn_count.values) > len(workload.turns) for workload in self.workloads):
                raise ValueError("sampled turn counts cannot exceed the configured turns in any selected task; add turns or lower the sampled counts")
        if not self.modes or len(set(self.modes)) != len(self.modes):
            raise ValueError("select distinct fixed/live session modes")
        if not 2 <= len(self.turns) <= MAX_SESSION_TURNS or any(not t.strip() or len(t) > MAX_SESSION_TURN_CHARS for t in self.turns):
            raise ValueError(f"sessions need 2..{MAX_SESSION_TURNS} non-empty bounded user turns")
        return self


class Sessions(ConversationSettings):
    sessions: int = Field(default=5, ge=1, le=MAX_SESSIONS)
    concurrency: int = Field(default=2, ge=1, le=MAX_SIMULTANEOUS_REQUESTS)


class MultiUserNeighbors(Model):
    heavy_user_ids: list[str] | None = Field(default=None, min_length=1, max_length=31)
    heavy_user_count: StrictInt = Field(default=1, ge=1, le=31)
    heavy_profiles: list[Literal["long_short", "short_long", "long_long"]] = Field(
        default_factory=lambda: ["long_short", "short_long"], min_length=1, max_length=3)
    triggers: list[Literal["before_output", "during_stream"]] = Field(
        default_factory=lambda: ["before_output", "during_stream"], min_length=1, max_length=2)
    max_slowdown: float | None = Field(default=None, ge=1)


class MultiUserCancellation(Model):
    user_id: str = "user-01"
    cancel_after_chunks: StrictInt = Field(default=5, ge=1, le=1000)


class MultiUserBurst(Model):
    user_id: str = "user-01"
    at_seconds: float = Field(default=1, ge=0, le=MAX_STAGE_SECONDS)
    requests: StrictInt = Field(default=5, ge=1, le=MAX_BURST_SIZE)
    spacing_seconds: float = Field(default=0, ge=0, le=MAX_STAGE_SECONDS)

    def offer_offset(self, index: int) -> float:
        return float(Fraction(str(self.at_seconds)) + index * Fraction(str(self.spacing_seconds)))


def _steady_offer_count(duration: float, activation: float, rate: float) -> int:
    # Count integer indices with activation + index / rate strictly before duration.
    start = Fraction(str(activation))
    frequency = Fraction(str(rate))
    count = math.ceil((Fraction(str(duration)) - start) * frequency)
    # The scheduled offset must still be inside the window after conversion to float.
    if count > 0 and float(start + (count - 1) / frequency) >= duration:
        return count - 1
    return count


class MultiUserArrivals(Model):
    requests_per_second: float = Field(default=1, gt=0, le=1000)
    activations: dict[str, Annotated[float, Field(ge=0, le=MAX_STAGE_SECONDS)]] = Field(default_factory=dict, max_length=32)
    bursts: list[MultiUserBurst] = Field(default_factory=list, max_length=32)

    def offer_count(self, duration: float, population: int) -> int:
        steady = sum(_steady_offer_count(duration, self.activations.get(f"user-{index + 1:02d}", 0),
                                        self.requests_per_second) for index in range(population))
        return steady + sum(burst.requests for burst in self.bursts)


class MultiUserRecovery(Model):
    control_seconds: float = Field(default=5, gt=0, le=MAX_STAGE_SECONDS)
    sustained_seconds: float = Field(default=15, gt=0, le=MAX_STAGE_SECONDS)
    lighter_seconds: float = Field(default=5, gt=0, le=MAX_STAGE_SECONDS)
    sustained_requests_per_second: float = Field(default=2, gt=0, le=1000)
    lighter_requests_per_second: float = Field(default=.5, gt=0, le=1000)
    max_slowdown: float | None = Field(default=None, ge=1)


class MultiUser(Model):
    scenarios: list[Literal["repeated_requests", "noisy_neighbors", "cancellation", "arrivals", "recovery"]] = Field(
        default_factory=lambda: ["repeated_requests"], min_length=1, max_length=5)
    arrivals: MultiUserArrivals = Field(default_factory=MultiUserArrivals)
    recovery: MultiUserRecovery = Field(default_factory=MultiUserRecovery)
    noisy_neighbors: MultiUserNeighbors = Field(default_factory=MultiUserNeighbors)
    cancellation: MultiUserCancellation = Field(default_factory=MultiUserCancellation)
    levels: list[Annotated[StrictInt, Field(ge=1, le=MAX_SIMULATED_USERS)]] = Field(
        default_factory=lambda: [1, 5, 20], min_length=1, max_length=MAX_SIMULATED_USERS)
    profile: LoadTestProfile = Field(default_factory=LoadTestProfile)
    shapes: list[Literal[*SHAPES]] = Field(default_factory=lambda: ["short_short"], min_length=1, max_length=9)
    seed: StrictInt = Field(default=42, ge=0, le=2**32 - 1)
    think_time_seconds: SessionDistribution = Field(default_factory=lambda: SessionDistribution(values=[0]))
    warmup_seconds: float = Field(default=0, ge=0, le=MAX_STAGE_SECONDS)
    duration_seconds: float = Field(default=15, gt=0, le=MAX_STAGE_SECONDS)
    conversations: ConversationSettings | None = None
    fairness_tolerance_percent: float = Field(default=10, ge=0, le=100)
    pass_criteria: MultiUserCriteria = Field(default_factory=MultiUserCriteria)

    @model_validator(mode="after")
    def valid_population(self):
        if len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("multi-user scenarios must be distinct")
        if self.conversations and self.scenarios != ["repeated_requests"]:
            raise ValueError("conversation users support the repeated_requests scenario")
        if set(self.scenarios) & {"noisy_neighbors", "cancellation", "recovery"} and min(self.levels) < 2:
            raise ValueError("noisy neighbors, cancellation and recovery require at least two users at every level")
        ids = {f"user-{index + 1:02d}" for index in range(min(self.levels))}
        if "arrivals" in self.scenarios:
            arrivals = self.arrivals
            if not set(arrivals.activations) <= ids or any(b.user_id not in ids for b in arrivals.bursts):
                raise ValueError("arrival and burst user IDs must exist at every population level")
            if any(at >= self.duration_seconds for at in arrivals.activations.values()):
                raise ValueError("user activations must precede the arrival window end")
            if any(b.at_seconds < arrivals.activations.get(b.user_id, 0)
                   or b.offer_offset(b.requests - 1) >= self.duration_seconds for b in arrivals.bursts):
                raise ValueError("every burst must fall after its user activation and before the window end")
            if arrivals.offer_count(self.duration_seconds, max(self.levels)) > MAX_PLANNED_ARRIVALS:
                raise ValueError("multi-user arrival schedule exceeds the finite offer bound")
        if "recovery" in self.scenarios:
            recovery = self.recovery
            if recovery.lighter_requests_per_second >= recovery.sustained_requests_per_second:
                raise ValueError("recovery traffic must be lighter than sustained traffic")
            if any(_steady_offer_count(seconds, 0, rate)*max(self.levels) > MAX_PLANNED_ARRIVALS for seconds, rate in (
                    (recovery.control_seconds, recovery.lighter_requests_per_second),
                    (recovery.sustained_seconds, recovery.sustained_requests_per_second),
                    (recovery.lighter_seconds, recovery.lighter_requests_per_second))):
                raise ValueError("multi-user recovery schedule exceeds the finite offer bound")
        if "cancellation" in self.scenarios and self.cancellation.user_id not in ids:
            raise ValueError("the cancellation user must exist at every population level")
        if "noisy_neighbors" in self.scenarios:
            heavy = self.noisy_neighbors
            if heavy.heavy_user_ids is not None:
                if len(set(heavy.heavy_user_ids)) != len(heavy.heavy_user_ids) or not set(heavy.heavy_user_ids) < ids:
                    raise ValueError("heavy user IDs must be distinct, exist at every level and leave a short user")
            elif heavy.heavy_user_count >= min(self.levels):
                raise ValueError("heavy user count must leave at least one short user")
            if len(set(heavy.heavy_profiles)) != len(heavy.heavy_profiles) or len(set(heavy.triggers)) != len(heavy.triggers):
                raise ValueError("heavy profiles and interference triggers must be distinct")
        if len(set(self.levels)) != len(self.levels) or len(set(self.shapes)) != len(self.shapes):
            raise ValueError("multi-user levels and shapes must be distinct")
        if any(value > 60 for value in self.think_time_seconds.values):
            raise ValueError("multi-user think times must be between 0 and 60 seconds")
        return self


class LogprobConsistency(Model):
    response_mode: Literal["stream", "complete"] = "stream"
    top_logprobs: int = Field(default=5, ge=0, le=20)
    strict: bool = False
    tolerance: float | None = Field(default=None, ge=0)
    support: Literal["discover", "required"] = "discover"
    priming_rounds: int = Field(default=0, ge=0, le=2)
    compare_levels: bool = True

    @model_validator(mode="after")
    def strict_tolerance(self):
        if self.strict and self.tolerance is None:
            raise ValueError("strict logprob consistency requires an explicit tolerance in logprob units")
        return self


class LogprobAlternative(PersistedModel):
    token: str
    bytes: list[int] | None
    token_id: int | None = None
    logprob: float


class LogprobToken(LogprobAlternative):
    position: int
    top_logprobs: list[LogprobAlternative]


class LogprobEvidence(PersistedModel):
    status: Literal["available", "missing", "invalid", "incomplete", "rejected"]
    reason: str
    requested_top_logprobs: int
    tokens: list[LogprobToken] = Field(default_factory=list)


def tokens_sha256(sequence: list[str]) -> str:
    return hashlib.sha256("\n".join(sequence).encode()).hexdigest()


class AnswerTokens(PersistedModel):
    """Which tokens the server reported for one reply; token_comparison.py defines the values."""
    request_sha256: str = Field(description="Digest of the messages and the options that can change the reply.")
    reason: Literal["temperature_not_zero", "request_failed", "reasoning_or_tool_call", "logprobs_not_requested",
                    "logprobs_not_returned", "token_identity_missing", "token_count_missing", "token_data_incomplete"] | None = Field(
        default=None, description="Why the tokens cannot be compared.")
    identity: Literal["id", "bytes"] | None = None
    count: int | None = Field(default=None, ge=0)
    sha256: str | None = None
    sha256_without_stop: str | None = Field(
        default=None, description="Digest without the last token when that may be the stop token, else the same digest.")
    text_sha256: str | None = Field(default=None, description="Digest of the answer text.")
    sequence: list[str] | None = Field(default=None, repr=False,
                                       description="Token identities in order. Kept only with the response text.")
    quotes_image: bool = Field(
        default=False, description="Whether the sequence was removed because the reply repeated image data.")

    @model_validator(mode="after")
    def evidence_or_reason(self):
        evidence = (self.identity, self.count, self.sha256, self.sha256_without_stop, self.text_sha256)
        if (None in evidence) if self.reason is None else (evidence != (None,) * 5 or self.sequence is not None):
            raise ValueError("answer_tokens needs either the complete token evidence or the reason it is missing")
        if self.sequence is not None and len(self.sequence) != self.count:
            raise ValueError("answer_tokens count does not match its token sequence")
        if self.sequence is not None and (self.sha256 != tokens_sha256(self.sequence) or self.sha256_without_stop not in {
                self.sha256, tokens_sha256(self.sequence[:-1])}):
            raise ValueError("answer_tokens digests do not match its token sequence")
        return self


DEFAULT_CONSISTENCY_OUTPUT_TOKENS = 192


class Consistency(Model):
    logprobs: LogprobConsistency | None = None
    repetitions: int = Field(default=5, ge=2, le=100,
        description="Text repetitions round up to full load groups; logprob mode uses exactly this many measured rounds.")
    levels: list[Annotated[int, Field(ge=1, le=MAX_SIMULTANEOUS_REQUESTS)]] = Field(default_factory=lambda: [1, 2], min_length=1, max_length=MAX_STAGES)
    shapes: list[Literal["short", "long"]] = Field(default_factory=lambda: ["short", "long"])
    prompts_per_shape: int = Field(default=3, ge=2, le=16)
    temperature: float = Field(default=0, ge=0, le=2)
    seed: int | None = None
    equality: Literal["bytes", "whitespace"] = "bytes"
    strict: bool = False

    @model_validator(mode="after")
    def valid_consistency(self):
        if not self.levels or len(self.levels) > MAX_STAGES or len(set(self.levels)) != len(self.levels) or any(
            level < 1 or level > MAX_SIMULTANEOUS_REQUESTS for level in self.levels
        ) or not self.shapes or len(set(self.shapes)) != len(self.shapes):
            raise ValueError("consistency needs distinct bounded levels and shapes")
        return self


class GatewayAccessCase(Model):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    identity: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    expected: Literal["allow", "deny"]


class GatewayAccess(Model):
    profile: str = Field(default="unknown", pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    auth_header: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9-]{0,63}$")
    cases: list[GatewayAccessCase] = Field(default_factory=list, max_length=16)
    request_timeout_seconds: float = Field(default=10, gt=0, le=60)
    max_output_tokens: int = Field(default=16, ge=1, le=128)

    @model_validator(mode="after")
    def unique_cases(self):
        if len({case.name for case in self.cases}) != len(self.cases):
            raise ValueError("gateway access case names must be unique")
        return self


class TestIdentity(Model):
    """Explicit credential references; an empty identity is anonymous."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    api_key_env: str | None = Field(default=None, max_length=128)
    headers_env: dict[str, str] = Field(default_factory=dict, max_length=16)

    @model_validator(mode="after")
    def validate_references(self):
        refs = [*self.headers_env.values(), *([self.api_key_env] if self.api_key_env else [])]
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", ref) for ref in refs):
            raise ValueError("identity credentials must name environment variables")
        names = [name.lower() for name in self.headers_env]
        reserved = {"host", "content-length", "content-type", "transfer-encoding", "connection",
                    "accept", "accept-encoding", "expect", "upgrade"}
        if (len(set(names)) != len(names) or reserved.intersection(names)
                or (self.api_key_env and "authorization" in names)
                or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,63}", name) for name in self.headers_env)):
            raise ValueError("identity headers must be unique credential headers, not protocol headers")
        return self


class GatewayEvidence(TestIdentity):
    profile: str = Field(default="litellm", min_length=1, max_length=64)
    url: str

    @field_validator("url")
    @classmethod
    def validate_url(cls, value):
        from urllib.parse import urlsplit
        parsed = urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or any((parsed.username, parsed.password, parsed.query, parsed.fragment))
                or any(char.isspace() for char in value)):
            raise ValueError("gateway evidence URL must be http(s) without credentials, query or fragment")
        try:
            valid_port = parsed.port != 0
        except ValueError:
            valid_port = False
        if not valid_port:
            raise ValueError("gateway evidence URL must have a valid port")
        return value


class GatewayAttribution(Model):
    identities: list[str] = Field(min_length=1, max_length=32)
    samples: int = Field(default=2, ge=1, le=16)
    settle_seconds: float = Field(default=2, gt=0, le=30)

    @field_validator("identities")
    @classmethod
    def validate_identities(cls, value):
        if len(set(value)) != len(value) or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", x) for x in value):
            raise ValueError("attribution identities must be unique configured identity labels")
        return value


def _validate_inference_query(query: str) -> None:
    if query and not re.fullmatch(r"api-version=[0-9]{4}-[0-9]{2}-[0-9]{2}(?:-preview)?", query):
        raise ValueError("endpoint URL query may only contain api-version=YYYY-MM-DD or "
                         "api-version=YYYY-MM-DD-preview; use environment-referenced headers for credentials")


def parse_target_url(value: str) -> SplitResult:
    """Parse an inference endpoint using the same credential and API-version rules as setup."""
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("target url must start with http:// or https:// (for example http://localhost:11434/v1)")
    if parsed.username is not None or parsed.password is not None or parsed.fragment:
        raise ValueError("use an endpoint URL without credentials or fragment")
    _validate_inference_query(parsed.query)
    return parsed


GPU_DEVICE_PATTERN = r"^(?:0|[1-9][0-9]*|GPU-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)$"


class StartingGPUMemory(Model):
    max_mib: StrictInt = Field(ge=0, le=2**53 - 1, description="Maximum total memory already used on each selected device, in MiB.")
    devices: list[Annotated[str, Field(pattern=GPU_DEVICE_PATTERN, max_length=MAX_METRICS_LABEL_CHARS)]] = Field(
        min_length=1, max_length=MAX_SANITIZE_ITEMS, json_schema_extra={"uniqueItems": True},
        description="Serving GPU indices as strings or exact GPU- UUIDs from the target's metrics endpoint.")

    @field_validator("devices")
    @classmethod
    def unique_devices(cls, devices: list[str]) -> list[str]:
        if len(devices) != len(set(devices)):
            raise ValueError("Select each serving GPU only once")
        return devices


class Target(Model):
    tokenizer: str | None = Field(default=None, min_length=1,
        description="Prompt sizing tokenizer: null or auto resolves the served model name and falls back to builtin; builtin uses tiktoken o200k_base. A model ID or local directory remains an optional CLI override. Tokenizer assets download and cache locally; no inference is used for sizing.")
    _tokenizer_setup: dict = PrivateAttr(default_factory=dict)
    # Supplied separately by the local UI; never part of config/schema/report serialization.
    _api_key: SecretStr | None = PrivateAttr(default=None)
    name: str = Field(min_length=1)
    url: str
    model: str = Field(min_length=1)
    api_key_env: str | None = None
    headers_env: dict[str, str] = Field(default_factory=dict)
    test_identities: dict[str, TestIdentity] = Field(default_factory=dict, max_length=32)
    gateway: GatewayEvidence | None = None
    route: Literal["direct", "gateway", "replica"] = "direct"
    parent: str | None = None
    identity: dict[str, str] = Field(default_factory=dict)
    metrics_url: str | None = None
    starting_gpu_memory: StartingGPUMemory | None = None
    host_metrics_url: str | None = Field(default=None, description="Optional node_exporter Prometheus-text URL for server host CPU/RAM; independent of runtime metrics credentials.")
    metrics_api_key_env: str | None = None
    metrics_headers_env: dict[str, str] = Field(default_factory=dict)
    metrics_profile: Literal["unknown", "vllm-v1", "vllm-legacy", "ollama", "sglang", "llamacpp", "tensorrt-llm", "lmdeploy", "tgi", "mtplx", "mlx-lm"] = "unknown"
    metrics_runtime_version: str | None = None
    instrumentation: Literal["unknown", "enabled", "disabled", "unsupported"] = "unknown"
    deployment: Deployment = Field(default_factory=Deployment)
    restart_command: list[str] | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_removed_settings(cls, value):
        return reject_removed_keys(value, REMOVED_TARGET_SETTINGS)

    @model_serializer(mode="wrap")
    def serialize_optional_settings(self, handler):
        result = handler(self)
        if not self.test_identities:
            result.pop("test_identities", None)
        if self.gateway is None:
            result.pop("gateway", None)
        if self.starting_gpu_memory is None:
            result.pop("starting_gpu_memory", None)
        return result

    @field_validator("tokenizer", mode="before")
    @classmethod
    def trim_tokenizer(cls, value):
        return value.strip() or None if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_target(self) -> Target:
        if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name) for name in self.test_identities):
            raise ValueError("test identity names must be short labels using letters, numbers, underscores or hyphens")

        parse_target_url(self.url)
        if self.metrics_url:
            metrics = urlsplit(self.metrics_url)
            if metrics.scheme not in {"http", "https"} or not metrics.hostname:
                raise ValueError("metrics_url must be an http(s) endpoint")
            if metrics.username or metrics.password or metrics.query or metrics.fragment:
                raise ValueError("metrics_url must not contain credentials, query or fragment")
        if self.host_metrics_url is not None:
            host_metrics = urlsplit(self.host_metrics_url)
            if host_metrics.scheme not in {"http", "https"} or not host_metrics.hostname:
                raise ValueError("host_metrics_url must be an http(s) endpoint")
            if any(char.isspace() for char in self.host_metrics_url) or host_metrics.port == 0:
                raise ValueError("host_metrics_url must have a valid host and port")
            if host_metrics.username or host_metrics.password or host_metrics.query or host_metrics.fragment:
                raise ValueError("host_metrics_url must not contain credentials, query or fragment")
        if self.route == "replica" and not self.parent:
            raise ValueError("replica targets require parent service name")
        if self.deployment.collector_url:
            collector = urlsplit(self.deployment.collector_url)
            if collector.scheme not in {"http", "https"} or not collector.hostname or any(
                (collector.username, collector.password, collector.query, collector.fragment)
            ):
                raise ValueError("collector_url must be an http(s) URL without credentials/query/fragment")
        from giraffe.deployment import sanitize, sanitize_serving
        self.identity = sanitize(self.identity)
        self.deployment.serving = sanitize_serving(self.deployment.serving)
        for category in ("model", "runtime", "backend", "hardware", "software", "extension"):
            setattr(self.deployment, category, sanitize(getattr(self.deployment, category)))
        self.deployment.scope = sanitize(self.deployment.scope)
        self.deployment.intended_change = sanitize(self.deployment.intended_change)
        if self.deployment.launch_command:
            from giraffe.deployment import safe_launch
            self.deployment.launch_command = safe_launch(self.deployment.launch_command)
        return self


class Limits(Model):
    first_output_ms: float | None = Field(default=None, gt=0)
    latency_ms: float | None = Field(default=None, gt=0)
    stream_gap_ms: float | None = Field(default=None, gt=0)
    min_output_tokens_per_second: float | None = Field(default=None, gt=0)
    max_error_rate: float = Field(default=0, ge=0, le=1)
    min_correctness: float = Field(default=1, ge=0, le=1)
    recovery_max_ratio: float | None = Field(default=None, gt=1)
    gpu_max_temperature_c: float | None = Field(default=None, gt=0)
    regression_percent: float = Field(default=20, ge=0)
    regression_rate_points: float = Field(default=5, ge=0)
    min_samples: int = Field(default=5, ge=2)




class TrafficMix(Model):
    short: float = Field(default=.6, ge=0)
    long_input: float = Field(default=.2, ge=0)
    long_output: float = Field(default=.2, ge=0)

    @model_validator(mode="after")
    def normalize(self) -> TrafficMix:
        weights = (self.short, self.long_input, self.long_output)
        scale = max(weights)
        if scale <= 0:
            raise ValueError("traffic mix must contain a positive weight")
        if math.isclose(sum(weights), 1, rel_tol=0, abs_tol=1e-12):
            return self
        scaled = tuple(weight / scale for weight in weights)
        total = sum(scaled)
        self.short, self.long_input, self.long_output = (
            weight / total for weight in scaled
        )
        return self


class TrafficConfig(Model):
    rates: list[float] = Field(default_factory=lambda: [1, 2, 4], min_length=1, max_length=MAX_STAGES,
        json_schema_extra={"items": {"type": "number", "exclusiveMinimum": 0, "maximum": MAX_TRAFFIC_RATE}})
    duration_seconds: float = Field(default=5, gt=0, le=MAX_STAGE_SECONDS)
    arrival: Literal["steady", "poisson"] = "steady"
    max_in_flight: int | None = Field(default=None, ge=1, le=MAX_SIMULTANEOUS_REQUESTS)
    seed: int = Field(default=42, ge=0)
    mix: TrafficMix = Field(default_factory=TrafficMix)
    scheduler_lag_tolerance_ms: float = Field(default=100, gt=0)
    drain_timeout_seconds: float | None = Field(default=None, gt=0,
        description="Legacy traffic drain limit; null lets each request finish or reach its own timeout.")

    @model_validator(mode="after")
    def validate_schedule(self) -> TrafficConfig:
        if any(not math.isfinite(rate) or rate <= 0 or rate > MAX_TRAFFIC_RATE for rate in self.rates):
            raise PydanticCustomError("traffic_rates", f"traffic rates must be positive and at most {MAX_TRAFFIC_RATE} requests/second",
                                      {"fields": ["traffic.rates"], "values": {"traffic.rates": self.rates}})
        if any(left >= right for left, right in zip(self.rates, self.rates[1:])):
            raise PydanticCustomError("traffic_rates", "traffic rates must be unique and strictly increasing",
                                      {"fields": ["traffic.rates"], "values": {"traffic.rates": self.rates}})
        rates = [Decimal(str(rate)) for rate in self.rates]
        rate_total = sum(rates)
        duration = Decimal(str(self.duration_seconds))
        planned = rate_total * duration
        if planned > MAX_PLANNED_ARRIVALS:
            # Whole seconds make the correction useful in the editor. Very
            # high aggregate rates can require a sub-second stage instead.
            maximum_duration = Decimal(MAX_PLANNED_ARRIVALS) / rate_total
            precision = Decimal(1) if maximum_duration >= 1 else Decimal("0.001")
            longest = maximum_duration.quantize(precision, rounding=ROUND_FLOOR)

            def number(value):
                rendered = format(value, ",f")
                return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered

            single = len(rates) == 1
            rate_text = number(rates[0]) if single else "(" + " + ".join(number(rate) for rate in rates) + ")"
            message = (f"{rate_text} requests/second × {number(duration)} seconds = {number(planned)} planned arrivals. "
                f"This traffic plan allows at most {MAX_PLANNED_ARRIVALS:,} per endpoint. ")
            if single:
                message += f"At this rate, the longest stage is {number(longest)} seconds"
                if longest >= 60:
                    minutes, seconds = divmod(int(longest), 60)
                    message += f" ({minutes} minutes {seconds} seconds)"
                message += "."
            else:
                message += f"At these rates, the longest stage that fits is {number(longest)} seconds."
            longest_value = int(longest) if longest == int(longest) else float(longest)
            raise PydanticCustomError("traffic_plan_cap", "{message}", {
                "message": message,
                "fields": ["traffic.rates", "traffic.duration_seconds"],
                "values": {"traffic.rates": self.rates, "traffic.duration_seconds": self.duration_seconds,
                    "planned_arrivals": int(planned) if planned == int(planned) else float(planned),
                    "maximum_planned_arrivals": MAX_PLANNED_ARRIVALS, "longest_stage_seconds": longest_value},
                "actions": [{"label": f"Use {number(longest)} seconds", "field": "traffic.duration_seconds", "value": longest_value},
                            {"label": "Edit sending rate", "field": "traffic.rates"}],
                "note": "This cap covers scheduled traffic only; suite time and request budgets are separate.",
            })
        return self


class CheckOptions(Model):
    samples: int | None = Field(default=None, ge=1)
    concurrency: int | None = Field(default=None, ge=1, le=MAX_SIMULTANEOUS_REQUESTS)
    context_limit: int | None = Field(default=None, ge=128)
    max_output_tokens: int | None = Field(default=None, ge=1)
    request_timeout_seconds: float | None = Field(default=None, gt=0)
    sustained_seconds: float | None = Field(default=None, ge=0)
    metrics_max_age_seconds: float | None = Field(default=None, gt=0)
    cancel_after_ms: float | None = Field(default=None, gt=0)
    deadline_probe_ms: float | None = Field(default=None, gt=0)
    server_log: str | None = Field(default=None, max_length=4096)
    trace_file: str | None = Field(default=None, max_length=4096)
    cancel_after_chunks: int | None = Field(default=None, ge=1, le=128)
    cleanup_seconds: float | None = Field(default=None, gt=0, le=60)
    trace_wait_seconds: float | None = Field(default=None, gt=0, le=60)
    limits: Limits | None = None


# These maps are shared by validation, execution and the local UI. A check only
# exposes settings that affect its workload or verdict.
CHECK_OPTION_FIELDS = {
    "access": {"request_timeout_seconds"},
    "serving": {"samples", "max_output_tokens", "request_timeout_seconds"},
    "first_output": {"max_output_tokens", "request_timeout_seconds"},
    "generation": {"samples", "max_output_tokens", "request_timeout_seconds"},
    "context": {"samples", "context_limit", "max_output_tokens", "request_timeout_seconds"},
    "correctness": {"samples", "concurrency", "max_output_tokens", "request_timeout_seconds"},
    "json": {"samples", "concurrency", "max_output_tokens", "request_timeout_seconds"},
    "cancellation": {"samples", "max_output_tokens", "request_timeout_seconds", "cancel_after_ms", "deadline_probe_ms",
                     "trace_file", "server_log", "cancel_after_chunks", "cleanup_seconds", "trace_wait_seconds"},
    "recovery": {"samples", "concurrency", "sustained_seconds", "max_output_tokens", "request_timeout_seconds"},
    "prefix": {"context_limit", "max_output_tokens", "request_timeout_seconds"},
    "prefill": {"request_timeout_seconds"},
    "sessions": {"context_limit", "request_timeout_seconds"},
    "consistency": {"context_limit", "max_output_tokens", "request_timeout_seconds"},
    "tools": {"samples", "context_limit", "max_output_tokens", "request_timeout_seconds"},
    "gpu": {"metrics_max_age_seconds"},
}
_TRAFFIC_LIMITS = {"first_output_ms", "latency_ms", "stream_gap_ms",
                   "min_output_tokens_per_second", "max_error_rate", "min_correctness", "min_samples"}
CHECK_LIMIT_FIELDS = {
    "access": set(), "serving": {"max_error_rate"},
    "first_output": {"first_output_ms", "min_samples"},
    "generation": {"latency_ms", "stream_gap_ms", "min_output_tokens_per_second", "min_samples"},
    "context": {"min_correctness"}, "correctness": {"min_correctness"},
    "json": {"min_correctness"}, "cancellation": set(),
    "recovery": (_TRAFFIC_LIMITS - {"min_samples"}) | {"recovery_max_ratio"}, "gpu": {"gpu_max_temperature_c"},
    "prefill": set(),
}

# Extended workloads have dedicated top-level configuration blocks.
for _check in CHECK_NAMES.keys() - CHECK_OPTION_FIELDS.keys():
    CHECK_OPTION_FIELDS[_check] = set()
    CHECK_LIMIT_FIELDS[_check] = set()
for _check in ("prefix", "sessions", "consistency", "tools"):
    CHECK_LIMIT_FIELDS[_check] = _TRAFFIC_LIMITS - {"min_correctness"}
CHECK_LIMIT_FIELDS["tools"] = _TRAFFIC_LIMITS - {"min_correctness", "min_samples"}
CHECK_OPTION_FIELDS["load"] = set()
CHECK_LIMIT_FIELDS["load"] = set()


def raise_removed_settings(problems: list[tuple[str, str]]) -> None:
    """Reject removed settings by name, with their replacement; runs before extra="forbid"."""
    if problems:
        raise PydanticCustomError("removed_setting", "{message}", {
            "message": " ".join(dict.fromkeys(message for _, message in problems)),
            "fields": list(dict.fromkeys(field for field, _ in problems))})


def reject_removed_keys(value, removed: dict[str, str]):
    if isinstance(value, dict):
        raise_removed_settings([(key, message) for key, message in removed.items() if key in value])
    return value


# Removed Load check ids and blocks; RunConfig rejects them with their replacement.
REMOVED_LOAD_CHECKS = frozenset({"fairness", "buckets", "mixed", "token_stress", "concurrency", "capacity", "arrivals"})
REMOVED_LOAD_SETTINGS = {"concurrent_load": "concurrent load", "concurrent_workloads": "workloads", "buckets": "request sizes",
                         "traffic": "traffic", "arrivals": "arrivals"}


JUDGE_PROMPT_VERSION = "reference-correctness-v1"
JUDGE_VOTING_RULE = "complete-panel-strict-majority-v1"

_RESERVED_PACK_OPTIONS = {"model", "messages", "stream", "max_tokens", "max_completion_tokens", "n", "tools"}
_CREDENTIAL_OPTION = re.compile(
    r"(?i)(api[ _-]?key|authorization|password|passwd|credential|secret|access[ _-]?token|bearer|cookie)"
)


def validate_pack_options(options: dict[str, Any]) -> None:
    """Reject credential fields; leave request text and response schemas untouched."""
    if _RESERVED_PACK_OPTIONS.intersection(options):
        raise ValueError("options cannot override model/messages/tools/stream/token budget/n")

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if _CREDENTIAL_OPTION.search(key) or key.lower() in {
                    "token", "tokens", "headers", "env", "environment"
                }:
                    raise ValueError("credential-bearing request options are not allowed")
                # Field names inside output schemas describe answers, not credentials.
                if key != "schema":
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(options)


def validated_json_schema(schema: dict[str, Any], expected: Any = None, *,
                          expected_provided: bool = False):
    """Build the shared local-only validator, optionally checking an explicit assertion."""
    from jsonschema import SchemaError, ValidationError
    from jsonschema.validators import validator_for
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012
    from referencing.exceptions import CannotDetermineSpecification, Unresolvable

    try:
        validator = validator_for(schema)
        validator.check_schema(schema)
        resource = Resource.from_contents(schema, default_specification=DRAFT202012)
        registry = Registry().with_resource("urn:giraffe:request-pack", resource)

        def check(resource, resolver):
            if isinstance(resource.contents, dict):
                for key in ("$ref", "$dynamicRef", "$recursiveRef"):
                    if key in resource.contents:
                        reference = resource.contents[key]
                        if not isinstance(reference, str) or not reference.startswith("#"):
                            raise ValueError("references must be local")
                        resolver.lookup(reference)
            for child in resource.subresources():
                check(child, resolver.in_subresource(child))

        check(resource, registry.resolver("urn:giraffe:request-pack"))
        checked = validator(schema, registry=registry)
        if expected_provided:
            checked.validate(expected)
        return checked
    except (SchemaError, ValidationError, Unresolvable, CannotDetermineSpecification,
            ValueError, TypeError, RecursionError) as error:
        # jsonschema and referencing errors can embed an entire private schema/answer.
        raise ValueError("invalid JSON schema, expected value, or local reference; no downloads") from error


# Reply fields that captured conversations carry but chat requests do not send.
_RESPONSE_ONLY_FIELDS = ("refusal", "audio", "function_call", "annotations", "reasoning", "reasoning_content")


def _without_call_index(call: Any) -> Any:
    # Streamed calls carry their position. Requests do not send it.
    if isinstance(call, dict) and type(call.get("index")) is int:
        return {key: value for key, value in call.items() if key != "index"}
    return call


def _without_null_tool_fields(tool: Any) -> Any:
    if not isinstance(tool, dict) or not isinstance(tool.get("function"), dict):
        return tool
    return {**tool, "function": {key: value for key, value in tool["function"].items()
                                 if value is not None or key not in {"description", "strict", "parameters"}}}


class RequestPackMessage(Model):
    """One saved chat message. Tool fields are stored history only."""
    # Captured messages load as they are. Fields that carry no meaning are dropped. Anything
    # that can change the prompt is kept and sent.
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def accept_captured_message(cls, data):
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for key in _RESPONSE_ONLY_FIELDS:
            if key in data:
                if data[key] is not None and data[key] != []:
                    raise ValueError(f"message {key} has a value Giraffe cannot replay; remove it, or save it as text or tool_calls")
                del data[key]
        for key in ("name", "tool_calls", "tool_call_id"):
            if key in data and (data[key] is None or key == "tool_calls" and data[key] == []):
                del data[key]
        if isinstance(data.get("tool_calls"), list):
            data["tool_calls"] = [_without_call_index(call) for call in data["tool_calls"]]
        if isinstance(data.get("content"), list):
            data["content"] = accepted_content(data["content"])
        return data

    @model_serializer(mode="wrap")
    def only_set_fields(self, handler):
        # A plain {role, content} message dumps exactly as before; content: null
        # is kept when given and an absent content stays absent.
        value = handler(self)
        return {key: item for key, item in value.items() if key == "role" or key in self.model_fields_set}

    @model_validator(mode="after")
    def nonempty_text(self):
        if self.name is not None and (not self.name.strip() or not self.name.isprintable()):
            raise ValueError("message name must be printable text")
        if image_count(self.content):
            if self.role != "user":
                raise ValueError("only user messages can include images")
            return self
        # Tool calls and tool results are checked per stack, where the index is known.
        if self.role != "tool" and self.tool_calls is None and self.tool_call_id is None and (
                not isinstance(self.content, str) or not self.content.strip()):
            raise ValueError("message content must contain text")
        return self

    @property
    def uses_tools(self) -> bool:
        return self.role == "tool" or self.tool_calls is not None or self.tool_call_id is not None


class ToolCheckMessage(Model):
    """A plain message. Tool checks build their own tool turns."""
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def refuse_tool_messages(cls, data):
        if isinstance(data, dict) and (data.get("role") == "tool" or {"tool_calls", "tool_call_id"} & data.keys()):
            raise ValueError("tool check messages cannot contain tool calls or tool results")
        return data

    @model_validator(mode="after")
    def nonempty_text(self):
        if not self.content.strip():
            raise ValueError("message content must contain text")
        return self


def validate_tool_definitions(tools: list[dict[str, Any]], *, require_parameters: bool) -> dict[str, dict[str, Any] | None]:
    """Shared OpenAI function tool shape check; returns each tool's parameters by name."""
    finite_tool_json(tools)
    schemas: dict[str, dict[str, Any] | None] = {}
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if tool.get("type") != "function" or not isinstance(function, dict):
            raise ValueError("tools require function definitions")
        if set(tool) - {"type", "function"} or set(function) - {"name", "description", "parameters", "strict"}:
            raise ValueError("unsupported tool function definition fields")
        if "description" in function and not isinstance(function["description"], str):
            raise ValueError("tool descriptions must be text")
        if "strict" in function and not isinstance(function["strict"], bool):
            raise ValueError("tool strict must be a boolean")
        name = function.get("name")
        if not isinstance(name, str) or (not 1 <= len(name) <= MAX_TOOL_NAME_CHARS or not re.fullmatch(r"[A-Za-z0-9_-]+", name)):
            raise ValueError("tool function names must contain 1..64 letters, digits, underscores or hyphens")
        if name in schemas:
            raise ValueError("tool function names must be unique")
        schema = function.get("parameters")
        if (require_parameters or "parameters" in function) and not isinstance(schema, dict):
            raise ValueError("tool function parameters require a JSON schema object")
        schemas[name] = schema
    return schemas


def validate_stack(messages: list[RequestPackMessage]) -> None:
    """Refuse tool history the server could not accept, naming the message index."""
    # Call IDs need only be unique among calls still waiting for a result; a later
    # assistant turn may reuse an answered ID (servers often number calls per turn).
    pending: dict[str, int] = {}
    answered: set[str] = set()

    def unanswered():
        call_id, index = next(iter(pending.items()))
        raise ValueError(f"message [{index}]: tool call {call_id!r} has no tool result")

    for index, message in enumerate(messages):
        where = f"message [{index}]"
        if message.tool_calls is not None and message.role != "assistant":
            raise ValueError(f"{where}: only assistant messages can make tool calls")
        if message.tool_call_id is not None and message.role != "tool":
            raise ValueError(f"{where}: only tool results can have tool_call_id")
        if message.role == "tool":
            call_id = message.tool_call_id
            if not isinstance(call_id, str) or not call_id.strip():
                raise ValueError(f"{where}: tool result needs the tool_call_id of the call it answers")
            if not call_id.isprintable():
                raise ValueError(f"{where}: tool_call_id must be printable text without control characters")
            if not isinstance(message.content, str):
                raise ValueError(f"{where}: tool result content must be text (it may be empty)")
            if call_id not in pending and call_id in answered:
                raise ValueError(f"{where}: tool call {call_id!r} already has a tool result")
            if call_id not in pending:
                raise ValueError(f"{where}: tool result answers call {call_id!r}, but no earlier tool call has that ID")
            del pending[call_id]
            answered.add(call_id)
            continue
        if pending:
            unanswered()
        if message.tool_calls is None:
            continue
        if not 1 <= len(message.tool_calls) <= MAX_STORED_TOOL_CALLS:
            raise ValueError(f"{where}: tool_calls must list 1 to {MAX_STORED_TOOL_CALLS} calls")
        for call in message.tool_calls:
            function = call.get("function")
            if set(call) != {"id", "type", "function"} or not isinstance(function, dict) or set(function) != {"name", "arguments"}:
                raise ValueError(f"{where}: each tool call needs exactly id, type and function {{name, arguments}}")
            call_id = call["id"]
            if not isinstance(call_id, str) or not call_id.strip():
                raise ValueError(f"{where}: tool call id must contain text")
            if not call_id.isprintable():
                raise ValueError(f"{where}: tool call id must be printable text without control characters")
            if call["type"] != "function":
                raise ValueError(f"{where}: tool call type must be \"function\"")
            if not isinstance(function["name"], str) or not function["name"].strip():
                raise ValueError(f"{where}: tool call {call_id!r} needs a function name")
            if not function["name"].isprintable():
                raise ValueError(f"{where}: tool call {call_id!r} function name must be printable text without control characters")
            arguments = function["arguments"]
            try:
                if not isinstance(arguments, str):
                    raise TypeError
                if arguments:  # Servers write "" for a call without inputs.
                    json.loads(arguments, parse_constant=_refuse_constant)
            except (TypeError, ValueError, RecursionError):
                raise ValueError(f"{where}: tool call {call_id!r} arguments must be a JSON text string") from None
            if call_id in pending:
                raise ValueError(f"{where}: tool call ID {call_id!r} is used more than once")
            pending[call_id] = index
    if pending:
        unanswered()


def _refuse_constant(value: str):
    raise ValueError(f"non-finite JSON number {value}")


class ToolContractModel(Model):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)


def finite_tool_json(value: Any) -> int:
    """Validate arbitrary tool JSON without including private inputs in errors."""
    try:
        return len(json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8"))
    except (ValueError, TypeError, UnicodeError, RecursionError) as error:
        raise ValueError("tool configuration must contain finite JSON values") from error


class ToolContentExpectation(ToolContractModel):
    mode: Literal["exact", "contains"] = "exact"
    value: str = Field(max_length=1_000_000)
    normalization: Literal["none", "whitespace"] = "none"

    @model_validator(mode="after")
    def validate_content(self):
        if self.mode == "contains" and not self.value.strip():
            raise ValueError("contains content expectation must contain non-empty text")
        return self


class ExpectedToolCall(ToolContractModel):
    name: str = Field(min_length=1, max_length=MAX_TOOL_NAME_CHARS, pattern=r"^[A-Za-z0-9_-]+$")
    arguments: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_arguments(self):
        finite_tool_json(self.arguments)
        return self


class ToolChoiceRule(ToolContractModel):
    mode: Literal["none", "auto", "required", "named"]
    name: str | None = Field(default=None, min_length=1, max_length=MAX_TOOL_NAME_CHARS, pattern=r"^[A-Za-z0-9_-]+$")
    support: Literal["required", "discover"] = "required"
    max_calls: int = Field(default=MAX_TOOL_CALLS, ge=1, le=MAX_TOOL_CALLS, strict=True)
    parallel_tool_calls: bool | None = Field(default=None, strict=True)

    @model_validator(mode="after")
    def named_choice(self):
        if (self.mode == "named") != (self.name is not None):
            raise ValueError("only named tool choice requires a function name")
        return self

    def request_options(self) -> dict[str, Any]:
        options = {"tool_choice": {"type": "function", "function": {"name": self.name}}
                   if self.mode == "named" else self.mode}
        if self.parallel_tool_calls is not None:
            options["parallel_tool_calls"] = self.parallel_tool_calls
        return options

    @property
    def call_limit(self) -> int:
        return 0 if self.mode == "none" else 1 if self.parallel_tool_calls is False else self.max_calls


class ToolExpectation(ToolContractModel):
    tools: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_TOOL_CALLS)
    expected_calls: list[ExpectedToolCall] | None = Field(default=None, max_length=MAX_TOOL_CALLS)
    choice: ToolChoiceRule | None = None
    expected_content: ToolContentExpectation | None = None

    @model_validator(mode="after")
    def validate_tools(self):
        from jsonschema import ValidationError as SchemaValidationError
        from giraffe.tool_schema import bounded_json_tree, bounded_tool_schema

        schemas = validate_tool_definitions(self.tools, require_parameters=True)
        for schema in schemas.values():
            bounded_tool_schema(schema)
        if self.choice is None and not self.expected_calls:
            raise ValueError("tool fixtures require expected_calls or an explicit choice rule")
        if self.choice:
            rule = self.choice
            if rule.mode == "named" and rule.name not in schemas:
                raise ValueError("named tool choice must reference a declared function")
            if self.expected_calls is not None:
                count = len(self.expected_calls)
                if count > rule.call_limit or (rule.mode in {"required", "named"} and count == 0):
                    raise ValueError("expected_calls contradict the tool choice count rule")
                if rule.mode == "named" and any(call.name != rule.name for call in self.expected_calls):
                    raise ValueError("expected_calls contradict the named tool choice")
        for call in self.expected_calls or []:
            if call.name not in schemas:
                raise ValueError("every expected function must exist in tools")
            if call.arguments is not None:
                bounded_json_tree(call.arguments)
                try:
                    bounded_tool_schema(schemas[call.name], instance=call.arguments).validate(call.arguments)
                except SchemaValidationError as error:
                    raise ValueError("expected tool arguments do not satisfy the bounded schema") from error
        return self


class ToolFixture(ToolExpectation):
    fixture_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    messages: list[ToolCheckMessage] = Field(min_length=1, max_length=64)
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_fixture(self):
        if not self.fixture_id.strip():
            raise ValueError("fixture_id must contain text")
        if {"tools", "tool_choice"}.intersection(self.options):
            raise ValueError("options cannot override tools/tool_choice")
        if self.choice and "parallel_tool_calls" in self.options:
            raise ValueError("configure parallel_tool_calls in the choice rule")
        finite_tool_json(self.options)
        validate_pack_options(self.options)
        return self


class ToolResultCall(ExpectedToolCall):
    arguments: dict[str, Any]
    result: Any
    outcome: Literal["success", "error"] = "success"

    @model_validator(mode="after")
    def bounded_result(self):
        from giraffe.tool_schema import bounded_json_tree
        if finite_tool_json(self.result) > MAX_TOOL_RESULT_BYTES:
            raise ValueError("tool result must not exceed 64 KiB")
        bounded_json_tree(self.result)
        return self


class ToolConversationStep(ToolContractModel):
    expected_calls: list[ToolResultCall] = Field(min_length=1, max_length=MAX_TOOL_CALLS)
    user_message: str | None = Field(default=None, min_length=1, max_length=16384)


class ToolConversationFixture(ToolContractModel):
    fixture_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    messages: list[ToolCheckMessage] = Field(min_length=1, max_length=64)
    tools: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_TOOL_CALLS)
    steps: list[ToolConversationStep] = Field(min_length=1, max_length=4)
    final_content: list[ToolContentExpectation] = Field(min_length=1, max_length=16)
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_conversation(self):
        from giraffe.tool_schema import tool_call_fingerprint
        satisfied = set()
        for step in self.steps:
            ToolExpectation(tools=self.tools, expected_calls=[
                ExpectedToolCall(name=call.name, arguments=call.arguments) for call in step.expected_calls])
            if step.user_message is not None:
                if not step.user_message.strip():
                    raise ValueError("conversation user_message must contain text")
                satisfied = set()
            for call in step.expected_calls:
                fingerprint = tool_call_fingerprint(call.name, call.arguments)
                if fingerprint in satisfied:
                    raise ValueError("a successful operation cannot repeat without a new user_message")
                if call.outcome == "success":
                    satisfied.add(fingerprint)
        if {"tools", "tool_choice", "parallel_tool_calls"}.intersection(self.options):
            raise ValueError("conversation options cannot override tool selection")
        finite_tool_json(self.options)
        validate_pack_options(self.options)
        marker = "{{observation_id}}"
        if not any(marker in json.dumps(call.result) for step in self.steps for call in step.expected_calls):
            raise ValueError("a conversation result must include {{observation_id}}")
        if not any(marker in item.value for item in self.final_content):
            raise ValueError("final_content must check {{observation_id}} from the result")
        if marker in json.dumps([m.model_dump() for m in self.messages]) or any(
                marker in (step.user_message or "") or marker in json.dumps(call.arguments)
                for step in self.steps for call in step.expected_calls):
            raise ValueError("observation marker is only allowed in results and final_content")
        return self


class ToolChecks(ToolContractModel):
    fixtures: list[ToolFixture] = Field(default_factory=list, max_length=16)
    conversations: list[ToolConversationFixture] = Field(default_factory=list, max_length=16)
    modes: list[Literal["complete", "stream"]] | None = Field(default=None, min_length=1, max_length=2)

    @model_validator(mode="before")
    @classmethod
    def bounded_input(cls, value):
        if isinstance(value, dict):
            values = dict(value)
            if isinstance(values.get("fixtures"), list):
                values["fixtures"] = [item.model_dump(mode="python") if isinstance(item, ToolFixture) else item
                                      for item in values["fixtures"]]
            if isinstance(values.get("conversations"), list):
                values["conversations"] = [item.model_dump(mode="python") if isinstance(item, ToolConversationFixture) else item
                                           for item in values["conversations"]]
            if finite_tool_json(values) > MAX_TOOL_CONFIG_BYTES:
                raise ValueError("tool_checks must not exceed 64 KiB")
        return value

    @model_validator(mode="after")
    def validate_checks(self):
        if finite_tool_json(self.model_dump(mode="python")) > MAX_TOOL_CONFIG_BYTES:
            raise ValueError("tool_checks must not exceed 64 KiB")
        ids = [fixture.fixture_id for fixture in [*self.fixtures, *self.conversations]]
        if len(ids) != len(set(ids)):
            raise ValueError("tool fixture IDs must be unique")
        if self.modes is not None and len(self.modes) != len(set(self.modes)):
            raise ValueError("tool modes must be unique")
        return self


class ToolCheckOutcome(ToolContractModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)
    status: Literal["pass", "fail", "inconclusive", "not_checked"]
    message: str


class ToolEvaluation(ToolContractModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)
    choice: ToolCheckOutcome | None = None
    arguments: ToolCheckOutcome | None = None
    task: ToolCheckOutcome | None = None
    support: Literal["observed", "rejected", "unverified"] | None = None
    protocol: ToolCheckOutcome
    calls: ToolCheckOutcome
    content: ToolCheckOutcome


def _forbidden_text(value: str) -> str:
    if not value.strip():
        raise ValueError("must_not_contain entries must contain text")
    if "\n" in value or "\r" in value:
        # Matching normalizes whitespace, so one line per entry loses nothing and the editor's one-per-line list is exact.
        raise ValueError("each must_not_contain entry must be one line; whitespace is normalized when matching")
    return value


# Texts the final answer must not contain (case-insensitive, ASCII-boundary aware; fixtures.forbidden_matches).
ForbiddenTexts = Annotated[
    list[Annotated[str, Field(min_length=1, max_length=MAX_FORBIDDEN_TEXT_CHARS), AfterValidator(_forbidden_text)]],
    Field(min_length=1, max_length=MAX_FORBIDDEN_TEXTS),
]


def validate_forbidden_texts(scorer: str, expected: Any, must_not_contain: list[str] | None) -> None:
    """Reject a case whose required text or choice is itself forbidden."""
    if must_not_contain is None or scorer not in {"exact", "contains", "choice"} or not isinstance(expected, str):
        return
    from giraffe.fixtures import forbidden_matches

    found = forbidden_matches(expected, must_not_contain)
    if found:
        raise ValueError("the expected answer contains must_not_contain text "
                         + ", ".join(json.dumps(text, ensure_ascii=False) for text in found)
                         + ", so this case can never pass")


DatasetScorer = Literal["judge", "exact", "choice"]
DATASET_SCORERS = get_args(DatasetScorer)


def _validate_choice_expected(value: Any, info: ValidationInfo) -> Any:
    if info.data.get("scorer") != "choice":
        return value
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z]", value.strip()):
        raise ValueError("Multiple choice requires one expected letter (A-Z)")
    return value.strip().upper()


class RequestPackCase(Model):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, hide_input_in_errors=True,
                              serialize_by_alias=True)
    fixture_id: str = Field(min_length=1)
    messages: list[RequestPackMessage] = Field(min_length=1)
    weight: float = Field(default=1, gt=0)
    scorer: Literal["none", "exact", "contains", "choice", "json", "judge"]
    expected: Any = Field(default=None, validate_default=True)
    _validate_expected = field_validator("expected")(_validate_choice_expected)
    rubric: str | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    max_tokens: int | None = Field(default=None, ge=1)
    options: dict[str, Any] = Field(default_factory=dict)
    # Tools offered to the model, sent as the request's `tools`; Giraffe never runs them.
    tools: list[dict[str, Any]] | None = Field(default=None, min_length=1)
    must_not_contain: ForbiddenTexts | None = None

    @field_validator("tools", mode="before")
    @classmethod
    def drop_null_tool_fields(cls, tools):
        return [_without_null_tool_fields(tool) for tool in tools] if isinstance(tools, list) else tools

    @property
    def answer_checked(self) -> bool:
        return self.scorer != "none" or self.must_not_contain is not None

    @model_serializer(mode="wrap")
    def serialize_case(self, handler):
        value = handler(self)
        if self.tools is None:
            value.pop("tools", None)
        if self.must_not_contain is None:
            value.pop("must_not_contain", None)
        if "expected" not in self.model_fields_set:
            value.pop("expected", None)
        elif self.expected is None:
            # Null is an assertion; ordinary default exclusion must not erase it.
            value["expected"] = None
        return value

    @model_validator(mode="after")
    def validate_case(self):
        if not self.fixture_id.strip():
            raise ValueError("fixture_id must contain text")
        if self.scorer in {"exact", "contains", "judge"} and (
            not isinstance(self.expected, str) or not self.expected.strip()
        ):
            raise ValueError("exact/contains/judge requires a non-empty expected answer")
        if self.scorer == "json":
            if self.schema_ is None:
                raise ValueError("json scorer requires a schema")
            validated_json_schema(self.schema_, self.expected,
                                  expected_provided="expected" in self.model_fields_set)
        elif self.schema_ is not None:
            raise ValueError("schema is only supported for the json scorer")
        if self.scorer == "none" and self.expected is not None:
            raise ValueError("unscored cases cannot have an expected answer")
        if self.rubric is not None:
            if self.scorer != "judge" or not self.rubric.strip():
                raise ValueError("rubric requires a judge scorer and non-empty text")
        validate_pack_options(self.options)
        validate_stack(self.messages)
        if self.tools is not None:
            validate_tool_definitions(self.tools, require_parameters=False)
        validate_forbidden_texts(self.scorer, self.expected, self.must_not_contain)
        return self

    @property
    def uses_tools(self) -> bool:
        return self.tools is not None or any(message.uses_tools for message in self.messages)


class RequestPack(Model):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)
    version: Literal[1]
    cases: list[RequestPackCase] = Field(min_length=1, max_length=MAX_REQUEST_PACK_CASES)

    @property
    def has_images(self) -> bool:
        return any(image_count(message.content) for case in self.cases for message in case.messages)

    @property
    def images_omitted(self) -> bool:
        return any(images_omitted(message.content) for case in self.cases for message in case.messages)

    @model_validator(mode="after")
    def validate_pack(self):
        ids = [case.fixture_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("request pack case fixture_id values must be unique")
        try:
            encoded = json.dumps(self.model_dump(by_alias=True, exclude_defaults=True),
                                 ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, TypeError, UnicodeError) as error:
            raise ValueError("request pack must contain finite JSON values") from error
        # The omitted form of a small image is longer than its data, and a pack that holds it is never sent.
        if len(encoded) > MAX_REQUEST_PACK_BYTES and not self.images_omitted:
            raise ValueError("request pack exceeds 1 MiB")
        return self


class JudgeEndpoint(Model):
    """Shared endpoint draft; execution additionally requires all identity fields."""

    name: str = ""
    url: str = ""
    model: str = ""
    api_key_env: str | None = None
    headers_env: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_endpoint(self):
        from urllib.parse import urlsplit

        if self.url:
            parsed = urlsplit(self.url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or any(
                (parsed.username is not None, parsed.password is not None, parsed.fragment)
            ):
                raise ValueError("judge url must be an http(s) endpoint without credentials/fragment")
            _validate_inference_query(parsed.query)
        references = [*self.headers_env.values(), *([self.api_key_env] if self.api_key_env else [])]
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) for value in references):
            raise ValueError("judge credentials must name environment variables")
        return self


class JudgingConfig(Model):
    judges: list[JudgeEndpoint] = Field(default_factory=list, max_length=8)
    concurrency: int = Field(default=2, ge=1, le=MAX_SIMULTANEOUS_REQUESTS)
    request_timeout_seconds: float = Field(default=30, gt=0)
    max_duration_seconds: float = Field(default=300, gt=0)
    max_output_tokens: int = Field(default=256, ge=1)
    ca_bundle: str | None = None
    proxy: str | None = None

    @model_validator(mode="after")
    def validate_judging(self):
        from urllib.parse import urlsplit

        names = [judge.name for judge in self.judges if judge.name]
        if len(names) != len(set(names)):
            raise ValueError("judge names must be unique")
        if self.proxy:
            parsed = urlsplit(self.proxy)
            if parsed.scheme not in {"http", "https", "socks5", "socks5h"} or not parsed.hostname or any(
                (parsed.username, parsed.password, parsed.query, parsed.fragment)
            ):
                raise ValueError("judge proxy must be a proxy URL without credentials/query/fragment")
        return self


class JudgeVote(PersistedModel):
    judge: str
    url: str
    model: str
    verdict: StrictBool | None = None
    status: Literal["completed", "error"]
    error_category: str | None = None
    http_status: int | None = Field(default=None, description="HTTP status of an http_error vote.")
    reason: str | None = None
    observed_model: str | None = None

    @model_serializer(mode="wrap")
    def serialize_optional_status(self, handler):
        result = handler(self)
        if self.http_status is None:
            result.pop("http_status", None)
        return result


class RequestJudgement(PersistedModel):
    status: Literal["pass", "fail", "inconclusive"]
    votes: list[JudgeVote] = Field(default_factory=list)


class ScaleDownConfig(Model):
    """One externally controlled replica removal with finite traffic windows."""
    target: str = Field(min_length=1, max_length=256)
    long_fixture: str = Field(default="generation.copy.v1", min_length=1, max_length=256)
    followup_fixture: str = Field(default="short.copy.v2", min_length=1, max_length=256)
    requests_per_second: float = Field(default=1, gt=0, le=MAX_TRAFFIC_RATE)
    concurrency: int = Field(default=4, ge=2, le=MAX_SIMULTANEOUS_REQUESTS, strict=True)
    long_cohort_size: int = Field(default=2, ge=1, le=MAX_SIMULTANEOUS_REQUESTS - 1, strict=True)
    min_baseline_samples: int = Field(default=2, ge=1, le=MAX_ARRIVAL_REQUESTS, strict=True)
    min_overlap_samples: int = Field(default=1, ge=1, le=MAX_SIMULTANEOUS_REQUESTS - 1, strict=True)
    min_post_samples: int = Field(default=5, ge=1, le=MAX_ARRIVAL_REQUESTS, strict=True,
                                  description="Minimum valid follow-up responses in each drain and post-exit window.")
    baseline_timeout_seconds: float = Field(default=30, gt=0, le=MAX_STAGE_SECONDS)
    event_timeout_seconds: float = Field(default=120, gt=0, le=MAX_STAGE_SECONDS)
    grace_seconds: float = Field(default=30, gt=0, le=MAX_STAGE_SECONDS)
    grace_anchor: Literal["removal_requested", "drain_effective"] = "drain_effective"
    post_seconds: float = Field(default=10, gt=0, le=MAX_STAGE_SECONDS)
    completion_seconds: float = Field(default=30, gt=0, le=MAX_STAGE_SECONDS)

    @model_validator(mode="after")
    def bounded_scenario(self):
        if self.concurrency <= self.long_cohort_size:
            raise ValueError("scale_down concurrency must leave at least one slot beyond the long cohort")
        if self.max_sending_seconds > MAX_STAGE_SECONDS:
            raise ValueError("scale_down sending windows exceed the maximum stage duration")
        if self.min_overlap_samples > self.long_cohort_size:
            raise ValueError("scale_down long cohort must cover min_overlap_samples")
        if self.max_requests > MAX_PLANNED_ARRIVALS:
            raise ValueError("scale_down exceeds the maximum planned arrivals")
        return self

    @property
    def max_requests(self) -> int:
        return self.min_baseline_samples + self.long_cohort_size + math.ceil(self.requests_per_second * self.max_sending_seconds)

    @property
    def max_sending_seconds(self) -> float:
        return self.baseline_timeout_seconds + self.event_timeout_seconds + self.grace_seconds + self.post_seconds

    @property
    def max_duration_seconds(self) -> float:
        return self.max_sending_seconds + self.completion_seconds


MAX_SCALE_DOWN_SNAPSHOTS = 4096
ScaleDownIdentifier = Annotated[str, Field(min_length=1, max_length=256)]


class ScaleDownMarker(Model):
    """Operator intent; never a backend lifecycle fact."""
    event_id: ScaleDownIdentifier
    nonce: ScaleDownIdentifier
    target: ScaleDownIdentifier
    replica_id: ScaleDownIdentifier | None = None
    source: ScaleDownIdentifier
    operator_at: str | None = Field(default=None, max_length=128)


class ScaleDownLifecycleFact(Model):
    event_id: ScaleDownIdentifier
    sequence: int = Field(ge=0, strict=True)
    time_ms: float = Field(ge=0, description="Time in the export's source clock, not runner monotonic time.")
    kind: Literal["removal_requested", "drain_effective", "request_admitted", "request_completed", "replica_terminated"]
    replica_id: ScaleDownIdentifier
    request_id: ScaleDownIdentifier | None = None
    attempt_id: ScaleDownIdentifier | None = None
    outcome: Literal["completed", "failed", "cancelled"] | None = None

    @model_validator(mode="after")
    def attempt_identity(self):
        if self.kind in {"request_admitted", "request_completed"} and (self.request_id is None or self.attempt_id is None):
            raise ValueError("request lifecycle facts require request_id and attempt_id")
        return self


class ScaleDownInventory(Model):
    event_id: ScaleDownIdentifier
    sequence: int = Field(ge=0, strict=True)
    time_ms: float = Field(ge=0)
    replicas: list[ScaleDownIdentifier] = Field(max_length=MAX_SIMULTANEOUS_REQUESTS)

    @field_validator("replicas")
    @classmethod
    def unique_incarnations(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("replica inventory requires unique incarnation IDs")
        return values


class ScaleDownCoverage(Model):
    replica_id: ScaleDownIdentifier
    start_sequence: int = Field(ge=0, strict=True)
    end_sequence: int = Field(ge=0, strict=True)
    complete: StrictBool = False
    scope: Literal["all", "giraffe"] = "giraffe"
    gaps: list[Annotated[int, Field(ge=0, strict=True)]] = Field(default_factory=list, max_length=MAX_SANITIZE_ITEMS)
    truncated: StrictBool = False

    @model_validator(mode="after")
    def ordered_interval(self):
        if self.start_sequence > self.end_sequence:
            raise ValueError("coverage start_sequence must not exceed end_sequence")
        return self


class ScaleDownLifecycleExport(Model):
    """Explicit collector claims, separate from ordinary deployment metadata."""
    schema_version: Literal[1] = 1
    target: ScaleDownIdentifier
    source: ScaleDownIdentifier
    clock_id: ScaleDownIdentifier
    through_sequence: int = Field(ge=0, strict=True)
    captured_at: str | None = Field(default=None, max_length=128,
        description="UTC ISO timestamp when the source sampled this export; absent means unmapped time.")
    clock_uncertainty_ms: float | None = Field(default=None, ge=0, le=60000,
        description="Upper bound on source UTC clock error; required for a UTC-to-runner mapping.")
    inventories: list[ScaleDownInventory] = Field(default_factory=list, max_length=MAX_SANITIZE_ITEMS)
    events: list[ScaleDownLifecycleFact] = Field(default_factory=list, max_length=MAX_SANITIZE_ITEMS)
    coverage: list[ScaleDownCoverage] = Field(default_factory=list, max_length=MAX_SANITIZE_ITEMS)


class ScaleDownSnapshot(Model):
    collected_start_ms: float = Field(ge=0)
    collected_end_ms: float = Field(ge=0)
    capture_start_ms: float | None = Field(default=None, ge=0,
        description="Earliest source capture in runner monotonic offsets, mapped by the collector, never accepted from export JSON.")
    capture_end_ms: float | None = Field(default=None, ge=0,
        description="Latest source capture in runner monotonic offsets; absent mapping cannot establish request overlap.")
    export: ScaleDownLifecycleExport

    @model_validator(mode="after")
    def ordered_capture(self):
        if self.collected_start_ms > self.collected_end_ms:
            raise ValueError("collector interval is reversed")
        if (self.capture_start_ms is None) != (self.capture_end_ms is None):
            raise ValueError("both capture interval bounds are required")
        if self.capture_start_ms is not None and self.capture_start_ms > self.capture_end_ms:
            raise ValueError("capture interval is reversed")
        return self


class ScaleDownEvidence(Model):
    schema_version: Literal[1] = 1
    timing_health: dict[str, Any] | None = Field(default=None,
        description="Existing client timing-health snapshot frozen at the scenario boundary; retained for offline qualification.")
    timing_threshold_ms: float | None = Field(default=None, ge=0,
        description="Existing timing qualification threshold frozen with the scenario health snapshot.")
    armed_ms: float | None = Field(default=None, ge=0)
    marker: ScaleDownMarker | None = None
    marker_accepted_ms: float | None = Field(default=None, ge=0)
    marker_received_ms: float | None = Field(default=None, ge=0)
    snapshots: list[ScaleDownSnapshot] = Field(default_factory=list, max_length=MAX_SCALE_DOWN_SNAPSHOTS)
    baseline_request_ids: list[ScaleDownIdentifier] = Field(default_factory=list, max_length=MAX_PLANNED_ARRIVALS)
    long_request_ids: list[ScaleDownIdentifier] = Field(default_factory=list, max_length=MAX_SIMULTANEOUS_REQUESTS)
    followup_request_ids: list[ScaleDownIdentifier] = Field(default_factory=list, max_length=MAX_PLANNED_ARRIVALS)
    attribution_conflict_request_ids: list[ScaleDownIdentifier] = Field(default_factory=list,
        max_length=MAX_SIMULTANEOUS_REQUESTS + MAX_PLANNED_ARRIVALS)
    answer_started_ms: dict[ScaleDownIdentifier, Annotated[float, Field(ge=0)]] = Field(default_factory=dict,
        description="First real answer content observed by the client callback, in runner monotonic offsets.")
    post_started_ms: float | None = Field(default=None, ge=0)
    post_ended_ms: float | None = Field(default=None, ge=0)
    dropped_post_requests: int = Field(default=0, ge=0, strict=True)
    stop_reason: str | None = Field(default=None, max_length=1024)
    limitations: list[str] = Field(default_factory=list, max_length=MAX_SANITIZE_ITEMS)


class ScaleDownSubresult(Model):
    status: Literal["pass", "fail", "inconclusive"]
    summary: str
    evidence_ids: list[str] = Field(default_factory=list)
    request_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class RunConfig(Model):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)
    targets: list[Target] = Field(min_length=1)
    config_version: Annotated[Literal[2], BeforeValidator(TypeAdapter(StrictInt).validate_python)] = Field(default=2,
        description="Supported configuration version; normalized exports use version 2.")
    default_concurrency: int = Field(default=4, ge=1, le=MAX_SIMULTANEOUS_REQUESTS)
    concurrency: int | None = Field(default=None, ge=1, le=MAX_SIMULTANEOUS_REQUESTS,
                             description="Maximum simultaneous target requests across the run, chosen by the user; not detected hardware capacity.")
    max_requests: int | None = Field(default=None, ge=1,
                              description="Maximum inference requests charged across all targets; the connection preflight and readiness probe after a cold-start restart are not charged and are reported as exempt, while scheduled requests can use budget without being sent to the endpoint and AI judge calls use separate limits.")
    max_duration_seconds: float | None = Field(default=None, gt=0)
    max_memory_mb: int = Field(default=4096, ge=0,
        description="Maximum memory (RAM growth during this run) in MiB, sampled about once per second; 0 disables. Exceeding it stops unfinished work with partial evidence.")
    request_timeout_seconds: float = Field(default=300, gt=0)
    readiness_timeout_seconds: float = Field(default=180, gt=0)
    max_output_tokens: int = Field(default=128, ge=1)
    context_limit: int = Field(default=4096, ge=128)
    samples: int = Field(default=6, ge=1)
    sustained_seconds: float = Field(default=5, ge=0)
    stop_after_errors: int = Field(default=20, ge=1)
    unresponsive_after_failures: int | None = Field(default=5, ge=0,
        description="Stop a target after this many consecutive no-body inference failures and unresponsive_for_seconds of silence. 0 or null disables. Readiness and intentional deadlines/cancellations are excluded; stress and prompt processing speed timeouts do not count.")
    unresponsive_for_seconds: float = Field(default=45, gt=0,
        description="Minimum seconds without response body data before the target stops (default 45s; 5 failures). Body bytes, including error bodies and partial streams, reset the policy; headers alone do not.")
    checks: list[str] = Field(default_factory=lambda: list(DEFAULT_CHECKS))
    structured_json: bool = False
    metrics: bool = False
    metrics_interval_seconds: float = Field(default=1, ge=.1, le=60)
    gpu_min_observation_seconds: float = Field(default=30, ge=0,
        description="Minimum GPU observation window; match exporter refresh, independently of scrape interval. Bounded by run duration.")
    metrics_timeout_seconds: float = Field(default=2, gt=0, le=10)
    metrics_max_samples: int = Field(default=256, ge=2, le=4096)
    metrics_max_series: int = Field(default=128, ge=1, le=1024)
    cache_pressure_threshold: float = Field(default=.9, gt=0, le=1)
    scale_down: ScaleDownConfig | None = None
    prefix: Prefix | None = None
    prefill: Prefill | None = None
    load_test: LoadTestSettings = Field(default_factory=LoadTestSettings)
    _preparation_residency: dict = PrivateAttr(default_factory=dict)
    _preflight_gpu_memory: dict = PrivateAttr(default_factory=dict)
    _request_timeout_check: str | None = PrivateAttr(default=None)
    _preflight_context_windows: dict = PrivateAttr(default_factory=dict)
    _concurrency_warnings: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    sessions: Sessions | None = None
    multi_user: MultiUser | None = None
    gateway_access: GatewayAccess | None = None
    gateway_policy: GatewayPolicy | None = None
    gateway_attribution: GatewayAttribution | None = None
    consistency: Consistency | None = None
    tool_calling: bool = False
    forced_tool_diagnostic: bool = False
    tool_checks: ToolChecks | None = None
    metrics_max_age_seconds: float = Field(default=60, gt=0)
    overlap_models: bool = False
    stream: bool = True
    request_options: dict[str, Any] = Field(default_factory=dict)
    custom_fixtures: str | None = None
    request_source: Literal["builtin", "request_pack"] = "builtin"
    request_pack: RequestPack | None = None
    judging: JudgingConfig = Field(default_factory=JudgingConfig)
    retention: Literal["all", "failures", "none"] = "failures"
    ca_bundle: str | None = None
    proxy: str | None = None
    restart_target: str | None = None
    # ID of the saved question sent as the first inference request after the restart; None sends the built-in one.
    restart_first_case: str | None = None
    limits: Limits = Field(default_factory=Limits)
    test_options: dict[str, CheckOptions] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def reject_removed_settings(cls, value):
        # Runs before extra="forbid" so removed settings name their replacement.
        if not isinstance(value, dict):
            return value
        problems = []
        version = value.get("config_version", 2)
        if type(version) is int and version != 2:
            problems.append(("config_version", f"config_version {version} is no longer supported; "
                             "use config_version: 2 and configure current settings."))
        checks = value.get("checks")
        for check in checks if isinstance(checks, (list, tuple)) else []:
            if isinstance(check, str) and check in REMOVED_LOAD_CHECKS:
                problems.append(("checks", f"{check!r} was replaced by 'load'; configure it under load_test."))
        for key, subject in REMOVED_LOAD_SETTINGS.items():
            if key in value:
                problems.append((key, f"{key!r} was removed; configure {subject} under load_test."))
        for field in ("test_options", "limits"):  # Maps that may be keyed by check id.
            options = value.get(field)
            for check in options if isinstance(options, dict) else []:
                if check in REMOVED_LOAD_CHECKS:
                    problems.append((f"{field}.{check}", f"'{field}.{check}' was removed; configure it under load_test."))
        if "restart_script_timeout_seconds" in value:
            problems.append(("restart_script_timeout_seconds", "'restart_script_timeout_seconds' was removed; "
                             "cold start uses each target's restart_command."))
        if problems:  # Raising here skips the nested validators, so report their removed keys too.
            targets = value.get("targets")
            for index, target in enumerate(targets if isinstance(targets, list) else []):
                if isinstance(target, dict) and "restart_script" in target:
                    problems.append((f"targets.{index}.restart_script",
                                     f"targets.{index}: {REMOVED_TARGET_SETTINGS['restart_script']}"))
            load_test = value.get("load_test")
            schedule = load_test.get("schedule") if isinstance(load_test, dict) else None
            if isinstance(schedule, dict) and "finish_seconds" in schedule:
                problems.append(("load_test.schedule.finish_seconds",
                                 f"load_test.schedule: {REMOVED_SCHEDULE_SETTINGS['finish_seconds']}"))
        raise_removed_settings(problems)
        return value

    @model_validator(mode="before")
    @classmethod
    def finite_request_options(cls, value):
        if not isinstance(value, dict):
            return value

        def visit(item, path):
            if isinstance(item, dict):
                for key, child in item.items():
                    visit(child, f"{path}.{key}")
            elif isinstance(item, list):
                for index, child in enumerate(item):
                    visit(child, f"{path}.{index}")
            elif isinstance(item, float) and not math.isfinite(item):
                raise ValueError(f"{path} must be a finite number")

        visit(value.get("request_options"), "request_options")
        for group, field in (("request_pack", "cases"), ("tool_checks", "fixtures"),
                             ("tool_checks", "conversations")):
            container = value.get(group)
            if isinstance(container, BaseModel):
                container = container.model_dump(mode="python")
            items = container.get(field, []) if isinstance(container, dict) else []
            if isinstance(items, list):
                for index, item in enumerate(items):
                    options = item.get("options") if isinstance(item, dict) else getattr(item, "options", None)
                    visit(options, f"{group}.{field}.{index}.options")
        return value

    @model_validator(mode="after")
    def validate_run(self) -> RunConfig:
        if "gateway_policy" in self.checks and self.gateway_policy is not None and self.gateway_policy.supported:
            for target in self.targets:
                if any(user.identity not in target.test_identities for user in self.gateway_policy.users):
                    raise ValueError("Every policy identity must be configured in each target's test_identities")
        if self.request_source == "request_pack":
            self.validate_request_pack_presence()
            if self.custom_fixtures:
                raise ValueError("request_pack cannot be combined with custom_fixtures")
            validate_pack_options(self.request_options)
            if "correctness" in self.checks and "correctness" in self.test_options:
                options = self.test_options["correctness"]
                fields = [f"test_options.correctness.{field}" for field in sorted(options.model_fields_set - {"limits"})]
                if fields:
                    raise PydanticCustomError("request_pack_override",
                        "Request-pack correctness does not support request-setting overrides: {settings}. Per-check pass criteria are supported.",
                        {"settings": ", ".join(fields), "fields": fields,
                         "values": {field: getattr(options, field.rsplit(".", 1)[-1]) for field in fields}})
        if "checks" not in self.model_fields_set:
            self.checks = [*self.checks, *(["json"] if self.structured_json else []),
                           *(["gpu"] if self.metrics else [])]
            for field, check in (("prefix", "prefix"), ("prefill", "prefill"),
                                 ("sessions", "sessions"), ("multi_user", "multi_user"),
                                 ("consistency", "consistency"), ("tool_calling", "tools"),
                                 ("tool_checks", "tools")):
                if getattr(self, field):
                    self.checks.append(check)
        self.validate_active_judges()
        self.checks = list(dict.fromkeys(self.checks))
        self.structured_json, self.metrics = "json" in self.checks, "gpu" in self.checks
        self.tool_calling = "tools" in self.checks
        if (self.tool_calling and self.tool_checks and self.tool_checks.modes
                and "stream" in self.tool_checks.modes and not self.stream):
            raise PydanticCustomError("tool_stream_conflict", "Enable streaming on Connect or choose complete tool requests.",
                                      {"fields": ["tool_checks.modes", "stream"], "values": {"stream": self.stream}})
        # Selecting a workload in the UI runs its defaults. Retain unselected
        # settings for later edits without silently selecting their checks.
        if "prefix" in self.checks and self.prefix is None:
            self.prefix = Prefix()
        if "prefill" in self.checks and self.prefill is None:
            self.prefill = Prefill()
        if "multi_user" in self.checks and self.multi_user is None:
            self.multi_user = MultiUser()
        if "sessions" in self.checks and self.sessions is None:
            self.sessions = Sessions(max_tokens=min(32, self.max_output_tokens))
        if "consistency" in self.checks and self.consistency is None:
            self.consistency = Consistency()
        names = [t.name for t in self.targets]
        if len(names) != len(set(names)):
            raise ValueError("target names must be unique")
        if set(self.checks) - set(CHECK_NAMES):
            raise ValueError("Unknown check name(s): " + ", ".join(sorted(set(self.checks) - set(CHECK_NAMES)))
                             + ". Valid names: " + ", ".join(CHECK_NAMES))
        if "scale_down" in self.checks:
            if self.scale_down is None:
                raise ValueError("scale_down requires its scenario configuration")
            if self.scale_down.target not in names:
                raise ValueError("scale_down target must name a configured target")
            if not self.stream:
                raise ValueError("scale_down requires streaming")
            if self.concurrency is not None and self.concurrency <= self.scale_down.long_cohort_size:
                raise ValueError("scale_down requires a concurrency slot beyond its long cohort")
        self.resolve_concurrency()
        if "multi_user" in self.checks and set(self.multi_user.scenarios) & {"arrivals", "recovery"}:
            from giraffe.multi_user import _planned_observation
            windows = _planned_observation(self.multi_user, include_offers=False)["windows"]
            offers = sum(window.get("scheduled_offers", 0) for window in windows)*len(self.targets)
            if offers > MAX_PLANNED_ARRIVALS:
                raise PydanticCustomError("multi_user_offers",
                    "Multi-user has {planned} total scheduled offers across population levels, phases and targets; "
                    "the maximum is {maximum}. Reduce rates, durations, population levels or targets.",
                    {"planned": offers, "maximum": MAX_PLANNED_ARRIVALS,
                     "fields": ["multi_user.levels", "multi_user.arrivals.requests_per_second",
                                "multi_user.recovery.sustained_requests_per_second", "targets"]})
        for check_id, options in self.test_options.items():
            if check_id not in CHECK_OPTION_FIELDS:
                raise PydanticCustomError("check_options", f"unsupported test_options check: {check_id}",
                                          {"fields": [f"test_options.{check_id}"]})
            fields = options.model_fields_set - {"limits"}
            unsupported = fields - CHECK_OPTION_FIELDS[check_id]
            limit_fields = options.limits.model_fields_set if options.limits else set()
            unsupported |= {f"limits.{field}" for field in limit_fields - CHECK_LIMIT_FIELDS[check_id]}
            if unsupported:
                raise PydanticCustomError("check_options", f"unsupported options for {check_id}: {', '.join(sorted(unsupported))}",
                                          {"fields": [f"test_options.{check_id}.{field}" for field in sorted(unsupported)]})
        for target in self.targets:
            if target.parent and target.parent not in names:
                raise ValueError(f"replica parent {target.parent!r} is not a configured service")
            if target.parent == target.name:
                raise ValueError("a target cannot be its own parent")
        if self.restart_target and self.restart_target not in names:
            raise ValueError("restart_target must name one configured target")
        if self.restart_first_case is not None:
            fields = {"fields": ["restart_first_case"]}
            cases = self.request_pack.cases if self.request_source == "request_pack" and self.request_pack else []
            if self.restart_first_case not in {case.fixture_id for case in cases}:
                raise PydanticCustomError("restart_first_case",
                    "restart_first_case must be the ID of one of this run's saved questions; none has the ID {case}.",
                    {"case": repr(self.restart_first_case), **fields})
            if self.restart_target and self.overlap_models and len(names) > 1:
                raise PydanticCustomError("restart_first_case",
                    "restart_first_case needs targets tested one after another: with overlap_models, another target's "
                    "requests could reach the restarted server first.", {**fields, "values": {"overlap_models": True}})
        reserved = {"model", "messages", "stream", "max_tokens", "max_completion_tokens", "n"}
        if reserved.intersection(self.request_options):
            raise ValueError("request_options cannot override model/messages/stream/token budget/n")
        if self.proxy:
            from urllib.parse import urlsplit

            proxy = urlsplit(self.proxy)
            if proxy.username or proxy.password:
                raise ValueError("put proxy credentials in HTTPS_PROXY/HTTP_PROXY, not config")
        if "load" in self.checks:
            from giraffe.load_test import validate_config
            validate_config(self)
        from giraffe.deployment import sanitize
        if self.request_source != "request_pack":
            self.request_options = sanitize(self.request_options)
        self.validate_pack_images()
        return self

    def validate_request_pack_presence(self) -> None:
        if self.request_pack is None:
            raise ValueError("request_pack is required for the selected request source")

    def sent_pack_cases(self) -> list[RequestPackCase]:
        """The saved questions this run sends: all of them in a check that uses them, or only the one after a restart."""
        if self.request_source != "request_pack" or not self.request_pack:
            return []
        if {"load", "correctness"}.intersection(self.checks):
            return self.request_pack.cases
        return [case for case in self.request_pack.cases
                if self.restart_target and case.fixture_id == self.restart_first_case]

    def validate_pack_images(self) -> None:
        if any(images_omitted(message.content) for case in self.sent_pack_cases() for message in case.messages):
            raise PydanticCustomError("request_pack_images_omitted",
                "These questions come from a saved run, which does not keep image data. "
                "Load the original request pack (--request-pack FILE) before running them.",
                {"fields": ["request_pack"]})

    def validate_active_judges(self) -> None:
        if (self.request_source == "request_pack" and self.request_pack
                and {"load", "correctness"}.intersection(self.checks)
                and any(case.scorer == "judge" for case in self.request_pack.cases)):
            if not self.judging.judges or any(
                not all(value.strip() for value in (judge.name, judge.url, judge.model))
                for judge in self.judging.judges
            ):
                raise ValueError("judge scoring requires at least one judge with a name, URL and model")

    def parallelism_requested(self, check_id: str) -> bool:
        options = self.test_options.get(check_id)
        return ("default_concurrency" in self.model_fields_set
                or bool(options and options.concurrency is not None))

    def effective_check(self, check_id: str) -> dict[str, Any]:
        """Resolve sparse overrides once; suite request settings are defaults."""
        if check_id not in CHECK_OPTION_FIELDS and check_id != "load":
            raise ValueError(f"unsupported check: {check_id}")
        if check_id == "load":
            return self.load_test.model_dump(mode="json")
        options = self.test_options.get(check_id, CheckOptions())
        special_defaults = {"cancel_after_ms": 100, "deadline_probe_ms": 50,
                            "cancel_after_chunks": 5, "cleanup_seconds": 5,
                            "trace_wait_seconds": 10}
        resolved = {}
        for field in sorted(CHECK_OPTION_FIELDS[check_id]):
            default = (self.inherited_concurrency(self.default_concurrency) if field == "concurrency"
                       else special_defaults.get(field, getattr(self, field, None)))
            override = getattr(options, field)
            value = default if override is None else override
            if check_id == "consistency" and field == "max_output_tokens" and override is None:
                value = min(DEFAULT_CONSISTENCY_OUTPUT_TOKENS, self.max_output_tokens)
            resolved[field] = value
        limits = self.limits.model_dump()
        if options.limits:
            limits.update(options.limits.model_dump(exclude_unset=True))
        supplied = self.limits.model_fields_set | (options.limits.model_fields_set if options.limits else set())
        if check_id == "first_output" and "first_output_ms" not in supplied:
            limits["first_output_ms"] = 10000
        if check_id == "generation" and "stream_gap_ms" not in supplied and not any(
                limits[key] is not None for key in ("latency_ms", "stream_gap_ms", "min_output_tokens_per_second")):
            limits["stream_gap_ms"] = 5000
        resolved["limits"] = limits
        if check_id in {"serving", "first_output"}:
            response = self.effective_response()
            resolved.update({field: response[field] for field in CHECK_OPTION_FIELDS[check_id]})
        return resolved

    def default_limit_fields(self, check_id: str) -> list[str]:
        options = self.test_options.get(check_id)
        supplied = self.limits.model_fields_set | (options.limits.model_fields_set if options and options.limits else set())
        return [name for name, value in self.effective_check(check_id).get("limits", {}).items()
                if value is not None and name not in supplied]

    def gpu_metrics_max_age_seconds(self) -> float:
        """A disabled GPU check's draft override must not affect starting conditions."""
        if "gpu" in self.checks:
            return self.effective_check("gpu")["metrics_max_age_seconds"]
        return self.metrics_max_age_seconds

    def effective_response(self) -> dict[str, Any]:
        """Response validity owns shared initial/warm requests.

        Selected first-answer overrides apply when selected Response validity has
        no explicit value for the same setting. Disabled drafts do not change work.
        """
        serving = self.test_options.get("serving", CheckOptions()) if "serving" in self.checks else CheckOptions()
        first = self.test_options.get("first_output", CheckOptions()) if "first_output" in self.checks else CheckOptions()
        resolved = {"samples": self.samples if serving.samples is None else serving.samples}
        for field in ("max_output_tokens", "request_timeout_seconds"):
            value = getattr(serving, field)
            if value is None:
                value = getattr(first, field)
            resolved[field] = getattr(self, field) if value is None else value
        return resolved

    def effective_initial(self) -> dict[str, Any]:
        """Access owns the connection request's timeout, independent of warm samples."""
        resolved = self.effective_response()
        if "access" in self.checks:
            resolved["request_timeout_seconds"] = self.effective_check("access")["request_timeout_seconds"]
        return resolved

    def inherited_concurrency(self, value: int) -> int:
        if self.concurrency is None:
            return value
        targets = len(self.targets) if self.overlap_models else 1
        return max(1, min(value, self.concurrency // targets))

    def concurrency_notices(self) -> list[dict[str, Any]]:
        return deepcopy(self._concurrency_warnings)

    def resolve_concurrency(self) -> None:
        # Only inherited settings can be reduced. Explicit work remains intact.
        self._concurrency_warnings = []
        targets = len(self.targets) if self.overlap_models else 1

        def resolve(check, field, value, explicit, field_value=None):
            effective = value if explicit else self.inherited_concurrency(value)
            if self.concurrency is None:
                return effective
            fields = [field, "concurrency"]
            values = {field: value if field_value is None else field_value, "concurrency": self.concurrency}
            if explicit and value * targets > self.concurrency:
                if targets == 1:
                    message = (f"{CATALOGUE_NAMES[check]} runs {effective:,} at once" +
                               (f" × {targets:,} endpoints" if targets > 1 else "") +
                               f", above Simultaneous limit ({self.concurrency:,}).")
                    raise ValidationError.from_exception_data("Run limits", [{
                        "type": PydanticCustomError("concurrency_conflict", message,
                                                    {"fields": fields, "values": values}),
                        "loc": tuple(field.split(".")), "input": None}])
                self._concurrency_warnings.append({"fields": fields, "values": values,
                    "check": check, "msg": f"{CATALOGUE_NAMES[check]}: Shared across {targets:,} endpoints: up to {value * targets:,} requests "
                    + f"may wait for the {self.concurrency:,}-request limit."})
            elif not explicit and value * targets > self.concurrency:
                self._concurrency_warnings.append({"fields": fields, "values": values,
                    "check": check, "effective_concurrency": effective,
                    "msg": f"{CATALOGUE_NAMES[check]} inherits {value:,} at once; Simultaneous limit ({self.concurrency:,}) allows {effective:,} per endpoint. Raise limit or Use {effective:,} for {CATALOGUE_NAMES[check]}."})
            return effective

        for check in self.checks:
            if check in CHECK_OPTION_FIELDS and "concurrency" in CHECK_OPTION_FIELDS[check]:
                override = self.test_options.get(check, CheckOptions()).concurrency
                resolve(check, f"test_options.{check}.concurrency" if override is not None else "default_concurrency",
                        override if override is not None else self.default_concurrency, override is not None)
            elif check == "sessions":
                own = self.sessions
                explicit = "concurrency" in own.model_fields_set
                actual = resolve(check, "sessions.concurrency", min(own.concurrency if explicit else 2, own.sessions), explicit, own.concurrency)
                self.sessions = own.model_copy(update={"concurrency": own.concurrency if explicit else actual})
                self.sessions.__pydantic_fields_set__ = own.model_fields_set.copy()
            elif check == "consistency":
                own = self.consistency
                explicit = "levels" in own.model_fields_set
                levels = own.levels if explicit else [1, 2]
                resolve(check, "consistency.levels", max([1, *levels]), explicit, levels)
                if not explicit:
                    self.consistency = own.model_copy(update={"levels": sorted(set(self.inherited_concurrency(n) for n in levels))})
                    self.consistency.__pydantic_fields_set__ = own.model_fields_set.copy()
            elif check == "load":
                own = self.load_test
                pattern = own.patterns.concurrent
                if (pattern.enabled or own.workloads.interference.enabled) and "levels" not in pattern.model_fields_set:
                    levels = pattern.levels
                    effective_levels = [n for n in levels if n <= self.inherited_concurrency(max(levels))] or [1]
                    if levels != effective_levels:
                        self._concurrency_warnings.append({"fields":["load_test.patterns.concurrent.levels","concurrency"],"check":"load",
                            "values": {"load_test.patterns.concurrent.levels": levels, "concurrency": self.concurrency},
                            "effective_concurrency": max(effective_levels),
                            "msg":f"Load test inherits concurrency levels {levels}; the run ceiling allows {effective_levels} per endpoint."})
                    pattern.levels = effective_levels
                    pattern.__pydantic_fields_set__.discard("levels")
    @model_serializer(mode="wrap")
    def serialize_parallelism_intent(self, handler):
        result = handler(self)
        if "default_concurrency" not in self.model_fields_set:
            result.pop("default_concurrency", None)
        if self.gateway_attribution is None:
            result.pop("gateway_attribution", None)
        if self.gateway_policy is None:
            result.pop("gateway_policy", None)
        return result

    @field_serializer("limits")
    def serialize_sanity_opt_outs(self, value, info):
        result = value.model_dump(mode=info.mode)
        for field in ("first_output_ms", "stream_gap_ms"):
            if field not in value.model_fields_set:
                result.pop(field, None)
        return result

    @field_serializer("load_test")
    def serialize_load_test(self, value, info):
        result = value.model_dump(mode=info.mode)
        if "levels" not in value.patterns.concurrent.model_fields_set:
            result["patterns"]["concurrent"].pop("levels", None)
        return result

    @field_serializer("sessions", "consistency")
    def serialize_parallel_defaults(self, value, info):
        if value is None:
            return None
        result = value.model_dump(mode=info.mode)
        # A resolved default is not an explicit setting on the next I/O round trip.
        field = "concurrency" if info.field_name == "sessions" else "levels"
        if field not in value.model_fields_set:
            result.pop(field, None)
        return result

    @field_serializer("test_options")
    def serialize_test_options(self, options: dict[str, CheckOptions]) -> dict[str, Any]:
        return {name: value.model_dump(exclude_unset=True) for name, value in options.items()}


def _check_config(config: RunConfig, check_id: str) -> RunConfig:
    """Apply one check’s effective settings while retaining its timeout source."""
    effective = config.effective_check(check_id)
    resolved = config.model_copy(update={
        key: Limits.model_validate(value) if key == "limits" else value
        for key, value in effective.items() if key in RunConfig.model_fields
    })
    options = config.test_options.get(check_id)
    resolved._request_timeout_check = check_id if options and options.request_timeout_seconds is not None else None
    return resolved


class DraftTarget(Target):
    """An endpoint being configured may not have a model selected yet."""

    model: str


class SavedConfig(RunConfig):
    """A configuration read back from a saved run, which does not keep image data. Never executed."""

    def validate_pack_images(self) -> None:
        pass


class ConfigDraft(SavedConfig):
    """Editable configuration; validate as RunConfig before any execution."""

    targets: list[DraftTarget] = Field(min_length=1)
    checks: list[str] = Field(default_factory=lambda: list(DEFAULT_CHECKS))


    def validate_request_pack_presence(self) -> None:
        # Selecting an empty dataset is a valid editing state, never a runnable one.
        pass

    def validate_active_judges(self) -> None:
        # Preview/export retain incomplete judge endpoint drafts without inference.
        pass


class RequestSpec(Model):
    model_config = ConfigDict(hide_input_in_errors=True)
    _gateway_access_credential_digest: bytes | None = PrivateAttr(default=None)
    identity: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$",
        description="Explicit gateway probe identity. Probes retain numeric response evidence, not response text.")
    condition_id: str | None = None
    fixture_id: str
    scenario: str
    check_ids: list[str]
    messages: list[dict[str, Any]]
    scorer: Literal["none", "exact", "contains", "choice", "json", "tool", "judge", "label"] = "none"
    expected: Any = Field(default=None, validate_default=True)
    _validate_expected = field_validator("expected")(_validate_choice_expected)
    expected_provided: bool = False
    rubric: str | None = None
    tool_expectation: ToolExpectation | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = True
    options: dict[str, Any] = Field(default_factory=dict)
    cancel_after_ms: float | None = Field(default=None, gt=0)
    cancel_after_chunks: int | None = Field(default=None, ge=1, le=128)
    context_position: str | None = None
    input_chars: int = 0
    request_timeout_seconds: float | None = Field(default=None, gt=0)
    deadline_source: Literal["run", "check", "load"] | None = Field(default=None, exclude=True)
    timeout_check: str | None = Field(default=None, exclude=True)
    timeout_setting: str | None = Field(default=None, exclude=True)
    _fixture_request_timeout_seconds: float | None = PrivateAttr(default=None)
    _messages_without_images: list[dict[str, Any]] | None = PrivateAttr(default=None)
    load_point: dict[str, Any] | None = None
    requested_input_tokens: int | None = None
    requested_output_tokens: int | None = None
    workload: dict[str, Any] = Field(default_factory=dict)
    must_not_contain: ForbiddenTexts | None = None

    @property
    def answer_checked(self) -> bool:
        return self.scorer != "none" or self.must_not_contain is not None

    def prepare_images(self) -> None:
        """Read and hash the images once. Copies of this request, one for each time it is sent, share the result."""
        self._messages_without_images = without_images(self.messages)

    @property
    def messages_without_images(self) -> list[dict[str, Any]]:
        return self._messages_without_images or without_images(self.messages)

    @model_serializer(mode="wrap")
    def serialize_optional_identity(self, handler):
        result = handler(self)
        for name in ("identity", "must_not_contain"):
            if getattr(self, name) is None:
                result.pop(name, None)
        return result

    @model_validator(mode="after")
    def validate_tool_expectation(self):
        if self.tool_expectation is not None and self.scorer != "tool":
            raise ValueError("tool_expectation requires the tool scorer")
        if self.scorer == "tool" and (self.expected is not None or self.schema_ is not None or self.rubric is not None):
            raise ValueError("tool scoring requires tool_expectation instead of expected/schema/rubric")
        if self.must_not_contain is not None and self.scorer in {"tool", "label"}:
            raise ValueError("must_not_contain is not supported with the tool or label scorer")
        validate_forbidden_texts(self.scorer, self.expected, self.must_not_contain)
        return self


def _persisted_model_input(model, value):
    """Ignore future fields in contracts shared by saved evidence and strict config."""
    if not isinstance(value, dict):
        return value
    result = {}
    for name, field in model.model_fields.items():
        key = field.alias if field.alias in value else name
        if key not in value:
            continue
        item = value[key]
        annotation = field.annotation
        choices = get_args(annotation) if get_origin(annotation) is not list else (annotation,)
        for choice in choices or (annotation,):
            if isinstance(choice, type) and issubclass(choice, BaseModel):
                item = _persisted_model_input(choice, item)
                break
            if get_origin(choice) is list and isinstance(item, list):
                child = get_args(choice)[0]
                if isinstance(child, type) and issubclass(child, BaseModel):
                    item = [_persisted_model_input(child, row) for row in item]
                break
        result[key] = item
    return result


class AnswerDiffSide(PersistedModel):
    """UTF-16 offsets (JavaScript string indexes) into one saved text, on grapheme boundaries."""
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    context_start: int = Field(ge=0)
    context_end: int = Field(ge=0)
    length: int = Field(ge=0)
    more_before: bool = False  # compared text exists before context_start
    more_after: bool = False  # compared text exists after context_end


class AnswerDiff(PersistedModel):
    """Where a failed exact answer departs from the expected one, as the scorer compared them."""
    # expected indexes evaluation.expected; received indexes output. summary holds counts only,
    # never answer text, so it survives every retention policy.
    kind: Literal["stopped", "continued", "changed", "empty"]
    position: int = Field(ge=1)
    summary: str
    expected: AnswerDiffSide
    received: AnswerDiffSide
    # UTF-16 ranges of output that the scorer compared (reasoning blocks excluded).
    received_spans: list[tuple[int, int]] = Field(default_factory=list)


class EvaluationEvidence(PersistedModel):
    """The actual input and answer check used for one request; never credentials."""
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False, populate_by_name=True, serialize_by_alias=True)
    messages: list[dict[str, Any]]
    scorer: str
    expected: Any = None
    expected_provided: bool = False
    rubric: str | None = None
    tool_expectation: ToolExpectation | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    must_not_contain: ForbiddenTexts | None = None

    @model_serializer(mode="wrap")
    def serialize_optional_forbidden(self, handler):
        result = handler(self)
        if self.must_not_contain is None:
            result.pop("must_not_contain", None)
        return result

    @field_validator("tool_expectation", mode="before")
    @classmethod
    def tolerate_saved_tool_fields(cls, value):
        return _persisted_model_input(ToolExpectation, value)


class GatewayResponseEvidence(PersistedModel):
    _priority_model_group: str | None = PrivateAttr(default=None)
    _response_cache_hit_reported: bool = PrivateAttr(default=False)
    _saturation_bounds: tuple[Decimal, Decimal] | None = PrivateAttr(default=None)
    _reported_saturation: tuple[Decimal, ...] = PrivateAttr(default=())
    _model_tpm_unconfigured: bool = PrivateAttr(default=False)
    _model_tpm: int | None = PrivateAttr(default=None)
    _scoped_limits: dict[str, int | None] = PrivateAttr(default_factory=dict)
    error_kind: Literal["authentication", "model_access", "rate_limit", "unknown"] | None = None
    policy_rejection: Literal["key_rpm", "priority_pool", "model_capacity", "unknown"] | None = None
    request_limit: int | None = Field(default=None, ge=0)
    request_remaining: int | None = Field(default=None, ge=0)
    token_limit: int | None = Field(default=None, ge=0)
    token_remaining: int | None = Field(default=None, ge=0)
    retry_after_seconds: float | None = Field(default=None, ge=0)
    rate_limit_unit: Literal["requests", "tokens", "unknown"] | None = None
    priority_matches: bool | None = None
    limiter_version: Literal["v3"] | None = None
    priority_request_limit: int | None = Field(default=None, ge=0)
    model_rpm: int | None = Field(default=None, ge=0)
    saturation_percent: float | None = Field(default=None, ge=0, le=100)


ResponseWarning = Literal["repeated_tail", "excessive_whitespace"]
ChoiceDiagnostic = Literal["wrong_option", "missing_selection", "conflicting_selection"]
ReasoningOffResult = Literal["mismatch", "not_observed", "unverified_setting", "unverified_reply", "unverified_usage"]
RecallDiagnostic = Literal["different_casing", "extra_text", "wrong_value", "wrong_answer"]


def _exact_prefill_count(value: object) -> int | None:
    # JSON and JavaScript must agree on each exact count.
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


_PrefillTokenCount = Annotated[int | None, BeforeValidator(_exact_prefill_count)]


class PrefillPromptCounts(PersistedModel):
    """Private engine evidence when a dedicated request has no usable prompt duration."""

    source: Literal["ollama.timings"] | None = None
    processed_tokens: _PrefillTokenCount = None
    cached_tokens: _PrefillTokenCount = None

    @property
    def has_evidence(self) -> bool:
        return any(value is not None for value in (self.source, self.processed_tokens, self.cached_tokens))


class ServiceTiming(PersistedModel):
    """Two durations reported on a single non-streaming response."""

    source: Literal["litellm.openai_headers"]
    scope: Literal["non_streaming_response"]
    gateway_overhead_ms: float = Field(strict=True, ge=0)
    provider_processing_ms: float = Field(strict=True, ge=0)

    @classmethod
    def qualified(cls, value, request: dict) -> ServiceTiming | None:
        """Use the terminal outcome and body receipt, including on saved and journal reads."""
        if (value is None or request.get("stream") is not False or request.get("sent") is not True
                or request.get("not_dispatched") or request.get("status") != states.REQUEST_COMPLETED
                or request.get("valid") is not True or request.get("http_status") != 200
                or not isinstance(request.get("scenario"), str) or request["scenario"] in states.SETUP_PROBE_SCENARIOS):
            return None
        try:
            pair = cls.model_validate(value)
        except ValidationError:
            return None
        receipt, elapsed = request.get("stream_end_ms"), request.get("elapsed_ms")
        if (type(receipt) not in (int, float) or type(elapsed) not in (int, float)
                or not 0 < receipt <= elapsed <= sys.float_info.max
                or pair.gateway_overhead_ms + pair.provider_processing_ms > math.nextafter(receipt, math.inf)):
            return None
        return pair


PREFILL_SOURCES = {"llamacpp.timings": "llama.cpp", "ollama.timings": "Ollama"}


class PrefillEvidence(PersistedModel):
    """Engine-reported prompt processing for one completed request."""

    source: Literal["llamacpp.timings", "ollama.timings"]
    scope: Literal["per_request"]
    duration_ms: float = Field(gt=0)
    processed_tokens: _PrefillTokenCount = None
    cached_tokens: _PrefillTokenCount = None

    @field_validator("duration_ms", mode="before")
    @classmethod
    def finite_duration(cls, value):
        # Bound before conversion so an oversized integer cannot overflow.
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            raise ValueError("Prefill duration must be a finite positive number")
        return float(value)

    @staticmethod
    def request_is_eligible(*, status, http_status, identity, scenario) -> bool:
        return (status == states.REQUEST_COMPLETED and type(http_status) is int and http_status == 200
                and identity is None and isinstance(scenario, str) and scenario not in states.SETUP_PROBE_SCENARIOS)

    def measurements(self) -> dict:
        return self.model_dump()


class PrefillBuildEvidence(Model):
    """Private representation of a canonical build marker observed on a response."""

    model_config = ConfigDict(frozen=True)
    version: StrictInt = Field(ge=1, le=1)
    number: StrictInt = Field(ge=1, le=9_999_999_999)
    commit_sha256: str = Field(strict=True, pattern=r"^[0-9a-f]{64}$", max_length=64)

    @classmethod
    def from_fingerprint(cls, fingerprint: object) -> PrefillBuildEvidence | None:
        if not isinstance(fingerprint, str):
            return None
        match = re.fullmatch(r"b([1-9][0-9]{0,9})-([0-9a-f]{7,40})", fingerprint)
        if match is None:
            return None
        number, commit = match.groups()
        if not commit.strip("0"):
            return None
        return cls(version=1, number=int(number),
                   commit_sha256=hashlib.sha256(commit.encode("ascii")).hexdigest())

    @property
    def binding_sha256(self) -> str:
        binding = f"prefill-build:{self.version}:{self.number}:{self.commit_sha256}"
        return hashlib.sha256(binding.encode("ascii")).hexdigest()


class ReasoningOff(PersistedModel):
    """What a request for no reasoning asked for and what the reply showed."""

    setting: str
    result: ReasoningOffResult
    # Where the reply carried reasoning text. It outlives the text, which retention may clear.
    evidence: list[Literal["field", "inline"]]


class RequestRecord(PersistedModel):
    identity: str | None = None
    gateway_evidence: GatewayResponseEvidence | None = None

    @field_validator("service_timing", mode="before")
    @classmethod
    def optional_service_timing(cls, value, info: ValidationInfo):
        return ServiceTiming.qualified(value, info.data)

    @field_validator("prefill", "prefill_prompt_counts", mode="wrap")
    @classmethod
    def optional_prefill(cls, value, handler, info: ValidationInfo):
        # Optional diagnostics cannot invalidate other evidence in a saved record.
        if value is None or not PrefillEvidence.request_is_eligible(
            status=info.data.get("status"), http_status=info.data.get("http_status"),
            identity=info.data.get("identity"), scenario=info.data.get("scenario"),
        ):
            return None
        counts_only = info.field_name == "prefill_prompt_counts"
        if counts_only and (info.data.get("check_ids") != ["prefill"] or info.data.get("prefill") is not None):
            return None
        try:
            evidence = handler(value)
        except ValidationError:
            return None
        if counts_only and not evidence.has_evidence:
            return None
        return evidence

    @field_validator("prefill_build", "prefill_build_sha256", mode="wrap")
    @classmethod
    def optional_prefill_build(cls, value, handler):
        try:
            return handler(value)
        except ValidationError:
            return None

    @model_validator(mode="after")
    def bind_prefill_build(self):
        if self.prefill_build is None and self.prefill_build_sha256 is None:
            return self
        if (self.check_ids != ["prefill"] or self.prefill is None or self.prefill_build is None
                or self.prefill_build_sha256 != self.prefill_build.binding_sha256):
            self.prefill_build = None
            self.prefill_build_sha256 = None
        return self

    @field_validator("server_message", mode="wrap")
    @classmethod
    def optional_server_message(cls, value, handler):
        try:
            return handler(value)
        except ValidationError:
            # An invalid optional excerpt must not discard the request's measurements.
            return None

    @model_serializer(mode="wrap")
    def serialize_optional_evidence(self, handler):
        result = handler(self)
        if not self.response_warnings:
            result.pop("response_warnings", None)
        if not self.tool_call_reply:
            result.pop("tool_call_reply", None)
        if not self.tool_calls_stripped:
            result.pop("tool_calls_stripped", None)
        for name in ("prefill", "prefill_prompt_counts", "prefill_build", "prefill_build_sha256",
                     "identity", "gateway_evidence", "service_timing",
                     "retry_after_seconds", "sent",
                     "requested_stream_logprobs", "requested_stream_usage", "answer_diff",
                     "forbidden_matches", "choice_diagnostic", "recall_diagnostic", "score_code",
                     "error_code", "exception_class", "server_message", "answer_tokens",
                     "reasoning_off"):
            if getattr(self, name) is None:
                result.pop(name, None)
        return result
    _request_slot: int | None = PrivateAttr(default=None)
    _budget_exempt: bool = PrivateAttr(default=False)
    _budget_exemption: str | None = PrivateAttr(default=None)
    _budget_request_slot: int | None = PrivateAttr(default=None)
    _timeout_fixture: dict | None = PrivateAttr(default=None)
    _timing_started_monotonic: float | None = PrivateAttr(default=None)
    # In-memory only: every model name in the reply. A gateway can name the served model in one stream event and the
    # requested model in another, and observed_model keeps only the last.
    _observed_models: set[str] = PrivateAttr(default_factory=set)
    # In-memory only: OpenAI-compatible build marker (Ollama sends "fp_ollama"),
    # used to name the engine in load-test advice; never persisted.
    _system_fingerprint: str | None = PrivateAttr(default=None)
    # In-memory only, unredacted, and only with a declared placement: the reply's server ID headers, and every
    # model name it carried under "model" (``observed_model`` keeps the last).
    _named: dict[str, set[str]] = PrivateAttr(default_factory=dict)
    _prefill_build_invalid: bool = PrivateAttr(default=False)
    _prefill_candidate: PrefillEvidence | PrefillPromptCounts | None = PrivateAttr(default=None)
    _service_timing_candidate: ServiceTiming | None = PrivateAttr(default=None)
    _gateway_key_hash: str | None = PrivateAttr(default=None)
    _gateway_terminal_usage: bool = PrivateAttr(default=False)
    _gateway_access_routing_issue: str | None = PrivateAttr(default=None)
    _gateway_access_refusal: bool = PrivateAttr(default=False)
    _gateway_access_metered_reasoning: bool = PrivateAttr(default=False)
    _request_body_sent_monotonic: float | None = PrivateAttr(default=None)
    id: str
    target: str
    fixture_id: str
    scenario: str
    condition_id: str | None = None
    intentional: bool = False
    # Transport entry is explicit: runner dispatch_ms also covers client preparation.
    not_dispatched: bool = False
    check_ids: list[str]
    started_at: str
    status: Literal["completed", "failed", "timeout", "cancelled"]
    http_status: int | None = None
    prefill: PrefillEvidence | None = None
    # Private evidence for the dedicated workload. Public views omit it.
    prefill_prompt_counts: PrefillPromptCounts | None = Field(default=None, repr=False)
    prefill_build: PrefillBuildEvidence | None = Field(default=None, repr=False)
    prefill_build_sha256: str | None = Field(default=None, repr=False, strict=True)
    retry_after_seconds: float | None = Field(default=None, ge=0)
    sent: StrictBool | None = Field(
        default=None,
        description="Whether inference was sent to the endpoint (including attempts that failed to connect); absent when unrecorded in older reports.",
    )
    response_body_bytes: int = Field(default=0, ge=0)
    error: str | None = None
    # Machine-readable label of ``error`` (reason_codes.REQUEST_ERROR_CODES); readers
    # use it, never the sentence. ``exception_class`` names the exception where the
    # sentence states one.
    error_code: str | None = None
    exception_class: str | None = None
    server_message: str | None = Field(
        default=None,
        max_length=MAX_SERVER_MESSAGE_CHARS,
        description="Sanitized excerpt of a non-2xx response body, omitted when retention is none.",
    )
    request_timeout_seconds: float | None = None
    deadline_source: Literal["run", "check", "load"] = "run"
    timeout_check: str | None = None
    timeout_setting: str | None = None
    termination_reason: str | None = None
    termination_limit_seconds: float | None = None
    server_request_id: str | None = None
    client_cancelled_at_ns: int | None = None
    client_cancelled_monotonic_ns: int | None = None
    client_cancelled_ms: float | None = None
    elapsed_ms: float = 0
    stream_end_ms: float | None = None
    # Version 0 denotes saved records without receipt-event evidence. All times
    # below are monotonic milliseconds relative to the same request timer.
    timing_schema: int = 0
    first_token_ms: float | None = None
    first_token_reason: str | None = "Timing schema predates client content-event collection."
    output_events: list[dict[str, Any]] = Field(default_factory=list)
    output_events_truncated: bool = False
    # The second useful answer SSE event may arrive in the first answer read.
    second_answer_event_ms: float | None = Field(default=None, ge=0)
    answer_read_timestamps_ms: list[float] = Field(default_factory=list)
    reasoning_read_timestamps_ms: list[float] = Field(default_factory=list)
    read_timestamps_truncated: bool = False
    first_output_ms: float | None = None
    last_output_ms: float | None = None
    answer_chunks: int = 0
    generation_chunks: int = 0
    # Generation chunks of the stream read that carried finish_reason; None when read ends are unknown.
    final_read_generation_chunks: int | None = Field(default=None, ge=0)
    answer_reads: int = 0
    answer_chars: int = 0
    first_read_answer_chars: int = 0
    first_read_output_tokens: int | None = Field(default=None, strict=True, ge=0)
    last_read_output_tokens: int | None = Field(default=None, strict=True, ge=0)
    read_output_tokens_source: Literal["usage", "logprobs"] | None = None
    first_reasoning_ms: float | None = None
    max_stream_gap_ms: float | None = None
    completion_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    input_tokens: int | None = None
    output_chars: int = 0
    output: str = ""
    reasoning: str = ""
    reasoning_stripped: bool = False
    # Present only when the request asked for no reasoning. Never affects the score or validity.
    reasoning_off: ReasoningOff | None = None
    chunks: int = 0
    stream_terminated: bool = False
    finish_reason: str | None = None
    # A saved question answered with complete tool calls, with or without text beside them.
    # The client decides this once. It stays when response bodies are not kept.
    tool_call_reply: bool = False
    # The reply called a tool, and ``tool_calls`` no longer holds the calls because response bodies are not kept.
    tool_calls_stripped: bool = False
    response_warnings: list[ResponseWarning] = Field(default_factory=list)
    valid: bool = False
    score: bool | None = None
    score_message: str | None = None
    # Machine-readable reason (reason_codes.SCORE_CODES); readers use it, never the sentence.
    score_code: str | None = None
    answer_diff: AnswerDiff | None = None
    # must_not_contain texts found in the final answer: None when not checked, [] when checked clean.
    forbidden_matches: list[str] | None = None
    # Diagnostic for a scored choice miss. No answer letters are stored here.
    choice_diagnostic: ChoiceDiagnostic | None = None
    # Diagnostic for a scored context recall miss. No answer text is stored here.
    recall_diagnostic: RecallDiagnostic | None = None
    refused: bool = False
    evaluation: EvaluationEvidence | None = None
    evaluation_error: str | None = None
    logprob_evidence: LogprobEvidence | None = None
    answer_tokens: AnswerTokens | None = None
    tool_evaluation: ToolEvaluation | None = None
    tool_request_options: dict[str, Any] | None = None
    assistant_message: dict[str, Any] | None = None
    tool_conversation: dict[str, Any] | None = None
    response_events: list[dict[str, Any]] = Field(default_factory=list)
    response_events_truncated: bool = False
    judgement: RequestJudgement | None = None
    observed_model: str | None = None
    backend_id: str | None = None
    input_chars: int = 0
    requested_max_tokens: int = 0
    stream: bool = True
    service_timing: ServiceTiming | None = None
    traffic_rate_rps: float | None = None
    traffic_class: str | None = None
    scheduled_offset_ms: float | None = None
    dispatch_lag_ms: float | None = None
    arrival_first_output_ms: float | None = None
    arrival_elapsed_ms: float | None = None

    completed_at: str | None = None
    dispatch_ms: float | None = None
    completed_ms: float | None = None
    timing_start_ms: float | None = None
    request_body_sent_ms: float | None = None
    client_preparation_ms: float | None = None
    scheduled_ms: float | None = None
    client_wait_ms: float | None = None
    overlap: int = 1
    load_point: dict[str, Any] | None = None
    requested_input_tokens: int | None = None
    requested_output_tokens: int | None = None
    workload: dict[str, Any] = Field(default_factory=dict)
    requested_stream_logprobs: StrictBool | None = None
    requested_stream_usage: StrictBool | None = None
    answer_hash: str | None = None
    request_hash: str | None = None
    history_hash: str | None = None
    cached_prompt_tokens: int | None = None
    cache_source: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)

    @computed_field
    @property
    def outcome(self) -> str:
        from .request_outcome import request_outcome

        return request_outcome(self)

    @property
    def read_gaps_ms(self) -> list[float] | None:
        """Answer-bearing network read gaps; these are not token ITL."""
        if not self.timing_schema or not self.stream or self.read_timestamps_truncated:
            return None
        return [right - left for left, right in zip(
            self.answer_read_timestamps_ms, self.answer_read_timestamps_ms[1:])]

    @property
    def reasoning_read_gaps_ms(self) -> list[float] | None:
        if not self.timing_schema or not self.stream or self.read_timestamps_truncated:
            return None
        return [right - left for left, right in zip(
            self.reasoning_read_timestamps_ms, self.reasoning_read_timestamps_ms[1:])]

    @property
    def tpot_estimate_ms(self) -> float | None:
        """Reciprocal of client-observed pace from reported answer-read counts."""
        pace = self.generation_tokens_per_second if self.timing_schema else None
        return 1000 / pace if pace is not None and pace > 0 else None

    @property
    def streamed_answer_tokens(self) -> int | None:
        events = [event for event in self.output_events if event["kind"] == "answer"]
        if self.output_tokens is None or any(event.get("token_count") is None for event in events):
            return None
        tokens = sum(event["token_count"] for event in events)
        if tokens == self.output_tokens or (self.finish_reason == "stop" and tokens == self.output_tokens - 1):
            return tokens
        return None

    @property
    def token_timing_reason(self) -> tuple[str, str] | None:
        """Why streamed logprobs cannot time this reply's answer arrivals (ITL and direct TPOT)."""
        if not self.timing_schema:
            return "no_timing", "Timing schema predates client content-event collection."
        if not self.stream:
            return "not_streamed", "Reply was not streamed."
        if not self.valid or self.status != "completed":
            return "not_complete", "A valid completed reply is required."
        if self.output_tokens is None:
            if self.completion_tokens is None:
                return "no_usage", "Reply carried no token counts."
            return "reasoning_unseparated", "Reply mixed reasoning into the token count without reasoning_tokens."
        if self.output_tokens <= 1 or self.streamed_answer_tokens == 1:
            return "short_answer", "Single-token answers have no subsequent-token interval."
        if self.output_events_truncated or self.read_timestamps_truncated:
            return "truncated", "Receipt-event evidence was truncated; collect a shorter response."
        if self.reasoning_stripped:
            return "reasoning_inline", "Inline reasoning lacks an independently aligned answer-token population."
        if self.streamed_answer_tokens is None:
            return "unproven_tokens", "Streamed logprobs do not account for every answer token or do not match usage."
        reads = {event["read_id"] for event in self.output_events if event["kind"] == "answer"}
        if len(reads) < 2:
            return "single_arrival", "Every answer token arrived in one network read."
        return None

    @property
    def answer_arrivals(self) -> list[tuple[float, int]] | None:
        """(receipt ms, proven tokens) per answer-bearing network read."""
        if self.token_timing_reason is not None:
            return None
        arrivals = {}
        for event in self.output_events:
            if event["kind"] == "answer":
                at, tokens = arrivals.get(event["read_id"], (event["at_ms"], 0))
                arrivals[event["read_id"]] = at, tokens + event["token_count"]
        return list(arrivals.values())

    @property
    def tpot_direct_ms(self) -> float | None:
        """Mean answer-token interval after the first answer read.

        Tokens in the first read all arrived at its receipt time, so none of them
        has an interval; later reads keep their actual shared receipt time.
        """
        arrivals = self.answer_arrivals
        if arrivals is None:
            return None
        return (arrivals[-1][0] - arrivals[0][0]) / (self.streamed_answer_tokens - arrivals[0][1])

    @property
    def itl_ms(self) -> list[float] | None:
        """Gaps between answer arrivals; tokens sharing a network read form one arrival."""
        arrivals = self.answer_arrivals
        if arrivals is None:
            return None
        return [right[0] - left[0] for left, right in zip(arrivals, arrivals[1:])]

    @property
    def stream_gap_applicable(self) -> bool:
        return not (self.stream and self.answer_reads <= 1 and self.completion_tokens in (1, 2))

    @property
    def measured_stream_gap(self) -> bool:
        return self.stream and self.answer_reads >= 2 and self.max_stream_gap_ms is not None

    @property
    def returned_tool_calls(self) -> bool:
        """Structural events survive removal of tool names and arguments."""
        return (self.tool_call_reply or self.tool_calls_stripped or bool(self.tool_calls)
                or any(event.get("kind") == "tool_call" for event in self.response_events)
                or any(event.get("kind") == "tool_arguments" for event in self.output_events))

    @property
    def generation_pace_reason(self) -> tuple[str, str] | None:
        """Why answer-read boundary counts cannot establish generation pace."""
        if not self.valid or self.status != "completed":
            return "not_complete", "A valid completed reply is required."
        if not self.stream:
            return "not_streamed", "Reply was not streamed."
        if self.returned_tool_calls:
            return "tool_call", "Tool-call replies do not establish answer-token pace."
        if self.output_tokens is None:
            if self.completion_tokens is None:
                return "no_usage", "Reply carried no token counts."
            return "reasoning_unseparated", "Reply mixed reasoning into the token count without reasoning_tokens."
        if self.output_tokens <= 1:
            return "short_answer", "Reply had one answer token or fewer."
        if self.answer_reads == 1:
            return "single_read", "Only one network read contained visible answer text."
        if self.answer_reads < 1 and self.read_timestamps_truncated:
            return "truncated", "Answer-read timing evidence was truncated."
        if (self.answer_reads < 1 or self.first_output_ms is None or self.last_output_ms is None
                or self.last_output_ms <= self.first_output_ms):
            return "no_timing", "First/last answer times do not establish an interval."
        first, last = self.first_read_output_tokens, self.last_read_output_tokens
        if first is None or last is None or not 0 < first < last <= self.output_tokens:
            return "final_only_usage", "Token counts at the first and last answer reads were not recorded."
        if (self.reasoning_stripped or self.reasoning.strip()) and not self.reasoning_tokens:
            return "reasoning_unseparated", "Reply mixed reasoning into the token count without reasoning_tokens."
        return None

    @property
    def generation_tokens_per_second(self) -> float | None:
        """Client-observed pace from reported counts at answer-read boundaries.

        Counts describe server-generated tokens, not individual token arrival times.
        Exclude the whole first read and any tokens reported only in later trailers.
        Legacy/final-only usage cannot reconstruct either boundary.
        """
        if self.generation_pace_reason is not None:
            return None
        return (self.last_read_output_tokens - self.first_read_output_tokens) * 1000 / (self.last_output_ms - self.first_output_ms)


class Reason(PersistedModel):
    # One machine-readable cause of a check verdict (reason_codes.VERDICT_REASONS). A comment,
    # not a docstring: a docstring becomes this model's description in the public report schema.
    # No validator on purpose: saved reports must load, and verdict overlays write
    # CheckResult.reasons in place; reason_codes.check_reasons checks it.
    code: str
    params: dict[str, Any] = Field(default_factory=dict)


class CheckResult(PersistedModel):
    id: str
    target: str
    title: str
    status: Status
    required: bool = True
    summary: str
    # UI findings and actions are separate from CLI guidance retained in summary.
    finding_summary: str | None = None
    remediation: dict[str, Any] | None = None
    # A limitation of a pass/fail verdict, kept out of the verdict sentence: {label, text, next_step}.
    caveat: dict[str, str] | None = None
    # Evidence behind a short verdict (mechanism result, controls, Expected/received); shown on request.
    detail: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    # reasons[0] is the cause the summary states; later entries are context. Pass checks carry none.
    reasons: list[Reason] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def serialize_finding_metadata(self, handler):
        value = handler(self)
        for name in ("finding_summary", "remediation", "caveat", "detail"):
            if getattr(self, name) is None:
                value.pop(name, None)
        if not self.reasons:
            value.pop("reasons", None)
        return value

    @model_validator(mode="before")
    @classmethod
    def observation_defaults(cls, value: Any) -> Any:
        # Generated observations omit required; archived reports explicitly save it.
        # Keep assessment-only changes out of the workload generator's identity.
        if isinstance(value, dict) and value.get("id") == "prefix" and "required" not in value:
            value = {**value, "required": False}
            if value.get("status") == "fail":
                value["status"] = "inconclusive"
            summary = value.get("summary", "")
            if summary.startswith("no prefix reuse observed on a majority of repeats;"):
                value["summary"] = "Prefix caching not active;" + summary.split(";", 1)[1]
            elif summary.startswith("Prefix is estimated below 512 tokens;"):
                value["summary"] = "Prefix caching not active; " + summary
        return value


class TargetRequestCounts(TypedDict):
    sent: Annotated[int, Field(ge=0, description="Inference requests sent to the endpoint (including attempts that failed to connect), after local preparation succeeded.")]
    budget_counted: Annotated[int, Field(ge=0, description="Requests charged to max_requests net of refunds, including reserved offers that were never sent to the endpoint.")]
    budget_counted_unsent: Annotated[int, Field(ge=0, description="Charged offers not sent to the endpoint, including pending reservations and dropped offers without a refund.")]
    budget_exempt: Annotated[int, Field(ge=0, description="Sent inference requests exempt from max_requests.")]
    saved_observations: Annotated[int, Field(ge=0, description="Measurement records present in report.json requests after retention, excluding setup probes; evidence_dropped_count separately counts journal drops.")]
    budget_exempt_by_reason: Annotated[dict[Literal["preflight", "restart_readiness"], Annotated[int, Field(ge=0)]], Field(description="Sent exempt inference requests grouped by connection preflight or restart readiness reason.")]


class RequestCounts(TargetRequestCounts):
    available: Annotated[Literal[True], Field(description="Whether a consistent accounting snapshot is available for this run.")]
    complete: Annotated[bool, Field(description="Whether accounting covers a normally finalized run; recovered counts may be incomplete.")]
    targets: Annotated[dict[str, TargetRequestCounts], Field(description="The same request counts for each target, keyed by target name.")]


class UnavailableRequestCounts(TypedDict):
    complete: Annotated[Literal[False], Field(description="Recovered accounting is incomplete.")]
    available: Annotated[Literal[False], Field(description="No consistent accounting snapshot was saved before interruption.")]
    saved_observations: Annotated[int, Field(ge=0, description="Measurement records present in the recovered report.json requests, excluding setup probes.")]


_REQUEST_COUNTS_ADAPTER = TypeAdapter(RequestCounts)
_UNAVAILABLE_REQUEST_COUNTS_ADAPTER = TypeAdapter(UnavailableRequestCounts)


def known_request_counts(value: object) -> RequestCounts | None:
    """Return strictly validated accounting only when explicitly available."""
    if not isinstance(value, dict) or value.get("available") is not True:
        return None
    try:
        return _REQUEST_COUNTS_ADAPTER.validate_python(value, strict=True)
    except ValidationError:
        return None


def unavailable_request_counts(value: object) -> UnavailableRequestCounts | None:
    """Return a valid explicit declaration that recovered counts are unavailable."""
    if not isinstance(value, dict) or value.get("available") is not False or value.get("complete") is not False:
        return None
    try:
        return _UNAVAILABLE_REQUEST_COUNTS_ADAPTER.validate_python(value, strict=True)
    except ValidationError:
        return None


def request_counts_schema() -> dict[str, Any]:
    schema = TypeAdapter(RequestCounts).json_schema()
    schema["description"] = "Inference traffic accounting in total and for each target."
    schema["properties"]["targets"]["additionalProperties"] = schema.pop("$defs")["TargetRequestCounts"]
    return {"anyOf": [schema, TypeAdapter(UnavailableRequestCounts).json_schema()]}


class RunReport(PersistedModel):
    @cached_property
    def _stored_derived(self) -> bool:
        # Operational cache provenance is excluded from report equality and JSON.
        return False

    @cached_property
    def _source_schema(self) -> str | int | None:
        return CURRENT_SCHEMA

    @cached_property
    def _invalid_reassessment_inputs(self) -> set[tuple[str, str]]:
        return set()

    schema_version: str = CURRENT_SCHEMA
    suite_version: str = __version__
    run_id: str
    started_at: str
    finished_at: str
    overall: Status
    manifest: dict[str, Any]
    checks: list[CheckResult] = Field(default_factory=list)
    conditions: list[dict[str, Any]] = Field(default_factory=list)
    performance: dict[str, Any] = Field(default_factory=dict)
    requests: list[RequestRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    observations: dict[str, Any] = Field(default_factory=dict, json_schema_extra={
        "properties": {"request_counts": request_counts_schema()}})
    baseline: dict[str, Any] | None = None
    abort_reason: str | None = None
    limits_reached: list[str] = Field(default_factory=list)

    @model_validator(mode="wrap")
    @classmethod
    def remember_source_schema(cls, value, handler):
        report = handler(value)
        if isinstance(value, dict):
            report._source_schema = value.get("schema_version")
            from .answer_evaluation import invalid_reassessment_inputs
            report._invalid_reassessment_inputs = invalid_reassessment_inputs(value, report)
        return report

    @model_validator(mode="after")
    def aggregate_performance(self, info: ValidationInfo):
        from .performance import PERFORMANCE_SCHEMA

        # A stored summary is a cache: trust it only when this code derived it the same way.
        self._stored_derived = ("performance" in self.model_fields_set
                                and self.performance.get("performance_schema") == PERFORMANCE_SCHEMA)
        if not (info.context or {}).get("metadata_only"):
            from .performance import build_performance
            from .conditions import aggregate_conditions, scheduled_multi_user_window

            from .pack_results import refresh_saved_pack_labels

            refresh_saved_pack_labels(self)
            missing = {"performance", "conditions"} - self.model_fields_set
            # Reuses a current stored summary; derives a missing or stale one from request evidence.
            self.performance = build_performance(self)
            if "conditions" in missing or any(
                    row.get("planned_kind") != "exact" and scheduled_multi_user_window(row.get("condition_id"))
                    for row in self.conditions):
                self.conditions = aggregate_conditions(self)
        return self

    @model_validator(mode="before")
    @classmethod
    def declare_outcome_counting(cls, value):
        """Saved files without the key were counted by version 1; new reports by this build."""
        if not isinstance(value, dict) or not isinstance(value.get("manifest"), dict):
            return value
        if "outcome_counting_version" in value["manifest"]:
            return value
        from .states import OUTCOME_COUNTING_VERSION
        # A saved report always carries schema_version; a report built in memory is
        # counted by this code's request_outcome().
        version = 1 if "schema_version" in value or "report_format" in value else OUTCOME_COUNTING_VERSION
        return {**value, "manifest": {**value["manifest"], "outcome_counting_version": version}}

    @model_validator(mode="before")
    @classmethod
    def require_current_schema(cls, value):
        if not isinstance(value, dict) or "schema_version" not in value:
            return value
        if error := report_schema_error(value["schema_version"]):
            raise PydanticCustomError("report_schema", "{message}", {"message": error})
        value = {**value, "schema_version": str(value["schema_version"])}
        observations = value.get("observations", {})
        if isinstance(observations, dict) and not {"performance", "conditions"} <= value.keys():
            value["observations"] = {**observations, "derived_recomputed": True}
        return value

    @model_validator(mode="before")
    @classmethod
    def rehydrate_inputs(cls, value):
        if not isinstance(value, dict) or "report_format" not in value:
            return value
        if value["report_format"] != 2 or not isinstance(value.get("inputs"), dict):
            raise ValueError("Unsupported saved report format")
        from copy import deepcopy

        value = dict(value)
        value.pop("report_format")
        inputs = value.pop("inputs")
        from .report_inputs import verify_input

        for reference, messages in inputs.items():
            verify_input(reference, messages)
        records = value.get("requests", [])
        if not isinstance(records, list):
            raise ValueError("Saved requests must be an array")
        requests = []
        for record in records:
            if isinstance(record, dict) and "input_ref" in record:
                record = dict(record)
                reference = record.pop("input_ref")
                if (not isinstance(reference, str) or reference not in inputs
                        or not isinstance(inputs[reference], list)
                        or not isinstance(record.get("evaluation"), dict)
                        or "messages" in record["evaluation"]):
                    raise ValueError("Invalid saved input reference")
                record["evaluation"] = {**record["evaluation"],
                                        "messages": deepcopy(inputs[reference])}
            requests.append(record)
        value["requests"] = requests
        return value


def overall_status(checks: list[CheckResult], abort_reason: str | None = None, *,
                   memory_limit_interrupted: bool = False) -> Status:
    required = [check for check in checks if check.required]
    if any(check.status == "fail" for check in checks):
        return "fail"
    if memory_limit_interrupted:
        return "inconclusive"
    if any(check.status == "blocked" for check in required):
        return "blocked"
    if abort_reason or not required or any(check.status == "inconclusive" for check in required):
        return "inconclusive"
    if all(check.status == "skipped" for check in required):
        return "skipped"
    return "pass"
