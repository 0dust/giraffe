"""Bounded, shared-traffic acceptance suite for an existing inference endpoint."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import platform
import socket
import ssl
import uuid
from collections import Counter, defaultdict
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Iterable

import httpx

from giraffe import clock
from . import reason_codes as rc, states
from .stop_cause import (StopCause as StopCause, cause_of as cause_of, finished_fields as finished_fields,
                         latch_cause as latch_cause, stop_kind_of as stop_kind_of, stopping_fields as stopping_fields)
from . import __version__
from .client import LLMClient, no_response_failure
from .conditions import condition_aggregate, condition_for, request_status, scheduled_multi_user_window
from .deployment import fixture_hash
from .fixtures import (FIXTURE_VERSION, builtin_fixtures as _builtin_fixtures, load_custom_fixtures,
                       score_response, traffic_fixtures, deterministic_options, reasoning_budget, TRUNCATED_ANSWER)
from .identities import gateway_identities_only
from .check_verdicts import (CONTROL_SCENARIOS, access_remedy, answer_attribution, answer_remedy, answer_verdict, cancellation_pass, concurrency_caveat,
                             correctness_sentence, remedy_engine, load_pass, mechanism_remedy, miss_kind, misses, misses_text, parallel_remedy,
                             recovery_pass, serving_pass, timing_pass)
from .overlap import NEEDS_STREAM, max_evidenced_overlap, overlap_flags, scheduling_delay_windows, solo_flags
from .pack_results import (CACHE_NOTE, LOAD_PASS, describe_pack_passes, observed_pack_traffic,
                           pack_overlap_missing, pack_schedule_note, pack_verdict_text, repeat_pass_label)
from .request_pack import pack_identity, pack_preview, pack_specs
from .timeout_warning import TimeoutWatch, format_timeout_warning
from .request_outcome import count_outcomes, preparation_failure_reason, request_outcome
from .stats import percentile
from .local_tokenizer import TokenizerUnavailable
from .resources import PhaseSampler, SAMPLING, peak_rss_bytes
from .timing import TimingHealth, configured_metrics, exceeded_unfinished, qualified_violations, run_quality
from .models import (
    INTERNAL_CHECK_NAMES as CHECK_NAMES, CHECK_NAMES as PUBLIC_CHECK_NAMES,
    CORE_CHECKS, CheckResult, Limits, RequestRecord, RequestSpec, RunConfig, RunReport, Target,
    SHARED_BASELINE_EXCLUDED_WORKLOADS, overall_status, required_concurrency,
)


logger = logging.getLogger(__name__)
_RATE_LIMIT_FALLBACK_SECONDS = 1.0
# A context-local sink lets web runs persist evidence without changing request()
# or sharing a writer between concurrent CLI invocations.
record_sink = ContextVar("giraffe_record_sink", default=lambda record: None)
stop_cause_sink = ContextVar("giraffe_stop_cause_sink", default=lambda cause: None)
request_counts_sink = ContextVar("giraffe_request_counts_sink", default=None)
_transport_sent_callback = ContextVar("giraffe_transport_sent_callback", default=None)
_request_budget_slot = ContextVar("giraffe_request_budget_slot", default=None)


def _observe_transport_sent():
    # A shared client can dispatch concurrent requests; the callback belongs to
    # the request task's context, rather than mutable client request state.
    callback = _transport_sent_callback.get()
    if callback is not None:
        callback()


class _DispatchRefused(Exception):
    """The scheduled request never entered transport."""


def build_workload_identity(config: RunConfig) -> tuple[dict, dict]:
    """Describe selected request workloads and their shared baseline fingerprint."""
    from .workload_versions import WORKLOAD_VERSIONS
    from .workloads import WORKLOAD_CHECKS

    workload_settings = {key: (getattr(config, key).model_dump(mode="json")
                              if hasattr(getattr(config, key), "model_dump") else getattr(config, key))
                         for key, checks in WORKLOAD_CHECKS.items()
                         if checks.intersection(config.checks)}
    versions = {}
    if "prefix" in config.checks and config.prefix:
        versions["prefix"] = WORKLOAD_VERSIONS["prefix"]
    if "consistency" in config.checks and config.consistency and config.consistency.logprobs is None:
        versions["consistency"] = WORKLOAD_VERSIONS["consistency"]
    workload_identity = {"workload_versions": versions, "settings": workload_settings}
    conversations = []
    if "sessions" in config.checks and config.sessions:
        conversations.append(config.sessions)
    if "multi_user" in config.checks and config.multi_user and config.multi_user.conversations:
        conversations.append(config.multi_user.conversations)
    if any(settings.profile != "performance" for settings in conversations):
        versions["fixed_sessions"] = WORKLOAD_VERSIONS["fixed_sessions"]
    if (("sessions" in config.checks and config.sessions
         and (config.sessions.profile == "performance" or config.sessions.sampling))
            or ("multi_user" in config.checks and config.multi_user and config.multi_user.conversations)):
        versions["session_plan"] = WORKLOAD_VERSIONS["session_plan"]
    if "multi_user" in config.checks:
        from .multi_user import WINDOW_POLICY

        versions["multi_user"] = WORKLOAD_VERSIONS["multi_user"]
        workload_identity["multi_user_window_policy"] = WINDOW_POLICY
    for name in ("gateway_access", "gateway_policy", "scale_down"):
        if name in config.checks:
            versions[name] = WORKLOAD_VERSIONS[name]
    if "load" in config.checks:
        versions["load_test"] = WORKLOAD_VERSIONS["load_test"]
    if "consistency" in config.checks and config.consistency and config.consistency.logprobs:
        versions["logprob"] = WORKLOAD_VERSIONS["logprob"]
    if "tools" in config.checks:
        from .tool_checks import resolved_tool_fixtures, resolved_tool_modes

        tools_config = _check_config(config, "tools")
        if resolved_tool_fixtures(tools_config) and resolved_tool_modes(tools_config):
            versions["tools"] = WORKLOAD_VERSIONS["tools"]
        workload_identity["resolved_tool_checks"] = {
            "fixtures": [fixture.model_dump(mode="json") for fixture in resolved_tool_fixtures(config)],
            "modes": resolved_tool_modes(config),
            **({"conversations": [fixture.model_dump(mode="json") for fixture in config.tool_checks.conversations]}
               if config.tool_checks and config.tool_checks.conversations else {}),
        }
        if config.tool_checks and config.tool_checks.conversations:
            versions["tool_conversations"] = WORKLOAD_VERSIONS["tool_conversations"]
    shared_workload_hash = {}
    if SHARED_BASELINE_EXCLUDED_WORKLOADS.intersection(workload_settings):
        shared_settings = {key: value for key, value in workload_settings.items()
                           if key not in SHARED_BASELINE_EXCLUDED_WORKLOADS}
        shared_versions = {key: value for key, value in versions.items()
                           if key not in SHARED_BASELINE_EXCLUDED_WORKLOADS}
        shared_workload_hash["shared_workload_fixture_sha256"] = fixture_hash({
            **workload_identity,
            "settings": shared_settings,
            "workload_versions": shared_versions,
        })
    return workload_identity, shared_workload_hash


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _reasoning_budget(record) -> bool:
    """No answer because reasoning used Giraffe's own output budget."""
    return reasoning_budget(record)


def model_identity_warnings(config: RunConfig, records: list[RequestRecord]) -> list[str]:
    warnings = []
    for target in config.targets:
        observed = sorted({r.observed_model for r in records
                           if r.target == target.name and r.observed_model and r.observed_model != target.model})
        if observed:
            warnings.append(f"Target {target.name} requested model {target.model!r}, but responses reported "
                            + ", ".join(repr(name[:256]) for name in observed[:8])
                            + ". Model aliases may differ; verify the served model.")
    return warnings


def _stats(records: list[RequestRecord], *, separate_rate_limits: bool = False) -> dict:
    """Count errors only among ok, invalid, failed and timeout outcomes, optionally without 429s."""
    classified = records
    if separate_rate_limits:
        classified = [r for r in records if r.http_status != 429]
    outcomes = count_outcomes(classified)
    good = [r for r in classified if request_outcome(r) == "ok"]
    latencies = [r.elapsed_ms for r in good]
    output = [r.first_output_ms for r in good if r.first_output_ms is not None]
    rates = [r.output_tokens / (r.elapsed_ms / 1000) for r in good
             if r.output_tokens is not None and r.elapsed_ms > 0]
    generation_rates = [rate for r in good if (rate := r.generation_tokens_per_second) is not None]
    result = {
        "attempted": len(records), "completed": len(good),
        "failed": outcomes["failed"] + outcomes["invalid"],
        "reasoning_budget_exhausted": outcomes["budget_exhausted"],
        "timed_out": outcomes["timeout"], "cancelled": outcomes["cancelled"],
        "intentional_stop": outcomes["intentional_stop"], "not_dispatched": outcomes["not_dispatched"],
        "evaluated": outcomes["evaluated"], "error_rate": outcomes["error_rate"],
        "outcome_counts": outcomes,
        "p50_ms": percentile(latencies, .5), "p95_ms": percentile(latencies, .95),
        "first_output_p50_ms": percentile(output, .5),
        "first_output_p95_ms": percentile(output, .95),
        "max_stream_gap_ms": max((r.max_stream_gap_ms for r in good
                                   if r.max_stream_gap_ms is not None), default=None),
        "output_tokens_per_second_p50": percentile(rates, .5),
        "output_tokens_per_second_min": min(rates, default=None),
        "generation_tokens_per_second_p50": percentile(generation_rates, .5),
        "generation_tokens_per_second_min": min(generation_rates, default=None),
        "generation_rate_samples": len(generation_rates),
        "output_tokens": (None if any(r.load_point and r.output_tokens is None for r in good)
                          else sum(r.output_tokens or 0 for r in good)),
        "output_chars": sum(r.output_chars for r in good),
        "scored": sum(r.score is not None for r in records),
        "correct": sum(r.score is True for r in records),
        "actual_input_tokens": [r.input_tokens for r in records if r.input_tokens is not None],
        "unknown_input_length": sum(r.input_tokens is None for r in records),
        "actual_output_tokens": [r.output_tokens for r in records if r.output_tokens is not None],
        "unknown_output_length": sum(r.output_tokens is None for r in records),
        "finish_reasons": dict(Counter(r.finish_reason or "unknown" for r in records)),
        "measurement_window_ms": max((r.completed_ms or 0 for r in records), default=0)-min((r.dispatch_ms or 0 for r in records), default=0),
    }

    if separate_rate_limits:
        result["rate_limited"] = len(records) - len(classified)

    window = result["measurement_window_ms"]/1000
    result["completed_requests_per_second"] = result["completed"]/window if window>0 else None
    result["aggregate_output_tokens_per_second"] = result["output_tokens"]/window if window>0 and not result["unknown_output_length"] else None
    return result


def _cannot_meet_correctness(stats: dict, minimum: float) -> bool:
    """Fail only if every valid unscored completion passing would still miss the limit."""
    completed = stats["completed"]
    if not completed:
        return False
    best_possible = (stats["correct"] + completed - stats["scored"]) / completed
    return best_possible < minimum


def _stress(scenario):
    # Scheduled warmup traffic shares stress accounting with its measurement window.
    return (scenario.startswith(("context", "load_"))
            or scheduled_multi_user_window(scenario.removesuffix("_warmup"))
            or scenario in {"sustained", "recovery", "recovery_baseline", "recovery_prime", "limits",
                            "stop_control", "client_cancel", "client_deadline", "backend_cancel",
                            "cancellation_probe", "cancellation_baseline"})


def _ordinary_rate_limit_scope(scenario: str) -> bool:
    return (not _stress(scenario) and not scenario.startswith(("scale_down_", "backend_cancel_"))
            and scenario not in {"readiness", "performance_evidence_probe", "deadline_probe", "pack_loaded"})


def _context_rejection(record):
    return record.http_status in {400, 413, 422} and record.error_code == rc.CONTEXT_LENGTH_REJECTED


def _serving_failure(record, scenario):
    outcome = request_outcome(record)
    if (record.identity is not None or scenario in {"sustained", states.SETUP_PROBE_PERFORMANCE_EVIDENCE}
            or outcome not in states.REQUEST_OUTCOME_ERRORS):
        return False
    if (scenario.startswith("load_calibration_") and record.input_tokens is not None
            and outcome == "failed" and (record.http_status is None or record.http_status < 400)
            and record.error_code == rc.NO_ANSWER_OUTPUT):
        return False
    if _stress(scenario) and (outcome == "timeout" or _context_rejection(record)):
        return False
    return True


def _request_failed(record):
    outcome = request_outcome(record)
    # Local input failures still stop runaway runs, independently of server rates.
    if outcome == "not_dispatched":
        return True
    if (record.intentional or record.scenario in {"client_cancel", "client_deadline", "deadline_probe"}
            or record.error_code == rc.INTENTIONAL_CANCELLATION):
        return False
    return outcome in states.REQUEST_OUTCOME_ERRORS or outcome == "ok" and record.score is False


def _spec(spec: RequestSpec, scenario: str, checks: list[str] = ()) -> RequestSpec:
    ids = list(dict.fromkeys([*spec.check_ids, *checks]))
    if _stress(scenario):
        ids = [name for name in ids if name not in {"access", "serving", "first_output", "generation"}]
    else:
        ids = list(dict.fromkeys([*ids, "access", "serving", "first_output", "generation"]))
    return spec.model_copy(update={"scenario": scenario, "check_ids": ids})


def _scenario_checks(spec):
    if spec.scenario in {"initial", states.SETUP_PROBE_READINESS, "warm", "generation"}:
        return spec.check_ids
    return [name for name in spec.check_ids if name not in {"access", "serving", "first_output", "generation"}]


def _check_config(config: RunConfig, check_id: str) -> RunConfig:
    effective = config.effective_check(check_id)
    resolved = config.model_copy(update={
        key: Limits.model_validate(value) if key == "limits" else value
        for key, value in effective.items() if key in RunConfig.model_fields
    })
    options = config.test_options.get(check_id)
    resolved._request_timeout_check = check_id if options and options.request_timeout_seconds is not None else None
    return resolved


def builtin_fixtures(config):
    """Keep timeout provenance with fixtures at their effective config boundary."""
    fixtures = _builtin_fixtures(config)
    check = config._request_timeout_check
    return {key: [spec.model_copy(update={"deadline_source": "check" if check else "run",
                                         "timeout_check": check}) for spec in specs]
            for key, specs in fixtures.items()}


def _response_config(config, *, initial=False):
    response = config.effective_initial() if initial else config.effective_response()
    resolved = config.model_copy(update={key: response[key] for key in
                                        ("samples", "max_output_tokens", "request_timeout_seconds")})
    candidates = (["access"] if initial and "access" in config.checks else
                  [check for check in ("serving", "first_output") if check in config.checks])
    resolved._request_timeout_check = next((check for check in candidates
        if (options := config.test_options.get(check)) is not None
        and options.request_timeout_seconds is not None), None)
    return resolved


class _Peak:
    __slots__ = ("parent", "rank", "value", "live")

    def __init__(self, value):
        self.parent = self
        self.rank = 0
        self.value = value
        self.live = 1

    def root(self):
        node = self
        while node.parent is not node:
            node.parent = node.parent.parent
            node = node.parent
        return node


class _InflightPeaks:
    """Share lifetime peaks between requests instead of updating every request.

    Before a start at N, every live peak is at least N-1. Only that one
    cohort can change. Union by rank and path compression keep end lookups
    bounded (the number of distinct live cohorts cannot exceed the admitted
    concurrency); starts do constant work, without iterating active requests.
    """

    def __init__(self):
        self.counts = Counter()
        self.peaks = {}
        self.total = 0

    def __len__(self):
        return self.total

    def start(self, target):
        self.total += 1
        count = self.counts[target] + 1
        self.counts[target] = count
        peaks = self.peaks.setdefault(target, {})
        previous = peaks.pop(count - 1, None)
        current = peaks.get(count)
        token = _Peak(count)
        if current is None:
            current = token
        else:
            token.parent = current
            current.live += 1
        if previous is not None:
            if current.rank < previous.rank:
                current, previous = previous, current
            previous.parent = current
            current.live += previous.live
            current.rank += current.rank == previous.rank
        current.value = count
        peaks[count] = current
        return token

    def finish(self, target, token):
        root = token.root()
        peak = root.value
        root.live -= 1
        if not root.live:
            del self.peaks[target][peak]
        self.total -= 1
        self.counts[target] -= 1
        if not self.counts[target]:
            del self.counts[target]
            del self.peaks[target]
        return peak


def latch_report_cancellation(report, *, replace_soft: bool = True) -> StopCause:
    """Apply the cancellation fallback through the same first-wins table."""
    cause = latch_cause(cause_of(report), states.STOP_KIND_CANCELLED, replace_soft=replace_soft)
    report.observations["stop_cause"] = asdict(cause)
    report.abort_reason = cause.text
    return cause


class _Run:
    def __init__(self, config: RunConfig, progress, stop_event):
        self.config = config
        self.pack_specs = pack_specs(config)
        self.progress = progress
        self.stop = stop_event or asyncio.Event()
        self.start = clock.monotonic()
        self.deadline = self.start + config.max_duration_seconds if config.max_duration_seconds is not None else math.inf
        peak = required_concurrency(config)
        pool_size = min(peak["peak"], config.concurrency) if config.concurrency is not None else peak["peak"]
        self.ceiling_constrains_pool = config.concurrency is not None and peak["peak"] > config.concurrency
        self.max_connections = min(peak["per_target_peak"], pool_size)
        self.connection_limits = {target.name: self.max_connections for target in config.targets}
        self.deferred_tls_contexts: dict[str, ssl.SSLContext] = {}
        self.slots = asyncio.Queue(maxsize=pool_size)
        for _ in range(pool_size):
            self.slots.put_nowait(None)
        self.records: list[RequestRecord] = []
        self.timeout_watch = TimeoutWatch()
        self.record_sink = record_sink.get()
        self.stop_cause_sink = stop_cause_sink.get()
        self.request_counts_sink = request_counts_sink.get()
        from giraffe.logprobs import LogprobBudget
        self.logprob_budget = LogprobBudget()
        self.attempted = 0
        self.counted_attempted = 0
        self.budget_used = 0
        self.dropped_offers = 0
        self.budget_counts = Counter()
        self.budget_unsent_counts = Counter()
        self.saved_counts = Counter()
        self.sent_counts = Counter()
        self.charged_sent_counts = Counter()
        self.exempt_counts = defaultdict(Counter)
        self.errors = 0
        self.stop_cause: StopCause | None = None
        self.inference_finished = False
        self.rate_limit_until: dict[str, float] = {}
        self.consecutive_rate_limits: Counter[str] = Counter()
        self.rate_limit_threshold_reached = False
        self.dispatch_stopped = asyncio.Event()
        self.limits_reached = set()
        self.request_limit_scopes: set[str] = set()
        self.concurrency_limit_scopes: set[str] = set()
        self.duration_limit_scope: str | None = None
        self._gateway_only_phase = False
        self.memory_limit_reached = False
        self.memory_measured = False
        self.memory_sampling_done = False
        self.rss_at_start_bytes = None
        self.memory_interrupted_checks = set()
        # Verdict reasons the post-ladder overlays copy, set where each cause is decided.
        self.memory_limit_reason = None
        self.endpoint_abort_reasons = {}
        self.client_error_reasons = {}
        # Verdict reasons the ladder copies: a blocked restart, a backend cancellation result.
        self.restart_reasons = {}
        self.backend_cancellation_reasons = {}
        # The closed stop code of each stopped conversation, by session id (workloads.sessions_stopped_early).
        self.session_stop_codes = {}
        # The verdict reason of the branch that decided each load condition's code, by (target, condition id).
        self.load_point_reasons = {}
        # The labels of the gateway policy stop sentence (credential issue or request limit), by target,
        # and of the gateway attribution sentence last written, by target.
        self.gateway_policy_reasons = {}
        self.gateway_attribution_reasons = {}
        self._check_phases: MappingProxyType[tuple[str, str], str] = MappingProxyType({
            (target.name, check): states.CHECK_PHASE_INFERENCE
            for target in config.targets for check in config.checks
        })
        self.judging_pending = any(spec.scorer == "judge" for spec in self.pack_specs)
        self.counts = Counter()
        if config.max_requests is None:
            self.quotas = {}
        else:
            base, extra = divmod(config.max_requests, len(config.targets))
            self.quotas = {t.name: base + (i < extra) for i, t in enumerate(config.targets)}
        self.preparation_residency = {}
        self.placement_tasks: dict[str, asyncio.Task | None] = {}
        self.unfinished = defaultdict(set)
        self.observations = {t.name: {
                                     "restart": None, "metrics": []}
                             for t in config.targets}
        self.active = Counter()
        self.peak = Counter()
        self.max_lag_ms = 0.0
        self.timing_health = TimingHealth(self.start)
        self.inflight = _InflightPeaks()
        self.conditions = {}
        from .conditions import planned_conditions
        self.planned_condition_ids = {(row["target"], row["condition_id"]) for row in planned_conditions(config)}
        from .planning import count_plan
        self.request_plan_rows = count_plan(config)["rows"]
        self.endpoint_health = {t.name: {"first_attempt_seconds": None, "last_response_seconds": None,
            "consecutive_failures": 0, "failure_request_ids": [], "abort_reason": None} for t in config.targets}
        self._retired_endpoint_watchdogs: set[str] = set()
        self.target_tasks = {}
        self.stop_notified = False
        for target, observation in self.observations.items():
            observation["endpoint_health"] = self.endpoint_health[target]
        for observation in self.observations.values():
            observation.update(conditions=[], deployment=None, deployment_history=[], phase_boundaries=[],
                serving_telemetry={"snapshots": [], "sample_limit_reached": False,
                    "sampling_interval_seconds": config.metrics_interval_seconds,
                    "timeout_seconds": config.metrics_timeout_seconds,
                    "max_samples": config.metrics_max_samples,
                    "max_series": config.metrics_max_series, "collection_gaps_seconds": []})

        self._publish_request_counts()

    @property
    def reason(self) -> str | None:
        return self.stop_cause.text if self.stop_cause is not None else None

    @reason.setter
    def reason(self, text: str | None) -> None:
        if text is None:
            self.stop_cause = None
        elif text in states.STOP_REASON_KIND:
            self.stop_cause = StopCause(states.STOP_REASON_KIND[text], text)
        else:
            raise ValueError(f"Free-text stop reasons must use _latch_stop: {text!r}")
        self.stop_cause_sink(asdict(self.stop_cause) if self.stop_cause is not None else None)

    @property
    def user_stop_scope(self) -> str | None:
        return self.stop_cause.scope if self.stop_cause is not None and self.stop_cause.kind == states.STOP_KIND_USER else None

    def _latch_stop(self, kind: str, text: str | None = None, *, scope: str | None = None,
                    replace_soft: bool = True) -> bool:
        cause = latch_cause(self.stop_cause, kind, text, scope, replace_soft=replace_soft)
        if cause is self.stop_cause:
            return False
        self.stop_cause = cause
        self.stop_cause_sink(asdict(cause))
        return True

    def _publish_request_counts(self):
        if self.request_counts_sink is not None:
            self.request_counts_sink(self.request_counts(saved_counts=self.saved_counts))

    def runtime_gateway_request_counts(self, target):
        from .gateway_access import eligible_probe_count
        from .gateway_policy import credential_issue

        runtime_counts = {}
        if "gateway_access" in self.config.checks:
            runtime_counts["gateway_access"] = eligible_probe_count(self.config, target)
        policy = self.config.gateway_policy
        if "gateway_policy" in self.config.checks and policy and policy.supported and credential_issue(policy, target):
            runtime_counts["gateway_policy"] = 0
        return runtime_counts

    def token_evidence_reserve(self, target):
        from .planning import token_evidence_request_reserve

        return token_evidence_request_reserve(self.request_plan_rows, target=target.name)

    def _condition(self, target, scenario, workload=None, *, request_parameters=None):
        condition = condition_for(scenario, workload or {}, self.config, request_parameters=request_parameters)
        key = (target, condition["id"])
        row = self.conditions.get(key)
        if row is None:
            if len(self.observations[target]["conditions"]) >= 1024:
                return None
            row = {"target": target, "condition": condition, "planned": None, "planned_condition": key in self.planned_condition_ids,
                   "planned_kind": "exact", "status": "waiting", "sent": 0,
                   "started": 0, "running": 0, "completed": 0, "failed": 0,
                   "not_sent": None, "reason": None, "request_statuses": {}}
            self.conditions[key] = row
            self.observations[target]["conditions"].append(row)
        else:
            previous = row["condition"]["parameters"]
            for name, value in condition["parameters"].items():
                if name in {"input_chars", "input_tokens_approx", "input_tokens_target", "output_tokens"} and name in previous:
                    values = previous[name] if isinstance(previous[name], list) else [previous[name]]
                    low, high = min(*values, value), max(*values, value)
                    previous[name] = low if low == high else [low, high]
                else:
                    previous[name] = value
            row["condition"].update(label=condition["label"], purpose=condition["purpose"])
        return row

    def plan_condition(self, target, scenario, workload=None, planned=None, planned_kind="exact"):
        row = self._condition(target, scenario, workload)
        if row is not None:
            row.update(planned=planned, planned_kind=planned_kind, planned_condition=True,
                       not_sent=max(0, planned-row["sent"]) if planned is not None else None)
            self.emit_condition("condition_planned", scenario, row)
        return row

    def start_condition(self, target, scenario, workload=None, planned=None, planned_kind="exact", *, request_parameters=None):
        row = self._condition(target, scenario, workload, request_parameters=request_parameters)
        if row is None:
            return None
        previous = row["status"]
        # An upfront plan already includes this dispatch segment. Repeated
        # unplanned groups (e.g. context calibration rounds) extend their total.
        if planned is not None and (previous != "waiting" or row["planned"] is None):
            row["planned"] = (row["planned"] or 0) + planned
        if row["planned"] is not None:
            row["not_sent"] = max(0, row["planned"] - row["sent"])
        if planned_kind in {"upper_bound", "duration"}:
            row["planned_kind"] = planned_kind
        row.update(status="running", reason=None)
        if previous != "running":
            self.emit_condition("condition_started", scenario, row)
        return row

    def emit_condition(self, event, scenario, row):
        # Keep the global completed progress counter separate from condition totals.
        aggregate = condition_aggregate(row)
        if event == "condition_finished" and row.get("condition_verdict") == "pending":
            event = "condition_scoring"
        self.emit(event, row["target"], scenario, condition_summary={**row, "aggregate_status": aggregate["status"],
                  **{key: aggregate[key] for key in ("condition_id", "check_id", "name", "concurrency_description", "not_started", "reasons")}},
                  **{k: v for k, v in row.items() if k not in {"target", "completed", "sent"}})

    def condition_reason(self, target, fallback=states.CONDITION_STOP_EARLY):
        stop_kind = states.STOP_REASON_KIND.get(getattr(self, "reason", None))
        if self.stop.is_set() or stop_kind == states.STOP_KIND_USER:
            return states.CONDITION_STOP_RUN
        if clock.monotonic() >= self.deadline or stop_kind == states.STOP_KIND_DURATION:
            return states.CONDITION_STOP_TIME_LIMIT
        if self.remaining(target) == 0 or stop_kind == states.STOP_KIND_REQUEST_BUDGET:
            return states.CONDITION_STOP_REQUEST_BUDGET
        return fallback

    def finish_condition(self, target, scenario, workload=None, reason=None, load_point_result=None, *, verdict=None):
        key = (target, condition_for(scenario, workload or {}, self.config)["id"])
        row = self.conditions.get(key)
        if row is None:
            return
        row["not_sent"] = max(0, row["planned"] - row["sent"]) if row["planned"] is not None else None
        reason = reason or row["reason"]
        row["reason"] = reason or (self.condition_reason(target) if row["not_sent"] else None)
        row["status"] = "finished"
        if load_point_result is not None:
            row["load_point_result"] = dict(load_point_result)
        if verdict is not None:
            row["condition_verdict"] = verdict
        elif scheduled_multi_user_window(scenario) or scenario in SHARED_BASELINE_EXCLUDED_WORKLOADS:
            # Scheduled windows and gateway probes need evidence qualification
            # after request dispatch finishes.
            row["condition_verdict"] = row.get("condition_verdict") or "pending"
        self.emit_condition("condition_finished", scenario, row)

    def note_sent(self, target: str, exempt_reason: str | None = None) -> None:
        """Count target inference only once local preparation reaches transport."""
        if exempt_reason is not None and exempt_reason not in states.REQUEST_BUDGET_EXEMPTIONS:
            raise ValueError(f"Unknown request budget exemption: {exempt_reason}")
        self.sent_counts[target] += 1
        if exempt_reason is None:
            self.charged_sent_counts[target] += 1
            self.budget_unsent_counts[target] -= 1
        else:
            self.exempt_counts[target][exempt_reason] += 1
        self._publish_request_counts()

    def sent_total(self, *, charged: bool = False) -> int:
        """Run-wide requests that reached transport; ``charged`` leaves out budget-exempt ones."""
        return sum((self.charged_sent_counts if charged else self.sent_counts).values())

    def request_counts(self, *, saved_counts=None) -> dict:
        """Snapshot charged offers, actual dispatches, and retained measurements."""
        saved = (Counter(record.target for record in self.records
                         if record.scenario not in states.SETUP_PROBE_SCENARIOS)
                 if saved_counts is None else saved_counts)
        targets = {}
        reasons = Counter()
        for target in self.config.targets:
            exempt = self.exempt_counts[target.name]
            reasons.update(exempt)
            targets[target.name] = {
                "sent": self.sent_counts[target.name],
                "budget_counted": self.budget_counts[target.name],
                "budget_counted_unsent": self.budget_unsent_counts[target.name],
                "budget_exempt": sum(exempt.values()),
                "saved_observations": saved[target.name],
                "budget_exempt_by_reason": dict(exempt),
            }
        return {"sent": self.sent_total(), "budget_counted": self.budget_used,
                "budget_counted_unsent": sum(self.budget_unsent_counts.values()), "complete": True, "available": True,
                "budget_exempt": sum(reasons.values()), "saved_observations": sum(saved.values()),
                "budget_exempt_by_reason": dict(reasons), "targets": targets}

    def record_finished(self, record: RequestRecord) -> None:
        """Persist completed, pre-judging evidence through the installed sink."""
        self.record_sink(record)

    def emit(self, event: str, target: str = "", scenario: str = "", **extra):
        if target and event in {"scenario_started", "scenario_finished"}:
            boundaries = self.observations[target]["phase_boundaries"]
            if len(boundaries)<512:
                boundaries.append({"event": event, "phase": scenario,
                                   "elapsed_seconds": clock.monotonic()-self.start})
        if self.progress:
            self.progress({"event": event, "target": target, "scenario": scenario,
                           "completed": len(self.records),
                           "request_counts": self.request_counts(saved_counts=self.saved_counts),
                           "max_requests": self.config.max_requests,
                           "elapsed_seconds": round(clock.monotonic() - self.start, 3), **extra})

    def preparation(self, target, scenario, step, status, reason=None, **metadata):
        """Publish preparation independently from planned workload execution."""
        now = clock.monotonic() - self.start
        previous = self.observations[target].get("preparation", {})
        continuing = previous.get("status") == "running" and previous.get("scenario") == scenario
        started = previous["started_elapsed_seconds"] if continuing else now
        value = {**metadata, "scenario": scenario, "step": step, "status": status,
                 "started_elapsed_seconds": started, "elapsed_seconds": max(0, now - started),
                 "reason": reason}
        self.observations[target]["preparation"] = value
        history = self.observations[target].setdefault("preparations", {})
        history.pop(scenario, None)
        history[scenario] = value
        while len(history) > 64:
            history.pop(next(iter(history)))
        event = ("preparation_progress" if continuing else "preparation_started") if status == "running" else "preparation_finished"
        self.emit(event, target, scenario, preparation=value)

    def mark_unfinished(self, target, checks):
        self.unfinished[target].update(check for check in checks if not self.memory_limit_reached
                                      or (target, check) in self.memory_interrupted_checks)

    @property
    def check_phases(self) -> MappingProxyType[tuple[str, str], str]:
        return self._check_phases

    @property
    def pending_checks(self) -> dict[tuple[str, str], str]:
        phases = self._check_phases
        return {key: phase for key, phase in phases.items() if phase != states.CHECK_PHASE_DONE}

    def _set_check_phases(self, updates: Iterable[tuple[str, str, str]]) -> None:
        current = self._check_phases
        updated: dict[tuple[str, str], str] | None = None
        for target, check, phase in updates:
            key = target, check
            if key not in current:
                continue
            previous = current[key] if updated is None else updated[key]
            states.check_check_phase_transition(previous, phase)
            if previous != phase:
                if updated is None:
                    updated = current.copy()
                updated[key] = phase
        if updated is not None:
            self._check_phases = MappingProxyType(updated)

    def _set_check_phase(self, target: str, check: str, phase: str) -> None:
        self._set_check_phases(((target, check, phase),))

    def _finish_updates(self, target: str, checks: Iterable[str]) -> list[tuple[str, str, str]]:
        current = self._check_phases
        updates = []
        for check in checks:
            key = target, check
            if self.judging_pending and check in states.JUDGED_CHECKS:
                if current.get(key, states.CHECK_PHASE_DONE) != states.CHECK_PHASE_DONE:
                    updates.append((target, check, states.CHECK_PHASE_JUDGING))
            else:
                updates.append((target, check, states.CHECK_PHASE_DONE))
        return updates

    def _retire_watchdog_if_inference_done(self, target: str) -> None:
        if (self.config.unresponsive_after_failures and target not in self._retired_endpoint_watchdogs
                and not any(name == target and phase == states.CHECK_PHASE_INFERENCE
                            and check != "gpu" and check not in SHARED_BASELINE_EXCLUDED_WORKLOADS
                            for (name, check), phase in self._check_phases.items())):
            self.retire_endpoint_watchdog(target)

    def finish_checks(self, target, checks):
        self._set_check_phases(self._finish_updates(target, checks))
        self._retire_watchdog_if_inference_done(target)

    def finish_judging(self, targets: Iterable[str], checks: Iterable[str]) -> None:
        targets, checks = tuple(targets), tuple(checks)
        self.judging_pending = False
        self._set_check_phases(
            update for target in targets for update in self._finish_updates(target, checks))
        for target in targets:
            self._retire_watchdog_if_inference_done(target)

    @contextmanager
    def gateway_limit_phase(self):
        non_inference = SHARED_BASELINE_EXCLUDED_WORKLOADS | {"gpu"}
        restart = self.observations.get(self.config.restart_target, {}).get("restart")
        if (any(check not in non_inference and phase == states.CHECK_PHASE_INFERENCE
                for (_, check), phase in self.pending_checks.items())
                or any(checks - non_inference for checks in self.unfinished.values())
                or any(target.get("client_error") for target in self.observations.values())
                or (self.config.restart_target and (not restart or restart["status"] != states.RESTART_READY))):
            yield
            return
        # Attribute a deadline or user stop to the phase that owned it,
        # including when the monitor has not had a chance to wake.
        if self.stop.is_set() or clock.monotonic() >= self.deadline:
            self.stop_reason()
        previous = self._gateway_only_phase
        self._gateway_only_phase = True
        try:
            yield
        finally:
            try:
                if self.stop.is_set() or clock.monotonic() >= self.deadline:
                    self.stop_reason()
            finally:
                self._gateway_only_phase = previous

    def inline_gateway_limit_phase(self):
        ordinary = set(self.config.checks) - SHARED_BASELINE_EXCLUDED_WORKLOADS - {"gpu"}
        if len(self.config.targets) == 1 and ordinary:
            return self.gateway_limit_phase()
        return nullcontext()

    def memory_sample(self, rss, unfinished=None):
        if self.memory_sampling_done:
            return
        self.memory_measured |= rss is not None
        limit = self.config.max_memory_mb * 1024**2
        if rss is None or self.rss_at_start_bytes is None or not limit or self.memory_limit_reached:
            return
        growth = max(0, rss - self.rss_at_start_bytes)
        if growth <= limit:
            return
        self.memory_limit_reached = True
        self.memory_interrupted_checks.update(self.pending_checks if unfinished is None else unfinished)
        if not self.memory_interrupted_checks:
            return
        self.stop_reason()
        self.memory_limit_reason = rc.reason("memory_limit_reached", growth_mib=math.ceil(growth / 1024**2),
                                             limit_mib=self.config.max_memory_mb)
        self._latch_stop(states.STOP_KIND_MEMORY,
            f"memory limit reached: RAM grew by {math.ceil(growth / 1024**2):,} MiB, "
            f"over the {self.config.max_memory_mb:,} MiB limit")
        for target, check in self.memory_interrupted_checks:
            self.unfinished[target].add(check)
        self.stop_reason()

    def stop_reason(self, target: str | None = None) -> str | None:
        # A full offer budget must not hide a real stop during the drain.
        user_latched = self.stop.is_set() and self._latch_stop(
            states.STOP_KIND_USER, replace_soft=not self.inference_finished)
        if clock.monotonic() >= self.deadline:
            self.limits_reached.add("max_duration_seconds")
            if self.duration_limit_scope is None:
                self.duration_limit_scope = "gateway" if self._gateway_only_phase else "shared"
            self._latch_stop(states.STOP_KIND_DURATION)
        if self.config.unresponsive_after_failures:
            for name in self.endpoint_health:
                self._check_endpoint_watchdog(name)
        if self.endpoint_health and all(health["abort_reason"] for health in self.endpoint_health.values()):
            self._latch_stop(states.STOP_KIND_ENDPOINTS_UNRESPONSIVE,
                "; ".join(health["abort_reason"] for health in self.endpoint_health.values()))
        if self.errors >= self.config.stop_after_errors:
            self._latch_stop(states.STOP_KIND_ERROR_THRESHOLD)
        if self.rate_limit_threshold_reached:
            self._latch_stop(states.STOP_KIND_RATE_LIMIT)
        if (user_latched and self._gateway_only_phase
                and all(check in SHARED_BASELINE_EXCLUDED_WORKLOADS for _, check in self.pending_checks)
                and all(checks <= SHARED_BASELINE_EXCLUDED_WORKLOADS for checks in self.unfinished.values())
                and not any(health["abort_reason"] for health in self.endpoint_health.values())):
            # A user stop also skips judging, which the inference deadline allows.
            self.stop_cause = replace(self.stop_cause, scope="gateway")
            self.stop_cause_sink(asdict(self.stop_cause))
        if self.stop_cause is not None and self.stop_cause.kind not in states.STOP_SOFT_KINDS and not self.stop_notified:
            self.dispatch_stopped.set()
            self.stop_notified = True
            self.emit("run_stopping", **stopping_fields(self.stop_cause))
        return (self.endpoint_health[target]["abort_reason"] if target else None) or self.reason

    def stop_cause_reason(self, target: str):
        """The verdict reason for the latched stop cause, whose text (``self.reason``) a check's sentence states.

        None when no cause is latched or its reason was not recorded; ``rc.lead`` reports that.
        """
        kind = self.stop_cause.kind if self.stop_cause is not None else None
        if kind == states.STOP_KIND_MEMORY:
            return self.memory_limit_reason
        if kind == states.STOP_KIND_ENDPOINTS_UNRESPONSIVE:
            return self.endpoint_abort_reasons.get(target)
        if kind == states.STOP_KIND_USER:
            return rc.reason("run_stopped_by_user")
        if kind == states.STOP_KIND_DURATION:
            return rc.reason("time_limited")
        if kind == states.STOP_KIND_REQUEST_BUDGET:
            return rc.reason("budget_limited")
        if kind == states.STOP_KIND_ERROR_THRESHOLD:
            return rc.reason("error_threshold_reached", max_errors=self.config.stop_after_errors)
        if kind in {states.STOP_KIND_CANCELLED, states.STOP_KIND_RATE_LIMIT}:
            return rc.reason("run_stopped", stop_kind=kind)
        return None

    def halt_reason(self, target: str):
        """The reason form of ``stop_reason(target)``: this target's endpoint abort, else the latched stop cause.

        Reads state only (no latching, no events); None when ``stop_reason(target)`` would be falsy.
        """
        if self.endpoint_health[target]["abort_reason"]:
            return self.endpoint_abort_reasons.get(target)
        return self.stop_cause_reason(target) if self.stop_cause is not None else None

    def halt_kind(self, target: str) -> str:
        """The stop-kind form of ``halt_reason(target)``, for a per-target reason's ``stop_kind`` / ``stopped_by``.

        endpoints_unresponsive when this target's endpoint aborted, else the latched kind, else none. Reads state only.
        """
        if self.endpoint_health[target]["abort_reason"]:
            return states.STOP_KIND_ENDPOINTS_UNRESPONSIVE
        return self.stop_cause.kind if self.stop_cause is not None else "none"

    def refusal_reason(self, target: str):
        """The reason form of ``not allowed(target)``, read after ``allowed()`` (which latches the budget stop)."""
        halt = self.halt_reason(target)
        if halt is not None:
            return halt
        return rc.reason("budget_limited") if self.remaining(target) == 0 else None

    def _check_endpoint_watchdog(self, target):
        health = self.endpoint_health[target]
        if (target in self._retired_endpoint_watchdogs or health["abort_reason"]
                or health["consecutive_failures"] < self.config.unresponsive_after_failures):
            return
        since = health["last_response_seconds"]
        if since is None:
            since = health["first_attempt_seconds"]
        silence = clock.monotonic() - self.start - since if since is not None else 0
        if silence >= self.config.unresponsive_for_seconds:
            health["abort_reason"] = (f"Endpoint {target} unresponsive: no response for {silence:.3g}s "
                f"after {health['consecutive_failures']} consecutive failed requests")
            self.endpoint_abort_reasons[target] = rc.reason(
                "endpoint_unresponsive", silence_seconds=float(silence),
                consecutive_failures=health["consecutive_failures"])
            self.unfinished[target].update(self.config.checks)
            self.emit("target_stopping", target, abort_reason=health["abort_reason"])

    def retire_endpoint_watchdog(self, target):
        # Record an already-reached threshold before excluding later gateway
        # work, judging, and teardown from this endpoint's silence window.
        if self.config.unresponsive_after_failures and target not in self._retired_endpoint_watchdogs:
            self._check_endpoint_watchdog(target)
            self._retired_endpoint_watchdogs.add(target)

    def endpoint_attempt(self, target):
        health = self.endpoint_health[target]
        if health["first_attempt_seconds"] is None:
            health["first_attempt_seconds"] = clock.monotonic() - self.start

    def endpoint_response(self, target):
        health = self.endpoint_health[target]
        if health["first_attempt_seconds"] is None or health["abort_reason"]:
            return
        health.update(last_response_seconds=clock.monotonic() - self.start,
                      consecutive_failures=0, failure_request_ids=[])

    def observe_http_status(self, target: str, status: int, retry_after: float | None, *, count_toward_stop: bool) -> None:
        if status != 429:
            if count_toward_stop:
                self.consecutive_rate_limits.pop(target, None)
            return

        self.endpoint_response(target)
        delay = _RATE_LIMIT_FALLBACK_SECONDS if retry_after is None else retry_after
        self.rate_limit_until[target] = max(self.rate_limit_until.get(target, 0.0),
                                            clock.monotonic() + delay)
        if not count_toward_stop:
            return
        self.consecutive_rate_limits[target] += 1
        if self.consecutive_rate_limits[target] >= self.config.stop_after_errors:
            self.rate_limit_threshold_reached = True
            self.stop_reason()

    async def wait_for_rate_limit(self, target: str, deadline: float, *, scheduled: bool = False) -> bool:
        while (until := self.rate_limit_until.get(target, 0.0)) > clock.monotonic():
            # Scheduled offers must never be replayed together after cooldown.
            if scheduled or self.stop_reason(target) not in {None, states.STOP_REQUEST_BUDGET}:
                return False
            now = clock.monotonic()
            wake_at = min(until, deadline)
            if now >= wake_at:
                return False
            try:
                async with asyncio.timeout(wake_at - now):
                    await self.dispatch_stopped.wait()
            except TimeoutError:
                pass
        return True

    def endpoint_failure(self, target, record_id=None):
        health = self.endpoint_health[target]
        if not self.config.unresponsive_after_failures or health["abort_reason"]:
            return
        health["consecutive_failures"] += 1
        if record_id is not None:
            health["failure_request_ids"].append(record_id)
        self.stop_reason()

    def remaining(self, target: str) -> int | None:
        if self.config.max_requests is None:
            return None
        return max(0, min(self.config.max_requests - self.budget_used,
                          self.quotas[target] - self.budget_counts[target]))

    def mark_request_limit(self, *, gateway_probe: bool = False) -> None:
        self.limits_reached.add("max_requests")
        self.request_limit_scopes.add("gateway" if gateway_probe else "shared")

    def allowed(self, target: str, *, gateway_probe: bool = False) -> bool:
        reason = self.stop_reason(target)
        remaining = self.remaining(target)
        if remaining == 0:
            self.mark_request_limit(gateway_probe=gateway_probe)
        if self.config.max_requests is not None and self.budget_used >= self.config.max_requests:
            self._latch_stop(states.STOP_KIND_REQUEST_BUDGET)
        return not reason and not self.reason and (remaining is None or remaining > 0)

    def reserve_offer(self, target: str, *, gateway_probe: bool = False) -> bool:
        if not self.allowed(target, gateway_probe=gateway_probe):
            return False
        self.budget_used += 1
        self.budget_counts[target] += 1
        # A charged offer is unsent until its transport hand-off or refund.
        self.budget_unsent_counts[target] += 1
        self._publish_request_counts()
        return True

    def refund_offer(self, target: str) -> None:
        """Refund only an offer that has not acquired a request tile."""
        identity = _request_budget_slot.get()
        if identity is not None and identity[0] is self and identity[1] is not None:
            raise RuntimeError("Cannot refund a request after begin_attempt assigned its budget slot")
        if self.budget_used <= self.counted_attempted:
            raise RuntimeError("Cannot refund budget already assigned to request slots")
        self.budget_used -= 1
        self.budget_counts[target] -= 1
        self.budget_unsent_counts[target] -= 1
        self._publish_request_counts()

    def drop_offer(self, target: str, scenario: str):
        self.dropped_offers += 1
        self.emit("offer_dropped", target, scenario)

    def try_acquire_slot(self) -> bool:
        try:
            self.slots.get_nowait()
            return True
        except asyncio.QueueEmpty:
            if self.ceiling_constrains_pool:
                self.limits_reached.add("concurrency")
                self.concurrency_limit_scopes.add("shared")
            return False

    def release_slot(self) -> None:
        self.slots.put_nowait(None)

    @asynccontextmanager
    async def slot(self, reserved: bool, deadline: float | None = None, cooldown_target: str | None = None,
                   *, gateway_probe: bool = False):
        if reserved:
            yield True
            return
        while True:
            if cooldown_target is not None and not await self.wait_for_rate_limit(
                    cooldown_target, deadline if deadline is not None else math.inf):
                yield False
                return
            if self.slots.empty() and self.ceiling_constrains_pool:
                self.limits_reached.add("concurrency")
                self.concurrency_limit_scopes.add("gateway" if gateway_probe else "shared")
            try:
                async with asyncio.timeout_at(deadline):
                    await self.slots.get()
            except TimeoutError:
                yield False
                return
            if cooldown_target is None or self.rate_limit_until.get(cooldown_target, 0.0) <= clock.monotonic():
                break
            # A 429 can arrive before an occupied slot becomes available.
            self.release_slot()
        try:
            yield True
        finally:
            self.release_slot()

    @asynccontextmanager
    async def _request_identity(self):
        identity = _request_budget_slot.set((self, None))
        try:
            yield
        finally:
            _request_budget_slot.reset(identity)

    def timeout_origin(self, spec):
        """Validate producer provenance against the request's actual deadline."""
        # These producers overwrite copied pack/fixture deadlines in build_spec.
        if "multi_user" in spec.check_ids:
            return "run", None, None
        timeout = spec.request_timeout_seconds
        if timeout is None:
            return "run", None, None
        if "load" in spec.check_ids or spec.deadline_source == "load":
            if self.config.load_test.request_timeout_seconds == timeout:
                return "load", None, "load_test.request_timeout_seconds"
            return "run", None, None
        if (spec.workload.get("request_source") == "custom_fixtures"
                and spec._fixture_request_timeout_seconds == timeout):
            return "run", None, (f"custom_fixtures ({self.config.custom_fixtures}, fixture {spec.fixture_id})"
                                 ".request_timeout_seconds")
        if spec.deadline_source is not None:
            check = spec.timeout_check
            options = self.config.test_options.get(check)
            if (spec.deadline_source == "check" and check in self.config.checks and options is not None
                    and options.request_timeout_seconds is not None
                    and self.config.effective_check(check)["request_timeout_seconds"] == timeout):
                return "check", check, None
            return "run", None, None
        if spec.scenario in {"initial", states.SETUP_PROBE_READINESS, "warm"}:
            if spec.scenario in {"initial", states.SETUP_PROBE_READINESS} and "access" in self.config.checks:
                candidates = ["access"]
            else:
                candidates = [name for name in ("serving", "first_output") if name in self.config.checks]
        else:
            candidates = [name for name in spec.check_ids
                          if name not in {"access", "serving", "first_output", "generation"}]
            if "generation" in spec.check_ids:
                candidates.append("generation")
        for check in candidates:
            options = self.config.test_options.get(check)
            if (check in self.config.checks and options is not None and options.request_timeout_seconds is not None
                    and self.config.effective_check(check)["request_timeout_seconds"] == timeout):
                return "check", check, None
        return "run", None, None

    def _observe_placement(self, target, record):
        """Read placement once, beside the workload, after the target's first successful inference."""
        if target.name in self.placement_tasks or request_outcome(record) != "ok":
            return
        from .deployment import model_placement
        self.placement_tasks[target.name] = asyncio.create_task(
            model_placement(target, self.config, deadline=self.deadline, stop=self.stop))

    async def request(self, target, client, spec, event=None, on_start=None, timeout_override=None,
                      *, slot_reserved=False, budget_reserved=False, deadline_override=None,
                      admission_deadline=None, prepared_admission=False, admission_check=None,
                      on_preparation_failure=None, budget_exemption: str | None = None, evaluate_record=None,
                      finalize_record=None, request_parameters=None, lifecycle_observer=None):
        """Complete a request and persist its terminal evidence once.

        ``finalize_record`` synchronously adds scheduler-owned measurements before
        the evidence snapshot, including cancellation and postprocessing failures.
        ``admission_deadline`` closes dispatch only; admitted requests retain
        their ordinary timeout, unlike ``deadline_override``.
        With ``prepared_admission``, HTTP preparation precedes admission and progress.
        ``admission_check`` checks caller-owned eligibility before committing an attempt.
        ``on_preparation_failure`` reads the original client diagnostic before the
        local failure is retained; no HTTP attempt is recorded.
        """
        if budget_exemption is not None and budget_exemption not in states.REQUEST_BUDGET_EXEMPTIONS:
            raise ValueError(f"Unknown request budget exemption: {budget_exemption}")
        budget_exempt = budget_exemption is not None
        source, timeout_check, timeout_setting = self.timeout_origin(spec)
        spec = spec.model_copy(update={"deadline_source": source, "timeout_check": timeout_check,
                                       "timeout_setting": timeout_setting})
        check_ids = [name for name in spec.check_ids if name in self.config.checks
                     and (not _stress(spec.scenario) or name not in {"access", "serving", "first_output", "generation"})
                     and (name != "generation" or spec.scenario == "generation")]
        spec = spec.model_copy(update={"check_ids": check_ids})
        gateway_probe = (spec.identity is not None and bool(check_ids)
                         and SHARED_BASELINE_EXCLUDED_WORKLOADS.issuperset(check_ids))
        readiness = spec.scenario == states.SETUP_PROBE_READINESS or (
            spec.scenario == "initial" and self.config.restart_target == target.name)
        evidence_probe = spec.scenario == states.SETUP_PROBE_PERFORMANCE_EVIDENCE or spec.identity is not None
        slot_deadline = min(self.deadline, deadline_override if deadline_override is not None else self.deadline)
        if admission_deadline is not None:
            slot_deadline = min(slot_deadline, admission_deadline)
        # Identity probes measure gateway policy using their own credentials.
        rate_limit_control = spec.identity is None
        count_rate_limit_for_stop = (
            not readiness and not budget_reserved and _ordinary_rate_limit_scope(spec.scenario)
            and spec.cancel_after_ms is None and spec.cancel_after_chunks is None
        )
        observes_headers = getattr(client, "_supports_rate_limit_control", False) is True
        guard_admission = admission_deadline is not None and (budget_reserved or prepared_admission)
        guard_transport = ((rate_limit_control and observes_headers) or
                           (guard_admission and getattr(client, "_supports_dispatch_guard", False) is True))
        defer_attempt = admission_deadline is not None or guard_transport
        cooldown_target = target.name if rate_limit_control and not budget_reserved else None
        async with self.slot(slot_reserved, slot_deadline, cooldown_target, gateway_probe=gateway_probe) as admitted, self._request_identity():
            if admitted and rate_limit_control and slot_reserved:
                admitted = await self.wait_for_rate_limit(target.name, slot_deadline, scheduled=budget_reserved)
            # An offered arrival owns its budget even if a later arrival exhausts
            # the ceiling. Only a real stop condition can prevent its dispatch.
            reason = self.stop_reason(target.name)
            stopped = not admitted or clock.monotonic() >= slot_deadline or (
                reason is not None and reason != states.STOP_REQUEST_BUDGET)
            if stopped or (not defer_attempt and not budget_reserved and not budget_exempt
                           and not self.reserve_offer(target.name, gateway_probe=gateway_probe)):
                if (admission_deadline is None and not budget_reserved) or clock.monotonic() >= self.deadline or reason not in {None, states.STOP_REQUEST_BUDGET}:
                    self.mark_unfinished(target.name, _scenario_checks(spec))
                return None
            charged_offer_reserved = not budget_exempt and (budget_reserved or not defer_attempt)
            if not defer_attempt:
                self.attempted += 1
            output_cap = spec.max_tokens if spec.max_tokens is not None else self.config.max_output_tokens
            request_parameters = {**(request_parameters or {}),
                "input_chars": spec.input_chars or sum(len(str(message.get("content") or "")) for message in spec.messages),
                "request_timeout_seconds": spec.request_timeout_seconds or self.config.request_timeout_seconds,
                "output_tokens": output_cap, "requested_input_tokens": spec.requested_input_tokens}
            condition_scenario = spec.condition_id or spec.scenario
            condition = self._condition(target.name, condition_scenario, spec.workload, request_parameters=request_parameters)
            condition_id = (condition["condition"]["id"] if condition is not None else
                            condition_for(condition_scenario, spec.workload, self.config)["id"])
            if condition is None or condition["status"] != "running":
                condition = self.start_condition(target.name, condition_scenario, spec.workload, request_parameters=request_parameters)
            def admission_clock():
                reason = self.stop_reason(target.name)
                stopping = reason not in {None, states.STOP_REQUEST_BUDGET}
                now = clock.monotonic()
                if now >= slot_deadline or stopping:
                    if now >= self.deadline or stopping:
                        self.mark_unfinished(target.name, _scenario_checks(spec))
                    raise _DispatchRefused
                if admission_check is not None and not admission_check():
                    raise _DispatchRefused
                return now

            async def wait_to_send():
                # A 429 can arrive while this request is queued for a connection.
                if not await self.wait_for_rate_limit(target.name, slot_deadline, scheduled=budget_reserved):
                    raise _DispatchRefused

            def observe_http_status(status, retry_after):
                self.observe_http_status(target.name, status, retry_after, count_toward_stop=count_rate_limit_for_stop)

            key = (target.name, spec.scenario)
            global_deadline = False
            deadline = None
            intentional_deadline_applies = False
            sent = False
            budget_request_slot = None
            request_slot = started = started_at = token = timeout = None
            failure = None
            task = asyncio.current_task()
            cancellations = task.cancelling()
            pending_start = None
            start_progress_error = None
            completed_before_progress = None
            overlap = 0

            def intentional_deadline_expired():
                return (intentional_deadline_applies and not global_deadline
                        and deadline is not None and deadline.expired())

            def preparation_failure(kind):
                if task.cancelling() > cancellations:
                    raise asyncio.CancelledError
                if self.stop.is_set() or clock.monotonic() >= slot_deadline or deadline is not None and deadline.expired():
                    if self.stop.is_set() or clock.monotonic() >= self.deadline:
                        self.mark_unfinished(target.name, _scenario_checks(spec))
                    return None
                if charged_offer_reserved:
                    self.refund_offer(target.name)
                return RequestRecord(
                    id=uuid.uuid4().hex, target=target.name, fixture_id=spec.fixture_id,
                    scenario=spec.scenario, check_ids=spec.check_ids, started_at=_now(),
                    status="failed", sent=False, valid=False, not_dispatched=True, error=f"request could not be prepared ({kind})",
                    error_code=rc.NOT_PREPARED, exception_class=kind,
                    input_chars=spec.input_chars, requested_max_tokens=output_cap, stream=spec.stream,
                )

            def emit_start():
                self.emit("request_started", target.name, spec.scenario,
                          request_slot=request_slot, budget_request_slot=budget_request_slot,
                          request_budget_exempt=budget_exempt, fixture_id=spec.fixture_id,
                          **({"user": {key: spec.workload[key] for key in ("user_id", "population", "profile", "window_id", "phase", "request_sequence", "session_id", "turn_id", "conversation_sequence", "role", "matched_work_sequence", "trigger", "heavy_profile", "cancellation_role", "cohort", "origin", "work_sequence", "activation_seconds") if key in spec.workload}} if "multi_user" in spec.check_ids else {}),
                          input_chars=request_parameters["input_chars"], requested_max_tokens=output_cap,
                          requested_input_tokens=spec.requested_input_tokens,
                          condition_id=condition_id, condition_summary=dict(condition) if condition else None)

            def emit_scheduled_start():
                nonlocal pending_start, start_progress_error
                pending_start = None
                try:
                    emit_start()
                except (Exception, asyncio.CancelledError) as exc:
                    start_progress_error = exc

            def request_budget():
                nonlocal timeout_override, intentional_deadline_applies, global_deadline, timeout
                request_timeout = (spec.request_timeout_seconds if spec.request_timeout_seconds is not None
                                   else self.config.request_timeout_seconds)
                if deadline_override is not None:
                    timeout_override = min(timeout_override or request_timeout,
                                           deadline_override - clock.monotonic())
                intentional_deadline_applies = timeout_override is not None and timeout_override < request_timeout
                remaining = self.deadline - clock.monotonic()
                global_deadline = remaining <= min(request_timeout, timeout_override or request_timeout)
                timeout = max(.001, min(request_timeout, timeout_override or request_timeout, remaining))
                return timeout

            def begin_attempt():
                nonlocal started, started_at, request_slot, budget_request_slot, token, pending_start
                nonlocal charged_offer_reserved
                if token is not None:
                    raise RuntimeError("begin_attempt cannot assign a request slot twice")
                next_started = admission_clock() if defer_attempt else clock.monotonic()
                if defer_attempt:
                    if not budget_reserved and not budget_exempt:
                        if not self.reserve_offer(target.name, gateway_probe=gateway_probe):
                            self.mark_unfinished(target.name, _scenario_checks(spec))
                            raise _DispatchRefused
                        charged_offer_reserved = True
                if not budget_exempt and self.counted_attempted >= self.budget_used:
                    raise RuntimeError("Request slot requires an unassigned charged offer")
                next_started_at = _now()
                if not readiness and not evidence_probe:
                    self.endpoint_attempt(target.name)
                if guard_transport:
                    deadline.reschedule(min(self.deadline, task.get_loop().time() + request_budget()))
                # Preparation and endpoint bookkeeping must succeed before this
                # request owns a tile. No callback runs during the commit below.
                next_token = self.inflight.start(target.name)
                started, started_at, token = next_started, next_started_at, next_token
                if defer_attempt:
                    self.attempted += 1
                request_slot = self.attempted - 1
                if not budget_exempt:
                    budget_request_slot = self.counted_attempted
                    self.counted_attempted += 1
                    _request_budget_slot.set((self, budget_request_slot))
                if condition is not None:
                    condition["sent"] += 1
                    condition["started"] += 1
                    condition["running"] += 1
                    if condition["planned"] is not None:
                        condition["not_sent"] = max(0, condition["planned"] - condition["sent"])
                self.counts[target.name] += 1
                self.active[key] += 1
                self.peak[key] = max(self.peak[key], self.active[key])
                try:
                    if on_start:
                        on_start()
                finally:
                    if guard_admission and self.progress:
                        # An admitted request enters transport before yielding to
                        # public progress. A synchronous observer cannot hold it
                        # past the checked admission boundary before dispatch.
                        pending_start = task.get_loop().call_soon(emit_scheduled_start)
                    else:
                        emit_start()

            def note_transport_sent():
                nonlocal sent
                self.note_sent(target.name, budget_exemption)
                sent = True

            sent_observer = getattr(client, "_supports_sent_observer", False) is True
            if sent_observer and client.on_sent is not _observe_transport_sent:
                client.on_sent = _observe_transport_sent
            sent_observer_token = _transport_sent_callback.set(note_transport_sent)
            try:
                if guard_transport:
                    # Keep the run bound during preparation. The transport hook
                    # commits the attempt and starts its request timeout.
                    admission_clock()
                    deadline = asyncio.timeout_at(self.deadline)
                else:
                    begin_attempt()
                    deadline = asyncio.timeout(request_budget())
                async with deadline:
                    # Alternate clients without the transport observer expose execute
                    # itself as their hand-off. The built-in client counts after preparation.
                    if not sent_observer and not guard_transport:
                        note_transport_sent()
                    execute_options = {"first_output_event": event}
                    if lifecycle_observer is not None:
                        execute_options["lifecycle_observer"] = lifecycle_observer
                    if guard_transport:
                        def guarded_start():
                            begin_attempt()
                            if not sent_observer:
                                note_transport_sent()
                        execute_options["_before_send"] = guarded_start
                    if rate_limit_control and observes_headers:
                        execute_options.update(_wait_to_send=wait_to_send, _on_http_status=observe_http_status)
                    record = await client.execute(spec, **execute_options)
                if token is None:
                    if record.status == "cancelled":
                        if task.cancelling() > cancellations:
                            raise asyncio.CancelledError
                        if clock.monotonic() >= self.deadline:
                            self.mark_unfinished(target.name, _scenario_checks(spec))
                        return None
                    if on_preparation_failure is not None:
                        # A failure during HTTP preparation is not an HTTP attempt.
                        if task.cancelling() > cancellations:
                            raise asyncio.CancelledError
                        if deadline.expired():
                            self.mark_unfinished(target.name, _scenario_checks(spec))
                            return None
                        admission_clock()
                        on_preparation_failure(record)
                    kind = (record.exception_class
                            if record.error_code in {rc.REQUEST_FAILED, rc.TRANSPORT_TIMEOUT} else None)
                    record = preparation_failure(kind or "Exception")
                    if record is None:
                        return None
                elif deadline.expired():
                    record.status, record.valid = ("cancelled" if global_deadline else "timeout"), False
                    record.error, record.error_code, record.exception_class = (
                        (states.STOP_MAX_DURATION, rc.RUN_DURATION_LIMIT, None) if global_deadline else (
                            ("intentional request deadline", rc.INTENTIONAL_DEADLINE, None) if intentional_deadline_expired()
                            else ("request deadline exceeded", rc.REQUEST_DEADLINE, None)))
            except _DispatchRefused:
                return None
            except (asyncio.CancelledError, TimeoutError) as exc:
                if token is None:
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    record = preparation_failure(type(exc).__name__)
                    if record is None:
                        return None
                else:
                    if isinstance(exc, asyncio.CancelledError) and task.cancelling() > cancellations:
                        failure = exc
                    run_deadline_expired = global_deadline and deadline is not None and deadline.expired()
                    stop_error, stop_code = (("run cancelled", rc.EXTERNAL_CANCELLATION)
                                         if isinstance(exc, asyncio.CancelledError)
                                         else (states.STOP_MAX_DURATION, rc.RUN_DURATION_LIMIT) if run_deadline_expired
                                         else ("request deadline exceeded", rc.REQUEST_DEADLINE))
                    record = RequestRecord(
                        id=uuid.uuid4().hex, target=target.name, fixture_id=spec.fixture_id,
                        scenario=spec.scenario, check_ids=spec.check_ids, started_at=started_at,
                        status="cancelled" if isinstance(exc, asyncio.CancelledError) or run_deadline_expired else "timeout",
                        sent=sent,
                        error=stop_error, error_code=stop_code, exception_class=None,
                        elapsed_ms=(clock.monotonic()-started)*1000,
                        input_chars=spec.input_chars, requested_max_tokens=output_cap, stream=spec.stream,
                    )
            except Exception as exc:
                if token is None:
                    record = preparation_failure(type(exc).__name__)
                    if record is None:
                        return None
                else:
                    if not isinstance(exc, (httpx.HTTPError, OSError)):
                        failure = exc
                    # Exception text can contain credential-bearing URLs from transports.
                    record = RequestRecord(
                        id=uuid.uuid4().hex, target=target.name, fixture_id=spec.fixture_id,
                        scenario=spec.scenario, check_ids=spec.check_ids, started_at=started_at,
                        status="failed", sent=sent, error=f"client failure ({type(exc).__name__})",
                        error_code=rc.CLIENT_FAILURE, exception_class=type(exc).__name__,
                        elapsed_ms=(clock.monotonic()-started)*1000,
                        input_chars=spec.input_chars, requested_max_tokens=output_cap,
                    )
            finally:
                _transport_sent_callback.reset(sent_observer_token)
                if token is not None:
                    self.active[key] -= 1
                    overlap = self.inflight.finish(target.name, token)
                if pending_start is not None:
                    # An immediate transport result must still emit its start
                    # before the terminal progress event.
                    completed_before_progress = _now(), (clock.monotonic()-self.start)*1000
                    pending_start.cancel()
                    emit_scheduled_start()
            # The transport catches cancellation to preserve partial output. Restore
            # propagation here, after completing the record and its live condition.
            if task.cancelling() > cancellations and failure is None:
                failure = asyncio.CancelledError()
                record.status, record.valid = "cancelled", False
            failure = failure or start_progress_error
            if isinstance(failure, asyncio.CancelledError):
                failure.giraffe_record = record
            # A transport may catch cancellation to preserve partial streamed output.
            if clock.monotonic() >= self.deadline and record.status == "cancelled":
                record.error, record.error_code, record.exception_class = (
                    states.STOP_MAX_DURATION, rc.RUN_DURATION_LIMIT, None)
            record.completed_at = completed_before_progress[0] if completed_before_progress else _now()
            record.identity = spec.identity
            record.request_timeout_seconds = spec.request_timeout_seconds or self.config.request_timeout_seconds
            record.deadline_source = spec.deadline_source
            record.timeout_check = spec.timeout_check
            record.timeout_setting = spec.timeout_setting
            record._request_slot = request_slot
            record.sent = sent
            record._budget_exempt = budget_exempt
            record._budget_exemption = budget_exemption
            record._budget_request_slot = budget_request_slot
            if (spec.deadline_source == "run" and spec.timeout_setting is not None
                    and spec.workload.get("request_source") == "custom_fixtures"
                    and spec._fixture_request_timeout_seconds == record.request_timeout_seconds):
                record._timeout_fixture = {"setting": spec.timeout_setting, "file": self.config.custom_fixtures,
                    "fixture_id": spec.fixture_id, "field": "request_timeout_seconds"}
            # These transport statuses establish the stop cause before outcome derivation.
            if record.status in {"timeout", "cancelled"}:
                try:
                    reason = self.stop_reason(target.name)
                except Exception:
                    if not isinstance(failure, asyncio.CancelledError):
                        raise
                    # stop_reason updates state before emitting run_stopping.
                    # Finish the terminal record even if that callback fails.
                    logging.getLogger(__name__).exception("Progress callback failed during request cancellation")
                    reason = self.endpoint_health[target.name]["abort_reason"] or self.reason
                if self.stop.is_set() or reason == states.STOP_CANCELLED_BY_USER:
                    record.termination_reason, record.termination_limit_seconds = "user_stop", None
                    record.error, record.error_code, record.exception_class = (
                        states.STOP_CANCELLED_BY_USER, rc.USER_STOP, None)
                elif clock.monotonic() >= self.deadline:
                    record.termination_reason = "run_duration_limit"
                    record.termination_limit_seconds = self.config.max_duration_seconds
                    record.error, record.error_code, record.exception_class = (
                        states.STOP_MAX_DURATION, rc.RUN_DURATION_LIMIT, None)
                elif self.memory_limit_reached:
                    record.termination_reason, record.termination_limit_seconds = "memory_limit", None
                    record.error, record.error_code, record.exception_class = self.reason, rc.MEMORY_LIMIT, None
                elif reason == states.STOP_ERROR_THRESHOLD:
                    record.termination_reason, record.termination_limit_seconds = "error_threshold", None
                    record.error, record.error_code, record.exception_class = (
                        f"stopped after {self.config.stop_after_errors} request errors", rc.ERROR_THRESHOLD, None)
                elif reason == states.STOP_RATE_LIMIT:
                    record.termination_reason, record.termination_limit_seconds = "rate_limit_threshold", None
                    record.error, record.error_code, record.exception_class = (
                        states.STOP_RATE_LIMIT, rc.RATE_LIMIT_THRESHOLD, None)
                elif self.endpoint_health[target.name]["abort_reason"]:
                    record.termination_reason, record.termination_limit_seconds = "endpoint_unresponsive", self.config.unresponsive_for_seconds
                    record.error, record.error_code, record.exception_class = (
                        self.endpoint_health[target.name]["abort_reason"], rc.ENDPOINT_UNRESPONSIVE, None)
                elif intentional_deadline_expired():
                    record.termination_reason = "intentional_deadline"
                    record.termination_limit_seconds = timeout
                    record.error, record.error_code, record.exception_class = (
                        "intentional request deadline", rc.INTENTIONAL_DEADLINE, None)
                elif record.status == "timeout" and record.termination_reason in {None, "external_cancellation"}:
                    record.termination_reason = "request_timeout"
                    record.termination_limit_seconds = record.request_timeout_seconds
                elif not record.termination_reason:
                    record.termination_reason = "intentional_cancellation" if spec.cancel_after_ms else "workload_cancelled"
                    record.termination_limit_seconds = spec.cancel_after_ms / 1000 if spec.cancel_after_ms else None
            record.condition_id = condition_id
            record.dispatch_ms = (started-self.start)*1000 if token is not None else None
            record.timing_start_ms = ((record._timing_started_monotonic - self.start) * 1000
                if record._timing_started_monotonic is not None else record.dispatch_ms)
            if record._request_body_sent_monotonic is not None:
                record.request_body_sent_ms = (record._request_body_sent_monotonic - self.start) * 1000
            record.completed_ms = (completed_before_progress[1] if completed_before_progress
                                   else (clock.monotonic()-self.start)*1000)
            record.workload = {**spec.workload, **record.workload}
            record.load_point = dict(spec.load_point) if spec.load_point else None
            record.requested_input_tokens = spec.requested_input_tokens
            record.requested_output_tokens = spec.requested_output_tokens
            record.scheduled_ms = spec.workload.get("scheduled_ms")
            record.client_wait_ms = (max(0, record.dispatch_ms-record.scheduled_ms)
                if record.scheduled_ms is not None and record.dispatch_ms is not None else None)
            record.overlap = overlap
            intentional = (record.status == "cancelled" and record.termination_reason in {
                "generation_chunk_limit", "intentional_cancellation", "intentional_cancellation_deadline",
            }) or (
                record.status == "timeout" and (record.termination_reason == "intentional_deadline"
                    or (spec.scenario in {"client_deadline", "deadline_probe", "client_cancel"}
                        and timeout_override is not None and record.termination_reason in {
                            "request_timeout", "read_timeout", "write_timeout", "pool_timeout",
                            "transport_timeout", "request_deadline",
                        })))
            record.intentional = intentional
            propagating_error = False
            try:
                try:
                    record = score_response(spec, record)
                    if evaluate_record is not None:
                        evaluate_record(record)
                except Exception as exc:
                    failure = failure or exc
                finally:
                    self.records.append(record)
                    self._observe_placement(target, record)
                    if record.scenario not in states.SETUP_PROBE_SCENARIOS:
                        self.saved_counts[record.target] += 1
                        self._publish_request_counts()
                if isinstance(failure, asyncio.CancelledError):
                    # Scoring returns a copy; callers need this retained record.
                    failure.giraffe_record = record
                # Real clients report body reads immediately, including SSE
                # comments/reasoning. Test/alternate clients can provide record evidence.
                if (not evidence_probe and not getattr(client, "reports_response_activity", False)
                        and (record.response_body_bytes or record.chunks or record.output or record.reasoning)):
                    self.endpoint_response(target.name)
                if (token is not None and not readiness and not evidence_probe and record.http_status != 429
                        and no_response_failure(record, include_timeouts=not _stress(spec.scenario))
                        and not intentional and timeout_override is None
                        and deadline_override is None and spec.cancel_after_ms is None
                        and spec.cancel_after_chunks is None and not self.stop.is_set()
                        and clock.monotonic() < self.deadline):
                    self.endpoint_failure(target.name, record.id)
                if record.status == "cancelled" and not intentional and timeout_override is None:
                    reason = self.stop_reason(target.name)
                    # Stress phases can cancel their own requests while the run continues.
                    if reason or not _stress(spec.scenario):
                        if self.endpoint_health[target.name]["abort_reason"]:
                            record.error, record.error_code, record.exception_class = (
                                self.endpoint_health[target.name]["abort_reason"], rc.ENDPOINT_UNRESPONSIVE, None)
                        self.mark_unfinished(target.name, _scenario_checks(spec))
                budget_only = bool(set(spec.check_ids) & {"prefix", "sessions", "tools"}) and reasoning_budget(record)
                if rate_limit_control and not observes_headers and record.http_status is not None:
                    observe_http_status(record.http_status, record.retry_after_seconds)
                if request_outcome(record) == "not_dispatched" and not readiness:
                    # Input failures consume the error stop budget, not server error rates.
                    self.errors += 1
                if _serving_failure(record, spec.scenario) and not readiness and not intentional and not budget_only:
                    if record.http_status != 429:
                        self.errors += 1
                    record.check_ids = list(dict.fromkeys([*record.check_ids, *[
                        name for name in ("access", "serving", "first_output") if name in self.config.checks]]))
                if budget_exempt:
                    self.observations[target.name].setdefault("readiness_requests", []).append(record.id)
                if condition is not None:
                    condition["running"] -= int(token is not None)
                    condition["completed"] += 1
                    condition["failed"] += int(_request_failed(record))
                    result_status = request_status(record.model_dump(include={"status", "score", "valid"}))
                    statuses = condition.setdefault("request_statuses", {})
                    statuses[result_status] = statuses.get(result_status, 0) + 1
                    if record.status == "cancelled" and not intentional and (
                            self.stop.is_set() or self.reason or clock.monotonic() >= self.deadline):
                        condition["reason"] = self.condition_reason(target.name)
                # Live visualization gets measurements only, never retained response bodies.
                try:
                    warning = self.timeout_watch.observe(record, (clock.monotonic() - self.start),
                        readiness=readiness, evidence_probe=evidence_probe)
                    if warning is not None:
                        self.observations[target.name]["timeout_warnings"] = [
                            item for item in self.timeout_watch.warnings if item["target"] == target.name][-16:]
                        self.emit("timeout_warning", target.name, spec.scenario, timeout_warning=warning)
                    request_snapshot = record.model_dump(mode="json", include={
                        "id", "target", "fixture_id", "scenario", "condition_id", "intentional", "status", "valid", "score", "outcome", "not_dispatched",
                        "elapsed_ms", "first_output_ms", "check_ids", "http_status", "retry_after_seconds", "sent",
                        "request_timeout_seconds", "termination_reason", "termination_limit_seconds",
                        "started_at", "dispatch_ms", "completed_ms", "timing_start_ms",
                        *({"request_body_sent_ms"} if record.request_body_sent_ms is not None else ()),
                        "timing_schema", "first_token_ms", "first_reasoning_ms", "last_output_ms",
                        "stream", "stream_end_ms", "answer_reads", "answer_chunks", "answer_chars",
                        "first_read_answer_chars", "first_read_output_tokens", "last_read_output_tokens",
                        "read_output_tokens_source",
                        "max_stream_gap_ms", "input_tokens", "output_tokens",
                        "completion_tokens", "reasoning_tokens", "cached_prompt_tokens", "finish_reason",
                    })
                    if record.outcome == "budget_exhausted":
                        # Preserve the budget predicate when live reports rebuild records,
                        # without retaining any response or reasoning content.
                        request_snapshot.update(reasoning_stripped=True, error=record.error,
                                                error_code=record.error_code)
                    self.emit("request_completed", target.name, spec.scenario, status=record.status,
                              request_budget_exempt=budget_exempt, budget_request_slot=record._budget_request_slot,
                              condition_id=condition_id, condition_summary=dict(condition) if condition else None,
                              input_chars=request_parameters["input_chars"], requested_max_tokens=output_cap,
                              requested_input_tokens=spec.requested_input_tokens,
                              **({"user": {key: spec.workload[key] for key in ("user_id", "population", "profile", "window_id", "phase", "request_sequence", "session_id", "turn_id", "conversation_sequence", "role", "matched_work_sequence", "trigger", "heavy_profile", "cancellation_role", "cohort", "origin", "work_sequence", "activation_seconds") if key in spec.workload}} if "multi_user" in spec.check_ids else {}),
                              request_slot=request_slot, request=request_snapshot, intentional=intentional)
                except Exception:
                    if not isinstance(failure, asyncio.CancelledError):
                        raise
                    logging.getLogger(__name__).exception("Progress callback failed during request cancellation")
                if failure is not None:
                    raise failure
                return record
            except BaseException:
                propagating_error = True
                raise
            finally:
                try:
                    if finalize_record is not None:
                        finalize_record(record)
                except Exception:
                    if not propagating_error:
                        raise
                    logger.exception("Could not finalize terminal request %s", record.id)
                finally:
                    try:
                        self.record_finished(record)
                    except Exception:
                        logger.exception("Could not persist terminal request %s", record.id)

    async def group(self, target, client, specs, scenario, count=None, concurrency=1, checks=()):
        count = count if count is not None else self.config.samples
        workload = specs[0].workload if specs else {}
        request_parameters = {"concurrency": concurrency,
            "same_prompt": bool(specs) and len({json.dumps(specs[i % len(specs)].messages, sort_keys=True)
                                               for i in range(count)}) == 1}
        self.start_condition(target.name, scenario, workload, count, request_parameters=request_parameters)
        self.emit("scenario_started", target.name, scenario, planned_requests=count)
        if not specs:
            self.unfinished[target.name].update(checks)
            self.finish_condition(target.name, scenario, workload)
            return []
        try:
            results = [None] * count
            next_index = 0
            failed = False
            workers = []

            async def worker():
                nonlocal next_index, failed
                while next_index < count and not failed:
                    if not self.allowed(target.name):
                        spec = _spec(specs[next_index % len(specs)], scenario, checks)
                        self.mark_unfinished(target.name, _scenario_checks(spec))
                        return
                    index = next_index
                    next_index += 1
                    spec = _spec(specs[index % len(specs)], scenario, checks)
                    try:
                        results[index] = await self.request(
                            target, client, spec, request_parameters=request_parameters)
                    except BaseException:
                        failed = True
                        current = asyncio.current_task()
                        for sibling in workers:
                            if sibling is not current and not sibling.done():
                                sibling.cancel()
                        raise

            # Stop dispatch on the first failure, then join cancelled siblings
            # so every in-flight request has a terminal record before returning.
            workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, count))]
            outcomes = await asyncio.gather(*workers, return_exceptions=True)
            failures = [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
            if failures:
                # A sibling cancellation must not hide the original worker bug.
                raise next((failure for failure in failures if isinstance(failure, Exception)), failures[0])
            result = [record for record in results if record is not None]
            if len(result) < count:
                self.unfinished[target.name].update(checks)
            return result
        finally:
            self.emit("scenario_finished", target.name, scenario)
            self.finish_condition(target.name, scenario, workload)

    async def monitor(self, tasks):
        cancelled_targets = set()
        while not all(task.done() for task in tasks):
            await asyncio.sleep(.05)
            now = clock.monotonic()
            self.timing_health.sample(now)
            self.max_lag_ms = max(self.max_lag_ms, self.timing_health.max_lag_ms)
            if all(task.done() for task in tasks):
                return
            reason = self.stop_reason()
            if reason and reason != states.STOP_REQUEST_BUDGET:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                return
            for target, task in self.target_tasks.items():
                if (self.endpoint_health[target]["abort_reason"] and target not in cancelled_targets
                        and not task.done()):
                    cancelled_targets.add(target)
                    task.cancel()


async def _restart(run: _Run, target: Target) -> bool:
    if run.config.restart_target != target.name:
        return True
    observation = {"requested": True, "status": states.RESTART_BLOCKED, "readiness_ms": None,
                   "coverage": "Only this configured hook; individual backend restart unverified"}
    run.observations[target.name]["restart"] = observation
    if not target.restart_command:
        observation["reason"] = "Explicit restart requires a configured restart_command"
        run.restart_reasons[target.name] = rc.reason("restart_command_missing")
        return False
    if not run.allowed(target.name):
        observation["reason"] = "No remaining run budget for restart and readiness"
        run.restart_reasons[target.name] = run.refusal_reason(target.name)
        return False
    process = None
    started = clock.monotonic()
    deadline_bound = False  # the run's time limit, not the request timeout, bounds the hook wait
    try:
        process = await asyncio.create_subprocess_exec(
            *target.restart_command, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        now = clock.monotonic()
        deadline_bound = run.deadline - now <= run.config.request_timeout_seconds
        await asyncio.wait_for(process.wait(), min(run.config.request_timeout_seconds,
                                                  max(.001, run.deadline-now)))
        observation["hook_ms"] = round((clock.monotonic()-started)*1000, 3)
        if process.returncode:
            observation["reason"] = f"Restart hook exited with status {process.returncode}"
            run.restart_reasons[target.name] = rc.reason("restart_hook_failed", exit_status=process.returncode)
            return False
        observation["status"] = states.RESTART_HOOK_COMPLETED
        observation["started_monotonic"] = started
        return True
    except (OSError, TimeoutError) as exc:
        observation["reason"] = f"Restart hook did not complete ({type(exc).__name__})"
        # A launch failure (OSError) or a wait cut by the request timeout is the hook's; a wait cut by the
        # run's time limit is that limit's (the form stop_cause_reason gives a duration stop).
        run.restart_reasons[target.name] = (rc.reason("time_limited") if isinstance(exc, TimeoutError) and deadline_bound
                                            else rc.reason("restart_hook_failed"))
        return False
    finally:
        if process and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 1)
            except TimeoutError:
                process.kill()
                await process.wait()


_GPU_FAMILIES = {"memory", "utilization", "temperature", "throttling", "device_errors"}


def _gpu_snapshot(snapshot):
    samples = [s for s in snapshot.get("samples", []) if s["family"] in _GPU_FAMILIES]
    families = {s["family"] for s in samples if not s["stale"]}
    return {**snapshot, "samples": samples, "unavailable": sorted(set(_GPU_FAMILIES)-families)}


def _gpu_scraped(snapshot):
    return snapshot.get("status") == "available" and any(
        sample["family"] in _GPU_FAMILIES and not sample["stale"] for sample in snapshot.get("samples", []))


async def _metrics(run, target, phase):
    from giraffe.telemetry import scrape
    data = run.observations[target.name]["serving_telemetry"]
    # Reserve the last slot for the final end scrape, including GPU-only runs.
    limit = run.config.metrics_max_samples - (phase != "end")
    if len(data["snapshots"]) >= limit:
        data["sample_limit_reached"] = True
        return
    # Calling this helper explicitly requests runtime telemetry. Host-only collection
    # shares the scheduler but must not implicitly enable the runtime exporter.
    snapshot = await scrape(run, target, phase, force=True)
    data["snapshots"].append(snapshot)
    run.observations[target.name]["metrics"].append(_gpu_snapshot(snapshot))


async def _finish_gpu_observation(run, target):
    """Allow DCGM at least one refresh, bounded by the enclosing run deadline."""
    data = run.observations[target.name]["serving_telemetry"]
    first = next((snap["elapsed_seconds"] for snap in data["snapshots"] if _gpu_scraped(snap)), None)
    window = run.config.gpu_min_observation_seconds
    if first is not None and not run.stop_reason(target.name):
        delay = min(max(0, window-(clock.monotonic()-run.start-first)),
                    max(0, run.deadline-clock.monotonic()-.01))
        if delay:
            try:
                await asyncio.wait_for(run.stop.wait(), delay)
            except TimeoutError:
                pass
    count = len(data["snapshots"])
    await _metrics(run, target, "end")
    # Only a successful, fresh end scrape closes the window; failed end scrapes leave it open.
    end = data["snapshots"][-1] if len(data["snapshots"]) > count else None
    last = next((snap["elapsed_seconds"] for snap in reversed(data["snapshots"]) if _gpu_scraped(snap)), None)
    elapsed = last - first if first is not None and last is not None else 0
    fresh_end = end is not None and _gpu_scraped(end)
    run.observations[target.name]["gpu_observation_window"] = {
        "required_seconds": window, "elapsed_seconds": elapsed,
        "end_scrape_status": end["status"] if end else "not_collected", "end_scrape_fresh": fresh_end,
        "complete": first is not None and fresh_end and elapsed >= window}


async def _context_fixtures(run, target, client, fixtures, source=None):
    """Size recall cases locally with the target tokenizer, without inference."""
    from .fixtures import CONTEXT_SIZING_VERSION, _context_request
    from .local_tokenizer import prepare_messages

    config = _check_config(run.config, "context")
    prepared, evidence = [], []
    for original in fixtures["context"]:
        _, size, position, *_ = original.fixture_id.split(".")
        output_budget = original.max_tokens or config.max_output_tokens
        available = config.context_limit - output_budget
        near_limit = math.ceil(config.context_limit * .8)
        # Reach the full-window coverage threshold without spending output room.
        desired = max(1, min(int(config.context_limit * .85), available))
        minimum = near_limit if size == "long" and available >= near_limit else 1
        if size != "long":
            desired = max(1, desired // 3)

        def build(chars, variant=False):
            # The fixture builder takes a character allowance; the tokenizer
            # determines that allowance using the complete rendered chat prompt.
            allowance = chars if size == "long" else chars * 3
            local = config.model_copy(update={"context_limit": max(128, allowance + output_budget + 32)})
            request = _context_request(local, size, position)
            if variant:
                # A one-token window can fall in a gap of the filler's token counts;
                # a longer closing instruction shifts every count by a fixed amount.
                request.messages = [{**message, "content": message["content"].replace(
                    "\nReply with the box label only.", "\nReply with the box label only, no other text.")}
                    for message in request.messages]
                request.input_chars = sum(len(message["content"]) for message in request.messages)
            return request

        for variant in (False, True):
            result = await prepare_messages(run, target, "context_preparation",
                                            lambda chars: build(chars, variant).messages,
                                            desired, tolerance=.01, accepted_token_range=(minimum, max(0, available)))
            # Only a gap in the token counts can be shifted past; other failures repeat unchanged.
            if result.get("reason_code") != "input_sizing_unavailable" or not result.get("sizing_gap"):
                break
        if result.get("input_tokens") is not None and result["input_tokens"] > available and result["filler_chars"] == 0:
            result.update(status="unavailable", reason_code="context_window_exceeded", reason=(
                f"The minimum locally counted prompt ({result['input_tokens']} tokens) plus the configured output "
                f"allowance ({output_budget} tokens) exceeds context_limit ({config.context_limit}). "
                "Reduce test_options.context.max_output_tokens, or increase test_options.context.context_limit "
                "only if the server supports that window."))
        evidence.append({key: value for key, value in result.items() if key != "messages"}
                        | ({"prompt_variant": "closing_instruction_no_other_text"} if variant else {}))
        if result["status"] != "calibrated":
            run.observations[target.name]["context_calibration"] = {
                "status": "unavailable", "reason": result["reason"], "method": "local_tokenizer",
                "sizing_version": CONTEXT_SIZING_VERSION, "preparations": evidence}
            run.mark_unfinished(target.name, {"context"})
            return []
        spec = build(result["filler_chars"], variant)
        spec.messages = result["messages"]
        spec.requested_input_tokens = desired
        spec.workload.update(calibrated_input_tokens=result["input_tokens"], input_token_source=result["method"],
                             token_count_scope=result["token_count_scope"],
                             tokenizer=result["tokenizer"], context_group=f"{desired} target tokens")
        if variant:
            spec.workload["prompt_variant"] = "closing_instruction_no_other_text"
        prepared.append(spec)
    run.observations[target.name]["context_calibration"] = {
        "status": "sized_locally", "method": "local_tokenizer", "sizing_version": CONTEXT_SIZING_VERSION,
        "preparations": evidence}
    return prepared


def _expected_setup_error(exc):
    """The client-setup cause (``client_setup_failed.setup_cause``), or None for a likely bug."""
    # Transport/TLS, missing local credentials/files, and explicit tokenizer setup
    # failures are operational. Arbitrary ValueError/RuntimeError can be bugs.
    if isinstance(exc, (httpx.HTTPError, httpx.InvalidURL)):
        return "http_client_error"
    if isinstance(exc, OSError):
        return "local_os_error"
    if isinstance(exc, TokenizerUnavailable):
        return "tokenizer_unavailable"
    if isinstance(exc, ValueError) and getattr(exc, "code", None) in rc.CLIENT_SETUP_ERROR_CODES:
        return "credential_env_missing"
    return None


def _target_error(run, target, enabled, exc):
    if setup_cause := _expected_setup_error(exc):
        detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        run.observations[target.name]["client_error"] = f"Client setup failed ({detail})"
        run.client_error_reasons[target.name] = rc.reason("client_setup_failed", setup_cause=setup_cause)
    else:
        logging.getLogger(__name__).exception("Internal error in Giraffe (%s)", type(exc).__name__)
        run.observations[target.name]["client_error"] = (
            f"Internal error in Giraffe ({type(exc).__name__}); see the Giraffe log.")
        run.client_error_reasons[target.name] = rc.reason("internal_error")
    run.unfinished[target.name].update(enabled)


def _identity_only_target(target):
    # Gateway probes never require or inherit shared credentials.
    identity_target = target.model_copy(update={"api_key_env": None, "headers_env": {}})
    identity_target._api_key = None
    return identity_target


def _deferred_identity_client(run, target):
    # Use the shared phase's loaded trust while creating a separate identity pool.
    context = run.deferred_tls_contexts.get(target.name)
    tls_options = {"_tls_context": context} if context is not None else {}
    return LLMClient(_identity_only_target(target), run.config,
                     max_connections=run.connection_limits[target.name], **tls_options)


async def _collect_placement(run, cancelled, absorb_cancellation):
    """Collect every placement read once the run's requests are finished; each read is bounded by the run budget."""
    from giraffe import deployment
    # Close the trigger for every target: no read starts after collection.
    tasks = {target.name: run.placement_tasks.setdefault(target.name, None) for target in run.config.targets}
    pending = {task for task in tasks.values() if task is not None and not task.done()}
    if pending:
        stop_wait = asyncio.create_task(run.stop.wait())
        try:
            # Race every pending read against Stop; once Stop is seen, every unfinished read is cancelled.
            while pending and not cancelled and not run.stop.is_set():
                try:
                    await asyncio.wait(pending | {stop_wait}, return_when=asyncio.FIRST_COMPLETED)
                except asyncio.CancelledError as exc:
                    absorb_cancellation(exc)
                    cancelled = True
                pending = {task for task in pending if not task.done()}
            for task in pending:
                task.cancel()
            stop_wait.cancel()
            try:
                await asyncio.gather(stop_wait, *pending, return_exceptions=True)
            except asyncio.CancelledError as exc:
                absorb_cancellation(exc)
                await asyncio.gather(stop_wait, *pending, return_exceptions=True)
        finally:
            stop_wait.cancel()
    for target in run.config.targets:
        task = tasks[target.name]
        current = run.observations[target.name].get("deployment")
        if task is None or not current:
            continue
        if task in pending or task.cancelled():
            result = deployment.unknown_placement(target, "Run stopped before placement could be observed.")
        elif task.exception() is not None:
            result = deployment.unknown_placement(target, "Runtime placement inventory unavailable or invalid.")
        else:
            result = task.result()
        current["model_placement"] = result


async def _target(run: _Run, target: Target, fixtures: dict, *, defer_attribution=False, defer_policy=False,
                  defer_access=False):
    config, enabled = run.config, set(run.config.checks)
    if defer_attribution:
        enabled.discard("gateway_attribution")
    if defer_policy:
        enabled.discard("gateway_policy")
    if defer_access:
        enabled.discard("gateway_access")
    telemetry_task = None
    telemetry_stop = asyncio.Event()
    from giraffe import deployment, telemetry, workloads
    try:
        reason = run.stop_reason(target.name)
        if reason and reason != states.STOP_REQUEST_BUDGET:
            run.unfinished[target.name].update(enabled)
            return
        run.observations[target.name]["deployment"] = await deployment.snapshot(target, config, run.deadline, run.stop,
                    **({"run_start": run.start} if "scale_down" in config.checks else {}))
        run.observations[target.name]["deployment"]["model_residency"] = {
            "before_preparation": run.preparation_residency.get(target.name, deployment.unknown_residency(target, "Initial observation unavailable.")),
            "after_preparation": deployment.unknown_residency(target, "Preparation did not reach the second observation."),
        }
        run.observations[target.name]["deployment"]["model_placement"] = deployment.unknown_placement(
            target, "No inference request succeeded, so placement was not observed.")
        if not await _restart(run, target):
            run.stop_reason(target.name)
            return
        # GPU observations do not require an inference client or an unrelated
        # warm-up. An explicitly requested restart still needs readiness probes.
        if enabled == {"gpu"} and config.restart_target != target.name:
            await _metrics(run, target, "start")
            return
        gateway_only = config.restart_target != target.name and gateway_identities_only(enabled)
        client_target = _identity_only_target(target) if gateway_only else target
        async with LLMClient(client_target, config, max_connections=run.connection_limits[target.name]) as client:
            if (defer_attribution or defer_policy or defer_access) and (context := getattr(client, "tls_context", None)) is not None:
                run.deferred_tls_contexts[target.name] = context
            client.logprob_budget = run.logprob_budget
            client.on_response = lambda: run.endpoint_response(target.name)
            data = run.observations[target.name]["serving_telemetry"]
            data["host_configured"] = bool(target.host_metrics_url)
            run.preparation(target.name, "runtime_metrics_discovery", "Checking available runtime telemetry", "running")
            await _metrics(run, target, "start")
            available = data["snapshots"] and data["snapshots"][-1]["status"] in states.TELEMETRY_DISCOVERY_REUSABLE_STATUSES
            discovery = run.observations[target.name].get("runtime_metrics_discovery", {})
            run.preparation(target.name, "runtime_metrics_discovery", "Runtime telemetry capability", "completed" if available else "unavailable", discovery.get("reason"))
            if available or target.metrics_url or config.metrics or target.host_metrics_url or target.deployment.collector_url:
                telemetry_task = asyncio.create_task(telemetry.sample_during(
                    run, target, stop_event=telemetry_stop))
            restart = run.observations[target.name]["restart"]
            if enabled & {"access", "serving", "first_output", "generation"} or restart:
                response_config = _response_config(config, initial=True)
                initial_specs = builtin_fixtures(response_config)["short"]
                if restart and restart["status"] == states.RESTART_HOOK_COMPLETED:
                    readiness_end = clock.monotonic() + config.readiness_timeout_seconds
                    ready_deadline = min(run.deadline, readiness_end)
                    run_deadline_bound = run.deadline <= readiness_end
                    backoff = .1
                    initial = []
                    restart["health_polls"] = []
                    ended = "time"  # which exit ended readiness: time, stop, or the probe's record
                    record = None
                    while clock.monotonic() < ready_deadline:
                        if run.stop_reason(target.name):
                            ended = "stop"
                            break
                        try:
                            async with asyncio.timeout_at(ready_deadline):
                                ready = await client.ready(ready_deadline)
                        except TimeoutError:
                            ready = False
                        restart["health_polls"].append({"elapsed_seconds": clock.monotonic()-run.start,
                                                        "ready": ready})
                        if ready:
                            probe = _spec(initial_specs[0], states.SETUP_PROBE_READINESS).model_copy(update={"check_ids": []})
                            record = await run.request(target, client, probe, deadline_override=ready_deadline,
                                                       budget_exemption=states.REQUEST_BUDGET_EXEMPTION_RESTART_READINESS)
                            if record and request_outcome(record) == "ok":
                                record.check_ids = [name for name in ("access", "serving", "first_output")
                                                    if name in enabled]
                                initial = [record]
                            ended = "probe"
                            break
                        await asyncio.sleep(min(backoff, max(0, ready_deadline-clock.monotonic())))
                        backoff = min(5, backoff * 2)
                    restart["status"] = states.RESTART_READY if initial else states.RESTART_BLOCKED
                    restart["readiness_ms"] = round((clock.monotonic()-restart.pop("started_monotonic"))*1000, 3)
                    if restart["status"] == states.RESTART_BLOCKED:
                        run.stop_reason(target.name)
                        restart["reason"] = "No successful inference within readiness budget"
                        # Labelled by the exit that ended readiness, read after the stop_reason call above.
                        halt = run.halt_reason(target.name)
                        hard = halt is not None and (bool(run.endpoint_health[target.name]["abort_reason"])
                                                     or run.stop_cause.kind not in states.STOP_SOFT_KINDS)
                        if ended == "stop" or ended == "time" and run_deadline_bound:
                            label = halt
                        elif ended == "probe" and (record is None or request_outcome(record) == "cancelled"):
                            label = halt if hard else None  # cut in flight or not sent: the run's hard cause
                        else:
                            label = None  # the probe ran and did not succeed, or readiness's own time ran out
                        run.restart_reasons[target.name] = label or rc.reason("restart_not_ready")
                        return
                else:
                    await run.group(target, client, initial_specs, "initial", count=1)
            run.finish_checks(target.name, {"access"})
            if config.stream and not gateway_only and hasattr(client, "token_evidence_probe"):
                # A one-token inference can still have a slow first response.
                # Share one configured timeout across compatibility retries.
                probe_end = min(run.deadline, clock.monotonic() + config.request_timeout_seconds)
                run.preparation(target.name, states.SETUP_PROBE_PERFORMANCE_EVIDENCE, "Checking streamed token and usage support", "running")
                client.on_response = None
                probe_count = 0
                planned_reserve = run.token_evidence_reserve(target)
                probe_failure = None
                try:
                    while (run.allowed(target.name) and clock.monotonic() < probe_end
                           and (run.remaining(target.name) is None or run.remaining(target.name) > max(
                               1, planned_reserve - (run.budget_counts[target.name] - probe_count)))):
                        spec = client.token_evidence_probe()
                        if spec is None:
                            break
                        spec = spec.model_copy(update={"request_timeout_seconds": min(spec.request_timeout_seconds, max(.001, probe_end - clock.monotonic()))})
                        record = await run.request(target, client, spec, deadline_override=probe_end)
                        if record is None:
                            break
                        probe_count += 1
                        run.observations[target.name]["token_evidence"] = client.observe_token_evidence_probe(record)
                except asyncio.CancelledError:
                    probe_failure = states.STOP_RUN_CANCELLED
                    raise
                except Exception as exc:
                    probe_failure = f"Compatibility probe did not complete ({type(exc).__name__})."
                    raise
                finally:
                    # No awaits: request() persists cancellation before re-raising,
                    # and both live and saved summaries must close before it escapes.
                    client.on_response = lambda: run.endpoint_response(target.name)
                    stop_reason = run.stop_reason(target.name)
                    stopped = stop_reason is not None and stop_reason != states.STOP_REQUEST_BUDGET
                    if stopped:
                        reason = f"Token-evidence compatibility probe stopped: {stop_reason}."
                    elif probe_failure:
                        reason = probe_failure
                    else:
                        remaining = run.remaining(target.name)
                        reserve = max(1, planned_reserve - (run.budget_counts[target.name] - probe_count))
                        if clock.monotonic() >= probe_end or remaining is not None and remaining <= reserve:
                            phase = "retry" if probe_count else "probe"
                            reason = f"No request budget or preparation time remained for a token-evidence compatibility {phase}."
                        else:
                            reason = "Token-evidence compatibility probe did not complete."
                    evidence = client.finish_token_evidence_probe(reason, interrupted=stopped or probe_failure is not None)
                    run.observations[target.name]["token_evidence"] = evidence
                    complete_evidence = (evidence.get("status") == states.TOKEN_EVIDENCE_OBSERVED
                                         and evidence.get("logprobs") == evidence.get("usage") == states.TOKEN_EVIDENCE_SUPPORTED
                                         and not evidence.get("missing_usage_fields"))
                    run.preparation(target.name, states.SETUP_PROBE_PERFORMANCE_EVIDENCE, "Streamed token and usage support",
                                    "completed" if complete_evidence else "unavailable", evidence.get("reason"))
                    run.finish_condition(target.name, states.SETUP_PROBE_PERFORMANCE_EVIDENCE, reason=evidence.get("reason"),
                                         verdict="pass" if complete_evidence else "inconclusive")
            run.observations[target.name]["deployment"]["model_residency"]["after_preparation"] = (
                await deployment.model_residency(target, config, deadline=run.deadline, stop=run.stop))
            if enabled & {"serving", "first_output"}:
                response_config = _response_config(config)
                response_specs = builtin_fixtures(response_config)["short"]
                await run.group(target, client, response_specs, "warm", count=response_config.samples)
            run.finish_checks(target.name, {"serving", "first_output"})
            if "generation" in enabled:
                effective = _check_config(config, "generation")
                await run.group(target, client, builtin_fixtures(effective)["generation"], "generation",
                                count=effective.samples, checks=["generation"])
            run.finish_checks(target.name, {"generation"})
            if "context" in enabled:
                effective = _check_config(config, "context")
                check_fixtures = builtin_fixtures(effective)
                context_fixtures = await _context_fixtures(run, target, client, check_fixtures)
                count = max(effective.samples, len(check_fixtures["context"]))
                if context_fixtures:
                    await run.group(target, client, context_fixtures, "context", count=count, checks=["context"])
                else:
                    run.plan_condition(target.name, "context")
                    run.finish_condition(target.name, "context", reason=run.observations[target.name]["context_calibration"]["reason"],
                                         load_point_result={"status": "skipped"})
            run.finish_checks(target.name, {"context"})
            for check_id in ("correctness", "json"):
                if check_id in enabled:
                    if check_id == "correctness" and run.pack_specs:
                        await run.group(target, client, run.pack_specs, "pack_control",
                                        count=len(run.pack_specs), checks=["correctness"])
                        effective = _check_config(config, "correctness")
                        if "load" not in enabled:
                            await run.group(target, client, run.pack_specs, "pack_loaded",
                                            count=max(len(run.pack_specs), effective.concurrency),
                                            concurrency=effective.concurrency, checks=["correctness"])
                        run.finish_checks(target.name, {check_id})
                        continue
                    effective = _check_config(config, check_id)
                    check_fixtures = builtin_fixtures(effective)
                    if check_id == "correctness":
                        # Explicit custom request settings belong to their fixture.
                        check_fixtures[check_id].extend(spec.model_copy(update={
                            "max_tokens": spec.max_tokens if spec.max_tokens is not None else effective.max_output_tokens,
                            "deadline_source": ("run" if spec.request_timeout_seconds is not None
                                                else "check" if effective._request_timeout_check else "run"),
                            "timeout_check": (None if spec.request_timeout_seconds is not None
                                              else effective._request_timeout_check),
                            "timeout_setting": (f"custom_fixtures ({config.custom_fixtures}, fixture {spec.fixture_id}).request_timeout_seconds"
                                                if spec.request_timeout_seconds is not None else None),
                            "request_timeout_seconds": (spec.request_timeout_seconds if spec.request_timeout_seconds is not None
                                                        else effective.request_timeout_seconds)})
                            for spec in fixtures[check_id] if spec.workload.get("request_source") == "custom_fixtures")
                    specs = [spec.model_copy(update={"options": deterministic_options(effective, spec.options)})
                             for spec in check_fixtures[check_id]]
                    await run.group(target, client, specs, f"{check_id}_c{effective.concurrency}",
                                    count=max(effective.samples, len(specs)),
                                    concurrency=effective.concurrency, checks=[check_id])
                    run.finish_checks(target.name, {check_id})
            if "cancellation" in enabled:
                effective = _check_config(config, "cancellation")
                options = config.effective_check("cancellation")
                cancellation_fixtures = builtin_fixtures(effective)
                from .cancellation_recipe import BACKEND_STEP, cancellation_recipe
                planned = {step.scenario: step.count for step in cancellation_recipe(options, cancellation_fixtures["limits"])}
                normal = [spec.model_copy(update={"scorer": "none", "options": deterministic_options(config, spec.options)})
                                 if spec.fixture_id.startswith("limits.stop.") else spec
                                 for spec in cancellation_fixtures["limits"] if spec.cancel_after_ms is None
                                 and not spec.fixture_id.startswith("limits.stop_control")]
                cancel = [spec.model_copy(update={"cancel_after_ms": None,
                                                 "cancel_after_chunks": options["cancel_after_chunks"]})
                          for spec in cancellation_fixtures["limits"] if spec.cancel_after_ms is not None]
                await run.group(target, client, [spec for spec in cancellation_fixtures["limits"]
                                if spec.fixture_id.startswith("limits.stop_control")], "stop_control",
                                count=planned["stop_control"], checks=["cancellation"])
                await run.group(target, client, normal, "limits",
                                count=planned["limits"], checks=["cancellation"])
                if "cancellation_baseline" in planned:
                    # Same-fixture baseline: a follow-up queued behind leaked generation shows as delay.
                    await run.group(target, client, cancellation_fixtures["short"][:1], "cancellation_baseline",
                                    count=planned["cancellation_baseline"], checks=["cancellation"])
                await run.group(target, client, cancel, "client_cancel", count=planned.get("client_cancel", 0),
                                checks=["cancellation"])
                # Follow-ups go immediately after the disconnect, while leaked work would still run.
                await run.group(target, client, cancellation_fixtures["short"], "cancellation_probe",
                                count=planned["cancellation_probe"], checks=["cancellation"])
                if "client_deadline" in planned:  # Only planned with a cancel fixture, so cancel[0] exists.
                    deadline_spec = _spec(cancel[0].model_copy(update={"cancel_after_ms": None, "cancel_after_chunks": None}),
                                          "client_deadline", ["cancellation"])
                    probe_timeout = min(options["deadline_probe_ms"] / 1000, effective.request_timeout_seconds)
                    run.observations[target.name]["deadline_probe_ms"] = probe_timeout * 1000
                    await run.request(target, client, deadline_spec, timeout_override=probe_timeout)
                if BACKEND_STEP in planned:
                    from giraffe.backend_cancellation import exercise
                    await exercise(run, target, client, cancellation_fixtures)
            run.finish_checks(target.name, {"cancellation"})
            if "recovery" in enabled:
                effective = _check_config(config, "recovery")
                probe_specs = builtin_fixtures(effective)["sustained"]
                from .planning import recovery_later_reserves
                later_reserve, has_later_work = recovery_later_reserves(
                    config, runtime_counts_by_target={target.name: run.runtime_gateway_request_counts(target)},
                )[target.name]
                if "cancellation" in enabled and not run.stop_reason(target.name):
                    cleanup = config.effective_check("cancellation")["cleanup_seconds"]
                    await asyncio.sleep(max(0, min(5, cleanup, run.deadline - clock.monotonic())))
                remaining = run.remaining(target.name)
                if remaining is None or remaining > (
                        later_reserve + 2 * effective.samples
                        + max(effective.limits.min_samples, effective.concurrency*2)):
                    # Uncounted warm-up so the baseline is not the probe fixture's cold first use.
                    await run.request(target, client, probe_specs[0].model_copy(update={
                        "scenario": "recovery_prime", "check_ids": []}))
                await run.group(target, client, probe_specs, "recovery_baseline",
                                count=effective.samples, checks=["recovery"])
                remaining = run.remaining(target.name)
                reserved = later_reserve + effective.samples
                # Preserve later fixed work and probes; cap the remaining share
                # only when another selected check still needs request budget.
                allowance = (max(0, min(remaining // 2 if has_later_work else remaining, remaining-reserved))
                             if remaining is not None else None)
                run.observations[target.name]["sustained_budget"] = {
                    "allowance": allowance, "reserved_later": reserved,
                    "policy": "reserve fixed later work and probes; half quota cap only with later checks"}
                heavy = traffic_fixtures(effective)
                heavy_specs = [spec.model_copy(update={
                    "deadline_source": "check" if effective._request_timeout_check else "run",
                    "timeout_check": effective._request_timeout_check})
                    for spec in heavy["long_input"] + heavy["long_output"]]
                end = min(run.deadline, clock.monotonic() + effective.sustained_seconds)
                dispatched, exhausted = 0, False
                async def worker():
                    nonlocal dispatched, exhausted
                    while clock.monotonic() < end:
                        if (allowance is not None and dispatched >= allowance) or not run.allowed(target.name):
                            if allowance is not None and dispatched >= allowance:
                                run.mark_request_limit()
                            exhausted = True
                            return
                        index = dispatched
                        dispatched += 1
                        spec = _spec(heavy_specs[index % len(heavy_specs)], "sustained", ["recovery"])
                        await run.request(target, client, spec, admission_deadline=end, prepared_admission=True)
                run.start_condition(target.name, "sustained", planned=allowance, planned_kind="upper_bound")
                run.emit("scenario_started", target.name, "sustained")
                outcomes = await asyncio.gather(*(worker() for _ in range(effective.concurrency)),
                                                return_exceptions=True)
                for outcome in outcomes:
                    # A sustained worker can be cancelled by its own phase or
                    # transport. Preserve its record and still probe recovery.
                    # Cancellation of this target itself propagates from gather.
                    if isinstance(outcome, asyncio.CancelledError) and not asyncio.current_task().cancelling():
                        continue
                    if isinstance(outcome, BaseException):
                        raise outcome
                run.emit("scenario_finished", target.name, "sustained")
                run.finish_condition(target.name, "sustained", reason="sending window ended" if allowance is None or dispatched < allowance else None)
                sustained = [r for r in run.records if r.target == target.name and r.scenario == "sustained"]
                run.observations[target.name]["sustained_batches"] = len(sustained)
                window_ms = max((r.completed_ms for r in sustained), default=0) - min(
                    (r.dispatch_ms for r in sustained), default=0)
                weighted = sum(r.completed_ms-r.dispatch_ms for r in sustained) / window_ms if window_ms else 0
                enough = len(sustained) >= max(effective.limits.min_samples, effective.concurrency*2)
                # Dispatch/refill and drain edges make an exact time average of C
                # impossible. Require >=90% occupancy as well as the observed peak.
                loaded = enough and weighted >= effective.concurrency*.9 and run.peak[(target.name, "sustained")] >= effective.concurrency
                elapsed = clock.monotonic() >= end and end < run.deadline
                successful = sum(request_outcome(r) == "ok" for r in sustained)
                occupied = weighted >= effective.concurrency*.9 and run.peak[(target.name, "sustained")] >= effective.concurrency
                complete = successful >= effective.limits.min_samples and ((elapsed and occupied) or (exhausted and loaded))
                run.observations[target.name]["sustained_complete"] = complete
                run.observations[target.name]["sustained_completion"] = {
                    "reason": "duration elapsed" if elapsed and complete else
                              "allowance consumed with sustained concurrency" if complete else "insufficient load evidence",
                    "time_weighted_in_flight": weighted, "minimum_occupancy_fraction": .9,
                    "requests": len(sustained), "required_requests": max(effective.limits.min_samples, effective.concurrency*2),
                    "successful_requests": successful, "required_successful_requests": effective.limits.min_samples}
                await run.group(target, client, probe_specs, "recovery",
                                count=effective.samples, checks=["recovery"])
            run.finish_checks(target.name, {"recovery"})
            if "scale_down" in enabled and config.scale_down.target == target.name:
                from .scale_down import execute as execute_scale_down
                await execute_scale_down(run, target, client, fixtures, collector_task=telemetry_task)
                run.finish_checks(target.name, {"scale_down"})
            await workloads.execute(run, target, client, fixtures, defer_attribution=defer_attribution,
                                    defer_policy=defer_policy, defer_access=defer_access)
            run.finish_checks(target.name, enabled - {"gpu"})
    except asyncio.CancelledError:
        gateway_deadline = (run.duration_limit_scope == "gateway"
                            and states.STOP_REASON_KIND.get(run.reason) == states.STOP_KIND_DURATION)
        run.unfinished[target.name].update(check for (name, check), phase in run.pending_checks.items()
                                           if name == target.name and (phase == states.CHECK_PHASE_INFERENCE or not gateway_deadline))
        raise
    except Exception as exc:
        _target_error(run, target, enabled, exc)

    finally:
        try:
            run.retire_endpoint_watchdog(target.name)
            preparation = run.observations[target.name].get("preparation", {})
            if preparation.get("status") == "running":
                reason = run.stop_reason(target.name)
                run.preparation(target.name, preparation["scenario"], preparation["step"],
                                "cancelled" if reason else "unavailable", reason or "Preparation did not complete")
            for row in run.observations[target.name]["conditions"]:
                if row["status"] != "finished":
                    run.finish_condition(target.name, row["condition"]["id"])
            if telemetry_task:
                telemetry_stop.set()
                telemetry_task.cancel()
                await asyncio.gather(telemetry_task, return_exceptions=True)
            data = run.observations[target.name]["serving_telemetry"]
            if "gpu" in enabled and "gpu_observation_window" not in run.observations[target.name]:
                await _finish_gpu_observation(run, target)
            elif data["snapshots"] or target.host_metrics_url:
                await _metrics(run, target, "end")
            elif len(data["snapshots"]) < config.metrics_max_samples:
                data["snapshots"].append(await telemetry.scrape(run, target, "not collected"))
            telemetry.summarize(data, config.cache_pressure_threshold)
            run.observations[target.name]["metrics"] = [_gpu_snapshot(snap) for snap in data["snapshots"]]
            current = run.observations[target.name]["deployment"]
            if current and (target.deployment.discovery != "none" or target.deployment.collector_url):
                end = await deployment.snapshot(target, config, run.deadline, run.stop,
                    **({"run_start": run.start} if "scale_down" in config.checks else {}))
                run.observations[target.name]["deployment_history"].append(end)
                observations = [current, *run.observations[target.name]["deployment_history"]]
                initial_signature = deployment.observed_signature(current)
                changes = []
                for item in observations[1:]:
                    signature = deployment.observed_signature(item)
                    if any(signature[key] != initial_signature[key] for key in signature.keys() & initial_signature.keys()):
                        changes.append(item)
                current["continuity"] = "unstable" if changes else "no_observed_change; between samples unverified"
                current["observed_changes"] = changes
            if current:
                served = sorted({r.observed_model for r in run.records if r.target==target.name and r.observed_model})
                if len(served) > 1:
                    current["continuity"] = "unstable"
                    current["observed_model_identity_changes"] = True
                if served:
                    row = current["fields"].setdefault("model.served", {})
                    row["reported"] = deployment._fact(served, "runtime-reported", current["scope"], _now())
                    if "configured" in row and row["configured"]["value"] not in (served, served[0] if len(served) == 1 else served):
                        row["status"] = "conflicting"
                    current["unknown_fields"] = [key for key in current["unknown_fields"] if key != "model.served"]

            run.finish_checks(target.name, enabled)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _target_error(run, target, enabled, exc)


async def _deferred_access(run, target):
    from .gateway_access import configured_probe_count, execute

    check = "gateway_access"
    observations = run.observations[target.name]
    reason = run.stop_reason(target.name)
    if reason not in {None, states.STOP_REQUEST_BUDGET} or observations.get("client_error"):
        run.mark_unfinished(target.name, {check})
        return
    restart = observations["restart"]
    if run.config.restart_target == target.name and (not restart or restart["status"] != states.RESTART_READY):
        run.finish_checks(target.name, {check})
        return
    run.emit("scenario_started", target.name, check)
    try:
        if configured_probe_count(run.config, target):
            async with _deferred_identity_client(run, target) as client:
                await execute(run, target, client)
        else:
            await execute(run, target, None)
    except asyncio.CancelledError:
        run.mark_unfinished(target.name, {check})
        raise
    except Exception as exc:
        logger.error("Internal gateway access error (%s)", type(exc).__name__)
    finally:
        run.finish_checks(target.name, {check})
        run.emit("scenario_finished", target.name, check)


async def _deferred_policy(run, target):
    from .gateway_policy import execute

    check = "gateway_policy"
    observations = run.observations[target.name]
    reason = run.stop_reason(target.name)
    if (reason and reason != states.STOP_REQUEST_BUDGET or observations.get("client_error")):
        run.mark_unfinished(target.name, {check})
        return
    restart = observations["restart"]
    if run.config.restart_target == target.name and (not restart or restart["status"] != states.RESTART_READY):
        run.finish_checks(target.name, {check})
        return
    run.emit("scenario_started", target.name, check)
    try:
        async with _deferred_identity_client(run, target) as client:
            await execute(run, target, client)
    except asyncio.CancelledError:
        run.mark_unfinished(target.name, {check})
        raise
    except Exception as exc:
        logger.error("Internal gateway policy error (%s)", type(exc).__name__)
        observations.setdefault(check, {}).update(
            execution_error="Gateway policy could not complete.")
    finally:
        run.finish_checks(target.name, {check})
        run.emit("scenario_finished", target.name, check)


async def _deferred_attribution(run, target, *, deferred=True):
    from .gateway_attribution import CHECK, _state, execute

    observations = run.observations[target.name]
    reason = run.stop_reason(target.name)
    if reason and reason != states.STOP_REQUEST_BUDGET or observations.get("client_error"):
        run.mark_unfinished(target.name, {CHECK})
        return
    restart = observations["restart"]
    if run.config.restart_target == target.name and (not restart or restart["status"] != states.RESTART_READY):
        observations[CHECK] = _state(states.GATEWAY_ATTRIBUTION_UNVERIFIED, "Gateway attribution did not run because restart readiness was not established.")
        restart_reason = run.restart_reasons.get(target.name)
        run.gateway_attribution_reasons[target.name] = rc.lead(
            rc.reason("restart_not_ready"), [restart_reason] if restart_reason is not None else [])
        run.finish_checks(target.name, {CHECK})
        return
    run.emit("scenario_started", target.name, CHECK)
    try:
        async with _deferred_identity_client(run, target) as client:
            await execute(run, target, client, deferred=deferred)
    except asyncio.CancelledError:
        run.mark_unfinished(target.name, {CHECK})
        raise
    except Exception as exc:
        # Identity transport failures must not replace completed shared checks.
        logger.error("Internal gateway attribution error (%s)", type(exc).__name__)
        observations[CHECK] = _state(states.GATEWAY_ATTRIBUTION_UNVERIFIED, "Gateway attribution could not complete.")
        run.gateway_attribution_reasons[target.name] = [rc.reason("internal_error")]
    finally:
        run.finish_checks(target.name, {CHECK})
        run.emit("scenario_finished", target.name, CHECK)


def _timing_violations(records, limits, *, unfinished=False):
    failures = []
    for record in records:
        if request_outcome(record) != "ok":
            if unfinished and exceeded_unfinished(record, limits):
                failures.append(record.id)
            continue
        if limits.first_output_ms and record.first_output_ms is not None and record.first_output_ms > limits.first_output_ms:
            failures.append(record.id)
        elif limits.latency_ms and record.elapsed_ms > limits.latency_ms:
            failures.append(record.id)
        elif limits.stream_gap_ms and record.max_stream_gap_ms is not None and record.max_stream_gap_ms > limits.stream_gap_ms:
            failures.append(record.id)
        elif (limits.min_output_tokens_per_second
              and (rate := record.generation_tokens_per_second) is not None
              and rate < limits.min_output_tokens_per_second):
            failures.append(record.id)
    return failures


def _position_names(labels):
    """The fact positions named by near-limit ``size/input/position`` labels, once each, in fixture order."""
    named = {label.rsplit("/", 1)[-1] for label in labels}
    return [position for position in rc.CONTEXT_POSITIONS if position in named]


def _missing_timing(records, limits):
    missing = set()
    for record in records:
        if request_outcome(record) != "ok":
            continue
        if limits.first_output_ms is not None and record.first_output_ms is None:
            missing.add("first_output_ms")
        if (limits.stream_gap_ms is not None and record.stream_gap_applicable
                and (not record.stream or record.max_stream_gap_ms is None or record.answer_reads < 2)):
            missing.add("stream_gap_ms")
        if (limits.min_output_tokens_per_second is not None
                and record.output_tokens != 1 and record.generation_tokens_per_second is None):
            missing.add("generation_tokens_per_second")
        if limits.latency_ms is not None and record.elapsed_ms <= 0:
            missing.add("latency_ms")
    if (limits.min_output_tokens_per_second is not None
            and not any(r.generation_tokens_per_second is not None for r in records)):
        missing.add("generation_tokens_per_second")
    return sorted(missing)


def _window_phase(records: list[RequestRecord]) -> str | None:
    """The one ``rc.ANSWER_WINDOWS`` window of ``records``; None when they span several.

    A scenario without a window, or no records at all, is a labelling gap (``rc._violation``): no phase.
    """
    phases = set()
    for record in records:
        if record.scenario not in rc.ANSWER_WINDOWS:
            rc._violation(f"Scenario {record.scenario!r} has no answer window")
            return None
        phases.add(rc.ANSWER_WINDOWS[record.scenario])
    if not phases:
        rc._violation("A window phase was asked for a reason with no records behind it")
        return None
    return phases.pop() if len(phases) == 1 else None


def _answer_failures(records: list[RequestRecord], warm: list[RequestRecord]) -> list[dict]:
    failed = Counter(r.fixture_id for r in records if r.score is False)
    scored = Counter(r.fixture_id for r in records if r.score is not None)
    control_failed = Counter(r.fixture_id for r in warm if r.score is False)
    control_scored = Counter(r.fixture_id for r in warm if r.score is not None)
    control_refused = Counter(r.fixture_id for r in warm if r.score is False and miss_kind(r) == "refused")
    # Answers under the check's own condition, so control and condition miss rates can be compared.
    controls = {r.id for r in warm}
    condition_failed = Counter(r.fixture_id for r in records if r.score is False and r.id not in controls)
    condition_scored = Counter(r.fixture_id for r in records if r.score is not None and r.id not in controls)
    return [{"fixture_id": fixture, "failed": failed[fixture], "scored": scored[fixture],
             "control_failed": control_failed[fixture], "control_scored": control_scored[fixture],
             "control_refused": control_refused[fixture],
             "condition_failed": condition_failed[fixture], "condition_scored": condition_scored[fixture]}
            for fixture in sorted(failed)]


def _concurrency_role(run, metrics: dict, records: list, warm: list, all_records: list) -> str:
    """Whether concurrency could explain wrong answers, from overlap evidence; returns the detail lines.

    Each fixture wrong while overlapping is compared with its own runs sent alone (no other same-target request
    in flight from dispatch to completion): ``suspected`` when one was right alone, ``untested`` when none ran
    alone, ``excluded`` when every one was also wrong alone or no wrong answer overlapped. The role is the most concurrency-implicating one.
    """
    scored = [r for r in records + warm if r.score is not None]
    flags = overlap_flags(scored, all_records, scheduling_delay_windows(run))
    overlapped = sorted({r.fixture_id for r in records if r.score is False and flags[id(r)]})
    if not overlapped:
        metrics["concurrency_role"] = "excluded"
        return ""
    alone, solo = defaultdict(list), solo_flags(scored, all_records)
    for r in scored:
        if solo[id(r)]:
            alone[r.fixture_id].append(r.score)
    right = [f for f in overlapped if any(alone[f])]
    untested = [f for f in overlapped if not alone[f]]
    wrong_alone = [f for f in overlapped if alone[f] and not any(alone[f])]
    metrics["concurrency_role"] = "suspected" if right else "untested" if untested else "excluded"
    lines = []
    if right:
        lines.append(f"Right when sent alone but wrong while requests overlapped: {', '.join(right)}.")
    if untested:
        lines.append(f"Wrong while requests overlapped and never sent alone: {', '.join(untested)}; "
                     "concurrent load may contribute to the misses.")
    if wrong_alone:
        lines.append("Wrong while requests overlapped and also wrong when sent alone, so concurrency is not the cause: "
                     f"{', '.join(wrong_alone)}.")
    return "\n".join(lines)


def _pack_results(run: _Run, target: Target) -> dict:
    quiet = [record for record in run.records
             if record.target == target.name and record.scenario == "pack_control"]
    cases = []
    for spec in run.pack_specs:
        case_id = spec.workload["case_id"]
        records = [record for record in quiet if record.fixture_id == spec.fixture_id]
        valid = [record for record in records if request_outcome(record) == "ok"]
        scored = [record for record in valid if record.score is not None]
        failed = any(request_outcome(record) in states.REQUEST_OUTCOME_ERRORS
                     or request_outcome(record) == "ok" and record.score is False for record in records)
        status = "fail" if failed else "pass" if scored else "inconclusive"
        preparation_reason = preparation_failure_reason(records)
        if preparation_reason and status == "pass":
            status = "inconclusive"
        cases.append({"case_id": case_id, "quiet": {
            "planned": 1, "offered": len(records), "started": len(records),
            "valid": len(valid), "scored": len(scored),
            "correct": sum(record.score is True for record in scored), "status": status,
            **({"reason": preparation_reason} if preparation_reason and not failed else {}),
        }})
    limits = _check_config(run.config, "correctness").limits
    target_records = [r for r in run.records if r.target == target.name]
    delays = scheduling_delay_windows(run)
    concurrency = run.config.effective_check("correctness")["concurrency"]
    for case, spec in zip(cases, run.pack_specs, strict=True):
        loaded = [r for r in run.records if r.target == target.name and r.fixture_id == spec.fixture_id
                  and (r.scenario == "pack_loaded" or bool(r.load_point))]
        stats = _stats(loaded)
        accuracy = stats["correct"] / stats["scored"] if stats["scored"] else None
        failed = _cannot_meet_correctness(stats, limits.min_correctness)
        observed = bool(loaded) and all(request_outcome(r) == "ok" and r.score is not None for r in loaded)
        evidenced = max_evidenced_overlap((r for r in loaded if r.score is not None), target_records, delays)
        concurrent = concurrency == 1 or evidenced >= 2
        case["loaded"] = {**stats, "accuracy": accuracy, "evidenced_overlap": evidenced, "evidenced_overlap_capped_at": 2,
                          "configured_concurrency": concurrency,
                          "concurrency_reason": None if concurrent else NEEDS_STREAM
                              if not any(r.stream for r in loaded) else "No streamed responses overlapped outside client scheduling delays.",
                          "status": "fail" if failed else "pass" if observed and concurrent else "inconclusive"}
        preparation_reason = preparation_failure_reason(loaded)
        if preparation_reason and case["loaded"]["status"] == "pass":
            case["loaded"].update(status="inconclusive", reason=preparation_reason)
    coverage = bool(cases) and all(case["quiet"]["scored"] >= 1 for case in cases)
    all_scored = all(spec.scorer != "none" for spec in run.pack_specs)
    control_status = ("fail" if any(case["quiet"]["status"] == "fail" for case in cases)
                      else "pass" if coverage and all_scored
                          and all(case["quiet"]["status"] == "pass" for case in cases) else "inconclusive")
    preview = pack_preview(run.config)
    loaded_status = ("fail" if any(case["loaded"]["status"] == "fail" for case in cases)
                     else "pass" if cases and all(case["loaded"]["status"] == "pass" for case in cases)
                     else "inconclusive")
    pack = {"control_status": control_status, "loaded_status": loaded_status, "coverage_complete": coverage,
            "all_cases_scored": all_scored, "cases": cases,
            "workload_note": CACHE_NOTE,
            "unique_effective_requests": preview["unique_effective_requests"],
            "repeated_requests_per_target": preview["repeated_requests_per_target"]}
    describe_pack_passes(pack, target_records, use_load="load" in run.config.checks, concurrency=concurrency)
    return pack


def _checks(run: _Run, target: Target) -> list[CheckResult]:
    config = run.config
    all_records = [r for r in run.records if r.target == target.name]
    ordinary = [r for r in all_records if r.identity is None and (r.scenario not in {"client_cancel", "client_deadline", "backend_cancel"}
                or _serving_failure(r, r.scenario))]
    observations = run.observations[target.name]
    result = []
    warm = [r for r in ordinary if r.scenario == "warm"]
    for check_id in CORE_CHECKS:
        title = CHECK_NAMES[check_id]
        if check_id == "scale_down":
            if check_id in run.config.checks:
                from .scale_down import result as scale_down_result
                result.append(scale_down_result(run, target))
            continue
        if check_id == "load":
            from giraffe.load_test import result as load_result
            item = load_result(run, target) if check_id in run.config.checks else CheckResult(
                id=check_id, title=title, target=target.name, required=False, status="skipped", summary="Not selected.",
                reasons=[rc.reason("not_selected")])
            if item.status == "pass" and (measured := load_pass(item.metrics, run.config.load_test.pass_criteria)):
                item.summary = measured
            result.append(item)
            continue
        config = _check_config(run.config, check_id)
        limits = config.limits
        optional = check_id == "gpu"
        records = [r for r in ordinary if check_id in r.check_ids]
        if check_id == "correctness" and run.pack_specs:
            records = [r for r in all_records if r.scenario in {"pack_control", "pack_loaded"}
                       or bool(r.load_point)]
            limits = limits.model_copy(update={"min_samples": 1})
        if check_id == "cancellation":
            records = [r for r in all_records if check_id in r.check_ids]
        if check_id in {"first_output", "generation"}:
            # Only ordinary serial requests: loaded traffic belongs to its own checks.
            records = [r for r in records if r.scenario in {"warm", "generation"}]
        if check_id == "generation":
            records = [r for r in records if r.scenario == "generation"]
        metrics = _stats(records, separate_rate_limits=check_id == "serving")
        # ``why``: the verdict reasons, written with every status (``reasons`` names other lists here).
        status, summary, why = "pass", "Observed requests met configured checks.", []
        mechanism_why = []  # cancellation/recovery: the mechanism's reasons when wrong answers replace them
        caveat = detail = None
        timing_records = records
        if check_id == "recovery":
            timing_records = [r for r in records if r.scenario in {"recovery_baseline", "recovery"}]
        quality = run_quality(run, timing_records, target.name, configured_metrics(limits, check_id))
        saturated = quality["status"] == "client_delayed"
        if check_id in {"first_output", "generation", "recovery"}:
            metrics["timing_quality"] = quality
        if check_id not in config.checks:
            status, summary, why = "skipped", "Not selected for this run.", [rc.reason("not_selected")]
        elif observations["restart"] and observations["restart"]["status"] == states.RESTART_BLOCKED:
            # No reason sentence: _restart was interrupted before any branch, so readiness is unavailable.
            unavailable = "reason" not in observations["restart"]
            # The stop monitor cancels _restart for this target's endpoint abort or a stop other than the request
            # budget (_Run.monitor); a latched cause is never replaced except the soft budget.
            interrupted = (run.endpoint_abort_reasons.get(target.name) if run.endpoint_health[target.name]["abort_reason"]
                           else run.stop_cause_reason(target.name) if run.reason and run.reason != states.STOP_REQUEST_BUDGET
                           else rc.reason("restart_not_ready"))
            status, summary, why = "blocked", observations["restart"].get("reason", "Restart readiness unavailable"), rc.lead(
                interrupted if unavailable else run.restart_reasons.get(target.name), [])
        elif observations.get("client_error"):
            status, summary, why = "blocked", observations["client_error"], rc.lead(
                run.client_error_reasons.get(target.name), [])
        elif check_id == "gpu":
            from .telemetry import assess_gpu
            metrics, status, summary, why = assess_gpu(observations["metrics"], config.metrics_max_age_seconds,
                gpu_count=target.deployment.hardware.get("gpu_count"),
                gpu_max_temperature_c=limits.gpu_max_temperature_c)
            window = observations.get("gpu_observation_window")
            metrics["observation_window"] = window
            if window and not window["complete"] and status != "fail":
                status, summary = "inconclusive", ("GPU end scrape did not return fresh device samples; the observation window is incomplete."
                    if window.get("end_scrape_fresh") is False else "GPU observation window shorter than exporter refresh.")
                why = [rc.reason("gpu_observation_window_incomplete", end_scrape_fresh=False,
                                 window_seconds=float(window["elapsed_seconds"]))
                       if window.get("end_scrape_fresh") is False else
                       rc.reason("gpu_observation_window_incomplete", window_seconds=float(window["elapsed_seconds"]))]
        elif not records and check_id == "context" and observations.get("context_calibration", {}).get("status") == "unavailable":
            # The last preparation's code (local_tokenizer / _context_fixtures), when a positive branch set it;
            # tokenizer_unavailable is local_tokenizer's seed, written before any outcome is known, so it is omitted.
            code = (observations["context_calibration"].get("preparations") or [{}])[-1].get("reason_code")
            status, summary, why = ("inconclusive", "Context preparation unavailable: " + observations["context_calibration"]["reason"],
                                    [rc.reason("context_preparation_unavailable", calibration_code=code)
                                     if code and code != "tokenizer_unavailable"
                                     else rc.reason("context_preparation_unavailable")])
            metrics.update(calibration=observations["context_calibration"], declared_context_limit=config.context_limit,
                           near_limit_coverage=False, observed_max_input_tokens=None)
        elif not records:
            status, summary, why = ("inconclusive", "No applicable requests completed within the run budget.",
                                    [rc.reason("no_applicable_requests_completed")])
            if check_id in run.unfinished[target.name]:
                metrics["reason_code"] = "unfinished"
                why = [rc.reason("unfinished")]
        elif check_id == "access":
            denied = [r for r in records if r.http_status in {401, 403}]
            disconnected = [r for r in records if r.http_status is None and request_outcome(r) == "failed"
                            and any(name in (r.exception_class or "") for name in
                                    ("ConnectError", "ConnectTimeout", "SSLError", "ConnectionError",
                                     "ProxyError", "UnsupportedProtocol"))]
            if denied or disconnected:
                status = "blocked" if not any(request_outcome(r) == "ok" for r in records) else "fail"
                summary = "Authentication or transport continuity failed on the configured route."
                why = [rc.reason("auth_or_transport_failed", denied=len(denied), disconnected=len(disconnected),
                                 failed=[name for name, seen in (("auth_denied", denied), ("transport_failed", disconnected))
                                         if seen])]
            elif not any(request_outcome(r) == "ok" for r in records):
                status, summary, why = ("inconclusive", "No valid access response; timeout or inference failure observed.",
                                        [rc.reason("no_valid_access_response")])
            else:
                summary = "Configured route accepted requests; TLS trust is enforced for HTTPS."
            metrics["tls"] = "verified by transport" if target.url.startswith("https:") else "not applicable (HTTP)"
            metrics["tls_expiry"] = "certificate dates not separately inspected"
        elif check_id == "serving":
            if metrics["error_rate"] is not None and metrics["error_rate"] > limits.max_error_rate:
                status, summary = "fail", "Invalid completions, errors or timeouts exceeded the configured allowance."
                why = [rc.reason("error_rate_exceeded", error_rate=metrics["error_rate"],
                                 max_error_rate=limits.max_error_rate, rate_limited=metrics["rate_limited"])]
                if metrics["rate_limited"]:
                    summary += f" {metrics['rate_limited']} requests were also rate limited (HTTP 429)."
            elif metrics["rate_limited"]:
                status, summary = "inconclusive", f"{metrics['rate_limited']} requests were rate limited (HTTP 429)."
                metrics["reason_code"] = "rate_limited"
                why = [rc.reason("rate_limited", rate_limited=metrics["rate_limited"])]
            elif metrics["reasoning_budget_exhausted"]:
                status, summary, why = ("inconclusive", "Reasoning exhausted the output budget before an answer.",
                                        [rc.reason("reasoning_budget_exhausted", count=metrics["reasoning_budget_exhausted"])])
            elif (not metrics["evaluated"] and not metrics["not_dispatched"]
                  and check_id not in run.unfinished[target.name]):
                # Preparation failures and unfinished runs keep their own later reasons.
                status, summary, why = ("inconclusive",
                                        "No request reached an evaluated outcome; every request was stopped or not sent.",
                                        [rc.reason("no_evaluated_requests")])
            else:
                summary = serving_pass(metrics, limits, config.stream, list(dict.fromkeys(r.scenario for r in records)))
        elif check_id in {"first_output", "generation"}:
            metrics["initial"] = _stats([r for r in ordinary if r.scenario in {"initial", states.SETUP_PROBE_READINESS}])
            thresholds = (limits.first_output_ms is not None if check_id == "first_output" else
                          any(v is not None for v in (limits.latency_ms, limits.stream_gap_ms,
                                                      limits.min_output_tokens_per_second)))
            violations = _timing_violations(records, limits.model_copy(update={"first_output_ms": None}), unfinished=True)
            if check_id == "first_output":
                violations = [r.id for r in records if limits.first_output_ms and (
                    r.first_output_ms is not None and r.first_output_ms > limits.first_output_ms
                    or "first_output_ms" in exceeded_unfinished(r, limits))]
            assessed_limits = limits.model_copy(update={"latency_ms": None, "stream_gap_ms": None,
                "min_output_tokens_per_second": None}) if check_id == "first_output" else limits.model_copy(update={"first_output_ms": None})
            qualified = qualified_violations(records, assessed_limits, quality, unfinished=True)
            if check_id == "first_output" and limits.first_output_ms is not None:
                # Completed answers are a p95 cohort; unfinished requests can
                # independently establish a lower-bound timing failure.
                unfinished_ids = {r.id for r in records if request_outcome(r) != "ok"
                                  and "first_output_ms" in exceeded_unfinished(r, limits)}
                p95 = metrics["first_output_p95_ms"]
                if p95 is not None and p95 <= limits.first_output_ms:
                    violations = [identifier for identifier in violations if identifier in unfinished_ids]
                # Keep the sample count and raw observations intact. A zero
                # latency for every affected answer gives the cohort's most
                # favorable possible p95, so only a failure of that bound can
                # be attributed to the endpoint.
                affected = set(quality["affected_metrics"].get("first_output_ms", []))
                best_case_p95 = percentile([0 if r.id in affected else r.first_output_ms
                    for r in records if request_outcome(r) == "ok" and r.first_output_ms is not None], .95)
                if best_case_p95 is None or best_case_p95 <= limits.first_output_ms:
                    qualified = [identifier for identifier in qualified if identifier in unfinished_ids]
            gap_samples = sum(request_outcome(r) == "ok" and r.measured_stream_gap for r in records)
            metrics["measured_gap_samples"] = gap_samples
            if qualified:
                status, summary = "fail", "Observed request timing exceeded a configured limit without overlapping client scheduling delay."
                metrics["violations"] = qualified
                why = [rc.reason("timing_limit_exceeded", violations=len(qualified), qualified=True)]
            elif violations and saturated:
                status, summary = "inconclusive", "Client scheduling delay prevents attributing observed timing violations to the endpoint."
                metrics["reason_code"] = "client_delayed"
                metrics["unattributed_timing_violations"] = violations
                why = [rc.reason("client_delayed", violations=len(violations))]
            elif violations:
                status, summary = "fail", "Observed request timing exceeded a configured limit."
                metrics["violations"] = violations
                why = [rc.reason("timing_limit_exceeded", violations=len(violations), qualified=False)]
            elif not thresholds:
                status, summary, why = "inconclusive", timing_pass(check_id, metrics, limits), [rc.reason("missing_acceptance_limit")]
                metrics["reason_code"] = "missing_acceptance_limit"
            elif saturated or metrics["completed"] < limits.min_samples:
                status, summary = "inconclusive", "Timing has too few successful samples or overlapping client scheduling delay."
                metrics["reason_code"] = "client_delayed" if saturated else "insufficient_timing_samples"
                why = [rc.reason("client_delayed") if saturated else
                       rc.reason("too_few_samples", completed=metrics["completed"], required=limits.min_samples)]
            elif metrics["reasoning_budget_exhausted"]:
                status, summary, why = ("inconclusive", "Reasoning exhausted the output budget before an answer.",
                                        [rc.reason("reasoning_budget_exhausted", count=metrics["reasoning_budget_exhausted"])])
            elif check_id == "first_output" and any(request_outcome(r) == "ok" and r.first_output_ms is None for r in records):
                status, summary, why = ("inconclusive", "Useful first-output timing unavailable for some responses.",
                                        [rc.reason("missing_timing")])
            elif check_id == "generation" and _missing_timing(records, limits.model_copy(update={"first_output_ms": None})):
                metrics["missing_timing_metrics"] = _missing_timing(records, limits.model_copy(update={"first_output_ms": None}))
                status, summary = "inconclusive", "Configured generation limits cannot be checked with available stream or token measurements."
                why = [rc.reason("missing_timing", missing_metrics=metrics["missing_timing_metrics"])]
                # Name the reasoning accounting limit only when usage arrived without
                # a breakdown for every unpaced answer; missing usage or other gaps
                # keep the stream/usage evidence remedy.
                unpaced = [r for r in records if request_outcome(r) == "ok" and r.stream
                           and r.generation_tokens_per_second is None]
                if ("generation_tokens_per_second" in metrics["missing_timing_metrics"] and unpaced
                        and all(r.output_tokens is None and r.completion_tokens is not None
                                and not r.reasoning_tokens
                                and (r.reasoning.strip() or r.reasoning_stripped) for r in unpaced)):
                    metrics["reason_code"] = "unseparated_reasoning_tokens"
                    summary = ("Reasoning output has no usable reasoning-token usage breakdown; "
                               "answer generation pace cannot be measured.")
                    # Same status, new sentence: the reason follows the sentence.
                    why = [rc.reason("unseparated_reasoning_tokens", missing_metrics=metrics["missing_timing_metrics"])]
            elif (check_id == "generation" and limits.min_output_tokens_per_second is not None
                  and metrics["generation_rate_samples"] < limits.min_samples):
                status, summary, why = "inconclusive", "Too few measurable streamed answers to assess generation pace.", [
                    rc.reason("too_few_streamed_samples", measure="generation_rate",
                              samples=metrics["generation_rate_samples"], min_samples=limits.min_samples)]
            elif check_id == "generation" and limits.stream_gap_ms is not None and gap_samples < limits.min_samples:
                status, summary, why = "inconclusive", "Too few answers streamed over separate network reads to assess pauses.", [
                    rc.reason("too_few_streamed_samples", measure="stream_gaps", samples=gap_samples,
                              min_samples=limits.min_samples)]
            if status == "pass":
                summary = timing_pass(check_id, metrics, limits)
        elif check_id in {"context", "correctness", "json"}:
            accuracy = metrics["correct"] / metrics["scored"] if metrics["scored"] else None
            metrics["accuracy"] = accuracy
            metrics["fixtures"] = sorted({r.fixture_id for r in records})
            if check_id == "context":
                observed_max = max((r.input_tokens for r in records if r.input_tokens is not None), default=None)
                metrics.update({"declared_context_limit": config.context_limit, "observed_max_input_tokens": observed_max,
                                "near_limit_coverage": observed_max is not None and observed_max >= config.context_limit * .8,
                                "calibration": observations.get("context_calibration")})
                coverage = {}
                for record in records:
                    if record.scenario == "context" and "position_coverage" in record.workload:
                        size = record.fixture_id.split(".")[1]
                        coverage[size] = record.workload["position_coverage"]
                metrics["position_coverage"] = coverage
                metrics["reduced_position_coverage"] = any(row["reduced"] for row in coverage.values())
                rejected = [r for r in records if _context_rejection(r)]
                disproving = sorted(tokens for r in rejected if (tokens := (
                    r.input_tokens if r.input_tokens is not None else
                    r.workload.get("calibrated_input_tokens") if r.workload.get("token_count_scope") not in {"message_content", "builtin_reference"} else None)) is not None
                    and tokens <= config.context_limit * (.85 if r.input_tokens is not None else .70))
                metrics["context_rejections"] = {"rejected": len(rejected), "calibrated_rejected_input_tokens": disproving}
                # Require every position at each observed near-limit size; probes cannot supply recall evidence.
                recall = [r for r in records if r.scenario in {"context", "context_calibration"}
                          and r.fixture_id.startswith("context.") and len(r.fixture_id.split(".")) >= 3]
                near_sizes = {(r.fixture_id.split(".")[1], r.workload.get("context_group", r.input_chars)) for r in recall
                              if r.input_tokens is not None and r.input_tokens >= config.context_limit * .8}
                near_positions, near_missed, near_unverified = {}, [], []
                for size, chars in sorted(near_sizes):
                    items = [r for r in recall if (r.fixture_id.split(".")[1], r.workload.get("context_group", r.input_chars)) == (size, chars)]
                    required = {position for r in items for position in
                                r.workload.get("position_coverage", {}).get("positions", ["beginning", "middle", "end"])}
                    positions = {}
                    for position in sorted(required):
                        samples = [r for r in items if r.fixture_id.split(".")[2] == position]
                        row = {"attempted": len(samples), "scored": sum(r.score is not None for r in samples),
                               "correct": sum(r.score is True for r in samples)}
                        positions[position] = row
                        input_label = f"{chars} chars" if isinstance(chars, int) else chars
                        label = f"{size}/{input_label}/{position}"
                        if row["scored"] > row["correct"]:
                            near_missed.append(label)
                        if (not samples or row["scored"] < len(samples) or any(
                                r.input_tokens is None or r.input_tokens < config.context_limit * .8 for r in samples)):
                            near_unverified.append(label)
                    near_positions[f"{size}:{chars}"] = positions
                metrics["near_limit_positions"] = near_positions
                metrics["near_limit_coverage"] = bool(near_sizes)
            if check_id in {"correctness", "json"} and not run.pack_specs:
                metrics["configured_concurrency"] = config.concurrency
                delays = scheduling_delay_windows(run)
                metrics["evidenced_overlap"] = max_evidenced_overlap((r for r in records if r.score is not None), all_records, delays)
                metrics["evidenced_overlap_capped_at"] = 2
            if check_id == "context" and not records and observations.get("context_calibration", {}).get("status") == "unavailable":
                # Unreachable (the ladder head takes every record-less check): not coded (enum A-x R#21).
                status, summary = ("inconclusive", "Context preparation unavailable: " + observations["context_calibration"]["reason"])
            elif check_id == "context" and any(_serving_failure(r, r.scenario) for r in records):
                status, summary, why = ("fail", "Context prompts encountered HTTP or protocol failures.",
                                        [rc.reason("requests_failed", phase="context")])
            elif check_id == "context" and disproving:
                status, summary = "fail", (f"Server rejected a prompt sized at {disproving[0]} tokens, below the safety margin "
                                           f"for declared context_limit {config.context_limit} (70% estimated, 85% server-reported).")
                why = [rc.reason("context_rejected_below_limit", rejected_tokens=disproving[0], context_limit=config.context_limit)]
            elif _cannot_meet_correctness(metrics, limits.min_correctness):
                metrics["answer_misses"] = misses(records)
                status, summary = "fail", (correctness_sentence(metrics["correct"], metrics["scored"], limits.min_correctness)
                                           + "; " + misses_text(metrics["answer_misses"]) + ".")
                why = [rc.reason("correctness_below_limit", correct=metrics["correct"], scored=metrics["scored"],
                                 min_correctness=limits.min_correctness)]
                detail = ""
                if check_id in {"correctness", "json"} and not run.pack_specs:
                    detail = _concurrency_role(run, metrics, records, warm, all_records)
            elif (check_id in {"correctness", "json"} and not run.pack_specs and config.concurrency > 1
                  and metrics["evidenced_overlap"] < 2 and run.config.parallelism_requested(check_id)
                  and metrics["scored"] == metrics["completed"] == metrics["attempted"] and metrics["scored"]):
                metrics["reason_code"] = "missing_concurrent_answers"
                status, summary = "inconclusive", ("Known-answer checks were not exercised concurrently: no scored answer's streamed response "
                    "overlapped another outside recorded client scheduling delays" + (f"; {NEEDS_STREAM}." if not config.stream else
                                                             " (client overlap alone does not show server concurrency)."))
                summary += " Server concurrency is unverified."
                why = [rc.reason("missing_concurrent_answers", stream=config.stream, configured_concurrency=config.concurrency,
                                 evidenced_overlap=metrics["evidenced_overlap"])]
            elif check_id == "context" and near_missed:
                status, summary, why = ("fail", f"Near-limit recall missed the fact at position(s): {', '.join(near_missed)}.",
                                        [rc.reason("near_limit_recall_missed", positions=_position_names(near_missed))])
            elif check_id == "context" and rejected:
                status, summary = "inconclusive", ("server rejected a context prompt without calibrated size evidence below the safety margin "
                                                   "(70% estimated, 85% server-reported); the declared context_limit remains unverified.")
                why = [rc.reason("context_rejection_unverified", rejected=len(rejected))]
            elif check_id == "correctness" and run.pack_specs and any(spec.scorer == "none" for spec in run.pack_specs):
                metrics["reason_code"] = "scoring_disabled"
                status, summary, why = ("inconclusive", "Some request-pack cases have scoring disabled; answer correctness cannot be established.",
                                        [rc.reason("scoring_disabled")])
            elif metrics["completed"] != metrics["attempted"] or metrics["scored"] < metrics["completed"] or not metrics["scored"]:
                status, summary, why = "inconclusive", "Some fixtures have no complete, locally scored answer.", [
                    rc.reason("missing_judgments", scored=metrics["scored"], attempted=metrics["attempted"],
                              completed=metrics["completed"])]
                if metrics["cancelled"]:
                    metrics["reason_code"] = "cancelled"
                    why = [rc.reason("cancelled", cancelled=metrics["cancelled"])]
            elif (check_id == "context" and not metrics["near_limit_coverage"]
                  and config.context_limit - config.max_output_tokens < math.ceil(config.context_limit * .8)):
                metrics["reason_code"] = "context_output_reservation"
                status, summary = "inconclusive", (
                    f"The configured output allowance ({config.max_output_tokens} tokens) leaves "
                    f"{max(0, config.context_limit - config.max_output_tokens)} input tokens, "
                    f"below the {math.ceil(config.context_limit * .8)} tokens required for 80% context coverage.")
                why = [rc.reason("context_output_reservation", max_output_tokens=config.max_output_tokens,
                                 available_input_tokens=max(0, config.context_limit - config.max_output_tokens),
                                 required_input_tokens=math.ceil(config.context_limit * .8))]
            elif check_id == "context" and metrics["reduced_position_coverage"]:
                status, summary, why = ("inconclusive", "reduced fact-position coverage (context_limit too small)",
                                        [rc.reason("reduced_position_coverage")])
            elif check_id == "context" and not metrics["near_limit_coverage"]:
                status, summary, why = ("inconclusive", "Recall fixtures passed at observed lengths; near-limit token context was not verified.",
                                        [rc.reason("near_limit_unverified", context_limit=config.context_limit,
                                                   observed_max_input_tokens=metrics["observed_max_input_tokens"])
                                         if metrics["observed_max_input_tokens"] is not None else
                                         rc.reason("near_limit_unverified", context_limit=config.context_limit)])
            elif check_id == "context" and near_unverified:
                status, summary, why = ("inconclusive", f"Near-limit recall was not verified at position(s): {', '.join(near_unverified)}.",
                                        [rc.reason("near_limit_unverified", positions=_position_names(near_unverified), context_limit=config.context_limit,
                                                   observed_max_input_tokens=metrics["observed_max_input_tokens"])
                                         if metrics["observed_max_input_tokens"] is not None else
                                         rc.reason("near_limit_unverified", positions=_position_names(near_unverified),
                                                   context_limit=config.context_limit)])
            else:
                summary = correctness_sentence(metrics["correct"], metrics["scored"], limits.min_correctness,
                                               "recall answers" if check_id == "context" else "answers") + "."
                if check_id in {"correctness", "json"} and config.concurrency > 1 and metrics.get("evidenced_overlap", 0) >= 2:
                    summary += " Answers were checked while requests overlapped."
            if (check_id in {"correctness", "json"} and not run.pack_specs and config.concurrency > 1
                    and metrics["evidenced_overlap"] < 2 and not run.config.parallelism_requested(check_id)
                    and metrics["scored"] == metrics["completed"] == metrics["attempted"]
                    and metrics["scored"] and status in {"pass", "fail"}):
                metrics["concurrency_evidence"] = "not observed — server concurrency is unverified"
                caveat = concurrency_caveat(metrics, config.stream, remedy_engine(run, target))
        elif check_id == "cancellation":
            import re as _re
            cancelled = [r for r in all_records if r.scenario == "client_cancel"]
            deadlines = [r for r in all_records if r.scenario == "client_deadline"]
            probes = [r for r in records if r.scenario == "cancellation_probe"]
            baseline = next((r for r in records if r.scenario == "cancellation_baseline"), None)
            # Reasoning spent the whole output budget: the cap held, but there is no answer to judge.
            budget = {r.id for r in records if reasoning_budget(r)}
            # Raw transport statuses verify the designed disconnect/timer self-tests.
            metrics.update({"intentional_cancellations": len(cancelled),
                            "client_disconnect_observed": sum(r.status == "cancelled" for r in cancelled),
                            "backend_cancellation": observations.get("backend_cancellation", {"status": "unverified", "summary": "Backend verification was not enabled."}), "probes": _stats(probes),
                            "reasoning_budget_request_ids": sorted(budget),
                            "client_deadline_self_test": {
                                "deadline_ms": observations.get("deadline_probe_ms"), "requests": _stats(deadlines),
                                "timed_out": bool(deadlines) and all(r.status == "timeout" for r in deadlines),
                                "scope": "Exercises Giraffe's own client timer; nothing deadline-related reaches the server, so it is not endpoint evidence."}})
            cap_usage = {r.id: r.completion_tokens if r.completion_tokens is not None else r.output_tokens for r in records}
            caps = [r for r in records if r.fixture_id.startswith("limits.output_cap")]
            # Without usage, each streamed answer chunk and each fixture number is at least one token.
            cap_bound = {r.id: max(r.answer_chunks or 0, len(_re.findall(r"\d+", r.output or ""))) for r in caps}
            bad_caps = [r.id for r in caps if r.requested_max_tokens and (
                cap_bound[r.id] > r.requested_max_tokens if cap_usage[r.id] is None else
                cap_usage[r.id] > r.requested_max_tokens or (r.finish_reason == "length"
                                                              and cap_usage[r.id] != r.requested_max_tokens))]
            unverified_caps = [r.id for r in caps if cap_usage[r.id] is None and r.id not in bad_caps
                               and (r.finish_reason != "length" or not cap_bound[r.id])]
            controls = [r for r in records if r.fixture_id.startswith("limits.stop_control")]
            stops = [r for r in records if r.fixture_id.startswith("limits.stop.")]
            reached = any(request_outcome(r) == "ok" and r.output.strip() == "blue [END] green" for r in controls)
            stop_failed = any("[END]" in r.output or (reached and "green" in r.output) for r in stops if r.id not in budget)
            stop_observed = reached and bool(stops) and all(
                request_outcome(r) == "ok" and r.output.strip() == "blue" and r.finish_reason == "stop" for r in stops)
            metrics["stop_enforcement"] = {"control_reached_stop": reached,
                "status": "fail" if stop_failed else "pass" if stop_observed else "inconclusive"}
            metrics["output_cap_finish_reasons"] = [r.finish_reason for r in caps]
            metrics["output_cap_token_evidence"] = [{"id": r.id, "usage": cap_usage[r.id], "lower_bound": cap_bound[r.id],
                                                     "requested_max_tokens": r.requested_max_tokens} for r in caps]
            failed_limits = [r.id for r in records if r.scenario == "limits"
                             and request_outcome(r) in states.REQUEST_OUTCOME_ERRORS]
            # Follow-up delay against a same-fixture baseline exposes leaked generation on shared slots.
            first_probe = next((r for r in probes if baseline and r.fixture_id == baseline.fixture_id), None)
            before = baseline.first_output_ms if baseline and request_outcome(baseline) == "ok" else None
            after = first_probe.first_output_ms if first_probe and request_outcome(first_probe) == "ok" else None
            threshold = max(3 * before, before + 1000) if before is not None else None
            delayed = threshold is not None and after is not None and after > threshold
            metrics["followup_delay"] = {"baseline_first_output_ms": before, "followup_first_output_ms": after,
                                         "threshold_ms": threshold, "delayed": delayed}
            # Judge the cancellation mechanism without the answers; wrong answers are attributed separately.
            answers_wrong = any(r.score is False for r in records if r.scenario != "client_deadline" and r.id not in budget)
            probe_errors = any(request_outcome(r) in states.REQUEST_OUTCOME_ERRORS for r in probes)
            cause = None  # The mechanism's own result, as a code its next step is chosen from.
            if bad_caps or failed_limits or stop_failed or probe_errors:
                facts = [(code, text) for present, code, text in (
                    (bad_caps, "output_cap", "the server exceeded the requested output cap"),
                    (stop_failed, "stop_ignored", "the server did not stop at the configured stop sequence"),
                    (failed_limits, "limit_requests_failed", "output-limit requests failed"),
                    (probe_errors, "followup_failed", "follow-up requests failed after client cancellation")) if present]
                cause = facts[0][0]
                status, summary = "fail", "Cancellation failed: " + "; ".join(text for _, text in facts) + "."
                why = [rc.mapped_reason(rc.CANCELLATION_FACT_REASONS, code) for code, _ in facts]
                metrics["output_cap_violations"] = bad_caps
                metrics["failed_limit_requests"] = failed_limits
            elif unexercised := [*(["client_disconnect"] if not cancelled or not all(r.status == "cancelled" and any(
                                              value is not None and 0 <= value <= (
                                                  r.client_cancelled_ms if r.client_cancelled_ms is not None else r.elapsed_ms)
                                              for value in (r.first_output_ms, r.first_reasoning_ms))
                                              and r.client_cancelled_at_ns is not None and r.finish_reason is None
                                              and (r.generation_chunks or r.answer_chunks) >= run.config.effective_check("cancellation")["cancel_after_chunks"] for r in cancelled) else []),
                                 *(["followup"] if not probes else [])]:
                status, summary, cause = "inconclusive", "Client disconnect or follow-up inference could not be exercised.", "not_exercised"
                why = [rc.reason("client_disconnect_not_exercised", unexercised=unexercised)]
            elif any(r.id in budget for r in probes) or (baseline and baseline.id in budget):
                status, summary, cause = "inconclusive", "Reasoning exhausted the follow-up output budget before an answer; follow-up inference is unverified.", "reasoning_budget"
                why = [rc.reason("reasoning_budget_exhausted", fixture="followup")]
            elif not stop_observed:
                spent = any(r.id in budget for r in [*stops, *controls])
                status, summary = "inconclusive", ("Reasoning exhausted the stop fixture's output budget before an answer; stop enforcement is unverified."
                                                   if spent else
                                                   "Server stop enforcement lacks a matching full-output control or stop finish reason.")
                cause = "reasoning_budget" if spent else "stop_unverified"
                why = [rc.reason("reasoning_budget_exhausted", fixture="stop") if spent else rc.reason("stop_unverified")]
            elif unverified_caps:
                status, summary, cause = "inconclusive", "Output token usage or a usable token bound is missing; output cap compliance is unverified.", "usage_missing"
                why = [rc.reason("usage_missing", count=len(unverified_caps))]
            elif delayed:
                status, summary, cause = "inconclusive", "follow-up delayed after cancellation; server may still be generating cancelled requests.", "followup_delayed"
                why = [rc.reason("followup_delayed", baseline_ms=before, followup_ms=after, threshold_ms=threshold)]
            elif threshold is None or after is None:
                status, summary, cause = "inconclusive", "Follow-up first output could not be compared with a pre-cancellation baseline.", "no_baseline_compare"
                why = [rc.reason("no_baseline_compare")]
            else:
                summary = cancellation_pass(metrics, "unverified")
            if not config.stream:
                status, summary, cause = "inconclusive", "client cancellation requires streaming", "no_stream"
                why = [rc.reason("no_stream")]
            backend = metrics["backend_cancellation"]
            from giraffe.backend_cancellation import server_stop_result
            server_stop, server_stop_reason = server_stop_result(backend)
            answers = [r for r in records
                       if r.scenario not in {"client_cancel", "client_deadline", "backend_cancel"}
                       and (r.scenario == "cancellation_probe" or r.score is not None)]
            scored = [r for r in answers if r.score is not None]
            answer_status = "fail" if any(r.score is False for r in scored) else (
                "pass" if scored and len(scored) == len(answers) else "inconclusive")
            metrics["cancellation_results"] = {
                "server_stopped": server_stop,
                "answer": {"title": "Cancellation — verify answer", "status": answer_status,
                    "summary": "Completed stop/follow-up answers are scored separately; interrupted partial outputs are not graded.",
                    "correct": sum(r.score is True for r in scored), "scored": len(scored),
                    "attempted": len(answers), "evidence_ids": [r.id for r in answers]},
            }
            if backend["status"] == "fail":
                status, summary, cause = "fail", "Backend cancellation or follow-up inference failed.", "backend_failed"
                why = [rc.reason("backend_failed")]
            elif status == "pass" and backend["status"] in {"inconclusive", "blocked"}:
                status, summary, cause = backend["status"], backend["summary"], "backend_unverified"
                why = rc.lead(run.backend_cancellation_reasons.get(target.name), [])
            elif status == "pass" and backend["status"] == "pass":
                summary = cancellation_pass(metrics, "pass")
                if server_stop["status"] != "pass":
                    status, summary, cause = server_stop["status"], server_stop["summary"], "backend_unverified"
                    why = rc.lead(server_stop_reason, [])
            if status == "pass" and answer_status == "inconclusive":
                status, summary, cause = "inconclusive", "Some completed answer fixtures could not be scored.", "unscored_answers"
                why = [rc.reason("missing_judgments", scored=len(scored), attempted=len(answers))]
            metrics["mechanism_cause"] = cause
            if answers_wrong and status != "fail" and config.stream:
                metrics["mechanism"] = {"status": status, "summary": summary, "cause": cause}
                mechanism_why = why
                # Always replaced by the answer overlay below, which derives the phase.
                status, summary, why = ("fail", "Answers after client cancellation failed their fixtures.",
                                        [rc.reason("correctness_below_limit")])
        elif check_id == "recovery":
            sustained = [r for r in records if r.scenario == "sustained"]
            probes = [r for r in records if r.scenario == "recovery"]
            baseline = [r for r in records if r.scenario == "recovery_baseline"]
            before, after = _stats(baseline), _stats(probes)
            latency_ratio = after["p50_ms"] / before["p50_ms"] if after["p50_ms"] is not None and before["p50_ms"] else None
            first_ratio = after["first_output_p50_ms"] / before["first_output_p50_ms"] if after["first_output_p50_ms"] is not None and before["first_output_p50_ms"] else None
            ratio_failed = limits.recovery_max_ratio is not None and any(
                ratio is not None and ratio > limits.recovery_max_ratio for ratio in (latency_ratio, first_ratio))
            windows = [sustained[i:i+config.concurrency] for i in range(0, len(sustained), config.concurrency)]
            probe_stats = _stats(probes)
            accuracy = metrics["correct"] / metrics["scored"] if metrics["scored"] else None
            # Deadline/stop cancellations are unfinished evidence, not endpoint errors.
            sustained_stats = _stats(sustained)
            sustained_outcomes = sustained_stats["outcome_counts"]
            sustained_error_rate = sustained_outcomes["error_rate"]
            # Light-load failures before any sustained traffic are endpoint failures;
            # timeouts and cancellations there only leave the baseline incomplete.
            baseline_outcomes = before["outcome_counts"]
            baseline_error_rate = ((baseline_outcomes["failed"] + baseline_outcomes["invalid"])
                                   / baseline_outcomes["evaluated"] if baseline_outcomes["evaluated"] else None)
            metrics["violations"] = qualified_violations(probes, limits, quality)
            if ratio_failed and not saturated:
                ratio_violations = [r.id for r in probes if any(
                    value is not None and base is not None and base > 0 and value > base * limits.recovery_max_ratio
                    for value, base in ((r.elapsed_ms, before["p50_ms"]),
                                        (r.first_output_ms, before["first_output_p50_ms"])))]
                metrics["violations"] = list(dict.fromkeys(metrics["violations"] + ratio_violations))
            metrics.update({"sustained": sustained_stats, "recovery": after,
                            "baseline": before, "latency_ratio": latency_ratio, "first_output_ratio": first_ratio,
                            "sustained_budget": observations.get("sustained_budget"), "accuracy": accuracy,
                            "unscored_completions": sum(request_outcome(r) == "ok" and r.score is None
                                                        for r in baseline + probes + sustained),
                            "baseline_non_timeout_error_rate": baseline_error_rate,
                            "sustained_error_rate": sustained_error_rate,
                            "sustained_non_timeout_error_rate": (sustained_outcomes["failed"] + sustained_outcomes["invalid"])
                                / sustained_outcomes["evaluated"] if sustained_outcomes["evaluated"] else None,
                            "sustained_completion": observations.get("sustained_completion"),
                            "rolling_windows": [_stats(window) for window in windows]})
            # Judge recovery itself without the answers; wrong answers are attributed separately.
            answers_wrong = _cannot_meet_correctness(metrics, limits.min_correctness)
            cause = None
            if ((probe_stats["error_rate"] is not None and probe_stats["error_rate"] > limits.max_error_rate)
                    or (sustained_error_rate is not None and sustained_error_rate > limits.max_error_rate)
                    or (baseline_error_rate is not None and baseline_error_rate > limits.max_error_rate)
                    or (metrics["violations"] or (ratio_failed and not saturated))):
                facts = [(code, text) for present, code, text in (
                    (baseline_error_rate is not None and baseline_error_rate > limits.max_error_rate, "baseline_errors",
                     "light-load baseline requests failed before sustained traffic"),
                    (sustained_error_rate is not None and sustained_error_rate > limits.max_error_rate, "sustained_errors",
                     "sustained traffic had more request errors than allowed"),
                    (probe_stats["error_rate"] is not None and probe_stats["error_rate"] > limits.max_error_rate, "probe_errors",
                     "recovery requests after sustained traffic failed"),
                    (bool(metrics["violations"] or (ratio_failed and not saturated)), "probe_timing",
                     "recovery requests after sustained traffic exceeded a timing limit")) if present]
                cause = facts[0][0]
                status, summary = "fail", "Recovery after load failed: " + "; ".join(text for _, text in facts) + "."
                why = [rc.mapped_reason(rc.RECOVERY_FACT_REASONS, code) for code, _ in facts]
            elif metrics["reasoning_budget_exhausted"]:
                status, summary, cause = "inconclusive", "Reasoning exhausted the output budget before an answer; recovery is unverified.", "reasoning_budget"
                # The counted requests (the outcome _stats counts) can be in any of the check's windows.
                phase = _window_phase([r for r in records if request_outcome(r) == "budget_exhausted"])
                why = [rc.reason("reasoning_budget_exhausted", count=metrics["reasoning_budget_exhausted"], phase=phase)
                       if phase else rc.reason("reasoning_budget_exhausted", count=metrics["reasoning_budget_exhausted"])]
            elif metrics["cancelled"]:
                status, summary, cause = "inconclusive", "Sustained or recovery requests were cancelled by the run deadline or a stop; recovery was not fully observed.", "unfinished"
                metrics["reason_code"] = "cancelled"
                phase = _window_phase([r for r in records if request_outcome(r) == "cancelled"])
                why = [rc.reason("cancelled", cancelled=metrics["cancelled"], phase=phase) if phase
                       else rc.reason("cancelled", cancelled=metrics["cancelled"])]
            elif accuracy is None or metrics["unscored_completions"]:
                status, summary, cause = "inconclusive", "Some baseline, sustained or recovery answers lack a local correctness score.", "unscored_answers"
                why = [rc.reason("missing_judgments", scored=metrics["scored"], unscored=metrics["unscored_completions"])]
            elif saturated and any((limits.first_output_ms, limits.latency_ms, limits.stream_gap_ms,
                                        limits.min_output_tokens_per_second, limits.recovery_max_ratio)):
                status, summary, cause = "inconclusive", "Client scheduling delay prevents attributing sustained and recovery timing to the endpoint.", "client_delayed"
                metrics["reason_code"] = "client_delayed"
                # The timing-quality flag covers the baseline and recovery windows together: no phase.
                why = [rc.reason("client_delayed")]
            elif _missing_timing(probes, limits):
                metrics["missing_timing_metrics"] = _missing_timing(probes, limits)
                status, summary, cause = "inconclusive", "Configured recovery limits cannot be checked with available timing or token measurements.", "missing_timing"
                why = [rc.reason("missing_timing", missing_metrics=metrics["missing_timing_metrics"], phase="recovery")]
            elif (not observations.get("sustained_complete") or metrics["sustained"]["completed"] < limits.min_samples
                  or after["completed"] < config.samples
                  or before["completed"] < config.samples):
                status, summary, cause = "inconclusive", "Sustained duration or light-load recovery was not fully observed.", "unfinished"
                metrics["reason_code"] = "unfinished"
                why = [rc.reason("sustained_not_fully_observed", sustained_completed=metrics["sustained"]["completed"],
                                 min_samples=limits.min_samples, recovery_completed=after["completed"],
                                 baseline_completed=before["completed"])]
            elif limits.recovery_max_ratio is not None and (latency_ratio is None or first_ratio is None):
                status, summary, cause = "inconclusive", "Recovery ratio requires matching latency and first-output baseline evidence.", "ratio_evidence"
                why = [rc.reason("recovery_ratio_evidence_missing")]
            else:
                summary, cause = recovery_pass(metrics, limits, config), None
            metrics["mechanism_cause"] = cause
            if answers_wrong and status != "fail":
                metrics["mechanism"] = {"status": status, "summary": summary, "cause": cause}
                mechanism_why = why
                # Always replaced by the answer overlay below, which derives the phase.
                status, summary, why = ("fail", "Repeated traffic or light-load recovery failed correctness or configured limits.",
                                        [rc.reason("correctness_below_limit")])
        if run.pack_specs and check_id == "correctness" and check_id in run.config.checks:
            pack = _pack_results(run, target)
            metrics["request_pack"] = pack
            if pack["control_status"] == "fail" and status != "blocked":
                # _pack_results' two failing predicates over its record set: a request error fails a
                # case whatever is scored, so it leads; a scored miss follows.
                fixtures = {spec.fixture_id for spec in run.pack_specs}
                quiet = [r for r in all_records if r.scenario == "pack_control" and r.fixture_id in fixtures]
                errored = any(request_outcome(r) in states.REQUEST_OUTCOME_ERRORS for r in quiet)
                missed = any(request_outcome(r) == "ok" and r.score is False for r in quiet)
                status, summary, why = ("fail", pack_verdict_text(pack, "control_fail"), [
                    *([rc.reason("requests_failed", phase="pack_serial")] if errored else []),
                    *([rc.reason("correctness_below_limit", phase="pack_serial")] if missed else [])])
            elif pack["control_status"] != "pass" and status == "pass":
                status, summary, why = ("inconclusive", pack_verdict_text(pack, "control_incomplete"),
                                        [rc.reason("pack_coverage_incomplete", phase="serial")])
            elif pack["loaded_status"] == "fail":
                status, summary, why = ("fail", pack_verdict_text(pack, "repeat_fail"),
                                        [rc.reason("correctness_below_limit", phase="pack_repeat")])
            elif pack["loaded_status"] != "pass" and status == "pass":
                # The sentence names missing overlap or incomplete coverage by the same test.
                status, summary, why = "inconclusive", pack_verdict_text(pack, "repeat_incomplete"), [
                    rc.reason("missing_concurrent_answers", stream=config.stream) if pack_overlap_missing(pack)
                    else rc.reason("pack_coverage_incomplete", phase="repeat")]
            elif status == "pass":
                summary = pack_verdict_text(pack, "pass")
            summary += observed_pack_traffic(pack)
        if status == "fail" and check_id in {"cancellation", "recovery"}:
            # Interrupted cancellation requests are never graded; every other answer counts.
            answered = [r for r in records if r.scenario not in {"client_cancel", "client_deadline", "backend_cancel"}]
            # Warm-up and the check's own baseline ran before any cancellation or sustained traffic.
            control = [r for r in warm + answered if r.scenario in CONTROL_SCENARIOS]
            answer_failures = _answer_failures(answered, control)
            if check_id == "recovery" and metrics["accuracy"] is not None and metrics["accuracy"] >= limits.min_correctness:
                answer_failures = []
            # A failed mechanism is the ladder's own verdict, so its reasons are the current ones.
            mechanism_why = mechanism_why if "mechanism" in metrics else why
            mechanism = metrics.pop("mechanism", None) or {"status": "fail", "summary": summary,
                                                          "cause": metrics.get("mechanism_cause")}
            if answer_failures:
                ordinary_records = answered
                problems, behind = [], {}  # behind: each problem's records, which set its phase
                if mechanism["status"] != "fail":  # A failed mechanism already names its own faults.
                    if errors := [r for r in ordinary_records if request_outcome(r) in states.REQUEST_OUTCOME_ERRORS]:
                        problems.append("request_errors")
                        behind["request_errors"] = errors
                    if check_id == "recovery" and not saturated and (slow := _timing_violations(ordinary_records, limits)):
                        problems.append("timing_exceeded")
                        slow_ids = set(slow)
                        behind["timing_exceeded"] = [r for r in ordinary_records if r.id in slow_ids]
                kind = answer_attribution(answer_failures, mechanism, problems)
                metrics.update(answer_failures=answer_failures, answer_misses=misses(answered),
                               answer_verdict={"kind": kind, "mechanism": mechanism, "problems": problems})
                summary, parts = answer_verdict(check_id, kind, answer_failures, answered, metrics, limits,
                                                mechanism, problems)
                detail = "\n".join(parts)
                # Same status, new sentence (enum-verdict decision 3): the answer cause leads unless the
                # mechanism itself failed; an unverified mechanism follows it; problems precede it.
                # Each phase is the window of the records behind that reason (_answer_failures' misses).
                phase = _window_phase([r for r in answered if r.score is False])
                answer = (rc.reason("correctness_below_limit", answer_kind=kind, phase=phase) if phase
                          else rc.reason("correctness_below_limit", answer_kind=kind))

                def problem(code):
                    phase = _window_phase(behind[code])
                    return (rc.mapped_reason(rc.ANSWER_PROBLEM_REASONS, code, phase=phase) if phase
                            else rc.mapped_reason(rc.ANSWER_PROBLEM_REASONS, code))
                why = ([answer] if kind != "mechanism" else [*mechanism_why, answer] if mechanism["status"] == "fail"
                       else [answer, *mechanism_why] if mechanism["status"] != "pass"
                       else [*(problem(code) for code in problems), answer])
        if check_id == "cancellation" and "cancellation_results" in metrics and "answer_verdict" not in metrics:
            outcomes = metrics["cancellation_results"]
            summary = (f"Server stopped: {outcomes['server_stopped']['status']}; "
                       f"answer check: {outcomes['answer']['status']}. {summary}")
        if status == "pass" and check_id in run.unfinished[target.name]:
            status, summary, why = ("inconclusive", "This check was unfinished when a run budget or stop condition was reached.",
                                    [rc.reason("unfinished")])
            metrics["reason_code"] = "unfinished"
        if metrics.get("completed", 0) < limits.min_samples and status not in {"skipped", "blocked"}:
            metrics["low_confidence"] = True
        result.append(CheckResult(id=check_id, target=target.name, title=title, status=status,
                                  required=not optional and check_id in config.checks,
                                  summary=summary, caveat=caveat, detail=detail, metrics=metrics,
                                  evidence_ids=[r.id for r in records], reasons=why))
    from giraffe.workloads import results
    workload_results = results(run, target, _stats, _timing_violations, _missing_timing)
    for check in workload_results:
        if check.id == "consistency" and check.status == "inconclusive" and "logprobs" in check.metrics:
            reasons = dict.fromkeys(reason for row in check.metrics["logprobs"]["conditions"] for reason in row["coverage_reasons"])
            check.summary += "".join(" " + reason[:1].upper() + reason[1:].rstrip(".") + "."
                                     for reason in reasons if reason.lower().rstrip(".") not in check.summary.lower())
    from .reporting import connection_error_classes, connection_summary
    budget = getattr(run, "verdict_budget_guidance", None) or _budget_guidance(run.config)
    disconnected = connection_summary(all_records, target.url)
    stop_kind = states.STOP_REASON_KIND.get(getattr(run, "reason", None))
    for check in result + workload_results:
        if check.status not in states.PROBLEM_STATUSES:
            continue
        config = _check_config(run.config, check.id)
        if check.finding_summary is None:
            check.finding_summary = check.summary
        evidence = set(check.evidence_ids)
        records = [r for r in all_records if r.id in evidence]
        interrupted = (check.id in run.unfinished[target.name] and check.status == "inconclusive"
                       and check.metrics.get("reason_code") in {"unfinished", "cancelled", "run_stopped",
                                                               "budget_limited", "time_limited"})
        stopped_short_of_samples = (check.id in run.unfinished[target.name] and check.status == "inconclusive"
                                    and check.metrics.get("reason_code") == "insufficient_timing_samples")
        if (interrupted or stopped_short_of_samples) and stop_kind == states.STOP_KIND_USER:
            from .planning import count_plan
            plan = count_plan(run.config)
            planned = plan["planned_total"]
            if planned is None:
                planned = run.config.max_requests
            check.summary = (f"Stopped by you after {len(run.records)} of {max(planned, len(run.records))} planned requests."
                             if planned is not None else
                             f"Stopped by you after {len(run.records)} requests. This duration-based workload has no fixed request count.")
            # The sentence counts retained records; the reason counts charged sends, the plan's unit.
            sent = run.sent_total(charged=True)
            check.reasons = rc.lead(rc.reason("run_stopped_by_user", sent=sent, planned=max(planned, sent))
                                    if planned is not None else rc.reason("run_stopped_by_user", sent=sent),
                                    check.reasons)
            continue
        if (interrupted or stopped_short_of_samples) and stop_kind == states.STOP_KIND_REQUEST_BUDGET and check.id not in {"load", "recovery"}:
            check.finding_summary = "Request budget reached before this check finished."
            check.remediation = _budget_remediation(run.config, check.id)
            check.summary = check.finding_summary + " " + budget
            check.reasons = rc.lead(rc.reason("budget_limited", minimum=check.remediation["minimum"]), check.reasons)
            continue
        if (interrupted or stopped_short_of_samples) and stop_kind == states.STOP_KIND_DURATION and check.id not in {"load", "recovery"}:
            if check.id != "gateway_attribution" or check.metrics.get("reason_code") != "time_limited":
                check.finding_summary = "Run deadline reached before this check finished."
            check.remediation = _deadline_remediation(run.config)
            check.summary = check.finding_summary + " " + _deadline_guidance(run.config)
            check.reasons = rc.lead(rc.reason("time_limited", minimum_seconds=check.remediation["minimum"])
                                    if "minimum" in check.remediation else rc.reason("time_limited"), check.reasons)
            continue
        if check.status == "inconclusive" and check.id in run.unfinished[target.name] and stop_kind == states.STOP_KIND_ERROR_THRESHOLD:
            check.finding_summary = "Run stopped after the configured number of request errors before this check finished."
            check.summary = (check.finding_summary + " Inspect the failed requests, fix the error cause, "
                             "then rerun the unfinished checks.")
            check.reasons = rc.lead(run.stop_cause_reason(target.name), check.reasons)
        elif check.id != "load":
            check.summary = _verdict_summary(check, config, records, budget, remedy_engine(run, target))
        if disconnected:
            check.finding_summary = disconnected + "."
            check.remediation = {"action": "review_check", "check": "access", "code": "endpoint_unavailable"}
        if disconnected and check.id == "load":
            count = check.summary.split(": ", 1)[0]
            check.summary = (f"{count}: {disconnected}. "
                             "Start the server and verify the target URL, port, proxy and TLS settings.")
        elif disconnected:
            check.summary = (f"{disconnected}. {check.summary} "
                             "Start the server and verify the target URL, port, proxy and TLS settings, then rerun.")
        if disconnected:
            check.reasons = rc.lead(rc.reason("endpoint_unavailable", error_classes=connection_error_classes(all_records)),
                                    check.reasons)
    # Apply this after verdict wording and across delegated/early check branches.
    # Check membership also covers local failures filtered out of timing evidence.
    for check in result + workload_results:
        if check.status != "pass":
            continue
        evidence = set(check.evidence_ids)
        records = [record for record in all_records
                   if record.id in evidence or check.id in record.check_ids]
        preparation_reason = preparation_failure_reason(records)
        if preparation_reason:
            check.status = "inconclusive"
            check.summary = check.finding_summary = preparation_reason
            check.metrics["reason_code"] = "not_dispatched"
            check.reasons = rc.lead(rc.reason("not_dispatched"), check.reasons)
    for check in result + workload_results:
        rc.check_reasons(check)
    return result + workload_results


def _deadline_remediation(config):
    from .planning import request_plan
    plan = request_plan(config)
    high = plan.get("budget_high_seconds")
    action = {"action": "set_limit", "limit": "max_duration"}
    if (all(item["id"] == "gateway_attribution" for item in plan["unknown_time_components"])
            and high is not None and math.isfinite(high)):
        minimum = math.ceil(high)
        if minimum > (config.max_duration_seconds or 0):
            action["minimum"] = minimum
    return action


def _budget_remediation(config, check_id):
    if check_id == "load":
        return {"action": "set_limit", "limit": "max_duration", "clear": "max_requests"}
    from .planning import count_plan
    plan = count_plan(config)
    planned = plan["required_request_limit"] or max(
        plan["known_total"], (plan["conservative_requests_per_target"]
                              - plan["adaptive_estimates"].get("concurrency", 0)) * len(config.targets))
    if check_id == "gateway_attribution":
        planned = max(planned, plan.get("attribution_request_limit", 0))
    return {"action": "set_limit", "limit": "max_requests",
            "minimum": max(planned, (config.max_requests or 0) + 1)}


def _deadline_guidance(config):
    minimum = _deadline_remediation(config).get("minimum")
    if minimum is not None:
        return f"Raise --max-duration (max_duration_seconds) to at least {minimum} seconds or select fewer checks."
    current = f" (current {config.max_duration_seconds:.3g} s)" if config.max_duration_seconds is not None else ""
    return f"Increase --max-duration{current} or select fewer checks."


def _budget_guidance(config, check_id=None):
    if config.max_requests is None:
        return ""
    from .planning import count_plan
    plan = count_plan(config)
    if check_id == "load":
        return ("Allow the configured Load test sending windows, local preparation, and outstanding request timeouts; "
                "set the request limit (Maximum requests) using observed throughput. Duration-based requests have no fixed count.")
    planned = plan["required_request_limit"] or max(
        plan["known_total"], (plan["conservative_requests_per_target"]
                              - plan["adaptive_estimates"].get("concurrency", 0)) * len(config.targets))
    amount = f"to at least {max(planned, config.max_requests + 1)}"
    return (f"Raise max_requests (or --max-requests) {amount}, "
            f"or select fewer checks. The plan has {plan['known_total']} known planned requests; adaptive traffic may need more.")


def _output_budget_guidance(config, records, check_id):
    capped = [r for r in records if _reasoning_budget(r) or r.finish_reason == "length"]
    owner = check_id
    value = config.max_output_tokens
    if check_id in {"access", "serving", "first_output"}:
        # These checks share requests. Name the selected setting that owns the
        # effective allowance, including access which has no output override.
        owner = next((name for name in ("serving", "first_output")
                      if name in config.checks and config.test_options.get(name) is not None
                      and config.test_options[name].max_output_tokens is not None), check_id)
        value = config.effective_initial()["max_output_tokens"]
    options = config.test_options.get(owner)
    field = f"test_options.{owner}.max_output_tokens" if options and options.max_output_tokens is not None else "max_output_tokens"
    if check_id == "sessions":
        field, value = "sessions.max_tokens", config.sessions.max_tokens
        for index, workload in enumerate(config.sessions.workloads):
            if workload.max_tokens is not None and capped and all(
                    record.workload.get("task_type") == workload.name for record in capped):
                field, value = f"sessions.workloads.{index}.max_tokens", workload.max_tokens
                break
    if capped and all(record.workload.get("request_source") == "request_pack" for record in capped):
        cases = {case.fixture_id: (index, case) for index, case in enumerate(config.request_pack.cases)}
        explicit = {cases[record.workload["case_id"]][0] for record in capped
                    if record.workload.get("case_id") in cases
                    and cases[record.workload["case_id"]][1].max_tokens is not None}
        if explicit and len(explicit) == 1:
            index = explicit.pop()
            field, value = f"request_pack.cases.{index}.max_tokens", config.request_pack.cases[index].max_tokens
    elif capped and all(record.workload.get("request_source") == "custom_fixtures" for record in capped):
        field, value = "custom_fixtures request max_tokens", max(record.requested_max_tokens for record in capped)
    if capped and all(r.requested_max_tokens < value for r in capped):
        caps = ", ".join(str(value) for value in sorted({r.requested_max_tokens for r in capped}))
        return (f"the affected fixtures request {caps} tokens below the configured default; increasing {field} alone will not "
                "change those requests. Configure the model to return the final fixture answer without extra reasoning within its requested cap (for example reasoning_effort or chat_template_kwargs in YAML request_options), then rerun")
    setting = field + (" (or --max-output-tokens)" if field == "max_output_tokens" else "")
    return (f"raise {setting} above {value} for requests using that output cap, "
            "or configure the model to produce the final answer within its requested cap (for example reasoning_effort or chat_template_kwargs in YAML request_options), then rerun")


_READ_COUNT_GUIDANCE = ("enable streamed logprobs or cumulative completion token usage alongside streamed content "
                        "(request_options.stream_options.continuous_usage_stats: true on a compatible server); "
                        "final-only usage cannot establish generation pace")


def _verdict_summary(check, config, records, budget, engine=None):

    summary, metrics, limits = check.summary, check.metrics, config.limits
    if check.finding_summary is None:
        check.finding_summary = summary
    reason = metrics.get("reason_code")
    if reason == "missing_acceptance_limit":
        fields = {
            "first_output": ["first_output_ms"],
            "generation": ["latency_ms", "stream_gap_ms", "min_output_tokens_per_second"],
            "recovery": ["recovery_max_ratio", "first_output_ms", "latency_ms", "stream_gap_ms", "min_output_tokens_per_second"],
        }.get(check.id, [])
        check.remediation = {"action": "set_acceptance", "check": check.id, "limits": fields}
    elif reason == "budget_limited":
        check.remediation = _budget_remediation(config, check.id)
    elif reason == "time_limited":
        check.remediation = _deadline_remediation(config)
    else:
        check.remediation = {"action": "review_check", "check": check.id, "code": reason or check.status}
    if check.status == "blocked" and summary.startswith("Internal error in Giraffe ("):
        return summary
    if check.id == "gateway_access":
        return summary
    answer_failed = False
    reason = metrics.get("reason_code")
    text = summary.lower() if check.status != "fail" else ""
    if check.status == "fail":
        details = []
        if check.id == "gpu":
            for alert in metrics.get("alerts", [])[:2]:
                detail = f"GPU {alert['gpu']}: {', '.join(alert['reasons'])}"
                if alert["family"] == "temperature":
                    detail += f" ({alert['value']:g} °C > allowed {limits.gpu_max_temperature_c:g} °C)"
                elif alert.get("value") is not None:
                    detail += f" (value {alert['value']})"
                details.append(detail)
        if check.id == "consistency":
            agreements = [row["agreement_rate"] for row in metrics.get("cross_level", [])
                          if row.get("agreement_rate") is not None]
            if agreements and min(agreements) < 1:
                details.append(f"answer agreement {min(agreements):.1%} < required 100.0% under strict consistency")
        rates = [("error rate", metrics.get("error_rate"), limits.max_error_rate, False)]
        if not metrics.get("answer_misses"):  # The summary already states answer counts against the limit.
            rates.append(("correctness", metrics.get("accuracy", metrics.get("correctness_observed")), limits.min_correctness, True))
        if check.id == "recovery":
            rates.extend((name, metrics.get(key), limits.max_error_rate, False) for name, key in (
                ("sustained error rate", "sustained_error_rate"),
                ("baseline error rate", "baseline_non_timeout_error_rate")))
        for name, value, allowed, minimum in rates:
            if value is not None and (value < allowed if minimum else value > allowed):
                details.append(f"{name} {value:.1%} {'<' if minimum else '>'} allowed {allowed:.1%}")
        measured = records
        if check.id == "recovery":
            measured = [r for r in records if r.scenario == "recovery"]
        quality = metrics.get("timing_quality", {})
        if quality.get("status") == "client_delayed":
            ids = qualified_violations(measured, limits, quality, unfinished=True)
            measured = [r for r in measured if r.id in ids]
        timing = [("stream gap", "max_stream_gap_ms", limits.stream_gap_ms, "ms", False),
                  ("latency", "elapsed_ms", limits.latency_ms, "ms", False),
                  ("first output", "first_output_ms", limits.first_output_ms, "ms", False),
                  ("generation pace", "generation_tokens_per_second", limits.min_output_tokens_per_second, "tokens/s", True)]
        for name, field, allowed, unit, minimum in timing:
            if allowed is None or (check.id == "first_output" and field != "first_output_ms") or (
                    check.id == "generation" and field == "first_output_ms"):
                continue
            values = [value for r in measured if (value := getattr(r, field)) is not None
                      and (request_outcome(r) == "ok" or field in exceeded_unfinished(r, limits))]
            value = (min(values) if minimum else max(values)) if values else None
            if value is not None and (value < allowed if minimum else value > allowed):
                details.append(f"{name} {value:g} {unit} {'<' if minimum else '>'} allowed {allowed:g} {unit}")
        if quality.get("status") != "client_delayed":
            for key in ("latency_ratio", "first_output_ratio"):
                allowed = limits.recovery_max_ratio
                value = metrics.get(key)
                if allowed and value is not None and value > allowed:
                    name = key.replace("_", " ")
                    details.append(f"{name} {value:.3g} > allowed {allowed:g}")
        for record in records:
            if record.id in metrics.get("output_cap_violations", []):
                value = record.completion_tokens if record.completion_tokens is not None else record.output_tokens
                details.append(f"output cap violated: {value if value is not None else 'token lower bound'} tokens; requested {record.requested_max_tokens}")
                break
        if metrics.get("stop_enforcement", {}).get("status") == "fail":
            details.append("stop output contained text at or after the configured [END] stop string")
        if not details:
            failed = next((r for r in records if request_outcome(r) in states.REQUEST_OUTCOME_ERRORS), None)
            if failed:
                details.append(f"{failed.fixture_id}: {failed.error or ('HTTP ' + str(failed.http_status) if failed.http_status else 'invalid or unfinished response')}")
        if details:
            observed = " Observed: " + "; ".join(details[:4]) + "."
            if check.detail is not None:  # Short verdict: evidence goes to the detail layer, one fact per line.
                check.detail = (check.detail + "\n" + observed.strip()).strip()
            else:
                summary += observed
    if answer_failed and not metrics.get("answer_failures"):
        failures = _answer_failures(records, [])
        if failures:
            summary += " Answer checks failed: " + "; ".join(
                f"{row['fixture_id']} ({row['failed']}/{row['scored']})" for row in failures) + "."
    if check.status == "fail" or answer_failed:
        mismatch = next((r for r in records if r.score is False and r.evaluation
                         and r.evaluation.expected_provided), None)
        if mismatch:
            from .fixtures import excerpt_lines, record_answer_difference
            difference = record_answer_difference(mismatch, mismatch.evaluation.scorer, mismatch.evaluation.expected)[0]
            if check.detail is not None:
                check.detail = (check.detail + "\n" + excerpt_lines(difference)).strip()
            else:
                summary += difference

    samples = max(2, config.samples, limits.min_samples)
    if check.id == "gpu":
        # GPU samples are exporter readings, never scored completion answers.
        remedy = ("configure a reachable GPU metrics exporter with fresh per-device samples "
                  f"and allow at least {config.gpu_min_observation_seconds:g} seconds for observation; "
                  "inspect reported device errors before rerunning")
    elif check.status == "fail" and metrics.get("answer_verdict"):
        verdict = metrics["answer_verdict"]
        remedy = (mechanism_remedy(check.id, verdict["mechanism"].get("cause"), verdict["problems"])
                  if verdict["kind"] == "mechanism"
                  else answer_remedy(check.id, verdict["kind"], metrics["answer_misses"], metrics["answer_failures"]))
    elif check.status == "fail" and check.id in {"cancellation", "recovery"} and metrics.get("mechanism_cause"):
        remedy = mechanism_remedy(check.id, metrics["mechanism_cause"], [])
    elif check.status == "fail" and metrics.get("concurrency_role") == "untested":
        remedy = ("compare the expected and received answers, then rerun with --simultaneous-limit 1 --default-concurrency 1 to see whether the "
                  "misses depend on concurrent load")
    elif check.status == "fail" and metrics.get("concurrency_role") == "suspected":
        remedy = ("check how the server handles concurrent requests (batching, cache reuse, sampling settings), "
                  "since the same fixtures were right when sent alone, then rerun")
    elif reason == "missing_concurrent_answers":
        summary += (" Plain words: answers could not be checked under concurrent load. "
                    "The recorded streaming/client timing did not expose overlapping answers; server concurrency is unverified."
                    if config.stream else " Plain words: streaming was disabled, so answers could not be checked under concurrent load; server parallelism is unverified.")
        # The shared engine-aware remedy: names a setting only for an engine Giraffe identified directly.
        remedy = (parallel_remedy(engine, metrics.get("configured_concurrency") or config.concurrency).rstrip(".")
                  + ("" if config.stream else " with streaming on (stream: true, omit --no-stream)")
                  + "; or rerun with --simultaneous-limit 1 --default-concurrency 1 to check answers sequentially, which does not test concurrent load")
    elif check.status == "inconclusive" and (reason == "client_delayed" or (
            reason is None and "scheduling delay" in text and metrics.get("timing_quality", {}).get("status") == "client_delayed")):
        remedy = "rerun from an idle load-generator machine and reduce competing client work so streaming timing can be measured"
    elif reason == "rate_limited":
        remedy = "verify the endpoint or gateway request quota and rerun within that allowance"
    elif check.status == "inconclusive" and metrics.get("reasoning_budget_exhausted"):
        remedy = _output_budget_guidance(config, records, check.id)
    elif check.status == "inconclusive" and any(r.score is None and r.score_message == TRUNCATED_ANSWER for r in records):
        remedy = _output_budget_guidance(config, records, check.id)
    elif check.id == "access" and check.status == "inconclusive" and (advice := access_remedy(records)):
        remedy = advice + ", then rerun"
    elif reason == "insufficient_timing_samples":
        setting = "samples (or --samples)" + (" and any test_options.generation.samples override" if check.id == "generation" else "")
        remedy = (f"set {setting} to at least {limits.min_samples}, "
                  "then allow those serial requests to complete within the request and time budgets")
    elif check.status == "inconclusive" and reason == "missing_acceptance_limit":
        options = {
            "first_output": ("first_output_ms",),
            "generation": ("latency_ms", "stream_gap_ms", "min_output_tokens_per_second"),
            "recovery": ("recovery_max_ratio", "first_output_ms", "latency_ms", "stream_gap_ms", "min_output_tokens_per_second"),
        }[check.id]
        option = " or ".join(f"limits.{name} (--{name.replace('_', '-')})"
                             if name != "recovery_max_ratio" else f"limits.{name}" for name in options)
        remedy = f"set {option} to your service's acceptance target and rerun"
    elif reason == "scoring_disabled":
        remedy = "configure an answer scorer for each unscored request-pack case, then complete both passes; performance measurements remain available without answer scoring"
    elif metrics.get("request_pack") and check.status == "inconclusive" and (
            not metrics["request_pack"]["coverage_complete"] or not metrics["request_pack"]["all_cases_scored"]):
        remedy = ("finish scoring both passes for every request-pack case and inspect any AI judge errors or unfinished answers; "
                  f"global samples does not select the case count. {budget}")
    elif check.status == "inconclusive" and any(_reasoning_budget(r) for r in records):
        remedy = _output_budget_guidance(config, records, check.id)
    elif check.id == "context" and reason == "context_output_reservation":
        maximum = config.context_limit - math.ceil(config.context_limit * .8)
        remedy = (f"set test_options.context.max_output_tokens to at most {maximum} while leaving enough output tokens "
                  "for a complete answer, or increase test_options.context.context_limit only if the server supports that window")
    elif check.id == "context":
        remedy = (f"set context_limit to the server's actual token window (currently {config.context_limit}), "
                  "enable prompt token usage reporting and rerun all fact positions with enough output tokens for complete answers")
    elif check.id == "recovery" and summary in {
            "Sustained duration or light-load recovery was not fully observed.",
            "Sustained or recovery requests were cancelled by the run deadline or a stop; recovery was not fully observed."}:
        remedy = (f"allow {config.sustained_seconds:g} seconds of sustained traffic with at least {limits.min_samples} successful sustained requests "
                  f"and {config.samples} successful requests in each baseline and recovery batch; "
                  + (_deadline_guidance(config) + " "
                     if config.max_duration_seconds is not None else "") + budget)
    elif check.id == "gateway_attribution" and reason == "time_limited":
        remedy = _deadline_guidance(config).rstrip(".")
    elif check.id == "gateway_attribution" and reason == "budget_limited":
        remedy = f"raise max_requests (or --max-requests) to at least {check.remediation['minimum']} and rerun the configured attribution probes"
    elif any(word in text for word in ("run budget", "run deadline", "no applicable")):
        remedy = budget + (" Allow more max_duration_seconds (or --max-duration) if the run deadline stops traffic"
                          if config.max_duration_seconds is not None else "")
    elif check.status == "inconclusive" and (pack_overlap_missing(metrics["request_pack"])
            if metrics.get("request_pack") else any(word in text for word in ("overlap", "concurrent"))):
        remedy = ("enable parallel serving on the server and streaming (stream: true, omit --no-stream), "
                  "disable response buffering along the route, and rerun the same workload; raising client concurrency alone cannot make a serial server process requests in parallel")
    elif check.id == "cancellation" and not config.stream:
        remedy = "enable streaming (stream: true, omit --no-stream) so the client can observe output and interrupt the request, then rerun cancellation"
    elif reason == "unseparated_reasoning_tokens":
        remedy = ("use a server that reports reasoning-token usage separately from total completion usage, "
                  "or configure the model to answer without reasoning (for example reasoning_effort or chat_template_kwargs in YAML request_options); streamed reasoning logprobs alone "
                  "cannot account for hidden control tokens, so they do not establish answer-token usage")
        # Separated reasoning usage is necessary, not sufficient: pace also needs
        # token counts at answer reads, and other missing timings keep their remedy.
        if any(check.id in r.check_ids and request_outcome(r) == "ok" and r.stream
               and r.read_output_tokens_source is None for r in records):
            remedy += "; also " + _READ_COUNT_GUIDANCE
        if set(metrics.get("missing_timing_metrics", [])) - {"generation_tokens_per_second"}:
            remedy += "; disable response buffering along the route so the other configured timing limits can be measured"
    elif any(word in text for word in ("stream", "timing", "measurable", "measured", "token measurements", "first-output baseline")) and check.status == "inconclusive":
        usage_guidance = (_READ_COUNT_GUIDANCE + "; "
                          if "generation_tokens_per_second" in metrics.get("missing_timing_metrics", []) else "")
        remedy = (f"enable streaming (stream: true, omit --no-stream), disable response buffering along the route; "
                  f"{usage_guidance}"
                  f"collect at least {limits.min_samples} responses with the required timing measurements, then rerun the same workload")
    elif "sample" in text or "score" in text or "scor" in text:
        remedy = (f"collect at least {samples} complete scored answers per tested condition; "
                  "check the fixture's expected answer and AI judge errors, increase the output budget for truncated answers, then rerun")
    else:
        remedy = {
            "access": "verify server availability, target URL, credentials, proxy and TLS trust, then rerun",
            "serving": "inspect the failed request's HTTP/protocol error, fix the server response or timeout cause, then rerun",
            "first_output": "inspect slow requests and server load, fix the first-output delay, then rerun against the same timing limit",
            "generation": "inspect slow or buffered streams and server load, fix generation delays, then rerun against the same limits",
            "correctness": "compare the expected and received answer, check the prompt and model's answer format, fix the mismatch, then rerun the same fixtures",
            "json": "compare the expected and received JSON and the schema violation, fix the model's structured output, then rerun the same fixtures",
            "cancellation": "enable streaming and completion token usage, verify server stop and cancellation support, then rerun the control and follow-up probes",
            "recovery": "inspect sustained-load errors and slow recovery probes, address the server issue, then rerun the same sustained workload",
            "prefix": "enable cached-token usage reporting, check the server's prefix-cache configuration and rerun the repeat and independent controls",
            "sessions": "complete each configured session mode with at least two overlapping streamed conversations and inspect any wrong recall answers",
            "consistency": "inspect differing answers and token probabilities, verify deterministic serving settings and rerun the same shapes and concurrency levels",
            "tools": "inspect the tool protocol and argument outcomes, enable the server's tool parser and correct the configured tool contract, then rerun",
        }.get("serving" if check.id == "access" and check.status == "inconclusive" and not any(
            r.status == "failed" and r.http_status is None for r in records) else check.id,
              "inspect the failed request and coverage details, correct the reported server or workload issue, then rerun the same workload")
    return (summary.rstrip(".") + ". To conclude, " + remedy[:1].lower() + remedy[1:].rstrip(".") + "."
            if remedy.strip() else summary)


async def run_suite(config: RunConfig, *, progress: Callable[[dict], None] | None = None,
                    stop_event: asyncio.Event | None = None,
                    on_scale_down_control: Callable | None = None,
                    preflight_counts: dict[str, int] | None = None) -> RunReport:
    from .local_tokenizer import ensure_tokenizers
    from .deployment import preparation_residency
    residency = config._preparation_residency
    config._preparation_residency = {}
    if not residency:
        residency = await preparation_residency(config, stop=stop_event)
    await ensure_tokenizers(config)
    with PhaseSampler("traffic") as sampler:
        try:
            return await _run_suite(config, progress=progress, stop_event=stop_event,
                                    sampler=sampler, residency=residency, on_scale_down_control=on_scale_down_control,
                                    preflight_counts=preflight_counts)
        except Exception:
            logger.exception("Unexpected suite failure")
            raise
        finally:
            sampler.detach()
            if hasattr(sampler, "run"):
                sampler.run.memory_sampling_done = True
                control = getattr(sampler.run, "scale_down_control", None)
                if control is not None and control.phase != "finished":
                    control.set_phase("finished")


async def _stop_judging(evaluation, run):
    """Give cooperative judging a short cleanup window, then cancel its task."""
    run.stop.set()
    done, _ = await asyncio.wait({evaluation}, timeout=.25)
    if not done:
        evaluation.cancel()
        done, _ = await asyncio.wait({evaluation}, timeout=.25)
    if done and not evaluation.cancelled():
        return evaluation.result()
    if not done:
        # A broken evaluator must not hold the completed target run open.
        # Retrieve a later exception without retaining the run in a callback.
        evaluation.add_done_callback(lambda task: None if task.cancelled() else task.exception())
    judged = {spec.fixture_id for spec in run.pack_specs if spec.scorer == "judge"}
    records = [record for record in run.records if record.fixture_id in judged
               and request_outcome(record) == "ok"]
    votes = [vote for record in records if record.judgement for vote in record.judgement.votes]
    return {"eligible_requests": len(records), "scored_requests": sum(r.score is not None for r in records),
            "passed_requests": sum(r.score is True for r in records),
            "failed_requests": sum(r.score is False for r in records),
            "inconclusive_requests": sum(r.score is None for r in records), "skipped_requests": 0,
            "ties": 0, "judge_calls_total": len(records) * len(run.config.judging.judges),
            "judge_calls_completed": len(votes), "judge_calls_errors": sum(v.status == "error" for v in votes),
            "duration_seconds": None, "stop_reason": "cancelled"}


async def _run_suite(config: RunConfig, *, progress, stop_event, sampler, residency, on_scale_down_control=None, preflight_counts=None) -> RunReport:
    """Run the built-in suite with one shared load budget and preserve partial evidence."""
    outer_cancellation = None
    suite_task = asyncio.current_task()
    cancellations = suite_task.cancelling()

    def absorb_outer_cancellation(exc):
        nonlocal outer_cancellation
        if suite_task.cancelling() > cancellations:
            # Clear a lone cancellation while finishing the partial report.
            # Competing cancellation requests remain for the enclosing context
            # to distinguish an external stop from its own timeout cancellation.
            # When the caller already has an outstanding request, leave both
            # counts intact: an enclosing timeout will uncancel its own request.
            if cancellations == 0 and suite_task.cancelling() == 1:
                suite_task.uncancel()
            outer_cancellation = exc
            # Internally setting the event for cleanup must not attribute a
            # timeout or forced task cancellation to an explicit user stop.
            run._latch_stop(states.STOP_KIND_USER if run.stop.is_set() else states.STOP_KIND_CANCELLED,
                            replace_soft=not run.inference_finished)
            run.stop.set()

    public_config = config.model_copy(deep=True)
    config = public_config.model_copy(deep=True)
    if config.request_source == "request_pack" and "correctness" in config.checks:
        options = config.test_options.get("correctness")
        if options and options.model_fields_set & {"samples", "concurrency", "max_output_tokens", "request_timeout_seconds", "context_limit"}:
            raise ValueError("Request-pack correctness uses every case and default_concurrency; "
                             "per-check request setting overrides are unsupported.")
    started_at, run_id = _now(), uuid.uuid4().hex
    run = _Run(config, progress, stop_event)
    for target, count in (preflight_counts or {}).items():
        for _ in range(count):
            run.note_sent(target, states.REQUEST_BUDGET_EXEMPTION_PREFLIGHT)
    run.run_id = run_id
    sampler.run = run
    if "scale_down" in config.checks:
        from .scale_down import ScaleDownController
        run.scale_down_control = ScaleDownController(run_id, config.scale_down.target,
                                                     run_start=run.start, stop=run.stop)
        run.scale_down_control.on_change = lambda status: run.emit(
            "scale_down_updated", config.scale_down.target, "scale_down", scale_down={},
            scale_down_snapshots=[], scale_down_control=status)
        if on_scale_down_control:
            on_scale_down_control(run.scale_down_control)
    run.preparation_residency = residency
    loop = asyncio.get_running_loop()
    run.rss_at_start_bytes = sampler.initial_rss_bytes
    samples = []
    def consume_samples():
        with sampler._lock:
            pending, samples[:] = samples[:], []
        for rss, unfinished in pending:
            run.memory_sample(rss, unfinished)
    def sampled(rss):
        samples.append((rss, tuple(run.pending_checks)))
        loop.call_soon_threadsafe(consume_samples)
    with sampler._lock:
        sampler.on_sample = sampled
    run.emit("run_started")
    sampler.sample()
    consume_samples()
    run.memory_sample(sampler.peaks.get("traffic"))
    fixtures = builtin_fixtures(config)
    fixtures = {key: [value] if isinstance(value, RequestSpec) else list(value)
                for key, value in fixtures.items()}
    custom_hash = None
    if config.custom_fixtures and set(config.checks) & {"correctness", "scale_down"}:
        fixtures["correctness"].extend(load_custom_fixtures(config.custom_fixtures))
        custom_hash = hashlib.sha256(Path(config.custom_fixtures).read_bytes()).hexdigest()
    if "scale_down" in config.checks:
        from .scale_down import resolve_fixtures
        resolve_fixtures(config.scale_down, fixtures)
    sampler.sample()
    consume_samples()

    from .gateway_access import deferred_for_shared_targets as defer_gateway_access
    from .gateway_attribution import deferred_for_shared_targets
    from .gateway_policy import deferred_for_shared_targets as defer_gateway_policy

    defer_access = defer_gateway_access(config)
    cross_target_attribution = deferred_for_shared_targets(config)
    defer_attribution = cross_target_attribution or (defer_access and "gateway_attribution" in config.checks)
    defer_policy = defer_gateway_policy(config) or (defer_access and "gateway_policy" in config.checks
                                                  and config.gateway_policy is not None and config.gateway_policy.supported)

    async def shared_target(target):
        deferred = {}
        if defer_attribution:
            deferred["defer_attribution"] = True
        if defer_policy:
            deferred["defer_policy"] = True
        if defer_access:
            deferred["defer_access"] = True
        await _target(run, target, fixtures, **deferred)

    async def check_access(target):
        await _deferred_access(run, target)

    async def check_policy(target):
        await _deferred_policy(run, target)

    async def attribute(target):
        await _deferred_attribution(run, target, deferred=cross_target_attribution)

    async def target_task(target, execute):
        task = asyncio.create_task(execute(target))
        run.target_tasks[target.name] = task
        try:
            await task
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling() or not run.endpoint_health[target.name]["abort_reason"]:
                raise
            run.unfinished[target.name].update(config.checks)

    def start_targets(execute):
        if config.overlap_models:
            return [asyncio.create_task(target_task(target, execute)) for target in config.targets]

        async def sequential():
            for target in config.targets:
                await target_task(target, execute)

        return [asyncio.create_task(sequential())]

    async def shared_then_gateway():
        phases = [shared_target]
        if defer_access:
            phases.append(check_access)
        if defer_policy:
            phases.append(check_policy)
        if defer_attribution:
            phases.append(attribute)
        for execute in phases:
            with (nullcontext() if execute is shared_target else run.gateway_limit_phase()):
                phase = start_targets(execute)
                try:
                    await asyncio.gather(*phase)
                finally:
                    for task in phase:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*phase, return_exceptions=True)

    tasks = ([asyncio.create_task(shared_then_gateway())] if defer_attribution or defer_policy or defer_access
             else start_targets(shared_target))
    monitor = asyncio.create_task(run.monitor(tasks))
    cancelled = False
    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError as exc:
        cancelled = True
        # Child cleanup can propagate the monitor's cancellation. An older
        # cancellation count on the caller is not a new cancellation request.
        absorb_outer_cancellation(exc)
        if run.stop_reason() is None:
            run._latch_stop(states.STOP_KIND_CANCELLED)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        # A blocked callback may complete all requests before the monitor wakes.
        # Capture that final interval before cancelling the monitor.
        run.timing_health.sample(clock.monotonic())
        run.max_lag_ms = max(run.max_lag_ms, run.timing_health.max_lag_ms)
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
        if any(task.cancelled() or not task.done() for task in tasks) or any(run.unfinished.values()):
            run.stop_reason()
    if "gateway_access" in config.checks:
        from .gateway_access import record_unstarted

        for target in config.targets:
            record_unstarted(run, target)
    inference_duration = clock.monotonic() - run.start
    sampler.set_phase("scoring")
    consume_samples()
    run.inference_finished = True
    await _collect_placement(run, cancelled, absorb_outer_cancellation)
    judging_summary = None
    if any(spec.scorer == "judge" for spec in run.pack_specs) and not run.stop.is_set() and not run.memory_limit_reached:
        from .judging import judge_records

        # Evaluation is outside every target's lifetime, telemetry task and
        # generator monitor. Inference budgets do not shorten this phase.
        evaluation = asyncio.create_task(judge_records(
            config, run.records, run.pack_specs, stop_event=run.stop,
            progress=lambda event: run.emit(**event, phase="judging"),
        ))
        async def memory_watch():
            while not evaluation.done():
                if run.memory_limit_reached:
                    run.stop.set()
                    return
                await asyncio.sleep(.05)
        memory_monitor = asyncio.create_task(memory_watch())
        stopped = asyncio.create_task(run.stop.wait())
        try:
            done, _ = await asyncio.wait({evaluation, stopped}, return_when=asyncio.FIRST_COMPLETED)
            judging_summary = evaluation.result() if evaluation in done else await _stop_judging(evaluation, run)
        except asyncio.CancelledError as exc:
            absorb_outer_cancellation(exc)
            judging_summary = await _stop_judging(evaluation, run)
        finally:
            stopped.cancel()
            memory_monitor.cancel()
            await asyncio.gather(stopped, memory_monitor, return_exceptions=True)
        if run.stop.is_set():
            run._latch_stop(states.STOP_KIND_USER, replace_soft=not run.inference_finished)
        failures = Counter((record.target, record.condition_id) for record in run.records if _request_failed(record))
        for key, row in run.conditions.items():
            if row["failed"] != failures[key]:
                row["failed"] = failures[key]
                run.emit_condition("condition_finished", row["condition"]["id"], row)
    run.finish_judging((target.name for target in config.targets), config.checks)
    consume_samples()
    run.verdict_budget_guidance = _budget_guidance(config)
    checks = [check for target in config.targets for check in _checks(run, target)]
    for check in checks:
        error = run.observations[check.target].get("client_error")
        if error and check.id in config.checks and check.status not in {"fail", "blocked"}:
            check.status, check.summary, check.reasons = (
                "blocked", error, rc.lead(run.client_error_reasons.get(check.target), check.reasons))
    sampler.close()
    consume_samples()
    sampler.detach()
    run.memory_sampling_done = True
    target_abort_reasons = {target: health["abort_reason"] for target, health in run.endpoint_health.items()
                           if health["abort_reason"]}
    for check in checks:
        if (check.target, check.id) in run.memory_interrupted_checks and check.status == "pass":
            check.status = "inconclusive"
            check.summary = run.reason + ". This check was interrupted."
            # The latched stop leads, as in the sentence; the exceeded memory limit follows when it is another cause.
            context = (check.reasons if run.stop_cause.kind == states.STOP_KIND_MEMORY
                       else rc.lead(run.memory_limit_reason, check.reasons))
            check.reasons = rc.lead(run.stop_cause_reason(check.target), context)
        if check.target in target_abort_reasons and check.status == "pass":
            check.status = "inconclusive"
            check.summary = target_abort_reasons[check.target] + ". This check was interrupted."
            check.reasons = rc.lead(run.endpoint_abort_reasons.get(check.target), check.reasons)
    gateway_conditions = []
    for check in checks:
        if check.id in SHARED_BASELINE_EXCLUDED_WORKLOADS:
            row = run.conditions.get((check.target, check.id))
            if row is not None and row.get("condition_verdict") == "pending":
                row["condition_verdict"] = check.status
                gateway_conditions.append(row)
    grouped = defaultdict(lambda: defaultdict(list))
    for record in run.records:
        grouped[record.target][record.scenario].append(record)
    counts = {target.name: {scenario: _stats(records)
                            for scenario, records in sorted(grouped[target.name].items())}
              for target in config.targets if target.name in grouped}
    warnings = ["Other traffic on the target is unknown; results cover only the recorded workload.",
                "Backend/replica identity is unverified unless explicitly reported by the server; a service URL does not establish complete replica coverage."]
    warnings.extend(model_identity_warnings(config, run.records))
    warnings.extend(format_timeout_warning(warning) for warning in run.timeout_watch.warnings)
    if run.memory_limit_reached:
        warnings.append("Maximum memory (RAM growth during this run) was exceeded." +
            (" Unfinished checks were interrupted." if run.memory_interrupted_checks else " No check was interrupted."))
    if any(check.metrics.get("low_confidence") for check in checks):
        warnings.append("Some checks have too few successful samples for confident timing conclusions.")
    if run.max_lag_ms > 100:
        warnings.append("Client scheduling delay was observed. Timing quality is qualified by overlapping request/stage intervals; raw measurements are retained. Its cause is not established.")
    if (config.max_requests is not None and run.budget_used >= config.max_requests
            and any(run.unfinished.values())):
        run.mark_request_limit(gateway_probe=all(
            checks <= SHARED_BASELINE_EXCLUDED_WORKLOADS for checks in run.unfinished.values()))
        warnings.append("Global request budget exhausted; unfinished checks remain inconclusive.")
    cancellation_options = config.test_options.get("cancellation")
    if ("cancellation" in config.checks and cancellation_options
            and cancellation_options.cancel_after_ms is not None):
        warnings.append("Legacy cancellation.cancel_after_ms does not schedule the disconnect; "
                        "cancel_after_chunks controls cancellation after useful answer chunks.")
    if run.pack_specs:
        warnings.append(CACHE_NOTE)
        if "correctness" in config.checks:
            repeat = LOAD_PASS if "load" in config.checks else repeat_pass_label(config.effective_check("correctness")["concurrency"])
            warnings.append(pack_schedule_note(repeat))
    observations = {"resources": {
                        "sampled_peak_rss_bytes": dict(sampler.peaks),
                        "rss_at_start_bytes": run.rss_at_start_bytes,
                        "sampled_peak_growth_bytes": {phase: max(0, value - run.rss_at_start_bytes)
                            if value is not None and run.rss_at_start_bytes is not None else None
                            for phase, value in sampler.peaks.items()},
                        "process_peak_rss_bytes": peak_rss_bytes(),
                        "memory_limit_bytes": config.max_memory_mb * 1024**2,
                        "memory_limit_reached": run.memory_limit_reached,
                        "memory_limit_stopped_run": bool(run.memory_interrupted_checks),
                        "memory_interrupted_checks": [{"target": target, "id": check}
                            for target, check in sorted(run.memory_interrupted_checks)],
                        "measurement_available": run.memory_measured,
                        "guardrail_active": bool(config.max_memory_mb and run.rss_at_start_bytes is not None),
                        "memory_measurement": "sampled process RSS" if run.memory_measured else "not measured on this platform",
                        "sampling": SAMPLING},
                    "targets": run.observations, "generator_max_lag_ms": round(run.max_lag_ms, 3),
                    "target_abort_reasons": target_abort_reasons,
                    "stop_cause": asdict(run.stop_cause) if run.stop_cause is not None else None,
                    "client_timing_health": run.timing_health.snapshot(),
                    "request_counts": {**run.request_counts(), "complete": outer_cancellation is None},
                    "request_limit_scopes": sorted(run.request_limit_scopes),
                    "concurrency_limit_scopes": sorted(run.concurrency_limit_scopes),
                    **({"duration_limit_scope": run.duration_limit_scope} if run.duration_limit_scope else {}),
                    **({"user_stop_scope": run.user_stop_scope} if run.user_stop_scope else {}),
                    "inference_duration_seconds": inference_duration,
                    **({"judging": judging_summary} if judging_summary is not None else {}),
                    "replica_coverage": [{"target": t.name, "route": t.route, "parent": t.parent,
                        "configured_url_tested": any(r.target == t.name for r in run.records),
                        "observed_models": sorted({r.observed_model for r in run.records if r.target == t.name and r.observed_model}),
                        "observed_backend_ids": sorted({r.backend_id for r in run.records if r.target == t.name and r.backend_id}),
                        "other_replicas": "unverified"} for t in config.targets]}
    from .reporting import connection_summary
    connection_failures = [message for target in config.targets if (message := connection_summary(
        [r for r in run.records if r.target == target.name], target.url))]
    if connection_failures:
        observations["summary"] = "; ".join(connection_failures)
    config_values = public_config.model_dump(mode="json")
    workload_identity, shared_workload_hash = build_workload_identity(config)
    fixture_values = {key: [spec.model_dump() for spec in specs] for key, specs in fixtures.items()}
    # An unused optional field must not invalidate existing baseline fingerprints.
    for specs in fixture_values.values():
        for spec in specs:
            if spec["request_timeout_seconds"] == config.request_timeout_seconds:
                spec["request_timeout_seconds"] = None
            for field, default in (("condition_id", None), ("cancel_after_chunks", None),
                                   ("expected_provided", False), ("rubric", None),
                                   ("tool_expectation", None), ("load_point", None),
                                   ("requested_input_tokens", None), ("requested_output_tokens", None)):
                if spec[field] == default:
                    del spec[field]
    manifest = {"config": config_values,
                "invocation": {"source": "python_api", "argv": None},
                "timing_measurement_version": 4,
                "outcome_counting_version": states.OUTCOME_COUNTING_VERSION,
                **({"gateway_access_workload_version": workload_identity["workload_versions"]["gateway_access"]}
                   if "gateway_access" in workload_identity["workload_versions"] else {}),
                **({"gateway_policy_workload_version": workload_identity["workload_versions"]["gateway_policy"]}
                   if "gateway_policy" in workload_identity["workload_versions"] else {}),
                **({"request_pack": pack_identity(config)} if run.pack_specs else {}),
                "workload_selection": {key: "selected" if key in public_config.checks else "not selected"
                                       for key in PUBLIC_CHECK_NAMES if key not in CORE_CHECKS},
                "effective_checks": {name: public_config.effective_check(name) for name in public_config.checks},
                "default_check_limits": {name: public_config.default_limit_fields(name) for name in public_config.checks},
                "effective_initial": public_config.effective_initial(),
                "fixture_pack": {"version": FIXTURE_VERSION, "custom": config.custom_fixtures,
                                 "custom_sha256": custom_hash,
                                 "builtin_sha256": (None if run.pack_specs and set(config.checks) <= {"load", "correctness"}
                                                    else fixture_hash(fixture_values)),
                                 "workload_fixture_sha256": fixture_hash(workload_identity), **shared_workload_hash},
                "run_location": {"hostname": socket.gethostname(), "system": platform.system(),
                                 "machine": platform.machine(), "python": platform.python_version()},
                "load_shape": {"overlap_models": config.overlap_models,
                               "target_request_quotas": run.quotas},
                "prerequisites": {name: scenarios for name, scenarios in {
                    "access": ["initial"], "serving": ["warm"],
                    "first_output": ["initial", "warm"],
                }.items() if name in config.checks},
                "scenario_counts": dict(counts),
                "measurement_definitions": {
                    "first_output_ms": "client-observed first non-whitespace answer or parsed tool delta; not server TTFT",
                    "generation_tokens_per_second": "difference in output token counts (cumulative server usage or streamed logprob tokens) / seconds between first and last answer-bearing client reads; client-observed estimate",
                    "aggregate": "valid completions or known output tokens / seconds from first dispatch to last completion within each scenario; includes errors in window",
                    "latency_ms": "client dispatch through protocol completion",
                    "workload_sizes": "character sizing is requested shape; server token usage is observed length",
                    "warmup": "initial and warm short requests only when required by selected checks or restart readiness; recovery uses its own matched baseline"}}
    memory_required_interrupted = any(check.required and (check.target, check.id)
                                     in run.memory_interrupted_checks for check in checks)
    verdict_reason = run.reason
    if run.stop_cause is not None and run.stop_cause.kind == states.STOP_KIND_REQUEST_BUDGET:
        unfinished = set().union(*run.unfinished.values())
        # A limit reached only during optional gateway work leaves the
        # completed shared checks eligible for baseline comparison.
        if not unfinished or (not gateway_identities_only(config.checks)
                              and unfinished <= SHARED_BASELINE_EXCLUDED_WORKLOADS):
            verdict_reason = None
    if run.stop_cause is not None and run.stop_cause.kind == states.STOP_KIND_MEMORY and not memory_required_interrupted:
        verdict_reason = None
    if outer_cancellation is not None and verdict_reason is None:
        verdict_reason = run.reason
    for check in checks:
        rc.check_reasons(check)
    report = RunReport(run_id=run_id, suite_version=__version__,
                     started_at=started_at, finished_at=_now(),
                     overall=overall_status(checks, verdict_reason or next(iter(target_abort_reasons.values()), None),
                                            memory_limit_interrupted=memory_required_interrupted), manifest=manifest, checks=checks,
                     requests=run.records, warnings=warnings, observations=observations,
                     abort_reason=verdict_reason, limits_reached=sorted(run.limits_reached))
    if outer_cancellation is not None:
        # Callers can send the partial report through the existing writer even
        # when asyncio.timeout converts this cancellation into TimeoutError.
        outer_cancellation.giraffe_report = report
    try:
        for row in gateway_conditions:
            run.emit_condition("condition_finished", row["condition"]["id"], row)
        run.emit("run_finished", **finished_fields(run.stop_cause, verdict_reason),
                 target_abort_reasons=target_abort_reasons)
    except Exception:
        if outer_cancellation is None:
            raise
        logging.getLogger(__name__).exception("Progress callback failed during run cancellation")
    if outer_cancellation is not None:
        raise outer_cancellation
    return report
