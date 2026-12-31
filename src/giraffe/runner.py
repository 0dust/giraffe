"""Bounded, shared-traffic acceptance suite for an existing inference endpoint."""

from __future__ import annotations

import asyncio
import logging
import math
import platform
import socket
import ssl
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Callable, Iterable

import httpx

from giraffe import clock

from . import __version__, host_memory, request_engine, states
from . import reason_codes as rc
from .answer_evaluation import (
    answer_overlap,
    bind_correctness_reassessment,
    correctness_preparation_failure,
    evaluate_answer_counts,
    evaluate_pack,
    pack_verdict,
    reply_overlap,
    select_answer_records,
)
from .check_catalog import CHECK_CATALOG
from .check_finalization import (
    apply_cancellation_unfinished,
    apply_client_errors,
    apply_interruptions,
    apply_preparation_blockers,
    bind_first_answer_inputs,
    blocked_before_checks,
)
from .check_verdicts import (
    REPEATED_TEXT_STEP,
    access_remedy,
    answer_failures,
    answer_remedy,
    cancellation_inconclusive_remedy,
    cancellation_section_prefix,
    capped_sentence,
    capped_unscored,
    concurrency_caveat,
    forbidden_fixtures,
    forbidden_sentence,
    forbidden_step,
    load_pass,
    mechanism_remedy,
    misses,
    misses_text,
    one_answer_remedy,
    parallel_remedy,
    remedy_engine,
    user_stop_summary,
)
from .client import LLMClient
from .conditions import (
    condition_aggregate,
    condition_for,
    scheduled_multi_user_window,
)
from .context_workload import execute_context
from .deployment import fixture_hash
from .first_answer import (
    REASSESSMENT_KEY,
    TIMING_MEASUREMENT_VERSION,
    evaluate_first_answer,
    first_answer_preparation_failure,
    first_answer_records,
)
from .first_request import MAX_ATTEMPTS, may_retry, server_answered
from .fixtures import (
    FIXTURE_VERSION,
    custom_fixture_snapshot,
    custom_fixtures_used,
    reasoning_budget,
    score_response,
)
from .fixtures import builtin_fixtures as _builtin_fixtures
from .identities import gateway_identities_only
from .local_tokenizer import TokenizerUnavailable
from .message_content import image_data, without_quoted_images
from .models import CHECK_NAMES as PUBLIC_CHECK_NAMES
from .models import (
    CORE_CHECKS,
    SHARED_BASELINE_EXCLUDED_WORKLOADS,
    CheckResult,
    Reason,
    _check_config,
    RequestRecord,
    RequestSpec,
    RunConfig,
    RunReport,
    Target,
    overall_status,
    required_concurrency,
)
from .models import INTERNAL_CHECK_NAMES as CHECK_NAMES
from .overlap import (
    overlap_flags,
    scheduling_delay_windows,
    solo_flags,
)
from .pack_results import (
    CACHE_NOTE,
    LOAD_PASS,
    pack_overlap_missing,
    pack_schedule_note,
    repeat_pass_label,
)
from .request_engine import _DispatchRefused as _DispatchRefused
from .request_engine import _InflightPeaks as _InflightPeaks
from .request_outcome import request_outcome
from .question_stack import question_images
from .request_pack import (
    pack_identity,
    pack_preview,
    pack_specs,
    restart_first_settings,
    restart_first_spec,
)
from .resources import SAMPLING, PhaseSampler, not_measured_host_memory, peak_rss_bytes
from .response_evaluation import (
    evaluate_access,
    evaluate_context,
    evaluate_generation,
    evaluate_serving,
    has_answer_mismatch_detail,
    initial_records,
    ordinary_check_records,
    ordinary_response_records,
)
from .response_evaluation import context_rejection as _context_rejection  # noqa: F401
from .response_evaluation import serving_failure as _serving_failure
from .response_evaluation import stress_scenario as _stress
from .response_plan import initial_response_batch, response_batches
from .response_workload import execute_batch, response_specs
from .stats import cannot_meet_correctness as _cannot_meet_correctness  # noqa: F401
from .stats import percentile as percentile
from .stats import request_stats as _stats
from .stop_cause import StopCause as StopCause
from .stop_cause import StopSignal
from .stop_cause import cause_of as cause_of
from .stop_cause import finished_fields as finished_fields
from .stop_cause import latch_cause as latch_cause
from .stop_cause import stop_kind_of as stop_kind_of
from .stop_cause import stopping_fields as stopping_fields
from .timeout_warning import TimeoutWatch, format_timeout_warning
from .timing import (
    TimingHealth,
    configured_metrics,
    exceeded_unfinished,
    qualified_violations,
    run_quality,
)
from .timing import missing_timing as _missing_timing
from .timing import timing_violations as _timing_violations
from .transport import inference_header_bindings

logger = logging.getLogger(__name__)
# A context-local sink lets web runs persist evidence without changing request()
# or sharing a writer between concurrent CLI invocations.
record_sink = ContextVar("giraffe_record_sink", default=lambda record: None)
stop_cause_sink = ContextVar("giraffe_stop_cause_sink", default=lambda cause: None)
request_counts_sink = ContextVar("giraffe_request_counts_sink", default=None)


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
    if "prefill" in config.checks and config.prefill:
        versions["prefill"] = WORKLOAD_VERSIONS["prefill"]
    if "consistency" in config.checks and config.consistency and config.consistency.logprobs is None:
        versions["consistency"] = WORKLOAD_VERSIONS["consistency"]
    workload_identity = {"workload_versions": versions, "settings": workload_settings}
    if "cancellation" in config.checks:
        from .cancellation_recipe import probe_runtime

        versions["cancellation"] = WORKLOAD_VERSIONS["cancellation"]
        workload_identity["server_stop_targets"] = {
            target.name: runtime for target in config.targets
            if (runtime := probe_runtime(config, target)) is not None
        }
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
    if "prefill" in workload_settings or SHARED_BASELINE_EXCLUDED_WORKLOADS.intersection(workload_settings):
        shared_settings = {key: value for key, value in workload_settings.items()
                           if key not in SHARED_BASELINE_EXCLUDED_WORKLOADS}
        if "prefill" in shared_settings:
            shared_settings["prefill"] = {key: value for key, value in shared_settings["prefill"].items()
                                          if key != "input_tokens"}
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


def model_identity_warnings(config: RunConfig, records: list[RequestRecord], *, every_name: bool = False) -> list[str]:
    """Warn about reported models that weren't requested. ``every_name`` includes names that a later stream event
    replaced, which saved records don't keep."""
    warnings = []
    for target in config.targets:
        observed = sorted({name for r in records if r.target == target.name
                           for name in (r._observed_models if every_name else {r.observed_model})
                           if name and name != target.model})
        if observed:
            warnings.append(f"Target {target.name} requested model {target.model!r}, but responses reported "
                            + ", ".join(repr(name[:256]) for name in observed[:8])
                            + ". Model aliases may differ; verify the served model.")
    return warnings


def _ordinary_rate_limit_scope(scenario: str) -> bool:
    return (not _stress(scenario) and not scenario.startswith(("scale_down_", "backend_cancel_"))
            and scenario not in {"readiness", "performance_evidence_probe", "deadline_probe", "pack_loaded"})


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


def builtin_fixtures(config):
    """Keep timeout provenance with fixtures at their effective config boundary."""
    fixtures = _builtin_fixtures(config)
    check = config._request_timeout_check
    return {key: [spec.model_copy(update={"deadline_source": "check" if check else "run",
                                         "timeout_check": check}) for spec in specs]
            for key, specs in fixtures.items()}


def latch_report_cancellation(report, kind: str = states.STOP_KIND_CANCELLED, *, replace_soft: bool = True) -> StopCause:
    """Apply the cancellation fallback through the same first-wins table."""
    cause = latch_cause(cause_of(report), kind, replace_soft=replace_soft)
    report.observations["stop_cause"] = asdict(cause)
    report.abort_reason = cause.text
    return cause


class _Run:
    _stress = staticmethod(_stress)
    _ordinary_rate_limit_scope = staticmethod(_ordinary_rate_limit_scope)
    _scenario_checks = staticmethod(_scenario_checks)
    _request_failed = staticmethod(_request_failed)
    _reasoning_budget = staticmethod(_reasoning_budget)
    _spec = staticmethod(_spec)
    _now = staticmethod(_now)

    @staticmethod
    def _score_request(spec, record):
        return score_response(spec, record)

    def _request_check_ids(self, spec):
        stress = self._stress(spec.scenario)
        return [name for name in spec.check_ids if name in self.config.checks
                and (not stress or name not in {"access", "serving", "first_output", "generation"})
                and (name != "generation" or spec.scenario == "generation")]

    def _account_request_failure(self, record, scenario, *, readiness, intentional, budget_only):
        if request_outcome(record) == "not_dispatched" and not readiness:
            # Input failures consume the error stop budget, not server error rates.
            self.errors += 1
        if _serving_failure(record, scenario) and not readiness and not intentional and not budget_only:
            if record.http_status != 429:
                self.errors += 1
            checks = [name for name in ("access", "serving", "first_output") if name in self.config.checks]
            record.check_ids = list(dict.fromkeys([*record.check_ids, *checks]))

    @staticmethod
    def _is_gateway_probe(spec):
        return (spec.identity is not None and bool(spec.check_ids)
                and SHARED_BASELINE_EXCLUDED_WORKLOADS.issuperset(spec.check_ids))

    def __init__(self, config: RunConfig, progress, stop_event):
        self.config = config
        self.response_batches = {batch.scenario: batch for batch in response_batches(config)}
        self.pack_specs = pack_specs(config)
        self.load_custom_specs: list[RequestSpec] = []
        self.custom_sha256: str | None = None
        if custom_fixtures_used(config):
            self.load_custom_specs, self.custom_sha256 = custom_fixture_snapshot(config.custom_fixtures)
        self.restart_first = restart_first_spec(config) if config.restart_target else None
        questions = [spec for spec in (*self.pack_specs, *self.load_custom_specs, self.restart_first)
                     if spec and question_images(spec.messages)]
        self.images = image_data(message for spec in questions for message in spec.messages)
        for spec in questions:
            spec.prepare_images()
        self.progress = progress
        self.stop = stop_event or StopSignal()
        # After the questions are prepared: large images can take seconds, which no timing or limit may include.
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
        self.ollama_targets: set[str] = set()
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
        # Targets denied a request because their share of the budget was used up, before any other stop.
        self.budget_refused_targets: set[str] = set()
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
        # Store the restart cause alongside its observation.
        self.restart_reasons = {}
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
        self.placement_named: dict[str, dict[str, set[str]]] = {}
        self.runtime_facts: dict[str, dict[str, list]] = {t.name: {"start": [], "end": []} for t in config.targets
                                                          if t.deployment.expected_placement}
        self.unfinished = defaultdict(set)
        self.session_stop_codes: dict[str, str] = {}
        self.observations = {t.name: {
                                     "restart": None, "metrics": []}
                             for t in config.targets}
        self.active = Counter()
        self.peak = Counter()
        self.max_lag_ms = 0.0
        self.timing_health = TimingHealth(self.start)
        self.inflight = _InflightPeaks()
        self.host_tracker = None
        self.host_requests_cut_by_cancellation = Counter()
        self.suite_cancel_requested = None
        self.conditions = {}
        from .conditions import planned_conditions
        self.planned_condition_ids = {(row["target"], row["condition_id"])
                                      for row in planned_conditions(config, _response=self.response_batches)}
        from .planning import count_plan
        self.request_plan_rows = count_plan(config, _response=self.response_batches)["rows"]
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
        return self.stop_cause.scope if self.reason in states.STOP_REQUEST_REASONS else None

    def _latch_stop(self, kind: str, text: str | None = None, *, scope: str | None = None,
                    replace_soft: bool = True) -> bool:
        cause = latch_cause(self.stop_cause, kind, text, scope, replace_soft=replace_soft)
        if cause is self.stop_cause:
            return False
        self.stop_cause = cause
        self.stop_cause_sink(asdict(cause))
        return True

    def _latch_requested_stop(self) -> bool:
        """Latch the stop somebody asked for; only our own signal says who, so a caller's event means the user."""
        kind = self.stop.kind if isinstance(self.stop, StopSignal) else None
        return self.stop.is_set() and self._latch_stop(kind or states.STOP_KIND_USER,
                                                       replace_soft=not self.inference_finished)

    def externally_cut_host_requests(self) -> dict[str, int]:
        if self.stop_cause is not None and self.stop_cause.kind == states.STOP_KIND_CANCELLED:
            return self.host_requests_cut_by_cancellation
        return {}

    def _publish_request_counts(self):
        return request_engine.publish_request_counts(self)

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

    def _request_condition(self, target, spec, request_parameters):
        scenario = spec.condition_id or spec.scenario
        condition = self._condition(target.name, scenario, spec.workload, request_parameters=request_parameters)
        condition_id = (condition["condition"]["id"] if condition is not None else
                        condition_for(scenario, spec.workload, self.config)["id"])
        if condition is None or condition["status"] != "running":
            condition = self.start_condition(target.name, scenario, spec.workload, request_parameters=request_parameters)
        return condition, condition_id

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
                  **{k: v for k, v in row.items()
                     if k not in {"target", "completed", "sent", "load_workload_summary"}})

    def condition_reason(self, target, fallback=states.CONDITION_STOP_EARLY):
        reason = getattr(self, "reason", None)
        stop_kind = states.STOP_REASON_KIND.get(reason)
        # The event and the clock speak only until a hard cause is latched.
        undecided = reason is None or stop_kind in states.STOP_SOFT_KINDS
        if (stop_kind in {states.STOP_KIND_USER, states.STOP_KIND_SHUTDOWN, states.STOP_KIND_CANCELLED}
                or undecided and self.stop.is_set()):
            return states.CONDITION_STOP_RUN
        if stop_kind == states.STOP_KIND_DURATION or undecided and clock.monotonic() >= self.deadline:
            return states.CONDITION_STOP_TIME_LIMIT
        if self.remaining(target) == 0 or stop_kind == states.STOP_KIND_REQUEST_BUDGET:
            return states.CONDITION_STOP_REQUEST_BUDGET
        return fallback

    def finish_condition(self, target, scenario, workload=None, reason=None, load_point_result=None, *,
                         verdict=None, load_workload_summary=None):
        key = (target, condition_for(scenario, workload or {}, self.config)["id"])
        row = self.conditions.get(key)
        if row is None:
            return
        row["not_sent"] = max(0, row["planned"] - row["sent"]) if row["planned"] is not None else None
        reason = reason or row["reason"]
        not_started = row["planned"] is not None and row["started"] < row["planned"]
        row["reason"] = reason or (self.condition_reason(target) if not_started else None)
        row["status"] = "finished"
        if load_point_result is not None:
            row["load_point_result"] = dict(load_point_result)
        if load_workload_summary is not None:
            row["load_workload_summary"] = load_workload_summary
        if verdict is not None:
            row["condition_verdict"] = verdict
        elif scheduled_multi_user_window(scenario) or scenario in SHARED_BASELINE_EXCLUDED_WORKLOADS:
            # Scheduled windows and gateway probes need evidence qualification
            # after request dispatch finishes.
            row["condition_verdict"] = row.get("condition_verdict") or "pending"
        self.emit_condition("condition_finished", scenario, row)

    def note_sent(self, target: str, exempt_reason: str | None = None) -> None:
        return request_engine.note_sent(self, target, exempt_reason)

    def sent_total(self, *, charged: bool = False) -> int:
        return request_engine.sent_total(self, charged=charged)

    def request_counts(self, *, saved_counts=None) -> dict:
        return request_engine.request_counts(self, saved_counts=saved_counts)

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
        return request_engine.memory_sample(self, rss, unfinished)

    def stop_reason(self, target: str | None = None) -> str | None:
        return request_engine.stop_reason(self, target)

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
        if kind in {states.STOP_KIND_SHUTDOWN, states.STOP_KIND_CANCELLED, states.STOP_KIND_RATE_LIMIT}:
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
        """Read the target's stop kind, giving its own endpoint abort precedence."""
        if self.endpoint_health[target]["abort_reason"]:
            return states.STOP_KIND_ENDPOINTS_UNRESPONSIVE
        return self.stop_cause.kind if self.stop_cause is not None else "none"

    def failed_restart_reasons(self, target: str) -> list:
        """restart_not_ready, then the recorded cause; empty unless this target's restart failed."""
        cause = self.restart_reasons.get(target)
        return rc.lead(rc.reason("restart_not_ready"), [cause]) if cause is not None else []

    def refusal_reason(self, target: str):
        """The reason form of ``not allowed(target)``, read after ``allowed()`` (which latches the budget stop)."""
        halt = self.halt_reason(target)
        if halt is not None:
            return halt
        return rc.reason("budget_limited") if self.remaining(target) == 0 else None

    def _check_endpoint_watchdog(self, target):
        return request_engine.check_endpoint_watchdog(self, target)

    def retire_endpoint_watchdog(self, target):
        return request_engine.retire_endpoint_watchdog(self, target)

    def endpoint_attempt(self, target):
        return request_engine.endpoint_attempt(self, target)

    def endpoint_response(self, target):
        return request_engine.endpoint_response(self, target)

    def observe_http_status(self, target: str, status: int, retry_after: float | None, *, count_toward_stop: bool) -> None:
        return request_engine.observe_http_status(self, target, status, retry_after, count_toward_stop=count_toward_stop)

    async def wait_for_rate_limit(self, target: str, deadline: float, *, scheduled: bool = False) -> bool:
        return await request_engine.wait_for_rate_limit(self, target, deadline, scheduled=scheduled)

    def endpoint_failure(self, target, record_id=None):
        return request_engine.endpoint_failure(self, target, record_id)

    def remaining(self, target: str) -> int | None:
        return request_engine.remaining(self, target)

    def mark_request_limit(self, *, gateway_probe: bool = False) -> None:
        return request_engine.mark_request_limit(self, gateway_probe=gateway_probe)

    def allowed(self, target: str, *, gateway_probe: bool = False) -> bool:
        return request_engine.allowed(self, target, gateway_probe=gateway_probe)

    def reserve_offer(self, target: str, *, gateway_probe: bool = False) -> bool:
        return request_engine.reserve_offer(self, target, gateway_probe=gateway_probe)

    def refund_offer(self, target: str) -> None:
        return request_engine.refund_offer(self, target)

    def drop_offer(self, target: str, scenario: str):
        return request_engine.drop_offer(self, target, scenario)

    def try_acquire_slot(self) -> bool:
        return request_engine.try_acquire_slot(self)

    def release_slot(self) -> None:
        return request_engine.release_slot(self)

    def slot(self, reserved: bool, deadline: float | None = None, cooldown_target: str | None = None,
                   *, gateway_probe: bool = False):
        return request_engine.slot(self, reserved, deadline, cooldown_target, gateway_probe=gateway_probe)

    def timeout_origin(self, spec):
        return request_engine.timeout_origin(self, spec)

    def _observe_placement(self, target, record):
        """Read placement once, beside the workload, after the target's first successful inference."""
        if target.name in self.placement_tasks or request_outcome(record) != "ok":
            return
        from .deployment import model_placement
        self.placement_tasks[target.name] = asyncio.create_task(
            model_placement(target, self.config, deadline=self.deadline, stop=self.stop,
                            **({"named": self.placement_named.setdefault(target.name, {})}
                               if target.deployment.expected_placement else {})))

    async def request(self, target, client, spec, event=None, on_start=None, timeout_override=None,
                      *, slot_reserved=False, budget_reserved=False, deadline_override=None,
                      admission_deadline=None, prepared_admission=False, admission_check=None,
                      on_preparation_failure=None, budget_exemption: str | None = None, evaluate_record=None,
                      finalize_record=None, request_parameters=None, lifecycle_observer=None):
        return await request_engine.request(
            self, target, client, spec, event, on_start, timeout_override,
            slot_reserved=slot_reserved, budget_reserved=budget_reserved, deadline_override=deadline_override,
            admission_deadline=admission_deadline, prepared_admission=prepared_admission,
            admission_check=admission_check, on_preparation_failure=on_preparation_failure,
            budget_exemption=budget_exemption, evaluate_record=evaluate_record, finalize_record=finalize_record,
            request_parameters=request_parameters, lifecycle_observer=lifecycle_observer, score=self._score_request,
        )

    async def group(self, target, client, specs, scenario, count=None, concurrency=1, checks=()):
        return await request_engine.group(self, target, client, specs, scenario, count, concurrency, checks)

    async def monitor(self, tasks):
        return await request_engine.monitor(self, tasks)


async def _restart(run: _Run, target: Target) -> bool:
    if run.config.restart_target != target.name:
        return True
    observation = {"requested": True, "status": states.RESTART_BLOCKED, "readiness_ms": None,
                   "coverage": "Only this configured hook; individual backend restart unverified"}
    if run.config.restart_first_case is not None:
        observation["first_request"] = {"case_id": run.config.restart_first_case, "model_residency": None}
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


def _gpu_snapshot(snapshot):
    from giraffe.telemetry import GPU_FAMILIES, gpu_sample_usable

    samples = [s for s in snapshot.get("samples", []) if s["family"] in GPU_FAMILIES]
    families = {s["family"] for s in samples if gpu_sample_usable(s)}
    # Clock-event rows are rolling counts kept outside samples; publishing them makes throttling available.
    if snapshot.get("gpu_clock_counts"):
        families.add("throttling")
    return {**snapshot, "samples": samples, "unavailable": sorted(GPU_FAMILIES - families)}


def _gpu_scraped(snapshot):
    from giraffe.telemetry import gpu_sample_usable

    return snapshot.get("status") == states.TELEMETRY_AVAILABLE and any(
        gpu_sample_usable(sample) for sample in snapshot.get("samples", []))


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
    # Target cleanup contains exceptions, so carry strict reason failures to test teardown.
    if isinstance(exc, rc.ReasonViolation):
        states.STRICT_VIOLATIONS.append(str(exc))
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
                    **({"run_start": run.start} if "scale_down" in config.checks else {}),
                    **({"runtime_facts": run.runtime_facts[target.name]["start"]} if target.name in run.runtime_facts else {}))
        run.observations[target.name]["deployment"]["model_residency"] = {
            states.RESIDENCY_BEFORE_PREPARATION: run.preparation_residency.get(target.name, deployment.unknown_residency(target, "Initial observation unavailable.")),
            states.RESIDENCY_AFTER_PREPARATION: deployment.unknown_residency(target, "Preparation did not reach the second observation."),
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
            client.images = run.images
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
            initial_batch = run.response_batches.get("initial")
            if initial_batch or restart:
                initial_batch = initial_batch if initial_batch is not None else initial_response_batch(config)
                if restart and restart["status"] == states.RESTART_HOOK_COMPLETED:
                    readiness_end = clock.monotonic() + config.readiness_timeout_seconds
                    ready_deadline = min(run.deadline, readiness_end)
                    run_deadline_bound = run.deadline <= readiness_end
                    backoff = .1
                    initial = []
                    restart["health_polls"] = []
                    ended = "time"  # which exit ended readiness: time, stop, or the probe's record
                    record = None
                    chosen = run.restart_first
                    attempts = 0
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
                            if chosen is not None and not attempts:
                                # The only evidence that the model was unloaded: read just before the first inference.
                                restart["first_request"]["model_residency"] = await deployment.model_residency(
                                    target, config, deadline=ready_deadline, stop=run.stop)
                            attempts += 1
                            spec = chosen or response_specs(config, initial_batch)[0]
                            probe = _spec(spec, states.SETUP_PROBE_READINESS).model_copy(update={"check_ids": []})
                            record = await run.request(target, client, probe, deadline_override=ready_deadline,
                                                       budget_exemption=states.REQUEST_BUDGET_EXEMPTION_RESTART_READINESS)
                            answered = (server_answered(record) if chosen is not None
                                        else record is not None and request_outcome(record) == "ok")
                            if answered:
                                record.check_ids = [name for name in ("access", "serving", "first_output")
                                                    if name in enabled]
                                initial = [record]
                            if chosen is None or initial or attempts == MAX_ATTEMPTS or not may_retry(record):
                                ended = "probe"
                                break
                        await asyncio.sleep(min(backoff, max(0, ready_deadline-clock.monotonic())))
                        backoff = min(5, backoff * 2)
                    restart["status"] = states.RESTART_READY if initial else states.RESTART_BLOCKED
                    restart["readiness_ms"] = round((clock.monotonic()-restart.pop("started_monotonic"))*1000, 3)
                    if restart["status"] == states.RESTART_BLOCKED:
                        restart["reason"] = "No successful inference within readiness budget"
                        run.stop_reason(target.name)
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
                    await execute_batch(run, target, client, initial_batch)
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
            run.observations[target.name]["deployment"]["model_residency"][states.RESIDENCY_AFTER_PREPARATION] = (
                await deployment.model_residency(target, config, deadline=run.deadline, stop=run.stop))
            if warm_batch := run.response_batches.get("warm"):
                await execute_batch(run, target, client, warm_batch)
            run.finish_checks(target.name, {"serving", "first_output"})
            if generation_batch := run.response_batches.get("generation"):
                await execute_batch(run, target, client, generation_batch)
            run.finish_checks(target.name, {"generation"})
            if "context" in enabled:
                effective = _check_config(config, "context")
                await execute_context(run, target, client, effective, builtin_fixtures=builtin_fixtures)
            run.finish_checks(target.name, {"context"})
            from .answer_workload import run_answer_checks
            await run_answer_checks(run, target, client, enabled, fixtures["correctness"],
                                    resolve_check=_check_config, builtin_fixtures=builtin_fixtures)
            if "cancellation" in enabled:
                effective = _check_config(config, "cancellation")
                options = config.effective_check("cancellation")
                from .stress_workload import execute_cancellation
                await execute_cancellation(run, target, client, effective, options, builtin_fixtures=builtin_fixtures)
            run.finish_checks(target.name, {"cancellation"})
            if "recovery" in enabled:
                effective = _check_config(config, "recovery")
                from .stress_workload import execute_recovery, prepare_recovery
                probe_specs, later_reserve, has_later_work = prepare_recovery(
                    run, target, effective, builtin_fixtures=builtin_fixtures)
                if "cancellation" in enabled and not run.stop_reason(target.name):
                    cleanup = config.effective_check("cancellation")["cleanup_seconds"]
                    await asyncio.sleep(max(0, min(5, cleanup, run.deadline - clock.monotonic())))
                await execute_recovery(run, target, client, effective, probe_specs, later_reserve, has_later_work)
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
                    **({"run_start": run.start} if "scale_down" in config.checks else {}),
                    **({"runtime_facts": run.runtime_facts[target.name]["end"]} if target.name in run.runtime_facts else {}))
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
        run.gateway_attribution_reasons[target.name] = (
            run.failed_restart_reasons(target.name) or [rc.reason("restart_not_ready")])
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


def _pack_results(run: _Run, target: Target) -> tuple[dict, list[Reason]]:
    return evaluate_pack(
        [record for record in run.records if record.target == target.name],
        run.pack_specs, _check_config(run.config, "correctness").limits,
        run.config.effective_check("correctness")["concurrency"], scheduling_delay_windows(run),
        preview=pack_preview(run.config), use_load="load" in run.config.checks, request_stats=_stats,
    )


def _bind_correctness(run, check: CheckResult, timing_health: dict, target_abort_reasons: dict,
                      *, unfinished_at_evaluation: bool) -> None:
    records = [record for record in run.records if record.target == check.target]
    config = run.config
    restart = run.observations[check.target]["restart"]
    abort = target_abort_reasons.get(check.target)
    unfinished = "correctness" in run.unfinished[check.target]
    effective = config.effective_check("correctness")
    bind_correctness_reassessment(check, run_id=run.run_id, target_records=records, limits=effective["limits"],
        health=timing_health, retention=config.retention, stream=config.stream,
        concurrency=effective["concurrency"], parallelism_requested=config.parallelism_requested("correctness"),
        unfinished_at_evaluation=unfinished_at_evaluation, facts={
            "unfinished": unfinished,
            "unfinished_cause": (abort or run.reason) if unfinished else None,
            "restart_blocker": (restart.get("reason", "Restart readiness unavailable")
                                if restart and restart["status"] == states.RESTART_BLOCKED else None),
            "client_error": run.observations[check.target].get("client_error"),
            "preparation_failure": correctness_preparation_failure(records),
            "memory_interruption": (run.reason + ". This check was interrupted."
                                    if (check.target, check.id) in run.memory_interrupted_checks else None),
            "target_abort": abort + ". This check was interrupted." if abort else None,
        })


def _checks(run: _Run, target: Target) -> list[CheckResult]:
    config = run.config
    all_records = [r for r in run.records if r.target == target.name]
    ordinary = ordinary_response_records(all_records)
    observations = run.observations[target.name]
    restart = observations["restart"]
    restart_summary = (restart.get("reason", "Restart readiness unavailable")
                       if restart and restart["status"] == states.RESTART_BLOCKED else None)
    restart_reason = None
    if restart_summary is not None:
        if "reason" in restart:
            restart_reason = run.restart_reasons.get(target.name)
        elif (run.endpoint_health[target.name]["abort_reason"]
              or run.stop_cause is not None and run.stop_cause.kind not in states.STOP_SOFT_KINDS):
            # The restart was interrupted before it could report its own cause.
            restart_reason = run.halt_reason(target.name)
        else:
            restart_reason = rc.reason("restart_not_ready")
    client_error = observations.get("client_error")
    client_reason = run.client_error_reasons.get(target.name) if client_error else None
    result = []
    warm = [r for r in ordinary if r.scenario == "warm"]
    for check_id in CORE_CHECKS:
        family = CHECK_CATALOG[check_id].evaluation_family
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
        if family == "answers":
            records = select_answer_records(check_id, all_records, pack_active=bool(run.pack_specs))
            if check_id == "correctness" and run.pack_specs:
                limits = limits.model_copy(update={"min_samples": 1})
        elif check_id == "cancellation":
            records = [r for r in all_records if check_id in r.check_ids]
        elif check_id == "first_output":
            records = first_answer_records(all_records)
        else:
            records = ordinary_check_records(ordinary, check_id)
        evidence_ids = [r.id for r in records]
        metrics = _stats(records, separate_rate_limits=check_id == "serving")
        status, summary, why = "pass", "Observed requests met configured checks.", []
        caveat = detail = None
        timing_records = records
        if check_id == "recovery":
            timing_records = [r for r in records if r.scenario in {"recovery_baseline", "recovery"}]
        quality = run_quality(run, timing_records, target.name, configured_metrics(limits, check_id))
        if check_id in {"first_output", "generation", "recovery"}:
            metrics["timing_quality"] = quality
        if check_id not in config.checks:
            status, summary, why = "skipped", "Not selected for this run.", [rc.reason("not_selected")]
        elif check_id == "first_output":
            unfinished = check_id in run.unfinished[target.name]
            status, summary, assessment, why = evaluate_first_answer(
                records, limits, quality, unfinished=unfinished, restart_blocker=restart_summary,
                client_error=client_error, blocker_reason=restart_reason if restart_summary else client_reason)
            metrics.update(assessment)
            if "measured_gap_samples" in assessment:
                metrics["initial"] = _stats(initial_records(ordinary))
            metrics[REASSESSMENT_KEY] = {"reason": summary, "completion": {
                "unfinished": unfinished, "unfinished_cause": run.reason if unfinished else None,
                "restart_blocker": restart_summary, "client_error": client_error,
                "preparation_failure": first_answer_preparation_failure(all_records),
            }}
        elif restart_summary:
            status, summary, why = "blocked", restart_summary, rc.lead(restart_reason, [])
        elif client_error:
            status, summary, why = "blocked", client_error, rc.lead(client_reason, [])
        elif check_id == "gpu":
            from .telemetry import assess_gpu
            metrics, status, summary, why = assess_gpu(observations["metrics"], config.metrics_max_age_seconds,
                gpu_count=target.deployment.hardware.get("gpu_count"),
                gpu_max_temperature_c=limits.gpu_max_temperature_c)
            window = observations.get("gpu_observation_window")
            metrics["observation_window"] = window
            if window and not window["complete"] and status != "fail" and metrics["gpu_samples_seen"]:
                status, summary = "inconclusive", ("GPU end scrape did not return fresh device samples; the observation window is incomplete."
                    if window.get("end_scrape_fresh") is False else "GPU observation window shorter than exporter refresh.")
                why = [rc.reason("gpu_observation_window_incomplete", end_scrape_fresh=False,
                                 window_seconds=float(window["elapsed_seconds"]))
                       if window.get("end_scrape_fresh") is False else
                       rc.reason("gpu_observation_window_incomplete", window_seconds=float(window["elapsed_seconds"]))]
        elif family == "context":
            status, summary, metrics, detail, why = evaluate_context(
                records, limits, stats=metrics, context_limit=config.context_limit,
                max_output_tokens=config.max_output_tokens, calibration=observations.get("context_calibration"),
                unfinished=check_id in run.unfinished[target.name])
        elif not records:
            status, summary, why = ("inconclusive", "No applicable requests completed within the run budget.",
                                    [rc.reason("no_applicable_requests_completed")])
            if check_id in run.unfinished[target.name]:
                metrics["reason_code"] = "unfinished"
                why = [rc.reason("unfinished")]
        elif check_id == "access":
            status, summary, metrics, why = evaluate_access(records, url=target.url, stats=metrics)
        elif check_id == "serving":
            status, summary, metrics, why = evaluate_serving(
                records, limits, stream=config.stream, unfinished=check_id in run.unfinished[target.name], stats=metrics)
        elif check_id == "generation":
            status, summary, metrics, why = evaluate_generation(
                records, limits, quality, initial=initial_records(ordinary), stats=metrics)
        elif family == "answers":
            pack_active = bool(run.pack_specs)
            concurrency_evidence = (answer_overlap(records, all_records, run.timing_health.snapshot())
                                    if not pack_active else 0)
            status, summary, assessed, why = evaluate_answer_counts(
                metrics, limits, concurrency=config.concurrency, stream=config.stream,
                parallelism_requested=run.config.parallelism_requested(check_id),
                evidenced_overlap=concurrency_evidence, unfinished=False,
                restart_blocker=None, client_error=None, pack_active=pack_active,
                scoring_disabled=check_id == "correctness" and not all(spec.answer_checked for spec in run.pack_specs),
            )
            replies = reply_overlap([r for r in records if r.scenario == "pack_loaded"] if pack_active else records,
                                    config.concurrency, scheduling_delay_windows(run))
            if replies and check_id == "correctness":
                # A concurrency caveat already states the limit and the finding.
                metrics["reply_overlap"] = {key: value for key, value in replies.items()
                                            if key != "text" or "concurrency_evidence" not in assessed}
            metrics.update(assessed)
            metrics["fixtures"] = sorted({r.fixture_id for r in records})
            if status == "fail":
                metrics["answer_misses"] = misses(records)
                # capped_sentence counts the cut-off replies; naming them here too would repeat it.
                shown = misses([r for r in records if not capped_unscored(r)])
                summary = summary.removesuffix(".") + "; " + misses_text(shown) + "."
                detail = "" if pack_active else _concurrency_role(run, metrics, records, warm, all_records)
            if "concurrency_evidence" in metrics:
                caveat = concurrency_caveat(metrics, config.stream, remedy_engine(run, target), overlap=replies)
        elif check_id == "cancellation":
            from .stress_evaluation import evaluate_cancellation
            options = run.config.effective_check("cancellation")
            status, summary, metrics, detail, why, warm_evidence_ids = evaluate_cancellation(
                records,
                [r for r in all_records if r.scenario == "client_cancel"],
                [r for r in all_records if r.scenario == "client_deadline"],
                metrics, stream=config.stream,
                cancel_after_chunks=options["cancel_after_chunks"],
                planned_samples=config.samples,
                backend=observations.get("backend_cancellation", {
                    "reason": "not_run", "attempted": 0, "probes": []}),
                deadline_probe_ms=observations.get("deadline_probe_ms"),
                warm=warm,
            )
            evidence_ids = list(dict.fromkeys([*evidence_ids, *warm_evidence_ids]))
        elif check_id == "recovery":
            from .stress_evaluation import evaluate_recovery
            status, summary, metrics, detail, why = evaluate_recovery(
                records, metrics, config, quality,
                sustained_budget=observations.get("sustained_budget"),
                sustained_completion=observations.get("sustained_completion"),
                sustained_complete=observations.get("sustained_complete"), warm=warm,
            )
        if run.pack_specs and check_id == "correctness" and check_id in run.config.checks:
            pack, control_reasons = _pack_results(run, target)
            metrics["request_pack"] = pack
            status, summary, why = pack_verdict(status, summary, pack, why, control_reasons, stream=config.stream)
        if family in {"answers", "context"} and status in {"fail", "inconclusive"}:
            summary += capped_sentence(records)
        unfinished = check_id in run.unfinished[target.name]
        if check_id == "cancellation":
            if unfinished and "cancellation_results" in metrics:
                status, summary, why = apply_cancellation_unfinished(status, summary, metrics, why)
        elif unfinished and status == "pass":
            status, summary, why = ("inconclusive", "This check was unfinished when a run budget or stop condition was reached.",
                                    [rc.reason("unfinished")])
            metrics["reason_code"] = "unfinished"
        if metrics.get("completed", 0) < limits.min_samples and status not in {"skipped", "blocked"}:
            metrics["low_confidence"] = True
        result.append(CheckResult(id=check_id, target=target.name, title=title, status=status,
                                  required=not optional and check_id in config.checks,
                                  summary=summary, caveat=caveat, detail=detail, metrics=metrics,
                                  evidence_ids=evidence_ids, reasons=why))
    from giraffe.workloads import results
    workload_results = results(run, target, _stats, _timing_violations, _missing_timing)
    for check in workload_results:
        if check.id == "consistency" and check.status == "inconclusive" and "logprobs" in check.metrics:
            reasons = dict.fromkeys(reason for row in check.metrics["logprobs"]["conditions"] for reason in row["coverage_reasons"])
            check.summary += "".join(" " + reason[:1].upper() + reason[1:].rstrip(".") + "."
                                     for reason in reasons if reason.lower().rstrip(".") not in check.summary.lower())
    checks = result + workload_results
    _finalize_target_checks(run, target, checks, all_records)
    return checks


def _finalize_target_checks(run: _Run, target: Target, checks: list[CheckResult],
                            all_records: list[RequestRecord]) -> None:
    from .reporting import connection_error_classes, connection_summary
    budget = getattr(run, "verdict_budget_guidance", None) or _budget_guidance(run.config)
    disconnected = connection_summary(all_records, target.url)
    stop_kind = states.STOP_REASON_KIND.get(getattr(run, "reason", None))
    for check in checks:
        prefix = ""
        copy_note = ""
        if check.id == "cancellation" and "cancellation_results" in check.metrics:
            prefix = cancellation_section_prefix(check.metrics)
            answer = check.metrics["cancellation_results"]["answer"]
            if check.status in {"pass", "inconclusive"} and answer.get("copy_cause"):
                label = answer["label"]
                copy_note = f" Follow-up answer: {label[:1].lower() + label[1:]}."
                check.detail = answer["summary"]
        if check.status not in states.PROBLEM_STATUSES:
            check.summary = prefix + check.summary + copy_note
            continue
        config = _check_config(run.config, check.id)
        if check.finding_summary is None:
            check.finding_summary = prefix + check.summary + copy_note
        evidence = set(check.evidence_ids)
        records = [r for r in all_records if r.id in evidence]
        if check.id == "cancellation":
            # Warm evidence explains answer attribution. Guidance uses only cancellation's own requests.
            records = [r for r in records if check.id in r.check_ids]
        interrupted = (check.id in run.unfinished[target.name] and check.status == "inconclusive"
                       and check.metrics.get("reason_code") in {"unfinished", "cancelled", "run_stopped",
                                                               "budget_limited", "time_limited"})
        stopped_short_of_samples = (check.id in run.unfinished[target.name] and check.status == "inconclusive"
                                    and check.metrics.get("reason_code") == "insufficient_timing_samples")
        if (interrupted or stopped_short_of_samples) and stop_kind in {states.STOP_KIND_USER, states.STOP_KIND_SHUTDOWN}:
            from .planning import count_plan
            plan = count_plan(run.config)
            planned = plan["planned_total"]
            if planned is None:
                planned = run.config.max_requests
            check.summary = user_stop_summary(
                len(run.records), planned,
                "Stopped by you" if stop_kind == states.STOP_KIND_USER else "Stopped by a shutdown")
            if check.id in {"first_output", "correctness"}:
                check.finding_summary = check.summary
            if stop_kind == states.STOP_KIND_USER:
                # The sentence counts retained records; the reason counts charged sends, the plan's unit.
                sent = run.sent_total(charged=True)
                check.reasons = rc.lead(rc.reason("run_stopped_by_user", sent=sent, planned=max(planned, sent))
                                        if planned is not None else rc.reason("run_stopped_by_user", sent=sent),
                                        check.reasons)
            else:
                check.reasons = rc.lead(run.stop_cause_reason(target.name), check.reasons)
            continue
        if (interrupted or stopped_short_of_samples) and check.id not in {"load", "recovery"} and (
                stop_kind == states.STOP_KIND_REQUEST_BUDGET or target.name in run.budget_refused_targets):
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
            # Section labels describe measured evidence. Guidance uses the verdict's own cause.
            check.summary = prefix + _verdict_summary(check, config, records, budget, remedy_engine(run, target)) + copy_note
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
    apply_preparation_blockers(checks, all_records)
    for check in checks:
        rc.check_reasons(check)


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


def _suggested_budget(config, plan):
    # Use the same per-target allowances as the preview, without making a bounded plan exact.
    return plan.get("suggested_request_limit") or plan["required_request_limit"] or max(
        plan["known_total"], (plan["conservative_requests_per_target"]
                              - plan["adaptive_estimates"].get("concurrency", 0)) * len(config.targets))


def _budget_remediation(config, check_id):
    if check_id == "load":
        return {"action": "set_limit", "limit": "max_duration", "clear": "max_requests"}
    from .planning import count_plan
    plan = count_plan(config)
    planned = _suggested_budget(config, plan)
    if check_id == "gateway_attribution":
        planned = max(planned, plan.get("attribution_request_limit", 0))
    return {"action": "set_limit", "limit": "max_requests",
            "minimum": max(planned, (config.max_requests or 0) + 1)}


def _deadline_guidance(config):
    minimum = _deadline_remediation(config).get("minimum")
    if minimum is not None:
        return f"Raise --max-duration (max_duration_seconds) to at least {minimum} seconds or select fewer checks."
    current = f" (current {config.max_duration_seconds:,g} s)" if config.max_duration_seconds is not None else ""
    return f"Increase --max-duration{current} or select fewer checks."


def _budget_guidance(config, check_id=None):
    if config.max_requests is None:
        return ""
    from .planning import count_plan
    plan = count_plan(config)
    if check_id == "load":
        return ("Allow the configured Load test sending windows, local preparation, and outstanding request timeouts; "
                "set the request limit (Maximum requests) using observed throughput. Duration-based requests have no fixed count.")
    planned = _suggested_budget(config, plan)
    amount = f"to at least {max(planned, config.max_requests + 1)}"
    return (f"Raise max_requests (or --max-requests) {amount}, "
            f"or select fewer checks. The plan has {plan['known_total']} known planned requests; adaptive traffic may need more.")


def _first_question_guidance(config, first, others, check_id):
    """Advice when the question chosen for the restart ran out of output; it has its own limit, not a check's."""
    index, case = next((index, case) for index, case in enumerate(config.request_pack.cases)
                       if case.fixture_id == first.workload["case_id"])
    field = "max_output_tokens (--max-output-tokens)" if case.max_tokens is None else f"request_pack.cases.{index}.max_tokens"
    advice = (f"raise {field} above {first.requested_max_tokens} for your question {case.fixture_id}, the first request after the "
              "restart, or configure the model to produce the final answer within that limit")
    # The question's later requests have the same limit, so this covers them too.
    others = [r for r in others if r.workload.get("case_id") != case.fixture_id]
    if any(_reasoning_budget(r) or r.score is None and r.score_code in {rc.ANSWER_TRUNCATED, rc.ANSWER_REPEATED_TEXT}
           for r in others):
        return f"{advice}; for the other requests, {_output_budget_guidance(config, others, check_id)}"
    return advice + ", then rerun"


def _output_budget_guidance(config, records, check_id):
    first = next((r for r in records if r.scenario == states.SETUP_PROBE_READINESS
                  and r.workload.get("request_source") == "request_pack"), None)
    if first is not None:
        others = [r for r in records if r is not first]
        if _reasoning_budget(first):
            return _first_question_guidance(config, first, others, check_id)
        return _output_budget_guidance(config, others, check_id)
    unscored = [r for r in records if _reasoning_budget(r) or r.finish_reason == "length" and r.score is None]
    looped = [r for r in unscored if r.score_code == rc.ANSWER_REPEATED_TEXT]
    if looped:
        if len(looped) == len(unscored):
            return REPEATED_TEXT_STEP + ", then rerun"
        others = [r for r in records if r.score_code != rc.ANSWER_REPEATED_TEXT]
        return _output_budget_guidance(config, others, check_id) + "; for replies that repeated text, " + REPEATED_TEXT_STEP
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
        # They also count requests sent by the checks below, which use that check's own cap.
        # config already carries this check's cap, so read the sender's cap from its requests.
        own_checks = ("correctness", "json", "generation")
        # A good answer that ended at its cap did not cause this result.
        unanswered = [r for r in capped if _reasoning_budget(r)] or [r for r in capped if r.score is None]
        own = [r for r in unanswered if r.workload.get("request_source") != "custom_fixtures"]
        if own and all(r.workload.get("request_source") != "request_pack"
                       and any(name in r.check_ids for name in own_checks) for r in unanswered):
            owner = next(name for name in own_checks if any(name in r.check_ids for r in own))
            value = max(r.requested_max_tokens for r in own if owner in r.check_ids)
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
    setting = field + (" (--max-output-tokens, or in the web UI: Launch step > Edit advanced configuration > "
                       "Advanced editor)" if field == "max_output_tokens" else "")
    return (f"raise {setting} above {value} for requests using that output cap, "
            "or configure the model to produce the final answer within its requested cap (for example reasoning_effort or chat_template_kwargs in YAML request_options), then rerun")


_READ_COUNT_GUIDANCE = ("enable streamed logprobs or cumulative completion token usage alongside streamed content "
                        "(request_options.stream_options.continuous_usage_stats: true on a compatible server); "
                        "final-only usage cannot establish generation pace")


def _repeated_text_failure(check, records) -> bool:
    """Wrong answers alone failed the check, and every one repeated text until the output cap."""
    codes = {reason.code for reason in check.reasons}
    wrong = [r for r in records if r.score is False]
    return (bool(check.metrics.get("answer_misses") or codes & {"correctness_below_limit", "near_limit_recall_missed"})
            and "requests_failed" not in codes and bool(wrong)
            and all(r.score_code == rc.ANSWER_REPEATED_TEXT for r in wrong))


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
    if check.id in {"gateway_access", "prefill"}:
        # Prompt processing speed states per-length facts; no remedy is inferred from them.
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
        errors = [r for r in records if request_outcome(r) in states.REQUEST_OUTCOME_ERRORS]
        # A server rejection is shown even beside other observations, and before other errors.
        failed = next((r for r in errors if r.error_code == rc.SERVER_REJECTED), None)
        if failed is None and not details:
            failed = next(iter(errors), None)
        if failed:
            details.append(f"{failed.fixture_id}: {failed.error or ('HTTP ' + str(failed.http_status) if failed.http_status else 'invalid or unfinished response')}")
        if details:
            observed = " Observed: " + "; ".join(details[:4]) + "."
            if check.detail is not None:  # Short verdict: evidence goes to the detail layer, one fact per line.
                check.detail = (check.detail + "\n" + observed.strip()).strip()
            else:
                summary += observed
    if answer_failed and not metrics.get("answer_failures"):
        failures = answer_failures(records, [])
        if failures:
            summary += " Answer checks failed: " + "; ".join(
                f"{row['fixture_id']} ({row['failed']}/{row['scored']})" for row in failures) + "."
    forbidden = [r for r in records if r.score is False and r.forbidden_matches]
    only_forbidden = bool(forbidden) and all(r.forbidden_matches for r in records if r.score is False)
    if (check.status == "fail" or answer_failed) and forbidden:
        # Stated in the default summary; the texts themselves are in the detail and request evidence.
        summary += " " + forbidden_sentence(forbidden)
    if check.status == "fail" or answer_failed:
        near_limit_miss = any(reason.code == "near_limit_recall_missed" for reason in check.reasons)
        example = metrics.get("near_limit_miss_example") or {}
        example_id = example.get("request_id")
        mismatch = next((r for r in records if (not near_limit_miss or r.id == example_id)
                         and has_answer_mismatch_detail(r)), None)
        if mismatch:
            from .fixtures import excerpt_lines, forbidden_message, record_answer_difference
            # A forbidden-text failure never compared the expected answer, so it has no diff to show.
            difference = (" " + forbidden_message(mismatch) if mismatch.forbidden_matches else
                          record_answer_difference(mismatch, mismatch.evaluation.scorer, mismatch.evaluation.expected,
                                                   include_exact_summary=not near_limit_miss)[0])
            if difference and config.retention != "none" and (label := example.get("label")):
                difference = f" Example from {label}." + difference
            if check.detail is not None:
                check.detail = (check.detail + "\n" + excerpt_lines(difference)).strip()
            else:
                summary += difference

    samples = max(2, config.samples, limits.min_samples)
    cancellation = metrics.get("cancellation_results") or {}
    followup_stage = cancellation.get("followup", {}).get("backend_stage")
    if check.id == "gpu":
        # GPU samples are exporter readings, never scored completion answers.
        remedy = ("configure a reachable GPU metrics exporter with fresh per-device samples "
                  f"and allow at least {config.gpu_min_observation_seconds:g} seconds for observation; "
                  "inspect reported device errors before rerunning")
    elif check.status == "fail" and only_forbidden:
        # Not a format mismatch or a concurrency effect: the model obeyed text it must not produce.
        remedy = forbidden_step(forbidden_fixtures(forbidden)) + ", then rerun the same cases"
    elif check.status == "fail" and metrics.get("answer_verdict"):
        verdict = metrics["answer_verdict"]
        remedy = (mechanism_remedy(check.id, verdict["mechanism"].get("cause"), verdict["problems"],
                                   cancellation.get("server_stopped"), followup_stage=followup_stage)
                  if verdict["kind"] == "mechanism"
                  else answer_remedy(check.id, verdict["kind"], metrics["answer_misses"], metrics["answer_failures"]))
    elif check.status == "fail" and check.id in {"cancellation", "recovery"} and metrics.get("mechanism_cause"):
        remedy = mechanism_remedy(check.id, metrics["mechanism_cause"], [],
                                  cancellation.get("server_stopped"), followup_stage=followup_stage)
    elif (check.id == "cancellation" and check.status == "inconclusive"
          and (cancellation_remedy := cancellation_inconclusive_remedy(metrics))):
        remedy = cancellation_remedy
    elif check.status == "fail" and metrics.get("concurrency_role") == "untested":
        remedy = ("compare the expected and received answers, then rerun with --simultaneous-limit 1 --default-concurrency 1 to see whether the "
                  "misses depend on concurrent load")
    elif check.status == "fail" and metrics.get("concurrency_role") == "suspected":
        remedy = ("check how the server handles concurrent requests (batching, cache reuse, sampling settings), "
                  "since the same fixtures were right when sent alone, then rerun")
    elif check.status == "fail" and _repeated_text_failure(check, records):
        remedy = REPEATED_TEXT_STEP + ", then rerun the same cases"
    elif reason == "missing_concurrent_answers":
        summary += (" Plain words: answers could not be checked under concurrent load. "
                    "The recorded streaming/client timing did not expose overlapping answers; server concurrency is unverified."
                    if config.stream else " Plain words: streaming was disabled, so answers could not be checked under concurrent load; server parallelism is unverified.")
        # The shared engine-aware remedy: names a setting only for an engine Giraffe identified directly.
        if metrics.get("scored") == 1:
            remedy = one_answer_remedy(config.stream).rstrip(".")
        else:
            remedy = (parallel_remedy(engine, metrics.get("configured_concurrency") or config.concurrency).rstrip(".")
                      + ("" if config.stream else " with streaming on (stream: true, omit --no-stream)"))
        remedy += "; or rerun with --simultaneous-limit 1 --default-concurrency 1 to check answers sequentially, which does not test concurrent load"
    elif check.status == "inconclusive" and (reason == "client_delayed" or (
            reason is None and "scheduling delay" in text and metrics.get("timing_quality", {}).get("status") == "client_delayed")):
        remedy = "rerun from an idle load-generator machine and reduce competing client work so streaming timing can be measured"
    elif reason == "rate_limited":
        remedy = "verify the endpoint or gateway request quota and rerun within that allowance"
    elif check.status == "inconclusive" and metrics.get("reasoning_budget_exhausted"):
        remedy = _output_budget_guidance(config, records, check.id)
    elif check.status == "inconclusive" and any(
            r.score is None and r.score_code in {rc.ANSWER_TRUNCATED, rc.ANSWER_REPEATED_TEXT} for r in records):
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
        remedy = "configure an answer scorer or must_not_contain for each unscored request-pack case, then complete both passes; performance measurements remain available without answer scoring"
    elif metrics.get("request_pack") and check.status == "inconclusive" and (
            unscored := [r for r in records if request_outcome(r) == "ok" and r.score is None]) and all(
            r.tool_call_reply for r in unscored):
        remedy = ("add an answer check to each question the model answered with a tool call, or change the question so "
                  "that it answers in text; Must not contain alone cannot check a tool call")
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
    if forbidden and not only_forbidden and check.status == "fail" and remedy.strip():
        remedy = remedy.rstrip(".") + "; also " + forbidden_step(forbidden_fixtures(forbidden))
    return (summary.rstrip(".") + ". To conclude, " + remedy[:1].lower() + remedy[1:].rstrip(".") + "."
            if remedy.strip() else summary)


async def run_suite(config: RunConfig, *, progress: Callable[[dict], None] | None = None,
                    stop_event: asyncio.Event | None = None,
                    on_scale_down_control: Callable | None = None,
                    preflight_counts: dict[str, int] | None = None) -> RunReport:
    from .deployment import preparation_residency
    from .local_tokenizer import ensure_tokenizers
    residency = config._preparation_residency
    config._preparation_residency = {}
    # Consume CLI evidence once. A second scrape after its inference preflight
    # could see the model it just loaded and incorrectly block a valid start.
    starting_memory = config._preflight_gpu_memory
    config._preflight_gpu_memory = {}
    if not residency:
        residency = await preparation_residency(config, stop=stop_event)
    await ensure_tokenizers(config)
    if not starting_memory and any(target.starting_gpu_memory for target in config.targets):
        from .starting_gpu_memory import check_starting_gpu_memory

        # A Python caller can report previous connection probes without a
        # starting measurement. A later scrape cannot establish that state.
        unavailable = ("A preflight request was already sent before the GPU memory check."
                       if preflight_counts and any(preflight_counts.values()) else None)
        starting_memory = await check_starting_gpu_memory(config, stop_event=stop_event, unavailable_reason=unavailable)
    with PhaseSampler("traffic") as sampler:
        try:
            return await _run_suite(config, progress=progress, stop_event=stop_event,
                                    sampler=sampler, residency=residency, on_scale_down_control=on_scale_down_control,
                                    preflight_counts=preflight_counts, starting_memory=starting_memory)
        except Exception:
            logger.exception("Unexpected suite failure")
            raise
        finally:
            sampler.detach()
            if hasattr(sampler, "run"):
                run = sampler.run
                try:
                    run.memory_sampling_done = True
                    control = getattr(run, "scale_down_control", None)
                    if control is not None and control.phase != "finished":
                        control.set_phase("finished")
                finally:
                    if run.host_tracker is not None:
                        await run.host_tracker.close()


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
               and not record.forbidden_matches and not record.tool_call_reply and request_outcome(record) == "ok"]
    votes = [vote for record in records if record.judgement for vote in record.judgement.votes]
    stop_reason = states.JUDGING_STOP_CANCELLED
    states.check_judging_stop_reason(stop_reason)
    return {"eligible_requests": len(records), "scored_requests": sum(r.score is not None for r in records),
            "passed_requests": sum(r.score is True for r in records),
            "failed_requests": sum(r.score is False for r in records),
            "inconclusive_requests": sum(r.score is None for r in records), "skipped_requests": 0,
            "ties": 0, "judge_calls_total": len(records) * len(run.config.judging.judges),
            "judge_calls_completed": len(votes), "judge_calls_errors": sum(v.status == "error" for v in votes),
            "duration_seconds": None, "stop_reason": stop_reason}


def _base_manifest(config: RunConfig) -> dict:
    config_values = config.model_dump(mode="json")
    # Record the effective overrides so a saved pair cannot mistake a duplicate
    # default header for a single custom header.
    for target_config in config_values["targets"]:
        target_config["api_key_env"], target_config["headers_env"] = inference_header_bindings(
            target_config["api_key_env"], target_config["headers_env"])
    return {"config": config_values,
            "invocation": {"source": "python_api", "argv": None},
            "timing_measurement_version": TIMING_MEASUREMENT_VERSION,
            "outcome_counting_version": states.OUTCOME_COUNTING_VERSION,
            "answer_scoring_version": states.ANSWER_SCORING_VERSION}


def _blocked_suite(run: _Run, started_at: str, summary: str, *, public_config: RunConfig) -> RunReport:
    """Save an unmet prerequisite as a completed, blocked run."""
    run.emit("run_started")
    if not run.sent_total():
        summary += " No test requests were sent."
    checks = blocked_before_checks(run.config, summary)
    report = RunReport(run_id=run.run_id, started_at=started_at, finished_at=_now(), overall="blocked",
                       manifest=_base_manifest(public_config),
                       checks=checks, observations={"targets": run.observations, "summary": summary,
                                                   "request_counts": run.request_counts()})
    run.emit("run_finished", **finished_fields(None, None), target_abort_reasons={})
    return report


def attach_memory_sampler(run: _Run, sampler: PhaseSampler) -> Callable[[], None]:
    """Stop the run once sampled RAM growth passes max_memory_mb. The returned function applies queued samples."""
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
    return consume_samples


async def _run_suite(config: RunConfig, *, progress, stop_event, sampler, residency, starting_memory,
                     on_scale_down_control=None, preflight_counts=None) -> RunReport:
    """Run the built-in suite with one shared load budget and preserve partial evidence."""
    outer_cancellation = None
    suite_task = asyncio.current_task()
    cancellations = suite_task.cancelling()

    def suite_cancel_requested():
        return suite_task.cancelling() > cancellations

    def absorb_outer_cancellation(exc):
        nonlocal outer_cancellation
        if suite_cancel_requested():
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
            if run.stop.is_set():
                run._latch_requested_stop()
            else:
                run._latch_stop(states.STOP_KIND_CANCELLED, replace_soft=not run.inference_finished)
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
    run.suite_cancel_requested = suite_cancel_requested
    for target, count in (preflight_counts or {}).items():
        for _ in range(count):
            run.note_sent(target, states.REQUEST_BUDGET_EXEMPTION_PREFLIGHT)
    run.run_id = run_id
    for name, reading in starting_memory.items():
        run.observations[name]["starting_gpu_memory"] = reading
    # A blocked prerequisite applies even to optional checks and must prevent
    # every target's restart, readiness and deferred traffic.
    # An explicit Stop during the scrape takes the usual cancellation path.
    if starting_memory and not run.stop.is_set():
        from .starting_gpu_memory import starting_gpu_memory_block

        if summary := starting_gpu_memory_block(starting_memory):
            reason = "The starting GPU memory prerequisite blocked the run before host memory sampling began."
            for observation in run.observations.values():
                observation["host_memory"] = not_measured_host_memory(reason)
            return _blocked_suite(run, started_at, summary, public_config=public_config)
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
    consume_samples = attach_memory_sampler(run, sampler)
    run.emit("run_started")
    sampler.sample()
    consume_samples()
    run.memory_sample(sampler.peaks.get("traffic"))
    fixtures = builtin_fixtures(config)
    fixtures = {key: [value] if isinstance(value, RequestSpec) else list(value)
                for key, value in fixtures.items()}
    if run.load_custom_specs and set(config.checks) & {"correctness", "scale_down"}:
        fixtures["correctness"].extend(run.load_custom_specs)
    if "scale_down" in config.checks:
        from .scale_down import resolve_fixtures
        resolve_fixtures(config.scale_down, fixtures)
    sampler.sample()
    consume_samples()

    from .gateway_schedule import gateway_schedule

    defer_access, defer_policy, defer_attribution, cross_target_attribution = gateway_schedule(config)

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

    run.host_tracker = host_memory.start(config.targets, run.start, interval=sampler.interval)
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
    run.host_tracker.stop()  # judging and scoring are never credited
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
            config, run.records, run.pack_specs, images=run.images, stop_event=run.stop,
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
        run._latch_requested_stop()
        failures = Counter((record.target, record.condition_id) for record in run.records if _request_failed(record))
        for key, row in run.conditions.items():
            if row["failed"] != failures[key]:
                row["failed"] = failures[key]
                run.emit_condition("condition_finished", row["condition"]["id"], row)
    run.finish_judging((target.name for target in config.targets), config.checks)
    consume_samples()
    run.verdict_budget_guidance = _budget_guidance(config)
    correctness_unfinished = {}
    checks = []
    for target in config.targets:
        correctness_unfinished[target.name] = "correctness" in run.unfinished[target.name]
        checks.extend(_checks(run, target))
    apply_client_errors(run, checks)
    sampler.close()
    consume_samples()
    sampler.detach()
    run.memory_sampling_done = True
    target_abort_reasons = {target: health["abort_reason"] for target, health in run.endpoint_health.items()
                           if health["abort_reason"]}
    apply_interruptions(run, checks, target_abort_reasons)
    if any(target.deployment.expected_placement for target in config.targets):
        from .placement_check import evaluate_placement
        checks.extend(evaluate_placement(config, target, run.observations[target.name], run.records,
                                         run.placement_named.get(target.name, {}), run.runtime_facts[target.name])
                      for target in config.targets if target.deployment.expected_placement)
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
    timing_health = run.timing_health.snapshot()
    bind_first_answer_inputs(config, checks, run.records, timing_health, run_id=run.run_id)
    if "correctness" in config.checks and not (run.pack_specs or config.custom_fixtures):
        for check in checks:
            if check.id != "correctness" or not check.required:
                continue
            _bind_correctness(run, check, timing_health, target_abort_reasons,
                              unfinished_at_evaluation=correctness_unfinished[check.target])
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
    host_memory.record(config, run.host_tracker, run.observations, run.records,
                       externally_cut=run.externally_cut_host_requests())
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
                    "client_timing_health": timing_health,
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
    first_settings = restart_first_settings(config)
    manifest = {**_base_manifest(public_config),
                **({"gateway_access_workload_version": workload_identity["workload_versions"]["gateway_access"]}
                   if "gateway_access" in workload_identity["workload_versions"] else {}),
                **({"gateway_policy_workload_version": workload_identity["workload_versions"]["gateway_policy"]}
                   if "gateway_policy" in workload_identity["workload_versions"] else {}),
                **({"prefill_workload_version": workload_identity["workload_versions"]["prefill"]}
                   if "prefill" in workload_identity["workload_versions"] else {}),
                **({"request_pack": pack_identity(config)} if run.pack_specs else {}),
                "workload_selection": {key: "selected" if key in public_config.checks else "not selected"
                                       for key in PUBLIC_CHECK_NAMES if key not in CORE_CHECKS},
                "effective_checks": {name: public_config.effective_check(name) for name in public_config.checks},
                "default_check_limits": {name: public_config.default_limit_fields(name) for name in public_config.checks},
                **({"effective_restart_first": first_settings} if first_settings else {}),
                # On a single restarted target the chosen question replaces the built-in request.
                **({"effective_initial": public_config.effective_initial()}
                   if first_settings is None or len(config.targets) > 1 else {}),
                "fixture_pack": {"version": FIXTURE_VERSION, "custom": config.custom_fixtures,
                                 "custom_sha256": run.custom_sha256,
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
                                            memory_limit_interrupted=memory_required_interrupted), manifest=manifest,
                     requests=run.records, limits_reached=sorted(run.limits_reached),
                     # Results can quote server text that is in no request, such as a runtime version or a model name
                     # kept for comparison. Requests are already clean, and the manifest holds only the configuration.
                     **without_quoted_images({"checks": checks, "warnings": warnings, "observations": observations,
                                              "abort_reason": verdict_reason}, run.images))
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
