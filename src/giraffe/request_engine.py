"""Shared request admission, transport lifecycle, accounting, and monitoring."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import asdict, replace
from functools import partial
from typing import TYPE_CHECKING, Callable

import httpx

from giraffe import clock
from . import host_memory, reason_codes as rc, states
from .check_verdicts import target_engines
from .client import no_response_failure
from .conditions import request_status
from .display_format import plain_number
from .fixtures import remove_quoted_images
from .measurement_reasons import record_engine_reasons
from .message_content import text_chars
from .models import (PrefillBuildEvidence, PrefillEvidence, PrefillPromptCounts, RequestRecord,
                     ServiceTiming, SHARED_BASELINE_EXCLUDED_WORKLOADS)
from .response_evaluation import timeout_exempt_scenario
from .run_evidence import cancelled_by_stop
from .stop_cause import stopping_fields

if TYPE_CHECKING:
    from .client import LLMClient, RequestLifecycleEvent
    from .models import RequestSpec, Target
    from .runner import _Run

    Score = Callable[[RequestSpec, RequestRecord], RequestRecord]
    RecordHook = Callable[[RequestRecord], None]


logger = logging.getLogger("giraffe.runner")
_RATE_LIMIT_FALLBACK_SECONDS = 1.0
# Latched stop causes that decide a cut request, as (termination reason, error code). Other causes keep the
# request's own reason: a forced cancellation is not the user's, and endpoint aborts belong to one target.
_REQUEST_STOPS = {
    states.STOP_KIND_USER: ("user_stop", rc.USER_STOP),
    states.STOP_KIND_SHUTDOWN: ("server_shutdown", rc.SERVER_SHUTDOWN),
    states.STOP_KIND_DURATION: ("run_duration_limit", rc.RUN_DURATION_LIMIT),
    states.STOP_KIND_MEMORY: ("memory_limit", rc.MEMORY_LIMIT),
    states.STOP_KIND_ERROR_THRESHOLD: ("error_threshold", rc.ERROR_THRESHOLD),
    states.STOP_KIND_RATE_LIMIT: ("rate_limit_threshold", rc.RATE_LIMIT_THRESHOLD),
}
_LLAMACPP_BUILD = re.compile(r"b[0-9]+-[0-9a-f]+")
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


def publish_request_counts(run: _Run):
    if run.request_counts_sink is not None:
        run.request_counts_sink(run.request_counts(saved_counts=run.saved_counts))


def note_sent(run: _Run, target: str, exempt_reason: str | None = None) -> None:
    """Count target inference only once local preparation reaches transport."""
    if exempt_reason is not None and exempt_reason not in states.REQUEST_BUDGET_EXEMPTIONS:
        raise ValueError(f"Unknown request budget exemption: {exempt_reason}")
    run.sent_counts[target] += 1
    if exempt_reason is None:
        run.charged_sent_counts[target] += 1
        run.budget_unsent_counts[target] -= 1
    else:
        run.exempt_counts[target][exempt_reason] += 1
    run._publish_request_counts()


def sent_total(run: _Run, *, charged: bool = False) -> int:
    """Run-wide requests that reached transport; ``charged`` leaves out budget-exempt ones."""
    return sum((run.charged_sent_counts if charged else run.sent_counts).values())


def request_counts(run: _Run, *, saved_counts=None) -> dict:
    """Snapshot charged offers, actual dispatches, and retained measurements."""
    saved = (Counter(record.target for record in run.records
                     if record.scenario not in states.SETUP_PROBE_SCENARIOS)
             if saved_counts is None else saved_counts)
    targets = {}
    reasons = Counter()
    for target in run.config.targets:
        exempt = run.exempt_counts[target.name]
        reasons.update(exempt)
        targets[target.name] = {
            "sent": run.sent_counts[target.name],
            "budget_counted": run.budget_counts[target.name],
            "budget_counted_unsent": run.budget_unsent_counts[target.name],
            "budget_exempt": sum(exempt.values()),
            "saved_observations": saved[target.name],
            "budget_exempt_by_reason": dict(exempt),
        }
    return {"sent": run.sent_total(), "budget_counted": run.budget_used,
            "budget_counted_unsent": sum(run.budget_unsent_counts.values()), "complete": True, "available": True,
            "budget_exempt": sum(reasons.values()), "saved_observations": sum(saved.values()),
            "budget_exempt_by_reason": dict(reasons), "targets": targets}


def remaining(run: _Run, target: str) -> int | None:
    if run.config.max_requests is None:
        return None
    return max(0, min(run.config.max_requests - run.budget_used,
                      run.quotas[target] - run.budget_counts[target]))


def mark_request_limit(run: _Run, *, gateway_probe: bool = False) -> None:
    run.limits_reached.add("max_requests")
    run.request_limit_scopes.add("gateway" if gateway_probe else "shared")


def allowed(run: _Run, target: str, *, gateway_probe: bool = False) -> bool:
    reason = run.stop_reason(target)
    remaining = run.remaining(target)
    if remaining == 0:
        run.mark_request_limit(gateway_probe=gateway_probe)
        if reason in {None, states.STOP_REQUEST_BUDGET}:
            run.budget_refused_targets.add(target)
    if run.config.max_requests is not None and run.budget_used >= run.config.max_requests:
        run._latch_stop(states.STOP_KIND_REQUEST_BUDGET)
    return not reason and not run.reason and (remaining is None or remaining > 0)


def reserve_offer(run: _Run, target: str, *, gateway_probe: bool = False) -> bool:
    if not run.allowed(target, gateway_probe=gateway_probe):
        return False
    run.budget_used += 1
    run.budget_counts[target] += 1
    # A charged offer is unsent until its transport hand-off or refund.
    run.budget_unsent_counts[target] += 1
    run._publish_request_counts()
    return True


def refund_offer(run: _Run, target: str) -> None:
    """Refund only an offer that has not acquired a request tile."""
    identity = _request_budget_slot.get()
    if identity is not None and identity[0] is run and identity[1] is not None:
        raise RuntimeError("Cannot refund a request after begin_attempt assigned its budget slot")
    if run.budget_used <= run.counted_attempted:
        raise RuntimeError("Cannot refund budget already assigned to request slots")
    run.budget_used -= 1
    run.budget_counts[target] -= 1
    run.budget_unsent_counts[target] -= 1
    run._publish_request_counts()


def drop_offer(run: _Run, target: str, scenario: str):
    run.dropped_offers += 1
    run.emit("offer_dropped", target, scenario)


def try_acquire_slot(run: _Run) -> bool:
    try:
        run.slots.get_nowait()
        return True
    except asyncio.QueueEmpty:
        if run.ceiling_constrains_pool:
            run.limits_reached.add("concurrency")
            run.concurrency_limit_scopes.add("shared")
        return False


def release_slot(run: _Run) -> None:
    run.slots.put_nowait(None)


@asynccontextmanager
async def slot(run: _Run, reserved: bool, deadline: float | None = None, cooldown_target: str | None = None,
               *, gateway_probe: bool = False):
    if reserved:
        yield True
        return
    while True:
        if cooldown_target is not None and not await run.wait_for_rate_limit(
                cooldown_target, deadline if deadline is not None else math.inf):
            yield False
            return
        if run.slots.empty() and run.ceiling_constrains_pool:
            run.limits_reached.add("concurrency")
            run.concurrency_limit_scopes.add("gateway" if gateway_probe else "shared")
        try:
            async with asyncio.timeout_at(deadline):
                await run.slots.get()
        except TimeoutError:
            yield False
            return
        if cooldown_target is None or run.rate_limit_until.get(cooldown_target, 0.0) <= clock.monotonic():
            break
        # A 429 can arrive before an occupied slot becomes available.
        run.release_slot()
    try:
        yield True
    finally:
        run.release_slot()


def observe_http_status(run: _Run, target: str, status: int, retry_after: float | None, *, count_toward_stop: bool) -> None:
    if status != 429:
        if count_toward_stop:
            run.consecutive_rate_limits.pop(target, None)
        return

    run.endpoint_response(target)
    delay = _RATE_LIMIT_FALLBACK_SECONDS if retry_after is None else retry_after
    run.rate_limit_until[target] = max(run.rate_limit_until.get(target, 0.0),
                                        clock.monotonic() + delay)
    if not count_toward_stop:
        return
    run.consecutive_rate_limits[target] += 1
    if run.consecutive_rate_limits[target] >= run.config.stop_after_errors:
        run.rate_limit_threshold_reached = True
        run.stop_reason()


async def wait_for_rate_limit(run: _Run, target: str, deadline: float, *, scheduled: bool = False) -> bool:
    while (until := run.rate_limit_until.get(target, 0.0)) > clock.monotonic():
        # Scheduled offers must never be replayed together after cooldown.
        if scheduled or run.stop_reason(target) not in {None, states.STOP_REQUEST_BUDGET}:
            return False
        now = clock.monotonic()
        wake_at = min(until, deadline)
        if now >= wake_at:
            return False
        try:
            async with asyncio.timeout(wake_at - now):
                await run.dispatch_stopped.wait()
        except TimeoutError:
            pass
    return True


@asynccontextmanager
async def _request_identity(run: _Run):
    identity = _request_budget_slot.set((run, None))
    try:
        yield
    finally:
        _request_budget_slot.reset(identity)


def timeout_origin(run: _Run, spec):
    """Validate producer provenance against the request's actual deadline."""
    # These producers overwrite copied pack/fixture deadlines in build_spec.
    if "multi_user" in spec.check_ids:
        return "run", None, None
    timeout = spec.request_timeout_seconds
    if timeout is None:
        return "run", None, None
    if "load" in spec.check_ids or spec.deadline_source == "load":
        if run.config.load_test.request_timeout_seconds == timeout:
            return "load", None, "load_test.request_timeout_seconds"
        return "run", None, None
    if (spec.workload.get("request_source") == "custom_fixtures"
            and spec._fixture_request_timeout_seconds == timeout):
        return "run", None, (f"custom_fixtures ({run.config.custom_fixtures}, fixture {spec.fixture_id})"
                             ".request_timeout_seconds")
    if spec.deadline_source is not None:
        check = spec.timeout_check
        options = run.config.test_options.get(check)
        if (spec.deadline_source == "check" and check in run.config.checks and options is not None
                and options.request_timeout_seconds is not None
                and run.config.effective_check(check)["request_timeout_seconds"] == timeout):
            return "check", check, None
        return "run", None, None
    if spec.scenario in {"initial", states.SETUP_PROBE_READINESS, "warm"}:
        if spec.scenario in {"initial", states.SETUP_PROBE_READINESS} and "access" in run.config.checks:
            candidates = ["access"]
        else:
            candidates = [name for name in ("serving", "first_output") if name in run.config.checks]
    else:
        candidates = [name for name in spec.check_ids
                      if name not in {"access", "serving", "first_output", "generation"}]
        if "generation" in spec.check_ids:
            candidates.append("generation")
    for check in candidates:
        options = run.config.test_options.get(check)
        if (check in run.config.checks and options is not None and options.request_timeout_seconds is not None
                and run.config.effective_check(check)["request_timeout_seconds"] == timeout):
            return "check", check, None
    return "run", None, None


def _qualify_prefill(run: _Run, target: Target, record: RequestRecord) -> None:
    fingerprint = record._system_fingerprint
    if fingerprint == "fp_ollama":
        run.ollama_targets.add(target.name)
    candidate = record._prefill_candidate
    record._prefill_candidate = None
    if candidate is None and fingerprint != "fp_ollama":
        return
    if not PrefillEvidence.request_is_eligible(status=record.status, http_status=record.http_status,
                                              identity=record.identity, scenario=record.scenario):
        return
    engines = target_engines(run, target)
    if fingerprint == "fp_ollama":
        if engines <= {"ollama"} and record.check_ids == ["prefill"]:
            # Ollama's prompt_n counts the whole prompt. Only its usage reports the reused part.
            total, cached = candidate.processed_tokens if candidate else None, record.cached_prompt_tokens
            counts = {
                "source": "ollama.timings", "cached_tokens": cached,
                "processed_tokens": None if None in (total, cached, record.input_tokens) else total - cached,
            }
            if isinstance(candidate, PrefillEvidence):
                record.prefill = PrefillEvidence(scope="per_request", duration_ms=candidate.duration_ms, **counts)
            else:
                record.prefill_prompt_counts = PrefillPromptCounts(**counts)
        return
    if engines and engines != {"llamacpp"}:
        return
    # A response can identify its own engine when a target mixes backends.
    if (_LLAMACPP_BUILD.fullmatch(fingerprint or "")
            or engines == {"llamacpp"} and target.name not in run.ollama_targets):
        if isinstance(candidate, PrefillPromptCounts):
            record.prefill_prompt_counts = candidate
            return
        record.prefill = candidate
        if record.check_ids == ["prefill"] and not record._prefill_build_invalid:
            build = PrefillBuildEvidence.from_fingerprint(fingerprint)
            if build is not None:
                record.prefill_build = build
                record.prefill_build_sha256 = build.binding_sha256


async def request(
    run: _Run, target: Target, client: LLMClient, spec: RequestSpec, event=None,
    on_start: Callable[[], None] | None = None, timeout_override=None, *,
    slot_reserved=False, budget_reserved=False, deadline_override=None,
    admission_deadline=None, prepared_admission=False,
    admission_check: Callable[[], bool] | None = None,
    on_preparation_failure: RecordHook | None = None, budget_exemption: str | None = None,
    evaluate_record: RecordHook | None = None, finalize_record: RecordHook | None = None,
    request_parameters=None, lifecycle_observer: Callable[[RequestLifecycleEvent], None] | None = None,
    score: Score,
) -> RequestRecord | None:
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
    source, timeout_check, timeout_setting = run.timeout_origin(spec)
    spec = spec.model_copy(update={"deadline_source": source, "timeout_check": timeout_check,
                                   "timeout_setting": timeout_setting})
    check_ids = run._request_check_ids(spec)
    spec = spec.model_copy(update={"check_ids": check_ids})
    gateway_probe = run._is_gateway_probe(spec)
    readiness = spec.scenario == states.SETUP_PROBE_READINESS or (
        spec.scenario == "initial" and run.config.restart_target == target.name)
    evidence_probe = spec.scenario == states.SETUP_PROBE_PERFORMANCE_EVIDENCE or spec.identity is not None
    slot_deadline = min(run.deadline, deadline_override if deadline_override is not None else run.deadline)
    if admission_deadline is not None:
        slot_deadline = min(slot_deadline, admission_deadline)
    # Identity probes measure gateway policy using their own credentials.
    rate_limit_control = spec.identity is None
    count_rate_limit_for_stop = (
        not readiness and not budget_reserved and run._ordinary_rate_limit_scope(spec.scenario)
        and spec.cancel_after_ms is None and spec.cancel_after_chunks is None
    )
    observes_headers = getattr(client, "_supports_rate_limit_control", False) is True
    guard_admission = admission_deadline is not None and (budget_reserved or prepared_admission)
    guard_transport = ((rate_limit_control and observes_headers) or
                       (guard_admission and getattr(client, "_supports_dispatch_guard", False) is True))
    sent_observer = getattr(client, "_supports_sent_observer", False) is True
    # Guarded attempts start at hand-off. An unguarded identity request
    # can own a slot before the client has prepared the HTTP request.
    defer_condition_send = sent_observer and not guard_transport
    defer_attempt = admission_deadline is not None or guard_transport
    cooldown_target = target.name if rate_limit_control and not budget_reserved else None
    async with run.slot(slot_reserved, slot_deadline, cooldown_target, gateway_probe=gateway_probe) as admitted, _request_identity(run):
        if admitted and rate_limit_control and slot_reserved:
            admitted = await run.wait_for_rate_limit(target.name, slot_deadline, scheduled=budget_reserved)
        # An offered arrival owns its budget even if a later arrival exhausts
        # the ceiling. Only a real stop condition can prevent its dispatch.
        reason = run.stop_reason(target.name)
        stopped = not admitted or clock.monotonic() >= slot_deadline or (
            reason is not None and reason != states.STOP_REQUEST_BUDGET)
        if stopped or (not defer_attempt and not budget_reserved and not budget_exempt
                       and not run.reserve_offer(target.name, gateway_probe=gateway_probe)):
            if (admission_deadline is None and not budget_reserved) or clock.monotonic() >= run.deadline or reason not in {None, states.STOP_REQUEST_BUDGET}:
                run.mark_unfinished(target.name, run._scenario_checks(spec))
            return None
        charged_offer_reserved = not budget_exempt and (budget_reserved or not defer_attempt)
        if not defer_attempt:
            run.attempted += 1
        output_cap = spec.max_tokens if spec.max_tokens is not None else run.config.max_output_tokens
        request_parameters = {**(request_parameters or {}),
            "input_chars": spec.input_chars or sum(text_chars(message.get("content")) for message in spec.messages),
            "request_timeout_seconds": spec.request_timeout_seconds or run.config.request_timeout_seconds,
            "output_tokens": output_cap, "requested_input_tokens": spec.requested_input_tokens}
        condition, condition_id = run._request_condition(target, spec, request_parameters)

        def admission_clock():
            reason = run.stop_reason(target.name)
            stopping = reason not in {None, states.STOP_REQUEST_BUDGET}
            now = clock.monotonic()
            if now >= slot_deadline or stopping:
                if now >= run.deadline or stopping:
                    run.mark_unfinished(target.name, run._scenario_checks(spec))
                raise _DispatchRefused
            if admission_check is not None and not admission_check():
                raise _DispatchRefused
            return now

        async def wait_to_send():
            # A 429 can arrive while this request is queued for a connection.
            if not await run.wait_for_rate_limit(target.name, slot_deadline, scheduled=budget_reserved):
                raise _DispatchRefused

        def observe_http_status(status, retry_after):
            run.observe_http_status(target.name, status, retry_after, count_toward_stop=count_rate_limit_for_stop)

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
        pending_start = pending_send = None
        progress_error = None
        completed_before_progress = None
        overlap = 0

        def intentional_deadline_expired():
            return (intentional_deadline_applies and not global_deadline
                    and deadline is not None and deadline.expired())

        def preparation_failure(kind):
            if task.cancelling() > cancellations:
                raise asyncio.CancelledError
            if run.stop.is_set() or clock.monotonic() >= slot_deadline or deadline is not None and deadline.expired():
                if run.stop.is_set() or clock.monotonic() >= run.deadline:
                    run.mark_unfinished(target.name, run._scenario_checks(spec))
                return None
            if charged_offer_reserved:
                run.refund_offer(target.name)
            return RequestRecord(
                id=uuid.uuid4().hex, target=target.name, fixture_id=spec.fixture_id,
                scenario=spec.scenario, check_ids=spec.check_ids, started_at=run._now(),
                status="failed", sent=False, valid=False, not_dispatched=True, error=f"request could not be prepared ({kind})",
                error_code=rc.NOT_PREPARED, exception_class=kind,
                input_chars=spec.input_chars, requested_max_tokens=output_cap, stream=spec.stream,
            )

        def emit_start():
            run.emit("request_started", target.name, spec.scenario,
                      request_slot=request_slot, budget_request_slot=budget_request_slot,
                      request_budget_exempt=budget_exempt, fixture_id=spec.fixture_id,
                      **({"user": {key: spec.workload[key] for key in ("user_id", "population", "profile", "window_id", "phase", "request_sequence", "session_id", "turn_id", "conversation_sequence", "role", "matched_work_sequence", "trigger", "heavy_profile", "cancellation_role", "cohort", "origin", "work_sequence", "activation_seconds") if key in spec.workload}} if "multi_user" in spec.check_ids else {}),
                      input_chars=request_parameters["input_chars"], requested_max_tokens=output_cap,
                      requested_input_tokens=spec.requested_input_tokens,
                      condition_id=condition_id, condition_summary=dict(condition) if condition else None)

        def emit_scheduled_progress(callback):
            nonlocal pending_start, pending_send, progress_error
            pending_start = pending_send = None
            try:
                callback()
            except (Exception, asyncio.CancelledError) as exc:
                progress_error = exc

        def emit_send():
            run.emit("condition_sent", target.name, spec.scenario,
                     condition_id=condition_id, condition_summary=dict(condition))

        def request_budget():
            nonlocal timeout_override, intentional_deadline_applies, global_deadline, timeout
            request_timeout = (spec.request_timeout_seconds if spec.request_timeout_seconds is not None
                               else run.config.request_timeout_seconds)
            if deadline_override is not None:
                timeout_override = min(timeout_override or request_timeout,
                                       deadline_override - clock.monotonic())
            intentional_deadline_applies = timeout_override is not None and timeout_override < request_timeout
            remaining = run.deadline - clock.monotonic()
            global_deadline = remaining <= min(request_timeout, timeout_override or request_timeout)
            timeout = max(.001, min(request_timeout, timeout_override or request_timeout, remaining))
            return timeout

        def note_condition_sent():
            condition["sent"] += 1
            if condition["planned"] is not None:
                condition["not_sent"] = max(0, condition["planned"] - condition["sent"])

        def begin_attempt():
            nonlocal started, started_at, request_slot, budget_request_slot, token, pending_start
            nonlocal charged_offer_reserved
            if token is not None:
                raise RuntimeError("begin_attempt cannot assign a request slot twice")
            next_started = admission_clock() if defer_attempt else clock.monotonic()
            if defer_attempt:
                if not budget_reserved and not budget_exempt:
                    if not run.reserve_offer(target.name, gateway_probe=gateway_probe):
                        run.mark_unfinished(target.name, run._scenario_checks(spec))
                        raise _DispatchRefused
                    charged_offer_reserved = True
            if not budget_exempt and run.counted_attempted >= run.budget_used:
                raise RuntimeError("Request slot requires an unassigned charged offer")
            next_started_at = run._now()
            if not readiness and not evidence_probe:
                run.endpoint_attempt(target.name)
            if guard_transport:
                deadline.reschedule(min(run.deadline, task.get_loop().time() + request_budget()))
            # Preparation and endpoint bookkeeping must succeed before this
            # request owns a tile. No callback runs during the commit below.
            next_token = run.inflight.start(target.name)
            started, started_at, token = next_started, next_started_at, next_token
            if defer_attempt:
                run.attempted += 1
            request_slot = run.attempted - 1
            if not budget_exempt:
                budget_request_slot = run.counted_attempted
                run.counted_attempted += 1
                _request_budget_slot.set((run, budget_request_slot))
            if condition is not None:
                if not defer_condition_send:
                    note_condition_sent()
                condition["started"] += 1
                condition["running"] += 1
            run.counts[target.name] += 1
            run.active[key] += 1
            run.peak[key] = max(run.peak[key], run.active[key])
            try:
                if on_start:
                    on_start()
            finally:
                if guard_admission and run.progress:
                    # An admitted request enters transport before yielding to
                    # public progress. A synchronous observer cannot hold it
                    # past the checked admission boundary before dispatch.
                    pending_start = task.get_loop().call_soon(emit_scheduled_progress, emit_start)
                else:
                    emit_start()

        def note_transport_sent():
            nonlocal sent, pending_send
            already_sent = sent
            run.note_sent(target.name, budget_exemption)
            sent = True
            if not already_sent:
                if condition is not None and defer_condition_send:
                    note_condition_sent()
                    # A deferred start already carries the send. Otherwise refresh
                    # live and journal counts without blocking transport on progress.
                    if run.progress and pending_start is None:
                        pending_send = task.get_loop().call_soon(emit_scheduled_progress, emit_send)
                host_memory.note_activity(run.host_tracker, target.name, started=True)

        if sent_observer and client.on_sent is not _observe_transport_sent:
            client.on_sent = _observe_transport_sent
        sent_observer_token = _transport_sent_callback.set(note_transport_sent)
        try:
            if guard_transport:
                # Keep the run bound during preparation. The transport hook
                # commits the attempt and starts its request timeout.
                admission_clock()
                deadline = asyncio.timeout_at(run.deadline)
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
                    if clock.monotonic() >= run.deadline:
                        run.mark_unfinished(target.name, run._scenario_checks(spec))
                    return None
                if on_preparation_failure is not None:
                    # A failure during HTTP preparation is not an HTTP attempt.
                    if task.cancelling() > cancellations:
                        raise asyncio.CancelledError
                    if deadline.expired():
                        run.mark_unfinished(target.name, run._scenario_checks(spec))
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
            transport_cancel_requested = task.cancelling() > cancellations
            _transport_sent_callback.reset(sent_observer_token)
            if sent:
                host_memory.note_activity(run.host_tracker, target.name, started=False)
            if token is not None:
                run.active[key] -= 1
                overlap = run.inflight.finish(target.name, token)
            if pending_send is not None:
                # Immediate completions publish the same counts themselves.
                pending_send.cancel()
            if pending_start is not None:
                # An immediate transport result must still emit its start
                # before the terminal progress event.
                completed_before_progress = run._now(), (clock.monotonic()-run.start)*1000
                pending_start.cancel()
                emit_scheduled_progress(emit_start)
        # The transport catches cancellation to preserve partial output. Restore
        # propagation here, after completing the record and its live condition.
        transport_interrupted = transport_cancel_requested and record.status == states.REQUEST_CANCELLED
        if task.cancelling() > cancellations and failure is None:
            failure = asyncio.CancelledError()
            record.status, record.valid = "cancelled", False
        failure = failure or progress_error
        if isinstance(failure, asyncio.CancelledError):
            failure.giraffe_record = record
        record.completed_at = completed_before_progress[0] if completed_before_progress else run._now()
        record.identity = spec.identity
        record.request_timeout_seconds = spec.request_timeout_seconds or run.config.request_timeout_seconds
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
            record._timeout_fixture = {"setting": spec.timeout_setting, "file": run.config.custom_fixtures,
                "fixture_id": spec.fixture_id, "field": "request_timeout_seconds"}
        # These transport statuses establish the stop cause before outcome derivation.
        if record.status in {"timeout", "cancelled"}:
            try:
                run.stop_reason(target.name)
            except Exception:
                if not isinstance(failure, asyncio.CancelledError):
                    raise
                # stop_reason updates state before emitting run_stopping.
                # Finish the terminal record even if that callback fails.
                logger.exception("Progress callback failed during request cancellation")
            kind = run.stop_cause.kind if run.stop_cause is not None else None
            aborted = run.endpoint_health[target.name]["abort_reason"]
            # This target's own abort explains its cut requests better than a failure count shared by all targets.
            if kind in _REQUEST_STOPS and not (
                    aborted and kind in {states.STOP_KIND_ERROR_THRESHOLD, states.STOP_KIND_RATE_LIMIT}):
                record.termination_reason, latched_code = _REQUEST_STOPS[kind]
                record.termination_limit_seconds = (
                    run.config.max_duration_seconds if kind == states.STOP_KIND_DURATION else None)
                record.error, record.error_code, record.exception_class = (
                    f"stopped after {run.config.stop_after_errors} request errors"
                    if kind == states.STOP_KIND_ERROR_THRESHOLD else run.reason, latched_code, None)
            elif aborted:
                record.termination_reason, record.termination_limit_seconds = "endpoint_unresponsive", run.config.unresponsive_for_seconds
                record.error, record.error_code, record.exception_class = aborted, rc.ENDPOINT_UNRESPONSIVE, None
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
        record.dispatch_ms = (started-run.start)*1000 if token is not None else None
        record.timing_start_ms = ((record._timing_started_monotonic - run.start) * 1000
            if record._timing_started_monotonic is not None else record.dispatch_ms)
        if record._request_body_sent_monotonic is not None:
            record.request_body_sent_ms = (record._request_body_sent_monotonic - run.start) * 1000
        record.completed_ms = (completed_before_progress[1] if completed_before_progress
                               else (clock.monotonic()-run.start)*1000)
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
        record.answer_checked = spec.answer_checked
        record_engine_reasons(record)
        if (sent and not intentional and record.status == states.REQUEST_CANCELLED
                and (transport_interrupted or record.error_code == rc.EXTERNAL_CANCELLATION)
                and (run.suite_cancel_requested is not None and run.suite_cancel_requested()
                     or run.stop_cause is not None and run.stop_cause.kind == states.STOP_KIND_CANCELLED)
                and not cancelled_by_stop(record)):
            # A child can finish cancellation before the suite can latch its
            # stop cause. Remember which sent requests that cancellation cut.
            run.host_requests_cut_by_cancellation[target.name] += 1
        propagating_error = keep_record = False
        try:
            try:
                record = score(spec, record)
                if evaluate_record is not None:
                    evaluate_record(record)
            except Exception as exc:
                failure = failure or exc
            finally:
                # Judges, live progress and every saved file use the record only after this step.
                remove_quoted_images(record, run.images)
                keep_record = True
                run.records.append(record)
                run._observe_placement(target, record)
                _qualify_prefill(run, target, record)
                if record._service_timing_candidate is not None:
                    record.service_timing = ServiceTiming.qualified(record._service_timing_candidate, vars(record))
                    record._service_timing_candidate = None
                if record.scenario not in states.SETUP_PROBE_SCENARIOS:
                    run.saved_counts[record.target] += 1
                    run._publish_request_counts()
            if isinstance(failure, asyncio.CancelledError):
                # Scoring returns a copy; callers need this retained record.
                failure.giraffe_record = record
            # Real clients report body reads immediately, including SSE
            # comments/reasoning. Test/alternate clients can provide record evidence.
            if (not evidence_probe and not getattr(client, "reports_response_activity", False)
                    and (record.response_body_bytes or record.chunks or record.output or record.reasoning)):
                run.endpoint_response(target.name)
            if (token is not None and not readiness and not evidence_probe and record.http_status != 429
                    and no_response_failure(record, include_timeouts=not timeout_exempt_scenario(spec.scenario))
                    and not intentional and timeout_override is None
                    and deadline_override is None and spec.cancel_after_ms is None
                    and spec.cancel_after_chunks is None and not run.stop.is_set()
                    and clock.monotonic() < run.deadline):
                run.endpoint_failure(target.name, record.id)
            if record.status == "cancelled" and not intentional and timeout_override is None:
                reason = run.stop_reason(target.name)
                # Stress phases can cancel their own requests while the run continues.
                if reason or not run._stress(spec.scenario):
                    run.mark_unfinished(target.name, run._scenario_checks(spec))
            budget_only = (bool(set(spec.check_ids) & {"prefix", "prefill", "sessions", "tools"})
                           and run._reasoning_budget(record))
            if rate_limit_control and not observes_headers and record.http_status is not None:
                observe_http_status(record.http_status, record.retry_after_seconds)
            run._account_request_failure(record, spec.scenario, readiness=readiness,
                                         intentional=intentional, budget_only=budget_only)
            if budget_exempt:
                run.observations[target.name].setdefault("readiness_requests", []).append(record.id)
            if condition is not None:
                condition["running"] -= int(token is not None)
                condition["completed"] += 1
                condition["failed"] += int(run._request_failed(record))
                result_status = request_status(record.model_dump(include={"status", "score", "valid"}))
                statuses = condition.setdefault("request_statuses", {})
                statuses[result_status] = statuses.get(result_status, 0) + 1
                if record.status == "cancelled" and not intentional and (
                        run.stop.is_set() or run.reason or clock.monotonic() >= run.deadline):
                    condition["reason"] = run.condition_reason(target.name)
            # Live visualization gets measurements only, never retained response bodies.
            try:
                warning = run.timeout_watch.observe(record, (clock.monotonic() - run.start),
                    readiness=readiness, evidence_probe=evidence_probe)
                if warning is not None:
                    run.observations[target.name]["timeout_warnings"] = [
                        item for item in run.timeout_watch.warnings if item["target"] == target.name][-16:]
                    run.emit("timeout_warning", target.name, spec.scenario, timeout_warning=warning)
                request_snapshot = record.model_dump(mode="json", include={
                    "id", "target", "fixture_id", "scenario", "condition_id", "intentional", "status", "valid", "score", "outcome", "not_dispatched",
                    "elapsed_ms", "first_output_ms", "check_ids", "http_status", "retry_after_seconds", "sent",
                    "request_timeout_seconds", "termination_reason", "termination_limit_seconds",
                    "started_at", "dispatch_ms", "completed_ms", "timing_start_ms",
                    "tool_call_reply", "service_timing",
                    *({"request_body_sent_ms"} if record.request_body_sent_ms is not None else ()),
                    "timing_schema", "missing_reasons", "first_token_ms", "first_reasoning_ms", "last_output_ms",
                    "stream", "stream_end_ms", "answer_reads", "answer_chunks", "answer_chars",
                    "first_read_answer_chars", "first_read_output_tokens", "last_read_output_tokens",
                    "read_output_tokens_source",
                    "max_stream_gap_ms", "input_tokens", "output_tokens",
                    "completion_tokens", "reasoning_tokens", "cached_prompt_tokens", "finish_reason",
                })
                if record.prefill is not None:
                    request_snapshot["prefill"] = record.prefill.measurements()
                if record.outcome == "budget_exhausted":
                    # Preserve the budget predicate when live reports rebuild records,
                    # without retaining any response or reasoning content.
                    request_snapshot.update(reasoning_stripped=True, error=record.error,
                                            error_code=record.error_code)
                if record.tool_calls:
                    request_snapshot["tool_calls_stripped"] = True
                run.emit("request_completed", target.name, spec.scenario, status=record.status,
                          request_budget_exempt=budget_exempt, budget_request_slot=record._budget_request_slot,
                          condition_id=condition_id, condition_summary=dict(condition) if condition else None,
                          input_chars=request_parameters["input_chars"], requested_max_tokens=output_cap,
                          requested_input_tokens=spec.requested_input_tokens,
                          **({"user": {key: spec.workload[key] for key in ("user_id", "population", "profile", "window_id", "phase", "request_sequence", "session_id", "turn_id", "conversation_sequence", "role", "matched_work_sequence", "trigger", "heavy_profile", "cancellation_role", "cohort", "origin", "work_sequence", "activation_seconds") if key in spec.workload}} if "multi_user" in spec.check_ids else {}),
                          request_slot=request_slot, request=request_snapshot, intentional=intentional)
            except Exception:
                if not isinstance(failure, asyncio.CancelledError):
                    raise
                logger.exception("Progress callback failed during request cancellation")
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
                    if keep_record:
                        run.record_finished(record)
                except Exception:
                    logger.exception("Could not persist terminal request %s", record.id)


def record_occurrence(cycle: int, record: RequestRecord) -> None:
    record.answer_occurrence = cycle


async def group(run: _Run, target, client, specs, scenario, count=None, concurrency=1, checks=()):
    count = count if count is not None else run.config.samples
    workload = specs[0].workload if specs else {}
    request_parameters = {"concurrency": concurrency,
        "same_prompt": len({json.dumps(specs[i].messages, sort_keys=True)
                            for i in range(min(count, len(specs)))}) == 1}
    run.start_condition(target.name, scenario, workload, count, request_parameters=request_parameters)
    run.emit("scenario_started", target.name, scenario, planned_requests=count)
    if not specs:
        run.unfinished[target.name].update(checks)
        run.finish_condition(target.name, scenario, workload)
        return []
    try:
        results = [None] * count
        next_index = 0
        failed = False
        workers = []

        async def worker():
            nonlocal next_index, failed
            while next_index < count and not failed:
                if not run.allowed(target.name):
                    spec = run._spec(specs[next_index % len(specs)], scenario, checks)
                    run.mark_unfinished(target.name, run._scenario_checks(spec))
                    return
                index = next_index
                next_index += 1
                spec = run._spec(specs[index % len(specs)], scenario, checks)
                if scenario == "pack_loaded":
                    # Repeated questions use planned position regardless of completion order.
                    spec.workload = {**spec.workload, "request_index": index, "concurrency": concurrency}
                try:
                    results[index] = await run.request(
                        target, client, spec, request_parameters=request_parameters,
                        finalize_record=partial(record_occurrence, index // len(specs)))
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
            run.unfinished[target.name].update(checks)
        return result
    finally:
        run.emit("scenario_finished", target.name, scenario)
        run.finish_condition(target.name, scenario, workload)


def memory_sample(run: _Run, rss, unfinished=None):
    if run.memory_sampling_done:
        return
    run.memory_measured |= rss is not None
    limit = run.config.max_memory_mb * 1024**2
    if rss is None or run.rss_at_start_bytes is None or not limit or run.memory_limit_reached:
        return
    growth = max(0, rss - run.rss_at_start_bytes)
    if growth <= limit:
        return
    run.memory_limit_reached = True
    run.memory_interrupted_checks.update(run.pending_checks if unfinished is None else unfinished)
    if not run.memory_interrupted_checks:
        return
    run.stop_reason()
    run.memory_limit_reason = rc.reason("memory_limit_reached", growth_mib=math.ceil(growth / 1024**2),
                                         limit_mib=run.config.max_memory_mb)
    run._latch_stop(states.STOP_KIND_MEMORY,
        f"memory limit reached: RAM grew by {math.ceil(growth / 1024**2):,} MiB, "
        f"over the {run.config.max_memory_mb:,} MiB limit")
    for target, check in run.memory_interrupted_checks:
        run.unfinished[target].add(check)
    run.stop_reason()


def stop_reason(run: _Run, target: str | None = None) -> str | None:
    # A full offer budget must not hide a real stop during the drain.
    requested = run._latch_requested_stop()
    if not run.inference_finished:  # Inference limits cannot stop judging or scoring.
        if clock.monotonic() >= run.deadline:
            run.limits_reached.add("max_duration_seconds")
            if run.duration_limit_scope is None:
                run.duration_limit_scope = "gateway" if run._gateway_only_phase else "shared"
            run._latch_stop(states.STOP_KIND_DURATION)
        if run.config.unresponsive_after_failures:
            for name in run.endpoint_health:
                run._check_endpoint_watchdog(name)
        if run.endpoint_health and all(health["abort_reason"] for health in run.endpoint_health.values()):
            run._latch_stop(states.STOP_KIND_ENDPOINTS_UNRESPONSIVE,
                "; ".join(health["abort_reason"] for health in run.endpoint_health.values()))
        if run.errors >= run.config.stop_after_errors:
            run._latch_stop(states.STOP_KIND_ERROR_THRESHOLD)
        if run.rate_limit_threshold_reached:
            run._latch_stop(states.STOP_KIND_RATE_LIMIT)
    if (requested and run.reason in states.STOP_REQUEST_REASONS and run._gateway_only_phase
            and all(check in SHARED_BASELINE_EXCLUDED_WORKLOADS for _, check in run.pending_checks)
            and all(checks <= SHARED_BASELINE_EXCLUDED_WORKLOADS for checks in run.unfinished.values())
            and not any(health["abort_reason"] for health in run.endpoint_health.values())):
        # A requested stop also skips judging, which the inference deadline allows.
        run.stop_cause = replace(run.stop_cause, scope="gateway")
        run.stop_cause_sink(asdict(run.stop_cause))
    if run.stop_cause is not None and run.stop_cause.kind not in states.STOP_SOFT_KINDS and not run.stop_notified:
        run.dispatch_stopped.set()
        run.stop_notified = True
        run.emit("run_stopping", **stopping_fields(run.stop_cause))
    return (run.endpoint_health[target]["abort_reason"] if target else None) or run.reason


def check_endpoint_watchdog(run: _Run, target):
    health = run.endpoint_health[target]
    if (target in run._retired_endpoint_watchdogs or health["abort_reason"]
            or health["consecutive_failures"] < run.config.unresponsive_after_failures):
        return
    since = health["last_response_seconds"]
    if since is None:
        since = health["first_attempt_seconds"]
    silence = clock.monotonic() - run.start - since if since is not None else 0
    if silence >= run.config.unresponsive_for_seconds:
        health["abort_reason"] = (f"Endpoint {target} unresponsive: no response for {plain_number(silence)}s "
            f"after {health['consecutive_failures']} consecutive failed requests")
        run.endpoint_abort_reasons[target] = rc.reason(
            "endpoint_unresponsive", silence_seconds=float(silence),
            consecutive_failures=health["consecutive_failures"])
        run.unfinished[target].update(run.config.checks)
        run.emit("target_stopping", target, abort_reason=health["abort_reason"])


def retire_endpoint_watchdog(run: _Run, target):
    # Record an already-reached threshold before excluding later gateway
    # work, judging, and teardown from this endpoint's silence window.
    if run.config.unresponsive_after_failures and target not in run._retired_endpoint_watchdogs:
        run._check_endpoint_watchdog(target)
        run._retired_endpoint_watchdogs.add(target)


def endpoint_attempt(run: _Run, target):
    health = run.endpoint_health[target]
    if health["first_attempt_seconds"] is None:
        health["first_attempt_seconds"] = clock.monotonic() - run.start


def endpoint_response(run: _Run, target):
    health = run.endpoint_health[target]
    if health["first_attempt_seconds"] is None or health["abort_reason"]:
        return
    health.update(last_response_seconds=clock.monotonic() - run.start,
                  consecutive_failures=0, failure_request_ids=[])


def endpoint_failure(run: _Run, target, record_id=None):
    health = run.endpoint_health[target]
    if not run.config.unresponsive_after_failures or health["abort_reason"]:
        return
    health["consecutive_failures"] += 1
    if record_id is not None:
        health["failure_request_ids"].append(record_id)
    run.stop_reason()


async def monitor(run: _Run, tasks: list[asyncio.Task]) -> None:
    cancelled_targets = set()
    while not all(task.done() for task in tasks):
        await asyncio.sleep(.05)
        now = clock.monotonic()
        run.timing_health.sample(now)
        run.max_lag_ms = max(run.max_lag_ms, run.timing_health.max_lag_ms)
        if all(task.done() for task in tasks):
            return
        reason = run.stop_reason()
        if reason and reason != states.STOP_REQUEST_BUDGET:
            for task in tasks:
                if not task.done():
                    task.cancel()
            return
        for target, task in run.target_tasks.items():
            if (run.endpoint_health[target]["abort_reason"] and target not in cancelled_targets
                    and not task.done()):
                cancelled_targets.add(target)
                task.cancel()
