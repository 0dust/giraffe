"""Small local HTTP wrapper around the same suite and saved reports as the CLI."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import queue
import re
import secrets
import struct
import subprocess
import sys
import socket
import tempfile
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
from contextlib import asynccontextmanager, closing, contextmanager, nullcontext
from datetime import datetime, timezone
from email.utils import formatdate
from functools import lru_cache, partial, wraps
from ipaddress import IPv4Address, IPv6Address
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response,
                               StreamingResponse)
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from anyio import CancelScope
from pydantic import Field, ValidationError

from giraffe import clock
from . import states
from giraffe import __version__

from . import baselines
from .analysis_wire import (
    ExperimentRequest, ExperimentResponse, RecheckRequest, RecheckResponse,
    public_experiment, public_reason, public_recheck,
)
from .caps import (
    MAX_BASELINE_NAME_CHARS, MAX_LIVE_CONDITIONS, MAX_LIVE_EVENTS,
    MAX_LIVE_PHASES, MAX_LIVE_REQUESTS,
    MAX_SESSION_CREDENTIALS, MAX_WEB_IDENTIFIER_CHARS,
)
from giraffe.configuration_errors import configuration_errors as _configuration_errors
from giraffe.capabilities import capabilities
from giraffe.conditions import ConditionRequestIndex, aggregate_conditions, condition_aggregate, planned_conditions
from giraffe.deployment import probe_context_windows, safe_config, sanitize
from giraffe.fixtures import custom_fixtures_used, load_custom_fixtures
from giraffe.latency import load_observations
from giraffe.models import (ConfigDraft, CleanupCriteria, DatasetScorer, Model, PrefillEvidence,
                            RequestRecord, RunConfig, RunReport, ScaleDownMarker)
from giraffe.models import known_request_counts, unavailable_request_counts
from giraffe.planning import request_plan
from giraffe.open_files import open_file_guard
from giraffe.preflight import APIKeyInput, ConnectionTest, ModelDiscovery, PreflightError, TokenizerSelection, attach_api_key
from giraffe.preflight import check_connection as _check_connection, discover_models as _discover_models
from giraffe.reporting import (_safe_answer_request_id, _saved_answer_change_rows,
                               compare_baseline, comparison_target_name, refresh_saved_observations,
                               report_write_warning, reproduction_export,
                               retained_check, save_failure_summary, write_comparison_report, write_report)
from giraffe.report_stream import expanded_report_chunks
from giraffe.request_pack import pack_preview
from giraffe.resources import PhaseSampler, SAMPLING
from giraffe.runner import run_suite
from giraffe.runner import (record_sink, request_counts_sink, stop_cause_sink, StopCause, cause_of, stop_kind_of,
                            stopping_fields, finished_fields, latch_report_cancellation)
from giraffe.diagnostics import configure_logging, run_logging
from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe import report_html, run_wire
from giraffe.transport import inference_header_bindings
from giraffe.storage import (DEFAULT_LIMITS, apply_cleanup, automatic_cleanup, check_start, cleanup_plan,
                             is_giraffe_run, remove_abandoned_pages, run_alive, set_kept, storage_summary, update_metadata,
                             Heartbeat, write_metadata, metadata_lock as storage_metadata_lock, FolderBusy,
                             run_folder_lock, take_run_folder_lock,
                             derived_run_metadata, update_metadata_if, run_lock, is_baseline_path,
                             read_run_metadata, UnreadableMetadataError, publish_recovered_report, report_facts,
                             RecoverySelection, committing, select_recovery, validated_report_identity,
                             ReportFacts, ReportUnreadableError, open_run_file, NO_RECOVERY, recovery_attempts,
                             run_recovery, UNREADABLE_RUN_REASON,
                             _read as read_saved_metadata)
from giraffe import storage as _storage


logger = logging.getLogger(__name__)
# Event-loop runner for the web's loop threads; tests may inject a factory (e.g. a virtual loop).
_RUN_LOOP_FACTORY = asyncio.Runner


def write_existing_metadata(directory: Path, values: dict) -> None:
    """Publish .web.json into an existing run directory; never creates it (R-f)."""
    _storage._write_metadata(directory, values)


_EVENT_WAIT_SECONDS = 10.0
_SCALE_DOWN_ACK_SECONDS = 5.0
_RECOVERY_SECONDS = 5.0
_STATUS_UNSAVED_WARNING = "Run status could not be saved to disk."
_FINALIZE_SECONDS = 12.0
_PARTIAL_REPORT_SECONDS = 30.0
_DELTA_WINDOW = 16384
_REPORT_CACHE_BYTES = 256 * 1024 * 1024
_ISOLATED_REPORT_BYTES = 256 * 1024
_JOURNAL_STOP_TAIL_BYTES = 256 * 1024
_IN_REPORT_PROCESS = False
BROWSER_DEFAULT_RUN_LIMITS = {"max_requests": 50_000, "max_duration_seconds": 7200, "concurrency": 128}


@contextmanager
def _measurement_gc():
    """Keep the pre-run heap out of GC scans and attribute remaining pauses."""
    thresholds = gc.get_threshold()
    already_frozen = bool(gc.get_freeze_count())
    gc.collect()
    if not already_frozen:
        gc.freeze()
    pauses = {"gc_pause_count": 0, "gc_pause_total_ms": 0.0, "gc_pause_max_ms": 0.0}
    began = None
    def collected(phase, info):
        nonlocal began
        if phase == "start":
            began = clock.perf_counter()
        elif began is not None:
            elapsed = (clock.perf_counter() - began) * 1000
            pauses["gc_pause_count"] += 1
            pauses["gc_pause_total_ms"] += elapsed
            pauses["gc_pause_max_ms"] = max(pauses["gc_pause_max_ms"], elapsed)
            began = None
    gc.set_threshold(thresholds[0], thresholds[1], max(thresholds[2], 1_000_000))
    gc.callbacks.append(collected)
    try:
        yield pauses
    finally:
        gc.callbacks.remove(collected)
        gc.set_threshold(*thresholds)
        if not already_frozen:
            gc.unfreeze()


def _helper_response_cost(value):
    # Transient 404/500 responses must not survive until the file changes.
    return len(value[1]) if value[0] == 200 else _REPORT_CACHE_BYTES + 1


class _ReportCache:
    def __init__(self):
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = threading.RLock()
        self.inflight = {}
        self.generation = 0

    def get(self, key, cost, factory):
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key][1]
            generation = self.generation
            flight_key = (generation, key)
            pending = self.inflight.get(flight_key)
            owner = pending is None
            if owner:
                pending = self.inflight[flight_key] = Future()
        if not owner:
            return pending.result()
        try:
            value = factory()
            size = cost(value) if callable(cost) else cost
            with self.lock:
                if generation == self.generation and size <= _REPORT_CACHE_BYTES:
                    while self.entries and self.bytes + size > _REPORT_CACHE_BYTES:
                        _, (removed, _) = self.entries.popitem(last=False)
                        self.bytes -= removed
                    self.entries[key] = (size, value)
                    self.bytes += size
            pending.set_result(value)
            return value
        except BaseException as error:
            pending.set_exception(error)
            raise
        finally:
            with self.lock:
                self.inflight.pop(flight_key, None)

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.bytes = 0
            self.generation += 1


_report_cache = _ReportCache()


def _file_revision(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns


def _gone_as_404(function):
    """Run-file readers: a run cleanup removed mid-read is "unknown run" (404), never a 500.

    Listing, detail, events, performance and condition reads check a file exists and
    then stat/open it; any of those can race ``apply_cleanup`` (C3).
    """
    @wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (FileNotFoundError, NotADirectoryError):
            raise HTTPException(404, "Unknown run") from None
    return wrapper


def _json_response(value):
    return Response(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")).encode(), media_type="application/json")


def _cached_json_response(key, factory):
    content = _report_cache.get(key, len, lambda: _json_response(factory()).body)
    return Response(content, media_type="application/json")


def _close_report_process(process):
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
    finally:
        process.stdin.close()
        process.stdout.close()


class _ReportProcess:
    """Isolate large cold parses/JSON encoding from the measurement thread's GIL."""
    def __init__(self):
        self.lock = threading.Lock()
        self.state_lock = threading.RLock()  # Shutdown can interrupt a read in another thread.
        self.process = None
        self.release = None

    def close(self):
        with self.state_lock:
            if self.release is not None:
                self.release()
                self.release = None
            self.process = None

    def _child(self):
        with self.state_lock:
            if self.process is not None and self.process.poll() is None:
                return self.process, False
            self.close()
            import giraffe
            package_file = str(Path(giraffe.__file__).resolve())
            # Pin only Giraffe; do not promote its site-packages over stdlib.
            self.process = subprocess.Popen([sys.executable, "-P", "-c",
                "import importlib.util,os,sys; protocol=os.fdopen(os.dup(1),'wb'); "
                "os.dup2(2,1); sys.stdout=sys.stderr; "
                f"spec=importlib.util.spec_from_file_location('giraffe',{package_file!r}); "
                "package=importlib.util.module_from_spec(spec); "
                "sys.modules['giraffe']=package; spec.loader.exec_module(package); "
                "from giraffe.web import _report_process_main; _report_process_main(protocol)"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.release = weakref.finalize(self, _close_report_process, self.process)
            return self.process, True

    def read(self, root, identifier, kind, target=None, window=None):
        with self.lock:
            size = (root / identifier / "report.json").stat().st_size
            timeout = 30 + size / (10 * 1024**2)
            process, needs_identity = self._child()
            request = [str(root), identifier, kind, target, window, _REPORT_CACHE_BYTES]
            # Windows selectors cannot wait on a subprocess pipe. Bound the entire exchange,
            # including a blocked write. Reap the child before joining the reader on timeout.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="giraffe-report-reader") as worker:
                try:
                    return worker.submit(self._exchange, process, needs_identity, request).result(timeout=timeout)
                except TimeoutError:
                    self.close()
                    raise HTTPException(504, "Report too large to open in the UI within "
                                        "its time limit; use giraffe report.") from None
                except BaseException:
                    self.close()
                    raise

    @staticmethod
    def _exchange(process, needs_identity, request):
        def read_exact(size):
            data = process.stdout.read(size)
            if len(data) != size:
                raise HTTPException(503, "Report reader stopped; restart giraffe ui "
                                    "from the intended Giraffe installation.")
            return data

        def send(value):
            process.stdin.write((json.dumps(value) + "\n").encode("utf-8"))
            process.stdin.flush()
            return struct.unpack("!II", read_exact(8))

        if needs_identity:
            import giraffe
            status, length = send({"identity": True})
            if status != 200 or length > 16 * 1024:
                raise HTTPException(503, "Report reader identity handshake failed. "
                                    "Restart giraffe ui from the intended installation.")
            identity = json.loads(read_exact(length))
            expected = {"file": str(Path(giraffe.__file__).resolve()), "version": giraffe.__version__}
            if identity != expected:
                raise HTTPException(503, "Report reader identity mismatch: "
                                    f"expected {expected}, received {identity}. "
                                    "Restart giraffe ui from the intended installation.")
        status, length = send(request)
        return status, read_exact(length)


def _report_process_main(protocol):
    global _IN_REPORT_PROCESS, _REPORT_CACHE_BYTES
    import httpx
    _IN_REPORT_PROCESS = True
    apps = OrderedDict()
    async def read(root, identifier, kind, target, window):
        if root not in apps:
            apps[root] = create_app(Path(root))
            if len(apps) > 2:
                apps.popitem(last=False)
        path = f"/api/runs/{identifier}" + ("/performance" if kind == "performance" else "")
        params = {key: value for key, value in (("target", target), ("window", window)) if value is not None}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=apps[root]),
                                     base_url="http://localhost",
                                     headers={"X-Giraffe-Token": apps[root].state.giraffe_token}) as client:
            response = await client.get(path, params=params)
            return response.status_code, response.content
    with _RUN_LOOP_FACTORY() as runner:
        for line in sys.stdin.buffer:
            request = json.loads(line)
            if request == {"identity": True}:
                import giraffe
                body = json.dumps({"file": str(Path(giraffe.__file__).resolve()),
                                   "version": giraffe.__version__}).encode()
                protocol.write(struct.pack("!II", 200, len(body)))
                protocol.write(body)
                protocol.flush()
                continue
            root, identifier, kind, target, window, budget = request
            _REPORT_CACHE_BYTES = budget
            if not budget:
                _report_cache.clear()
                apps.clear()
            status, body = runner.run(read(root, identifier, kind, target, window))
            protocol.write(struct.pack("!II", status, len(body)))
            protocol.write(body)
            protocol.flush()


class _RunLoop:
    """Application-owned measurement loop, reused across sequential runs."""
    def __init__(self):
        self.jobs = queue.Queue(maxsize=1)
        self.closing = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.current = None

    def busy(self):
        with self.lock:
            if self.thread is not None and not self.thread.is_alive():
                return False
            return self.current is not None or not self.jobs.empty()

    def submit(self, worker):
        with self.lock:
            if self.closing.is_set():
                raise RuntimeError("The run loop is shutting down")
            if self.thread is not None and not self.thread.is_alive():
                logger.error("Measurement thread died; restarting it")
                if self.current is not None and not self.current.future.done():
                    self.current.future.set_exception(RuntimeError("Measurement thread died"))
                self.current = None
                self.thread = None
                while not self.jobs.empty():
                    abandoned = self.jobs.get_nowait()
                    if not abandoned.future.done():
                        abandoned.future.set_exception(RuntimeError("Measurement thread died"))
                    self.jobs.task_done()
            if self.current is not None or not self.jobs.empty():
                raise RuntimeError("Previous run still stopping")
            self.jobs.put_nowait(worker)
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="giraffe-run", daemon=True)
                self.thread.start()
            worker.thread = self.thread

    def close(self):
        with self.lock:
            self.closing.set()
            current = self.current
            thread = self.thread
        if current is not None:
            current.request_stop(cancel=True)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _run(self):
        with _RUN_LOOP_FACTORY() as runner:
            while True:
                try:
                    worker = self.jobs.get(timeout=.1)
                except queue.Empty:
                    if self.closing.is_set():
                        return
                    continue
                with self.lock:
                    self.current = worker
                    closing = self.closing.is_set()
                try:
                    if closing:
                        worker.future.cancel()
                    else:
                        worker._run(runner)
                finally:
                    with self.lock:
                        self.current = None
                    self.jobs.task_done()
                    if worker.owns_loop:
                        self.closing.set()


class _RunThread:
    """One measured job; only thread-safe signals cross the loop boundary."""
    def __init__(self, operation, *, owner=None):
        self.future = Future()
        self.loop = None
        self.task = None
        self.stop = None
        self.stopping = threading.Event()
        self.cancelling = threading.Event()
        self.cancel_delivered = False
        self.operation = operation
        self.scale_down_control = None
        self.thread = None
        self.context = None
        self.owns_loop = owner is None
        self.owner = owner if owner is not None else _RunLoop()

    def start(self):
        self.context = copy_context()
        self.owner.submit(self)

    def bind_scale_down_control(self, control):
        """Called by the suite on this worker's loop, never the API loop."""
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("Scale-down control must belong to the measurement loop")
        self.scale_down_control = control

    async def submit_scale_down_marker(self, marker, *, timeout=_SCALE_DOWN_ACK_SECONDS):
        acknowledgment = Future()

        def deliver():
            if not acknowledgment.set_running_or_notify_cancel():
                return
            try:
                if (self.stopping.is_set() or self.future.done() or self.task is None
                        or self.task.done() or self.scale_down_control is None):
                    result = dict(accepted=False, event_id=marker.get("event_id"),
                        reason="The scale-down scenario is unavailable or stopping.",
                        received_ms=None, accepted_ms=None, marker=marker)
                else:
                    result = self.scale_down_control.accept_marker(marker)
                acknowledgment.set_result(result)
            except Exception as error:
                acknowledgment.set_exception(error)

        loop = self.loop
        if loop is None or loop.is_closed():
            return dict(accepted=False, event_id=marker.get("event_id"),
                reason="The scale-down scenario is unavailable or finished.",
                received_ms=None, accepted_ms=None, marker=marker)
        try:
            loop.call_soon_threadsafe(deliver)
        except RuntimeError:
            return dict(accepted=False, event_id=marker.get("event_id"),
                reason="The scale-down scenario is finished.",
                received_ms=None, accepted_ms=None, marker=marker)
        waiting = _completion_future(acknowledgment)
        try:
            return await asyncio.wait_for(asyncio.shield(waiting), timeout)
        except asyncio.CancelledError:
            acknowledgment.cancel()
            raise
        except TimeoutError:
            # Prevent an undelivered callback from accepting after its caller
            # times out. A delivery already running may still have an ACK.
            acknowledgment.cancel()
            if acknowledgment.done() and not acknowledgment.cancelled():
                return acknowledgment.result()
            raise

    def request_stop(self, *, cancel=False):
        self.stopping.set()
        if cancel:
            self.cancelling.set()
        loop = self.loop
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._signal)
            except RuntimeError:
                pass  # The loop finished between checking and signalling.

    def _signal(self):
        self.stop.set()
        if self.cancelling.is_set() and not self.cancel_delivered:
            self.cancel_delivered = True
            self.task.cancel()

    def _run(self, runner):
        async def run():
            self.stop = asyncio.Event()
            self.loop = asyncio.get_running_loop()
            self.task = asyncio.create_task(self.operation(self.stop))
            if self.stopping.is_set():
                self.loop.call_soon(self._signal)
            return await self.task
        if not self.future.set_running_or_notify_cancel():
            return
        try:
            result = runner.run(run(), context=self.context)
        except BaseException as error:
            try:
                self.future.set_exception(error)
            except InvalidStateError:
                logger.exception("Run future already completed while delivering its failure")
        else:
            try:
                self.future.set_result(result)
            except InvalidStateError:
                logger.exception("Run future already completed while delivering its result")


def _completion_future(future):
    wrapped = asyncio.wrap_future(future)
    # A shielded waiter may time out or be cancelled before the worker fails.
    wrapped.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    return wrapped






def _valid_budget_slot(slot, max_requests: int | None, *, source: str, run: dict) -> int | None:
    """Apply the same slot invariant at every live evidence boundary."""
    if type(slot) is not int or slot < 0:
        return None
    if max_requests is not None and slot >= max_requests:
        # The app owns this registry; rebuilding or evicting a feed cannot
        # reset a run's warning history. Standalone trackers have no registry.
        violations, lock = run.get("slot_invariant_log", (OrderedDict(), threading.Lock()))
        with lock:
            key = (run.get("id"), source)
            if key not in violations:
                violations[key] = None
                if len(violations) > 4096:
                    violations.popitem(last=False)
                logger.error("Request budget slot invariant violated (%s): slot %s exceeds limit %s",
                             source, slot, max_requests)
        return None
    return slot


def _track_live_request(job: dict, event: dict, max_requests: int | None, *, source="live") -> None:
    """Keep a bounded slot window and count completed requests evicted while running."""
    kind = event["event"]
    if kind not in {"request_started", "request_completed"}:
        return
    slot = event.get("budget_request_slot")
    if kind == "request_completed" and slot is None:
        # Local preparation failures never owned a budget traffic slot.
        return
    if event.get("request_budget_exempt"):
        return
    slot = _valid_budget_slot(slot, max_requests, source=source, run=job)
    if slot is None:
        return
    requests = job["requests"]
    summary = job["live_request_summary"]
    job["live_request_count"] = max(job["live_request_count"], slot + 1)
    if kind == "request_started":
        request = {"slot": slot, "status": "running", "target": event.get("target"),
                   "scenario": event.get("scenario"), "condition_id": event.get("condition_id"),
                   "fixture_id": event.get("fixture_id")}
    elif event.get("request"):
        request = {**event["request"], "slot": slot, "intentional": event.get("intentional", False)}
    else:
        return
    if isinstance(event.get("user"), dict):
        request["workload"] = {key: value for key, value in event["user"].items()
                               if key in {"user_id", "population", "profile", "window_id", "phase", "request_sequence", "session_id", "turn_id", "conversation_sequence", "role", "matched_work_sequence", "trigger", "heavy_profile", "cancellation_role", "cohort", "origin", "work_sequence", "activation_seconds"}
                               and (type(value) is int or isinstance(value, str) and len(value) <= 128
                                    or key == "activation_seconds" and type(value) is float
                                    and math.isfinite(value) and value >= 0)}
    request.update({key: event.get(key) for key in
                    ("input_chars", "requested_max_tokens", "requested_input_tokens")})
    if summary["through_slot"] is not None and slot <= summary["through_slot"]:
        if kind == "request_completed" and slot in job["evicted_running"]:
            job["evicted_running"].remove(slot)
            summary["statuses"]["running"] -= 1
            status = request["status"]
            summary["statuses"][status] = summary["statuses"].get(status, 0) + 1
        elif kind == "request_completed" and event.get("uncounted_evicted_completion"):
            summary["evicted"] += 1
            status = request["status"]
            summary["statuses"][status] = summary["statuses"].get(status, 0) + 1
        return
    out_of_order = slot not in requests and bool(requests) and slot < next(reversed(requests))
    requests[slot] = request
    if out_of_order:
        job["requests"] = requests = OrderedDict(sorted(requests.items()))
    while len(requests) > MAX_LIVE_REQUESTS:
        evicted_slot, evicted = requests.popitem(last=False)
        summary["evicted"] += 1
        summary["through_slot"] = evicted_slot
        status = evicted["status"]
        summary["statuses"][status] = summary["statuses"].get(status, 0) + 1
        if status == "running":
            job["evicted_running"].add(evicted_slot)



def _track_live_progress(job: dict, event: dict, max_requests: int | None) -> dict:
    """Bound live web metadata independently of the configured arrival count."""
    # Derived performance is requested separately, never copied into polling
    # progress/events (including events from third-party runner integrations).
    event = run_wire.public_progress(event)
    run_wire.remember_request_counts(job, event.get("request_counts"))
    if event.get("event") == "timeout_warning" and isinstance(event.get("timeout_warning"), dict):
        warning = deepcopy(event["timeout_warning"])
        warnings = job.setdefault("live_timeout_warnings", OrderedDict())
        warnings[warning["key"]] = warning
        warnings.move_to_end(warning["key"])
        while len(warnings) > 16:
            warnings.popitem(last=False)
    if event.get("preparation"):
        preparation = {**event["preparation"], "target": event.get("target", "")}
        scenario = preparation.get("scenario") or event.get("scenario", "")
        preparation["scenario"] = scenario
        preparations = job.setdefault("live_preparations", OrderedDict())
        key = (preparation["target"], scenario)
        preparations[key] = preparation
        preparations.move_to_end(key)
        while len(preparations) > 64:
            preparations.popitem(last=False)
    if not event["event"].startswith("condition_"):
        if not event["event"].startswith("check_") and event["event"] != "run_finished":
            if "partial_report_deadline" in job:
                event.update(phase="saving_partial_report", message="Saving partial report…")
            job["progress"] = {key: value for key, value in event.items() if key != "request_counts"}
        job["events"].append({key: value for key, value in event.items() if key != "request_counts"})
        del job["events"][:-MAX_LIVE_EVENTS]
    index = job.get("condition_requests")
    if index is None:
        index = job["condition_requests"] = ConditionRequestIndex()
    index.update(event)
    summary = event.get("condition_summary")
    if not summary and event["event"] in {"condition_planned", "condition_started", "condition_finished"}:
        summary = {key: event.get(key) for key in ("target", "condition", "planned", "planned_kind",
            "status", "sent", "started", "running", "completed", "failed", "not_sent", "reason")}
    if summary and summary.get("condition"):
        key = (summary["target"], summary["condition"]["id"])
        plan = job.get("condition_plans", {}).get(key)
        if plan and plan.get("planned_reason"):
            summary = {**summary, "planned_reason": plan["planned_reason"]}
        if (key[1] != "gateway_access" and plan and plan.get("planned") is not None
                and (summary.get("planned") is None or summary["planned"] < plan["planned"])):
            # Some executors announce successive one-request groups. Access
            # requalifies credentials and announces the entire eligible set.
            summary = {**summary, "planned": plan["planned"], "planned_kind": plan["planned_kind"]}
        summary = {**summary, **{key: value for key, value in condition_aggregate(summary).items()
                   if key not in {"status", "lifecycle_status"}}}
        index.summary(summary)
        key = (summary["target"], summary["condition"]["id"])
        if key in job["conditions"] or len(job["conditions"]) < MAX_LIVE_CONDITIONS:
            job["conditions"][key] = summary
    _track_live_request(job, event, max_requests)
    if event["event"] in {"scenario_started", "scenario_finished"}:
        job["phases"].append({key: event.get(key) for key in
            ("event", "target", "scenario", "elapsed_seconds")})
        del job["phases"][:-MAX_LIVE_PHASES]
    return event


def _validated_plan(config: RunConfig | ConfigDraft, *, pack_details: dict | None = None) -> dict:
    plan = request_plan(config, pack_details=pack_details)
    if plan["errors"]:
        raise HTTPException(422, detail=plan["errors"])
    return plan


_SHUTDOWN_SECONDS = 5
# On shutdown, report.html renders still running after this are stopped, and from then on no folder
# operation waits for a run folder's lock another holder has (see _FolderOperations).
_SHUTDOWN_RENDER_SECONDS = 10
# `giraffe ui` stops waiting for in-flight HTTP requests (a report.html download rendering, say) after this;
# shutdown then stops their renders.
HTTP_SHUTDOWN_SECONDS = 10
_LOCAL_AUTHORITY = re.compile(
    r"(?P<host>localhost|[0-9.]+|\[[0-9a-f:.]+\])(?::(?P<port>[0-9]+))?",
    re.IGNORECASE | re.ASCII,
)


def _is_local_authority(authority: str) -> bool:
    """Validate the complete Host value without resolving an untrusted DNS name."""
    match = _LOCAL_AUTHORITY.fullmatch(authority)
    if match is None:
        return False
    if match["port"] is not None:
        port = match["port"].lstrip("0") or "0"
        if len(port) > 5 or int(port) > 65535:
            return False
    host = match["host"]
    if host.lower() == "localhost":
        return True
    try:
        address = IPv6Address(host[1:-1]) if host.startswith("[") else IPv4Address(host)
    except ValueError:
        return False
    return address.is_loopback


class TargetAPIKey(APIKeyInput):
    target: str
    url: str


class SessionCredentials(Model):
    api_keys: list[TargetAPIKey] = Field(default_factory=list, exclude=True, repr=False,
                                       max_length=MAX_SESSION_CREDENTIALS)

    def attach_api_keys(self, config: RunConfig | ConfigDraft) -> None:
        seen = set()
        for credential in self.api_keys:
            target = next((t for t in config.targets
                           if t.name == credential.target and t.url == credential.url), None)
            if target is None or credential.target in seen:
                raise HTTPException(422, "Each session API key must match one configured target and URL.")
            seen.add(credential.target)
            try:
                attach_api_key(target, credential.api_key)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None


class StartRun(SessionCredentials):
    config: RunConfig
    baseline_id: str | None = None
    mode: Literal["normal", "cold-start"] = "normal"
    restart_target: str | None = None


class CleanupRequest(CleanupCriteria):
    ids: list[str]


class KeepRun(Model):
    keep: bool = Field(strict=True)


class CompareRun(Model):
    baseline_id: str = Field(min_length=1, max_length=MAX_WEB_IDENTIFIER_CHARS)


class DatasetPreview(Model):
    text: str
    format: Literal["csv", "json"]
    input_field: str | None = None
    expected_field: str | None = None
    scorer: DatasetScorer = "judge"


class TryExample(SessionCredentials):
    config: ConfigDraft
    fixture_id: str
    target_name: str


class SaveBaseline(Model):
    run_id: str
    name: str = Field(min_length=1, max_length=MAX_BASELINE_NAME_CHARS)
    replace: bool = False


async def discover_models(body: ModelDiscovery, *, allow_manual: bool = False) -> dict:
    try:
        return await _discover_models(body, allow_manual=allow_manual)
    except PreflightError as error:
        raise HTTPException(422, str(error)) from None


class ConnectionTestFailed(HTTPException):
    """A failed connection test. ``detail`` names the problem; ``server_message`` is the server's own
    sanitized words, a separate response field so the detail never carries them."""

    def __init__(self, error: PreflightError):
        super().__init__(422, str(error))
        self.server_message = error.server_message

    def response(self) -> JSONResponse:
        return JSONResponse(status_code=self.status_code, content={
            "detail": self.detail, **({"server_message": self.server_message} if self.server_message else {})})


async def check_connection(body: ConnectionTest) -> dict:
    try:
        return await _check_connection(body)
    except PreflightError as error:
        raise ConnectionTestFailed(error) from None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(path: Path, value: dict, *, create: bool = True) -> None:
    if path.name == ".web.json":
        # Updates of an existing run never recreate a deleted run directory (R-f).
        (write_metadata if create else write_existing_metadata)(path.parent, value)
    else:
        from .reporting import _atomic_write_chunks
        _atomic_write_chunks(path, (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n",))


def _read(path: Path) -> dict:
    # Bounded like every run-metadata read (.web.json, summary.json, baseline.json).
    return _storage.read_json_object(path)


def _directory(root: Path, identifier: str) -> Path:
    if not baselines.valid_identifier(identifier):
        raise HTTPException(404, "Unknown run or baseline")
    path = root / identifier
    if _storage.is_link(root) or _storage.is_link(path) or path.resolve().parent != root.resolve():
        raise HTTPException(404, "Unknown run or baseline")
    return path



def _report(path: Path) -> RunReport:
    if _storage.is_link(path):
        raise HTTPException(404, "Report unavailable")
    try:
        return _parsed_report(str(path), *_file_revision(path))
    except ValidationError as exc:
        if schema := next((item["msg"] for item in exc.errors(include_url=False) if item["type"] == "report_schema"), None):
            raise HTTPException(410, schema) from exc
        message = "Report unavailable or unreadable"
        if "SHA-256 mismatch" in str(exc):
            message += ": saved input SHA-256 mismatch"
        raise HTTPException(404, message) from exc
    except (OSError, ValueError) as exc:
        message = "Report unavailable or unreadable"
        if "SHA-256 mismatch" in str(exc):
            message += ": saved input SHA-256 mismatch"
        raise HTTPException(404, message) from exc


def _parsed_report(path: str, modified: int, size: int, inode: int, changed: int) -> RunReport:
    return _report_cache.get(("parsed", path, modified, size, inode, changed), max(size * 16, 1024),
        lambda: RunReport.model_validate_json(_read_run_text(Path(path))))


def _read_run_text(path: Path) -> str:
    with os.fdopen(open_run_file(path), encoding="utf-8") as stream:
        return stream.read()


_parsed_report.cache_clear = _report_cache.clear


class _WorkerCompletion(asyncio.Future):
    def cancel(self, msg=None):
        # Raw Task.cancel() cannot interrupt a running thread. Defer delivery
        # until its completion callback, without retrying an already-cancelled await.
        return False


async def _finish_shielded(task):
    completed = _WorkerCompletion()
    task.add_done_callback(lambda _: completed.set_result(None))
    cancelled = None
    with CancelScope(shield=True):
        try:
            await completed
        except asyncio.CancelledError as error:
            cancelled = error
    try:
        result = task.result()
    except BaseException:
        if cancelled is not None:
            raise cancelled
        raise
    return result, cancelled


class _FolderOperations:
    """I3: every UI write in a run folder under its .report.lock is one operation, and the server owns it.

    An operation is a task of this registry, never of the request that asked for it. In order it waits for
    the folder's lock on the event loop (no worker thread waits), runs its writer in a worker thread holding
    the lock, publishes or discards the page it prepared, and releases the lock in its own `finally`, only
    once that worker returned. The caller awaits the result shielded: cancelling the request neither
    cancels nor splits the operation (the caller re-raises its cancellation once the operation finished).

    A lock file that cannot be opened or locked (an OSError such as ENOSPC) does not stop the operation: the
    writer's own `run_folder_lock` raises it (storage.FolderLock), so each writer handles it exactly as a
    failed write of its own.

    Shutdown (`stop`, then `drain`): `grace` seconds after shutdown started, an operation waiting for a
    lock another holder has stops waiting, and from then on none waits: a page records that report.html was
    not written (interrupted); a JSON write is cancelled. An operation whose worker runs is awaited: the
    render child is stopped at shutdown and JSON writes are short.
    """

    def __init__(self):
        self._tasks: set[asyncio.Task] = set()
        self._stopping = asyncio.Event()
        self._timer: asyncio.TimerHandle | None = None

    async def write(self, directory: Path, write, *, wait: bool = True):
        """`write()` in a worker thread holding the folder's lock; its result. FolderBusy when `wait` is off
        and another holder has the lock (nothing is written)."""
        return await self._owned(self._write(directory, write, wait))

    async def page(self, directory: Path, admission: asyncio.Semaphore, **options) -> report_html.HTMLResult:
        """report.html for a run folder: render admission, then the render in a worker thread (no lock), then
        the folder's lock and the replacement in a worker thread. Admission is kept through the replacement,
        so a download admitted next finds the published page."""
        return await self._owned(self._page(directory, admission, options))

    @property
    def tasks(self) -> set[asyncio.Task]:
        return set(self._tasks)

    def stop(self, grace: float) -> None:
        """Shutdown started: lock waits end `grace` seconds from now."""
        if self._timer is None and not self._stopping.is_set():
            self._timer = asyncio.get_running_loop().call_later(grace, self._stopping.set)

    async def drain(self) -> None:
        """Every operation finished (bounded once `stop` was called)."""
        while self._tasks:
            await asyncio.wait(set(self._tasks))
        if self._timer is not None:
            self._timer.cancel()
        self._stopping.set()

    async def _owned(self, operation):
        task = asyncio.create_task(operation)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        result, cancelled = await _finish_shielded(task)
        if cancelled is not None:
            raise cancelled
        return result

    async def _write(self, directory, write, wait):
        lock = await self._lock(directory, wait)
        if lock is None:
            raise asyncio.CancelledError("the UI server stopped before the folder's lock was free")
        with lock:
            return await self._worker(write)

    async def _page(self, directory, admission, options):
        async with admission:
            prepared = await self._worker(report_html.prepare_report_html, directory, **options)
            if isinstance(prepared, report_html.HTMLResult):
                return prepared
            try:
                lock = await self._lock(directory, True) if prepared.in_folder else nullcontext()
                if lock is None:
                    return report_html.HTMLResult(report_html.INTERRUPTED, detail="interrupted", warning=(
                        report_html.html_warning(report_html.INTERRUPTED, directory=directory)))
                with lock:
                    try:
                        return await self._worker(prepared.publish)
                    finally:
                        prepared.discard()
            finally:
                prepared.discard()

    async def _lock(self, directory, wait):
        """The folder's lock, waited for on the event loop; None once shutdown's grace period ended while
        another holder has it. FolderBusy when `wait` is off and another holder has it."""
        delay = 0.002
        while (lock := take_run_folder_lock(directory)) is None:
            if not wait:
                raise FolderBusy(f"{directory} is locked by another writer")
            if self._stopping.is_set():
                return None
            try:
                await asyncio.wait_for(self._stopping.wait(), delay)
            except TimeoutError:
                pass
            delay = min(delay * 2, 0.05)
        return lock

    @staticmethod
    async def _worker(function, *args, **kwargs):
        """`function` in a worker thread; a cancellation is delivered only once it returned."""
        result, cancelled = await _finish_shielded(asyncio.create_task(run_in_threadpool(function, *args, **kwargs)))
        if cancelled is not None:
            raise cancelled
        return result


class _PageNotGenerated(Exception):
    """A download could not produce report.html; the message is its one-line reason."""


class _ReportDownload(Response):
    """report.json streamed, or report.html: the saved page when current, else a child-process render."""

    def __init__(self, path, extension, identifier, json_lock, render, record_resources, render_admission):
        super().__init__()
        self.path, self.extension, self.identifier = path, extension, identifier
        self.json_lock, self.render, self.record_resources = json_lock, render, record_resources
        self.render_admission = render_admission

    async def produce(self, output):
        """Write the response file; returns a cancellation deferred until a worker thread finished, if any.

        A page that is not current waits for render admission on the event loop, never in a worker
        thread, so queued downloads leave the server's threads to other requests. After admission the
        writer looks again for a current page (another render may have saved it) before rendering."""
        if self.extension == "html":
            async with self.render_admission:
                return (await _finish_shielded(asyncio.create_task(run_in_threadpool(self.generate, output))))[1]
        return (await _finish_shielded(asyncio.create_task(run_in_threadpool(self.generate, output))))[1]

    async def stream_current_page(self, scope, receive, send) -> bool:
        """The fast path: the folder's page when it is current, opened once, checked and streamed from that
        same handle. No lock, no admission and no copy: a page is only ever replaced by rename."""
        sampler = PhaseSampler("download_html")
        with sampler:
            page = await run_in_threadpool(report_html.open_current_page, self.path.parent)
        if page is None:
            return False
        try:
            await run_in_threadpool(self.record_resources, self.path.parent, sampler)
            size = os.fstat(page.fileno()).st_size
            response = StreamingResponse(iter(lambda: page.read(64 * 1024), b""), media_type="text/html",
                                         headers={"Content-Length": str(size), "Content-Disposition":
                                                  f'attachment; filename="giraffe-{self.identifier}.html"'})
            await response(scope, receive, send)
        finally:
            page.close()
        return True

    def generate(self, output):
        if self.extension == "html":
            directory = self.path.parent
            # A report.json replaced during the render discards that page; the newer one is exported.
            for _ in range(2):
                result = report_html.write_report_html(directory, output=output, render=self.render,
                                                       reuse_current=True)
                if result.status == report_html.WRITTEN:
                    return
                if isinstance(result.error, report_html.ReportUnreadable):
                    raise result.error  # Unreadable like a missing report: 404, as for report.json.
                if result.status != report_html.DISCARDED:
                    logger.warning("report.html for %s could not be generated: %s", directory,
                                   result.detail, exc_info=result.error)
                    raise _PageNotGenerated(result.detail or result.status)
                if not self.path.is_file():
                    raise FileNotFoundError(self.path)
            raise _PageNotGenerated("the report changed while it was exported; try again")
        with output.open("x", encoding="utf-8") as stream:
            with closing(expanded_report_chunks(self.path)) as chunks:
                for chunk in chunks:
                    stream.write(chunk)

    async def __call__(self, scope, receive, send):
        if self.extension == "html" and await self.stream_current_page(scope, receive, send):
            return
        with tempfile.TemporaryDirectory(prefix="giraffe-response-") as temporary:
            output = Path(temporary) / ("report." + self.extension)
            # JSON downloads stream in this process, one at a time. HTML renders wait for
            # the server's render admission (see produce), never behind a JSON download.
            async with self.json_lock if self.extension == "json" else nullcontext():
                sampler = PhaseSampler("download_" + self.extension)
                try:
                    with sampler:
                        cancelled = await self.produce(output)
                except _PageNotGenerated as error:
                    reason = str(error).rstrip(".")
                    raise HTTPException(500, f"The HTML report could not be generated: {reason}.") from error
                except (OSError, ValueError) as error:
                    message = "Report unavailable or unreadable"
                    if "SHA-256 mismatch" in str(error):
                        message += ": saved input SHA-256 mismatch"
                    raise HTTPException(404, message) from error
                _, resource_cancelled = await _finish_shielded(asyncio.create_task(
                    run_in_threadpool(self.record_resources, self.path.parent, sampler)))
                if cancelled is not None or resource_cancelled is not None:
                    raise cancelled or resource_cancelled
            # Slow clients retain only their temporary file, never the render lease.
            response = FileResponse(output, filename=f"giraffe-{self.identifier}.{self.extension}",
                                    media_type="application/json" if self.extension == "json" else "text/html")
            await response(scope, receive, send)


def _targets(config: dict) -> list[dict]:
    return [{key: target.get(key, "") for key in ("name", "model", "url")}
            | {key: target.get(key) for key in ("metrics_profile", "metrics_url")}
            for target in config.get("targets", [])]


def _bootstrap_config(defaults: dict | None) -> dict:
    config = RunConfig(targets=[{"name": "local", "url": "http://localhost:11434/v1",
                                 "model": "placeholder"}]).model_dump(mode="json")
    config["targets"][0]["model"] = ""
    if defaults is None:
        config.update(BROWSER_DEFAULT_RUN_LIMITS)
    else:
        # Launcher-provided settings are validated there; preserve a blank model for first use.
        config.update(defaults)
    config["restart_target"] = None
    return config


def create_app(runs_dir: Path = Path("runs"), defaults: dict | None = None, *,
               token: str | None = None,
               allow_restart_command: bool = False,
               host: str = "127.0.0.1",
               port: int = 8765,
               max_total_storage: int = DEFAULT_LIMITS["max_total_storage"],
               min_free_disk: int = DEFAULT_LIMITS["min_free_disk"],
               max_run_storage: int = DEFAULT_LIMITS["max_run_storage"],
               auto_cleanup: dict | None = None) -> FastAPI:
    configure_logging()
    launch_token = token if token is not None else secrets.token_urlsafe(32)
    if not launch_token:
        raise ValueError("UI access token must not be empty")
    local_host = _is_local_authority(f"[{host}]" if ":" in host and not host.startswith("[") else host)
    limits = {"max_total_storage": max_total_storage, "min_free_disk": min_free_disk,
              "max_run_storage": max_run_storage}
    if any(type(value) is not int or value < 0 for value in limits.values()):
        raise ValueError("Storage limits must be non-negative integers; 0 disables a limit")
    policy = CleanupCriteria.model_validate(auto_cleanup or {}).model_dump(exclude_none=True)
    root = Path(runs_dir).resolve()
    baseline_root = baselines.baseline_directory(root)
    active: dict = {}
    run_loop = _RunLoop()
    report_process = _ReportProcess()
    # Completed feeds remain briefly addressable for the final long poll. Full
    # detail on disk is the reset source after a restart or feed eviction.
    feeds: OrderedDict[str, dict] = OrderedDict()
    start_lock = asyncio.Lock()
    recovery_pause = threading.Event()
    json_download_lock = asyncio.Lock()
    # report.html is rendered only in these child processes, never in the server (L1).
    page_renders = report_html.ChildRenders()
    # Every page this server writes is admitted here, on the event loop, before it takes a worker
    # thread: queued renders wait without one, and at most CONCURRENT_RENDERS render at once.
    render_admission = asyncio.Semaphore(report_html.CONCURRENT_RENDERS)

    # Every write under a run folder's .report.lock (a run's final report, recovery, a comparison, a page).
    folder_operations = _FolderOperations()

    async def write_page(directory: Path, **options) -> report_html.HTMLResult:
        """report.html for a run folder, as one operation of the server (see _FolderOperations)."""
        return await folder_operations.page(directory, render_admission, **options)
    # Starts that have been admitted to the queue for start_lock (waiting or
    # holding it). Reserved before awaiting the lock so a later probe cannot
    # overtake an earlier start while cleanup or comparison holds the lock.
    starting = 0
    connection_pending = False
    unsaved_metadata: dict[str, dict] = {}
    metadata_lock = storage_metadata_lock
    # Per-run count of this process's .web.json status writes (under metadata_lock):
    # a feed update carries the count it was read at, so an older read never steps a
    # feed back past a newer pushed update.
    metadata_revisions: dict[str, int] = {}
    last_auto_cleanup: dict = {}
    observation_cache: dict = {}
    live_journals: OrderedDict = OrderedDict()
    live_journal_lock = threading.Lock()
    live_journal_stops: OrderedDict = OrderedDict()
    live_journal_stop_lock = threading.Lock()
    slot_invariant_log = (OrderedDict(), threading.Lock())
    # Microsecond epoch remains exact in JavaScript numbers. Allocate cursors
    # across journal generations so replacement/reopened files invalidate clients.
    journal_cursor = clock.time_ns() // 1000

    def journal_live_state(directory: Path, after: int | None = None) -> dict:
        """Tail CLI warnings and bounded request measurements without retaining bodies."""
        nonlocal journal_cursor
        with live_journal_lock:
            path = directory / "evidence.jsonl"
            if _storage.is_link(path):
                return {}
            try:
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino)
                cached = live_journals.get(directory.name)
                if cached is None or cached["identity"] != identity or stat.st_size < cached["offset"]:
                    journal_cursor += 1
                    cached = {"id": directory.name, "slot_invariant_log": slot_invariant_log,
                              "identity": identity, "offset": 0, "warnings": OrderedDict(),
                              "seq": journal_cursor, "reset_after": journal_cursor,
                              "config": metadata(directory).get("config", {}),
                              **finished_fields(None, None),
                              "request_versions": OrderedDict(), "progress": {},
                              "requests": OrderedDict(), "live_request_count": 0,
                              "live_request_summary": {"evicted": 0, "through_slot": None, "statuses": {}},
                              "evicted_running": set()}
                with os.fdopen(open_run_file(path), "rb") as stream:
                    stream.seek(cached["offset"])
                    while line := stream.readline():
                        if not line.endswith(b"\n"):
                            break  # Retry an incomplete append on the next poll.
                        cached["offset"] = stream.tell()
                        journal_cursor += 1
                        cached["seq"] = journal_cursor
                        try:
                            value = json.loads(line)
                        except (ValueError, UnicodeError):
                            continue
                        if isinstance(value, dict) and value.get("type") == "header":
                            manifest = value.get("manifest")
                            config = manifest.get("config") if isinstance(manifest, dict) else None
                            if isinstance(config, dict):
                                cached["config"] = config
                            continue
                        if isinstance(value, dict) and value.get("type") == "stop_cause":
                            cause = cause_of(value)
                            cached.update(stopping_fields(cause))
                            continue
                        if isinstance(value, dict) and value.get("type") == "record":
                            record = value.get("record")
                            if isinstance(record, dict) and record.get("status") in {"completed", "failed", "timeout", "cancelled"}:
                                # Explicit measurement allowlist: journal records can contain full responses.
                                request = {key: record[key] for key in (
                                    "id", "target", "fixture_id", "scenario", "condition_id", "intentional",
                                    "status", "valid", "score", "elapsed_ms", "first_output_ms", "check_ids",
                                    "http_status", "request_timeout_seconds", "termination_reason",
                                    "termination_limit_seconds", "started_at", "dispatch_ms", "completed_ms",
                                    "timing_start_ms", "request_body_sent_ms", "timing_schema", "first_token_ms",
                                    "first_reasoning_ms", "last_output_ms", "stream", "stream_end_ms",
                                    "answer_reads", "answer_chunks", "answer_chars", "first_read_answer_chars",
                                    "first_read_output_tokens", "last_read_output_tokens", "read_output_tokens_source",
                                    "max_stream_gap_ms", "input_tokens", "output_tokens", "completion_tokens",
                                    "reasoning_tokens", "cached_prompt_tokens", "finish_reason",
                                    "input_chars", "requested_max_tokens", "requested_input_tokens") if key in record}
                                if isinstance(record.get("prefill"), dict) and PrefillEvidence.request_is_eligible(
                                        status=record.get("status"), http_status=record.get("http_status"),
                                        identity=record.get("identity"), scenario=record.get("scenario")):
                                    with contextlib.suppress(ValidationError):
                                        timing = PrefillEvidence.model_validate(record["prefill"], strict=True)
                                        request["prefill"] = timing.measurements()
                                if type(value.get("sent")) is bool:
                                    request["sent"] = value["sent"]
                                elif type(record.get("sent")) is bool:
                                    request["sent"] = record["sent"]
                                budget_slot = value.get("budget_request_slot")
                                if (value.get("budget_exempt") or not isinstance(budget_slot, int)
                                        or isinstance(budget_slot, bool) or budget_slot < 0):
                                    continue
                                through = cached["live_request_summary"]["through_slot"]
                                late = through is not None and budget_slot <= through
                                # The runner writes one terminal record per slot; the
                                # append cursor consumes it once, including late outcomes.
                                _track_live_request(cached, {"event": "request_completed",
                                    "uncounted_evicted_completion": late,
                                    "request_slot": value.get("request_slot"), "budget_request_slot": budget_slot,
                                    "request_budget_exempt": value.get("budget_exempt", False),
                                    "request": request,
                                    "intentional": record.get("intentional", False),
                                    **{key: record.get(key) for key in (
                                        "input_chars", "requested_max_tokens", "requested_input_tokens")}},
                                    cached["config"].get("max_requests"), source="replay")
                                versions = cached["request_versions"]
                                if not value.get("budget_exempt") and budget_slot in cached["requests"]:
                                    versions[budget_slot] = cached["seq"]
                                for evicted_slot in list(versions):
                                    if evicted_slot not in cached["requests"]:
                                        cached["reset_after"] = max(cached["reset_after"], versions.pop(evicted_slot))
                            continue
                        if isinstance(value, dict) and value.get("type") == "request_counts":
                            counts = known_request_counts({key: child for key, child in value.items() if key != "type"})
                            run_wire.remember_request_counts(cached, counts)
                            continue
                        event = value.get("progress", {}) if isinstance(value, dict) else {}
                        if not isinstance(event, dict):
                            continue
                        # Journal progress carries request bodies and condition state in
                        # other fields; replay only explicit accounting and timing.
                        cached["progress"].update({key: event[key] for key in (
                            "completed", "max_requests", "planned_total", "elapsed_seconds")
                            if key in event and (event[key] is None or type(event[key]) in (int, float))})
                        if event.get("event") != "timeout_warning":
                            continue
                        warning = event.get("timeout_warning")
                        if not isinstance(warning, dict) or not isinstance(warning.get("key"), str):
                            continue
                        warnings = cached["warnings"]
                        warnings[warning["key"]] = warning
                        warnings.move_to_end(warning["key"])
                        while len(warnings) > 16:
                            warnings.popitem(last=False)
                live_journals[directory.name] = cached
                live_journals.move_to_end(directory.name)
                while len(live_journals) > 16:
                    live_journals.popitem(last=False)
                reset = after is not None and (after < cached["reset_after"] or after > cached["seq"])
                requests = {slot: row for slot, row in cached["requests"].items()
                            if after is None or reset or cached["request_versions"][slot] > after}
                return {"seq": cached["seq"], "reset": reset, "config": deepcopy(cached["config"]),
                        **{key: cached[key] for key in stopping_fields(None)},
                        "idle": after == cached["seq"] and not reset,
                        "timeout_warnings": deepcopy(list(cached["warnings"].values())),
                        "requests": deepcopy(requests), "progress": deepcopy(run_wire.progress_snapshot(cached)),
                        "live_request_count": cached["live_request_count"],
                        "live_request_summary": deepcopy(cached["live_request_summary"])}
            except (OSError, ValueError):
                return {}

    def journal_stop_fields(directory: Path) -> dict:
        """Find the latest journaled stop cause incrementally without parsing request rows."""
        path = directory / "evidence.jsonl"
        if _storage.is_link(path):
            return {}
        needle = b'"stop_cause"'
        overlap = len(needle) - 1
        max_cause_line = 65536
        with live_journal_stop_lock:
            try:
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino)
                cached = live_journal_stops.get(directory.name)
                if cached is None or cached["identity"] != identity or stat.st_size < cached["offset"]:
                    cached = {"identity": identity, "offset": 0, "fields": finished_fields(None, None)}
                start_offset = cached["offset"]
                with os.fdopen(open_run_file(path), "rb") as stream:
                    # Only advance through complete newline-terminated lines.
                    complete_end = stat.st_size
                    if complete_end > start_offset:
                        stream.seek(complete_end - 1)
                        if stream.read(1) != b"\n":
                            probe = complete_end
                            complete_end = start_offset
                            while probe > start_offset:
                                probe_start = max(start_offset, probe - _JOURNAL_STOP_TAIL_BYTES)
                                stream.seek(probe_start)
                                tail = stream.read(probe - probe_start)
                                nl = tail.rfind(b"\n")
                                if nl != -1:
                                    complete_end = probe_start + nl + 1
                                    break
                                probe = probe_start
                    pos = complete_end
                    found = None
                    while pos > start_offset and found is None:
                        read_start = max(start_offset, pos - _JOURNAL_STOP_TAIL_BYTES)
                        read_end = min(complete_end, pos + overlap)
                        stream.seek(read_start)
                        buf = stream.read(read_end - read_start)
                        idx = buf.rfind(needle)
                        while idx != -1:
                            ls = buf.rfind(b"\n", 0, idx)
                            if ls != -1:
                                line_start = read_start + ls + 1
                            elif read_start == start_offset:
                                line_start = start_offset
                            else:
                                # Find the newline before a stop_cause line that straddles read_start.
                                back_start = max(start_offset, read_start - max_cause_line)
                                stream.seek(back_start)
                                prefix = stream.read(read_start - back_start)
                                pls = prefix.rfind(b"\n")
                                line_start = back_start + pls + 1 if pls != -1 else (
                                    start_offset if back_start == start_offset else -1)
                            if line_start != -1:
                                stream.seek(line_start)
                                line = stream.readline(max_cause_line)
                                if line.endswith(b"\n") and line_start + len(line) <= complete_end:
                                    try:
                                        value = json.loads(line)
                                    except (ValueError, UnicodeError):
                                        value = None
                                    if isinstance(value, dict) and value.get("type") == "stop_cause":
                                        found = stopping_fields(cause_of(value))
                                        break
                            idx = buf.rfind(needle, 0, idx)
                        pos = read_start
                if found is not None:
                    cached["fields"] = found
                cached["offset"] = complete_end
                live_journal_stops[directory.name] = cached
                live_journal_stops.move_to_end(directory.name)
                while len(live_journal_stops) > 16:
                    live_journal_stops.popitem(last=False)
                return dict(cached["fields"])
            except (OSError, ValueError):
                return {}
    ContextRoute = tuple[str | None, str | None, str | None, dict[str, str]]
    context_window_cache: dict[tuple[str, str, str], tuple[dict, float, ContextRoute | None]] = {}

    def context_route(config, endpoint) -> ContextRoute | None:
        key, headers = inference_header_bindings(endpoint.api_key_env, endpoint.headers_env)
        normalized = {name.lower(): ref for name, ref in headers.items()}
        if len(normalized) != len(headers):
            return None
        return config.proxy, config.ca_bundle, key, normalized

    admission_details = {
        ("start_run", states.SERVER_RUN_ACTIVE): "A run is already active; stop it or wait for its report",
        ("start_run", states.SERVER_RUN_STOPPING): "Previous run still stopping; wait for it to finish",
        ("start_run", states.SERVER_CONNECTION_TEST): (
            "A connection test is running. Wait for its result before starting a run."),
        ("test_connection", states.SERVER_RUN_ACTIVE): (
            "A run is active. Wait for it to finish or stop it before testing another connection."),
        ("test_connection", states.SERVER_RUN_STARTING): (
            "A run is active. Wait for it to finish or stop it before testing another connection."),
        ("test_connection", states.SERVER_CONNECTION_TEST): (
            "A connection test is already running. Wait for its result."),
        ("tokenizer_preview", states.SERVER_RUN_ACTIVE): (
            "A run is active. Wait for it to finish or stop it before preparing another tokenizer."),
        ("compare", states.SERVER_RUN_ACTIVE): "Wait for the active run to finish before comparing saved reports",
    }

    def server_activities() -> frozenset[str]:
        return frozenset(code for code, present in (
            (states.SERVER_RUN_ACTIVE, bool(active)),
            (states.SERVER_RUN_STARTING, starting > 0),
            (states.SERVER_RUN_STOPPING, run_loop.busy()),
            (states.SERVER_CONNECTION_TEST, connection_pending),
        ) if present)

    @asynccontextmanager
    async def start_reservation():
        # Entered without yielding to the event loop; released on success,
        # failure, and cancellation while waiting for start_lock.
        nonlocal starting
        starting += 1
        try:
            yield
        finally:
            starting -= 1

    def admit(operation: str) -> None:
        code = states.admission_conflict(operation, server_activities())
        if code is not None:
            raise HTTPException(409, admission_details[operation, code],
                                headers={"X-Giraffe-Error-Code": code})

    def live_snapshot() -> dict:
        if not active:
            return {}
        result = dict(active)
        for key in ("requests", "conditions", "condition_plans", "live_preparations", "live_timeout_warnings", "meta"):
            result[key] = active[key].copy()
        for key in ("events", "phases"):
            result[key] = list(active[key])
        return result

    async def persist_stop(job):
        try:
            await run_in_threadpool(save_metadata, job["directory"], dict(job["meta"]))
        except OSError:
            logger.exception("Could not save announced stop cause for %s", job["id"])

    def publish(job: dict, event: dict, max_requests: int | None) -> None:
        # Called exclusively on the server loop, including worker progress.
        if job is not active or job.get("terminal"):
            return
        if event.get("event") in {"run_stopping", "run_finished"}:
            kind = event.get("stop_kind")
            fields = finished_fields(StopCause(kind, "") if kind else None, event.get("abort_reason"))
            changed = fields != run_wire.job_stop(job)
            job["stop"] = fields
            job["meta"].update(fields)
            if changed:
                saves = job.setdefault("stop_saves", set())
                task = asyncio.create_task(persist_stop(job))
                saves.add(task)
                task.add_done_callback(saves.discard)
            event = {**event, **fields}
        event = _track_live_progress(job, event, max_requests)
        if "scale_down_control" in event:
            job["scale_down_control"] = deepcopy(event["scale_down_control"])
        job["seq"] += 1
        event = {key: value for key, value in event.items() if key not in {"performance", "request_counts"}}
        event["seq"] = job["seq"]
        job["deltas"].append(event)
        del job["deltas"][:-_DELTA_WINDOW]
        if isinstance(event.get("check"), dict):
            check = event["check"]
            job["checks"][(check.get("target", event.get("target")), check.get("id"))] = check
        job["changed"].set()

    def api_report(path: str, modified: int, size: int, inode: int, changed: int) -> dict:
        return _report_cache.get(("api", path, modified, size, inode, changed), max(size * 8, 1024),
                                lambda: run_wire.api_report(_report(Path(path))))

    def cached_context_windows(config):
        from giraffe.client import models_url

        values = {}
        for target in config.targets:
            try:
                url = models_url(target.url)
                cached = (context_window_cache.get((url, target.model, target.deployment.discovery))
                          or context_window_cache.get((url, target.model, "none")))
            except httpx.InvalidURL:
                continue
            if cached is not None:
                entry, inserted_at, route = cached
                if "prefill" in config.checks and (route is None or route != context_route(config, target)):
                    continue
                try:
                    collected_at = datetime.fromisoformat(entry["collected_at"]).timestamp()
                except (KeyError, TypeError, ValueError):
                    collected_at = inserted_at
                if 0 <= time.time() - collected_at < 600:
                    values[target.name] = entry
        return values

    def preview_plan(config: RunConfig | ConfigDraft, *, pack_details: dict | None = None,
                     validate: bool = False) -> dict:
        plan = request_plan(config, pack_details=pack_details, context_windows=cached_context_windows(config),
                            observations=load_observations(root, config, cache=observation_cache))
        guard = open_file_guard(config, web=True)
        plan["open_files"] = guard
        plan["resource_issues"] = ([dict(issue, blocking=True) for issue in guard["errors"]]
                                   + [dict(issue, blocking=False) for issue in guard["warnings"]])
        plan["resource_warnings"] = guard["warnings"]
        plan["warnings"].extend(item["msg"] for item in guard["warnings"])
        if validate and plan["errors"]:
            raise HTTPException(422, detail=plan["errors"])
        return plan

    @lru_cache(maxsize=64)
    def saved_metadata(path: str, modified: int, size: int, inode: int, changed: int) -> dict:
        return run_wire.public_metadata(_read(Path(path)))

    def metadata(directory: Path) -> dict:
        path = directory / ".web.json"
        try:
            saved = saved_metadata(str(path), *_file_revision(path))
        except (OSError, ValueError):
            saved = {}
        with metadata_lock:
            cached = unsaved_metadata.get(directory.name)
            if cached is None:
                return deepcopy(saved)
            meta = deepcopy(cached)
        # A journal release saved after this server cached a status it could not
        # save (set_kept writes .web.json directly) wins on every surface.
        if saved.get("released_evidence") is not None:
            meta["released_evidence"] = deepcopy(saved["released_evidence"])
        return meta

    def merge_resources(current: dict, saved: dict) -> dict:
        resources = {**saved, **current}
        peaks = dict(saved.get("sampled_peak_rss_bytes", {}))
        for phase, peak in current.get("sampled_peak_rss_bytes", {}).items():
            previous = peaks.get(phase)
            peaks[phase] = max(previous, peak) if previous is not None and peak is not None else (
                peak if peak is not None else previous)
        if peaks:
            resources["sampled_peak_rss_bytes"] = peaks
        return resources

    def save_metadata(directory: Path, meta: dict) -> None:
        # Cross-process lock; never creates a deleted run directory (R-a, R-f): run_lock
        # raises for a missing directory and write_existing_metadata never mkdirs.
        with run_lock(directory):
            # Every persisted count copy belongs to the state being written now.
            meta = run_wire.with_state_counts(meta, meta.get("state"))
            # Strict: an unreadable file raises UnreadableMetadataError (an OSError the
            # callers report) instead of being replaced by ``meta`` alone.
            saved = read_run_metadata(directory / ".web.json")
            with metadata_lock:
                cached = deepcopy(unsaved_metadata.get(directory.name, {}))
            if (saved.get("state") in states.RUN_TERMINAL_STATES
                    and meta.get("state") in states.RUN_OWNED_STATES):
                return  # A delayed stop/status write cannot resurrect a finished job.
            states.check_run_transition(saved.get("state"), meta.get("state"))
            # Merge, never a whole-dict overwrite (R-a): fields another writer added
            # meanwhile (``giraffe report``, set_kept, recovery) survive. The web job
            # owns its error keys, so ones it no longer carries are removed.
            meta = {**{key: value for key, value in saved.items()
                       if not (key in states.RUN_ERROR_KEYS and key not in meta)}, **meta}
            if "latency_summary" in saved:
                meta["latency_summary"] = saved["latency_summary"]
            if saved.get("heartbeat_at"):
                meta["heartbeat_at"] = saved["heartbeat_at"]
            resources = merge_resources(meta.get("resources", {}), saved.get("resources", {}))
            resources = merge_resources(resources, cached.get("resources", {}))
            if resources:
                meta["resources"] = resources
            # Written without metadata_lock: a slow disk never stalls other runs' reads.
            _write(directory / ".web.json", meta, create=False)
            with metadata_lock:
                unsaved_metadata.pop(directory.name, None)
                metadata_revisions[directory.name] = metadata_revisions.get(directory.name, 0) + 1

    def record_download_resources(directory: Path, sampler: PhaseSampler) -> None:
        path = directory / ".web.json"
        # A download never adopts a legacy directory or invents lifecycle state.
        if _storage.is_link(path) or not path.is_file():
            return
        with run_lock(directory):
            try:
                meta = _read(path)
            except (OSError, ValueError):
                return
            measured = {"sampled_peak_rss_bytes": dict(sampler.peaks), "sampling": SAMPLING}
            meta["resources"] = merge_resources(measured, meta.get("resources", {}))
            with metadata_lock:
                cached = unsaved_metadata.get(directory.name)
                if cached is not None:
                    cached["resources"] = merge_resources(cached.get("resources", {}), meta["resources"])
            try:
                _write(path, meta, create=False)
            except OSError:
                pass  # Resource-only failures never cache a possibly stale lifecycle state.

    def derived_metadata(directory: Path, meta: dict, **options) -> tuple[dict, tuple[str, ...]]:
        _, changes, remove = derived_run_metadata(directory, meta=meta, **options)
        return changes, remove

    def commit_metadata(directory: Path, base: dict, compute) -> None:
        """Compare-and-set .web.json from ``base`` (R-a); never a whole-dict overwrite.

        ``compute(current)`` returns ``(changes, remove)`` or None to skip. On a
        concurrent change (set_kept, ``giraffe report``) it re-reads and recomputes
        from the newer metadata. A vanished directory is never recreated (R-f).
        OSError from the write propagates; the next sweep re-derives from the files.
        """
        current = base
        for _ in range(3):
            result = compute(current)
            if result is None:
                return
            changes, remove = result
            # Every persisted count copy belongs to the state being written (#231).
            resulting = {key: value for key, value in (current | changes).items() if key not in remove}
            normalized = run_wire.with_state_counts(resulting, resulting.get("state"))
            if isinstance(normalized.get("progress"), dict):
                # As saved_metadata does on read: the latest known snapshot is kept top-level.
                run_wire.remember_request_counts(normalized, normalized["progress"].get("request_counts"))
            changes = {**changes, **{key: normalized[key] for key in ("request_counts", "progress")
                                     if key in normalized and normalized[key] != current.get(key)}}
            changes = {key: value for key, value in changes.items()
                       if key not in current or current[key] != value}
            remove = tuple(key for key in remove if key in current and key not in changes)
            if not changes and not remove:
                return
            if not directory.is_dir() or update_metadata_if(directory, current, changes, remove):
                return
            current = read_saved_metadata(directory / ".web.json")
            if not current:
                return

    server_loop_ref: dict = {}
    unreadable_logged: set = set()

    def flush_unsaved(directory: Path) -> bool:
        """Persist a cached final status once the disk accepts it again (F10)."""
        # run_lock before metadata_lock: a stalled run lock never holds the global lock.
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(run_lock(directory))
            except OSError:
                pass  # A vanished directory is handled below.
            # metadata_lock only around the cache, never across the disk write (run_lock
            # serializes this run's writers; save_metadata pops the cache after writing).
            with metadata_lock:
                cached = unsaved_metadata.get(directory.name)
                if cached is None:
                    return True
                payload = dict(cached)
                if not directory.is_dir():
                    unsaved_metadata.pop(directory.name, None)
                    return True
            if payload.get("error_kind") == states.ERROR_KIND_STATUS_UNSAVED:
                for key in states.RUN_ERROR_KEYS:
                    payload.pop(key, None)
            elif payload.get("error"):
                payload["error"] = payload["error"].removesuffix(_STATUS_UNSAVED_WARNING).strip()
            try:
                save_metadata(directory, payload)
            except OSError:
                return False
            with metadata_lock:
                revision = metadata_revisions.get(directory.name, 0)
        reconcile_feed(directory.name, {**payload, "error": payload.get("error"),
                                        "error_id": payload.get("error_id")}, revision=revision)
        return True

    def recover_directory(directory: Path) -> bool:
        """Reconcile one run with its files, recovering its journal if needed; True if pending."""
        if is_baseline_path(directory):
            return False  # Baselines are never reconciled, recovered or logged into.
        meta = read_saved_metadata(directory / ".web.json")
        if not meta:
            try:
                read_run_metadata(directory / ".web.json")
            except UnreadableMetadataError as error:
                # Never adopted or rewritten; logged once per file revision, not every sweep.
                with contextlib.suppress(OSError):
                    key = (directory.name, *_file_revision(directory / ".web.json"))
                    if key not in unreadable_logged:
                        unreadable_logged.add(key)
                        logger.warning("Skipping run %s: %s", directory.name, error)
            return False
        # A latency-only row (standalone write_report) has no lifecycle to reconcile, and a
        # folder the server does not adopt is never written to. The projection reads both
        # as settled (none, or given_up with an intact journal), so this agrees with it.
        if not meta.get("state") or not is_giraffe_run(directory, meta):
            return False
        alive = run_alive(directory, meta)
        if meta.get("state") in states.RUN_OWNED_STATES and alive:
            return True
        # Cached per file revision: an unchanged (possibly huge) report is parsed once (C2).
        try:
            saved = report_facts(directory / "report.json")
        except ReportUnreadableError as error:
            # Never replaced or downgraded on a failed read; the next sweep retries.
            logger.warning("Could not read the report of %s (%s)", directory.name, type(error.__cause__).__name__)
            return True
        if saved is not None and not isinstance(saved, ReportFacts):
            return False  # A complete report from another schema is never rewritten.
        now = _now()

        def derived(current, report=saved):
            return derived_metadata(directory, current, report=report, alive=False, now=now)

        changes, remove = derived(meta)
        effective = {key: value for key, value in (meta | changes).items() if key not in remove}
        if saved is not None:
            # A valid report supersedes a summary left by an interrupted cleanup (F14).
            commit_report(RecoverySelection.for_report(directory, meta, saved), derived)
            return False
        # The sweep's whole decision is the projection every surface reports
        # (storage.select_recovery over this snapshot): an empty or unparseable journal, a
        # released journal, given_up and an unreadable report are never selected. A journal
        # that cannot be read now is selected; its failed rebuild counts as an attempt.
        selection = select_recovery(directory, meta)
        if selection is None:
            commit_report(RecoverySelection.for_report(directory, meta, saved), derived)
            return False
        retry_at = selection.recovery["retry_at"]
        if retry_at is not None and datetime.fromisoformat(retry_at).timestamp() > time.time():
            commit_report(RecoverySelection.for_report(directory, meta, saved), derived)
            return True
        work = dict(effective)
        if meta.get("state") in states.RUN_OWNED_STATES:
            work.update(error=states.ERROR_WRITER_STOPPED, error_kind=states.ERROR_KIND_WRITER_STOPPED)
        try:
            recovered = recover_evidence(directory, work, pause=recovery_pause)
        except Exception as error:
            return recovery_attempt_failed(selection, now, error)
        if recovery_pause.is_set():
            return True
        if recovered is None:
            # The journal can never become a report: give up once, keeping any
            # summary.json text, instead of re-parsing it every sweep (#8).
            error_id = uuid.uuid4().hex[:8]
            summary = read_saved_metadata(directory / "summary.json")
            reason = (summary.get("error") if isinstance(summary.get("error"), str) else None) or (
                "Recovery failed: the evidence journal is unrecoverable.")

            def unrecoverable(current):
                return ({"state": states.RUN_ERROR, "finished_at": current.get("finished_at") or now,
                         "error_id": error_id, "error_kind": states.ERROR_KIND_RECOVERY_FAILED,
                         "error": f"{reason} [error {error_id}]"}, states.RUN_RECOVERY_KEYS)

            if commit_selection(selection, unrecoverable):
                with run_logging(directory):
                    logger.warning("Evidence journal is unrecoverable [error %s]", error_id)
            return False
        if not directory.is_dir():
            return False  # Cleaned up meanwhile; write_report would recreate it (R-f).
        # The report write is one folder operation scheduled from the event loop (publish_and_finish_recovery).
        return _RECOVERY_WRITE, recovered, (selection, now)

    def commit_report(token: RecoverySelection, compute, *, extra: dict | None = None) -> bool:
        """Every derived-metadata commit: computed from the report.json read ``token`` names,
        and made only while report.json still reads the same (storage.committing). A valid
        report also records its ``report_identity`` (listings trust it unparsed) and
        removes the summary.json it supersedes."""
        directory = token.directory
        identity = validated_report_identity(directory / "report.json", token.report)

        def with_identity(current):
            changes, remove = compute(current, token.report)
            if identity:
                changes.update(report_identity=identity, run_id=token.report.run_id)
            return {**(extra or {}), **changes}, remove

        with run_folder_lock(directory, blocking=False), committing(token) as holds:
            if holds and directory.is_dir():
                if isinstance(token.report, ReportFacts):
                    with contextlib.suppress(OSError):
                        (directory / "summary.json").unlink(missing_ok=True)
                commit_metadata(directory, token.meta, with_identity)
            return holds

    def commit_selection(selection: RecoverySelection, compute) -> bool:
        """The sweep's metadata commits: compare-and-set from the selection's snapshot, only
        while the selection still holds (storage.committing). False when it wrote nothing."""
        with committing(selection) as holds:
            if holds:
                commit_metadata(selection.directory, selection.meta, compute)
            return holds

    def recovery_attempt_failed(selection: RecoverySelection, now: str, error: Exception) -> bool:
        """Count one failed recovery attempt (backoff, then error after RECOVERY_MAX_ATTEMPTS); True while pending.

        Only a rebuild whose selection still holds counts: a released, superseded or
        resolved rebuild writes and counts nothing (the next sweep re-derives)."""
        directory = selection.directory
        error_id = uuid.uuid4().hex[:8]
        reason = ("disk full" if getattr(error, "errno", None) == 28 else type(error).__name__)
        outcome = {}

        def failed(current):
            attempts = recovery_attempts(current) + 1
            outcome.update(terminal=attempts >= states.RECOVERY_MAX_ATTEMPTS, attempts=attempts)
            return ({"state": states.RUN_ERROR if outcome["terminal"] else states.RUN_INTERRUPTED,
                     "finished_at": current.get("finished_at") or now,
                     "error_id": error_id, "error_kind": states.ERROR_KIND_RECOVERY_FAILED,
                     "recovery_attempts": attempts,
                     "recovery_retry_at": time.time() + _RECOVERY_SECONDS * 2 ** (attempts - 1),
                     "error": f"Recovery failed: {reason} (attempt {attempts}/{states.RECOVERY_MAX_ATTEMPTS})."
                              f" [error {error_id}]"}, ())

        if not commit_selection(selection, failed):
            return False
        with run_logging(directory):
            if outcome.get("attempts", 1) <= 1:
                logger.error("Could not recover evidence [error %s]", error_id, exc_info=error)
            else:
                logger.warning("Evidence recovery attempt %s failed (%s) [error %s]",
                               outcome["attempts"], type(error).__name__, error_id)
        return not outcome.get("terminal", False)

    def publish_and_finish_recovery(directory: Path, recovered: RunReport, context: tuple) -> tuple[bool, bool]:
        """Publish and reconcile in the same folder operation. Return (pending, published_here)."""
        selection, now = context
        meta = selection.meta
        def derived(current, report):
            return derived_metadata(directory, current, report=report, alive=False, now=now)

        try:
            outcome = publish_recovered_report(directory, recovered, writer=write_report,
                                               max_run_storage=max_run_storage, selection=selection)
        except ReportUnreadableError:
            return True, False  # No write or failed attempt; the next sweep retries.
        except Exception as error:
            if not getattr(error, "json_complete", False):
                return recovery_attempt_failed(selection, now, error), False
            # report.json is durably published; only cleanup after it failed (F4, F5).
            logger.warning("Recovered report saved for %s, but cleanup failed (%s)",
                           directory.name, type(error).__name__)
            outcome = True
        try:
            on_disk = report_facts(directory / "report.json")
        except ReportUnreadableError:
            return True, False
        if not outcome:
            # Another publisher won: adopt its report.json, exactly as for a saved report.
            if on_disk is None:
                return True, False
            if isinstance(on_disk, ReportFacts):
                commit_report(RecoverySelection.for_report(directory, meta, on_disk), derived)
            return False, False
        # Tied to the rebuild: only while report.json is still the valid report read right
        # after publishing. Same metadata as `giraffe report` recovery: no error once the
        # report is saved (R-d); report_unsaved is resolved by the report.
        # The run ID and stop fields come from on_disk, the report the token (and its
        # report_identity) names, so a report another publisher put in place meanwhile
        # is never recorded under this rebuild's run ID.
        if isinstance(on_disk, ReportFacts):
            commit_report(selection.after_publish(on_disk), derived,
                          extra={"run_id": on_disk.run_id,
                                 **finished_fields(cause_of(on_disk), on_disk.abort_reason)})
        return False, True

    # Recovery's blocking work runs in worker threads and returns to the event loop; the report write is
    # then one folder operation scheduled from the loop. No worker ever waits on another worker.
    _RECOVERY_PAUSED, _RECOVERY_WRITE = object(), object()

    def recovery_directories() -> list[Path] | None:
        """The run folders recovery looks at; None when recovery must wait for another pass."""
        if (states.admission_conflict("recovery", server_activities()) is not None
                or disk_active_id() is not None):
            return None
        try:
            return list(root.iterdir())
        except (FileNotFoundError, NotADirectoryError):
            return []

    def recovery_step(directory: Path):
        """One folder's reconciliation and recovery up to its report write: whether it stays pending,
        _RECOVERY_PAUSED, or (_RECOVERY_WRITE, recovered report, context) for the loop to write."""
        if recovery_pause.is_set():
            return _RECOVERY_PAUSED
        if not directory.is_dir() or _storage.is_link(directory) or directory.name.startswith("."):
            return False
        if unsaved(directory.name) and not flush_unsaved(directory):
            return True
        return guarded_recovery(directory, recover_directory, directory)

    def guarded_recovery(directory: Path, function, *args):
        try:
            return function(*args)
        except (FileNotFoundError, NotADirectoryError):
            if directory.exists():
                logger.warning("Could not reconcile run metadata for %s (FileNotFoundError)", directory.name)
                return True
            return False  # Cleaned up mid-sweep; nothing is left to reconcile (C3).
        except OSError as error:
            logger.warning("Could not reconcile run metadata for %s (%s)", directory.name, type(error).__name__)
            return True

    async def recover_interrupted() -> bool:
        directories = await run_in_threadpool(recovery_directories)
        if directories is None:
            return True
        pending = False
        for directory in directories:
            step = await run_in_threadpool(recovery_step, directory)
            if step is _RECOVERY_PAUSED:
                return True
            if isinstance(step, tuple):
                _, recovered, context = step
                # Publishes only while the selection holds (storage.committing, under the
                # same locks): a release, an append or a lost eligibility since selection wins.
                # A folder operation that never waits: a folder another writer holds is recovered
                # on the next pass, with nothing saved and no attempt counted. Re-checks report.json
                # under the folder's and the run's locks (C1): when `giraffe report` published
                # meanwhile, its report and journal stay.
                write = partial(guarded_recovery, directory, publish_and_finish_recovery, directory,
                                recovered, context)
                try:
                    step = await folder_operations.write(directory, write, wait=False)
                except FolderBusy:
                    pending = True
                    continue
                if isinstance(step, tuple):
                    step, published_here = step
                    if published_here:
                        recovered_pages.append(directory)
            pending = step or pending
        return pending

    async def retry_recovery():
        # The idle sweep runs for the server's lifetime: CLI runs that die or finish
        # after startup still reconcile (F8, F9), and cached statuses flush (F10).
        while True:
            await asyncio.sleep(_RECOVERY_SECONDS)
            # Cleanup also holds start_lock and must not overlap recovery.
            if states.admission_conflict("recovery", server_activities()) is None and not start_lock.locked():
                recovery_pause.clear()
                sweep = asyncio.ensure_future(recover_interrupted())
                try:
                    await asyncio.shield(sweep)
                except asyncio.CancelledError:
                    # Shutdown: the sweep stops between runs and its worker is joined, never
                    # abandoned mid-write while the server's loop closes.
                    recovery_pause.set()
                    await asyncio.gather(sweep, return_exceptions=True)
                    raise
                except Exception:
                    logger.exception("Recovery sweep failed")
                write_recovered_pages()

    def write_recovered_pages():
        """report.html for runs recovery just saved, tracked like every post-run page."""
        while recovered_pages:
            task = asyncio.create_task(finish_run_html(recovered_pages.pop(0)))
            html_tasks.add(task)
            task.add_done_callback(finished_after_run)

    def metadata_revision(identifier: str) -> int:
        with metadata_lock:
            return metadata_revisions.get(identifier, 0)

    def reconcile_feed(identifier, meta, *, request_counts=None, revision=None):
        # Feeds and their asyncio.Event belong to the server loop; worker threads
        # (the recovery sweep's flush) hand the update over instead of mutating them.
        # Off the loop with no live loop to hand to (not started, closing, closed),
        # the update is dropped: feeds die with their loop, and detail/list/events
        # re-derive the row from .web.json, which the caller already saved.
        loop = server_loop_ref.get("loop")
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is None or (loop is not None and running is not loop):
            if loop is not None and not loop.is_closed():
                with contextlib.suppress(RuntimeError):  # loop closing during shutdown
                    loop.call_soon_threadsafe(lambda: reconcile_feed(identifier, meta, request_counts=request_counts,
                                                                     revision=revision))
            return
        feed = feeds.get(identifier)
        if feed is None or not feed.get("terminal"):
            return
        state = meta.get("state") or feed["state"]
        if state not in states.RUN_TERMINAL_STATES:
            return
        if revision is not None:
            if revision < feed.get("metadata_revision", 0):
                return  # read before a newer update was applied: never step back
            feed["metadata_revision"] = revision
        fields = {key: meta.get(key) for key in stopping_fields(None)}
        counts_changed = (request_counts is not None and request_counts["available"] is True
                          and run_wire.counts_for_state(state, request_counts) != feed.get("request_counts"))
        changed = (fields != run_wire.job_stop(feed) or counts_changed or state != feed["state"]
                   or any(feed["meta"].get(key) != value for key, value in meta.items()))
        feed["meta"].update(meta)
        # Derivation or recovery may advance a finished row (F14 error -> interrupted -> completed).
        feed["state"] = feed["meta"]["state"] = state
        feed.update(run_wire.with_state_counts(feed, state), state=state)
        run_wire.remember_request_counts(feed, request_counts)
        if not changed:
            return
        feed["stop"] = fields
        feed["seq"] += 1
        feed["deltas"].append({"event": "run_finished", "state": feed["state"], **fields,
                               "error": meta.get("error"), "error_id": meta.get("error_id"), "seq": feed["seq"]})
        del feed["deltas"][:-_DELTA_WINDOW]
        feed["changed"].set()

    def saving_partial(job):
        # One deadline covers shutdown and execute cancellation; retries must
        # neither shorten report construction nor restart the waiting window.
        if "partial_report_deadline" not in job:
            count = max(job.get("live_request_count", 0), job.get("progress", {}).get("completed", 0))
            job["partial_report_deadline"] = clock.monotonic() + _PARTIAL_REPORT_SECONDS + min(90, count / 1000)
        job["state"] = job["meta"]["state"] = states.RUN_STOPPING
        # Preserve run counters without replaying a stale request/condition event.
        job["progress"] = {key: value for key, value in job["progress"].items()
                           if key in {"completed", "elapsed_seconds", "max_requests", "request_counts"}}
        job["progress"].update(event="saving_partial_report", phase="saving_partial_report",
                               message="Saving partial report…", state=states.RUN_STOPPING)
        publish(job, job["progress"], None)
        job["meta"]["progress"] = run_wire.progress_snapshot(job)
        return max(0, job["partial_report_deadline"] - clock.monotonic())

    html_tasks: set[asyncio.Task] = set()
    recovered_pages: list[Path] = []

    def finished_after_run(task: asyncio.Task) -> None:
        html_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("Finishing a run's report.html and cleanup failed", exc_info=task.exception())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        server_loop_ref["loop"] = asyncio.get_running_loop()
        nonlocal page_renders, render_admission, folder_operations
        page_renders = report_html.ChildRenders()  # The previous lifespan's renders were stopped.
        render_admission = asyncio.Semaphore(report_html.CONCURRENT_RENDERS)  # for this lifespan's loop
        folder_operations = _FolderOperations()  # The previous lifespan's operations were drained.
        await run_in_threadpool(remove_abandoned_pages, root)
        # No run is active at startup: a pause left by a run of an earlier lifespan of
        # this app must not skip the startup reconciliation.
        recovery_pause.clear()
        await recover_interrupted()
        write_recovered_pages()
        recovery = asyncio.create_task(retry_recovery())
        try:
            yield
        finally:
            # From the end of the grace period no folder operation waits for a lock another holder has.
            folder_operations.stop(_SHUTDOWN_RENDER_SECONDS)
            recovery_pause.set()  # Recovery stops at its next folder or journal line.
            recovery.cancel()
            await asyncio.gather(recovery, return_exceptions=True)
            if active:
                job = active
                job["worker"].request_stop()
                task = job["task"]
                try:
                    await asyncio.wait_for(asyncio.shield(_completion_future(job["future"])), timeout=_SHUTDOWN_SECONDS)
                except (TimeoutError, asyncio.CancelledError):
                    saving_partial(job)
                    await run_in_threadpool(save_metadata, job["directory"], dict(job["meta"]))
                    job["worker"].request_stop(cancel=True)
                except Exception:
                    logger.exception("Run worker failed during server shutdown for %s", job["id"])
                finally:
                    remaining = (max(0, job["partial_report_deadline"] - clock.monotonic())
                                 if "partial_report_deadline" in job else _SHUTDOWN_SECONDS)
                    done, _ = await asyncio.wait({task}, timeout=remaining)
                    if not done:
                        saving_partial(job)
                        task.cancel()
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=_FINALIZE_SECONDS + 1)
                    except (asyncio.CancelledError, TimeoutError):
                        pass
                    except Exception:
                        logger.exception("Run finalization failed during shutdown for %s", job["id"])
            if pending := set(html_tasks) | folder_operations.tasks:
                # Pages being written (and other folder operations) get a short grace period; then their
                # renders stop and each run records why its page was not written.
                await asyncio.wait(pending, timeout=_SHUTDOWN_RENDER_SECONDS)
            page_renders.stop()
            if html_tasks:
                await asyncio.gather(*html_tasks, return_exceptions=True)
            await folder_operations.drain()  # Requests' operations too: a comparison, its page.
            await run_in_threadpool(run_loop.close)
            await run_in_threadpool(report_process.close)

    app = FastAPI(title="Giraffe", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.giraffe_token = launch_token
    cookie_name = f"giraffe_token_{port}"
    app.state.giraffe_cookie_name = cookie_name

    def valid_token(value):
        return value is not None and secrets.compare_digest(value.encode(), launch_token.encode())

    def authenticated(request):
        return (valid_token(request.headers.get("x-giraffe-token"))
                or valid_token(request.cookies.get(cookie_name)))

    def require_restart_allowed(config, *, mode="normal", restart_target=None):
        if not allow_restart_command and (mode == "cold-start" or config.restart_target or restart_target):
            raise HTTPException(403, "Restart commands are disabled. Start giraffe ui with "
                                "--allow-restart-command to enable cold-start runs.")

    def local_mutation_error(request):
        # Validate before request.url uses Host, for reads as well as mutations.
        hosts = request.headers.getlist("host")
        authorized = authenticated(request)
        token_link = request.scope["path"] == "/" and valid_token(request.query_params.get("token"))
        if len(hosts) != 1 or (not _is_local_authority(hosts[0]) and local_host):
            return JSONResponse({"detail": "Use a local Giraffe host"}, status_code=400)
        if request.scope["path"].startswith("/api/") and not authorized:
            return JSONResponse({"detail": "Open the access link printed by giraffe ui"}, status_code=401)
        # A public bind can explain how to sign in before trusting its Host.
        instruction_page = request.method in {"GET", "HEAD"} and request.scope["path"] == "/"
        if not _is_local_authority(hosts[0]) and not (authorized or token_link or instruction_page):
            return JSONResponse({"detail": "Use a local Giraffe host"}, status_code=400)
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
                return JSONResponse({"detail": "Use application/json"}, status_code=415)
            origin = request.headers.get("origin")
            try:
                parsed_origin = urlsplit(origin) if origin else None
                same_origin = (parsed_origin is None and authorized) or (
                    parsed_origin is not None and
                    parsed_origin.netloc == request.url.netloc
                    and parsed_origin.scheme == request.url.scheme)
            except ValueError:
                same_origin = False
            if request.headers.get("sec-fetch-site") == "cross-site" or not same_origin:
                return JSONResponse({"detail": "Use the local Giraffe page to make changes"},
                                    status_code=403)
        return None

    class LocalRequests:
        # A plain ASGI boundary avoids per-poll task groups/stream wrappers,
        # whose debug stack capture competes with measured traffic for the GIL.
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                return await self.app(scope, receive, send)
            request = Request(scope)
            path = scope["path"]
            revalidate = path == "/" or (path.startswith("/static/") and
                Path(path).suffix in {".html", ".css", ".js", ".mjs"})
            started = False
            async def response_send(message):
                nonlocal started
                if message["type"] == "http.response.start":
                    started = True
                    message = {**message, "headers": [*message["headers"],
                        (b"content-security-policy", b"default-src 'self'; img-src 'self' data:; "
                         b"style-src 'self' 'unsafe-inline'; script-src 'self'; "
                         b"connect-src 'self'; frame-ancestors 'none'")]}
                    if revalidate:
                        headers = [(key, value) for key, value in message["headers"]
                                   if key.lower() != b"cache-control"]
                        message = {**message, "headers": [*headers, (b"cache-control", b"no-cache")]}
                await send(message)
            error = local_mutation_error(request)
            if error is not None:
                return await error(scope, receive, response_send)
            try:
                await self.app(scope, receive, response_send)
            except Exception as error:
                error_id = uuid.uuid4().hex[:8]
                exc_info = (type(error), error, error.__traceback__)
                await run_in_threadpool(logger.error, "Web request failed [error %s]", error_id,
                                        exc_info=exc_info)
                if started:
                    raise
                response = JSONResponse({"detail": f"Request could not finish ({type(error).__name__}). [error {error_id}]",
                                         "error_id": error_id}, status_code=500)
                await response(scope, receive, response_send)

    app.add_middleware(LocalRequests)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        # Input values can contain secrets pasted into the wrong field.
        return JSONResponse({"detail": _configuration_errors(error.errors(), error.body)}, status_code=422)

    @lru_cache(maxsize=256)
    def listing_report(path: str, modified: int, size: int, inode: int, changed: int) -> dict | None:
        try:
            from .report_stream import _Reader
            result = {}
            # A transient OSError propagates: lru_cache never keeps it as "unreadable".
            with os.fdopen(open_run_file(Path(path)), encoding="utf-8") as stream:
                reader = _Reader(stream)
                for key in reader.members():
                    if key == "requests":
                        for _ in reader.requests():
                            pass
                    else:
                        value = reader.value()
                        if key in {"schema_version", "run_id", "overall", "started_at", "finished_at", "abort_reason"}:
                            result[key] = value
                        elif key == "observations":
                            result["stop_kind"] = stop_kind_of(value)
                            result["interrupted"] = bool(value.get("interrupted"))
                            result["stop_cause"] = value.get("stop_cause")
                            result["request_counts"] = (known_request_counts(value.get("request_counts"))
                                                        or unavailable_request_counts(value.get("request_counts")))
                        elif key == "checks":
                            result[key] = [{"status": check["status"]} for check in value]
                        elif key == "manifest":
                            result[key] = {"config": {"targets": _targets(value.get("config", {}))}}
                        elif key == "baseline":
                            result[key] = {"saved_baseline_id": value["saved_baseline_id"]} if (
                                value and "saved_baseline_id" in value) else None
                if reader.peek() or not result.get("run_id") or "overall" not in result:
                    raise ValueError("Invalid report summary")
            return result
        except (ValueError, KeyError, TypeError, AttributeError):
            return None

    @lru_cache(maxsize=64)
    def saved_summary(path: str, modified: int, size: int, inode: int, changed: int) -> dict:
        return run_wire.public_summary(_read(Path(path)))

    @_gone_as_404
    def run_detail(identifier: str, *, listing: bool = False, snapshot: dict | None = None,
                   journal_after: int | None = None, report_content: bool = True) -> dict:
        """``report_content=False``: the detail without the report body (events), so an
        unchanged report.json is only read through the per-revision summaries (C2)."""
        directory = _directory(root, identifier)
        def detail_metadata() -> dict:
            meta = metadata(directory)
            live_row = snapshot is not None and snapshot.get("id") == identifier
            report_path = directory / "report.json"
            with metadata_lock:
                unsaved = directory.name in unsaved_metadata
            # Only a row with its own lifecycle metadata is derived (derive_run_metadata
            # ignores the rest), so a latency-only or legacy row never reads report.json here.
            if meta and not live_row and not unsaved and meta.get("id") == directory.name:
                # Show what the files imply before the sweep commits it; GET never writes.
                # The validated report fields are cached per file revision (C2): an unchanged
                # report is never streamed or parsed again for derivation, in any process.
                try:
                    facts = report_facts(report_path)
                    # Liveness is gated by derivation itself, so every surface agrees (I1).
                    changes, remove = derived_metadata(directory, meta, report=facts) if (
                        isinstance(facts, ReportFacts) or not report_path.is_file()) else ({}, ())
                except OSError:
                    changes, remove = {}, ()
                if changes or remove:
                    meta = {key: value for key, value in (meta | changes).items() if key not in remove}
            return meta

        return run_wire.run_detail(
            directory, identifier, metadata=detail_metadata, listing=listing, snapshot=snapshot,
            journal_after=journal_after, report_content=report_content,
            read_api_report=lambda path: api_report(str(path), *_file_revision(path)),
            read_listing_report=lambda path: listing_report(str(path), *_file_revision(path)),
            read_summary=lambda path: saved_summary(str(path), *_file_revision(path)),
            journal_live_state=journal_live_state, journal_stop_fields=journal_stop_fields,
            recovery=partial(run_wire.run_recovery, active_id=active.get("id")))

    # Two selections per run, four runs total. Cache derived values only, never
    # expanded retained request evidence. File identity invalidates saved values.
    performance_cache = OrderedDict()
    performance_lock = threading.Lock()

    @_gone_as_404
    def selected_performance(identifier, target=None, window=None, snapshot=None):
        from .performance import build_performance

        directory = _directory(root, identifier)
        live = snapshot if snapshot and snapshot.get("id") == identifier and snapshot.get("state") in states.RUN_OWNED_STATES else None
        path = directory / "report.json"
        if live is None:
            if _storage.is_link(path) or not path.is_file():
                raise HTTPException(404, "Report is not available")
            revision = _file_revision(path)
        else:
            revision = "live"
        cached = performance_cache.get(identifier)
        if cached is None or cached["revision"] != revision:
            cached = {"revision": revision, "selections": OrderedDict()}
            performance_cache[identifier] = cached
        performance_cache.move_to_end(identifier)
        while len(performance_cache) > 4:
            performance_cache.popitem(last=False)
        selections = cached["selections"]
        selection = (target, window)
        now = clock.monotonic()
        prior = selections.get(selection)
        # Debounce live requests independently of incoming request event volume.
        if prior is not None and (live is None or now - prior[0] < .5):
            selections.move_to_end(selection)
            return prior[1]
        if live is None:
            report = _report(path)
        else:
            records = []
            for row in live.get("requests", {}).values():
                if row.get("status") == "running" or not row.get("id"):
                    continue
                records.append({**{key: value for key, value in row.items()
                                   if key in RequestRecord.model_fields and value is not None},
                                "started_at": row.get("started_at") or live["meta"]["started_at"]})
            conditions = list(live.get("conditions", {}).values())
            targets = {}
            for condition in conditions:
                targets.setdefault(condition["target"], {"conditions": []})["conditions"].append(condition)
            report = RunReport.model_validate(dict(run_id=identifier, started_at=live["meta"]["started_at"],
                finished_at=_now(), overall="inconclusive", manifest={
                    "config": live["meta"]["config"], "outcome_counting_version": states.OUTCOME_COUNTING_VERSION},
                requests=records, observations={"targets": targets}), context={"metadata_only": True})
        try:
            value = (run_wire.saved_performance(report, target=target, window=window) if live is None
                     else build_performance(report, target=target, window=window))
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        # Window selections share the target series object in the cache as
        # well as in the wire schema. No cached copy per measurement window.
        if live is None:
            for _, previous in selections.values():
                if previous["selected_target"] == value["selected_target"] and value["targets"]:
                    value["targets"][0]["request_series"] = previous["targets"][0]["request_series"]
                    break
        if live is not None:
            started = live.get("live_request_count", 0)
            retained = len(report.requests)
            value["coverage"] = dict(retained_requests=retained, started_requests=started,
                partial=True, reason="Live view uses bounded retained completed measurements; running and evicted requests are not included.")
        selections[selection] = (now, value)
        selections.move_to_end(selection)
        while len(selections) > 2:
            selections.popitem(last=False)
        return value

    @lru_cache(maxsize=8)
    def saved_condition_requests(path: str, modified: int, size: int, inode: int, changed: int) -> ConditionRequestIndex:
        return ConditionRequestIndex.from_report(_report(Path(path)))

    def run_summary(detail: dict) -> dict:
        report = detail["report"] or detail["summary"] or {}
        counts = dict.fromkeys(states.CHECK_STATUSES, 0)
        for check in report.get("checks", []):
            counts[check["status"]] += 1
        request_counts = detail["progress"].get("request_counts")
        return {key: detail[key] for key in ("id", "state", "activity", "terminal", "recoverable", "recovery", "error", "abort_reason", "stop_kind", "progress", "baseline_id",
                                             "started_at", "finished_at", "bytes", "kept")} | {
            "run_id": report.get("run_id"), "overall": report.get("overall"),
            "targets": _targets(detail["config"]), "check_counts": counts,
            "request_counts": request_counts}

    async def execute(job: dict, config: RunConfig, baseline: RunReport | None) -> None:
        nonlocal active
        run_wire.job_stop(job)
        try:
            with run_logging(job["directory"]):
                try:
                    await execute_logged(job, config, baseline)
                except Exception as error:
                    error_id = uuid.uuid4().hex[:8]
                    logger.exception("Run finalization failed [error %s]", error_id)
                    job["meta"].update(state=states.RUN_ERROR, finished_at=_now(), error_id=error_id,
                        error_kind=states.ERROR_KIND_FINALIZATION_FAILED,
                        error=f"Run finalization failed ({type(error).__name__}). [error {error_id}]")
        finally:
            # No await may separate terminal publication from releasing the run.
            # A second cancellation cannot strand the next POST behind a 409.
            if job["meta"].get("state") in states.RUN_OWNED_STATES:
                job["meta"] = {**job["meta"], "state": states.RUN_INTERRUPTED, "finished_at": _now()}
            job["state"] = job["meta"]["state"]
            job["request_counts"] = run_wire.counts_for_state(job["state"], job.get("request_counts"))
            try:
                if job is active:
                    try:
                        kind = job["meta"].get("stop_kind", run_wire.job_stop(job)["stop_kind"])
                        publish(job, {"event": "run_finished", "state": job["state"],
                                      **finished_fields(StopCause(kind, "") if kind else None,
                                                        job["meta"].get("abort_reason", run_wire.job_stop(job)["abort_reason"])),
                                      "error": job["meta"].get("error"), "error_id": job["meta"].get("error_id")}, config.max_requests)
                    except Exception:
                        logger.exception("Could not publish final status for %s", job["id"])
                job["terminal"] = True
                for identifier, feed in list(feeds.items()):
                    if identifier != job["id"] and feed.get("terminal"):
                        del feeds[identifier]
                feeds[job["id"]] = {key: job[key] for key in (
                    "id", "state", "meta", "stop", "seq", "deltas", "changed", "terminal", "checks",
                    "progress", "request_counts", "slot_invariant_log", "phases", "live_preparations", "live_timeout_warnings", "live_request_count", "live_request_summary")}
            except Exception:
                logger.exception("Could not retain terminal feed for %s", job["id"])
            finally:
                if active is job:
                    active = {}
                if job["worker"].thread is None and not job["future"].done():
                    job["future"].set_result(None)
                if job.get("finished"):
                    task = asyncio.create_task(after_run(job))
                    html_tasks.add(task)
                    task.add_done_callback(finished_after_run)

    async def execute_logged(job: dict, config: RunConfig, baseline: RunReport | None) -> None:
        meta = dict(job["meta"])
        cancelled = None
        writer = None
        heartbeat = None
        writer_close_attempted = False
        stop_wait_attempted = False
        condition_rows = []
        export_error_id = None
        server_loop = asyncio.get_running_loop()

        def progress(event: dict) -> None:
            # Completed request payloads are newly dumped, owned dictionaries.
            # Lifecycle dictionaries still share nested counters with the runner.
            event = dict(event)
            for key in ("condition", "condition_summary", "preparation", "timeout_warning", "scale_down_control", "scale_down", "scale_down_snapshots"):
                if key in event:
                    event[key] = deepcopy(event[key])
            writer.progress(event)
            try:
                server_loop.call_soon_threadsafe(publish, job, event, config.max_requests)
            except RuntimeError:
                logger.debug("Server loop closed before progress delivery for %s", job["id"])

        def export(report):
            report.manifest["invocation"] = {"source": "web_api", "argv": None}
            report.manifest["open_files"] = job["open_files"]
            if baseline is not None:
                report = compare_baseline(report, baseline)
                if baseline_id := job["meta"].get("baseline_id"):
                    report.baseline["saved_baseline_id"] = baseline_id
            merged = run_wire.merged_condition_rows(condition_rows, report.conditions,
                terminal=True, reason=report.abort_reason)
            targets = report.observations.setdefault("targets", {})
            for target in config.targets:
                targets.setdefault(target.name, {})["conditions"] = [
                    {**row, "status": row["lifecycle_status"]}
                    for row in merged if row.get("target") == target.name]
            report.conditions = aggregate_conditions(report)
            sampler = PhaseSampler("export")
            try:
                with sampler:
                    write_report(report, job["directory"], max_run_storage=max_run_storage,
                                 preserve_evidence=writer is not None and not writer.stopped)
            except OSError as error:
                logger.exception("Report export failed [error %s]", export_error_id)
                if getattr(error, "json_complete", False):
                    result = dict(state=states.RUN_COMPLETED, finished_at=_now(), error=report_write_warning(error),
                                  error_kind=states.ERROR_KIND_REPORT_CLEANUP)
                else:
                    message = save_failure_summary(report, job["directory"], error)
                    result = dict(state=states.RUN_ERROR, finished_at=_now(), error=message,
                                  error_kind=states.ERROR_KIND_REPORT_UNSAVED)
                result["error_id"] = export_error_id
                result["error"] += f" [error {export_error_id}]"
            else:
                result = dict(state=states.RUN_COMPLETED, finished_at=_now())
            result.update(run_id=report.run_id, **finished_fields(cause_of(report), report.abort_reason), resources={
                "sampled_peak_rss_bytes": dict(sampler.peaks),
                "memory_measurement": "unavailable" if sampler.peaks.get("export") is None else "sampled process RSS",
                "sampling": SAMPLING})
            return result

        try:
            writer = await run_in_threadpool(EvidenceWriter, job["directory"],
                manifest={"config": safe_config(config.model_dump(mode="json")), "outcome_counting_version": states.OUTCOME_COUNTING_VERSION},
                started_at=meta["started_at"])
            heartbeat = await run_in_threadpool(lambda: Heartbeat(job["directory"]).start())

            async def measured(stop):
                nonlocal writer_close_attempted
                token = record_sink.set(writer.record_finished)
                cause_token = stop_cause_sink.set(writer.record_stop_cause)
                counts_token = None
                report = None
                cancellation = None
                try:
                    counts_token = request_counts_sink.set(writer.request_counts_snapshot)
                    with _measurement_gc() as pauses:
                        try:
                            report = await run_suite(config, progress=progress, stop_event=stop,
                                **({"on_scale_down_control": job["worker"].bind_scale_down_control}
                                   if "scale_down" in config.checks else {}))
                        except asyncio.CancelledError as error:
                            report = getattr(error, "giraffe_report", None)
                            if report is None:
                                raise
                            cancellation = error
                    # Defensive fallback for runners that attach a partial report
                    # without latching a cause before propagating cancellation.
                    if cancellation is not None and not report.abort_reason:
                        latch_report_cancellation(report, replace_soft=False)
                        writer.record_stop_cause(report.observations["stop_cause"])
                    report.observations.setdefault("client_timing_health", {}).update(pauses)
                    for check in report.checks:
                        progress({"event": "check_finished", "target": check.target,
                                  "check": retained_check(check, config.retention).model_dump(mode="json")})
                    # Pass the exception as data: asyncio may replace a task's
                    # CancelledError when it crosses a Future/loop boundary.
                finally:
                    stop_cause_sink.reset(cause_token)
                    record_sink.reset(token)
                    if counts_token is not None:
                        request_counts_sink.reset(counts_token)
                    # The producer owns the journal through terminal request
                    # handling and report construction. Server timeout must not
                    # close it while this engine can still append records.
                    writer_close_attempted = True
                    try:
                        _, close_cancel = await _finish_shielded(asyncio.create_task(asyncio.to_thread(writer.close)))
                        cancellation = cancellation or close_cancel
                    except Exception:
                        error_id = uuid.uuid4().hex[:8]
                        logger.exception("Evidence writer failed; exporting final report [error %s]", error_id)
                        if report is not None:
                            report.warnings.append(f"Live evidence journal failed [error {error_id}]; final report assembled from completed run state.")
                return report, cancellation

            async def finish_report(report):
                nonlocal condition_rows, export_error_id
                if cancelled is not None and not report.abort_reason:
                    latch_report_cancellation(report, replace_soft=False)
                    try:
                        await run_in_threadpool(writer.append_final_stop_cause, report.observations["stop_cause"])
                    except (OSError, TimeoutError):
                        logger.exception("Could not journal cancellation received while closing evidence")
                        report.warnings.append("The final stop cause could not be written to the evidence journal.")
                report.observations["evidence_dropped_count"] = writer.dropped_count
                if writer.dropped_count:
                    report.warnings.append(f"{writer.dropped_count} evidence records not written to evidence.jsonl")
                refresh_saved_observations(report)
                condition_rows = list(job["conditions"].values())
                export_error_id = uuid.uuid4().hex[:8]
                # export's write_report runs as a folder operation; a lock that cannot be taken is its failure.
                meta.update(await folder_operations.write(job["directory"], partial(export, report)))

            worker = job["worker"]
            worker.operation = measured
            worker.start()
            waiting = _completion_future(worker.future)
            try:
                report, engine_cancel = await asyncio.shield(waiting)
            except asyncio.CancelledError as error:
                cancelled = error
                stop_wait_attempted = True
                worker.request_stop(cancel=True)
                remaining = saving_partial(job)
                meta.update(state=states.RUN_STOPPING, progress=run_wire.progress_snapshot(job))
                await run_in_threadpool(save_metadata, job["directory"], meta)
                # Validators may synchronously build a large partial report.
                done, _ = await asyncio.wait({waiting}, timeout=remaining)
                if not done:
                    raise
                report, engine_cancel = waiting.result()
            cancelled = engine_cancel or cancelled
            # Export has one owner even if shutdown cancels execute during disk
            # I/O. Finish that export before finalizing metadata and re-raising.
            _, export_cancel = await _finish_shielded(asyncio.create_task(finish_report(report)))
            cancelled = cancelled or export_cancel
        except asyncio.CancelledError as error:
            cancelled = error
            if not stop_wait_attempted:
                job["worker"].request_stop(cancel=True)
                if job["worker"].thread is not None:
                    try:
                        waiting = _completion_future(job["future"])
                        await asyncio.wait({waiting}, timeout=2)
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        logger.exception("Run failed while stopping %s", job["id"])
            meta.update(state=states.RUN_INTERRUPTED, finished_at=_now(), error_kind=states.ERROR_KIND_SERVER_STOPPED,
                        error="The local server stopped before a report was saved. Recorded evidence will be recovered on the next start.")
        except Exception as error:
            error_id = uuid.uuid4().hex[:8]
            logger.exception("Run could not finish [error %s]", error_id)
            meta.update(state=states.RUN_ERROR, finished_at=_now(), error_id=error_id,
                        error_kind=states.ERROR_KIND_RUN_FAILED,
                        error=f"Run could not finish ({type(error).__name__}). Review the configuration and retry. [error {error_id}]")
        finally:
            async def finalize():
                if (writer is not None and not writer_close_attempted
                        and (job["worker"].thread is None or job["future"].done())):
                    try:
                        await run_in_threadpool(writer.close)
                    except Exception:
                        logger.exception("Could not close evidence writer for %s", job["id"])
                if writer is not None:
                    meta["evidence_dropped_count"] = writer.dropped_count
                job["request_counts"] = run_wire.counts_for_state(meta.get("state"), job.get("request_counts"))
                meta.update(progress=run_wire.progress_snapshot(job), events=job["events"], phases=job["phases"],
                            live_preparations=list(job.get("live_preparations", {}).values()),
                            live_timeout_warnings=list(job.get("live_timeout_warnings", {}).values()),
                            conditions=list(job["conditions"].values()),
                            live_request_summary=job["live_request_summary"],
                            live_request_count=job["live_request_count"],
                            scale_down_control=job.get("scale_down_control"))
                status_warning_added = False

                def persist_final():
                    nonlocal status_warning_added
                    if "run_id" not in meta:
                        meta.update(run_wire.job_stop(job))
                    else:
                        for key in stopping_fields(None):
                            meta.setdefault(key, run_wire.job_stop(job)[key])
                    warning = _STATUS_UNSAVED_WARNING
                    with contextlib.ExitStack() as stack:
                        try:
                            stack.enter_context(run_lock(job["directory"]))
                        except OSError:
                            pass  # save_metadata below reports the failure.
                        # metadata_lock guards the shared dicts only, never the disk write.
                        with metadata_lock:
                            payload = dict(meta)
                        if status_warning_added:
                            # The warning describes only this unsaved copy; a prior error
                            # keeps its own kind, and the warning alone is status_unsaved.
                            error = (payload.get("error") or "").removesuffix(warning).strip()
                            if payload.get("error_kind") == states.ERROR_KIND_STATUS_UNSAVED:
                                payload.pop("error", None)
                                payload.pop("error_kind", None)
                            elif error:
                                payload["error"] = error
                            else:
                                payload.pop("error", None)
                        try:
                            save_metadata(job["directory"], payload)
                        except OSError:
                            with metadata_lock:
                                logger.exception("Could not save final status for %s", job["id"])
                                if warning not in (meta.get("error") or ""):
                                    if not meta.get("error"):
                                        meta["error_kind"] = states.ERROR_KIND_STATUS_UNSAVED
                                    meta["error"] = ((meta.get("error") or "") + " " + warning).strip()
                                    status_warning_added = True
                                unsaved_metadata[job["id"]] = dict(meta)
                        else:
                            with metadata_lock:
                                meta.clear()
                                meta.update(payload)
                                status_warning_added = False
                                unsaved_metadata.pop(job["id"], None)

                try:
                    await run_in_threadpool(persist_final)
                finally:
                    try:
                        # Persist the completion cursor before waking the final poll.
                        meta["seq"] = job["seq"] + 1
                        await run_in_threadpool(persist_final)
                    finally:
                        if heartbeat is not None:
                            await run_in_threadpool(heartbeat.close)

            async def bounded_finalize():
                cleanup = asyncio.create_task(finalize())
                done, _ = await asyncio.wait({cleanup}, timeout=_FINALIZE_SECONDS)
                if not done:
                    cleanup.cancel()
                    cleanup.add_done_callback(lambda task: None if task.cancelled() else task.exception())
                    logger.error("Run finalization exceeded its time limit for %s", job["id"])
                else:
                    cleanup.result()

            try:
                _, final_cancel = await _finish_shielded(asyncio.create_task(bounded_finalize()))
                cancelled = cancelled or final_cancel
            finally:
                job["meta"] = dict(meta)
                job["state"] = meta["state"]
        # report.html and automatic cleanup follow once the run releases the active slot (see execute).
        job["finished"] = cancelled is None and meta.get("state") in states.RUN_TERMINAL_STATES
        if cancelled is not None:
            raise cancelled

    async def finish_run_html(directory: Path) -> str | None:
        """Write report.html in a child process and record its warning (never render in the server process)."""
        result = await write_page(directory, max_run_storage=max_run_storage, render=page_renders.render)
        if result.warning:
            await run_in_threadpool(report_html.record_html_warning, directory, result.warning)
            if directory.name in unsaved_metadata:
                cached = unsaved_metadata[directory.name]
                cached["error"] = " ".join(filter(None, (cached.get("error"), result.warning)))
                cached.setdefault("error_kind", states.ERROR_KIND_HTML_EXPORT)
        return result.warning

    async def after_run(job: dict) -> None:
        """report.html, then automatic cleanup, so the page counts toward storage."""
        directory = job["directory"]
        if (directory / "report.json").is_file() and not (directory / "summary.json").exists():
            if await finish_run_html(directory):
                reconcile_feed(job["id"], {"error": metadata(directory).get("error"), "state": job["state"]})
        if not policy:
            return
        try:
            result = await run_in_threadpool(automatic_cleanup, root, policy, active_id=job["id"])
        except Exception as error:
            logger.exception("Automatic cleanup failed for %s", job["id"])
            result = {"deleted": [], "error": f"Automatic cleanup failed ({type(error).__name__})."}
        last_auto_cleanup.clear()
        last_auto_cleanup.update(result)
        changes = {"auto_cleanup": result, "auto_cleanup_policy": policy}
        try:
            await run_in_threadpool(update_metadata, directory, changes)
        except (OSError, ValueError):
            logger.exception("Could not save the automatic cleanup result for %s", job["id"])
            if job["id"] in unsaved_metadata:
                unsaved_metadata[job["id"]].update(changes)
        reconcile_feed(job["id"], {**changes, "state": job["state"]})

    def disk_active_id():
        candidates = []
        for directory in root.iterdir() if root.exists() else ():
            if (directory.is_dir() and not _storage.is_link(directory) and not directory.name.startswith(".")
                    and directory.name != active.get("id")):
                meta = metadata(directory)
                if meta.get("state") in states.RUN_OWNED_STATES and run_alive(directory, meta):
                    candidates.append((meta.get("started_at", ""), directory.name))
        return max(candidates, default=("", None))[1]

    def setup_baseline_configs():
        # Setup drift uses the saved snapshot, even after its source run changes.
        configs = {}
        for item in baselines.saved_baselines(root):
            try:
                path = _directory(baseline_root, item["id"]) / "report.json"
                configs[item["id"]] = safe_config(_report(path).manifest.get("config", {}))
            except (OSError, ValueError, HTTPException):
                continue
        return configs

    @app.get("/api/bootstrap")
    async def bootstrap():
        configuration = _bootstrap_config(defaults)
        resolved = ConfigDraft.model_validate(configuration)
        return {**capabilities(resolved, restart_allowed=allow_restart_command), "config": resolved.model_dump(mode="json"),
                "baseline_configs": await run_in_threadpool(setup_baseline_configs),
                "active_run_id": active.get("id"), "disk_active_id": await run_in_threadpool(disk_active_id), "request_plan": await run_in_threadpool(preview_plan, resolved)}

    @app.get("/api/capabilities")
    async def describe_capabilities():
        return capabilities(restart_allowed=allow_restart_command)

    @app.post("/api/targets/models")
    async def target_models(body: ModelDiscovery):
        return await discover_models(body)

    @app.post("/api/targets/tokenizer")
    async def target_tokenizer(body: TokenizerSelection):
        from giraffe.local_tokenizer import TokenizerUnavailable, preview_tokenizer

        async with start_lock:
            admit("tokenizer_preview")
        try:
            return await preview_tokenizer(body.model, body.token_id)
        except TokenizerUnavailable as error:
            raise HTTPException(422, str(error)) from None

    @app.post("/api/targets/test-connection")
    async def target_connection(body: ConnectionTest):
        nonlocal connection_pending
        admit("test_connection")
        # No await between checking and reserving: probes and runs share the event loop.
        connection_pending = True
        try:
            try:
                result = await check_connection(body)
            except ConnectionTestFailed as error:
                return error.response()
            if result.get("status") in states.CONNECTION_USABLE_STATUSES:
                from giraffe.client import models_url
                try:
                    key = (models_url(body.url), result["model"], body.deployment.discovery)
                    if result.get("context_window") is not None:
                        context_window_cache.pop(key, None)
                        # The draft has no pasted credential to match against the probe.
                        route = context_route(body, body) if body.api_key is None else None
                        context_window_cache[key] = (result["context_window"], time.time(), route)
                        if len(context_window_cache) > 64:
                            context_window_cache.pop(next(iter(context_window_cache)))
                    elif result.get("context_window_reason") == states.CONNECTION_CONTEXT_NO_WINDOW:
                        context_window_cache.pop(key, None)
                except httpx.InvalidURL:
                    pass
            return result
        finally:
            connection_pending = False


    @app.post("/api/config/draft")
    def validate_draft(config: ConfigDraft):
        """Normalize a draft for editing or export without requiring run readiness."""
        return {"config": config.model_dump(mode="json"), "request_plan": preview_plan(config)}

    @app.post("/api/config/plan")
    @app.post("/api/config/validate")
    def validate_config(config: RunConfig):
        """Normalize edits using the same contract as a run without sending traffic."""
        return {"config": config.model_dump(mode="json"), "request_plan": preview_plan(config, validate=True)}

    @app.post("/api/config/preview")
    def preview_config(config: ConfigDraft):
        """Describe effective requests and coverage without target calls or file imports."""
        preview = pack_preview(config)
        return {"config": config.model_dump(mode="json"), "request_pack_preview": preview,
                "request_plan": preview_plan(config, pack_details=preview, validate=True)}

    @app.post("/api/datasets/preview")
    def preview_dataset_import(body: DatasetPreview):
        from giraffe.dataset_import import preview_dataset

        return preview_dataset(**body.model_dump())

    @app.post("/api/runs/try-example", status_code=202)
    async def try_example(body: TryExample):
        from giraffe.dataset_import import try_example_config

        require_restart_allowed(body.config)
        body.attach_api_keys(body.config)
        try:
            config = try_example_config(body.config, body.fixture_id, body.target_name)
        except (ValidationError, ValueError) as exc:
            message = str(exc) if not isinstance(exc, ValidationError) else "; ".join(
                ".".join(map(str, item["loc"])) + ": " + item["msg"] for item in exc.errors())
            raise HTTPException(422, message) from exc
        return await start_run(StartRun(config=config, api_keys=[credential for credential
                               in body.api_keys if credential.target == body.target_name]))

    @app.get("/api/storage")
    async def get_storage():
        def read_storage():
            result = storage_summary(root, active_id=active.get("id"), limits=limits, auto_cleanup=policy)
            for row in result["runs"]:
                with metadata_lock:
                    cached = row["id"] in unsaved_metadata
                if cached and row["protected_reason"] != UNREADABLE_RUN_REASON:
                    # A status this server could not save drives its recovery, as on run detail.
                    # One run whose files fail now keeps the row storage built; the rest still list.
                    with contextlib.suppress(OSError, ValueError, TypeError, RecursionError):
                        row["recovery"] = run_recovery(root / row["id"], metadata(root / row["id"]),
                                                       active_id=active.get("id"))
            return result

        result = await run_in_threadpool(read_storage)
        def latest_cleanup():
            if last_auto_cleanup:
                return dict(last_auto_cleanup)
            for row in result["runs"]:
                saved = metadata(root / row["id"]).get("auto_cleanup")
                if saved:
                    return saved
            return {}

        result["last_auto_cleanup"] = await run_in_threadpool(latest_cleanup)
        return result

    @app.post("/api/storage/cleanup-preview")
    async def preview_cleanup(body: CleanupCriteria):
        return await run_in_threadpool(cleanup_plan, root, active_id=active.get("id"),
                                       **body.model_dump(exclude_none=True))

    @app.post("/api/storage/cleanup")
    async def clean_storage(body: CleanupRequest):
        async with start_lock:
            for identifier in body.ids:
                _directory(root, identifier)
            return await run_in_threadpool(apply_cleanup, root, body.ids, active_id=active.get("id"),
                                           **body.model_dump(exclude={"ids"}, exclude_none=True))

    @app.post("/api/runs/{identifier}/keep")
    async def keep_run(identifier: str, body: KeepRun):
        directory = _directory(root, identifier)
        def update_keep():
            if not directory.is_dir() or not any((directory / name).is_file() for name in
                                                ("report.json", ".web.json", "summary.json")):
                raise HTTPException(404, "Unknown run")
            try:
                set_kept(directory, body.keep)
            except ValueError as error:  # nothing could be recorded: never a silent success
                raise HTTPException(409, str(error)) from None
            return {"id": identifier, "kept": body.keep}

        return await run_in_threadpool(update_keep)

    @app.get("/api/runs")
    async def list_runs():
        snapshot = live_snapshot()
        return await run_in_threadpool(list_runs_saved, snapshot)

    def list_runs_saved(snapshot):
        rows = []
        for directory in (root.iterdir() if root.exists() else ()):
            if not directory.is_dir() or _storage.is_link(directory) or directory.name.startswith("."):
                continue
            try:
                rows.append(run_summary(run_detail(directory.name, listing=True, snapshot=snapshot)))
            except HTTPException:
                continue
            except (OSError, ValueError, TypeError, KeyError, ValidationError, RecursionError):
                # One unreadable run must not hide the rest of History.
                rows.append(dict.fromkeys(("run_id", "overall", "abort_reason", "stop_kind", "progress",
                                           "baseline_id", "started_at", "finished_at", "bytes"))
                            | {"id": directory.name, "state": states.RUN_ERROR, "activity": None, "terminal": True,
                               "recoverable": False, "recovery": dict(NO_RECOVERY),
                               "error": "Saved run files are unreadable.",
                               "kept": (directory / ".keep").exists(), "targets": [],
                               "check_counts": dict.fromkeys(states.CHECK_STATUSES, 0),
                               "request_counts": None})
        return {"runs": sorted(rows, key=lambda item: item.get("started_at") or "", reverse=True),
                "active_run_id": snapshot.get("id"), "disk_active_id": disk_active_id()}

    def prepare_run(body: StartRun, *, execute: bool = True) -> tuple[RunConfig, RunReport | None]:
        """Resolve the same execution intent for Start and Copy CLI."""
        config = body.config
        if execute:
            require_restart_allowed(config, mode=body.mode, restart_target=body.restart_target)
        body.attach_api_keys(config)
        if body.mode == "normal":
            if config.restart_target or body.restart_target:
                raise HTTPException(422, "Restart requires explicit cold-start mode and target")
        else:
            if body.restart_target and "\x00" in body.restart_target:
                raise HTTPException(422, "Restart target must not contain a NUL character")
            target = next((target for target in config.targets
                           if target.name == body.restart_target), None)
            if target is None or not target.restart_command:
                raise HTTPException(422, "Cold start requires a named target with a restart command")
            if config.restart_target and config.restart_target != body.restart_target:
                raise HTTPException(422, "Restart targets must match")
            config = config.model_copy(update={"restart_target": body.restart_target})
        if custom_fixtures_used(config):
            try:
                load_custom_fixtures(config.custom_fixtures)
            except (OSError, ValueError, ValidationError) as exc:
                raise HTTPException(422, "Custom fixtures are missing or invalid; check the local file") from exc
        baseline = _report(_directory(baseline_root, body.baseline_id) / "report.json") if body.baseline_id else None
        return config, baseline

    @app.post("/api/config/cli")
    def copy_cli(body: StartRun):
        from giraffe.handoff import cli_command

        config, baseline = prepare_run(body, execute=False)
        return {"command": cli_command(config, mode=body.mode, restart_target=body.restart_target,
                                       baseline=baseline)}

    @app.post("/api/runs", status_code=202)
    async def start_run(body: StartRun):
        nonlocal active
        # The reservation is taken before awaiting start_lock, so a probe that
        # arrives while this start waits behind storage work sees run_starting.
        async with start_reservation(), start_lock:
            # Recovery cooperatively stops at the next journal line; admission
            # never waits for parsing. The idle retry clears this pause.
            recovery_pause.set()
            admit("start_run")
            config, baseline = await run_in_threadpool(prepare_run, body)
            if "prefill" in config.checks:
                config._preflight_context_windows = await probe_context_windows(config)
            elif "load" in config.checks:
                windows = await probe_context_windows(config)
                config._preflight_context_windows = {**cached_context_windows(config), **windows}
            _validated_plan(config)
            guard = open_file_guard(config, raise_limit=True, web=True)
            if guard["errors"]:
                raise HTTPException(422, detail=guard["errors"])
            try:
                await run_in_threadpool(check_start, root, limits)
            except ValueError as error:
                raise HTTPException(507, str(error)) from None
            from giraffe.local_tokenizer import TokenizerUnavailable, ensure_tokenizers
            try:
                await ensure_tokenizers(config)
            except TokenizerUnavailable as error:
                raise HTTPException(422, detail=[{
                    "loc": ["targets", error.target_index, "tokenizer"],
                    "msg": str(error), "type": "tokenizer_unavailable",
                }]) from None
            identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
            directory = _directory(root, identifier)
            await run_in_threadpool(directory.mkdir, parents=True)
            meta = {"id": identifier, "state": states.RUN_RUNNING, "started_at": _now(), "heartbeat_at": _now(), "owner_pid": os.getpid(), "owner_host": socket.gethostname(),
                    "owner_process_identity": _storage.process_identity(os.getpid()),
                    "config": safe_config(config.model_dump(mode="json")), "baseline_id": body.baseline_id,
                    **stopping_fields(None)}
            await run_in_threadpool(save_metadata, directory, meta)
            waiting = planned_conditions(config)[:MAX_LIVE_CONDITIONS]
            condition_index = ConditionRequestIndex()
            for summary in waiting:
                condition_index.summary(summary)
            active = dict(id=identifier, state=states.RUN_RUNNING, directory=directory, meta=meta,
                          open_files=guard, stop=stopping_fields(None),
                          progress={}, request_counts=None, slot_invariant_log=slot_invariant_log,
                          events=[], requests=OrderedDict(), live_preparations=OrderedDict(),
                          live_timeout_warnings=OrderedDict(),
                          conditions={(row["target"], row["condition_id"]): row for row in waiting},
                          condition_requests=condition_index,
                          condition_plans={(row["target"], row["condition_id"]): row for row in waiting}, phases=[],
                          live_request_summary={"evicted": 0, "through_slot": None, "statuses": {}},
                          live_request_count=0, evicted_running=set(), checks={}, seq=0, deltas=[], changed=asyncio.Event())
            active["worker"] = _RunThread(None, owner=run_loop)
            active["future"] = active["worker"].future
            feeds[identifier] = active
            while len(feeds) > 4:
                feeds.popitem(last=False)
            active["task"] = asyncio.create_task(execute(active, config, baseline))
            return {"id": identifier, "state": states.RUN_RUNNING, "terminal": False,
                    "live_conditions": waiting}

    def unsaved(identifier: str) -> bool:
        with metadata_lock:
            return identifier in unsaved_metadata

    @app.get("/api/runs/{identifier}")
    async def get_run(identifier: str):
        snapshot = live_snapshot()
        @_gone_as_404
        def read():
            directory = _directory(root, identifier)
            path = directory / "report.json"
            meta = metadata(directory)
            # A cached unsaved status is not part of the file revision key (R-b).
            if (snapshot.get("id") != identifier and path.is_file() and not _storage.is_link(path)
                    and not unsaved(identifier)
                    and meta.get("state") not in states.RUN_IN_PROGRESS_STATES):
                def revision(name):
                    try:
                        return _file_revision(directory / name)
                    except (FileNotFoundError, NotADirectoryError):
                        return None
                key = ("detail-wire", str(path), _file_revision(path),
                       revision(".web.json"), revision("summary.json"), revision(".keep"),
                       revision("evidence.jsonl"), revision("report.html"),
                       revision(".scale-down-status.json"))
                if path.stat().st_size >= _ISOLATED_REPORT_BYTES and not _IN_REPORT_PROCESS:
                    status, body = _report_cache.get(key, _helper_response_cost,
                        lambda: report_process.read(root, identifier, "detail"))
                    return Response(body, status_code=status, media_type="application/json")
                return _cached_json_response(key, lambda: run_detail(identifier, snapshot=snapshot))
            return _json_response(run_detail(identifier, snapshot=snapshot))
        return await run_in_threadpool(read)

    def run_files_revision(identifier: str) -> tuple:
        """The identity of the run files recovery and derivation decide from (no parse)."""
        directory = root / identifier

        def revision(name):
            try:
                return _file_revision(directory / name)
            except OSError:
                return None

        return tuple(revision(name) for name in ("report.json", ".web.json", "evidence.jsonl"))

    @app.get("/api/runs/{identifier}/events")
    async def run_events(identifier: str, after: int = Query(0, ge=0)):
        _directory(root, identifier)
        deadline = asyncio.get_running_loop().time() + _EVENT_WAIT_SECONDS
        recovery = dict(NO_RECOVERY)
        while True:
            activity = None
            feed = feeds.get(identifier)
            if feed is None:
                detail = await run_in_threadpool(partial(run_detail, identifier, journal_after=after,
                                                         report_content=False))
                if detail["state"] in states.RUN_IN_PROGRESS_STATES:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining > 0 and detail["journal_idle"]:
                        await asyncio.sleep(remaining)
                        detail = await run_in_threadpool(partial(run_detail, identifier, journal_after=after,
                                                                 report_content=False))
                    if detail["state"] in states.RUN_IN_PROGRESS_STATES:
                        return {"seq": detail["seq"], "reset": detail["journal_reset"], "idle": detail["journal_idle"],
                                "events": [], "records": detail["live_requests"], "checks": [], "state": detail["state"],
                                "activity": detail["activity"], "terminal": detail["terminal"], "recoverable": detail["recoverable"],
                                "recovery": detail["recovery"], "stop_kind": detail["stop_kind"], "abort_reason": detail["abort_reason"],
                                "scale_down_control": detail.get("scale_down_control"),
                                "timeout_warnings": detail["timeout_warnings"], "progress": detail["progress"],
                                "live_request_summary": detail["live_request_summary"],
                                "live_request_count": detail["live_request_count"]}
                return {"seq": detail["seq"], "reset": True, "events": [], "records": [], "checks": [],
                        "state": detail["state"], "error": detail.get("error"),
                        "activity": detail["activity"], "terminal": detail["terminal"], "recoverable": detail["recoverable"],
                        "recovery": detail["recovery"], "stop_kind": detail["stop_kind"], "abort_reason": detail["abort_reason"],
                        "scale_down_control": detail.get("scale_down_control"),
                        "timeout_warnings": detail["timeout_warnings"], "progress": detail["progress"],
                        "live_request_summary": detail["live_request_summary"],
                        "live_request_count": detail["live_request_count"]}
            recovery = dict(NO_RECOVERY)
            terminal_detail = None
            if feed.get("terminal"):
                # Every terminal poll re-derives (state, recovery) from the files, as detail
                # does. Requesting detail without its report body uses the schema validation
                # and compact fields cached for this revision, including validation failures.
                # Nothing derived is kept between polls. The terminal fields and the feed's
                # reconcile come from one run_detail snapshot; it reconciles the feed only
                # when the files and metadata did not change during the read. If no read is
                # stable, the last read's terminal fields are answered and nothing is stored.
                for _ in range(3):
                    read_from = (await run_in_threadpool(run_files_revision, identifier), metadata_revision(identifier))
                    detail = await run_in_threadpool(partial(run_detail, identifier, report_content=False))
                    read_to = (await run_in_threadpool(run_files_revision, identifier), metadata_revision(identifier))
                    if read_from == read_to:
                        break
                feed = feeds.get(identifier, feed)
                terminal_detail = detail
                # Interrupted/error rows always reconcile; any other terminal row adopts the
                # files' state only when it differs (no extra delta when unchanged).
                if read_from == read_to and (feed["state"] in (states.RUN_INTERRUPTED, states.RUN_ERROR)
                                             or detail["state"] != feed["state"]):
                    reconcile_feed(identifier, {key: detail.get(key) for key in (
                        "state", "abort_reason", "stop_kind", "error", "error_id")},
                        request_counts=detail["progress"].get("request_counts"), revision=read_from[1])
                    feed = feeds.get(identifier, feed)
                recovery = dict(detail["recovery"])
                activity = detail["activity"]
            seq = feed["seq"]
            oldest = feed["deltas"][0]["seq"] if feed["deltas"] else seq + 1
            reset = after < oldest - 1 or after > seq
            remaining = deadline - asyncio.get_running_loop().time()
            if reset or seq > after or feed.get("terminal") or remaining <= 0:
                break
            # Clearing and checking occur without yielding, so a signal cannot
            # be lost between observing the cursor and registering this wait.
            feed["changed"].clear()
            try:
                await asyncio.wait_for(feed["changed"].wait(), remaining)
            except TimeoutError:
                pass
        events = [] if reset else [row for row in feed["deltas"] if row["seq"] > after]
        records, checks = OrderedDict(), OrderedDict()
        for event in events:
            if isinstance(event.get("check"), dict):
                check = event["check"]
                checks[("check", check.get("target", event.get("target")), check.get("id"))] = check
            elif event.get("event", "").startswith("check_") and event.get("check_id"):
                check = {key: value for key, value in event.items() if key in {"target", "status", "title", "summary", "metrics", "required"}}
                check["id"] = event["check_id"]
                checks[("check", check.get("target"), check["id"])] = check
            slot = event.get("budget_request_slot")
            limit = feed.get("meta", {}).get("config", {}).get("max_requests")
            slot = _valid_budget_slot(slot, limit, source="delta", run=feed)
            if not event.get("request_budget_exempt") and slot is not None:
                record = feed.get("requests", {}).get(slot)
                if record is None and event.get("request"):
                    record = {**event["request"], "slot": slot}
                if record is not None:
                    records[slot] = record
            summary = event.get("condition_summary")
            if summary and summary.get("condition"):
                key = (summary["target"], summary["condition"]["id"])
                checks[key] = feed.get("conditions", {}).get(key, summary)
            elif event.get("event", "").startswith("condition_") and event.get("condition"):
                key = (event.get("target"), event["condition"]["id"])
                checks[key] = feed.get("conditions", {}).get(key, event)
        return {"seq": seq, "reset": reset, "events": events, "records": list(records.values()),
                "checks": list(checks.values()), "state": terminal_detail["state"] if terminal_detail else feed["state"],
                "terminal": (terminal_detail["state"] if terminal_detail else feed["state"]) in states.RUN_TERMINAL_STATES,
                "recovery": recovery, "recoverable": recovery["state"] in states.RECOVERY_ACTIVE_STATES,
                "progress": run_wire.progress_snapshot(feed), "live_request_count": feed["live_request_count"],
                "scale_down_control": feed.get("scale_down_control", feed["meta"].get("scale_down_control")),
                "live_request_summary": feed["live_request_summary"],
                "activity": activity,
                "live_preparations": list(feed["live_preparations"].values()),
                "timeout_warnings": list(feed["live_timeout_warnings"].values()),
                "phases": feed["phases"],
                "abort_reason": terminal_detail.get("abort_reason") if terminal_detail else feed["stop"]["abort_reason"],
                "stop_kind": terminal_detail.get("stop_kind") if terminal_detail else feed["stop"]["stop_kind"],
                "error": terminal_detail.get("error") if terminal_detail else feed["meta"].get("error"),
                "error_id": terminal_detail.get("error_id") if terminal_detail else feed["meta"].get("error_id")}

    @app.get("/api/runs/{identifier}/performance")
    async def performance_selection(identifier: str, target: str | None = None, window: str | None = None):
        snapshot = live_snapshot()
        @_gone_as_404
        def select():
            if snapshot.get("id") != identifier or snapshot.get("state") not in states.RUN_OWNED_STATES:
                path = _directory(root, identifier) / "report.json"
                try:
                    revision = _file_revision(path)
                except FileNotFoundError:
                    raise HTTPException(404, "Report is not available") from None
                key = ("performance-wire", str(path), revision, target, window)
                if path.stat().st_size >= _ISOLATED_REPORT_BYTES and not _IN_REPORT_PROCESS:
                    status, body = _report_cache.get(key, _helper_response_cost,
                        lambda: report_process.read(root, identifier, "performance", target, window))
                    return Response(body, status_code=status, media_type="application/json")
                with performance_lock:
                    return _cached_json_response(key,
                        lambda: selected_performance(identifier, target, window, snapshot))
            with performance_lock:
                return _json_response(selected_performance(identifier, target, window, snapshot))
        return await run_in_threadpool(select)

    def read_analysis_report(identifier: str) -> RunReport:
        directory = _directory(root, identifier)
        path = directory / "report.json"
        # Analysis only needs lifecycle facts, without the History event projection.
        try:
            meta = read_run_metadata(directory / ".web.json")
        except UnreadableMetadataError:
            raise HTTPException(404, "Saved run status is unavailable") from None
        state, events = meta.get("state"), meta.get("events", [])
        if ((state is not None and state not in states.RUN_STATES)
                or not isinstance(events, list) or any(not isinstance(event, dict) for event in events)):
            raise HTTPException(404, "Saved run status is unavailable")
        if state in states.RUN_IN_PROGRESS_STATES and run_alive(directory, meta):
            raise HTTPException(409, "Wait for the run to finish before analyzing its report")

        def revision():
            try:
                if _directory(root, identifier) == directory and not _storage.is_link(path):
                    return _file_revision(path)
            except (OSError, HTTPException):
                pass
            return None

        before = revision()
        try:
            report = _report(path)
        except (AttributeError, KeyError, TypeError, OverflowError):
            # Legacy readers can raise on incompatible nested saved aggregates.
            raise HTTPException(404, "Report unavailable or unreadable") from None
        finally:
            if revision() != before:
                raise HTTPException(409, "The saved report changed while it was read. Refresh History and try again.") from None
        if before is None:
            raise HTTPException(404, "Report unavailable")
        return report

    @app.post("/api/runs/{identifier}/recheck", response_model=RecheckResponse, response_model_exclude_unset=True)
    async def recheck_saved_run(identifier: str, body: RecheckRequest):
        def recheck():
            report = read_analysis_report(identifier)
            if not report.finished_at.strip():
                raise HTTPException(422, "The saved report does not record a finished run")
            try:
                if body.first_output_ms is not None:
                    from .first_answer import recheck_first_answer

                    check_id = "first_output"
                    result = recheck_first_answer(report, target=body.target, first_output_ms=body.first_output_ms)
                else:
                    from .answer_evaluation import recheck_correctness

                    check_id = "correctness"
                    result = recheck_correctness(report, target=body.target, min_correctness=body.min_correctness)
            except ValueError as exc:
                raise HTTPException(422, public_reason(str(exc))) from None
            except (AttributeError, KeyError, TypeError, OverflowError):
                raise HTTPException(422, "The saved evidence is invalid for recheck") from None
            try:
                return public_recheck(result, check_id)
            except ValidationError:
                raise HTTPException(422, "The saved evidence is invalid for recheck") from None

        async with start_lock:
            admit("compare")
            return await run_in_threadpool(recheck)

    @app.post("/api/experiments", response_model=ExperimentResponse)
    async def compare_experiment(body: ExperimentRequest):
        def read_side(identifier):
            try:
                return read_analysis_report(identifier), None
            except HTTPException as exc:
                reason = {
                    404: "The saved report is unavailable. Refresh History and try again.",
                    410: "The saved report uses an incompatible schema.",
                    409: exc.detail,
                    422: exc.detail,
                }[exc.status_code]
                return None, reason

        def compare():
            from .experiments import compare_saved_pairs

            result = compare_saved_pairs(
                ((pair.order, pair.a_id, pair.b_id) for pair in body.pairs),
                target=body.target, point_id=body.point_id, reader=read_side,
            )
            return public_experiment(result)

        async with start_lock:
            admit("compare")
            return await run_in_threadpool(compare)

    @app.post("/api/runs/{identifier}/compare")
    async def compare_saved_run(identifier: str, body: CompareRun):
        # Serialize with cleanup and start. Comparison uses only saved evidence; it
        # must never start a suite or replace a reference. Its page is written after
        # start_lock is released, so a long render never holds up cleanup or a start.
        async with start_lock:
            admit("compare")
            detail = run_detail(identifier)
            if detail["state"] != states.RUN_COMPLETED or detail["report"] is None:
                raise HTTPException(409, "Wait for a completed report before comparing")
            reference = next((item for item in baselines.saved_baselines(root) if item["id"] == body.baseline_id), None)
            if reference is None:
                raise HTTPException(404, "Unknown saved baseline")
            directory = _directory(root, identifier)
            path = directory / "report.json"
            def revision_of():  # report.json is only ever replaced by rename (a baseline's link changes ctime)
                return _file_revision(path)[:3]
            try:
                revision = revision_of()  # before reading: a later replacement is never overwritten
            except OSError:
                revision = None
            current = _report(path)
            baseline = _report(_directory(baseline_root, body.baseline_id) / "report.json")
            if current.run_id == baseline.run_id:
                raise HTTPException(422, "Choose a baseline from a different run")
            report = await run_in_threadpool(compare_baseline, current, baseline)
            report.baseline.update(saved_baseline_id=body.baseline_id, saved_baseline_name=reference["name"])

            def save():
                # Under the operation's lock: a report.json another writer saved meanwhile is never replaced.
                with run_folder_lock(directory):
                    if revision_of() != revision:
                        return False
                    write_comparison_report(report, directory, max_run_storage=max_run_storage)
                    return True
            try:
                saved = await folder_operations.write(directory, save)
            except OSError:
                raise HTTPException(507, "Comparison could not be saved. Check storage limits and write permissions.") from None
            if not saved:
                raise HTTPException(409, "The report changed while it was compared; compare again")
        result = await write_page(directory, max_run_storage=max_run_storage, render=page_renders.render)
        await run_in_threadpool(report_html.record_html_warning, directory, result.warning)
        return {"id": identifier, "baseline_id": body.baseline_id,
                "status": report.baseline["status"], "warning": result.warning}

    @app.get("/api/runs/{identifier}/requests/{request_id}")
    def request_evidence(identifier: str, request_id: str):
        directory = _directory(root, identifier)
        path = directory / "report.json"
        if _storage.is_link(path) or not path.is_file():
            raise HTTPException(404, "Saved request evidence is not available yet")
        from .report_stream import load_request
        try:
            record = load_request(path, request_id)
        except (OSError, ValueError) as error:
            raise HTTPException(404, "Saved request evidence is unavailable or unreadable") from error
        if record is None:
            raise HTTPException(404, "Unknown request")
        return run_wire.public_request_record(record)

    @app.get("/api/runs/{identifier}/requests/{current_request_id}/baseline")
    def baseline_request_evidence(identifier: str, current_request_id: str, reference: str | None = Query(None, max_length=4096)):
        from .answer_changes import CHANGED, answer_change_context, answer_changes

        unavailable = HTTPException(404, "Baseline request evidence is unavailable.")
        if not _safe_answer_request_id(current_request_id):
            raise unavailable
        try:
            directory = _directory(root, identifier)
            current = _report(directory / "report.json")
            comparison = current.baseline or {}
            reference_id = comparison.get("run_id")
            if not isinstance(reference_id, str) or not reference_id or reference_id == current.run_id:
                raise unavailable
            targets = comparison.get("targets")
            if not isinstance(targets, list):
                raise unavailable
            pairs = [
                (index, entry.get("target"), direction, row)
                for index, entry in enumerate(targets) if isinstance(entry, dict)
                for direction in CHANGED
                for row in _saved_answer_change_rows(entry.get("answer_changes"), direction)
            ]
            matches = [pair for pair in pairs if pair[-1].get("current_id") == current_request_id]
            if len(matches) != 1:
                raise unavailable
            index, label, direction, expected = matches[0]
            target = comparison_target_name(current, index, label)
            old_request_id = expected.get("baseline_id")
            if (target is None or not _safe_answer_request_id(old_request_id)
                    or sum(row.get("baseline_id") == old_request_id for _, _, _, row in pairs) != 1):
                raise unavailable

            snapshot_id = comparison.get("saved_baseline_id")
            if snapshot_id is None:
                snapshot_id = metadata(directory).get("baseline_id")
            started_at, finished_at = comparison.get("source_started_at"), comparison.get("source_finished_at")
            expected_reference = [snapshot_id, reference_id, started_at, finished_at, direction]
            if reference is not None and json.loads(reference) != expected_reference:
                raise unavailable
            if snapshot_id is not None:
                if not isinstance(snapshot_id, str):
                    raise unavailable
                path = _directory(baseline_root, snapshot_id) / "report.json"
            else:
                sources = [row["id"] for row in list_runs_saved({})["runs"]
                           if row.get("run_id") == reference_id]
                if len(sources) != 1:
                    raise unavailable
                path = _directory(root, sources[0]) / "report.json"
            baseline = _report(path)
            if (baseline.run_id, baseline.started_at, baseline.finished_at) != (reference_id, started_at, finished_at):
                raise unavailable
        except (HTTPException, OSError, ValueError, RecursionError) as error:
            raise unavailable from error

        current_context, baseline_context = answer_change_context(current), answer_change_context(baseline)
        old = baseline_context.references.get(old_request_id)
        latest = current_context.references.get(current_request_id)
        if old is None or latest is None or old.target != target or latest.target != target:
            raise unavailable
        # Use the same matcher that made the comparison, including occurrence and sibling
        # ambiguity, with each run's own saved context.
        verified = answer_changes(current.requests, baseline.requests, target,
                                  current_context=current_context, baseline_context=baseline_context)
        keys = ("current_id", "baseline_id", "check", "repeats", "representative")
        labels = ("fixture_id", "scenario")
        if not any(all(row.get(key) == expected.get(key) for key in keys)
                   and all(expected.get(key) in (row[key], sanitize(row[key], bounded=False)) for key in labels)
                   for row in _saved_answer_change_rows(verified, direction)):
            raise unavailable
        record = run_wire.public_request_record(old)
        for key in labels + ("target",):
            record[key] = sanitize(record[key], bounded=False)
        retention = baseline_context.retention
        return {"record": record, "retention": retention if retention in ("all", "failures", "none") else None}

    @app.get("/api/runs/{identifier}/conditions/{condition_id}/requests")
    async def condition_requests(identifier: str, condition_id: str, status: str | None = None,
                                 page: int = Query(1, ge=1), page_size: int = Query(10, ge=1, le=50),
                                 target: str | None = None):
        if page_size not in {10, 25, 50}:
            raise HTTPException(422, "Rows must be 10, 25 or 50")
        directory = _directory(root, identifier)
        if active.get("id") == identifier:
            index = active.setdefault("condition_requests", ConditionRequestIndex())
        else:
            return await run_in_threadpool(saved_condition_page, directory, condition_id, target,
                                           status, page, page_size)
        return condition_page(index, condition_id, target, status, page, page_size)

    @_gone_as_404
    def saved_condition_page(directory, condition_id, target, status, page, page_size):
        path = directory / "report.json"
        if _storage.is_link(path) or not path.is_file():
            raise HTTPException(404, "Report is not available")
        index = saved_condition_requests(str(path), *_file_revision(path))
        meta = metadata(directory)
        for summary in run_wire.merged_condition_rows(meta.get("conditions", []), list(index.summaries.values()),
                terminal=True, reason=meta.get("error") or (meta.get("progress") or {}).get("reason")):
            index.summary({**summary, "status": summary["lifecycle_status"]})
        return condition_page(index, condition_id, target, status, page, page_size)

    def condition_page(index, condition_id, target, status, page, page_size):
        try:
            return index.page(condition_id, target=target, status=status, page=page, page_size=page_size)
        except KeyError:
            raise HTTPException(404, "Unknown condition") from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from None

    @app.get("/api/runs/{identifier}/config.json")
    def download_config(identifier: str):
        saved = _report(_directory(root, identifier) / "report.json")
        config = saved.manifest.get("config")
        if not isinstance(config, dict):
            raise HTTPException(404, "Saved configuration is unavailable")
        return JSONResponse(config, headers={
            "Content-Disposition": f'attachment; filename="giraffe-{identifier}-config.json"',
        })

    @app.post("/api/runs/{identifier}/scale-down/event")
    async def mark_scale_down(identifier: str, body: ScaleDownMarker):
        if active.get("id") != identifier:
            raise HTTPException(409, "The requested run is not active")
        worker = active["worker"]
        try:
            return await worker.submit_scale_down_marker(body.model_dump(mode="json"),
                                                        timeout=_SCALE_DOWN_ACK_SECONDS)
        except TimeoutError:
            raise HTTPException(504, "No worker acknowledgment received; inspect run status before retrying") from None

    @app.post("/api/runs/{identifier}/cancel")
    async def cancel_run(identifier: str):
        if active.get("id") == identifier:
            job = active
            result = "already_stopping" if job["state"] == states.RUN_STOPPING else "stopping"
            job["state"] = states.RUN_STOPPING
            job["meta"]["state"] = states.RUN_STOPPING
            job["worker"].request_stop()
            announced = dict(run_wire.job_stop(job))
            publish(job, {"event": "run_stopping", "state": states.RUN_STOPPING, **announced}, None)
            try:
                await run_in_threadpool(save_metadata, job["directory"], dict(job["meta"]))
            except OSError:
                pass  # Stopping traffic must not depend on available disk space.
            return {"id": identifier, "state": states.RUN_STOPPING, "terminal": False, "result": result, **announced}
        detail = await run_in_threadpool(run_detail, identifier)
        return {"id": identifier, "state": detail["state"], "terminal": detail["terminal"],
                "result": "already_finished" if detail["terminal"] else "not_owned"}

    @app.get("/api/runs/{identifier}/report.{extension}")
    def download_report(identifier: str, extension: str):
        if extension not in {"json", "html"}:
            raise HTTPException(404, "Unknown report format")
        directory = _directory(root, identifier)
        path = directory / "report.json"
        if _storage.is_link(path) or not path.is_file():
            raise HTTPException(404, "Report is not available yet")
        return _ReportDownload(path, extension, identifier, json_download_lock, page_renders.render,
                               record_download_resources, render_admission)

    @app.get("/api/runs/{identifier}/reproduction.json")
    def export_reproduction(identifier: str):
        return reproduction_export(_report(_directory(root, identifier) / "report.json"))

    @app.get("/api/baselines")
    def list_baselines():
        return {"baselines": baselines.saved_baselines(root)}

    @app.post("/api/baselines", status_code=201)
    async def save_baseline(body: SaveBaseline):
        snapshot = live_snapshot()
        return await run_in_threadpool(save_baseline_saved, body, snapshot)

    def save_baseline_saved(body: SaveBaseline, snapshot: dict):
        name = body.name.strip()
        if not name:
            raise HTTPException(422, "Choose a baseline name")
        detail = run_detail(body.run_id, snapshot=snapshot)
        if detail["state"] != states.RUN_COMPLETED or detail["report"] is None:
            raise HTTPException(409, "Wait for the run report before saving a baseline")
        try:
            return baselines.save_named_baseline(root, _directory(root, body.run_id) / "report.json",
                                                 name, replace=body.replace)
        except baselines.NamedBaselineExists as error:
            raise HTTPException(409, str(error)) from None
        except ValueError:
            raise HTTPException(422, "Baseline source is invalid or changed; reload the run and try again.") from None
        except OSError:
            raise HTTPException(507, "Baseline could not be saved. Check disk space and write permissions.") from None

    static = Path(__file__).with_name("static")

    def asset_url(name: str, content: bytes | None = None) -> str:
        digest = hashlib.sha256(content if content is not None else (static / name).read_bytes()).hexdigest()[:16]
        return f"/static/{name}?v={__version__}-{digest}"

    app_modules = ("form-config.mjs", "run-view.mjs")

    def app_script() -> bytes:
        # Version the module dependencies too; hash these served bytes for the entry URL.
        content = (static / "app.js").read_text(encoding="utf-8")
        for module in app_modules:
            dependency = asset_url(module).removeprefix("/static/")
            content = re.sub(rf"\./{re.escape(module)}(?:\?[^']*)?", f"./{dependency}", content, count=1)
        return content.encode()

    static_files = StaticFiles(directory=static, check_dir=False)

    def versioned_response(content: bytes, media_type: str, request: Request, files: tuple[str, ...]):
        headers = {"etag": f'"{hashlib.sha256(content).hexdigest()}"',
                   "last-modified": formatdate(max((static / name).stat().st_mtime for name in files), usegmt=True)}
        # ETag takes precedence when clients also send a date validator.
        conditional = (Headers({"if-none-match": request.headers["if-none-match"]})
                       if "if-none-match" in request.headers else request.headers)
        if static_files.is_not_modified(Headers(headers), conditional):
            return Response(status_code=304, headers=headers)
        if request.method == "HEAD":
            headers["content-length"] = str(len(content))
            content = b""
        return Response(content, media_type=media_type, headers=headers)

    @app.api_route("/static/app.js", methods=["GET", "HEAD"])
    def application_script(request: Request):
        return versioned_response(app_script(), "text/javascript", request, ("app.js", *app_modules))

    app.mount("/static", static_files, name="static")

    @app.api_route("/", methods=["GET", "HEAD"])
    async def index(request: Request):
        supplied_token = request.query_params.get("token")
        if supplied_token is not None:
            if not valid_token(supplied_token):
                raise HTTPException(401, "Invalid Giraffe access token")
            response = RedirectResponse("/", status_code=303)
            response.set_cookie(cookie_name, launch_token, httponly=True, samesite="strict", path="/")
            return response
        if not authenticated(request):
            return HTMLResponse("<!doctype html><title>Giraffe access</title><p>"
                "Open the link printed by `giraffe ui` (it contains your access token).</p>")
        content = (static / "index.html").read_text(encoding="utf-8")
        for name in ("boot.js", "styles.css", "app.js"):
            url = asset_url(name, app_script() if name == "app.js" else None)
            content = content.replace(f'"/static/{name}"', f'"{url}"')
        return versioned_response(content.encode(), "text/html", request,
                                  ("index.html", "boot.js", "styles.css", "app.js", *app_modules))

    return app
