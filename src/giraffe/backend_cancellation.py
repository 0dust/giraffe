"""Backend verification within Limits and cancellation, using explicit runtime metadata."""

from __future__ import annotations

import asyncio
import math
import re
from urllib.parse import urlsplit

from giraffe import clock, reason_codes as rc
from giraffe.cancellation_recipe import server_request_bound
from giraffe.engines import ENGINES, PROFILE_ENGINES
from giraffe.message_content import without_quoted_images
from giraffe.models import Reason, RequestRecord
from giraffe.ollama_cancellation import ISOLATION_PREREQUISITE, isolation_declared
from giraffe.request_outcome import request_outcome
from giraffe.sglang_traces import TraceTail, TraceUnusable
from giraffe.states import REQUEST_OUTCOME_ERRORS

CHECK = "cancellation"
SUPPORTED_RUNTIMES = {engine.id for engine in ENGINES if engine.server_stop in {"confirmed", "capacity_only"}}
KNOWN_UNSUPPORTED_RUNTIMES = {engine.id for engine in ENGINES if engine.server_stop == "unsupported"}
REPLY_FINISHED = "Reply finished before cancellation could be exercised."
# Why server stop stayed inconclusive, most specific first: the first code any probe
# carries names the server-stop result.
PROBE_PRECEDENCE = ("reply_finished_at_cap", "reply_finished_unstreamed", "reply_finished_early",
                    "natural_completion_race", "exporter_delay", "trace_timing_unavailable", "request_id_missing",
                    "no_matching_trace", "trace_unavailable", "capacity_only", "incomplete")
SUMMARIES = {
    "reply_finished_at_cap": REPLY_FINISHED,
    "reply_finished_unstreamed": REPLY_FINISHED,
    "reply_finished_early": REPLY_FINISHED,
    "natural_completion_race": "The server finished the reply naturally after Giraffe cancelled, so its trace cannot show "
                               "whether the cancellation reached it.",
    "exporter_delay": "The server's abort reached the trace after the cleanup deadline, so when the server stopped cannot be determined.",
    "trace_timing_unavailable": "The SGLang trace has no local receipt timing, so when the server stopped cannot be determined.",
    "trace_unavailable": "The configured server trace or log could not be read.",
    "request_id_missing": "The server's response carried no request ID, so no server trace could be matched to the cancelled request.",
    "capacity_only": "Ollama slot reuse is capacity-release evidence; a native abort reason is unavailable, so server cancellation is unconfirmed.",
    "incomplete": "Fewer server-stop probes ran than planned.",
    "not_run": "Server stop verification did not run before the run stopped.",
    "no_stream": "Server stop needs streaming; it was not checked.",
    "runtime_undeclared": "The serving engine is not declared (metrics_profile or deployment runtime), so server traces cannot be matched.",
    "remote_target": "The target is not on this machine, so server traces cannot share Giraffe's clock.",
}


def reply_finished(record, chunks: int) -> str:
    """Why a reply ended on its own before the cancellation trigger.

    At the output cap; unstreamed only from recorded per-read evidence: the client checks the
    trigger only at read ends, so a completed reply that reached the trigger count crossed it in
    its finishing read, and that read carrying two or more generation chunks shows they were
    coalesced (a buffering proxy). Token usage is no evidence, since one streamed event may carry
    several tokens. Otherwise, or without the per-read count, the reply finished early.
    """
    if record.finish_reason == "length":
        return "reply_finished_at_cap"
    seen = record.generation_chunks or record.answer_chunks or 0
    if seen >= chunks and (record.final_read_generation_chunks or 0) >= 2:
        return "reply_finished_unstreamed"
    return "reply_finished_early"


def _summary(reason: str, evidence: dict) -> str:
    runtime = evidence.get("runtime")
    if reason == "runtime_unsupported":
        return f"Server stop cannot be confirmed for {runtime}: it reports no per-request termination."
    if reason == "no_trace_configured":
        return ("No Ollama server_log is configured; Ollama logs give capacity-release evidence only."
                if runtime == "ollama" else
                f"No {'SGLang' if runtime == 'sglang' else 'vLLM'} trace_file is configured, so server stop was not checked.")
    if reason == "trace_prerequisite":
        return f"Server evidence prerequisite not met: {evidence.get('prerequisite', '').rstrip('.')}."
    return SUMMARIES[reason]


def server_stop_result(backend: dict) -> dict:
    """Pass, fail or inconclusive with one reason code; independent of answers and follow-up health.

    Pass needs a matching native abort within the cleanup deadline for every planned probe; any
    probe whose server kept generating fails. Otherwise the most specific probe reason, or the
    reason ``exercise`` stopped before sending probes, says why it is inconclusive.
    """
    result = {"title": "Cancellation — verify server stopped", "status": "inconclusive",
              "verified": 0, "attempted": backend.get("attempted", 0), "runtime": backend.get("runtime")}
    if backend.get("reason"):  # Stopped before any probe: nothing sent, the reason is the result.
        reason = backend["reason"]
        return result | {"reason": reason, "summary": _summary(reason, backend),
                         **({"prerequisite": backend["prerequisite"]} if reason == "trace_prerequisite" else {})}
    verdicts = [probe["server_stop"] for probe in backend.get("probes", [])]
    result["verified"] = sum(item["status"] == "pass" for item in verdicts)
    if any(item["status"] == "fail" for item in verdicts):
        return result | {"status": "fail", "reason": "kept_running",
                         "summary": "A matching backend request outlived the cleanup deadline or generated its full output budget after client cancellation."}
    if verdicts and len(verdicts) == backend.get("planned") and result["verified"] == len(verdicts):
        return result | {"status": "pass", "reason": "stopped",
                         "summary": "Every cancelled request has a matching native terminal abort within the cleanup deadline."}
    codes = {item["reason"] for item in verdicts if item["status"] != "pass"} | {backend.get("interrupted")}
    reason = next((code for code in PROBE_PRECEDENCE if code in codes), "incomplete")
    # The first probe carrying the reason says what it observed (e.g. how long its trace wait ran).
    summary = next((item["summary"] for item in verdicts if item["status"] != "pass" and item["reason"] == reason), None)
    return result | {"reason": reason, "summary": summary or _summary(reason, backend)}


def server_stop_reason(backend: dict, server: dict) -> Reason | None:
    """The check's verdict reason when its server-stop section determines the result."""
    if server["status"] == "pass":
        return None
    if server["status"] == "fail":
        return rc.reason("server_stop_failed")
    code, runtime = server["reason"], server.get("runtime")
    if code == "no_stream":
        return rc.reason("no_stream")
    if code == "no_trace_configured":
        return rc.reason("backend_unverified", backend_cause="trace_not_configured")
    if code == "runtime_undeclared":
        return rc.reason("backend_unverified", backend_cause="runtime_unconfirmed")
    if code == "runtime_unsupported":
        if runtime in KNOWN_UNSUPPORTED_RUNTIMES:
            return rc.reason("backend_unverified", backend_cause="runtime_unsupported", runtime=runtime)
        return rc.reason("backend_unverified", backend_cause="runtime_unrecognized")
    if code == "remote_target":
        if runtime in SUPPORTED_RUNTIMES:
            return rc.reason("backend_unverified", backend_cause="target_not_same_host", runtime=runtime)
        return rc.reason("backend_unverified", backend_cause="target_not_same_host")
    if code == "not_run" or not backend:
        return rc.reason("backend_unverified", backend_cause="verification_interrupted")
    if backend.get("reason") in {"trace_prerequisite", "trace_unavailable"}:
        cause = backend.get("backend_cause")
        if cause == "unmapped_cause":
            return rc.reason("unmapped_cause")
        return rc.reason("backend_unverified", backend_cause=cause)
    if code == "capacity_only":
        return rc.reason("backend_unverified", backend_cause="capacity_release_only")
    probes = backend.get("probes", [])
    if backend.get("interrupted") != "trace_unavailable" and (
            len(probes) < backend.get("planned", 0)
            or any("interrupted_by" in probe or probe.get("trace_wait", {}).get("ended") in {"stopped", "run_deadline"}
                   for probe in probes)):
        return rc.reason("backend_unverified", backend_cause="probes_incomplete")
    if code in {"natural_completion_race", "exporter_delay", "trace_timing_unavailable"}:
        return rc.reason("backend_unverified", backend_cause="termination_unconfirmed")
    if code in PROBE_PRECEDENCE:
        return rc.reason("backend_unverified", backend_cause="probes_unverified")
    rc._violation(f"Server-stop result has no verdict reason for {code!r}")
    return rc.reason("unmapped_cause")


def evaluate(record: RequestRecord, trace: dict, started_at_ns: int, cleanup_seconds: float, runtime: str = "sglang") -> dict | None:
    """Only an exact, fresh server request match can affect the verdict."""
    source = {"sglang": "sglang::request", "vllm": "vllm::scheduler"}.get(runtime)
    if source is None:
        return None
    if (trace.get("schema_version") != 1 or trace.get("source") != source
            or trace.get("request_id") != record.server_request_id
            or trace.get("model") != record.observed_model):
        return None
    start, end = trace.get("started_at_ns"), trace.get("finished_at_ns")
    received = trace.get("received_at_ns")
    if any(type(value) is not int for value in (start, end, received)):
        return None
    if not 0 < start <= end or received <= 0:
        return None
    cancelled = record.client_cancelled_at_ns
    if not cancelled:
        return None
    reasons = trace.get("finish_reasons")
    if reasons not in (["abort"], ["stop"], ["length"]):
        return None
    # The file can contain arbitrary fields. Retain only facts used to match and evaluate the record.
    evidence = {"schema_version": 1, "source": source, "request_id": record.server_request_id,
                "model": record.observed_model, "finish_reasons": [reasons[0]],
                "started_at_ns": start, "finished_at_ns": end, "received_at_ns": received}
    if runtime == "sglang":
        trace_id = trace.get("trace_id")
        if isinstance(trace_id, str) and re.fullmatch(r"[0-9a-fA-F]{1,32}", trace_id):
            evidence["trace_id"] = trace_id
        # SGLang converts perf_counter timestamps with a cached wall-clock
        # offset. Even on one host those values need not align with our clock.
        # The loopback receiver and client share the system monotonic clock;
        # receiving a terminal abort bounds when termination could have occurred.
        cancel_mono = record.client_cancelled_monotonic_ns
        receive_mono = trace.get("received_monotonic_ns")
        result = {"status": "inconclusive", "code": "trace_timing_unavailable", "termination_ms": None, "trace": evidence,
                  "evidence_kind": "terminal_abort" if reasons == ["abort"] else "natural_completion",
                  "timing_basis": "unavailable",
                  "reason": "Local monotonic receipt timing is unavailable; runtime clock alignment is unverified."}
        if cancel_mono is None or receive_mono is None:
            return result
        if (type(cancel_mono) is not int or type(receive_mono) is not int
                or not 0 < cancel_mono <= receive_mono):
            return None
        evidence["received_monotonic_ns"] = receive_mono
        upper_bound = (receive_mono - cancel_mono) / 1e9
        result.update(timing_basis="local_monotonic_receipt",
                      termination_upper_bound_ms=upper_bound * 1000)
        if reasons != ["abort"]:
            result.update(code="natural_completion_race", reason="Natural completion raced with client cancellation.")
        elif upper_bound <= cleanup_seconds:
            result.update(status="pass", code="stopped", reason="Matching native abort was received within the cleanup deadline; receipt bounds termination.")
        else:
            result.update(code="exporter_delay", reason="Native abort observed, but trace receipt exceeded the cleanup deadline; exporter delay prevents determining termination time.")
        return result
    if not started_at_ns <= start <= cancelled <= end <= received:
        return None
    completion_tokens = trace.get("completion_tokens")
    if type(completion_tokens) is int and completion_tokens >= 0:
        evidence["completion_tokens"] = completion_tokens
    delay = (end - cancelled) / 1e9
    if delay > cleanup_seconds:
        status, code, reason = "fail", "kept_running", "Backend request remained active beyond the cleanup deadline."
    elif reasons == ["abort"]:
        status, code, reason = "pass", "stopped", "Matching backend request terminated with abort within the deadline."
    elif record.requested_max_tokens and evidence.get("completion_tokens") == record.requested_max_tokens:
        status, code, reason = "fail", "kept_running", "Backend request completed its full output budget after client cancellation; work was not released early."
    else:
        status, code, reason = "inconclusive", "natural_completion_race", "Natural completion raced with client cancellation."
    return {"status": status, "code": code, "reason": reason, "termination_ms": delay * 1000,
            "trace": evidence, "evidence_kind": "terminal_abort" if reasons == ["abort"] else "natural_completion"}


def _declared_runtime(target) -> str | None:
    """The one engine the target declares; None when undeclared, conflicting or invalid."""
    declarations = set()
    for value in (target.metrics_profile, target.deployment.discovery, target.deployment.runtime.get("engine")):
        if value is None:
            continue
        if not isinstance(value, str):
            return None
        value = value.lower()
        if value not in {"unknown", "none"}:
            declarations.add(PROFILE_ENGINES.get(value, value))
    return next(iter(declarations)) if len(declarations) == 1 else None


def server_stop_blocker(config, target) -> tuple[str | None, str | None]:
    """(reason, runtime): a reason when server stop cannot be probed on ``target``; no request is sent for any reason.

    The one eligibility rule for both the run and its plan: every config-level reason the run
    sends no server-stop request is here. A declared engine outside SGLang,
    vLLM and Ollama has no per-request termination evidence Giraffe can read, so it is
    unsupported rather than undeclared.
    """
    options = config.effective_check(CHECK)
    runtime = _declared_runtime(target)
    if not config.stream:
        return "no_stream", runtime
    if runtime is not None and runtime not in SUPPORTED_RUNTIMES:
        return "runtime_unsupported", runtime
    # A remote endpoint cannot share Giraffe's clock whatever its engine, so that is what to fix first.
    if urlsplit(target.url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        return "remote_target", runtime
    if runtime is None:
        return "runtime_undeclared", None
    if not options["server_log" if runtime == "ollama" else "trace_file"]:
        return "no_trace_configured", runtime
    # Config-level prerequisite (ISOLATION_PREREQUISITE); the log's own content is checked when it is read.
    if runtime == "ollama" and not isolation_declared(target):
        return "trace_prerequisite", runtime
    return None, runtime


def _probe_stop(record: RequestRecord, chunks: int) -> dict:
    """Server stop of a probe that never reached a matching trace, from how its stream ended."""
    if _health(record) == "interrupted":
        return {"status": "inconclusive", "reason": "incomplete", "summary": "The run ended before this probe's generation completed."}
    if record.status in {"failed", "timeout"}:
        return {"status": "inconclusive", "reason": "incomplete", "summary": "Generation failed before cancellation could be verified."}
    if record.status == "completed" and record.finish_reason:
        return {"status": "inconclusive", "reason": reply_finished(record, chunks), "summary": REPLY_FINISHED}
    if record.status == "cancelled" and record.client_cancelled_at_ns and not record.server_request_id:
        return {"status": "inconclusive", "reason": "request_id_missing", "summary": SUMMARIES["request_id_missing"]}
    if record.status == "cancelled" and record.client_cancelled_at_ns:
        return {"status": "inconclusive", "reason": "no_matching_trace",
                "summary": "No sufficient matching runtime evidence arrived within the observation window."}
    return {"status": "inconclusive", "reason": "incomplete", "summary": "Generation was not observably cancelled after answer chunks."}


def request_sent(record: RequestRecord | None) -> bool:
    """A cancellation can leave a retained request record even before transport entry."""
    return record is not None and not record.not_dispatched and record.sent is not False


def _health(record: RequestRecord | None) -> str:
    """Inference health of a reference, probe generation or follow-up request, from ``request_outcome``.

    ``failure`` only for a genuine error; ``budget`` when reasoning spent the output budget;
    ``interrupted`` when the run ended it or never sent it (None); ``ok`` otherwise, including a
    probe's own intentional cancellation.
    """
    if record is None:
        return "interrupted"
    outcome = request_outcome(record)
    if outcome in REQUEST_OUTCOME_ERRORS:
        return "failure"
    if outcome == "budget_exhausted":
        return "budget"
    if outcome == "not_dispatched" or (outcome in {"cancelled", "intentional_stop"} and not record.client_cancelled_at_ns):
        return "interrupted"  # Only a probe's own cut after the trigger chunks records a client cancel time.
    return "ok"


def _record_probe(evidence: dict, record: RequestRecord, control: RequestRecord | None, chunks: int) -> dict:
    """Retain the same evidence whether the generation returned or its task was cancelled."""
    stop = _probe_stop(record, chunks)
    probe = {"request_id": record.id, "server_request_id": record.server_request_id,
             "status": "inconclusive", "reason": stop["summary"], "server_stop": stop,
             "followup_id": None, "followup_valid": False}
    health = _health(record)
    if health in {"failure", "budget"}:
        probe[health] = "generation"
    if health == "failure":
        probe["generation_outcome"] = request_outcome(record)
    if control:
        probe["control_id"] = control.id
    evidence["attempted"] += 1
    evidence["probes"].append(probe)
    return probe


def _within_window(row: dict, runtime: str, monotonic_end_ns: int, wall_end_ns: int) -> bool:
    """Bound a late poll by the timestamp the evidence source records locally."""
    if runtime == "sglang" and row.get("received_monotonic_ns") is not None:
        received = row["received_monotonic_ns"]
        return type(received) is int and received <= monotonic_end_ns
    # SGLang rows without monotonic timing can only give an inconclusive diagnosis.
    received = row.get("admitted_at_ns" if runtime == "ollama" else "received_at_ns")
    return type(received) is int and received <= wall_end_ns


def _wait_text(wait: dict, configured: float, cause: str | None) -> str:
    """What a trace wait without a match observed; never more than the time it ran."""
    seconds = math.floor(wait["seconds"] * 10) / 10
    if wait["ended"] == "expired":
        return f"No matching server trace arrived within the {configured:g} s trace wait."
    ended = "The run's time limit" if wait["ended"] == "run_deadline" else "The run's stop" + (f" ({cause.rstrip('.')})" if cause else "")
    return f"{ended} ended the wait for a matching server trace after {seconds:.1f} s of the configured {configured:g} s."


async def exercise(run, target, client, fixtures) -> None:
    """Probe server stop with the configured trace or log; record why when it cannot run.

    Early exits send no request. Probes run only with a supported same-host runtime and its
    evidence source (``trace_file`` for SGLang/vLLM, ``server_log`` for Ollama). Only evidence
    is recorded here; ``backend_summary`` derives every aggregate from it, also for a run cut short.
    A run that ends a request (a cancelled or unsent record, or this task cancelled) is never a
    failure: the probe records the interruption and a cancelled task still re-raises.
    """
    options = run.config.effective_check(CHECK)
    evidence = {"reason": "not_run", "attempted": 0, "completed": 0, "planned": options["samples"],
                "cleanup_seconds": options["cleanup_seconds"], "trace_wait_seconds": options["trace_wait_seconds"],
                "probes": []}
    run.observations[target.name]["backend_cancellation"] = evidence
    reason, runtime = server_stop_blocker(run.config, target)
    evidence["runtime"] = runtime
    if reason == "trace_prerequisite":  # The blocker's only prerequisite is Ollama isolation.
        evidence["prerequisite"] = ISOLATION_PREREQUISITE
        evidence["backend_cause"] = "single_slot_not_declared"
    if reason is None:
        evidence["verification_scope"] = "capacity_release" if runtime == "ollama" else "terminal_abort"
        try:
            if runtime == "ollama":
                from giraffe.ollama_cancellation import OllamaLogTail
                tail = OllamaLogTail(options["server_log"], target)
            else:
                tail = TraceTail(options["trace_file"])
        except TraceUnusable as exc:
            reason = "trace_prerequisite"
            evidence.update(prerequisite=str(exc), backend_cause=exc.cause)
        except OSError:
            reason = "trace_unavailable"
            evidence["backend_cause"] = "trace_unreadable"
        except ValueError:
            rc._violation("Backend evidence open failure has no backend_cause")
            reason = "trace_unavailable"
            evidence["backend_cause"] = "unmapped_cause"
    if reason is not None:
        evidence["reason"] = reason
        return
    del evidence["reason"]
    spec, followup_spec = fixtures["backend_cancellation"]
    run.emit("scenario_started", target.name, "backend_cancel", planned_requests=server_request_bound(options["samples"], runtime))
    for _ in range(options["samples"]):
        control = None
        if runtime == "ollama":
            control_spec = spec.model_copy(update={"cancel_after_chunks": None,
                "fixture_id": "limits.backend_cancel.control.v1", "scenario": "backend_cancel_control"})
            control = await run.request(target, client, control_spec)
            health = _health(control)
            if health == "interrupted":  # No probe ran; server stop is incomplete against planned.
                break
            if health != "ok":
                evidence["attempted"] += 1
                spent = health == "budget"
                summary = ("The uncancelled Ollama reference exhausted its output budget" if spent else
                           "The uncancelled Ollama reference failed") + " before the server-stop probe could run."
                evidence["probes"].append({"request_id": control.id, "control_id": control.id,
                    "stage": "reference", "status": "inconclusive", "followup_valid": False,
                    **({"budget": "reference"} if spent else {"failure": "reference"}),
                    "reason": ("Uncancelled reference exhausted its output budget before the cancellation probe." if spent else
                               "Uncancelled reference inference failed before the cancellation probe."),
                    "server_stop": {"status": "inconclusive", "reason": "incomplete", "summary": summary}})
                break
            try:
                tail.read()  # Discard completed reference admissions before this probe.
                while tail.has_more and not run.stop.is_set() and clock.monotonic() < run.deadline:
                    await asyncio.sleep(0)
                    tail.read()
            except (OSError, ValueError):
                evidence["interrupted"] = "trace_unavailable"
                break
        started = clock.time_ns()
        try:
            record = await run.request(target, client, spec)
        except asyncio.CancelledError as exc:
            record = getattr(exc, "giraffe_record", None)
            if request_sent(record):
                probe = _record_probe(evidence, record, control, options["cancel_after_chunks"])
                probe["interrupted_by"] = run.stop_reason(target.name)
            raise
        if not request_sent(record):
            break
        probe = _record_probe(evidence, record, control, options["cancel_after_chunks"])
        if _health(record) == "interrupted":
            probe["interrupted_by"] = run.stop_reason(target.name)
            break

        async def follow() -> bool:
            """Send the probe's follow-up; False when the run ended it."""
            try:
                followup = await run.request(target, client, followup_spec)
            except asyncio.CancelledError as exc:
                # The runner retains the terminal record before propagating task cancellation.
                followup = getattr(exc, "giraffe_record", None)
                if request_sent(followup):
                    probe["followup_id"] = followup.id
                probe["interrupted_by"] = run.stop_reason(target.name)
                raise
            if request_sent(followup):
                probe["followup_id"] = followup.id
            followup_health = _health(followup) if probe["followup_id"] else "interrupted"
            probe["followup_valid"] = followup_health == "ok"
            if followup_health == "failure":
                probe["failure"] = probe.get("failure", "followup")
            elif followup_health == "budget":
                probe["budget"] = probe.get("budget", "followup")
            elif followup_health == "interrupted":
                probe["interrupted_by"] = run.stop_reason(target.name)
                return False
            return True

        traced = record.status == "cancelled" and record.client_cancelled_at_ns and record.server_request_id
        if runtime == "ollama":
            # Admission into the only slot proves the previous request released
            # capacity; a fast HTTP response by itself is never evidence.
            def unproven() -> None:
                """The run ended the follow-up, so the evidence this probe needs never existed: no trace wait."""
                if traced:
                    probe["reason"] = "The run ended before this probe's follow-up could show capacity release."
                    probe["server_stop"] = {"status": "inconclusive", "reason": "incomplete", "summary": probe["reason"]}
            try:
                followed = await follow()
            except asyncio.CancelledError:
                unproven()
                raise
            if not followed:
                unproven()
                break
        if traced:
            probe["client_cancelled_at_ns"] = record.client_cancelled_at_ns
            waiting = clock.monotonic()
            trace_end = waiting + options["trace_wait_seconds"]
            trace_end_ns = round(trace_end * 1e9)
            wall_end_ns = clock.time_ns() + round(options["trace_wait_seconds"] * 1e9)
            deadline = min(run.deadline, trace_end)
            ended, polled, final_poll = None, False, False
            native_rows = []
            try:
                while True:
                    if run.stop.is_set():
                        ended = "stopped"
                        break
                    now = clock.monotonic()
                    if now >= run.deadline:
                        ended = "run_deadline"
                        break
                    # A snapshot started before expiry can finish afterwards. In that
                    # case there may still be in-window appends beyond its end.
                    if not tail.has_more:
                        final_poll = now >= trace_end
                    polled = True
                    try:
                        rows = tail.read()
                    except (OSError, ValueError):
                        ended = "read_error"
                        probe["reason"] = "Trace evidence became unavailable or invalid."
                        probe["server_stop"] = {"status": "inconclusive", "reason": "trace_unavailable", "summary": probe["reason"]}
                        break
                    # Poll once through expiry. A late wake or a slow read must not extend the
                    # observation window, even if the trace contains a matching request ID.
                    now = clock.monotonic()
                    if now >= run.deadline:
                        ended = "run_deadline"
                        break
                    if now >= trace_end:
                        rows = [row for row in rows if _within_window(row, runtime, trace_end_ns, wall_end_ns)]
                    match = None
                    if runtime == "ollama":
                        from giraffe.ollama_cancellation import evaluate_slot_reuse
                        native_rows.extend(rows)
                        if len(native_rows) > 2:
                            ended = "ambiguous"
                            probe["reason"] = "Interleaved Ollama runner admissions make correlation ambiguous."
                            probe["server_stop"] = {"status": "inconclusive", "reason": "no_matching_trace", "summary": probe["reason"]}
                            break
                        if tail.has_more:  # A later admission in this snapshot can invalidate the pair.
                            await asyncio.sleep(0)
                            continue
                        if (control and control.observed_model == record.observed_model
                                and control.output.startswith(record.output)):
                            match = evaluate_slot_reuse(native_rows, started, record.client_cancelled_at_ns, options["cleanup_seconds"], control)
                        else:
                            ended = "ambiguous"
                            probe["reason"] = "Cancelled output did not match the deterministic reference prefix."
                            probe["server_stop"] = {"status": "inconclusive", "reason": "no_matching_trace", "summary": probe["reason"]}
                            break
                    else:
                        for row in rows:
                            # The IDs of the record are already without image data.
                            match = evaluate(record, without_quoted_images(row, run.images), started, options["cleanup_seconds"], runtime)
                            if match:
                                break
                    if match:
                        ended = "matched"
                        probe.update(match)
                        # Follow-up failure must not overwrite a proven termination.
                        if runtime == "ollama":
                            probe["server_stop"] = ({"status": "fail", "reason": "kept_running", "summary": match["reason"]}
                                                    if match["status"] == "fail" else
                                                    {"status": "inconclusive", "reason": "capacity_only",
                                                     "summary": "Runner capacity was released; native abort reason is unavailable."})
                        else:
                            probe["server_stop"] = {"status": match["status"], "reason": match["code"], "summary": match["reason"]}
                        evidence["completed"] += 1
                        break
                    if tail.has_more:
                        await asyncio.sleep(0)
                        continue
                    if final_poll:
                        ended = "expired"
                        break
                    await asyncio.sleep(min(.1, max(0, deadline - clock.monotonic())))
            finally:  # Also when this task is cancelled: the wait records how it ended, then the cancel propagates.
                if ended is None:  # Cancelled: the follow-up after this wait will not run either.
                    ended = "run_deadline" if clock.monotonic() >= run.deadline else "stopped"
                    probe.setdefault("interrupted_by", run.stop_reason(target.name))
                wait = probe["trace_wait"] = {"ended": ended, "seconds": clock.monotonic() - waiting}
                if ended in {"expired", "run_deadline", "stopped"}:
                    if polled:
                        cause = run.stop_reason(target.name) if ended == "stopped" else None
                        probe["reason"] = _wait_text(wait, options["trace_wait_seconds"], cause)
                        probe["server_stop"] = {"status": "inconclusive", "reason": "no_matching_trace", "summary": probe["reason"]}
                    else:  # The run stopped before any read: no trace wait to report.
                        probe["reason"] = "The run stopped before the server trace could be read."
                        probe["server_stop"] = {"status": "inconclusive", "reason": "incomplete", "summary": probe["reason"]}
        if runtime != "ollama":
            followed = await follow()
        if not followed:
            break
    run.emit("scenario_completed", target.name, "backend_cancel", status=backend_summary(evidence)["status"])


def followup_state(probe: dict) -> str:
    """``failure``, ``budget``, ``not_run`` or ``ok``: the inference health after one server-stop probe."""
    if probe.get("failure"):
        return "failure"
    if probe.get("budget"):
        return "budget"
    return "ok" if probe.get("followup_valid") else "not_run"


def followup_issue(probes: list[dict], outcome: str) -> tuple[str, str] | None:
    """The stage and diagnosis of the first server-stop request with this inference outcome."""
    probe = next((probe for probe in probes if followup_state(probe) == outcome), None)
    if probe is None:
        return None
    stage = probe[outcome]
    if stage == "reference":
        return stage, probe["server_stop"]["summary"]
    request = "generation" if stage == "generation" else "follow-up"
    if outcome == "failure":
        ended = "timed out" if stage == "generation" and probe.get("generation_outcome") == "timeout" else "failed"
        return stage, f"The server-stop probe's {request} request {ended}."
    return stage, f"The server-stop probe's {request} request exhausted its output budget before an answer."


def backend_summary(backend: dict) -> dict:
    """Every aggregate of the server-stop evidence: status, summary, verified count and follow-up summary.

    Pure, so a report cut short gets the same values as a finished one. A probe's status is its
    native server evidence (for Ollama, capacity release); its reference, generation and follow-up
    requests are inference health, described in ``followup_summary``.
    """
    if backend.get("reason"):  # Stopped before any probe: nothing sent.
        return {"status": "inconclusive", "verified": 0, "summary": _summary(backend["reason"], backend)}
    probes = backend.get("probes", [])
    statuses = [probe["status"] for probe in probes]
    result = {"status": "inconclusive", "verified": statuses.count("pass"),
              "summary": "Server stop is inconclusive for one or more probes; inspect runtime evidence."}
    if "fail" in statuses:
        result.update(status="fail", summary="A cancelled request kept running on the server; inspect probe evidence.")
    elif statuses and len(statuses) == backend.get("planned") and all(status == "pass" for status in statuses):
        result.update(status="pass", summary=(
            "Every probe reused the exclusive Ollama runner slot within the deadline with less cache growth than its capped reference; native abort reason is unavailable."
            if backend.get("runtime") == "ollama" else
            "Every probe has a matching terminal abort within the cleanup deadline."))
    states_ = [followup_state(probe) for probe in probes]
    issue = followup_issue(probes, "failure") or followup_issue(probes, "budget")
    if issue is not None:
        result["followup_summary"] = issue[1]
    elif "not_run" in states_:
        cause = next((probe["interrupted_by"] for probe in probes if probe.get("interrupted_by")), None)
        result["followup_summary"] = ("A server-stop probe's follow-up did not complete before the run ended"
                                      + (f" ({cause.rstrip('.')})" if cause else "")
                                      + ", so inference after it is unverified.")
    elif probes:
        result["followup_summary"] = "Every server-stop probe's follow-up request succeeded."
    return result
