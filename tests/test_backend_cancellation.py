"""Runtime-specific evidence behind the single Limits and cancellation check."""

import asyncio
import importlib
import json
import sys
import types
from datetime import datetime, timezone

import pytest

from giraffe import clock, reason_codes as rc, states
from giraffe.backend_cancellation import (
    backend_summary,
    evaluate,
    exercise,
    server_stop_reason,
    server_stop_result,
)
from giraffe.fixtures import builtin_fixtures
from giraffe.models import CHECK_NAMES, RequestRecord, RunConfig, Target
from giraffe.ollama_cancellation import OllamaLogTail, evaluate_slot_reuse
from giraffe.sglang_traces import TraceTail, TraceUnusable
from tests.reasons import assert_reasons
from tests.test_ladder_reasons import suite
from tests.test_runner import client as client
from tests.virtual_clock import run_virtual


def control(**changes):
    return RequestRecord(id="reference", target="o", fixture_id="reference", scenario="control", check_ids=["cancellation"],
                         started_at="now", status="completed", valid=True,
                         finish_reason="length", completion_tokens=128, requested_max_tokens=128).model_copy(update=changes)


def admissions(**changes):
    return [{"source": "ollama::runner", "id": 0, "prompt": 40, "cache": 100, "admitted_at_ns": 100},
            {"source": "ollama::runner", "id": 0, "prompt": 10, "cache": 48, "admitted_at_ns": 300} | changes]


def test_cancellation_catalog_has_one_runtime_independent_check():
    assert CHECK_NAMES["cancellation"] == "Cancellation & timeouts"
    assert not any("sglang" in key or "ollama" in key or "vllm" in key for key in CHECK_NAMES)


@pytest.mark.parametrize("runtime,verdicts,expected,reason", [
    ("sglang", [("pass", "stopped")] * 3, "pass", "stopped"),
    ("sglang", [("pass", "stopped"), ("fail", "kept_running"), ("inconclusive", "no_matching_trace")], "fail", "kept_running"),
    ("sglang", [("pass", "stopped")], "inconclusive", "incomplete"),
    ("vllm", [("pass", "stopped"), ("inconclusive", "no_matching_trace"), ("inconclusive", "reply_finished_at_cap")],
     "inconclusive", "reply_finished_at_cap"),
    ("vllm", [("inconclusive", "natural_completion_race"), ("inconclusive", "reply_finished_unstreamed"), ("pass", "stopped")],
     "inconclusive", "reply_finished_unstreamed"),
    ("sglang", [("inconclusive", "trace_timing_unavailable"), ("inconclusive", "exporter_delay"), ("pass", "stopped")],
     "inconclusive", "exporter_delay"),
    ("vllm", [("inconclusive", "no_matching_trace"), ("inconclusive", "natural_completion_race"), ("pass", "stopped")],
     "inconclusive", "natural_completion_race"),
    ("ollama", [("inconclusive", "capacity_only")] * 3, "inconclusive", "capacity_only"),
    ("ollama", [("inconclusive", "capacity_only"), ("inconclusive", "no_matching_trace"), ("pass", "stopped")],
     "inconclusive", "no_matching_trace"),
])
def test_server_stop_is_pass_fail_or_inconclusive_with_the_most_specific_probe_reason(runtime, verdicts, expected, reason):
    evidence = {"runtime": runtime, "status": "pass" if runtime == "ollama" else "inconclusive",
                "planned": 3, "attempted": len(verdicts),
                "trace_wait_seconds": 10,
                "probes": [{"server_stop": {"status": status, "reason": code, "summary": (
                    "Reply finished before cancellation could be exercised." if code.startswith("reply_finished_") else "probe.")}}
                           for status, code in verdicts]}
    result = server_stop_result(evidence)
    assert (result["status"], result["reason"]) == (expected, reason)
    assert result["verified"] == sum(status == "pass" for status, _ in verdicts)
    typed = server_stop_reason(evidence, result)
    if expected == "pass":
        assert typed is None
    elif expected == "fail":
        assert typed == rc.reason("server_stop_failed")
    else:
        cause = {
            "capacity_only": "capacity_release_only",
            "incomplete": "probes_incomplete",
            "exporter_delay": "termination_unconfirmed",
            "natural_completion_race": "termination_unconfirmed",
        }.get(reason, "probes_unverified")
        assert typed == rc.reason("backend_unverified", backend_cause=cause)
    assert result["summary"].endswith(".")
    if reason.startswith("reply_finished_"):
        assert result["summary"] == "Reply finished before cancellation could be exercised."


@pytest.mark.parametrize("reason,runtime,text", [
    ("no_stream", None, "streaming"),
    ("runtime_undeclared", None, "not declared"),
    ("runtime_unsupported", "llamacpp", "llamacpp"),
    ("remote_target", "vllm", "not on this machine"),
    ("no_trace_configured", "vllm", "vLLM trace_file"),
    ("no_trace_configured", "sglang", "SGLang trace_file"),
    ("no_trace_configured", "ollama", "capacity-release evidence only"),
    ("trace_unavailable", "vllm", "could not be read"),
    ("trace_prerequisite", "ollama", "Parallel must be 1"),
    ("not_run", None, "did not run"),
])
def test_server_stop_never_probed_is_inconclusive_with_its_reason(reason, runtime, text):
    evidence = {"runtime": runtime, "status": "inconclusive", "reason": reason, "attempted": 0, "probes": [],
                "prerequisite": "Parallel must be 1"}
    result = server_stop_result(evidence)
    assert (result["status"], result["reason"], result["attempted"]) == ("inconclusive", reason, 0)
    assert text in result["summary"]


@pytest.mark.parametrize("rows,reference,expected", [
    (admissions(), control(), "pass"),
    (admissions(admitted_at_ns=2_000_000_200), control(), "inconclusive"),
    (admissions(id=1), control(), None),
    (admissions(cache=168), control(), "fail"),
    (admissions(), control(finish_reason="stop"), None),
    (admissions(), control(valid=False), None),
    (admissions(), control(requested_max_tokens=256), None),
    (admissions() + admissions(), control(), None),
    (admissions(admitted_at_ns=150), control(), None),
])
def test_ollama_requires_isolated_same_slot_early_release_and_capped_reference(rows, reference, expected):
    result = evaluate_slot_reuse(rows, 90, 200, 1, reference)
    assert (result["status"] if result else None) == expected
    if result:
        assert result["termination_ms"] is None
        assert result["evidence_kind"] == "single_slot_reuse"


def test_ollama_native_logs_require_single_slot_startup_and_ignore_prior_admissions(tmp_path):
    path = tmp_path / "server.log"
    path.write_text('Listening on 127.0.0.1:11435\nmsg=load request="{Operation:commit Parallel:1 KvSize:1024}"\n')
    target = Target(name="arbitrary-label", url="http://127.0.0.1:11435/v1", model="tiny",
                    deployment={"serving": {"parallelism": 1, "exclusive": True}})
    tail = OllamaLogTail(str(path), target)
    assert tail.read() == []
    with path.open("a") as sink:
        sink.write('time=2026-10-11T10:00:00.123Z level=DEBUG msg="loading cache slot" id=0 cache=40 prompt=25 used=0 remaining=25\n')
        sink.write('time=2026-10-11T10:00:00.124Z level=INFO msg="aborting completion request due to client closing the connection"\n')
    rows = tail.read()
    assert len(rows) == 1 and rows[0]["cache"] == 40
    assert rows[0]["admitted_at_ns"] == int(datetime(2026, 10, 11, 10, 0, 0, 123000, timezone.utc).timestamp() * 1e9)
    with path.open("a") as sink:
        sink.write('time=2026-10-11T10:00:00.125Z level=DEBUG msg="context limit hit - shifting" id=0 limit=128\n')
    with pytest.raises(ValueError, match="shifting"):
        tail.read()
    with pytest.raises(TraceUnusable, match="single-slot"):
        OllamaLogTail(str(path), target.model_copy(update={"url": "http://localhost:11434"}))


def test_vllm_terminal_evidence_does_not_accept_sglang_or_dispatch_events():
    record = RequestRecord(id="probe", target="v", fixture_id="probe", scenario="backend_cancel", check_ids=["cancellation"],
                           started_at="now", server_request_id="chatcmpl-abc", observed_model="tiny",
                           client_cancelled_at_ns=200, status="cancelled")
    row = {"schema_version": 1, "source": "vllm::scheduler", "request_id": "chatcmpl-abc",
           "model": "tiny", "finish_reasons": ["abort"], "started_at_ns": 100,
           "finished_at_ns": 300, "received_at_ns": 400}
    assert evaluate(record, row, 90, 1, "vllm")["status"] == "pass"
    assert evaluate(record, row, 90, 1, "sglang") is None
    assert evaluate(record, row | {"finish_reasons": ["abort_requested"]}, 90, 1, "vllm") is None


@pytest.mark.parametrize("deferred,missing,expected", [(False, False, True), (True, False, False), (False, True, False)])
def test_vllm_scheduler_observer_only_writes_after_native_cache_release(monkeypatch, tmp_path, deferred, missing, expected):
    class Scheduler:
        def _free_request(self, request, delay_free_blocks=False):
            assert delay_free_blocks == deferred
            if not deferred:
                del self.requests[request.request_id]
            return (None, None)

    native = types.ModuleType("vllm.v1.core.sched.scheduler")
    native.Scheduler = Scheduler
    monkeypatch.setitem(sys.modules, native.__name__, native)
    monkeypatch.delitem(sys.modules, "giraffe.vllm_cancellation_hooks", raising=False)
    hooks = importlib.import_module("giraffe.vllm_cancellation_hooks")
    path = tmp_path / "traces.jsonl"
    if not missing:
        path.touch()
    monkeypatch.setenv("GIRAFFE_TRACE_FILE", str(path))
    monkeypatch.setenv("GIRAFFE_TRACE_MODEL", "tiny")
    request = types.SimpleNamespace(request_id="chatcmpl-native-1234abcd", arrival_time=1,
                                    status=types.SimpleNamespace(name="FINISHED_ABORTED"))
    scheduler = hooks.CancellationScheduler()
    scheduler.requests = {request.request_id: request}
    assert scheduler._free_request(request, delay_free_blocks=deferred) == (None, None)
    assert bool(path.exists() and path.read_text()) == expected
    if expected:
        row = json.loads(path.read_text())
        assert row["request_id"] == "chatcmpl-native" and row["finish_reasons"] == ["abort"]
    monkeypatch.delitem(sys.modules, "giraffe.vllm_cancellation_hooks", raising=False)


async def test_failed_ollama_reference_fails_without_dispatching_cancellation(tmp_path):
    path = tmp_path / "server.log"
    path.write_text('Listening on 127.0.0.1:11435\nmsg=load request="{Operation:commit Parallel:1 KvSize:1024}"\n')
    target = Target(name="local", url="http://127.0.0.1:11435/v1", model="tiny",
                    metrics_profile="ollama", deployment={"serving": {"parallelism": 1, "exclusive": True}})
    config = RunConfig(targets=[target], checks=["cancellation"], test_options={"cancellation": {
        "server_log": str(path), "samples": 1}})

    class Run:
        observations = {"local": {}}
        calls = []

        def emit(self, *args, **kwargs):
            pass

        async def request(self, target, client, spec):
            self.calls.append(spec)
            return control(valid=False, status="failed")

    run = Run()
    run.config = config
    await exercise(run, target, None, builtin_fixtures(config))
    assert len(run.calls) == 1 and run.calls[0].cancel_after_chunks is None
    evidence = run.observations["local"]["backend_cancellation"]
    # The failed reference affects inference health and leaves server stop inconclusive.
    summary = backend_summary(evidence)
    assert summary["status"] == "inconclusive" and evidence["probes"][0]["stage"] == "reference"
    assert evidence["probes"][0]["failure"] == "reference" and "failed" in summary["followup_summary"]
    assert server_stop_result(evidence)["status"] == "inconclusive"


# --- Backend-evidence causes: each names what the site observed (TraceUnusable.cause, the probe roll-up) ---

LOG = 'Listening on 127.0.0.1:1234\nmsg=load request="{Operation:commit Parallel:1 KvSize:1024}"\n'
SINGLE = {"parallelism": 1, "exclusive": True}


def _cancellation(monkeypatch, client, target, options):
    service = Target(**{"name": "service", "model": "local", "url": "http://localhost:1234"} | target)
    return suite(monkeypatch, client, "cancellation", targets=[service], test_options={"cancellation": options})


@pytest.mark.parametrize("log,serving,url,cause", [
    (LOG, {"parallelism": 1, "exclusive": False}, None, "single_slot_not_declared"),
    (LOG, {"exclusive": True}, None, "single_slot_not_declared"),
    ("Listening on 127.0.0.1:1234\n", SINGLE, None, "load_record_not_in_log"),
    (LOG.replace("Parallel:1", "Parallel:4"), SINGLE, None, "runtime_not_single_slot"),
    (LOG.replace("127.0.0.1:1234", "127.0.0.1:11434"), SINGLE, None, "target_address_not_in_log"),
    (LOG.replace("127.0.0.1:1234", "[::]:1234"), SINGLE, None, "target_address_not_in_log"),
    # The declaration is checked before the log is opened.
    (LOG.replace("Parallel:1", "Parallel:4"), {"parallelism": 1, "exclusive": False}, None, "single_slot_not_declared"),
    # An out-of-range port is read before the later conditions, as today.
    ("Listening on 127.0.0.1:1234\n", SINGLE, "http://localhost:99999", "target_address_not_in_log"),
    (None, SINGLE, None, "trace_unreadable"),
])
def test_ollama_evidence_open_failure_names_its_cause(monkeypatch, client, tmp_path, log, serving, url, cause):
    path = tmp_path / "server.log"
    if log is not None:
        path.write_text(log)
    check = _cancellation(monkeypatch, client, {"metrics_profile": "ollama", "deployment": {"serving": serving},
                                                **({"url": url} if url else {})}, {"server_log": str(path)})
    assert check.status == "inconclusive"
    stopped = check.metrics["cancellation_results"]["server_stopped"]
    assert (stopped["status"], stopped["attempted"]) == ("inconclusive", 0)
    diagnosis = {
        "single_slot_not_declared": "needs the target to declare deployment.serving",
        "trace_unreadable": "configured server trace or log could not be read",
    }.get(cause, "target has an invalid port" if url else "requires native single-slot startup logs")
    assert diagnosis in check.summary
    assert_reasons(check, "backend_unverified", backend_cause=cause, sentence="server-side stop inconclusive")


@pytest.mark.parametrize("kind,cause", [("directory", "trace_unreadable"), ("oversized", "trace_too_large"),
                                        ("missing", "trace_unreadable"), ("nul", "trace_unreadable")])
def test_trace_evidence_open_failure_names_its_cause(monkeypatch, client, tmp_path, kind, cause):
    path = tmp_path / "traces.jsonl"
    if kind == "directory":
        path.mkdir()
    elif kind == "oversized":
        with path.open("wb") as sink:
            sink.truncate(17 * 1024 * 1024)
    trace_file = str(path) + "\0x" if kind == "nul" else str(path)
    check = _cancellation(monkeypatch, client, {"metrics_profile": "sglang"}, {"trace_file": trace_file})
    stopped = check.metrics["cancellation_results"]["server_stopped"]
    assert (stopped["status"], stopped["attempted"]) == ("inconclusive", 0)
    diagnosis = {
        "missing": "configured server trace or log could not be read",
        "nul": "trace evidence path is invalid",
    }.get(kind, "regular file of at most 16 MiB")
    assert diagnosis in check.summary
    assert_reasons(check, "backend_unverified", backend_cause=cause, sentence="server-side stop inconclusive")


def test_untyped_open_failure_is_a_labelling_gap(monkeypatch, client, tmp_path, caplog):
    """A ValueError without a cause raises under strict labelling and is unmapped_cause otherwise."""
    import giraffe.backend_cancellation

    class Untyped:
        def __init__(self, path):
            raise ValueError("no cause")
    monkeypatch.setattr(giraffe.backend_cancellation, "TraceTail", Untyped)
    path = tmp_path / "traces.jsonl"
    path.touch()
    target = Target(name="local", url="http://127.0.0.1:1/v1", model="tiny", metrics_profile="sglang")
    config = RunConfig(targets=[target], checks=["cancellation"], test_options={"cancellation": {
        "trace_file": str(path)}})
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", True)
    with pytest.raises(AssertionError, match="no backend_cause"):
        run_virtual(monkeypatch, exercise(_StubRun(config), target, None, {}))
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    check = _cancellation(monkeypatch, client, {"metrics_profile": "sglang"}, {"trace_file": str(path)})
    stopped = check.metrics["cancellation_results"]["server_stopped"]
    assert (stopped["status"], stopped["attempted"]) == ("inconclusive", 0)
    assert_reasons(check, "unmapped_cause", sentence="configured server trace or log could not be read")
    assert "Backend evidence open failure has no backend_cause" in caplog.text


def test_every_trace_unusable_cause_is_a_registered_backend_cause():
    import ast
    from pathlib import Path
    causes = rc.VERDICT_REASONS["backend_unverified"].values["backend_cause"]
    found = []
    for path in sorted(Path(rc.__file__).parent.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "TraceUnusable":
                assert isinstance(node.args[0], ast.Constant), f"{path.name}:{node.lineno}: cause is not a literal"
                found.append(node.args[0].value)
    assert found and set(found) <= causes, set(found) - causes


@pytest.mark.parametrize("target,cause", [
    ({"metrics_profile": "llamacpp"}, "runtime_unsupported"),
    ({"metrics_profile": "sglang", "url": "http://remote"}, "target_not_same_host"),
    ({"metrics_profile": "sglang"}, "trace_not_configured"),
    ({"deployment": {"runtime": {"engine": "triton"}}}, "runtime_unrecognized"),
    ({"metrics_profile": "mtplx"}, "runtime_unrecognized"),
    ({"deployment": {"runtime": {"engine": "invalid"}}}, "runtime_unrecognized"),
    ({"metrics_profile": "sglang", "deployment": {"runtime": {"engine": "vllm"}}}, "runtime_unconfirmed"),
    ({}, "runtime_unconfirmed"),
])
def test_unavailable_runtime_evidence_leaves_cancellation_inconclusive(monkeypatch, client, target, cause):
    check = _cancellation(monkeypatch, client, target, {})
    assert check.status == "inconclusive"
    stopped = check.metrics["cancellation_results"]["server_stopped"]
    assert (stopped["status"], stopped["attempted"]) == ("inconclusive", 0)
    diagnosis = {
        "runtime_unconfirmed": "serving engine is not declared",
        "target_not_same_host": "target is not on this machine",
        "trace_not_configured": "SGLang trace_file is configured",
    }.get(cause, "reports no per-request termination")
    assert diagnosis in check.summary
    assert_reasons(check, "backend_unverified", backend_cause=cause, sentence="server-side stop inconclusive")


def test_invalid_runtime_declaration_is_unconfirmed(monkeypatch):
    """A non-string declaration (only reachable without model validation) is an invalid one."""
    target = Target(name="local", url="http://127.0.0.1:1/v1", model="tiny")
    config = RunConfig(targets=[target], checks=["cancellation"])
    target.deployment.runtime["engine"] = 3
    run = _StubRun(config)
    run_virtual(monkeypatch, exercise(run, target, None, {}))
    evidence = run.observations["local"]["backend_cancellation"]
    assert server_stop_reason(evidence, server_stop_result(evidence)) == rc.reason(
        "backend_unverified", backend_cause="runtime_unconfirmed")


class _StubRun:
    """The run surface backend_cancellation.exercise reads; ``replies`` maps a scenario to a reply function."""

    def __init__(self, config, replies=None, deadline=float("inf")):
        self.config, self.replies, self.deadline = config, replies or {}, deadline
        self.observations = {"local": {}}
        self.stop = None

    def emit(self, *args, **kwargs):
        pass

    def stop_reason(self, target):
        return "Test run stopped." if self.stop and self.stop.is_set() else None

    async def request(self, target, client, spec):
        if self.stop is None:
            self.stop = asyncio.Event()
        reply = self.replies.get(spec.scenario)
        return reply(self, spec) if reply else None


@pytest.mark.parametrize("stream,options,reason", [
    (False, {"trace_file": "/tmp/x"}, rc.reason("no_stream")),
    (True, {}, rc.reason("backend_unverified", backend_cause="trace_not_configured")),
])
def test_backend_configuration_guard_records_typed_reason(monkeypatch, stream, options, reason):
    target = Target(name="local", url="http://127.0.0.1:1/v1", model="tiny", metrics_profile="sglang")
    config = RunConfig(targets=[target], checks=["cancellation"], stream=stream,
                       test_options={"cancellation": options})
    run = _StubRun(config)
    run_virtual(monkeypatch, exercise(run, target, None, {}))
    evidence = run.observations["local"]["backend_cancellation"]
    stopped = server_stop_result(evidence)
    assert (stopped["status"], stopped["attempted"]) == ("inconclusive", 0)
    assert server_stop_reason(evidence, stopped) == reason


def _probe(run, spec):
    return RequestRecord(id="probe", target="local", fixture_id=spec.fixture_id, scenario=spec.scenario,
                         check_ids=["cancellation"], started_at="now", status="cancelled", output="1 2",
                         observed_model="tiny", server_request_id="rid", client_cancelled_at_ns=clock.time_ns())


def _stopping_probe(run, spec):
    run.stop.set()
    return _probe(run, spec)


def _followup(run, spec):
    return RequestRecord(id="followup", target="local", fixture_id=spec.fixture_id, scenario=spec.scenario,
                         check_ids=["cancellation"], started_at="now", status="completed", valid=True, output="Okay")


@pytest.mark.parametrize("runtime,replies,deadline,unreadable,cause", [
    ("sglang", {}, None, False, "probes_incomplete"),  # the probe was not sent
    ("sglang", {"backend_cancel": _probe}, None, False, "probes_incomplete"),  # the follow-up was not sent
    ("ollama", {}, None, False, "probes_incomplete"),  # the reference was not sent
    ("sglang", {"backend_cancel": _stopping_probe, "backend_cancel_followup": _followup}, None, False,
     "probes_incomplete"),  # the trace wait ended with the run stopped
    ("sglang", {"backend_cancel": _probe, "backend_cancel_followup": _followup}, .2, False,
     "probes_incomplete"),  # the trace wait ran to the run deadline
    ("sglang", {"backend_cancel": _probe, "backend_cancel_followup": _followup}, None, False,
     "probes_unverified"),  # the trace wait ran to its own deadline with no match
    ("sglang", {"backend_cancel": _probe, "backend_cancel_followup": _followup}, None, True,
     "probes_unverified"),  # the trace became unreadable
])
def test_probe_roll_up_names_a_sequence_the_run_cut(monkeypatch, tmp_path, runtime, replies, deadline, unreadable,
                                                    cause):
    path = tmp_path / "evidence.log"
    path.write_text(LOG.replace("1234", "11435") if runtime == "ollama" else "")
    target = Target(name="local", url="http://127.0.0.1:11435/v1", model="tiny", metrics_profile=runtime,
                    deployment={"serving": SINGLE})
    config = RunConfig(targets=[target], checks=["cancellation"], test_options={"cancellation": {
        "samples": 1, "trace_wait_seconds": 1,
        "server_log" if runtime == "ollama" else "trace_file": str(path)}})
    if unreadable:
        def rotated(self):
            raise TraceUnusable("trace_unreadable", "trace file rotated or truncated")
        monkeypatch.setattr(TraceTail, "read", rotated)

    async def scenario():
        run = _StubRun(config, replies, clock.monotonic() + deadline if deadline else float("inf"))
        run.stop = asyncio.Event()
        await exercise(run, target, None, builtin_fixtures(config))
        return run
    run = run_virtual(monkeypatch, scenario())
    evidence = run.observations["local"]["backend_cancellation"]
    stopped = server_stop_result(evidence)
    assert stopped["status"] == "inconclusive"
    assert server_stop_reason(evidence, stopped) == rc.reason("backend_unverified", backend_cause=cause)
