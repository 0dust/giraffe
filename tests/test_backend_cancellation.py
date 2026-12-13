"""Runtime-specific evidence behind the single Limits and cancellation check."""

import importlib
import json
import sys
import types
from datetime import datetime, timezone

import pytest

from giraffe.backend_cancellation import evaluate, server_stop_result
from giraffe.models import CHECK_NAMES, RequestRecord, Target
from giraffe.ollama_cancellation import OllamaLogTail, evaluate_slot_reuse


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


@pytest.mark.parametrize("runtime,backend_status,verdicts,expected", [
    ("sglang", "pass", ["pass", "pass", "pass"], "pass"),
    ("vllm", "fail", ["pass", "pass", "pass"], "pass"),
    ("sglang", "fail", ["pass", "fail", "pass"], "fail"),
    ("sglang", "inconclusive", ["pass"], "inconclusive"),
    ("sglang", "inconclusive", ["pass", "inconclusive", "pass"], "inconclusive"),
    ("ollama", "pass", ["inconclusive"] * 3, "inconclusive"),
    ("sglang", "unverified", [], "unverified"),
    (None, "blocked", [], "blocked"),
])
def test_server_stop_verdict_requires_all_native_terminations_not_combined_backend_status(
    runtime, backend_status, verdicts, expected,
):
    evidence = {"runtime": runtime, "status": backend_status, "planned": 3,
                "attempted": len(verdicts), "summary": "Evidence unavailable",
                "probes": [{"server_stop": {"status": status}} for status in verdicts]}
    result, reason = server_stop_result(evidence)
    assert result["status"] == expected
    assert result["verified"] == verdicts.count("pass")
    cause = {"fail": "server_stop_failed", "pass": None, "unverified": None, "blocked": None}.get(
        expected, "backend_unverified")
    assert (reason and reason.code) == cause
    if cause == "backend_unverified":
        assert reason.params == {"backend_cause": "capacity_release_only" if runtime == "ollama"
                                 else "termination_unconfirmed"}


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
    with pytest.raises(ValueError, match="single-slot"):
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


@pytest.mark.parametrize("reference,expected", [
    (control(valid=False, status="failed"), "fail"),
    (control(valid=False, status="timeout"), "fail"),
    (control(valid=False), "fail"),
    (control(valid=False, error_code="reasoning_budget_exhausted"), "inconclusive"),
    (control(valid=False, status="failed", error_code="no_answer_output", reasoning="thinking"), "inconclusive"),
    (control(valid=False, status="cancelled"), "inconclusive"),
    (control(valid=False, status="timeout", intentional=True), "inconclusive"),
    (control(valid=False, status="failed", not_dispatched=True), "inconclusive"),
], ids=["failed", "timeout", "invalid", "budget_exhausted", "reasoning_only",
        "cancelled", "intentional_timeout", "not_dispatched"])
async def test_unusable_ollama_reference_stops_before_cancellation(tmp_path, reference, expected):
    from giraffe.backend_cancellation import exercise
    from giraffe.fixtures import builtin_fixtures
    from giraffe.models import RunConfig

    path = tmp_path / "server.log"
    path.write_text(LOG)
    target = Target(name="local", url="http://127.0.0.1:1234/v1", model="tiny",
                    metrics_profile="ollama", deployment={"serving": SINGLE})
    config = RunConfig(targets=[target], checks=["cancellation"], test_options={"cancellation": {
        "backend_verification": "required", "server_log": str(path), "samples": 1}})
    calls = []

    class Run(_StubRun):
        async def request(self, target, client, spec):
            calls.append(spec)
            return reference

    run = Run(config)
    await exercise(run, target, None, builtin_fixtures(config))
    spec, = calls
    assert spec.scenario == "backend_cancel_control" and spec.cancel_after_chunks is None
    evidence = run.observations["local"]["backend_cancellation"]
    probe, = evidence["probes"]
    assert probe["stage"] == "reference" and probe["control_id"] == reference.id
    assert evidence["status"] == probe["status"] == expected
    assert evidence["attempted"] == 1 and evidence["completed"] == 0


# --- Backend-evidence causes: each names what the site observed (TraceUnusable.cause, the probe roll-up) ---

from tests.reasons import assert_reasons  # noqa: E402
from tests.test_runner import client as client  # noqa: E402,F401

OPEN_FAILED = "Backend evidence is unavailable or its runtime prerequisites were not met."
LOG = 'Listening on 127.0.0.1:1234\nmsg=load request="{Operation:commit Parallel:1 KvSize:1024}"\n'
SINGLE = {"parallelism": 1, "exclusive": True}


def _cancellation(monkeypatch, client, target, options):
    from tests.test_ladder_reasons import suite
    service = Target(**{"name": "service", "model": "local", "url": "http://localhost:1234"} | target)
    return suite(monkeypatch, client, "cancellation", targets=[service], test_options={
        "cancellation": {"backend_verification": "required"} | options})


@pytest.mark.parametrize("log,serving,url,cause", [
    (LOG, {"parallelism": 1, "exclusive": False}, None, "single_slot_not_declared"),
    (LOG, {"exclusive": True}, None, "single_slot_not_declared"),
    ("Listening on 127.0.0.1:1234\n", SINGLE, None, "load_record_not_in_log"),
    (LOG.replace("Parallel:1", "Parallel:4"), SINGLE, None, "runtime_not_single_slot"),
    (LOG.replace("127.0.0.1:1234", "127.0.0.1:11434"), SINGLE, None, "target_address_not_in_log"),
    (LOG.replace("127.0.0.1:1234", "[::]:1234"), SINGLE, None, "target_address_not_in_log"),
    # Two unmet conditions: the first, in today's order, names the cause.
    (LOG.replace("Parallel:1", "Parallel:4"), {"parallelism": 1, "exclusive": False}, None, "runtime_not_single_slot"),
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
    assert check.metrics["backend_cancellation"]["summary"] == OPEN_FAILED
    assert_reasons(check, "backend_unverified", backend_cause=cause,
                   sentence="Backend evidence is unavailable or its runtime prerequisites were not met.")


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
    assert check.metrics["backend_cancellation"]["summary"] == OPEN_FAILED
    assert_reasons(check, "backend_unverified", backend_cause=cause,
                   sentence="Backend evidence is unavailable or its runtime prerequisites were not met.")


def test_untyped_open_failure_is_a_labelling_gap(monkeypatch, client, tmp_path, caplog):
    """A ValueError without a cause raises under strict labelling and is unmapped_cause otherwise."""
    import giraffe.backend_cancellation
    from giraffe import states

    class Untyped:
        def __init__(self, path):
            raise ValueError("no cause")
    monkeypatch.setattr(giraffe.backend_cancellation, "TraceTail", Untyped)
    path = tmp_path / "traces.jsonl"
    path.touch()
    import asyncio
    from giraffe.backend_cancellation import exercise
    from giraffe.models import RunConfig
    target = Target(name="local", url="http://127.0.0.1:1/v1", model="tiny", metrics_profile="sglang")
    config = RunConfig(targets=[target], checks=["cancellation"], test_options={"cancellation": {
        "backend_verification": "required", "trace_file": str(path)}})
    with pytest.raises(AssertionError, match="no backend_cause"):
        asyncio.run(exercise(_StubRun(config), target, None, {}))
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    check = _cancellation(monkeypatch, client, {"metrics_profile": "sglang"}, {"trace_file": str(path)})
    assert check.metrics["backend_cancellation"]["summary"] == OPEN_FAILED
    assert_reasons(check, "unmapped_cause", sentence="Backend evidence is unavailable or its runtime prerequisites were not met.")
    assert "Backend evidence open failure has no backend_cause: ValueError('no cause')" in caplog.text


def test_every_trace_unusable_cause_is_a_registered_backend_cause():
    import ast
    from pathlib import Path
    from giraffe import reason_codes as rc
    causes = rc.VERDICT_REASONS["backend_unverified"].values["backend_cause"]
    found = []
    for path in sorted(Path(rc.__file__).parent.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "TraceUnusable":
                assert isinstance(node.args[0], ast.Constant), f"{path.name}:{node.lineno}: cause is not a literal"
                found.append(node.args[0].value)
    assert found and set(found) <= causes, set(found) - causes


@pytest.mark.parametrize("target,cause", [
    ({"deployment": {"runtime": {"engine": "triton"}}}, "runtime_unrecognized"),
    ({"metrics_profile": "mtplx"}, "runtime_unrecognized"),
    ({"deployment": {"runtime": {"engine": "invalid"}}}, "runtime_unrecognized"),
    ({"metrics_profile": "sglang", "deployment": {"runtime": {"engine": "vllm"}}}, "runtime_unconfirmed"),
    ({}, "runtime_unconfirmed"),
])
def test_runtime_this_check_does_not_know_is_unrecognized_not_unconfirmed(monkeypatch, client, target, cause):
    check = _cancellation(monkeypatch, client, target, {})
    assert check.status == "blocked"
    assert_reasons(check, "backend_unverified", backend_cause=cause,
                   sentence="Requires unambiguous runtime metadata and a same-host target (shared clock).")


def test_invalid_runtime_declaration_is_unconfirmed():
    """A non-string declaration (only reachable without model validation) is an invalid one."""
    import asyncio
    from giraffe.backend_cancellation import exercise
    from giraffe.models import RunConfig
    target = Target(name="local", url="http://127.0.0.1:1/v1", model="tiny")
    config = RunConfig(targets=[target], checks=["cancellation"],
                       test_options={"cancellation": {"backend_verification": "required"}})
    target.deployment.runtime["engine"] = 3
    run = _StubRun(config)
    asyncio.run(exercise(run, target, None, {}))
    assert run.observations["local"]["backend_cancellation"]["runtime"] == "invalid"
    assert run.backend_cancellation_reasons["local"].params == {"backend_cause": "runtime_unconfirmed"}


class _StubRun:
    """The run surface backend_cancellation.exercise reads; ``replies`` maps a scenario to a reply function."""

    def __init__(self, config, replies=None, deadline=float("inf")):
        self.config, self.replies, self.deadline = config, replies or {}, deadline
        self.observations = {"local": {}}
        self.backend_cancellation_reasons = {}
        self.stop = None

    def emit(self, *args, **kwargs):
        pass

    async def request(self, target, client, spec):
        import asyncio
        if self.stop is None:
            self.stop = asyncio.Event()
        reply = self.replies.get(spec.scenario)
        return reply(self, spec) if reply else None


def test_stream_off_is_labelled_no_stream_at_the_configuration_guard():
    import asyncio
    from giraffe.backend_cancellation import exercise
    from giraffe.models import RunConfig
    target = Target(name="local", url="http://127.0.0.1:1/v1", model="tiny", metrics_profile="sglang")
    for stream, options, code in ((False, {"trace_file": "/tmp/x"}, "no_stream"), (True, {}, "backend_unverified")):
        config = RunConfig(targets=[target], checks=["cancellation"], stream=stream,
                           test_options={"cancellation": {"backend_verification": "required"} | options})
        run = _StubRun(config)
        asyncio.run(exercise(run, target, None, {}))
        assert run.observations["local"]["backend_cancellation"]["summary"] == (
            "Runtime evidence is required; client close alone is insufficient.")
        assert run.backend_cancellation_reasons["local"].code == code
        if code == "backend_unverified":
            assert run.backend_cancellation_reasons["local"].params == {"backend_cause": "trace_not_configured"}


def _probe(run, spec):
    from giraffe import clock
    return RequestRecord(id="probe", target="local", fixture_id=spec.fixture_id, scenario=spec.scenario,
                         check_ids=["cancellation"], started_at="now", status="cancelled", output="1 2",
                         observed_model="tiny", server_request_id="rid", client_cancelled_at_ns=clock.time_ns())


def _stopping_probe(run, spec):
    run.stop.set()
    return _probe(run, spec)


def _followup(run, spec):
    return RequestRecord(id="followup", target="local", fixture_id=spec.fixture_id, scenario=spec.scenario,
                         check_ids=["cancellation"], started_at="now", status="completed", valid=True, output="Okay")


def _reference(run, spec):
    return control(fixture_id=spec.fixture_id, scenario=spec.scenario, output="1 2 3", observed_model="tiny",
                   completion_tokens=spec.max_tokens, requested_max_tokens=spec.max_tokens)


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
    from giraffe import clock
    from giraffe.backend_cancellation import exercise
    from giraffe.fixtures import builtin_fixtures
    from giraffe.models import RunConfig
    from giraffe.sglang_traces import TraceTail
    from tests.virtual_clock import run_virtual
    path = tmp_path / "evidence.log"
    path.write_text(LOG.replace("1234", "11435") if runtime == "ollama" else "")
    target = Target(name="local", url="http://127.0.0.1:11435/v1", model="tiny", metrics_profile=runtime,
                    deployment={"serving": SINGLE})
    config = RunConfig(targets=[target], checks=["cancellation"], test_options={"cancellation": {
        "backend_verification": "required", "samples": 1, "trace_wait_seconds": 1,
        "server_log" if runtime == "ollama" else "trace_file": str(path)}})
    if unreadable:
        def rotated(self):
            raise ValueError("trace file rotated or truncated")
        monkeypatch.setattr(TraceTail, "read", rotated)

    async def scenario():
        import asyncio
        run = _StubRun(config, replies, clock.monotonic() + deadline if deadline else float("inf"))
        run.stop = asyncio.Event()
        await exercise(run, target, None, builtin_fixtures(config))
        return run
    run = run_virtual(monkeypatch, scenario())
    evidence = run.observations["local"]["backend_cancellation"]
    assert evidence["status"] == "inconclusive"
    assert evidence["summary"] == "Backend cancellation is unverified for one or more probes; inspect runtime evidence."
    assert run.backend_cancellation_reasons["local"].params == {"backend_cause": cause}
