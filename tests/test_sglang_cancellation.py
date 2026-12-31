import asyncio
import json
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

import httpx
import pytest

from giraffe import clock, reason_codes, runner
from giraffe.backend_cancellation import evaluate, server_stop_reason
from giraffe.client import LLMClient
from giraffe.fixtures import builtin_fixtures
from giraffe.models import DEFAULT_CHECKS, RequestRecord, RequestSpec, RunConfig, Target
from giraffe.request_outcome import request_outcome
from giraffe.sglang_traces import TraceTail, terminal_spans
from tests.check_text import shown
from tests.reasons import assert_reasons
from tests.virtual_clock import run_virtual


def trace(**changes):
    return {"schema_version": 1, "source": "sglang::request", "request_id": "rid",
            "model": "tiny", "finish_reasons": ["abort"], "trace_id": "abcd",
            "started_at_ns": 100, "finished_at_ns": 300, "received_at_ns": 400,
            "received_monotonic_ns": 400} | changes


def cancelled(**changes):
    return RequestRecord(id="client", target="local", fixture_id="cancel", scenario="backend_cancel",
                         check_ids=["cancellation"], started_at="now", status="cancelled",
                         server_request_id="rid", observed_model="tiny",
                         client_cancelled_at_ns=200,
                         client_cancelled_monotonic_ns=200).model_copy(update=changes)


@pytest.mark.parametrize("suite_cap,check_cap", [(2, None), (16, None), (2048, None), (16, 96), (16, 2048)])
def test_sglang_fixtures_are_opt_in_versioned_and_respect_resolved_output_budget(suite_cap, check_cap):
    target = Target(name="local", url="http://localhost", model="tiny", metrics_profile="sglang")
    assert "backend_cancellation" not in builtin_fixtures(RunConfig(targets=[target]))
    # Server stop is always checked, but probes are built only when a trace or log can show it.
    assert "backend_cancellation" not in builtin_fixtures(RunConfig(targets=[target], checks=["cancellation"]))
    configured = RunConfig(
        targets=[target], checks=["cancellation"], max_output_tokens=suite_cap,
        test_options={"cancellation": {"trace_file": "traces.jsonl", "cancel_after_chunks": 2,
                                       "max_output_tokens": check_cap}})
    fixtures = builtin_fixtures(runner._check_config(configured, "cancellation"))
    probe, followup = fixtures["backend_cancellation"]
    assert probe.max_tokens == (check_cap or suite_cap) and probe.cancel_after_chunks == 2
    assert probe.input_chars == len(probe.messages[0]["content"])
    assert probe.fixture_id.endswith(".v1") and followup.fixture_id.endswith(".v1")
    assert followup.scorer == "none" and followup.max_tokens == (check_cap or suite_cap)


@pytest.mark.parametrize("reason,received,status", [
    ("abort", 300, "pass"), ("abort", 2_000_000_200, "inconclusive"),
    ("length", 2_000_000_200, "inconclusive"), ("stop", 300, "inconclusive"),
])
def test_correlated_terminal_reason_and_local_receipt_bound_decide_verdict(reason, received, status):
    row = trace(finish_reasons=[reason], received_monotonic_ns=received)
    assert evaluate(cancelled(), row, 90, 1)["status"] == status


@pytest.mark.parametrize("changes", [
    {"request_id": "other"}, {"model": "other"}, {"source": "sglang::scheduler"},
    {"started_at_ns": 0}, {"finished_at_ns": 80}, {"finished_at_ns": "300"},
    {"received_at_ns": 0}, {"received_monotonic_ns": 150}, {"finish_reasons": ["abort_requested"]},
    {"schema_version": 2},
])
def test_unrelated_stale_malformed_or_dispatch_only_evidence_cannot_pass(changes):
    assert evaluate(cancelled(), trace(**changes), 90, 1) is None


def test_native_protobuf_collector_only_saves_terminal_metadata():
    proto = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")
    request = proto.ExportTraceServiceRequest()
    scope = request.resource_spans.add().scope_spans.add()
    span = scope.spans.add(start_time_unix_nano=100, end_time_unix_nano=300, trace_id=b"1234")
    attrs = {"module": "sglang::request", "rid": "rid", "gen_ai.request.id": "rid",
             "gen_ai.response.model": "tiny", "gen_ai.response.finish_reasons": '["abort"]',
             "prompt": "private prompt", "Authorization": "private token"}
    for key, value in attrs.items():
        span.attributes.add(key=key).value.string_value = value
    # Child spans and frontend spans must not masquerade as terminal request evidence.
    child = scope.spans.add()
    child.CopyFrom(span)
    child.attributes[0].value.string_value = "sglang::scheduler"
    rows = terminal_spans(request.SerializeToString())
    assert len(rows) == 1 and rows[0]["finish_reasons"] == ["abort"]
    assert rows[0]["request_id"] == "rid" and rows[0]["finished_at_ns"] == 300
    assert 0 < rows[0]["received_monotonic_ns"] <= time.monotonic_ns()
    assert "private" not in json.dumps(rows) and "Authorization" not in json.dumps(rows)
    with pytest.raises(Exception):
        terminal_spans(b"not protobuf")


def test_collector_cli_receives_native_otlp_and_rejects_invalid_input(tmp_path):
    proto = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")
    request = proto.ExportTraceServiceRequest()
    span = request.resource_spans.add().scope_spans.add().spans.add(
        start_time_unix_nano=100, end_time_unix_nano=300)
    for key, value in {"module": "sglang::request", "rid": "rid", "gen_ai.request.id": "rid",
                       "gen_ai.response.model": "tiny", "gen_ai.response.finish_reasons": '["abort"]'}.items():
        span.attributes.add(key=key).value.string_value = value
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    path = tmp_path / "traces.jsonl"
    process = subprocess.Popen([sys.executable, "-m", "giraffe.cli", "sglang-traces",
                                "--output", str(path), "--port", str(port)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=.2, trust_env=False) as client:
            for _ in range(100):
                try:
                    response = client.post("/v1/traces", content=request.SerializeToString(),
                                           headers={"Content-Type": "application/x-protobuf"})
                    break
                except httpx.ConnectError:
                    assert process.poll() is None
                    time.sleep(.02)
            else:
                pytest.fail("Trace receiver did not start")
            assert response.status_code == 200
            assert json.loads(path.read_text())["finish_reasons"] == ["abort"]
            assert client.post("/v1/traces", content=b"invalid", headers={
                "Content-Type": "application/x-protobuf"}).status_code == 400
            assert client.post("/v1/traces", content=b"invalid").status_code == 415
            assert client.post("/wrong", content=b"invalid").status_code == 404
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_collector_cli_rejects_invalid_port_without_network(capsys, tmp_path):
    pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")
    from giraffe.cli import main
    assert main(["sglang-traces", "--output", str(tmp_path / "traces"), "--port", "0"]) == 4
    assert "1..65535" in capsys.readouterr().err


def test_tail_ignores_prior_rows_handles_partial_writes_and_rejects_rotation(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text(json.dumps(trace()) + "\n")
    tail = TraceTail(str(path))
    assert tail.read() == []
    with path.open("a") as sink:
        sink.write('{"request_id":')
    assert tail.read() == []
    with path.open("a") as sink:
        sink.write('"fresh"}\n')
    assert tail.read() == [{"request_id": "fresh"}]
    path.rename(tmp_path / "old")
    path.write_text("")
    with pytest.raises(ValueError, match="rotated"):
        tail.read()


def test_tail_drains_only_the_bytes_available_at_the_start_of_a_poll(tmp_path):
    path = tmp_path / "traces"
    path.touch()
    tail = TraceTail(str(path))
    path.write_bytes(b'{"id":1}\n' * 7500)
    first = tail.read()
    assert tail.has_more
    with path.open("ab") as sink:
        sink.write(b'{"id":2}\n')
    assert first + tail.read() == [{"id": 1}] * 7500
    assert not tail.has_more
    assert tail.read() == [{"id": 2}]


def test_tail_rejects_unbounded_records_and_malformed_json(tmp_path):
    path = tmp_path / "traces"
    path.touch()
    tail = TraceTail(str(path))
    path.write_text("x" * 17000)
    with pytest.raises(ValueError, match="16 KiB"):
        tail.read()
    path.write_text("")
    tail = TraceTail(str(path))
    path.write_text("invalid\n")
    with pytest.raises(ValueError):
        tail.read()
    with pytest.raises(ValueError, match="regular file"):
        TraceTail(str(tmp_path))


async def test_real_client_closes_after_answer_chunks_and_keeps_exact_server_id(monkeypatch):
    class Stream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            for content in ("", "1", "2", "3"):
                chunk = {"id": "native-rid", "model": "tiny", "choices": [
                    {"delta": {"content": content}, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            await asyncio.sleep(10)

        async def aclose(self):
            self.closed = True

    stream = Stream()
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))))
    target = Target(name="local", url="http://localhost", model="tiny")
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        result = await client.execute(RequestSpec(
            fixture_id="cancel", scenario="backend_cancel", check_ids=["cancellation"],
            messages=[{"role": "user", "content": "count"}], cancel_after_chunks=2))
    assert result.status == "cancelled" and result.answer_chunks == 2
    assert result.output == "12" and stream.closed
    assert result.server_request_id == "native-rid" and result.client_cancelled_at_ns
    assert 0 < result.client_cancelled_monotonic_ns <= time.monotonic_ns()
    assert not result.stream_terminated


def trace_client(path, mode, *, trace_fields=None):
    """A fake SGLang endpoint whose backend-cancel probes write ``mode``'s trace rows to ``path``."""
    class Client:
        _supports_rate_limit_control = mode == "followup_not_dispatched"

        def __init__(self, target, config, *, max_connections=None):
            self.config = config

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def execute(self, spec, **kwargs):
            if self._supports_rate_limit_control:
                if spec.scenario == "backend_cancel_followup":
                    raise ValueError("Cannot prepare follow-up")
                kwargs["_before_send"]()
            if spec.scenario not in {"backend_cancel", "backend_cancel_followup"}:
                status = "cancelled" if spec.scenario == "client_cancel" else "timeout" if spec.scenario == "client_deadline" else "completed"
                output = ("blue [END] green" if spec.fixture_id.startswith("limits.stop_control")
                          else "blue" if spec.fixture_id == "limits.stop.v1"
                          else str(spec.expected or "answer") if spec.scorer != "none" else "1 2")
                if mode == "answer_mismatch" and spec.scenario == "cancellation_probe":
                    output = "Wrong follow-up answer"
                if mode in {"budget_copy_miss", "repeated_copy_miss", "missing_copy_miss"} and spec.scenario in {
                        "cancellation_baseline", "cancellation_probe"}:
                    output = "Wrong answer before and after cancellation"
                return RequestRecord(id=uuid.uuid4().hex, fixture_id=spec.fixture_id, scenario=spec.scenario,
                    check_ids=spec.check_ids, target="local", started_at=datetime.now(timezone.utc).isoformat(),
                    status=status, valid=status == "completed", output=output, output_tokens=1,
                    first_output_ms=1, elapsed_ms=2, client_cancelled_ms=2 if status == "cancelled" else None,
                    answer_chunks=spec.cancel_after_chunks or 1,
                    finish_reason=None if status == "cancelled" else "stop",
                    client_cancelled_at_ns=clock.time_ns() if spec.scenario == "client_cancel" else None)
            now = clock.time_ns()
            cancel_mono = None
            if spec.cancel_after_chunks:
                if mode == "generation_exhausted":
                    return RequestRecord(
                        id=uuid.uuid4().hex, fixture_id=spec.fixture_id, scenario=spec.scenario,
                        check_ids=spec.check_ids, target="local", started_at=datetime.now(timezone.utc).isoformat(),
                        status="completed", valid=False, finish_reason="length",
                        requested_max_tokens=spec.max_tokens or self.config.effective_check("cancellation")["max_output_tokens"],
                        error_code=reason_codes.REASONING_BUDGET_EXHAUSTED,
                    )
                if mode in {"generation_error", "generation_timeout"}:
                    return RequestRecord(
                        id=uuid.uuid4().hex, fixture_id=spec.fixture_id, scenario=spec.scenario,
                        check_ids=spec.check_ids, target="local",
                        started_at=datetime.now(timezone.utc).isoformat(),
                        status="failed" if mode == "generation_error" else "timeout",
                        http_status=500 if mode == "generation_error" else None,
                        error="HTTP 500" if mode == "generation_error" else "request deadline exceeded",
                    )
                # Keep timestamps in their true order; receipt can lag termination.
                start = now
                await asyncio.sleep(.001)
                cancel = clock.time_ns()
                cancel_mono = clock.monotonic_ns()
                delay = .002 if mode in {"late", "late_budget"} else .0001
                await asyncio.sleep(delay)
                end = time.time_ns()
                if mode not in {"missing", "missing_copy_miss"}:
                    offset = -18_000_000 if mode == "clock_skew" else 0
                    with path.open("a") as sink:
                        sink.write(json.dumps(trace(
                            request_id="other" if mode == "wrong_id" else "rid",
                            started_at_ns=start+offset, finished_at_ns=end+offset, received_at_ns=clock.time_ns(),
                            received_monotonic_ns=clock.monotonic_ns(),
                            finish_reasons=["stop" if mode == "natural" else "abort"]) | (trace_fields or {})) + "\n")
                status, output, timestamp = "cancelled", "1 2", cancel
            else:
                status = "failed" if mode == "followup_error" else "completed"
                output, timestamp = "Okay", None
                if mode == "followup_budget":  # A reasoning model spent the follow-up's whole output budget.
                    record = RequestRecord(
                        id=uuid.uuid4().hex, fixture_id=spec.fixture_id, scenario=spec.scenario,
                        check_ids=spec.check_ids, target="local", started_at=datetime.now(timezone.utc).isoformat(),
                        status="completed", valid=False, output="", finish_reason="length", observed_model="tiny",
                        error_code=reason_codes.REASONING_BUDGET_EXHAUSTED, http_status=200)
                    assert request_outcome(record) == "budget_exhausted"
                    return record
            return RequestRecord(
                id=uuid.uuid4().hex, fixture_id=spec.fixture_id, scenario=spec.scenario,
                check_ids=spec.check_ids, target="local", started_at=datetime.now(timezone.utc).isoformat(),
                status=status, valid=status == "completed", output=output, observed_model="tiny",
                server_request_id=None if mode == "no_id" and spec.cancel_after_chunks else "rid",
                client_cancelled_at_ns=timestamp, http_status=200,
                client_cancelled_monotonic_ns=cancel_mono,
            )
    return Client


def test_saved_and_public_reports_keep_only_terminal_trace_facts(monkeypatch, tmp_path):
    from giraffe.reporting import write_report
    from giraffe.run_wire import api_report

    path = tmp_path / "traces.jsonl"
    path.touch()
    private = {"attachments": {"prompt": "private prompt text", "Authorization": "private trace token"},
               "trace_id": "private trace identifier"}
    monkeypatch.setattr(runner, "LLMClient", trace_client(path, "abort", trace_fields=private))
    config = RunConfig(targets=[Target(name="local", url="http://localhost", model="tiny",
                                       metrics_profile="sglang")], checks=["cancellation"],
                       test_options={"cancellation": {"samples": 1, "trace_file": str(path)}})

    report = run_virtual(monkeypatch, runner.run_suite(config))
    raw_trace = json.loads(path.read_text())
    assert raw_trace["attachments"] == private["attachments"] and raw_trace["trace_id"] == private["trace_id"]
    result = next(check for check in report.checks if check.id == "cancellation")
    probe, = result.metrics["backend_cancellation"]["probes"]
    assert result.status == "pass" and probe["trace"]["finish_reasons"] == ["abort"]
    assert probe["trace"]["request_id"] == "rid" and probe["trace"]["received_monotonic_ns"] > 0
    assert "trace_id" not in probe["trace"]
    saved_json = write_report(report, tmp_path / "run").read_text()
    public_json = json.dumps(api_report(report))
    for private_value in [*private["attachments"].values(), private["trace_id"]]:
        assert private_value not in saved_json
        assert private_value not in public_json


@pytest.mark.parametrize("mode,expected", [
    ("abort", "pass"), ("late", "inconclusive"), ("missing", "inconclusive"),
    ("natural", "inconclusive"), ("followup_error", "fail"),
    ("wrong_id", "inconclusive"), ("budget", "inconclusive"), ("late_budget", "inconclusive"),
    ("answer_mismatch", "fail"), ("clock_skew", "pass"),
    ("generation_error", "fail"), ("generation_timeout", "fail"),
    ("followup_budget", "inconclusive"), ("budget_copy_miss", "inconclusive"),
    ("followup_not_dispatched", "inconclusive"), ("repeated_copy_miss", "pass"),
    ("missing_copy_miss", "inconclusive"),
])
def test_runner_preserves_probe_evidence_and_honest_coverage(monkeypatch, tmp_path, mode, expected):
    server = {"late": "exporter_delay", "late_budget": "exporter_delay", "missing": "no_matching_trace",
              "missing_copy_miss": "no_matching_trace", "wrong_id": "no_matching_trace", "natural": "natural_completion_race",
              "generation_error": "incomplete", "generation_timeout": "incomplete"}.get(mode, "stopped")
    path = tmp_path / "traces.jsonl"
    path.touch()

    Client = trace_client(path, mode)
    monkeypatch.setattr(runner, "LLMClient", Client)
    config = RunConfig(targets=[Target(name="local", url="http://localhost", model="tiny",
                                     metrics_profile="sglang")], checks=["cancellation"],
                       max_requests=8 if mode in {"budget", "budget_copy_miss", "late_budget"} else 20,
                       max_duration_seconds=2,
                       test_options={"cancellation": {"samples": 1, "trace_file": str(path),
                           "cleanup_seconds": .001 if mode in {"late", "late_budget"} else 1, "trace_wait_seconds": .02}})
    report = run_virtual(monkeypatch, runner.run_suite(config))
    check = next(c for c in report.checks if c.id == "cancellation")
    assert check.status == expected and check.required
    results = check.metrics["cancellation_results"]
    followup, stopped, answer = results["followup"], results["server_stopped"], results["answer"]
    backend = check.metrics["backend_cancellation"]
    assert answer["grading_version"] == 2
    assert stopped["reason"] == server
    if mode in {"budget", "budget_copy_miss", "late_budget"}:
        # The budget ran out before the probe's follow-up: follow-up is unverified, never a pass (issue #222 review).
        assert (followup["status"], followup["reason"]) == ("inconclusive", "followup_not_run")
        assert check.metrics["mechanism_cause"] == "followup_not_run"
        assert_reasons(check, "budget_limited", sentence="Request budget reached before this check finished")
        # PR 332 round 2: the backend panel agrees with server stop; the unsent follow-up is its own line.
        termination = ("inconclusive", 0) if mode == "late_budget" else ("pass", 1)
        assert (backend["status"], backend["verified"]) == termination, backend
        assert (stopped["status"], stopped["verified"]) == termination
        assert "did not complete before the run ended" in backend["followup_summary"]
        assert "follow-up" not in backend["summary"].lower()
        assert (answer["replies_received"], answer["replies_attempted"]) == (1, 1)
    elif expected == "inconclusive" and server != "stopped":
        assert check.metrics["mechanism_cause"] == "server_" + server
    assert backend["probes"][0]["server_request_id"] == (
        None if mode in {"generation_error", "generation_timeout"} else "rid")
    assert check.evidence_ids
    if mode in {"generation_error", "generation_timeout", "followup_error"}:
        # A failed probe generation or follow-up is inference health, reported as follow-up.
        assert followup["status"] == "fail"
        assert check.metrics["mechanism_cause"] == "followup_failed"
    if mode in {"generation_error", "generation_timeout"}:
        # The generation request failed. Both follow-ups succeeded.
        assert backend["status"] == "inconclusive" and backend["verified"] == 0
        assert (backend["probes"][0]["status"], backend["probes"][0]["failure"]) == ("inconclusive", "generation")
        assert backend["probes"][0]["followup_valid"]
        assert (followup["completed"], followup["attempted"], followup["backend_stage"]) == (2, 2, "generation")
        diagnosis = ("server-stop probe's generation request timed out" if mode == "generation_timeout"
                     else "server-stop probe's generation request failed")
        assert diagnosis in backend["followup_summary"]
        assert diagnosis in followup["summary"]
        assert diagnosis in check.summary
        assert "Inspect the server-stop probe's generation request and fix the server error or timeout" in check.advice
        assert stopped["status"] == "inconclusive"
        assert answer["status"] == "pass"
    if mode == "answer_mismatch":
        assert backend["status"] == "pass"
        assert stopped["status"] == "pass"
        assert followup["status"] == "pass"
        assert answer["status"] == "fail" and answer["copy_cause"] == "condition"
        assert answer["label"] == "Reply received, copy score failed"
        assert (answer["replies_received"], answer["replies_attempted"]) == (2, 2)
        assert "protocol failures" not in shown(check)
        assert_reasons(check, "correctness_below_limit", answer_kind="condition", phase="after_cancellation",
                       sentence="answers went wrong only with cancellation")
    if mode == "followup_error":
        assert stopped["status"] == "pass"
        assert (backend["status"], backend["verified"], backend["probes"][0]["status"]) == ("pass", 1, "pass")
        assert answer["status"] == "pass"
        assert (answer["replies_received"], answer["replies_attempted"]) == (1, 2)
    if mode == "followup_not_dispatched":
        record = next(r for r in report.requests if r.scenario == "backend_cancel_followup")
        assert record.not_dispatched and record.sent is False
        assert stopped["status"] == "pass"
        assert backend["probes"][0]["followup_id"] is None
        assert (followup["status"], followup["reason"], followup["attempted"]) == (
            "inconclusive", "followup_not_run", 1)
        copy = next(r for r in report.requests if r.scenario == "cancellation_probe")
        assert set(answer["evidence_ids"]) == {copy.id, record.id}
        assert (answer["replies_received"], answer["replies_attempted"]) == (1, 1)
        assert_reasons(check, "not_dispatched", sentence="could not be prepared locally and were not sent")
    if mode == "followup_budget":
        assert stopped["status"] == backend["status"] == "pass"
        assert (followup["status"], followup["reason"], followup["backend_stage"]) == (
            "inconclusive", "reasoning_budget", "followup")
        assert "exhausted its output budget" in backend["followup_summary"]
        assert (answer["replies_received"], answer["replies_attempted"]) == (2, 2)
        assert answer["label"] == "Reply without an answer, copy score passed"
        assert_reasons(check, "reasoning_budget_exhausted", fixture="followup",
                       sentence="The server-stop probe's follow-up request exhausted its output budget before an answer")
    if mode in {"budget_copy_miss", "repeated_copy_miss", "missing_copy_miss"}:
        assert answer["copy_cause"] == "model"
        assert (answer["copy_correct"], answer["copy_scored"]) == (0, 1)
        assert "short.code.v2" in answer["summary"]
    if mode == "budget_copy_miss":
        assert answer["label"] == "Some follow-ups not completed, copy score failed"
    if mode == "late":
        assert stopped["status"] == "inconclusive"
        assert_reasons(check, "backend_unverified", backend_cause="termination_unconfirmed",
                       sentence="exporter delay prevents determining termination time")
        assert answer["status"] == "pass"
    if expected == "pass":
        assert backend["probes"][0]["trace"]["finish_reasons"] == ["abort"]
        assert backend["probes"][0]["followup_valid"]


def _virtual_trace_run(monkeypatch, tmp_path, mode, max_requests):
    path = tmp_path / "traces.jsonl"
    path.touch()
    monkeypatch.setattr(runner, "LLMClient", trace_client(path, mode))
    config = RunConfig(targets=[Target(name="local", url="http://localhost", model="tiny", metrics_profile="sglang")],
                       checks=["cancellation"], max_requests=max_requests, max_duration_seconds=2,
                       test_options={"cancellation": {"samples": 1, "trace_file": str(path), "trace_wait_seconds": .02}})
    report = run_virtual(monkeypatch, runner.run_suite(config))
    return next(c for c in report.checks if c.id == "cancellation")


def test_exhausted_server_stop_generation_names_budget_without_failing(monkeypatch, tmp_path):
    check = _virtual_trace_run(monkeypatch, tmp_path, "generation_exhausted", 20)
    backend = check.metrics["backend_cancellation"]
    probe, = backend["probes"]
    assert probe["budget"] == "generation" and probe["followup_valid"]
    assert (check.status, check.metrics["mechanism_cause"]) == ("inconclusive", "reasoning_budget")
    followup = check.metrics["cancellation_results"]["followup"]
    assert (followup["completed"], followup["attempted"], followup["backend_stage"]) == (2, 2, "generation")
    diagnosis = "server-stop probe's generation request exhausted its output budget"
    assert diagnosis in backend["followup_summary"]
    assert diagnosis in followup["summary"]
    assert_reasons(check, "reasoning_budget_exhausted", fixture="generation",
                   sentence="server-stop probe's generation request exhausted its output budget")
    assert "Raise max_output_tokens" in check.advice


@pytest.mark.parametrize("max_requests", range(1, 11))
def test_a_budget_cut_never_leaves_every_section_passing(monkeypatch, tmp_path, max_requests):
    # Issue #222 review: no section passes without positive evidence, so an overall verdict that is
    # not a pass always has a section that says why, wherever the request budget cuts the check.
    check = _virtual_trace_run(monkeypatch, tmp_path, "abort", max_requests)
    statuses = {key: section["status"] for key, section in check.metrics["cancellation_results"].items()}
    assert (check.status != "pass") == any(status != "pass" for status in statuses.values()), (check.summary, statuses)
    assert (check.status == "fail") == ("fail" in statuses.values()), statuses
    assert (check.status == "pass") == (max_requests >= 9)  # 7 check requests, one probe, its follow-up.


def test_response_without_a_request_id_names_that_and_claims_no_trace_wait(monkeypatch, tmp_path):
    check = _virtual_trace_run(monkeypatch, tmp_path, "no_id", 20)
    stopped = check.metrics["cancellation_results"]["server_stopped"]
    assert (stopped["status"], stopped["reason"]) == ("inconclusive", "request_id_missing")
    assert check.metrics["mechanism_cause"] == "server_request_id_missing"
    assert "request ID" in check.summary and "arrived within" not in check.summary
    assert "GIRAFFE_TRACE_MODEL" not in shown(check)


def test_probe_cancelled_after_trace_opened_is_interrupted_not_unconfigured(monkeypatch, tmp_path):
    import giraffe.backend_cancellation
    path = tmp_path / "traces.jsonl"
    path.touch()
    probing = asyncio.Event()

    class Client:
        def __init__(self, *args, max_connections=None):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def execute(self, spec, **kwargs):
            if spec.scenario == "backend_cancel":
                probing.set()
                await asyncio.sleep(10)
            status = "cancelled" if spec.scenario == "client_cancel" else "timeout" if spec.scenario == "client_deadline" else "completed"
            output = ("blue [END] green" if spec.fixture_id.startswith("limits.stop_control")
                      else "blue" if spec.fixture_id == "limits.stop.v1"
                      else str(spec.expected or "answer") if spec.scorer != "none" else "1 2")
            return RequestRecord(id=uuid.uuid4().hex, fixture_id=spec.fixture_id, scenario=spec.scenario,
                check_ids=spec.check_ids, target="local", started_at=datetime.now(timezone.utc).isoformat(),
                status=status, valid=status == "completed", output=output, output_tokens=1,
                first_output_ms=1, elapsed_ms=2, client_cancelled_ms=2 if status == "cancelled" else None,
                answer_chunks=spec.cancel_after_chunks or 1, finish_reason=None if status == "cancelled" else "stop",
                client_cancelled_at_ns=time.time_ns() if spec.scenario == "client_cancel" else None)

    exercise = giraffe.backend_cancellation.exercise

    async def interrupted(run, target, client, fixtures):
        task = asyncio.create_task(exercise(run, target, client, fixtures))
        await probing.wait()  # The trace is open and the first probe request is in flight.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    monkeypatch.setattr(runner, "LLMClient", Client)
    monkeypatch.setattr(giraffe.backend_cancellation, "exercise", interrupted)
    report = run_virtual(monkeypatch, runner.run_suite(RunConfig(
        targets=[Target(name="local", url="http://localhost", model="tiny", metrics_profile="sglang")],
        checks=["cancellation"], max_requests=20, max_duration_seconds=5,
        test_options={"cancellation": {"samples": 1, "trace_file": str(path)}})))
    check = next(c for c in report.checks if c.id == "cancellation")
    stopped = check.metrics["cancellation_results"]["server_stopped"]
    assert check.status == "inconclusive"
    assert (stopped["status"], stopped["reason"]) == ("inconclusive", "incomplete")
    assert server_stop_reason(check.metrics["backend_cancellation"], stopped) == reason_codes.reason(
        "backend_unverified", backend_cause="probes_incomplete")
    assert_reasons(check, "followup_not_run", sentence="follow-up did not complete before the run ended")


@pytest.mark.parametrize("target,options,stream,expected", [
    ({"name": "sglang", "metrics_profile": "unknown"}, {}, True, "runtime_undeclared"),
    ({"metrics_profile": "sglang", "deployment": {"runtime": {"engine": "vllm"}}}, {}, True, "runtime_undeclared"),
    ({"metrics_profile": "sglang", "deployment": {"runtime": {"engine": ["sglang"]}}}, {}, True, "runtime_undeclared"),
    ({"metrics_profile": "llamacpp"}, {"trace_file": "/missing/traces"}, True, "runtime_unsupported"),
    ({"url": "http://remote", "metrics_profile": "sglang"}, {"trace_file": "/missing/traces"}, True, "remote_target"),
    ({"metrics_profile": "sglang"}, {}, True, "no_trace_configured"),
    ({"metrics_profile": "ollama"}, {"trace_file": "/missing/traces"}, True, "no_trace_configured"),
    ({"metrics_profile": "sglang"}, {"trace_file": "/missing/traces"}, True, "trace_unavailable"),
    ({"metrics_profile": "sglang"}, {"trace_file": "/missing/traces"}, False, "no_stream"),
])
def test_unavailable_backend_evidence_never_passes_or_dispatches_requests(
    monkeypatch, target, options, stream, expected,
):
    def respond(request):
        return httpx.Response(404 if request.url.path == "/metrics" else 503)

    transport = httpx.MockTransport(respond)
    original = httpx.AsyncClient

    def mock_client(**kwargs):
        kwargs["trust_env"] = False
        return original(**kwargs, transport=transport)

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)
    report = run_virtual(monkeypatch, runner.run_suite(RunConfig(
        targets=[{"name": "local", "url": "http://localhost:1", "model": "tiny"} | target],
        checks=["cancellation"], stream=stream,
        max_requests=8, max_duration_seconds=5,
        test_options={"cancellation": options})))
    check = next(c for c in report.checks if c.id == "cancellation")
    assert check.metrics["backend_cancellation"]["status"] == "inconclusive"
    stopped = check.metrics["cancellation_results"]["server_stopped"]
    assert (stopped["status"], stopped["reason"], stopped["attempted"]) == ("inconclusive", expected, 0)
    assert check.status != "pass"
    assert not any(r.scenario.startswith("backend_cancel") for r in report.requests)
    assert "cancellation" not in DEFAULT_CHECKS


def test_trace_wait_cut_by_the_run_deadline_reports_the_observed_wait(monkeypatch, tmp_path):
    # PR 332 round 2: the run's 2 s limit ends a 10 s trace wait early; the summary names the
    # observed wait and why it ended, never "within 10 s".
    path = tmp_path / "traces.jsonl"
    path.touch()
    monkeypatch.setattr(runner, "LLMClient", trace_client(path, "missing"))
    config = RunConfig(targets=[Target(name="local", url="http://localhost", model="tiny", metrics_profile="sglang")],
                       checks=["cancellation"], max_requests=20, max_duration_seconds=2,
                       test_options={"cancellation": {"samples": 1, "trace_file": str(path), "trace_wait_seconds": 10}})
    report = run_virtual(monkeypatch, runner.run_suite(config))
    check = next(c for c in report.checks if c.id == "cancellation")
    stopped = check.metrics["cancellation_results"]["server_stopped"]
    assert (stopped["status"], stopped["reason"]) == ("inconclusive", "no_matching_trace")
    assert "within 10 s" not in stopped["summary"] and "within 10 s" not in check.summary
    assert "The run's time limit ended the wait" in stopped["summary"] and "of the configured 10 s" in stopped["summary"]
    wait = check.metrics["backend_cancellation"]["probes"][0]["trace_wait"]
    assert wait["ended"] == "run_deadline" and 0 < wait["seconds"] < 2
