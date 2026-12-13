"""Host memory coverage follows actual inference sends through the shared request engine."""

import asyncio

import httpx
import pytest

from giraffe import clock, resources, runner
from giraffe.cli_parser import load_report
from giraffe.client import LLMClient
from giraffe.reporting import compare_baseline, write_report
from giraffe.transport import HTTPClientPool
from tests.fake_endpoint import FakeEndpoint
from tests.sim_endpoint import SimEndpoint
from tests.test_host_memory import GIB, _exporter, _node_body, _reading
from tests.test_response_plan import CHECKS, OPTIONS, configured, selected_specs
from tests.test_runner import FakeClient, config
from tests.virtual_clock import run_virtual


@pytest.fixture
def controlled_host_readings(monkeypatch):
    """Give each actual in-flight request a deterministic synthetic reading."""
    used = [20 * GIB]
    start_request = resources.HostMemoryTracker.request_started

    def sample_at_send(tracker, name):
        start_request(tracker, name)
        sent_at = clock.monotonic() - tracker.origin
        tracker.readings.append((sent_at, sent_at, _reading(used[0])))

    monkeypatch.setattr(resources.HostMemoryTracker, "start", lambda tracker: tracker)
    monkeypatch.setattr(resources.HostMemoryTracker, "request_started", sample_at_send)
    return used


def _host(report, name):
    return report.observations["targets"][name]["host_memory"]


def _assert_shared_evidence(report, name):
    records = report.requests
    assert [record.scenario for record in records] == ["initial", "warm", "warm", "generation", "generation", "generation"]
    assert all(record.sent for record in records)
    assert report.observations["request_counts"]["sent"] == 6
    results = {check.id: check for check in report.checks}
    assert [results[check].evidence_ids for check in CHECKS] == [
        [record.id for record in records[start:]] for start in (0, 0, 1, 3)
    ]
    assert report.overall == "pass", [(check.id, check.status, check.summary) for check in report.checks]
    window = _host(report, name)["window"]
    assert window["requests"] == 6
    assert window["cut_requests"] == 0
    assert window["workload"] == {"initial": 1, "warm": 2, "generation": 3}


def test_saved_exporter_comparison_preserves_shared_evidence_and_verdict(monkeypatch, tmp_path):
    sent = []

    class RecordingClient(FakeClient):
        delay = .42
        initial_slow = True
        scenarios = []
        closed = []

        async def execute(self, spec, **kwargs):
            sent.append((self.target.name, spec))
            return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", RecordingClient)
    settings = configured(
        targets=[{"name": "one", "url": "http://inference.invalid", "model": "m",
                  "host_metrics_url": "http://exporter.invalid/metrics"}],
        metrics_interval_seconds=.1,
        limits={"min_samples": 2},
    )
    body = ""

    def reply(request):
        if request.url.host == "exporter.invalid":
            assert request.url.path == "/metrics"
            return httpx.Response(200, text=body)
        assert request.url.host == "inference.invalid"
        return httpx.Response(404)

    http_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: http_client(
        **kw, transport=httpx.MockTransport(reply)))

    async def scenario():
        nonlocal body
        loaded = []
        for name, body in {
            "baseline": _node_body(ram=(32 * GIB, 12 * GIB), swap=(4 * GIB, GIB)),
            "current": _node_body(ram=(32 * GIB, 14 * GIB), swap=(4 * GIB, 2 * GIB)),
            "unsupported": "node_load1 0.5\n",
        }.items():
            sent.clear()
            report = await runner.run_suite(settings)
            assert selected_specs(sent) == [
                ("initial", "short.code.v2", 2, 80, "check", "access"),
                ("warm", "short.code.v2", 7, 80, "check", "serving"),
                ("warm", "short.copy.v2", 7, 80, "check", "serving"),
                *[("generation", "generation.copy.v1", 300, settings.max_output_tokens, "run", None)] * 3,
            ]
            assert [spec.options for _, spec in sent] == [{"temperature": 0}] * 3 + [{}] * 3
            saved = load_report(write_report(report, tmp_path / name))
            _assert_shared_evidence(saved, "one")
            loaded.append(saved)
        return loaded

    baseline, current, unsupported = run_virtual(monkeypatch, scenario(), exporter=True)
    compared = [compare_baseline(report, baseline) for report in (current, unsupported)]
    assert [report.overall for report in compared] == ["pass", "pass"]
    measured, unavailable = [report.baseline["targets"][0] for report in compared]
    for key in ("status", "summary", "reasons", "comparability"):
        assert measured[key] == unavailable[key]
    assert {metric: row["difference_bytes"] for metric, row in measured["host_memory"]["metrics"].items()} == {
        "ram": -2 * GIB, "swap": -GIB,
    }
    for row in unavailable["host_memory"]["metrics"].values():
        assert row["difference_bytes"] is None
        assert "Not measured in the current run" in row["reason"]


@pytest.mark.realtime(reason="real HTTP loopback exercises the built-in sent observer")
async def test_six_shared_requests_reach_the_wire_once(monkeypatch, controlled_host_readings):
    monkeypatch.setattr(LLMClient, "token_evidence_probe", lambda client: None)
    with FakeEndpoint(first_token_delay=.01, chunk_delay=.006) as endpoint:
        settings = configured(
            targets=[{"name": "one", "url": endpoint.url, "model": "m"}],
            limits={"min_samples": 2},
            test_options=OPTIONS | {"first_output": {"limits": {"first_output_ms": 1000}}},
        )
        report = await runner.run_suite(settings)
    _assert_shared_evidence(report, "one")
    assert len(endpoint.requests) == 6
    assert _host(report, "one")["ram"]["samples"] == 6


def test_all_local_preparation_failures_have_no_host_window(monkeypatch, controlled_host_readings):
    def fail_preparation(*args, **kwargs):
        raise ValueError("injected request preparation failure")

    monkeypatch.setattr(HTTPClientPool, "build_request", fail_preparation)
    monkeypatch.setattr(LLMClient, "token_evidence_probe", lambda client: None)

    async def scenario():
        with SimEndpoint() as endpoint:
            report = await runner.run_suite(config(checks=["access"], targets=[
                {"name": "one", "url": endpoint.url, "model": "m"}]))
            assert not endpoint.requests
            return report

    report = run_virtual(monkeypatch, scenario())
    failure, = report.requests
    assert failure.outcome == "not_dispatched"
    assert report.overall != "pass"
    assert report.observations["request_counts"]["sent"] == 0
    assert _host(report, "one")["reason"] == "No requests were sent for this target."


@pytest.mark.parametrize("waiting_stop", [False, True], ids=["dispatch_failure", "waiting_cancellation"])
def test_unsent_dispatched_attempt_does_not_extend_host_coverage(
    monkeypatch, controlled_host_readings, waiting_stop,
):
    # This client still observes transport sends but the engine dispatches before
    # transport admission when the alternate client lacks rate-limit control.
    class ObservingClient(LLMClient):
        _supports_rate_limit_control = False

        def token_evidence_probe(self):
            return None

    monkeypatch.setattr(runner, "LLMClient", ObservingClient)
    original = HTTPClientPool.send
    stop = None
    attempts = 0

    async def send(pool, request, **kwargs):
        nonlocal attempts
        attempts += 1
        if stop is not None and attempts == 3:
            if waiting_stop:
                stop.set()
                await asyncio.Future()
            raise httpx.PoolTimeout("injected failure before transport admission")
        return await original(pool, request, **kwargs)

    monkeypatch.setattr(HTTPClientPool, "send", send)

    async def scenario():
        nonlocal attempts, stop
        with SimEndpoint(first_token_delay=.01) as endpoint:
            settings = config(concurrency=1, targets=[{"name": "one", "url": endpoint.url, "model": "m"}])
            baseline = await runner.run_suite(settings)
            attempts = 0
            stop = asyncio.Event()
            controlled_host_readings[0] = 18 * GIB
            current = await runner.run_suite(settings, stop_event=stop)
            assert len(endpoint.requests) == 5
            return baseline, current

    baseline, current = run_virtual(monkeypatch, scenario())
    assert attempts == 3
    assert current.observations["request_counts"]["sent"] == 2
    assert [record.sent for record in current.requests] == [True, True, False]
    assert current.requests[-1].dispatch_ms is not None
    if waiting_stop:
        assert current.observations["stop_cause"]["kind"] == "user"
    host = _host(current, "one")
    assert host["ram"]["samples"] == 2
    window = host["window"]
    assert window["requests"] == 2
    assert window["cut_requests"] == 0
    assert window["workload"] == {"initial": 1, "warm": 1}
    comparison = compare_baseline(current, baseline).baseline["targets"][0]["host_memory"]["metrics"]["ram"]
    assert comparison["difference_bytes"] is None
    assert comparison["reason"] == (
        "The runs covered different portions of this target's workload (baseline 3 requests, current 2)."
    )


@pytest.mark.parametrize("returns_partial_record", [False, True])
def test_external_cancellation_after_final_send_withholds_peak_difference(
    monkeypatch, controlled_host_readings, returns_partial_record,
):
    last_request_started = None

    class BlockingClient(FakeClient):
        scenarios = []
        closed = []

        async def execute(self, spec, **kwargs):
            if last_request_started is not None and spec.scenario == "warm":
                last_request_started.set()
                if not returns_partial_record:
                    await asyncio.Future()
            return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", BlockingClient)

    async def scenario():
        nonlocal last_request_started
        settings = config(samples=1, concurrency=1)
        baseline = await runner.run_suite(settings)
        controlled_host_readings[0] = 18 * GIB
        last_request_started = asyncio.Event()
        task = asyncio.create_task(runner.run_suite(settings))
        await asyncio.wait_for(last_request_started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await asyncio.wait_for(task, 2)
        return baseline, cancelled.value.giraffe_report

    baseline, current = run_virtual(monkeypatch, scenario())
    assert current.observations["stop_cause"]["kind"] == "cancelled"
    request = current.requests[-1]
    assert request.sent and request.status == "cancelled"
    assert not request.intentional
    baseline_window, current_window = [_host(report, "service")["window"] for report in (baseline, current)]
    assert baseline_window["requests"] == current_window["requests"] == 2
    assert baseline_window["workload"] == current_window["workload"] == {"initial": 1, "warm": 1}
    assert current_window["cut_requests"] == 1
    comparison = compare_baseline(current, baseline).baseline["targets"][0]["host_memory"]["metrics"]["ram"]
    assert comparison["current"] is not None
    assert comparison["difference_bytes"] is None
    assert comparison["reason"] == "The current run stopped while this target's requests were in flight."


@pytest.mark.parametrize(("path", "peer_path", "overlap", "withhold"), [
    (":8000", ":8000", True, True),
    ("", ":80", True, True),
    ("", ":8000", True, False),
    (":8000", ":8000/other", True, False),
    (":8000", ":8000", False, False),
], ids=["same_route", "default_port", "different_port", "different_path", "serial"])
def test_unmeasured_peer_can_contaminate_a_shared_inference_route(monkeypatch, path, peer_path, overlap, withhold):
    class RecordingClient(FakeClient):
        delay = .3
        scenarios = []
        closed = []

    monkeypatch.setattr(runner, "LLMClient", RecordingClient)
    root = "http://10.0.0.7"
    settings = config(targets=[
        {"name": "a", "url": root + path, "model": "m", "host_metrics_url": "http://exporter.invalid:9100/metrics"},
        {"name": "b", "url": root + peer_path, "model": "m"},
    ], metrics_interval_seconds=.1)

    async def scenario():
        _exporter(monkeypatch, settings, used=20)
        baseline = await runner.run_suite(settings)
        _exporter(monkeypatch, settings, used=18)
        current = await runner.run_suite(settings.model_copy(update={"overlap_models": overlap}))
        return baseline, current

    baseline, current = run_virtual(monkeypatch, scenario(), exporter=True)
    first = {record.target: record for record in current.requests if record.scenario == "initial"}
    if not overlap:
        assert first["a"].completed_ms <= first["b"].dispatch_ms
    else:
        assert first["b"].dispatch_ms < first["a"].completed_ms
    assert "overlapping_targets" not in _host(baseline, "a")["window"]
    assert _host(current, "b")["state"] == "not_measured"
    comparison = next(row for row in compare_baseline(current, baseline).baseline["targets"] if row["target"] == "a")
    ram = comparison["host_memory"]["metrics"]["ram"]
    assert ram["current"]["peak_used_bytes"] == 18 * GIB
    if withhold:
        assert ram["difference_bytes"] is None
        assert _host(current, "a")["window"]["overlapping_targets"] is True
        assert ram["reason"] == "Other targets ran during this target's requests in the current run"
    else:
        assert "overlapping_targets" not in _host(current, "a")["window"]
        assert ram["difference_bytes"] == -2 * GIB


@pytest.mark.parametrize(("quota", "sent", "exhausted", "difference"), [
    (7, 4, False, -2 * GIB),
    (6, 3, True, None),
], ids=["window_elapsed", "refill_refused"])
def test_sustained_coverage_distinguishes_elapsed_window_and_allowed_refills(
    monkeypatch, controlled_host_readings, quota, sent, exhausted, difference,
):
    class TimedClient(FakeClient):
        delay = .12
        scenarios = []
        closed = []

    monkeypatch.setattr(runner, "LLMClient", TimedClient)
    settings = config(checks=["recovery"], samples=1, concurrency=1, sustained_seconds=.4, max_requests=8)

    async def scenario():
        baseline = await runner.run_suite(settings)
        controlled_host_readings[0] = 18 * GIB
        current = await runner.run_suite(settings.model_copy(update={"max_requests": quota}))
        return baseline, current

    baseline, current = run_virtual(monkeypatch, scenario())
    for report, allowance, count in ((baseline, 5, 4), (current, sent, sent)):
        assert report.observations["request_counts"]["sent"] == 3 + count
        observation = report.observations["targets"]["service"]
        sustained = next(row for row in observation["conditions"] if row["condition"]["id"] == "sustained")
        assert (sustained["planned"], sustained["sent"]) == (allowance, count)
        assert sum(request.scenario == "sustained" and request.sent for request in report.requests) == count
    observation = current.observations["targets"]["service"]
    assert observation["sustained_budget"]["allowance_exhausted"] is exhausted
    assert _host(current, "service")["window"]["workload"]["sustained"] == {
        "duration_seconds": .4, "requests": sent if exhausted else None,
    }
    ram = compare_baseline(current, baseline).baseline["targets"][0]["host_memory"]["metrics"]["ram"]
    assert ram["difference_bytes"] == difference, ram["reason"]
    if exhausted:
        assert ram["reason"] == "The runs covered different portions of this target's workload (baseline 7 requests, current 6)."
