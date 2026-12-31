"""Concurrent discovery can reach an overload response on a healthy serial route."""

import asyncio

import pytest

from giraffe import runner, states
from tests.reasons import assert_reasons
from tests.test_knee_workload import configured
from tests.test_runner import FakeClient, check
from tests.virtual_clock import run_virtual


def run_rejecting(monkeypatch, status, *, serial=False, stop_after_errors=20):
    class LimitedClient(FakeClient):
        active = peak = 0
        closed = []
        scenarios = []

        async def execute(self, spec, **kwargs):
            reject = spec.scenario == "knee" if serial else type(self).active > 0
            record = await super().execute(spec, **kwargs)
            if reject:
                record.status, record.valid, record.http_status = "failed", False, status
                if status is None:
                    record.exception_class = "ConnectError"
                if status == 429:
                    record.retry_after_seconds = 2
            return record

    monkeypatch.setattr(runner, "LLMClient", LimitedClient)
    config = configured(checks=["access", "serving", "first_output", "knee"], samples=5,
                        stop_after_errors=stop_after_errors)
    return run_virtual(monkeypatch, runner.run_suite(config))


@pytest.mark.parametrize(("status", "threshold"), [(429, 1), (503, 20), (503, 1)])
def test_concurrent_overload_stays_in_knee_and_keeps_engine_controls(monkeypatch, status, threshold):
    report = run_rejecting(monkeypatch, status, stop_after_errors=threshold)
    ordinary = [r for r in report.requests if r.scenario != "knee"]
    discovery = [r for r in report.requests if r.scenario == "knee"]
    rejected = [r for r in discovery if r.http_status == status]
    assert rejected and all(r.overlap == r.workload["concurrency"] == 2 for r in rejected)
    assert all(r.check_ids == ["knee"] for r in discovery)
    for name in ("access", "serving", "first_output"):
        result = check(report, name)
        expected = [r.id for r in ordinary if name != "first_output" or r.scenario == "warm"]
        assert result.status == "pass" and result.evidence_ids == expected
    assert check(report, "serving").metrics["evaluated"] == len(ordinary) == 6
    knee = check(report, "knee")
    assert knee.status == report.overall == "inconclusive" and knee.metrics["knee"] is None
    assert set(knee.evidence_ids) == {r.id for r in discovery}
    assert knee.metrics["points"][-1]["errors"] == len(rejected)
    if status == 503 and threshold == 1:
        assert report.abort_reason == states.STOP_ERROR_THRESHOLD
        assert_reasons(knee, "error_threshold_reached", sentence="Run stopped after the configured number of request errors")
    else:
        assert report.abort_reason is None
        assert_reasons(knee, "knee_not_established", sentence="No knee established.")
    if status == 429:
        first = rejected[0].completed_ms
        assert min(r.dispatch_ms for r in discovery if r.dispatch_ms > first) >= first + 2000


@pytest.mark.parametrize(("status", "serial"), [
    (429, True), (503, True), (500, False), (401, False),
    (200, False),  # Protocol failure despite a successful HTTP status.
    (None, False),  # Connection failure.
])
def test_serial_rejections_and_other_concurrent_failures_still_reach_serving(monkeypatch, status, serial):
    report = run_rejecting(monkeypatch, status, serial=serial)
    rejected = {r.id for r in report.requests if r.scenario == "knee" and r.status == "failed"}
    serving = check(report, "serving")
    assert rejected and rejected <= set(serving.evidence_ids)
    assert serving.status == ("inconclusive" if status == 429 else "fail")
    if status in {401, None}:
        assert check(report, "access").status == "fail"


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize(("limit", "reject_at", "level"), [(19, 18, 1), (19, 19, 2), (None, 21, 2)])
def test_serial_discovery_rejection_reaches_serving(monkeypatch, status, limit, reject_at, level):
    # Six ordinary requests and two windows of six at level one precede level two.
    class LimitedClient(FakeClient):
        _supports_rate_limit_control = True
        offered = 0
        closed = []
        scenarios = []

        async def execute(self, spec, *, _before_send, _wait_to_send, _on_http_status, **kwargs):
            self.offered += 1
            reject = self.offered == reject_at
            if reject and limit is None:
                # After an overlapping pair, delay admission until the other worker drains.
                await asyncio.sleep(.1)
            await _wait_to_send()
            _before_send()
            record = await super().execute(spec, **kwargs)
            if reject:
                record.status, record.valid, record.http_status = "failed", False, status
            _on_http_status(record.http_status, None)
            return record

    monkeypatch.setattr(runner, "LLMClient", LimitedClient)
    config = configured(checks=["serving", "knee"], samples=5, limits={"min_samples": 5}, max_requests=limit)
    report = run_virtual(monkeypatch, runner.run_suite(config))
    rejected, = (r for r in report.requests if r.http_status == status)
    assert rejected.workload["concurrency"] == level and rejected.overlap == 1
    serving, knee = check(report, "serving"), check(report, "knee")
    assert knee.status == "inconclusive" and knee.metrics["knee"] is None
    assert rejected.id in knee.evidence_ids
    assert knee.metrics["points"][-1]["peak_concurrency"] == (2 if limit is None else 1)
    assert rejected.id in serving.evidence_ids
    assert serving.status == report.overall == ("inconclusive" if status == 429 else "fail")
