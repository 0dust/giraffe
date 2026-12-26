"""Load checks need active-stream and matched-control evidence, not timing proxies."""

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone

import pytest

from giraffe import runner
from giraffe.models import Limits, RequestRecord
from tests.test_runner import check, config
from tests.clock_helpers import seam_time
from tests.test_concurrent_load import run_load_virtual


pytestmark = pytest.mark.usefixtures("local_tokenizer")


class LoadClient:
    """An in-process streaming endpoint with independently controlled answer/close times."""

    def __init__(self, target, configuration, *, max_connections=None):
        self.target = target

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def execute(self, spec, *, first_output_event=None):
        cls = type(self)
        started = time.monotonic()
        index = sum(item[0].scenario == spec.scenario for item in cls.calls)
        item = [spec, started, None]
        cls.calls.append(item)
        delay = cls.delay(spec, index)
        await asyncio.sleep(.003)
        if first_output_event is not None:
            first_output_event.set()
        await asyncio.sleep(max(.001, delay-.003))
        item[2] = time.monotonic()
        elapsed = (item[2]-started)*1000
        first, last, reported_elapsed = cls.timing(spec, elapsed)
        output = json.dumps(spec.expected) if spec.scorer == "json" else str(spec.expected)
        return RequestRecord(
            id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
            scenario=spec.scenario, check_ids=spec.check_ids,
            started_at=datetime.now(timezone.utc).isoformat(), status="completed", valid=True,
            http_status=200, output=output, output_chars=len(output),
            input_chars=spec.input_chars, input_tokens=max(1, spec.input_chars//4),
            output_tokens=max(1, len(output.split())), elapsed_ms=reported_elapsed,
            first_output_ms=first, last_output_ms=last, answer_chunks=2, answer_reads=2, chunks=2,
            max_stream_gap_ms=max(.1, last-first), stream=spec.stream,
            stream_terminated=True, finish_reason="stop", requested_max_tokens=spec.max_tokens,
        )

    @staticmethod
    def delay(spec, index):
        return .02

    @staticmethod
    def timing(spec, elapsed):
        return 1, elapsed-1, elapsed


@pytest.fixture
def endpoint(monkeypatch):
    class Endpoint(LoadClient):
        calls = []
    monkeypatch.setattr(runner, "LLMClient", Endpoint)
    return Endpoint





@pytest.mark.parametrize("slow_metric", ["latency", "first_output"])
def test_recovery_ratio_compares_same_fixture_before_and_after_load(endpoint, monkeypatch, slow_metric):
    async def virtual_body():
        def timing(spec, elapsed):
            if spec.scenario == "recovery_baseline":
                return 2, 8, 10
            if spec.scenario == "recovery":
                return (8, 9, 10) if slow_metric == "first_output" else (2, 8, 40)
            return 1, elapsed-1, elapsed
        monkeypatch.setattr(endpoint, "timing", staticmethod(timing))
        report = await runner.run_suite(config(checks=["recovery"], sustained_seconds=.045,
            limits=Limits(recovery_max_ratio=2, min_samples=2)))
        before = [item[0] for item in endpoint.calls if item[0].scenario == "recovery_baseline"]
        after = [item[0] for item in endpoint.calls if item[0].scenario == "recovery"]
        assert len(before) == len(after) == 2
        assert len({spec.fixture_id for spec in before+after}) == 1
        assert all(before[0].messages == spec.messages for spec in before+after)
        result = check(report, "recovery")
        assert result.status == "fail"
        assert result.metrics[f"{slow_metric}_ratio"] == 4

    run_load_virtual(monkeypatch, virtual_body())


def test_recovery_without_timing_acceptance_limit_passes_correct_answers(monkeypatch, endpoint):
    async def virtual_body():
        # Amortize worker startup/refill delays so occupancy is not the inconclusive reason.
        report = await runner.run_suite(config(checks=["recovery"], sustained_seconds=.25, limits=Limits(first_output_ms=None, min_samples=2)))
        result = check(report, "recovery")
        assert result.metrics["sustained"]["completed"] > 0
        assert result.metrics["recovery"]["correct"] == 2
        assert result.status == "pass"
        assert "no ratio limit configured" in result.summary
        assert result.metrics["latency_ratio"] is not None

    run_load_virtual(monkeypatch, virtual_body())


def test_recovery_refills_workers_while_slow_peer_is_still_running(endpoint, monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        monkeypatch.setattr("tests.test_load_reliability.time", seam_time())
        def delay(spec, index):
            return .07 if spec.scenario == "sustained" and index == 0 else .008
        monkeypatch.setattr(endpoint, "delay", staticmethod(delay))
        report = await runner.run_suite(config(checks=["recovery"], concurrency=3,
            sustained_seconds=.045, limits=Limits(recovery_max_ratio=10, min_samples=2)))
        sustained = [item for item in endpoint.calls if item[0].scenario == "sustained"]
        assert sustained
        assert len([item for item in sustained if item[1] < sustained[0][2]]) > 3
        specs = [item[0] for item in sustained]
        assert all(spec.scorer == "exact" and spec.expected is not None for spec in specs)
        assert any(spec.input_chars >= 4096 for spec in specs)
        assert any(len(spec.expected.split()) >= 32 for spec in specs)
        assert len({spec.fixture_id for spec in specs}) >= 2
        assert all(record.score is True for record in report.requests)

    run_virtual(monkeypatch, scenario())


def test_recovery_reserves_later_fixed_checks_and_caps_remaining_budget_share(endpoint, monkeypatch):
    async def virtual_body():
        monkeypatch.setattr(endpoint, "delay", staticmethod(lambda spec, index: .004))
        report = await runner.run_suite(config(checks=["recovery", "consistency"], max_requests=26,
            sustained_seconds=.1, consistency={"shapes": ["short"], "levels": [1, 2], "repetitions": 2, "prompts_per_shape": 2},
            limits=Limits(recovery_max_ratio=10, min_samples=2)))
        sustained = [record for record in report.requests if record.scenario == "sustained"]
        budget = check(report, "recovery").metrics["sustained_budget"]
        assert len(sustained) <= (26-2)//2
        assert len(sustained) <= budget["allowance"]
        assert budget["reserved_later"] > 2
        assert check(report, "consistency").metrics["attempted"] > 0
        assert len([record for record in report.requests if record.scenario == "recovery"]) == 2
        assert report.abort_reason is None

    run_load_virtual(monkeypatch, virtual_body())


def test_recovery_tiny_load_allowance_cannot_claim_configured_concurrency(endpoint, monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        monkeypatch.setattr("tests.test_load_reliability.time", seam_time())
        monkeypatch.setattr(endpoint, "delay", staticmethod(
            lambda spec, index: .06 if spec.scenario == "sustained" else .004))
        report = await runner.run_suite(config(checks=["recovery"], concurrency=3, max_requests=5,
            sustained_seconds=.045, limits=Limits(recovery_max_ratio=10, min_samples=2)))
        result = check(report, "recovery")
        assert result.metrics["sustained"]["attempted"] == 1
        assert result.status == "inconclusive"
        assert not report.observations["targets"]["service"]["sustained_complete"]

    run_virtual(monkeypatch, scenario())




def test_recovery_consumed_allowance_can_qualify_before_duration(monkeypatch, endpoint):
    async def virtual_body():
        report = await runner.run_suite(config(checks=['recovery'], max_requests=40,
            sustained_seconds=10, limits=Limits(recovery_max_ratio=10, min_samples=2)))
        result = check(report, 'recovery')
        assert result.status == 'pass'
        assert result.metrics['sustained_budget']['allowance'] == 35
        assert result.metrics['sustained']['attempted'] == 35
        assert len([r for r in report.requests if r.scenario == 'recovery_prime']) == 1
        assert result.metrics['sustained_completion']['reason'] == 'allowance consumed with sustained concurrency'
        assert result.metrics['sustained_completion']['time_weighted_in_flight'] >= 1.8

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize('failure,status', [('timeout', 'fail'), ('failed', 'fail')])
def test_recovery_sustained_timeouts_and_errors_fail(endpoint, monkeypatch, failure, status):
    async def virtual_body():
        original = endpoint.execute
        async def fail_load(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario == 'sustained':
                result.status, result.valid = failure, False
                result.http_status = None if failure == 'timeout' else 503
            return result
        monkeypatch.setattr(endpoint, 'execute', fail_load)
        report = await runner.run_suite(config(checks=['recovery'], max_requests=40,
            sustained_seconds=10, stop_after_errors=100, limits=Limits(recovery_max_ratio=10, min_samples=2)))
        result = check(report, 'recovery')
        assert result.status == status
        assert result.metrics['sustained']['error_rate'] == 1
        assert result.metrics['sustained_error_rate'] == 1
        assert result.metrics['recovery']['error_rate'] == 0
        assert result.metrics['sustained_non_timeout_error_rate'] == (0 if failure == 'timeout' else 1)

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize('check_id,scenario,expected', [
    ('recovery', 'recovery_baseline', 'inconclusive'),
    ('recovery', 'recovery', 'inconclusive'),
    ('recovery', 'sustained', 'pass'),
])
def test_matched_ratio_qualifies_client_delay_in_both_controls_and_probes(
    endpoint, monkeypatch, check_id, scenario, expected,
):
    async def virtual_body():
        original = runner._checks

        def delayed(run, target):
            record = next(row for row in run.records if row.scenario == scenario)
            run.timing_health.windows[:] = [{
                'start_ms': record.dispatch_ms, 'end_ms': record.completed_ms, 'lag_ms': 500,
            }]
            return original(run, target)

        monkeypatch.setattr(runner, '_checks', delayed)
        limits = Limits(min_samples=2, recovery_max_ratio=100)
        report = await runner.run_suite(config(checks=[check_id], sustained_seconds=.25, limits=limits))
        outcome = check(report, check_id)
        assert outcome.status == expected
        assert outcome.metrics['timing_quality']['status'] == (
            'qualified' if expected == 'pass' else 'client_delayed')

    run_load_virtual(monkeypatch, virtual_body())


# Fake inference clients in this module use the matching local tokenizer.


def test_runner_built_failure_records_leave_client_preparation_unrecorded(endpoint, monkeypatch):
    from giraffe.performance import build_performance
    from tests.virtual_clock import run_virtual

    original = endpoint.execute
    async def flaky(self, spec, **kwargs):
        if spec.scenario == 'sustained' and sum(item[0].scenario == 'sustained' for item in endpoint.calls) % 3 == 0:
            endpoint.calls.append([spec, time.monotonic(), None])
            raise OSError('connection reset')
        result = await original(self, spec, **kwargs)
        result.client_preparation_ms = .5
        return result

    async def scenario():
        monkeypatch.setattr("tests.test_load_reliability.time", seam_time())
        monkeypatch.setattr(endpoint, 'execute', flaky)
        report = await runner.run_suite(config(checks=['recovery'], max_requests=40,
            sustained_seconds=10, stop_after_errors=100, limits=Limits(recovery_max_ratio=10, min_samples=2)))
        failed = [r for r in report.requests if r.error and r.error.startswith('client failure')]
        measured = [r for r in report.requests if r.client_preparation_ms is not None]
        # Runner-built failure records were never timed by the client: unrecorded, not 0 ms.
        assert failed and all(r.client_preparation_ms is None for r in failed)
        assert {(r.error_code, r.exception_class) for r in failed} == {("client_failure", "OSError")}
        assert measured and all(r.client_preparation_ms == .5 for r in measured)
        window = 'full:sustained'
        sustained = [r for r in report.requests if r.scenario == 'sustained']
        summary = build_performance(report, window=window)['targets'][0]['summaries'][window]
        assert summary['window']['request_count'] == len(sustained)
        prepared = summary['metrics']['client_preparation']
        assert prepared['sample_count'] == sum(r.client_preparation_ms is not None for r in sustained) < len(sustained)

    run_virtual(monkeypatch, scenario())
