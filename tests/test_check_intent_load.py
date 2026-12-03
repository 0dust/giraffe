"""Capacity, arrivals and recovery verdicts must follow the evidence they claim."""

import asyncio
import time
import uuid
from datetime import datetime, timezone

import pytest

from giraffe import runner, traffic, load_test
from giraffe.models import Limits, RequestRecord, TrafficConfig
from giraffe.runner import run_suite
from tests.test_arrival_end_to_end import assert_http_arrival_accounting, capacity, traffic_records
from tests.test_concurrent_load import Client as TokenClient, configuration as load_configuration, short_windows
from tests.fake_endpoint import FakeEndpoint
from tests.test_load_reliability import LoadClient
from tests.test_runner import check, config
from tests.clock_helpers import seam_time
from tests.virtual_clock import run_virtual
from tests.test_concurrent_load import run_load_virtual


async def load_run(*, client=None, duration=.5, rates=(20,), pattern="constant", criteria=None, **values):
    cfg = load_configuration(load={"patterns":{"concurrent":{"enabled":False},"constant":{"enabled":pattern == "constant"},"poisson":{"enabled":pattern == "poisson","seed":35},"rates":list(rates)}, "pass_criteria":criteria or {}}, **values)
    short_windows(cfg,duration)
    run = runner._Run(cfg,None,None)
    await load_test.execute(run,cfg.targets[0],client or TokenClient())
    return run,load_test.result(run,cfg.targets[0])


pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.fixture
def endpoint(monkeypatch):
    class Endpoint(LoadClient):
        calls = []
    monkeypatch.setattr(runner, "LLMClient", Endpoint)
    return Endpoint


# capacity

@pytest.mark.parametrize("seed", [1, 35])
def test_poisson_stage_offers_exactly_its_labelled_rate(seed):
    settings = TrafficConfig(rates=[10, 20], duration_seconds=.5, arrival="poisson", seed=seed)
    for index, rate in enumerate(settings.rates):
        schedule, overflow = traffic.arrival_schedule(settings, rate, index)
        assert not overflow and len(schedule) == round(rate * settings.duration_seconds)
        offsets = [offset for offset, _ in schedule]
        assert offsets == sorted(offsets) and all(0 <= offset < settings.duration_seconds for offset in offsets)
        assert traffic.arrival_schedule(settings, rate, index) == (schedule, overflow)
    default = TrafficConfig(arrival="poisson", seed=1)
    assert [len(traffic.arrival_schedule(default, rate, index)[0]) / default.duration_seconds
            for index, rate in enumerate(default.rates)] == default.rates


@pytest.mark.parametrize("rate", [.2, 4.4, 5.2])
def test_poisson_arrival_count_rounds_fractional_expected_counts(rate):
    settings = TrafficConfig(rates=[rate], duration_seconds=.5, arrival="poisson")
    schedule, overflow = traffic.arrival_schedule(settings, rate)
    assert len(schedule) == round(rate * settings.duration_seconds) and not overflow


def test_poisson_schedule_respects_finite_bound(monkeypatch):
    monkeypatch.setattr(traffic, "MAX_PLANNED_ARRIVALS", 3)
    schedule, overflow = traffic.arrival_schedule(TrafficConfig(arrival="poisson"), 10)
    assert len(schedule) == 3 and overflow


class QueueClient(LoadClient):
    """Single-server FIFO: .08 s service sustains 12.5 requests/second."""
    calls = []
    lock = None

    async def execute(self, spec, *, first_output_event=None):
        cls = type(self)
        cls.lock = cls.lock or asyncio.Semaphore(1)
        started = time.monotonic()
        async with cls.lock:
            await asyncio.sleep(.08 if spec.scenario.startswith("traffic_stage_") else .005)
        elapsed = (time.monotonic() - started) * 1000
        output = str(spec.expected)
        return RequestRecord(
            id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
            scenario=spec.scenario, check_ids=spec.check_ids,
            started_at=datetime.now(timezone.utc).isoformat(), status="completed", valid=True,
            http_status=200, output=output, output_chars=len(output), input_chars=spec.input_chars,
            output_tokens=max(1, len(output.split())), elapsed_ms=elapsed,
            first_output_ms=elapsed - 1, last_output_ms=elapsed - .5, answer_chunks=2, chunks=2,
            max_stream_gap_ms=.5, stream=spec.stream, stream_terminated=True, finish_reason="stop",
            requested_max_tokens=spec.max_tokens)


@pytest.mark.parametrize("arrival,seed", [("steady", 42), ("poisson", 35)])
def test_short_stage_above_service_rate_is_not_accepted_while_queue_grows(monkeypatch,arrival,seed):
    async def virtual_body():
        class FIFO(TokenClient):
            def __init__(self):
                super().__init__()
                self.service=asyncio.Lock()
            async def execute(self,spec,**kw):
                if spec.scenario.startswith('load_calibration_'):
                    return await super().execute(spec,**kw)
                start=time.monotonic()
                async with self.service:
                    await asyncio.sleep(.08)
                r=await super().execute(spec,**kw)
                r.elapsed_ms=(time.monotonic()-start)*1000
                r.first_output_ms=r.elapsed_ms-1
                r._timing_started_monotonic=start
                return r
        _,result=await load_run(client=FIFO(),rates=(10,14),pattern='constant' if arrival == 'steady' else 'poisson',concurrency=16,criteria={'max_completion_ms':100})
        high=result.metrics['points'][1]
        assert high['rate'] == 14 and high['status'] == 'fail'
        assert high['groups'][0]['completion_p95_ms'] > 100
        assert not any(v['value'] == 14 for v in result.metrics['highest_accepted'])

    run_load_virtual(monkeypatch, virtual_body())


def test_steady_stage_below_service_rate_still_passes(monkeypatch):
    monkeypatch.setattr("tests.test_concurrent_load.time", seam_time())
    class Service(TokenClient):
        async def execute(self,spec,**kw):
            if not spec.scenario.startswith('load_calibration_'):
                await asyncio.sleep(.08)
            return await super().execute(spec,**kw)
    _,result=run_virtual(monkeypatch, load_run(client=Service(),rates=(5,10),concurrency=16,criteria={'max_completion_ms':400}))
    assert result.status == 'pass'
    assert result.metrics['highest_accepted'][0]['value'] == 10
    assert [p['dispatched'] for p in result.metrics['points']] == [3,5]


# arrivals

def test_three_cancelled_arrivals_leave_eight_request_schedule_unqualified(endpoint,monkeypatch):
    async def virtual_body():
        class Cancelled(TokenClient):
            def __init__(self):
                super().__init__()
                self.count=0
            async def execute(self,spec,**kw):
                r=await super().execute(spec,**kw)
                if not spec.scenario.startswith('load_calibration_'):
                    self.count+=1
                    if self.count>5:
                        r.status,r.valid='cancelled',False
                return r
        _,result=await load_run(client=Cancelled(),duration=.4,rates=(20,),concurrency=8)
        p=result.metrics['points'][0]
        assert p['scheduled'] == p['dispatched'] == 8
        assert p['cancelled'] == 3 and p['groups'][0]['error_percent'] == 0
        assert p['status'] == result.status == 'inconclusive'

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize("limits,status", [
    (Limits(min_samples=2), "inconclusive"),
    (Limits(latency_ms=5000, min_samples=2), "pass"),
    (Limits(first_output_ms=5000, min_samples=2), "pass"),
    (Limits(stream_gap_ms=5000, min_samples=2), "pass"),
    (Limits(min_output_tokens_per_second=.01, min_samples=2), "inconclusive"),
    (Limits(latency_ms=1, min_samples=2), "fail"),
])
def test_arrivals_need_timing_limit_and_preserve_real_failures(endpoint,monkeypatch,limits,status):
    monkeypatch.setattr("tests.test_concurrent_load.time", seam_time())
    criteria={'max_completion_ms':limits.latency_ms,'max_first_answer_ms':limits.first_output_ms,'max_stream_pause_ms':limits.stream_gap_ms,'min_generation_tokens_per_second':limits.min_output_tokens_per_second}
    _,result=run_virtual(monkeypatch, load_run(duration=.2,rates=(20,),criteria=criteria,concurrency=4))
    g=result.metrics['points'][0]['groups'][0]
    # A pause limit alone measures streaming but cannot qualify accepted capacity.
    if limits.stream_gap_ms and not limits.latency_ms and not limits.first_output_ms:
        status='inconclusive'
    assert result.status == status
    if limits.min_output_tokens_per_second is not None:
        assert 'generation_tokens_per_second' in g['missing_timing']
    elif status == 'inconclusive':
        assert g['reason_code'] == 'measure_only'

def test_arrivals_cancelled_at_run_deadline_are_not_a_pass(monkeypatch):
    from tests.sim_endpoint import SimEndpoint

    async def scenario():
        with SimEndpoint(first_token_delay=.4) as server:
            c=load_configuration(targets=[{'name':'local','url':server.url,'model':'test'}],concurrency=16,max_duration_seconds=1,load={'patterns':{'concurrent':{'enabled':False},'constant':{'enabled':True},'rates':[8]},'schedule':{'duration_seconds':1,'finish_seconds':1},'pass_criteria':{'max_completion_ms':5000}})
            return await run_suite(c)

    report=run_virtual(monkeypatch, scenario())
    result=next(v for v in report.checks if v.id == 'load')
    p=result.metrics['points'][0]
    assert any(r.status == 'cancelled' for r in report.requests if (r.load_point or {}).get('point_id') == p['id'])
    assert p['cancelled']>0 and p['status'] == result.status == 'inconclusive'


async def test_arrivals_without_timing_limit_are_inconclusive_and_pass_with_one(monkeypatch):
    # A shared-runner stall over 100 ms would drop the backlog; this test is about timing limits.
    monkeypatch.setattr(load_test, "SCHEDULER_LAG_MS", 2000)
    late_attempts = []
    for _ in range(2):
        with FakeEndpoint(first_token_delay=.05) as server:
            cfg = load_configuration(
                targets=[{"name": "local", "url": server.url, "model": "test"}], concurrency=16,
                load={"patterns": {"concurrent": {"enabled": False}, "constant": {"enabled": True}, "rates": [20]},
                      "pass_criteria": {"max_completion_ms": None, "max_first_answer_ms": None}},
            )
            short_windows(cfg, .2)
            unlimited = await run_suite(cfg)
            unlimited_payloads = list(server.requests)
            cfg.load_test.pass_criteria.max_completion_ms = 5000
            limited = await run_suite(cfg)
            limited_payloads = server.requests[len(unlimited_payloads):]

        late = []
        for label, report, payloads in (("unlimited", unlimited, unlimited_payloads),
                                        ("limited", limited, limited_payloads)):
            assert_http_arrival_accounting(report, payloads, [4], other_requests=1, tolerance_ms=2000)
            assert all(record.valid and record.score is True for record in traffic_records(report))
            point, = capacity(report).metrics["points"]
            if point["late_arrivals"]:
                lag_ms = max(offer["scheduler_lag_ms"] for offer in point["offers"])
                late.append((label, point["late_arrivals"], round(lag_ms, 1)))
        if not late:
            break
        # The timing limit comparison requires full delivery in both runs.
        late_attempts.append(late)
    else:
        pytest.fail(f"Both HTTP comparisons had client scheduler drops (run, drops, max lag ms): {late_attempts}")

    measured, accepted = capacity(unlimited), capacity(limited)
    assert measured.status == "inconclusive" and measured.metrics["highest_accepted"] == []
    assert measured.metrics["points"][0]["groups"][0]["reason_code"] == "measure_only"
    assert accepted.status == "pass"
    assert [entry["value"] for entry in accepted.metrics["highest_accepted"]] == [20]


# recovery

def _recovery_verdict(*, baseline=("completed", "completed"), probes=("completed", "completed"),
                      sustained=("completed", "completed"), limits=None):
    settings = config(checks=["recovery"], limits=limits or Limits(latency_ms=5000, min_samples=2))
    run = runner._Run(settings, None, None)
    target = settings.targets[0]
    run.observations[target.name]["sustained_complete"] = True
    for scenario, statuses in (("recovery_baseline", baseline), ("recovery", probes), ("sustained", sustained)):
        for status in statuses:
            completed = status == "completed"
            run.records.append(RequestRecord(
                id=str(len(run.records)), target=target.name, fixture_id="probe", scenario=scenario,
                check_ids=["recovery"], started_at="now", status=status, valid=completed,
                score=True if completed else None, elapsed_ms=20, first_output_ms=1,
                last_output_ms=19, answer_chunks=2, output_tokens=2, max_stream_gap_ms=1))
    return next(r for r in runner._checks(run, target) if r.id == "recovery")


def test_one_completed_probe_and_one_cancelled_probe_are_insufficient_without_unfinished_flag():
    result = _recovery_verdict(probes=("completed", "cancelled"))
    assert result.metrics["recovery"]["completed"] == 1
    assert result.status == "inconclusive"


def test_cancelled_sustained_records_are_not_errors_without_unfinished_flag():
    result = _recovery_verdict(sustained=("completed", "completed", "cancelled"))
    assert result.metrics["sustained_error_rate"] == 0
    assert result.status == "inconclusive"


def test_baseline_timeouts_leave_incomplete_evidence_even_with_absolute_limits():
    result = _recovery_verdict(baseline=("completed", "timeout"))
    assert result.metrics["baseline_non_timeout_error_rate"] == 0
    assert result.status == "inconclusive"


@pytest.mark.parametrize("failure", ["failed", "timeout"])
def test_real_sustained_failure_is_not_hidden_by_cancellation(failure):
    result = _recovery_verdict(sustained=("completed", failure, "cancelled"))
    assert result.metrics["sustained_error_rate"] == .5
    assert result.status == "fail"

def test_user_stop_during_sustained_traffic_is_inconclusive_not_fail(endpoint, monkeypatch):
    async def virtual_body():
        monkeypatch.setattr(endpoint, "delay", staticmethod(lambda spec, index: .3 if spec.scenario == "sustained" else .02))
        stop = asyncio.Event()

        async def stopper():
            while not any(call[0].scenario == "sustained" for call in endpoint.calls):
                await asyncio.sleep(.005)
            await asyncio.sleep(.05)
            stop.set()

        task = asyncio.create_task(stopper())
        report = await runner.run_suite(config(checks=["recovery"], sustained_seconds=5, max_duration_seconds=30,
            limits=Limits(recovery_max_ratio=10, min_samples=2)), stop_event=stop)
        await task
        result = check(report, "recovery")
        assert [r.status for r in report.requests if r.scenario == "sustained"].count("cancelled") > 0
        assert result.metrics["sustained_error_rate"] is None
        assert result.metrics["sustained_non_timeout_error_rate"] is None
        assert result.status == "inconclusive" and report.overall != "fail"

    run_load_virtual(monkeypatch, virtual_body())


def test_run_deadline_during_sustained_traffic_is_inconclusive_not_fail(endpoint, monkeypatch):
    async def virtual_body():
        monkeypatch.setattr(endpoint, "delay", staticmethod(lambda spec, index: 1.0 if spec.scenario == "sustained" else .02))
        report = await runner.run_suite(config(checks=["recovery"], sustained_seconds=.3, max_duration_seconds=.8,
            request_timeout_seconds=5, limits=Limits(recovery_max_ratio=10, min_samples=2)))
        result = check(report, "recovery")
        assert result.metrics["sustained_error_rate"] is None and result.status == "inconclusive"
        assert result.metrics["sustained_non_timeout_error_rate"] is None

    run_load_virtual(monkeypatch, virtual_body())


def test_probe_cancelled_at_deadline_does_not_count_as_a_sample(endpoint, monkeypatch):
    async def virtual_body():
        monkeypatch.setattr(endpoint, "delay", staticmethod(lambda spec, index: .5 if spec.scenario == "recovery" else .02))
        report = await runner.run_suite(config(checks=["recovery"], sustained_seconds=.15, max_duration_seconds=.95,
            request_timeout_seconds=5, limits=Limits(latency_ms=5000, recovery_max_ratio=100, min_samples=2)))
        probes = [r.status for r in report.requests if r.scenario == "recovery"]
        assert "cancelled" in probes and probes.count("completed") < 2
        assert check(report, "recovery").status == "inconclusive"

    run_load_virtual(monkeypatch, virtual_body())


def test_failing_light_load_baseline_fails_recovery(endpoint, monkeypatch):
    async def virtual_body():
        original = endpoint.execute

        async def fail_baseline(self, spec, **kw):
            result = await original(self, spec, **kw)
            if spec.scenario == "recovery_baseline":
                result.status, result.valid, result.http_status = "failed", False, 503
            return result

        monkeypatch.setattr(endpoint, "execute", fail_baseline)
        report = await runner.run_suite(config(checks=["recovery"], max_requests=40, sustained_seconds=10,
            limits=Limits(latency_ms=5000, min_samples=2)))
        result = check(report, "recovery")
        assert result.status == "fail" and result.metrics["baseline_non_timeout_error_rate"] == 1

    run_load_virtual(monkeypatch, virtual_body())


def test_ratio_from_single_surviving_baseline_is_not_a_pass(endpoint, monkeypatch):
    async def virtual_body():
        original = endpoint.execute
        seen = {"baseline": 0}

        async def mixed(self, spec, **kw):
            result = await original(self, spec, **kw)
            if spec.scenario == "recovery_baseline":
                seen["baseline"] += 1
                if seen["baseline"] > 1:
                    result.status, result.valid, result.http_status = "failed", False, 503
                else:
                    result.elapsed_ms, result.first_output_ms, result.last_output_ms = 900, 600, 899
            if spec.scenario == "recovery":
                result.elapsed_ms, result.first_output_ms, result.last_output_ms = 300, 200, 299
            return result

        monkeypatch.setattr(endpoint, "execute", mixed)
        report = await runner.run_suite(config(checks=["recovery"], samples=6, max_requests=60, sustained_seconds=10,
            stop_after_errors=100, limits=Limits(recovery_max_ratio=1.5, min_samples=2)))
        assert check(report, "recovery").status == "fail"

    run_load_virtual(monkeypatch, virtual_body())


def test_baseline_with_too_few_completions_is_inconclusive(endpoint, monkeypatch):
    async def virtual_body():
        monkeypatch.setattr(endpoint, "delay", staticmethod(
            lambda spec, index: 1.0 if spec.scenario == "recovery_baseline" and index == 0 else .02))
        report = await runner.run_suite(config(checks=["recovery"], request_timeout_seconds=.3, stop_after_errors=100,
            limits=Limits(latency_ms=5000, recovery_max_ratio=100, min_samples=2, max_error_rate=1)))
        result = check(report, "recovery")
        assert result.metrics["baseline"]["completed"] == 1 and result.metrics["baseline"]["timed_out"] == 1
        assert result.status == "inconclusive"

    run_load_virtual(monkeypatch, virtual_body())


async def test_baseline_is_primed_and_waits_after_cancellation(monkeypatch, endpoint):
    report = await runner.run_suite(config(checks=["cancellation", "recovery"], max_requests=200,
        test_options={"cancellation": {"cleanup_seconds": .03}},
        limits=Limits(latency_ms=5000, min_samples=2)))
    scenarios = [call[0].scenario for call in endpoint.calls]
    prime = scenarios.index("recovery_prime")
    assert prime < scenarios.index("recovery_baseline") and scenarios.count("recovery_prime") == 1
    primed = next(r for r in report.requests if r.scenario == "recovery_prime")
    assert primed.check_ids == [] and primed.id not in check(report, "recovery").evidence_ids
    assert check(report, "recovery").metrics["baseline"]["attempted"] == 2
    previous_end = max(call[2] for call in endpoint.calls if call[0].scenario == "cancellation_probe")
    assert endpoint.calls[prime][1] - previous_end >= .03


def test_prime_is_skipped_when_budget_is_tight(monkeypatch, endpoint):
    async def virtual_body():
        report = await runner.run_suite(config(checks=["recovery"], max_requests=4,
            limits=Limits(latency_ms=5000, min_samples=2)))
        assert not any(r.scenario == "recovery_prime" for r in report.requests)

    run_load_virtual(monkeypatch, virtual_body())


def test_duration_elapsed_needs_time_weighted_occupancy(endpoint, monkeypatch):
    async def virtual_body():
        # One worker holds a long request while the other refills briefly: peak is
        # reached once, but the pool is mostly idle over the observed window.
        monkeypatch.setattr(endpoint, "delay", staticmethod(
            lambda spec, index: 1.0 if spec.scenario == "sustained" and index == 0 else .01))
        report = await runner.run_suite(config(checks=["recovery"], sustained_seconds=.1,
            limits=Limits(latency_ms=5000, min_samples=2)))
        completion = report.observations["targets"]["service"]["sustained_completion"]
        assert completion["time_weighted_in_flight"] < 1.8
        assert check(report, "recovery").status == "inconclusive"

    run_load_virtual(monkeypatch, virtual_body())


def test_unscored_sustained_completions_block_a_recovery_pass(endpoint, monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        monkeypatch.setattr("tests.test_load_reliability.time", seam_time())
        original = endpoint.execute

        async def truncated(self, spec, **kw):
            result = await original(self, spec, **kw)
            if spec.scenario == "sustained":
                result.output, result.finish_reason = str(spec.expected)[:2], "length"
            return result

        monkeypatch.setattr(endpoint, "execute", truncated)
        report = await runner.run_suite(config(checks=["recovery"], limits=Limits(latency_ms=5000, min_samples=2)))
        result = check(report, "recovery")
        assert result.metrics["unscored_completions"] > 0 and result.status == "inconclusive"

    run_virtual(monkeypatch, scenario())


# Match fake endpoint token usage while exercising the real local-sizing path.
