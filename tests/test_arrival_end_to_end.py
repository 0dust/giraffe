"""Arrival pressure and upgrade decisions through the real HTTP client on virtual time.

Each scenario runs against a SimEndpoint under ``run_virtual``, so arrival pacing,
overlap and service time are exact and runner stalls cannot drop or overlap requests.
"""

import asyncio
import json
from types import SimpleNamespace
import uuid

import pytest


from giraffe import load_test
from giraffe.models import Limits, RequestRecord, TrafficConfig, required_concurrency
from giraffe.reporting import compare_baseline
from giraffe.runner import run_suite
from tests.fake_endpoint import FakeEndpoint
from tests.sim_endpoint import SimEndpoint
from tests.virtual_clock import run_virtual
from giraffe import clock


pytestmark = pytest.mark.usefixtures("local_tokenizer")


def traffic_config(endpoint, **overrides):
    from tests.test_concurrent_load import configuration, short_windows
    traffic=overrides.pop('traffic',TrafficConfig(rates=[10,50],duration_seconds=.6,drain_timeout_seconds=3,max_in_flight=32,mix={'short':1,'long_input':0,'long_output':0}))
    limits=overrides.pop('limits',Limits(latency_ms=250,min_samples=5))
    checks=overrides.pop('checks',['load'])
    shapes={'short':'short_short','long_input':'long_short','long_output':'short_long'}
    weights={shapes[k]:v*100 for k,v in traffic.mix.model_dump().items() if v>0}
    workload=({'combinations':{'selected':list(weights)}} if len(weights)==1 else
        {'combinations':{'enabled':False},'mixed':{'enabled':True,'selected':list(weights),'share_mode':'custom','shares':weights}})
    if overrides.get('request_source') == 'request_pack':
        workload={'combinations':{'selected':['short_short']}}
    values=dict(targets=[{'name':'service','url':endpoint.url,'model':'fake-model'}],checks=checks,concurrency=32,max_requests=100,max_duration_seconds=10,stop_after_errors=100,
        load={'workloads':workload,'patterns':{'concurrent':{'enabled':False},'constant':{'enabled':traffic.arrival=='steady'},'poisson':{'enabled':traffic.arrival=='poisson','seed':traffic.seed},'rates':traffic.rates},
              'schedule':{'finish_seconds':traffic.drain_timeout_seconds},'request_timeout_seconds':3,
              'pass_criteria':{'max_first_answer_ms':limits.first_output_ms,'max_completion_ms':limits.latency_ms,'min_valid_responses':limits.min_samples}})
    cfg=configuration(**(values | overrides))
    return short_windows(cfg,traffic.duration_seconds)


def capacity(report):
    return next(check for check in report.checks if check.id == 'load')


HOST_CAUSED = {"client_delay", "incomplete_delivery"}


def host_caused_verdicts(report):
    """Point verdicts the product attributes to client scheduling, not the endpoint."""
    return [(point["id"], group["reason_code"]) for point in capacity(report).metrics["points"]
            for group in point["groups"] if group.get("reason_code") in HOST_CAUSED]


def traffic_records(report):
    return [r for r in report.requests if (r.load_point or {}).get('type') not in {None,'calibration'}]


HOST_PAUSE_SECONDS = .12


def _host_stall(seconds):
    """A blocking host stall as the virtual loop sees it: its clock jumps without running anything."""
    loop = asyncio.get_running_loop()
    loop.now = loop.time() + seconds


def arrival_host_pause(monkeypatch, enabled, rate):
    from giraffe.client import LLMClient

    execute = LLMClient.execute
    evidence = {"paused": False}

    async def execute_with_host_pause(self, spec, **kwargs):
        if enabled and not evidence["paused"] and (spec.load_point or {}).get("rate") == rate:
            evidence["paused"] = True
            asyncio.get_running_loop().call_later(.015, _host_stall, HOST_PAUSE_SECONDS)
        return await execute(self, spec, **kwargs)

    monkeypatch.setattr(LLMClient, "execute", execute_with_host_pause)
    return evidence


def assert_http_arrival_accounting(report, payloads, planned_counts, *, other_requests, tolerance_ms=100):
    """Only evidenced scheduler-backlog drops may reduce the fixed HTTP offer total."""
    assert report.abort_reason is None
    points = capacity(report).metrics["points"]
    assert [point["scheduled"] for point in points] == planned_counts
    records = traffic_records(report)
    by_id = {record.id: record for record in records}
    assert len(by_id) == len(records)
    dispatched_ids = []
    for point, planned in zip(points, planned_counts):
        assert len(point["offers"]) == planned
        assert point["window_reason"] is None and not point["cut_short"]
        assert point["local_drops"] == 0
        discard_through_ms, started, late = -1, [], 0
        for offer in point["offers"]:
            offset_ms = offer["offset_seconds"] * 1000
            lag_ms = offer["scheduler_lag_ms"]
            assert lag_ms is not None and lag_ms >= 0
            # A stall beyond the scheduler-lag tolerance discards its already-due backlog, never a catch-up burst.
            if lag_ms > tolerance_ms:
                discard_through_ms = max(discard_through_ms, offset_ms + lag_ms)
            dropped = offset_ms <= discard_through_ms
            assert offer["outcome"] == ("dropped_late" if dropped else "started")
            if dropped:
                assert "request_id" not in offer
                late += 1
            else:
                assert offer["request_id"] in by_id
                record = by_id[offer["request_id"]]
                assert record.load_point["point_id"] == point["id"]
                assert record.scheduled_ms == pytest.approx(point["sending_start_ms"] + offset_ms)
                started.append(record.id)
        assert point["dispatched"] == len(started)
        assert point["late_arrivals"] == point["not_sent"] == late
        assert len(started) + late == planned
        dispatched_ids.extend(started)
    assert len(set(dispatched_ids)) == len(dispatched_ids)
    assert set(dispatched_ids) == set(by_id)
    assert len(report.requests) == len(payloads) == len(dispatched_ids) + other_requests


@pytest.mark.parametrize("lag,offset", [(0, .05), (120, .15)])
def test_http_arrival_accounting_requires_stall_covering_every_drop(lag, offset):
    record = SimpleNamespace(id="sent", load_point={"type": "combinations", "point_id": "point"}, scheduled_ms=200)
    offers = [{"offset_seconds": 0, "scheduler_lag_ms": 120, "outcome": "dropped_late"},
              {"offset_seconds": .05, "scheduler_lag_ms": 70, "outcome": "dropped_late"},
              {"offset_seconds": .2, "scheduler_lag_ms": 0, "outcome": "started", "request_id": "sent"}]
    point = {"id": "point", "scheduled": 3, "offers": offers, "window_reason": None,
             "cut_short": False, "local_drops": 0, "dispatched": 1, "not_sent": 2,
             "late_arrivals": 2, "sending_start_ms": 0}
    report = SimpleNamespace(abort_reason=None, requests=[record],
        checks=[SimpleNamespace(id="load", metrics={"points": [point]})])
    assert_http_arrival_accounting(report, [{}], [3], other_requests=0)
    offers[0]["scheduler_lag_ms"] = lag
    offers[1]["offset_seconds"] = offset
    with pytest.raises(AssertionError):
        assert_http_arrival_accounting(report, [{}], [3], other_requests=0)


def test_fake_endpoint_long_output_uses_final_token_prompt_and_preserves_faults():
    from giraffe.concurrent_load import prompt
    text = prompt(32, 'long_output')
    output = FakeEndpoint._continue_numbered_list(text, FakeEndpoint._answer(text), 32)
    assert output.split() == ['K7P4', *map(str, range(1, 33))]
    assert FakeEndpoint._continue_numbered_list(text, 'INCORRECT', 32) == 'INCORRECT'
    short = prompt(32, 'short_answer')
    assert FakeEndpoint._continue_numbered_list(short, FakeEndpoint._answer(short), 32) == 'K7P4'


def test_traffic_records_excludes_optional_metadata_on_quiet_and_other_check_records():
    from types import SimpleNamespace
    quiet = SimpleNamespace(load_point=None)
    calibration = SimpleNamespace(load_point={'type': 'calibration'})
    loaded = SimpleNamespace(load_point={'type': 'combinations', 'point_id': 'loaded'})
    assert traffic_records(SimpleNamespace(requests=[quiet, calibration, loaded])) == [loaded]


def test_arrivals_reach_http_server_before_prior_requests_complete(monkeypatch):
    async def scenario():
        with SimEndpoint(first_token_delay=.25,chunk_delay=0) as endpoint:
            cfg=traffic_config(endpoint,traffic=TrafficConfig(rates=[20],duration_seconds=.3,max_in_flight=32,mix={'short':1,'long_input':0,'long_output':0}),limits=Limits(latency_ms=1000,min_samples=5))
            assert required_concurrency(cfg)['per_target_peak'] == 32
            return endpoint, await run_suite(cfg)

    endpoint, report = run_virtual(monkeypatch, scenario())
    setup=sum(r.scenario == 'performance_evidence_probe' for r in report.requests)
    assert endpoint.request_started_at[setup+2] < min(endpoint.request_finished_at[setup:])
    assert setup == 1
    # Exact on virtual time: each 250 ms request outlives the 50 ms arrival gaps, so all six overlap.
    assert endpoint.peak_active == 6
    assert len(endpoint.requests) == 6 + setup
    p=capacity(report).metrics['points'][0]
    g=p['groups'][0]
    assert p['scheduled'] == p['dispatched'] == g['correct_work_meeting_limits'] == 6
    assert p['status']=='pass' and p['local_drops'] == 0
    assert all(r.score for r in traffic_records(report))


@pytest.mark.parametrize("pause", [False, True])
def test_mixed_http_workload_scores_short_long_input_and_long_output(monkeypatch, pause):
    pause_evidence = arrival_host_pause(monkeypatch, pause, 30)

    async def scenario():
        with SimEndpoint(first_token_delay=.001,chunk_delay=0) as endpoint:
            cfg=traffic_config(endpoint,traffic=TrafficConfig(rates=[30],duration_seconds=1,seed=42,max_in_flight=32),limits=Limits(latency_ms=1000,min_samples=2))
            return endpoint, await run_suite(cfg)

    endpoint, report = run_virtual(monkeypatch, scenario())
    rows=traffic_records(report)
    p=capacity(report).metrics['points'][0]
    # The host pause may drop every late arrival of one shape, so coverage is claimed on the
    # offers; each dispatched row must still carry its own offer's shape.
    assert {o['shape'] for o in p['offers']} == {'short_short','long_short','short_long'}
    shape_by_id = {o['request_id']: o['shape'] for o in p['offers'] if o['outcome'] == 'started'}
    assert {r.id: r.load_point['shape'] for r in rows} == shape_by_id
    if not pause:
        assert {r.load_point['shape'] for r in rows} == {'short_short','long_short','short_long'}
    assert pause_evidence["paused"] == pause
    if pause:
        assert p["late_arrivals"] > 0
    else:
        assert p["late_arrivals"] == p["not_sent"] == 0 and p["dispatched"] == p["scheduled"] == 30
    assert_http_arrival_accounting(report, endpoint.requests, [30], other_requests=len(report.requests) - len(rows))
    assert len(rows) == p['dispatched']
    assert all(r.score is True for r in rows)
    assert max(r.input_chars for r in rows) >= 512 and max(r.output_tokens for r in rows) >= 16
    assert sum(g['correct_work_meeting_limits'] for g in p['groups']) == len(rows)
    assert {g['shape'] for g in p['groups']} == {'short_short','long_short','short_long'}


def test_slower_upgrade_reduces_accepted_rate_as_http_queue_grows(monkeypatch):
    # On virtual time there are no host stalls, so the product's default scheduler-lag
    # tolerance applies and no verdict may be attributed to the host.
    async def scenario():
        with SimEndpoint(first_token_delay=.002,chunk_delay=0,service_slots=1) as endpoint:
            # Keep start/end telemetry; periodic scrapes are not part of this comparison
            # of server service rates.
            cfg=traffic_config(endpoint,metrics_max_samples=2)
            baseline=await run_suite(cfg)
            baseline_payloads=list(endpoint.requests)
            endpoint.first_token_delay=.05
            candidate=await run_suite(cfg)
            candidate_payloads=endpoint.requests[len(baseline_payloads):]
            assert endpoint.metrics_reads == 4
            assert endpoint.peak_active >= 3
            return baseline, baseline_payloads, candidate, candidate_payloads

    baseline, baseline_payloads, candidate, candidate_payloads = run_virtual(monkeypatch, scenario(), exporter=True)
    for report,payloads in ((baseline,baseline_payloads),(candidate,candidate_payloads)):
        assert_http_arrival_accounting(report,payloads,[6,30],other_requests=1,tolerance_ms=load_test.SCHEDULER_LAG_MS)
        assert all(record.valid and record.score is True for record in traffic_records(report))
        assert host_caused_verdicts(report) == []
    for report in (baseline,candidate):
        assert all(p['late_arrivals'] == 0 and p['dispatched'] == p['scheduled'] for p in capacity(report).metrics['points'])
    old,current=capacity(baseline).metrics,capacity(candidate).metrics
    assert old['highest_accepted'][0]['value'] == 50 and current['highest_accepted'][0]['value'] == 10
    low,high=current['points']
    lg,hg=low['groups'][0],high['groups'][0]
    assert low['status']=='pass' and high['status']=='fail'
    assert high['dispatched']+high['not_sent']==high['scheduled'] and high['local_drops']==0
    assert high['not_sent']==high['late_arrivals']==0
    assert hg['completion_p95_ms'] > lg['completion_p95_ms']*3
    assert hg['correct_work_per_second'] < hg['completed_requests_per_second']
    compared=compare_baseline(candidate,baseline)
    assert compared.baseline['status']=='fail' and compared.overall=='fail'


def test_stop_during_http_arrivals_preserves_partial_accounting(monkeypatch):
    started = 0

    async def scenario():
        stop=asyncio.Event()

        def progress(event):
            nonlocal started
            if event['event'] == 'request_started':
                started += 1
                if event['scenario'].startswith('load_primary_') and started >= 4:
                    stop.set()

        with SimEndpoint(first_token_delay=.3,chunk_delay=0) as endpoint:
            cfg=traffic_config(endpoint,traffic=TrafficConfig(rates=[20],duration_seconds=2,max_in_flight=32,mix={'short':1,'long_input':0,'long_output':0}))
            return await asyncio.wait_for(run_suite(cfg,progress=progress,stop_event=stop),3)

    report = run_virtual(monkeypatch, scenario())
    p=capacity(report).metrics['points'][0]
    assert report.abort_reason=='cancelled by user'
    assert p['scheduled']==p['dispatched']+p['not_sent']
    assert p['not_sent']>0 and p['status']=='inconclusive'
    assert len(traffic_records(report))==p['dispatched']<=3
    # Exact on virtual time: the stop lands on the third load arrival (after the probe).
    assert p['dispatched'] == 3 and p['not_sent'] == 37 and p['scheduled'] == 40


@pytest.mark.parametrize("pause", [False, True])
def test_request_pack_quiet_passes_but_loaded_wrong_answer_is_case_failure(monkeypatch, pause):
    pause_evidence = arrival_host_pause(monkeypatch, pause, 40)
    # The actual HTTP handler varies only the answer of one request while another
    # is active. No runner scenario metadata is sent to the service.
    report, payloads = run_virtual(monkeypatch, _request_pack_scenario())
    _check_request_pack(report, payloads, pause_evidence, pause)


async def _request_pack_scenario():
    with SimEndpoint(first_token_delay=.07, chunk_delay=0) as endpoint:
        normal_answer = endpoint._answer

        def answer_under_load(prompt):
            if "PACK_ALPHA" in prompt and endpoint.active > 1:
                return "INCORRECT"
            return normal_answer(prompt)

        endpoint._answer = answer_under_load
        config = traffic_config(
            endpoint, checks=["load", "correctness"], max_output_tokens=9,
            request_source="request_pack", request_options={"temperature": .2},
            request_pack={"version": 1, "cases": [
                {"fixture_id": "alpha", "messages": [{"role": "user", "content": "Copy exactly: PACK_ALPHA"}],
                 "scorer": "exact", "expected": "PACK_ALPHA", "max_tokens": 4,
                 "options": {"temperature": .1}},
                {"fixture_id": "beta", "messages": [{"role": "user", "content": "Copy exactly: PACK_BETA"}],
                 "scorer": "contains", "expected": "PACK_BETA"},
            ]},
            traffic=TrafficConfig(rates=[5, 40], duration_seconds=.4, max_in_flight=32),
            limits=Limits(latency_ms=1000, min_samples=2),
        )
        return await run_suite(config), endpoint.requests


def _check_request_pack(report, payloads, pause_evidence, pause):
    result = capacity(report)
    low, high = result.metrics['points']
    hg = high['groups'][0]
    assert low["status"] == "pass" and high["status"] == "fail"
    assert result.metrics["highest_accepted"][0]["value"] == 5
    assert next(c for c in report.checks if c.id == "correctness").metrics["request_pack"]["control_status"] == "pass"
    assert sum(r.score is True for r in traffic_records(report) if r.load_point["point_id"] == high["id"] and r.workload.get("case_id") == "alpha") < sum(r.score is not None for r in traffic_records(report) if r.load_point["point_id"] == high["id"] and r.workload.get("case_id") == "alpha")
    assert all(r.score is True for r in traffic_records(report) if r.load_point["point_id"] == high["id"] and r.workload.get("case_id") == "beta")
    assert hg["correct_work_per_second"] < hg["completed_requests_per_second"]
    assert all(record.valid for record in report.requests)
    probes = [r for r in report.requests if r.scenario == "performance_evidence_probe"]
    assert len(probes) == 1
    assert pause_evidence["paused"] == pause
    if pause:
        assert high["late_arrivals"] > 0
    else:
        assert high["late_arrivals"] == high["not_sent"] == 0 and high["dispatched"] == 16
    assert low["late_arrivals"] == low["not_sent"] == 0 and low["dispatched"] == 2
    assert_http_arrival_accounting(report, payloads, [2, 16], other_requests=2 + len(probes))
    with pytest.raises(AssertionError):
        assert_http_arrival_accounting(report, payloads[:-1], [2, 16], other_requests=2 + len(probes))
    missing_record = report.model_copy(deep=True)
    missing_record.requests.pop()
    with pytest.raises(AssertionError):
        assert_http_arrival_accounting(missing_record, payloads, [2, 16], other_requests=2 + len(probes))
    assert next(check for check in report.checks if check.id == "correctness").status == "fail"
    pack_payloads = [p for p in payloads if "PACK_" in p["messages"][0]["content"]]
    for first in pack_payloads[:2]:
        repeated = [payload for payload in payloads if payload["messages"] == first["messages"]]
        assert all(payload == first for payload in repeated)
    alpha = next(payload for payload in payloads if "ALPHA" in payload["messages"][0]["content"])
    assert alpha["max_tokens"] == 4 and alpha["temperature"] == .1


def reference_judging_config(endpoint, judge, **overrides):
    values = dict(
        checks=["load", "correctness"], stream=False,
        request_source="request_pack", request_pack={"version": 1, "cases": [
            {"fixture_id": "refund", "messages": [{"role": "user", "content": "What is the refund window?"}],
             "scorer": "judge", "expected": "Within 30 days.", "rubric": "The number of days must agree."},
        ]},
        judging={"judges": [{"name": "reviewer", "url": judge.url, "model": "judge-model"}],
                 "concurrency": 1, "max_duration_seconds": 3},
        traffic=TrafficConfig(rates=[30], duration_seconds=.1, max_in_flight=32),
        limits=Limits(latency_ms=1000, min_samples=2),
    )
    return traffic_config(endpoint, **(values | overrides))


def test_reference_judging_waits_for_all_http_answers_and_preserves_payloads(monkeypatch):
    """A finite control plus three loaded calls exercise real transport and ordering."""
    report = run_virtual(monkeypatch, _reference_judging_scenario())
    _check_reference_judging(report)


async def _reference_judging_scenario():
    with SimEndpoint(first_token_delay=.005, chunk_delay=0) as endpoint, SimEndpoint(
        first_token_delay=.09, chunk_delay=0,
    ) as judge:
        endpoint._answer = lambda _: "Within thirty days." if len(endpoint.requests) == 1 else "Within 60 days."
        seen_inputs = []

        def evaluate(prompt):
            data = json.loads(prompt.splitlines()[-1])
            seen_inputs.append(data)
            return json.dumps({"verdict": "thirty" in data["generated_answer"],
                               "reason": "Matches the reference duration." if "thirty" in data["generated_answer"]
                               else "The refund duration differs."})

        judge._answer = evaluate
        config = reference_judging_config(
            endpoint, judge, checks=["correctness"], default_concurrency=3)
        report = await run_suite(config)
        assert len(endpoint.requests) == len(judge.requests) == len(report.requests) == 4
        assert len({record.id for record in report.requests}) == 4
        assert sum(record.scenario == "pack_control" for record in report.requests) == 1
        assert sum(record.scenario == "pack_loaded" for record in report.requests) == 3
        assert min(judge.request_started_at) >= max(endpoint.request_finished_at)
        assert all(payload["model"] == "judge-model" for payload in judge.requests)
        assert all(data["messages"] == [{"role": "user", "content": "What is the refund window?"}]
                   and data["reference_answer"] == "Within 30 days."
                   and data["rubric"] == "The number of days must agree." for data in seen_inputs)
    return report


def _check_reference_judging(report):
    evaluation = report.observations["judging"]
    assert evaluation["judge_calls_completed"] == evaluation["judge_calls_total"] == 4
    assert evaluation["passed_requests"] == 1 and evaluation["failed_requests"] == 3
    correctness = next(check for check in report.checks if check.id == "correctness")
    assert correctness.metrics["request_pack"]["control_status"] == "pass"
    assert correctness.status == "fail"
    assert report.abort_reason is None and report.observations["request_counts"]["budget_counted"] == 4
    assert all(record.valid and record.judgement for record in report.requests)


def test_reference_judging_has_separate_budget_and_does_not_extend_arrival_measurements(monkeypatch):
    """The real scheduler and judge phase share a deterministic clock, not a budget."""
    from giraffe import judging, runner
    from tests.virtual_clock import run_virtual

    inference_finished, judge_started = [], []

    class TimedClient:
        def __init__(self, target, config, *, max_connections=None):
            self.target = target

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def execute(self, spec, **kwargs):
            began = clock.monotonic()
            if self.target.name == "reviewer":
                assert len(inference_finished) == 4
                judge_started.append(began)
                await asyncio.sleep(.09)
                data = json.loads(spec.messages[-1]["content"])
                output = json.dumps({"verdict": "thirty" in data["generated_answer"],
                                     "reason": "Compared the reference duration."})
            else:
                await asyncio.sleep(.005)
                output = "Within thirty days." if spec.scenario == "pack_control" else "Within 60 days."
                inference_finished.append(clock.monotonic())
            elapsed = (clock.monotonic() - began) * 1000
            return RequestRecord(
                id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
                scenario=spec.scenario, check_ids=spec.check_ids, started_at="now",
                status="completed", valid=True, output=output, http_status=200,
                elapsed_ms=elapsed, first_output_ms=elapsed, last_output_ms=elapsed,
                finish_reason="stop", stream=False,
            )

    monkeypatch.setattr(runner, "LLMClient", TimedClient)
    monkeypatch.setattr(judging, "LLMClient", TimedClient)
    config = reference_judging_config(
        SimpleNamespace(url="http://endpoint.invalid/v1"),
        SimpleNamespace(url="http://judge.invalid/v1"), max_duration_seconds=.3)

    async def scenario():
        report = await runner.run_suite(config)
        assert len(report.requests) == len({record.id for record in report.requests}) == 4
        assert min(judge_started) >= max(inference_finished)
        assert clock.monotonic() > config.max_duration_seconds
        return report

    report = run_virtual(monkeypatch, scenario())
    result = capacity(report)
    stage = result.metrics["points"][0]
    evaluation = report.observations["judging"]
    assert evaluation["judge_calls_completed"] == evaluation["judge_calls_total"] == 4
    assert evaluation["passed_requests"] == 1 and evaluation["failed_requests"] == 3
    assert evaluation["duration_seconds"] >= .3
    assert report.observations["inference_duration_seconds"] < .3
    assert stage["observation_seconds"] < .2
    assert stage["dispatched"] == stage["groups"][0]["completed"] == 3
    assert stage["groups"][0]["correct_work_meeting_limits"] == 0
    assert stage["groups"][0]["case_coverage"]["refund"] == 3
    assert stage["groups"][0]["scored"] == 3
    assert stage["groups"][0]["correct"] == 0
    assert stage["status"] == result.status == "fail"
    assert next(c for c in report.checks if c.id == "correctness").metrics["request_pack"]["control_status"] == "pass"
    assert next(check for check in report.checks if check.id == "correctness").status == "fail"
    assert report.abort_reason is None
    assert report.observations["request_counts"]["budget_counted"] == 4
    assert all(record.valid and record.judgement for record in report.requests)
