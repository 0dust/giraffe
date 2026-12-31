"""Issue #45 backend contract. No socket servers; tiny windows and fake clients."""

import asyncio
import itertools
import time
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from giraffe.configuration_errors import configuration_errors
from giraffe.load_test import (
    admission_limit,
    burst_times,
    execute,
    load_time_plan,
    measurements,
    planned_arrivals,
    result,
    score_group,
    test_points as load_points,
)
from giraffe.models import (
    CHECK_NAMES,
    RequestRecord,
    RunConfig,
    required_concurrency,
)
from giraffe.planning import request_plan
from giraffe.runner import _Run, _checks
from tests.check_text import shown
from tests.clock_helpers import seam_time
from tests.test_concurrent_load import run_load_virtual


pytestmark = pytest.mark.usefixtures("local_tokenizer")

TARGET = {"name": "local", "url": "http://unused.test/v1", "model": "test"}


def values():
    return {
        "targets": [TARGET],
        "checks": ["load"],
        "max_memory_mb": 0,
        "load_test": {
            "workloads": {"combinations": {"selected": ["short_short"]}},
            "patterns": {
                "concurrent": {"enabled": True, "levels": [1]},
                "constant": {"enabled": False},
            },
            "schedule": {"duration_seconds": 1},
            "pass_criteria": {"min_valid_responses": 1, "max_completion_ms": 1000},
        },
    }


def config():
    return RunConfig.model_validate(values())


@pytest.mark.parametrize(
    "concurrent,constant,poisson,bursts", list(itertools.product([False, True], repeat=4))
)
def test_all_pattern_combinations(concurrent, constant, poisson, bursts):
    v = values()
    p = v["load_test"]["patterns"]
    p.update(
        concurrent={"enabled": concurrent, "levels": [1, 4]},
        constant={"enabled": constant},
        poisson={"enabled": poisson, "seed": 12},
        bursts={"enabled": bursts, "size": 2, "first_seconds": 0, "gap_seconds": 0.5},
        rates=[1, 2],
    )
    if not any((concurrent, constant, poisson, bursts)):
        with pytest.raises(ValidationError):
            RunConfig.model_validate(v)
        return
    c = RunConfig.model_validate(v)
    points = load_points(c.load_test)
    assert len(points) == 2 * concurrent + 2 * constant + 2 * poisson + (
        bursts and not (constant or poisson)
    )
    assert sum(p["pattern"] == "bursts" for p in points) == (bursts and not (constant or poisson))
    assert all(not p["bursts"] for p in points if p["pattern"] == "concurrent")
    assert all(
        bool(p["bursts"]) == bursts for p in points if p["pattern"] in {"constant", "poisson"}
    )


def burst_config(constant=False, poisson=False):
    v = values()
    v["load_test"]["patterns"] = {
        "concurrent": {"enabled": False},
        "constant": {"enabled": constant},
        "poisson": {"enabled": poisson, "seed": 17},
        "rates": [10],
        "bursts": {"enabled": True, "size": 32, "first_seconds": 10, "gap_seconds": 10},
    }
    v["load_test"]["schedule"]["duration_seconds"] = 60
    return RunConfig.model_validate(v)


@pytest.mark.parametrize("stall_at", ["build", "refusal"])
def test_ordinary_load_keeps_scheduler_lag_at_initial_admission(monkeypatch, stall_at):
    from giraffe import load_test
    from giraffe.models import RequestSpec
    from tests.test_review26_phase4_accuracy import run_virtual
    from tests.test_runner import FakeClient

    async def run():
        cfg = burst_config()
        cfg.load_test.schedule.duration_seconds = 1
        cfg.load_test.patterns.bursts.size = 2
        cfg.load_test.patterns.bursts.first_seconds = 0
        target = cfg.targets[0]
        state = _Run(cfg, None, None)
        point, = load_points(cfg.load_test)
        loop = asyncio.get_running_loop()

        def build(*args):
            if stall_at == "build":
                loop.now += .110
            return RequestSpec(fixture_id="short", scenario=point["id"], check_ids=["load"],
                               messages=[{"role": "user", "content": "x"}], load_point=dict(point))

        async def refuse(*args, **kwargs):
            loop.now += .110
            return None

        monkeypatch.setattr(load_test, "build_spec", build)
        if stall_at == "refusal":
            monkeypatch.setattr(state, "request", refuse)
        records = await load_test.arrival_window(state, target, FakeClient(target, cfg), cfg.load_test, point, {})
        assert [offer["outcome"] for offer in point["offers"]] == [
            "started" if stall_at == "build" else "not_offered", "dropped_late",
        ]
        assert [offer["scheduler_lag_ms"] for offer in point["offers"]] == pytest.approx([0, 110])
        assert state.attempted == len(records) == (stall_at == "build")
        if records:
            assert records[0].dispatch_lag_ms == pytest.approx(110)

    run_virtual(monkeypatch, run())


@pytest.mark.parametrize(
    "constant,poisson,expected,tests",
    [(False, False, 160, 1), (False, True, 760, 1), (True, True, 1520, 2)],
)
def test_worked_burst_plans(constant, poisson, expected, tests):
    c = burst_config(constant, poisson)
    assert burst_times(c.load_test) == [10, 20, 30, 40, 50]
    plan = request_plan(c)["load_test"]
    assert plan["expected_scheduled_requests"] == expected
    assert plan["scheduled_tests"] == tests
    assert plan["time_with_allowances_seconds"] == tests * (60 + c.load_test.request_timeout_seconds)
    assert ("160 additional requests" if constant or poisson else "160 scheduled requests") in plan["burst_previews"][0]["text"]
    for p in load_points(c.load_test):
        offers, _ = planned_arrivals(c.load_test, p)
        assert sum(o["origin"] == "burst" for o in offers) == 160
        assert all(o["offset_seconds"] < 60 for o in offers)
        assert offers == planned_arrivals(c.load_test, p)[0]
        if p["pattern"] == "poisson":
            assert 650 < len(offers) < 870


@pytest.mark.parametrize("level,minimum,unpredicted", [(1, 5, True), (5, 5, False), (6, 5, False), (2, 5, True)])
def test_load_upper_allowance_without_history_keeps_configured_bound(level, minimum, unpredicted):
    c = config()
    c.load_test.schedule.duration_seconds = 20
    c.load_test.request_timeout_seconds = 7
    c.load_test.patterns.concurrent.levels = [level]
    c.load_test.pass_criteria.min_valid_responses = minimum
    plan = load_time_plan(c.load_test)
    assert plan["configured_load_seconds"] == 20
    assert plan["finish_allowance_seconds"] == 7
    assert plan["time_with_allowances_seconds"] == 27
    assert plan["workloads"]["combinations"]["sending_extension_seconds"] == 0
    assert plan["upper_allowance_label"] == (
        "Upper allowance before any window extension" if unpredicted
        else "Upper allowance including request deadlines"
    )
    preview = request_plan(c)
    assert preview["load_test"]["upper_allowance_kind"] == ("before_extension" if unpredicted else "upper")
    assert preview["load_test"]["upper_allowance_label"] == plan["upper_allowance_label"]
    summary, = preview["check_time_summaries"]
    assert summary["total_seconds"] == 27


@pytest.mark.parametrize("kind", ["mixed", "interference"])
def test_load_upper_allowance_does_not_extend_mixed_or_interference(kind):
    c = config()
    c.load_test.schedule.duration_seconds = 20
    c.load_test.request_timeout_seconds = 7
    c.load_test.pass_criteria.min_valid_responses = 5
    c.load_test.workloads.combinations.enabled = False
    getattr(c.load_test.workloads, kind).enabled = True
    c.load_test.patterns.concurrent.levels = [2]
    plan = load_time_plan(c.load_test)
    assert plan["time_with_allowances_seconds"] == plan["windows"] * 27
    assert plan["upper_allowance_label"] == "Upper allowance including request deadlines"
    assert request_plan(c)["load_test"]["upper_allowance_kind"] == "upper"


def test_true_poisson_counts_and_seed_reproducibility():
    c = burst_config(poisson=True)
    p = load_points(c.load_test)[0]
    a, _ = planned_arrivals(c.load_test, p)
    c.load_test.patterns.poisson.seed += 1
    b, _ = planned_arrivals(c.load_test, p)
    assert a != b
    assert len(a) != len(b)  # Exponential intervals, not conditioned on a fixed count.


def test_mixed_shares_and_bursts_use_one_seeded_random_mix():
    c = burst_config()
    w = c.load_test.workloads
    w.combinations.enabled = False
    w.mixed.enabled = True
    w.mixed.selected = ["short_short", "long_long"]
    point = load_points(c.load_test)[0]
    offers, _ = planned_arrivals(c.load_test, point)
    assert offers == planned_arrivals(c.load_test, point)[0]
    assert {o["shape"] for o in offers} == set(w.mixed.selected)
    assert 50 < sum(o["shape"] == "long_long" for o in offers) < 110
    w.mixed.share_mode = "custom"
    w.mixed.shares = {"short_short": 90, "long_long": 10}
    offers, _ = planned_arrivals(c.load_test, point)
    assert 3 < sum(o["shape"] == "long_long" for o in offers) < 35


@pytest.mark.parametrize(
    "path,value,field",
    [
        ("profile.short.input_tokens", 0, "load_test.profile.short.input_tokens"),
        ("profile.medium.input_tokens", 128, "load_test.profile.medium.input_tokens"),
        ("profile.long.output_tokens", 64, "load_test.profile.long.output_tokens"),
        ("workloads.combinations.selected", [], "load_test.workloads.combinations.selected"),
        ("workloads.combinations.enabled", False, "load_test.workloads.combinations.enabled"),
        ("patterns.concurrent.levels", [2, 1], "load_test.patterns.concurrent.levels"),
        ("patterns.concurrent.levels", [0], "load_test.patterns.concurrent.levels.0"),
        ("patterns.rates", [2, 1], "load_test.patterns.rates"),
        ("patterns.rates", [0], "load_test.patterns.rates.0"),
        ("patterns.poisson.seed", -1, "load_test.patterns.poisson.seed"),
        ("patterns.poisson.seed", 1.2, "load_test.patterns.poisson.seed"),
        ("patterns.bursts.size", 0, "load_test.patterns.bursts.size"),
        ("patterns.bursts.first_seconds", -1, "load_test.patterns.bursts.first_seconds"),
        ("patterns.bursts.gap_seconds", 0, "load_test.patterns.bursts.gap_seconds"),
        ("schedule.duration_seconds", 0, "load_test.schedule.duration_seconds"),
        ("request_timeout_seconds", 0, "load_test.request_timeout_seconds"),
        ("pass_criteria.max_error_percent", 101, "load_test.pass_criteria.max_error_percent"),
        ("pass_criteria.min_correct_percent", -1, "load_test.pass_criteria.min_correct_percent"),
        ("pass_criteria.max_first_answer_ms", 0, "load_test.pass_criteria.max_first_answer_ms"),
        ("pass_criteria.max_completion_ms", -1, "load_test.pass_criteria.max_completion_ms"),
        ("pass_criteria.max_stream_pause_ms", 0, "load_test.pass_criteria.max_stream_pause_ms"),
        (
            "pass_criteria.min_generation_tokens_per_second",
            0,
            "load_test.pass_criteria.min_generation_tokens_per_second",
        ),
        ("pass_criteria.min_valid_responses", 0, "load_test.pass_criteria.min_valid_responses"),
        ("workloads.interference.max_slowdown", 1, "load_test.workloads.interference.max_slowdown"),
        (
            "workloads.stress.min_output_percent",
            101,
            "load_test.workloads.stress.min_output_percent",
        ),
    ],
)
def test_validation_fields_and_actions(path, value, field):
    v = values()
    # Full defaults allow editing any dedicated field.
    v["load_test"] = config().load_test.model_dump()
    node = v["load_test"]
    keys = path.split(".")
    for k in keys[:-1]:
        node = node[k]
    node[keys[-1]] = value
    with pytest.raises(ValidationError) as exc:
        RunConfig.model_validate(v)
    error = configuration_errors(exc.value.errors(), v)[0]
    assert field in error["fields"]
    assert error["actions"] and all(
        a.get("field") in error["fields"] or a.get("fields") for a in error["actions"]
    )


@pytest.mark.parametrize(
    "workload,updates,field",
    [
        ("mixed", {"selected": ["short_short"]}, "selected"),
        (
            "mixed",
            {
                "share_mode": "custom",
                "selected": ["short_short", "long_long"],
                "shares": {"short_short": 99, "long_long": 0},
            },
            "shares",
        ),
        (
            "mixed",
            {
                "share_mode": "custom",
                "selected": ["short_short", "long_long"],
                "shares": {"short_short": 99, "long_long": 2},
            },
            "shares",
        ),
        ("stress", {"cases": []}, "cases"),
    ],
)
def test_workload_validation(workload, updates, field):
    v = values()
    v["load_test"]["workloads"][workload] = {"enabled": True, **updates}
    with pytest.raises(ValidationError) as exc:
        RunConfig.model_validate(v)
    assert (
        f"load_test.workloads.{workload}.{field}"
        in configuration_errors(exc.value.errors(), v)[0]["fields"]
    )


def test_interference_level_one_not_applicable_and_two_full_windows():
    v = values()
    v["load_test"]["workloads"]["interference"] = {"enabled": True}
    with pytest.raises(ValidationError) as exc:
        RunConfig.model_validate(v)
    assert (
        "load_test.patterns.concurrent.levels"
        in configuration_errors(exc.value.errors(), v)[0]["fields"]
    )
    v["load_test"]["patterns"]["concurrent"]["levels"] = [1, 2, 4]
    c = RunConfig.model_validate(v)
    points = load_points(c.load_test)
    assert [p["level"] for p in points if p["type"] == "interference"] == [2, 4]
    assert load_time_plan(c.load_test)["windows"] == 7


def test_run_limits_planning_and_context():
    v = values()
    v["concurrency"] = 1
    v["load_test"]["patterns"]["concurrent"]["levels"] = [2]
    with pytest.raises(ValidationError) as exc:
        RunConfig.model_validate(v)
    assert "concurrency" in configuration_errors(exc.value.errors(), v)[0]["fields"]
    v = values()
    v["max_requests"] = 1
    v["load_test"]["patterns"]["concurrent"]["levels"] = [2]
    with pytest.raises(ValidationError) as exc:
        RunConfig.model_validate(v)
    assert "max_requests" in configuration_errors(exc.value.errors(), v)[0]["fields"]
    c = burst_config(poisson=True)
    c.max_requests, c.max_duration_seconds = 200, 20
    plan = request_plan(c)
    assert any("max_requests" in w["fields"] for w in plan["load_warnings"])
    assert any("max_duration_seconds" in w["fields"] for w in plan["time_warnings"])
    assert required_concurrency(c)["by_check"]["load"] == admission_limit(c, c.load_test)
    c.concurrency = None
    assert admission_limit(c, c.load_test) == 512  # min(512, ceil(10*60)+32)
    assert "load" in CHECK_NAMES and not {"capacity", "arrivals", "concurrency"}.intersection(
        CHECK_NAMES
    )


class Client:
    def __init__(self, delays=(0.005,), trigger=True):
        self.delays, self.trigger = delays, trigger
        self.specs, self.started, self.finished = [], [], []

    async def execute(self, spec, first_output_event=None):
        self.specs.append(spec)
        calibration = spec.scenario.startswith("load_calibration")
        r = RequestRecord(
            id=f"r{len(self.specs)}",
            target="local",
            fixture_id=spec.fixture_id,
            scenario=spec.scenario,
            check_ids=spec.check_ids,
            started_at="now",
            status="completed",
            valid=True,
            output="K7P4",
            score=True,
            input_chars=spec.input_chars,
            input_tokens=round(spec.input_chars / 4),
            output_tokens=spec.max_tokens,
            completion_tokens=spec.max_tokens,
            requested_max_tokens=spec.max_tokens,
            response_body_bytes=10,
            finish_reason="stop",
            stream=True,
        )
        if calibration:
            return r
        begin = time.monotonic()
        self.started.append(begin)
        delay = self.delays[(len(self.started) - 1) % len(self.delays)]
        await asyncio.sleep(0.001)
        if first_output_event and self.trigger:
            first_output_event.set()
            for _ in range(5):
                first_output_event.on_answer_chunk()
        await asyncio.sleep(delay)
        r.elapsed_ms = (time.monotonic() - begin) * 1000
        r.first_output_ms = 1
        r.last_output_ms = r.elapsed_ms - 1
        r.stream_end_ms = r.elapsed_ms
        r.answer_chunks = r.answer_reads = 6
        r.answer_chars = r.output_chars = 20
        r.first_read_answer_chars = 2
        r.max_stream_gap_ms = 2
        self.finished.append(time.monotonic())
        return r


def test_sustained_individual_replenishment_and_not_sample_count(monkeypatch):
    async def virtual_body():
        c = config()
        c.load_test.patterns.concurrent.levels = [2]
        c.load_test.schedule.duration_seconds = 0.06
        run, client = _Run(c, None, None), Client((0.003, 0.035))
        obs = await execute(run, c.targets[0], client)
        assert len(client.started) > 3
        assert (
            client.started[2] < client.started[1] + 0.035
        )  # One completion refills without slow peer.
        assert obs["points"][0]["delivered_window_seconds"] >= 0.059
        assert not obs["points"][0]["cut_short"]
        sending, drain = run.observations["local"]["schedule_transitions"]
        assert sending["intended_concurrency"] == 2
        assert sending["start_ms"] == obs["points"][0]["sending_start_ms"]
        assert sending["end_ms"] == obs["points"][0]["sending_end_ms"]
        assert drain["start_ms"] == sending["end_ms"]
        assert drain["intended_concurrency"] == 0
        assert drain["end_ms"] >= drain["start_ms"]
        assert run.slots.qsize() == run.slots.maxsize
        assert (
            _checks(run, c.targets[0])[
                list(
                    k for k in __import__("giraffe.models", fromlist=["CORE_CHECKS"]).CORE_CHECKS
                ).index("load")
            ].id
            == "load"
        )

    run_load_virtual(monkeypatch, virtual_body())


def test_active_requests_finish_after_sending_stops_and_points_stay_sequential(monkeypatch):
    async def virtual_body():
        c = config()
        c.load_test.schedule.duration_seconds = 0.015
        c.load_test.patterns.concurrent.levels = [1, 2]
        run, client = _Run(c, None, None), Client((0.2,))
        obs = await execute(run, c.targets[0], client)
        assert len(client.started) == 3
        for p in obs["points"]:
            assert sum(g["cancelled"] for g in p["groups"]) == 0
            assert sum(g["completed"] for g in p["groups"]) == p["level"]
            assert p["drain_seconds"] >= 0.15
        a, b = obs["points"]
        assert (
            max(r.completed_ms for r in run.records if r.load_point.get("point_id") == a["id"])
            <= b["sending_start_ms"]
        )
        assert run.slots.qsize() == run.slots.maxsize

    run_load_virtual(monkeypatch, virtual_body())


def test_arrival_local_drops_not_sent_not_endpoint_errors_and_group_mix(monkeypatch):
    async def virtual_body():
        c = config()
        p = c.load_test.patterns
        p.concurrent.enabled = False
        p.bursts.enabled = True
        p.bursts.size = 8
        p.bursts.first_seconds = 0
        p.bursts.gap_seconds = 1
        c.concurrency = 2
        c.load_test.schedule.duration_seconds = 0.02
        c.load_test.workloads.combinations.enabled = False
        w = c.load_test.workloads.mixed
        w.enabled = True
        w.selected = ["short_short", "long_long"]
        run, client = _Run(c, None, None), Client((0.05,))
        obs = await execute(run, c.targets[0], client)
        point = obs["points"][0]
        assert len(point["groups"]) == 2
        assert sum(g["scheduled"] for g in point["groups"]) == 8
        assert sum(g["local_drops"] for g in point["groups"]) == 6
        assert sum(g["failed"] for g in point["groups"]) == 0
        assert all(g["error_percent"] in {0, None} for g in point["groups"])
        assert all(
            r.dispatch_lag_ms is not None and r.arrival_elapsed_ms >= r.elapsed_ms
            for r in run.records
            if r.load_point.get("point_id")
        )
        assert all(r.check_ids == ["load"] for r in run.records)
        assert run.slots.qsize() == run.slots.maxsize
        check = result(run, c.targets[0])
        burst, = check.metrics["points"][0]["burst_delivery"]
        assert (burst["dispatched"], burst["scheduled"], burst["not_sent"]) == (2, 8, 6)
        workload, = check.metrics["workloads"]
        assert workload["key_results"] == [{
            "label": "Burst requests dispatched / scheduled",
            "items": [{"name": "", "value_text": "2 / 8"}],
        }]

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize(("scheduled", "expected"), [(None, "unknown"), (1, "0 / 1")])
def test_burst_summary_distinguishes_unscheduled_work_from_zero_dispatches(scheduled, expected):
    c = burst_config()
    target = c.targets[0]
    run = _Run(c, None, None)
    point, = load_points(c.load_test)
    if scheduled:
        point["offers"] = [{"shape": "short_short", "origin": "burst", "burst_index": 0,
                            "outcome": "started"}]
        run.records.append(record().model_copy(update={
            "status": "failed", "valid": False, "score": None, "sent": False,
            "not_dispatched": True, "dispatch_ms": None, "arrival_elapsed_ms": 20,
            "load_point": {"point_id": point["id"], "shape": "short_short", "origin": "burst", "burst_index": 0},
        }))
        run.observations[target.name]["load_test"] = {"points": [point]}
    metrics = result(run, target).metrics
    workload, = metrics["workloads"]
    assert workload["key_results"] == [{
        "label": "Burst requests dispatched / scheduled",
        "items": [{"name": "Short input → Short output", "value_text": expected}],
    }]
    if scheduled:
        point, = metrics["points"]
        assert point["burst_delivery"] == [{
            "index": 0, "dispatched": 0, "scheduled": 1, "not_sent": 1,
            "spread_ms": None, "completion_p50_ms": None,
        }]
        assert point["response_by_origin"] == {
            "burst": {"dispatched": 0, "completion_p50_ms": None, "failed": 0},
        }


def test_burst_preparation_failure_keeps_all_evidence_and_counts_only_dispatches(monkeypatch):
    class LocalFailure(Client):
        async def execute(self, spec, first_output_event=None):
            response = await super().execute(spec, first_output_event)
            if response.id == "r1":
                response.status, response.valid, response.score = "failed", False, None
                response.not_dispatched, response.sent = True, False
            return response

    async def virtual_body():
        c = burst_config()
        c.load_test.schedule.duration_seconds = 1
        c.load_test.patterns.bursts.size = 2
        c.load_test.patterns.bursts.first_seconds = 0
        target = c.targets[0]
        run = _Run(c, None, None)
        await execute(run, target, LocalFailure())
        check = result(run, target)
        point, = check.metrics["points"]
        assert point["reason_code"] == "not_dispatched"
        workload, = check.metrics["workloads"]
        assert "local request preparation failed" in workload["reason"]
        assert "Correct the request inputs and rerun." in check.advice
        assert set(point["request_ids"]) == {r.id for r in run.records} == {"r1", "r2"}
        assert (point["dispatched"], point["not_sent"], point["scheduled"]) == (1, 1, 2)
        assert workload["key_results"][0]["items"][0]["value_text"] == "1 / 2"

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize("judge_pending", [False, True])
def test_live_summary_follows_the_last_workload_point_and_deferred_scores(monkeypatch, judge_pending):
    async def virtual_body():
        c = config()
        c.load_test.patterns.concurrent.levels = [1, 2]
        c.load_test.workloads.mixed.enabled = True
        c.load_test.workloads.mixed.selected = ["short_short", "long_short"]
        c.load_test.schedule.duration_seconds = 0.04
        c.load_test.pass_criteria.min_correct_percent = 100
        target = c.targets[0]
        events = []
        run, client = _Run(c, events.append, None), Client()
        run.judging_pending = judge_pending
        await execute(run, target, client)

        def finished():
            return [event["condition_summary"] for event in events
                    if event["event"] == "condition_finished" and event["condition_summary"].get("load_point_result")]

        live = finished()
        assert len(live) == 4
        assert "load_workload_summary" not in live[0]
        assert "load_workload_summary" not in live[2]
        if judge_pending:
            assert all("load_workload_summary" not in row for row in live)
            for r in run.records:
                if r.load_point.get("type") == "combinations":
                    r.score = False
            run.finish_judging([target.name], ["load"])
        else:
            assert live[1]["load_workload_summary"]["id"] == "combinations"
            assert live[3]["load_workload_summary"]["id"] == "mixed"

        events.clear()
        summary = result(run, target).metrics["workloads"]
        assert [row["status"] for row in summary] == ["fail" if judge_pending else "pass", "pass"]
        final = finished()
        assert [row["condition_id"] for row in final] == [row["condition_id"] for row in live]
        assert [row["load_workload_summary"] for row in final if "load_workload_summary" in row] == summary
        if judge_pending:
            assert all("load_workload_summary" not in row for row in live)

    run_load_virtual(monkeypatch, virtual_body())


def test_interference_trigger_missing_is_inconclusive_and_two_full_windows(monkeypatch):
    async def virtual_body():
        c = config()
        w = c.load_test.workloads
        w.combinations.enabled = False
        w.interference.enabled = True
        c.load_test.patterns.concurrent.levels = [2]
        c.load_test.schedule.duration_seconds = 0.03
        run, client = _Run(c, None, None), Client(trigger=False)
        obs = await execute(run, c.targets[0], client)
        point = obs["points"][0]
        assert [w["phase"] for w in point["measurement_windows"]] == ["baseline", "probe"]
        assert all(w["delivered_window_seconds"] >= 0.029 for w in point["measurement_windows"])
        assert point["interference"]["triggered"] == 0
        assert point["status"] == "inconclusive"

    run_load_virtual(monkeypatch, virtual_body())


def record(**updates):
    return RequestRecord(
        id="r",
        target="local",
        fixture_id="f",
        scenario="load_test",
        check_ids=["load"],
        started_at="now",
        status="completed",
        valid=True,
        score=True,
        elapsed_ms=20,
        first_output_ms=2,
        completion_tokens=10,
        output_tokens=10,
        input_tokens=128,
        load_point={"shape": "short_short"},
        dispatch_ms=0,
        completed_ms=20,
        **updates,
    )


def group_fixture(c, records, arrival=False):
    p = load_points(c.load_test)[0]
    p.update(
        pattern="constant" if arrival else "concurrent",
        rate=1 if arrival else None,
        sending_start_ms=0,
        sending_end_ms=1000,
        delivered_window_seconds=1,
        observation_seconds=1,
        cut_short=False,
        load_qualified=True,
    )
    run = SimpleNamespace(records=records, max_lag_ms=0)
    g = measurements(run, c.targets[0], c.load_test, p, records, "short_short")
    return p, g


@pytest.mark.parametrize("budget_status,budget_error,budget_code", [
    ("completed", "reasoning exhausted the output budget before an answer", "reasoning_budget_exhausted"),
    ("failed", "response contained no useful answer output", "no_answer_output"),
])
def test_outcome_denominator_excludes_budget_and_client_stops(budget_status, budget_error, budget_code):
    c = config()
    exhausted = record().model_copy(update={
        "id": "budget", "valid": False, "score": None, "finish_reason": "length",
        "reasoning": "still thinking", "output": "",
        "status": budget_status, "error": budget_error, "error_code": budget_code,
    })
    invalid = record().model_copy(update={"id": "invalid", "valid": False, "score": None})
    intentional = record().model_copy(update={"id": "intentional", "status": "timeout", "intentional": True})
    cancelled = record().model_copy(update={"id": "cancelled", "status": "cancelled"})
    records = [record(), exhausted, invalid, intentional, cancelled]
    p, g = group_fixture(c, records)
    assert g["error_denominator"] == 2
    assert g["error_percent"] == 50
    assert g["failed"] == 1 and g["timed_out"] == 0
    assert g["reasoning_budget_exhausted"] == 1
    assert g["intentional_stop"] == 1 and g["cancelled"] == 1
    c.load_test.pass_criteria.max_error_percent = 100
    assert score_group(c.load_test, p, g, records)["reason_code"] == "cancelled"


def test_intentional_cancellation_still_makes_load_inconclusive():
    c = config()
    rows = [record(), record().model_copy(update={
        "id": "client_cancel", "status": "cancelled", "intentional": True,
    })]
    p, g = group_fixture(c, rows)
    assert g["error_denominator"] == 1 and g["error_percent"] == 0
    assert g["outcome_counts"]["cancelled"] == 0 and g["intentional_stop"] == 1
    assert score_group(c.load_test, p, g, rows)["reason_code"] == "cancelled"


@pytest.mark.parametrize("server_failure", [False, True])
def test_local_preparation_failure_prevents_group_and_point_pass(server_failure):
    from giraffe.load_test import assess_point
    from giraffe.request_outcome import preparation_failure_reason

    c = config()
    rows = [record(), record().model_copy(update={
        "id": "local", "status": "failed", "valid": False, "score": None,
        "not_dispatched": True, "dispatch_ms": None,
    })]
    if server_failure:
        rows.append(record().model_copy(update={
            "id": "invalid", "valid": False, "score": None,
        }))
    p, g = group_fixture(c, rows)
    expected = "fail" if server_failure else "inconclusive"
    assert score_group(c.load_test, p, g, rows)["status"] == expected
    run = SimpleNamespace(config=c, records=rows, max_lag_ms=0)
    assess_point(run, c.targets[0], c.load_test, p, rows)
    assert p["status"] == expected
    assert all(group["status"] != "pass" for group in p["groups"])
    assert p["outcome_counts"]["not_dispatched"] == 1
    if not server_failure:
        assert p["reason"] == g["reason"] == preparation_failure_reason(rows)
        assert g["error_denominator"] == 1 and g["error_percent"] == 0


def test_invalid_completion_counts_as_origin_failure():
    from giraffe.load_test import assess_point

    c = config()
    rows = [record().model_copy(update={
        "id": origin, "valid": False, "score": None,
        "load_point": {"shape": "short_short", "origin": origin, "burst_index": 0},
    }) for origin in ("arrival", "burst")]
    p, _ = group_fixture(c, rows)
    run = SimpleNamespace(config=c, records=rows, max_lag_ms=0)
    assess_point(run, c.targets[0], c.load_test, p, rows)
    assert p["response_by_origin"]["arrival"]["failed"] == 1
    assert p["response_by_origin"]["burst"]["failed"] == 1


def test_per_response_not_p95_and_arrival_clock():
    c = config()
    c.load_test.pass_criteria.max_completion_ms = 100
    records = [record().model_copy(update={"id": str(i)}) for i in range(100)]
    records[-1].elapsed_ms = 200
    p, g = group_fixture(c, records)
    assert g["completion_p95_ms"] == 20
    assert score_group(c.load_test, p, g, records)["status"] == "fail"
    r = record()
    r.arrival_elapsed_ms = 200
    r.arrival_first_output_ms = 182
    r.dispatch_lag_ms = 180
    p, g = group_fixture(c, [r], True)
    assert score_group(c.load_test, p, g, [r])["status"] == "fail"
    assert "planned arrival" in g["timing_clock"]
    p, g = group_fixture(c, [r], False)
    assert score_group(c.load_test, p, g, [r])["status"] == "pass"


def test_client_delay_qualifies_violation_to_inconclusive():
    c = config()
    c.load_test.pass_criteria.max_completion_ms = 10
    rows = [record()]
    p, g = group_fixture(c, rows)
    g["unattributed_timing_violations"], g["timing_violations"] = ["r"], []
    assert score_group(c.load_test, p, g, rows)["reason_code"] == "client_delay"


def test_unknown_judgments_and_measure_only():
    c = config()
    rows = [record()]
    rows[0].score = None
    p, g = group_fixture(c, rows)
    assert score_group(c.load_test, p, g, rows)["reason_code"] == "missing_judgments"
    rows[0].score = True
    c.load_test.pass_criteria.max_first_answer_ms = None
    c.load_test.pass_criteria.max_completion_ms = None
    p, g = group_fixture(c, rows)
    assert score_group(c.load_test, p, g, rows)["reason_code"] == "measure_only"


@pytest.mark.parametrize(
    "answer, refused",
    [
        ("<think>The task is to read a label.</think> I can’t fulfill that request.", 1),
        ("Sorry, the label is A1B2.", 0),
    ],
)
def test_load_correctness_reports_explicit_refusals(answer, refused):
    c = config()
    target = c.targets[0]
    run = _Run(c, None, None)
    point = load_points(c.load_test)[0]
    run.observations[target.name]["load_test"] = {"points": [point]}
    response = record().model_copy(
        update={
            "output": answer,
            "score": False,
            "refused": bool(refused),
            "load_point": {"shape": "short_short", "point_id": point["id"]},
        }
    )
    run.records.append(response)

    check = result(run, target)

    assert check.status == "fail"
    group = check.metrics["points"][0]["groups"][0]
    assert (group["scored"], group["correct"], group["refused"]) == (1, 0, refused)
    if refused:
        assert "model refusals accounted for 1 of 1 wrong answers" in check.finding_summary
        assert "Review the recorded responses" in check.advice
        assert "scoring configuration" not in shown(check)
    else:
        assert "refusals" not in shown(check)
        assert "scoring configuration" in check.advice


def test_stress_long_long_and_ceil_coverage():
    c = config()
    w = c.load_test.workloads
    w.combinations.enabled = False
    w.stress.enabled = True
    w.stress.cases = ["long_long"]
    c.load_test.profile.long.output_tokens = 512
    r = record()
    r.load_point["shape"] = "long_long"
    r.input_tokens = 2048
    r.requested_max_tokens = r.requested_output_tokens = 512
    r.output_tokens = 409
    run = SimpleNamespace(records=[r], max_lag_ms=0)
    p = load_points(c.load_test)[0]
    p.update(
        load_qualified=True, cut_short=False, delivered_window_seconds=1, observation_seconds=1
    )
    g = measurements(run, c.targets[0], c.load_test, p, [r], "long_long")
    assert g["coverage"]["threshold_tokens"] == 410
    assert score_group(c.load_test, p, g, [r])["reason_code"] == "insufficient_coverage"
    r.output_tokens = 410
    g = measurements(run, c.targets[0], c.load_test, p, [r], "long_long")
    assert score_group(c.load_test, p, g, [r])["status"] == "pass"


def test_html_report_data_and_measure_only_has_no_accepted_capacity(monkeypatch):
    async def virtual_body():
        c = config()
        c.load_test.schedule.duration_seconds = 0.02
        c.load_test.pass_criteria.max_first_answer_ms = None
        c.load_test.pass_criteria.max_completion_ms = None
        run, client = _Run(c, None, None), Client()
        await execute(run, c.targets[0], client)
        check = result(run, c.targets[0])
        assert check.id == "load" and not check.metrics["highest_accepted"]

    run_load_virtual(monkeypatch, virtual_body())


def test_virtual_clock_run_suite_uses_unified_load_and_preserves_accounting(monkeypatch):
    from tests.virtual_clock import run_virtual
    from tests.test_runner import FakeClient
    from giraffe import runner
    from giraffe.latency import latency_summary

    async def scenario():
        monkeypatch.setattr(runner, "LLMClient", FakeClient)
        c = config()
        report = await runner.run_suite(c)
        load = next(check for check in report.checks if check.id == "load")
        assert load.metrics["points"][0]["delivered_window_seconds"] == pytest.approx(1)
        assert load.metrics["points"][0]["dispatched"] > 100
        assert all("load" in r.check_ids for r in report.requests)
        assert "finish_seconds" not in report.manifest["config"]["load_test"]["schedule"]
        measured = latency_summary(report)
        entries = {t["name"]: t["measurements"] for t in measured["targets"]}
        row = next(
            r
            for r in request_plan(c, observations=entries)["rows"]
            if r["id"] == "load_combinations"
        )
        assert row["estimated_requests_per_target"] > 100
        assert row["estimate_source"] == "from your last run"
        assert report.manifest["fixture_pack"]["workload_fixture_sha256"]

    run_virtual(monkeypatch, scenario())


def test_virtual_clock_budgets_truncate_and_cancel_without_endpoint_failure(monkeypatch):
    from tests.virtual_clock import run_virtual
    from tests.test_runner import FakeClient
    from giraffe import runner

    async def scenario():
        monkeypatch.setattr(runner, "LLMClient", FakeClient)
        c = config()
        c.max_requests = 6
        report = await runner.run_suite(c)
        point = next(ch for ch in report.checks if ch.id == "load").metrics["points"][0]
        assert point["cut_short"] and point["status"] == "inconclusive"
        assert point["reason_code"] == "budget_limited"
        assert "max_requests" in report.limits_reached
        c = config()
        c.max_duration_seconds = 0.05
        report = await runner.run_suite(c)
        point = next(ch for ch in report.checks if ch.id == "load").metrics["points"][0]
        assert point["cut_short"] and point["status"] == "inconclusive"
        assert "max_duration_seconds" in report.limits_reached

    run_virtual(monkeypatch, scenario())


async def test_stream_interference_trigger_and_matching_compare_completion_times(monkeypatch):
    c = config()
    c.load_test.workloads.combinations.enabled = False
    c.load_test.workloads.interference.enabled = True
    c.load_test.patterns.concurrent.levels = [2]
    c.load_test.schedule.duration_seconds = 0.08
    run, client = _Run(c, None, None), Client((0.008,))
    observation = await execute(run, c.targets[0], client)
    evidence = observation["points"][0]["interference"]
    assert evidence["triggered"] > 0
    assert evidence["probe"]["matched_count"] > 0
    assert evidence["matched_measurement_windows"]
    if evidence["baseline"]["matched_count"]:
        assert evidence["slowdown"] == pytest.approx(
            evidence["probe"]["completion_median_ms"] / evidence["baseline"]["completion_median_ms"]
        )


def test_interference_slowdown_fails_and_missing_overlap_cannot_pass():
    from giraffe.load_test import interference_measurements

    a, b, probe = record(), record(), record()
    for r, phase in ((a, "baseline"), (b, "probe")):
        r.load_point.update(role="short_stream", phase=phase)
        r.answer_chunks = 5
        r.first_output_ms = 1
        r.last_output_ms = r.stream_end_ms = 10
    a.id = "baseline"
    b.id = "short"
    probe.id = "probe"
    a.elapsed_ms = 10
    b.elapsed_ms = 30
    a.timing_start_ms = 0
    b.timing_start_ms = 100
    probe.timing_start_ms = 102
    probe.first_output_ms = 3
    probe.input_tokens = 2048
    probe.load_point.update(role="probe", phase="probe", shape="long_short")
    evidence = interference_measurements(
        [a, b, probe],
        [
            {"phase": "baseline", "sending_start_ms": 0},
            {"phase": "probe", "sending_start_ms": 100, "triggered": 1},
        ],
    )
    assert evidence["slowdown"] == 3
    assert evidence["baseline"]["matched_count"] == evidence["probe"]["matched_count"] == 1
    assert evidence["actual_overlap_request_ids"] == ["short"]

    from giraffe.load_test import assess_point

    c = config()
    c.load_test.workloads.combinations.enabled = False
    c.load_test.workloads.interference.enabled = True
    c.load_test.patterns.concurrent.levels = [2]
    run = _Run(c, None, None)
    run.records = [a, b, probe]
    a.dispatch_ms, a.completed_ms = 0, 10
    b.dispatch_ms, b.completed_ms = 100, 130
    probe.dispatch_ms, probe.completed_ms = 102, 122
    point = load_points(c.load_test)[0]
    point.update(
        cut_short=False,
        sending_start_ms=0,
        sending_end_ms=110,
        delivered_window_seconds=0.02,
        observation_seconds=0.04,
        measurement_windows=[
            {"phase": "baseline", "sending_start_ms": 0, "sending_end_ms": 10},
            {"phase": "probe", "sending_start_ms": 100, "sending_end_ms": 110, "triggered": 1},
        ],
    )
    assess_point(run, c.targets[0], c.load_test, point, run.records)
    assert point["status"] == "fail" and "slowdown" in point["reason"]
    point["measurement_windows"][1]["triggered"] = 0
    assess_point(run, c.targets[0], c.load_test, point, run.records)
    assert point["status"] == "inconclusive"


def test_client_delay_qualification_uses_real_timing_health():

    c = config()
    c.load_test.pass_criteria.max_completion_ms = 10
    r = record()
    r.elapsed_ms = r.completed_ms = 200
    run = SimpleNamespace(
        records=[r],
        max_lag_ms=0,
        timing_health=SimpleNamespace(
            snapshot=lambda: {
                "schema_version": 1,
                "windows": [{"start_ms": 0, "end_ms": 200, "lag_ms": 150}],
                "overflow_window": None,
            }
        ),
    )
    p = load_points(c.load_test)[0]
    p.update(
        load_qualified=True, cut_short=False, delivered_window_seconds=1, observation_seconds=1
    )
    g = measurements(run, c.targets[0], c.load_test, p, [r], "short_short")
    assert score_group(c.load_test, p, g, [r])["reason_code"] == "client_delay"


def test_saved_questions_and_scoring_are_used_without_silent_prompt_replacement(monkeypatch):
    async def virtual_body():
        v = values()
        v.update(
            request_source="request_pack",
            request_pack={
                "version": 1,
                "cases": [
                    {
                        "fixture_id": "mine",
                        "messages": [{"role": "user", "content": "My original saved question"}],
                        "scorer": "exact",
                        "expected": "K7P4",
                        "max_tokens": 24,
                    }
                ],
            },
        )
        c = RunConfig.model_validate(v)
        c.load_test.schedule.duration_seconds = 0.02
        run, client = _Run(c, None, None), Client()
        observation = await execute(run, c.targets[0], client)
        assert client.specs and all(
            s.messages[0]["content"] == "My original saved question" for s in client.specs
        )
        assert all(s.max_tokens == 24 and s.scorer == "exact" for s in client.specs)
        assert observation["workload_source"] == "request_pack" and not observation["calibrations"]
        assert "load_calibration" not in [r["id"] for r in request_plan(c)["rows"]]

    run_load_virtual(monkeypatch, virtual_body())


def test_all_shapes_mixed_and_stress_expand_as_separate_workloads():
    from giraffe.models import SHAPES

    c = config()
    c.load_test.workloads.combinations.selected = list(SHAPES)
    c.load_test.workloads.mixed.enabled = True
    c.load_test.workloads.stress.enabled = True
    c.load_test.workloads.stress.cases = ["long_short", "short_long", "long_long"]
    c.load_test.patterns.constant.enabled = c.load_test.patterns.poisson.enabled = True
    c.load_test.patterns.bursts.enabled = True
    c.load_test.patterns.bursts.first_seconds = 0
    c.load_test.patterns.rates = [1]
    points = load_points(c.load_test)
    assert len(points) == (9 + 1 + 3) * 3
    assert [p["type"] for p in points[:27]] == ["combinations"] * 27
    assert sum(p["type"] == "mixed" for p in points) == 3


def test_known_context_does_not_size_profile_from_client():
    v = values()
    v["context_limit"] = 128
    assert RunConfig.model_validate(v).load_test.profile.long.input_tokens == 2048
    v["targets"] = [{**TARGET, "deployment": {"serving": {"context_limit": 100}}}]
    c = RunConfig.model_validate(v)
    warning, = [w for w in request_plan(c)["load_warnings"]
                if w.get("kind") == "context_window_exceeded"]
    assert "load_test.profile.short.input_tokens" in warning["fields"]
    assert "configured context window is 100 tokens" in warning["msg"]
    assert not warning.get("blocking")


def test_accepted_timeout_can_exceed_response_limit_even_when_errors_allowed():
    c = config()
    c.load_test.pass_criteria.max_error_percent = 100
    c.load_test.pass_criteria.max_completion_ms = 10
    r = record()
    r.status, r.valid, r.http_status, r.elapsed_ms = "timeout", False, 200, 200
    p, g = group_fixture(c, [r])
    assert score_group(c.load_test, p, g, [r])["reason_code"] == "timing"


def test_active_request_finishes_inside_allowance_without_cancellation(monkeypatch):
    async def virtual_body():
        c = config()
        c.load_test.schedule.duration_seconds = 0.01
        run, client = _Run(c, None, None), Client((0.015,))
        obs = await execute(run, c.targets[0], client)
        group = obs["points"][0]["groups"][0]
        assert group["completed_during_finish"] == 1
        assert group["cancelled"] == 0
        assert group["throughput_window_seconds"] > 0.01
        assert group["completed_requests_per_second"] == pytest.approx(
            1 / group["throughput_window_seconds"]
        )

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize("pattern", ["concurrent", "constant"])
def test_load_observation_ends_with_drain_transition(monkeypatch, pattern):
    from giraffe.traffic import ScheduleObservation

    finish = ScheduleObservation.finish

    def finish_with_delay(self, when):
        finish(self, when)
        # Bookkeeping after drain should not extend the measurement window.
        asyncio.get_running_loop().now += .025

    monkeypatch.setattr(ScheduleObservation, "finish", finish_with_delay)

    async def virtual_body():
        c = config()
        c.load_test.patterns.concurrent.enabled = pattern == "concurrent"
        c.load_test.patterns.constant.enabled = pattern == "constant"
        c.load_test.patterns.rates = [1]
        run, client = _Run(c, None, None), Client((1.1,))
        obs = await execute(run, c.targets[0], client)
        point, = obs["points"]
        sending, drain = run.observations["local"]["schedule_transitions"]
        assert len(client.started) == len(client.finished) == 1
        assert point["delivered_window_seconds"] == pytest.approx(1)
        assert point["observation_seconds"] == pytest.approx(
            (drain["end_ms"] - sending["start_ms"]) / 1000
        )
        assert point["drain_seconds"] == pytest.approx(
            (drain["end_ms"] - drain["start_ms"]) / 1000
        )

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize("run_deadline", [None, .75])
def test_late_load_arrival_wakeup_records_the_sending_cutoff(monkeypatch, run_deadline):
    from giraffe.load_test import arrival_window

    async def virtual_body():
        c = config()
        c.load_test.patterns.concurrent.enabled = False
        c.load_test.patterns.constant.enabled = True
        c.load_test.patterns.rates = [1]
        if run_deadline is not None:
            c.max_duration_seconds = run_deadline
        run, client = _Run(c, None, None), Client((.1,))
        t, = c.targets
        point, = load_points(c.load_test)
        loop = asyncio.get_running_loop()

        def stall_scheduler():
            loop.now += 1

        loop.call_later(.25, stall_scheduler)
        calibration = {("short", "short_answer"): {"filler_chars": 400}}
        records = await arrival_window(run, t, client, c.load_test, point, calibration)
        sending, drain = run.observations["local"]["schedule_transitions"]
        assert len(records) == len(client.started) == 1
        assert point["cut_short"] == (run_deadline is not None)
        assert point["delivered_window_seconds"] == pytest.approx(run_deadline or 1)
        assert point["sending_end_ms"] == pytest.approx(sending["end_ms"])
        assert drain["start_ms"] == sending["end_ms"]
        assert point["observation_seconds"] == pytest.approx(1.25)

    run_load_virtual(monkeypatch, virtual_body())


def test_defaults_follow_mock_except_the_smaller_default_schedule():
    c = RunConfig(targets=[TARGET], checks=["load"])
    cfg = c.load_test
    assert [
        cfg.profile.short.output_tokens,
        cfg.profile.medium.output_tokens,
        cfg.profile.long.output_tokens,
    ] == [64, 256, 512]
    assert cfg.request_timeout_seconds == 300
    assert cfg.pass_criteria.max_first_answer_ms == 2000
    assert cfg.pass_criteria.max_completion_ms == 30000
    assert cfg.patterns.concurrent.levels == [1, 4]
    assert cfg.patterns.rates == [1, 2]
    assert cfg.schedule.duration_seconds == 15
    assert not hasattr(cfg.schedule, "finish_seconds")
    assert load_time_plan(cfg)["scheduled_tests"] == 12
    assert load_time_plan(cfg)["time_with_allowances_seconds"] == 180 + 12 * cfg.request_timeout_seconds


def test_explicit_parallel_endpoint_concurrency_must_fit_shared_run_ceiling():
    v = values()
    v.update(targets=[TARGET, {**TARGET, "name": "second"}], overlap_models=True, concurrency=4)
    v["load_test"]["patterns"]["concurrent"]["levels"] = [4]
    with pytest.raises(ValidationError) as exc:
        RunConfig.model_validate(v)
    assert "concurrency" in configuration_errors(exc.value.errors(), v)[0]["fields"]


def test_repeated_cancellation_preserves_partial_window_records_and_slots(monkeypatch):
    async def virtual_body():
        class SlowCleanup(Client):
            async def execute(self, spec, first_output_event=None):
                try:
                    return await super().execute(spec, first_output_event)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.01)
                    raise

        c = config()
        c.load_test.schedule.duration_seconds = 0.1
        run, client = _Run(c, None, None), SlowCleanup((0.2,))
        task = asyncio.create_task(execute(run, c.targets[0], client))
        await asyncio.sleep(0.006)
        task.cancel()
        await asyncio.sleep(0.001)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        check = result(run, c.targets[0])
        point = check.metrics["points"][0]
        assert point["cancelled"] == 1
        assert point["delivered_window_seconds"] > 0
        assert point["cut_short"] and point["status"] == "inconclusive"
        sending, drain = run.observations["local"]["schedule_transitions"]
        assert sending["end_ms"] == point["sending_end_ms"]
        assert drain["start_ms"] == sending["end_ms"]
        assert drain["end_ms"] >= drain["start_ms"]
        assert drain["intended_concurrency"] == 0
        assert run.slots.qsize() == run.slots.maxsize

    run_load_virtual(monkeypatch, virtual_body())


def test_cancelling_concurrent_load_during_drain_preserves_sending_end(monkeypatch):
    from giraffe.load_test import concurrent_window
    from giraffe.traffic import ScheduleObservation

    async def virtual_body():
        drain_started = asyncio.Event()
        begin_drain = ScheduleObservation.begin_drain

        def notify_drain(self, when):
            begin_drain(self, when)
            drain_started.set()

        monkeypatch.setattr(ScheduleObservation, "begin_drain", notify_drain)
        c = config()
        run, client = _Run(c, None, None), Client((.2,))
        t, = c.targets
        point, = load_points(c.load_test)
        point.update(request_allowance=1, budget_start=0)
        calibration = {("short", "short_answer"): {"filler_chars": 400}}
        task = asyncio.create_task(concurrent_window(run, t, client, c.load_test, point, calibration))
        await drain_started.wait()
        await asyncio.sleep(.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        sending, drain = run.observations["local"]["schedule_transitions"]
        window, = point["measurement_windows"]
        assert len(client.started) == 1
        assert window["cut_short"]
        assert window["window_reason"] == "execution cancelled"
        assert window["sending_end_ms"] == sending["end_ms"] == drain["start_ms"]
        assert window["drain_seconds"] == pytest.approx(
            (drain["end_ms"] - drain["start_ms"]) / 1000
        )
        assert run.slots.qsize() == run.slots.maxsize

    run_load_virtual(monkeypatch, virtual_body())


# Fake inference clients in this module use the matching local tokenizer.


@pytest.mark.parametrize("minimum,extended", [(5, True), (3, False)])
def test_concurrent_window_extends_until_minimum_requests_start(minimum, extended, tmp_path, capsys, monkeypatch):
    from tests.virtual_clock import run_virtual

    monkeypatch.setattr("tests.test_load_test_phase_a.time", seam_time())
    c = config()
    c.load_test.pass_criteria.min_valid_responses = minimum
    client = Client((0.3,))

    async def scenario():
        # The run deadline starts on the virtual clock, not before the loop.
        run = _Run(c, None, None)
        return run, await execute(run, c.targets[0], client)

    run, obs = run_virtual(monkeypatch, scenario())
    point, = obs["points"]
    assert len(client.started) == (5 if extended else 4)
    assert point["status"] == "pass"
    if extended:
        extension = point["window_extension"]
        assert extension["configured_seconds"] == 1
        assert extension["sending_seconds"] > 1
        assert extension["reason"] == "min_valid_responses"
        note = (f"Sending continued {extension['sending_seconds'] - 1:.1f} s past the 1 s "
                f"window so {minimum} requests could start.")
        assert note in point["reason"]
        condition, = (row for row in run.conditions.values() if row.get("load_point_result"))
        assert note in condition["reason"]
        from giraffe.cli import _print_result
        from giraffe.models import RunReport

        report = RunReport(run_id="extended", started_at="now", finished_at="now", overall="pass",
                           manifest={}, requests=run.records, checks=[result(run, c.targets[0])],
                           conditions=list(run.conditions.values()), performance={"available_targets": []})
        saved = RunReport.model_validate_json(report.model_dump_json())
        assert any(note in (row.get("reason") or "") for row in saved.conditions)
        _print_result(saved, tmp_path / "report.json", None, {})
        assert note in " ".join(capsys.readouterr().out.split())
        sending, drain = run.observations["local"]["schedule_transitions"]
        assert sending["end_ms"] == point["sending_end_ms"] == drain["start_ms"]
        assert sending["end_ms"] == pytest.approx(max(r.dispatch_ms for r in run.records), abs=2)
    else:
        assert "window_extension" not in point


def test_concurrent_extension_respects_maximum_duration(monkeypatch):
    from tests.virtual_clock import run_virtual

    monkeypatch.setattr("tests.test_load_test_phase_a.time", seam_time())
    c = config()
    c.max_duration_seconds = 1.1
    c.load_test.pass_criteria.min_valid_responses = 5
    client = Client((0.3,))

    async def scenario():
        # The run deadline starts on the virtual clock, not before the loop.
        run = _Run(c, None, None)
        return run, await execute(run, c.targets[0], client)

    run, obs = run_virtual(monkeypatch, scenario())
    point, = obs["points"]
    assert len(client.started) == 4
    assert point["status"] == "inconclusive"
    assert 1 < point["window_extension"]["sending_seconds"] <= 1.1
    assert "It stopped early:" in point["reason"]
    assert "overall run deadline reached" in point["reason"]


@pytest.mark.parametrize("phase", [None, "baseline", "control", "probe"])
def test_mixed_and_interference_windows_never_extend(phase, monkeypatch):
    async def virtual_body():
        from giraffe import load_test
        from giraffe.models import RequestSpec

        c = config()
        c.load_test.schedule.duration_seconds = .05
        c.load_test.pass_criteria.min_valid_responses = 5
        run, client = _Run(c, None, None), Client((.03,))
        point, = load_points(c.load_test)
        point.update(type="interference" if phase else "mixed", level=2 if phase else 1, budget_start=0)

        def build(*args, **kwargs):
            return RequestSpec(fixture_id="short", scenario=point["id"] + ("." + phase if phase else ""),
                               check_ids=["load"], messages=[{"role": "user", "content": "x"}],
                               max_tokens=32, load_point=dict(point))

        monkeypatch.setattr(load_test, "build_spec", build)
        await load_test.concurrent_window(run, c.targets[0], client, c.load_test, point, {}, phase=phase)
        assert "window_extension" not in point
        assert point["delivered_window_seconds"] == pytest.approx(.05)

    run_load_virtual(monkeypatch, virtual_body())


def test_extension_counts_failed_dispatches_without_claiming_valid_samples(monkeypatch):
    async def virtual_body():
        c = config()
        c.load_test.schedule.duration_seconds = .05
        c.load_test.pass_criteria.min_valid_responses = 5
        c.load_test.pass_criteria.max_error_percent = 100

        class FailingClient(Client):
            async def execute(self, *args, **kwargs):
                record = await super().execute(*args, **kwargs)
                record.status, record.valid = "failed", False
                return record

        run, client = _Run(c, None, None), FailingClient((.03,))
        obs = await execute(run, c.targets[0], client)
        point, = obs["points"]
        assert len(client.started) == 5
        assert point["valid"] == 0
        assert point["status"] == "inconclusive"
        assert point["window_extension"]["sending_seconds"] > .05

    run_load_virtual(monkeypatch, virtual_body())


def test_extension_refreshes_slot_admission_deadline(monkeypatch):
    async def virtual_body():
        c = config()
        c.load_test.schedule.duration_seconds = .05
        c.load_test.pass_criteria.min_valid_responses = 2
        run, client = _Run(c, None, None), Client((.03,))
        await run.slots.get()

        async def release():
            await asyncio.sleep(.08)
            run.release_slot()

        release_task = asyncio.create_task(release())
        obs = await execute(run, c.targets[0], client)
        await release_task
        point, = obs["points"]
        assert len(client.started) == 2
        assert point["window_extension"]["sending_seconds"] >= .1
        assert point["status"] == "pass"

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize("stop", ["budget", "user", "point_allowance"])
def test_extension_honors_existing_stops(stop, monkeypatch):
    async def virtual_body():
        from giraffe import load_test

        c = config()
        c.load_test.schedule.duration_seconds = .05
        c.load_test.pass_criteria.min_valid_responses = 5
        if stop == "budget":
            c.max_requests = 3
        run = _Run(c, None, None)

        class StoppingClient(Client):
            async def execute(self, *args, **kwargs):
                record = await super().execute(*args, **kwargs)
                if stop == "user" and len(self.started) == 3:
                    run.stop.set()
                return record

        if stop == "point_allowance":
            original = load_test.concurrent_window

            async def limited(*args, **kwargs):
                args[4]["request_allowance"] = 3
                return await original(*args, **kwargs)

            monkeypatch.setattr(load_test, "concurrent_window", limited)
        client = StoppingClient((.03,))
        obs = await execute(run, c.targets[0], client)
        point, = obs["points"]
        assert len(client.started) == 3
        assert point["status"] == "inconclusive"
        assert point["cut_short"]
        assert point["window_extension"]["sending_seconds"] > .05
        assert f"It stopped early: {point['window_reason']}." in point["reason"]

    run_load_virtual(monkeypatch, virtual_body())


@pytest.mark.parametrize("field,code", [("blocked", "context_exceeded"),
                                       ("execution_error", "internal_error")])
def test_preparation_failure_preserves_blocked_load_group_and_point(field, code):
    from giraffe.load_test import assess_point

    c = config()
    rows = [record(), record().model_copy(update={
        "id": "local", "status": "failed", "valid": False, "score": None,
        "not_dispatched": True, "dispatch_ms": None})]
    p, group = group_fixture(c, rows)
    p[field] = "Original blocking explanation."
    score_group(c.load_test, p, group, rows)
    assert group["status"] == "blocked"
    assert group["reason_code"] == code
    assert group["reason"] == p[field]
    assess_point(SimpleNamespace(config=c, records=rows, max_lag_ms=0), c.targets[0], c.load_test, p, rows)
    assert p["status"] == "blocked"
    assert p["reason_code"] == code
    assert p["reason"] == "Original blocking explanation."


def test_performance_stage_throughput_matches_the_load_table_group():
    # Issue 195: both views measure a load point as the work dispatched while it
    # was sending, over sending plus its own drain, on the same records.
    from giraffe.models import RunReport
    from giraffe.performance import build_performance

    c = config()
    p = load_points(c.load_test)[0]
    timings = [(0, 400), (100, 700), (500, 1300), (900, 1800)]
    records = [record().model_copy(update={
        "id": f"r{index}", "scenario": p["id"], "condition_id": p["id"], "dispatch_ms": left, "completed_ms": right,
        "elapsed_ms": right - left, "output_tokens": 10 + index, "completion_tokens": 10 + index,
        "load_point": {"point_id": p["id"], "shape": "short_short", "pattern": "concurrent", "level": 1}})
        for index, (left, right) in enumerate(timings)]
    p.update(sending_start_ms=0, sending_end_ms=1000, delivered_window_seconds=1, observation_seconds=2,
             cut_short=False, load_qualified=True)
    group = measurements(SimpleNamespace(records=records, max_lag_ms=0), c.targets[0], c.load_test, p, records, "short_short")
    report = RunReport(run_id="cross-view", started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:05Z",
        overall="inconclusive", manifest={"config": c.model_dump(mode="json")}, requests=records,
        observations={"targets": {"local": {"schedule_transitions": [
            dict(stage_id=p["id"], check_id="load", kind="concurrency", start_ms=0, end_ms=1000, intended_concurrency=1),
            dict(stage_id=p["id"] + ".drain", check_id="load", kind="drain", start_ms=1000, end_ms=2000, intended_concurrency=0)]}}})
    stage, = [window for window in build_performance(report)["targets"][0]["windows"] if window["id"].startswith("stage:0:")]
    metrics = build_performance(report, window=stage["id"])["targets"][0]["summaries"][stage["id"]]["metrics"]
    assert group["completed_during_finish"] == 2
    assert metrics["output_throughput"]["value"] == pytest.approx(group["aggregate_output_tokens_per_second"])
    assert metrics["request_throughput"]["value"] == pytest.approx(group["completed_requests_per_second"])
