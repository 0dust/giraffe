"""Finite user offers reconcile independently from endpoint attempts."""
import asyncio

import httpx
import pytest

from giraffe import runner
from giraffe.multi_user import execute, result
from tests.test_multi_user import settings
from tests.test_multi_user_scenarios import PROFILE
from tests.test_review26_phase4_accuracy import run_virtual
from tests.test_runner import FakeClient

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def arrival_settings(**changes):
    return settings(levels=[2], scenarios=["arrivals"], duration_seconds=.2, profile=PROFILE,
        arrivals={"requests_per_second": 20, "activations": {"user-02": .1},
                  "bursts": [{"user_id": "user-01", "at_seconds": .05, "requests": 3}]}, **changes)


def test_preparation_failures_are_unissued_and_do_not_stop_peer_arrivals(monkeypatch):
    calls = []

    class PreparationClient(FakeClient):
        _supports_dispatch_guard = True

        async def execute(self, spec, *, _before_send, **kwargs):
            uid = spec.workload["user_id"]
            calls.append(uid)
            if uid == "user-01":
                assert calls.count(uid) == 1, "preparation failure was retried"
                raise ValueError("secret-sk-123")
            _before_send()
            return await super().execute(spec, **kwargs)

    async def scenario():
        cfg = arrival_settings()
        state = runner._Run(cfg, None, None)
        target = cfg.targets[0]
        await execute(state, target, PreparationClient(target, cfg))
        window, = state.observations[target.name]["multi_user"]["windows"]
        accounting = window["offer_accounting"]
        assert accounting == {"planned": 9, "offered": 9, "dispatched": 2,
            "dropped_local": 0, "dropped_late": 0, "unissued": 7, "not_offered": 0}
        assert state.budget_used == state.attempted == 2
        assert state.errors == 1
        assert len(state.records) == 3
        failed, = [record for record in state.records if record.status == "failed"]
        assert failed.dispatch_ms is None
        assert failed.outcome == "not_dispatched"
        assert failed.error == "request could not be prepared (ValueError)"
        assert window["users"][0]["stop_reason"] == "request could not be prepared"
        assert all(offer["outcome"] == "unissued" for offer in window["offers"]
                   if offer["user_id"] == "user-01")
        assert [user["dispatched_count"] for user in window["users"]] == [0, 2]
        assert sum(offer["dispatched"] for offer in window["offers"]) == 2
        assert not next(offer for offer in window["offers"] if offer["request_id"] == failed.id)["dispatched"]
        assert window["dispatched_requests_per_second"] == pytest.approx(2 / window["duration_seconds"])
        check = result(state, target)
        assert check.status == "inconclusive"
        assert check.metrics["multi_user"]["worst_user"]["user_id"] == "user-01"

    run_virtual(monkeypatch, scenario())


def test_preview_counts_offers_without_materializing_request_ledger(monkeypatch):
    from giraffe import multi_user
    from giraffe.planning import request_plan

    def unexpected(*args):
        pytest.fail("Setup preview must not allocate the execution offer ledger")
    monkeypatch.setattr(multi_user, "_offer_plan", unexpected)
    row = next(row for row in request_plan(arrival_settings())["rows"] if row["id"] == "multi_user_2")
    assert row["scheduled_offers"] == 9


def test_newcomer_steady_offer_at_half_open_end_is_not_scheduled(monkeypatch):
    from giraffe.planning import request_plan

    async def run():
        asyncio.get_running_loop().now = 10_000.0
        cfg = settings(levels=[2], scenarios=["arrivals"], duration_seconds=.33, profile=PROFILE,
                       arrivals={"requests_per_second": 10, "activations": {"user-02": .03}})
        row = next(row for row in request_plan(cfg)["rows"] if row["id"] == "multi_user_2")
        assert row["scheduled_offers"] == 7

        target = cfg.targets[0]
        state = runner._Run(cfg, None, None)
        await execute(state, target, FakeClient(target, cfg))
        window, = state.observations[target.name]["multi_user"]["windows"]
        assert window["offer_accounting"] == {"planned": 7, "offered": 7, "dispatched": 7,
            "dropped_local": 0, "dropped_late": 0, "unissued": 0, "not_offered": 0}
        assert [offer["offset_seconds"] for offer in window["offers"] if offer["user_id"] == "user-02"] == [
            .03, .13, .23,
        ]

    run_virtual(monkeypatch, run())


def test_rational_steady_offer_rounding_to_window_end_is_not_scheduled(monkeypatch):
    from giraffe.planning import request_plan

    async def run():
        cfg = settings(levels=[1], scenarios=["arrivals"], duration_seconds=3, profile=PROFILE,
                       arrivals={"requests_per_second": 7 / 3})
        row = next(row for row in request_plan(cfg)["rows"] if row["id"] == "multi_user_1")
        assert row["scheduled_offers"] == 7

        target = cfg.targets[0]
        state = runner._Run(cfg, None, None)
        await execute(state, target, FakeClient(target, cfg))
        window, = state.observations[target.name]["multi_user"]["windows"]
        assert window["offer_accounting"] == {"planned": 7, "offered": 7, "dispatched": 7,
            "dropped_local": 0, "dropped_late": 0, "unissued": 0, "not_offered": 0}
        assert all(offer["offset_seconds"] < 3 for offer in window["offers"])

    run_virtual(monkeypatch, run())


@pytest.mark.parametrize("start, spacing, end, longer", [
    (.01, .03, .07, .07000000000000002),
    (.1, .09999999999999999, .3, .30000000000000004),
])
def test_burst_offer_at_half_open_end_is_invalid(start, spacing, end, longer):
    from pydantic import ValidationError

    from giraffe.multi_user import _planned_observation

    arrivals = {"bursts": [{"user_id": "user-01", "at_seconds": start, "requests": 3, "spacing_seconds": spacing}]}
    with pytest.raises(ValidationError, match="before the window end"):
        settings(levels=[1], scenarios=["arrivals"], duration_seconds=end, arrivals=arrivals)

    cfg = settings(levels=[1], scenarios=["arrivals"], duration_seconds=longer, arrivals=arrivals)
    window, = _planned_observation(cfg.multi_user)["windows"]
    offsets = [offer["offset_seconds"] for offer in window["offers"] if offer["origin"] == "burst"]
    assert len(offsets) == 3 and offsets[0] == start and offsets[-1] == end


def test_activation_adjusted_offer_bound_accepts_valid_plan():
    from giraffe.multi_user import _planned_observation

    cfg = settings(levels=[4], scenarios=["arrivals"], duration_seconds=1500, arrivals={
        "requests_per_second": 20, "activations": {f"user-0{i}": 1000 for i in range(2, 5)}})
    window, = _planned_observation(cfg.multi_user, include_offers=False)["windows"]
    assert window["scheduled_offers"] == 60000


def test_activation_adjusted_offer_bound_is_used_during_execution(monkeypatch):
    async def run():
        cfg = settings(levels=[2], scenarios=["arrivals"], duration_seconds=101, profile=PROFILE,
            arrivals={"requests_per_second": 1000, "activations": {"user-01": 100, "user-02": 100}}
        ).model_copy(update={"max_duration_seconds": 110})
        state = runner._Run(cfg, None, None)
        target = cfg.targets[0]
        await execute(state, target, FakeClient(target, cfg))
        window, = state.observations[target.name]["multi_user"]["windows"]
        accounting = window["offer_accounting"]
        assert accounting["planned"] == accounting["offered"] == 2000
        assert accounting["not_offered"] == 0
        assert accounting["dispatched"] == len(state.records) > 0
        assert accounting["dispatched"] + accounting["dropped_local"] == 2000
        assert {record.workload["user_id"] for record in state.records} == {"user-01", "user-02"}
        assert not window["cut_short"]

    run_virtual(monkeypatch, run())


def test_aggregate_offer_bound_rejects_large_plan_before_allocation(monkeypatch):
    from giraffe import multi_user
    from giraffe.models import RunConfig
    from pydantic import ValidationError

    monkeypatch.setattr(multi_user, "_offer_plan", lambda *args: pytest.fail("Validation allocated an offer ledger"))
    with pytest.raises(ValidationError, match="total scheduled offers"):
        RunConfig(targets=[{"name": "local", "url": "http://localhost/v1", "model": "test"}],
            checks=["multi_user"], max_requests=1, concurrency=32, multi_user={
                "scenarios": ["arrivals", "recovery"], "levels": list(range(2, 33)), "duration_seconds": 3.125,
                "arrivals": {"requests_per_second": 1000}, "recovery": {
                    "control_seconds": 6.25, "lighter_seconds": 6.25, "sustained_seconds": 3.125,
                    "lighter_requests_per_second": 500, "sustained_requests_per_second": 1000}})


def test_aggregate_offer_bound_counts_targets_and_accepts_exact_limit(monkeypatch):
    from giraffe import multi_user
    from giraffe.models import RunConfig
    from pydantic import ValidationError

    monkeypatch.setattr(multi_user, "_offer_plan", lambda *args: pytest.fail("Validation allocated an offer ledger"))
    target = {"url": "http://localhost/v1", "model": "test"}
    values = {"targets": [{**target, "name": str(i)} for i in range(2)], "checks": ["multi_user"],
        "max_requests": 1, "multi_user": {"scenarios": ["arrivals"], "levels": [2], "duration_seconds": 25,
                                         "warmup_seconds": 1, "arrivals": {"requests_per_second": 1000}}}
    cfg = RunConfig.model_validate(values)
    windows = multi_user._planned_observation(cfg.multi_user, include_offers=False)["windows"]
    assert sum(window.get("scheduled_offers", 0) for window in windows)*len(cfg.targets) == 100000
    values["targets"].append({**target, "name": "third"})
    with pytest.raises(ValidationError, match="total scheduled offers"):
        RunConfig.model_validate(values)


@pytest.mark.parametrize("case,expected", [
    ("equal", "pass"), ("unused_think_time", "pass"), ("slow", "fail"),
    ("late_work", "inconclusive"),
    ("newcomer", "inconclusive"), ("burst", "inconclusive"),
    ("unequal_local_drops", "inconclusive"), ("equal_local_drops", "inconclusive"),
    ("measure_only", "measured"),
])
def test_selected_arrival_fairness_controls_window_and_overall_verdict(case, expected):
    from giraffe.multi_user import _planned_observation, _offer_counts
    from giraffe.multi_user_metrics import summarize
    from tests.test_multi_user_metrics import record

    arrivals = {"requests_per_second": .4}
    if case == "newcomer":
        arrivals["activations"] = {"user-02": 1}
    elif case == "burst":
        arrivals["bursts"] = [{"user_id": "user-01", "at_seconds": 1, "requests": 1}]
    criteria = {"min_samples": 1, "max_throughput_ratio": 1.2}
    if case == "measure_only":
        criteria.update(max_throughput_ratio=None, max_error_percent=None)
    cfg = settings(levels=[2], scenarios=["arrivals"], duration_seconds=10, profile=PROFILE,
                   arrivals=arrivals, pass_criteria=criteria,
                   think_time_seconds={"values": [0, .2] if case == "unused_think_time" else [0]})
    source = _planned_observation(cfg.multi_user)
    window, = source["windows"]
    window.update(start_ms=0, end_ms=10000, planned_end_ms=10000, duration_seconds=10,
                  cut_short=False, reason=None)
    records = []
    for offer in window["offers"]:
        uid, start = offer["user_id"], offer["offset_seconds"]*1000
        if start > 0 and (case == "equal_local_drops" or case == "unequal_local_drops" and uid == "user-02"):
            offer.update(offered=True, outcome="dropped_local")
            continue
        late = case in {"slow", "late_work"} and uid == "user-02" and start > 0
        end = 11000 if late else start+1000
        request = record(uid, identity=f'request-{offer["index"]}', dispatch=start, end=end,
            tokens=16, input_tokens=64, requested_input_tokens=64, requested_output_tokens=16,
            requested_max_tokens=16, stream=True, answer_chunks=3, answer_reads=3,
            last_output_ms=end-start-100, stream_end_ms=end-start)
        request.workload.update(window_id=window["id"], scenario="arrivals", role="arrivals",
                                cohort=offer["cohort"])
        if case == "late_work" and late:
            request.completion_tokens, request.reasoning_tokens = 128, 112
        records.append(request)
        offer.update(offered=True, dispatched=True, outcome="dispatched", request_id=request.id)
    window["offer_accounting"] = _offer_counts(window["offers"])
    for user in window["users"]:
        own = [offer for offer in window["offers"] if offer["user_id"] == user["user_id"]]
        user.update(activated_ms=user["activation_seconds"]*1000, ready_count=len(own),
                    dispatched_count=sum(offer["dispatched"] for offer in own), offer_accounting=_offer_counts(own))
    summary = summarize(source, records)
    measured = summary["windows"][0]["fairness"]
    assert measured["status"] == expected
    assert measured["qualified"] == (case in {"equal", "unused_think_time", "slow", "measure_only"})
    if case in {"slow", "late_work"}:
        assert measured["ratio"] == 2.5
    if case == "late_work":
        assert any("total generation lengths" in reason for reason in measured["reasons"])
    if case in {"newcomer", "burst"}:
        assert any("arrival exposure or burst work differs" in reason for reason in measured["reasons"])
    if case.endswith("local_drops"):
        assert any("offer schedule" in reason for reason in measured["reasons"])
    assert summary["windows"][0]["status"] == summary["status"] == expected


@pytest.mark.parametrize("scenario", ["arrivals", "recovery"])
@pytest.mark.parametrize("default_slots", [4, 7])
def test_scheduled_users_run_with_omitted_global_concurrency(monkeypatch, scenario, default_slots):
    from giraffe.models import RunConfig, required_concurrency

    async def run():
        raw = settings(levels=[2], scenarios=[scenario], duration_seconds=.2, profile=PROFILE,
            arrivals={"requests_per_second": 10}, recovery={"control_seconds": .2,
                "sustained_seconds": .2, "lighter_seconds": .2,
                "sustained_requests_per_second": 10, "lighter_requests_per_second": 5}).model_dump()
        raw.pop("concurrency")
        raw["default_concurrency"] = default_slots
        cfg = RunConfig.model_validate(raw)
        assert cfg.concurrency is None
        assert required_concurrency(cfg)["by_check"]["multi_user"] == default_slots
        state = runner._Run(cfg, None, None)
        await execute(state, cfg.targets[0], FakeClient(cfg.targets[0], cfg))
        windows = state.observations["service"]["multi_user"]["windows"]
        assert all(w["offer_accounting"]["dispatched"] == len(w["offers"]) for w in windows)
        assert state.records and state.slots.qsize() == default_slots
    run_virtual(monkeypatch, run())


def test_other_check_transport_pool_does_not_raise_user_admission_limit(monkeypatch):
    from giraffe.models import RunConfig

    async def run():
        raw = settings(levels=[1], scenarios=["arrivals"], duration_seconds=.2, profile=PROFILE,
            arrivals={"requests_per_second": 1, "bursts": [
                {"user_id": "user-01", "at_seconds": 0, "requests": 8}]}).model_dump()
        raw.pop("concurrency")
        raw.update(default_concurrency=4, checks=["multi_user", "sessions"],
                   sessions={"sessions": 16, "concurrency": 16})
        cfg = RunConfig.model_validate(raw)
        state = runner._Run(cfg, None, None)
        assert state.max_connections == 16
        await execute(state, cfg.targets[0], FakeClient(cfg.targets[0], cfg))
        window, = state.observations["service"]["multi_user"]["windows"]
        assert window["peak_in_flight"] == 4
        assert window["offer_accounting"]["dispatched"] == 4
        assert window["offer_accounting"]["dropped_local"] == 5
        assert state.slots.qsize() == 16
    run_virtual(monkeypatch, run())


@pytest.mark.parametrize("ceiling", [None, 4])
def test_mixed_arrivals_and_closed_loop_keep_their_own_slot_requirements(
        monkeypatch, local_tokenizer, tmp_path, ceiling):
    import json

    from giraffe.models import RunConfig, required_concurrency

    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps([
        {"fixture_id": "fixture-a", "scorer": "none", "max_tokens": 2,
         "messages": [{"role": "user", "content": "x" * 256}]}
    ]))

    class Endpoint(FakeClient):
        delay = .08

    async def run():
        results = []
        for scenarios in (["repeated_requests"], ["arrivals", "repeated_requests"]):
            base = settings(levels=[8], scenarios=scenarios, duration_seconds=1, profile=PROFILE,
                            arrivals={"requests_per_second": 1},
                            pass_criteria={"min_output_tokens_per_second": 16})
            cfg = RunConfig.model_validate({**base.model_dump(mode="json"), "concurrency": ceiling,
                                           "default_concurrency": 4, "custom_fixtures": str(fixtures)})
            assert required_concurrency(cfg)["by_check"]["multi_user"] == 8
            report = await runner.run_suite(cfg)
            windows = next(check for check in report.checks if check.id == "multi_user").metrics["multi_user"]["windows"]
            if "arrivals" in scenarios:
                arrivals = windows[0]
                assert arrivals["max_in_flight"] == arrivals["peak_in_flight"] == 4
                assert arrivals["slot_limit_reached"] and arrivals["offer_accounting"]["dropped_local"] == 4
            results.append(windows[-1])
        for closed in results:
            assert closed["scenario"] == "repeated_requests"
            assert closed["status"] == ("pass" if ceiling is None else "fail")
            assert {user["output_tokens_per_second"] for user in closed["users"]} == {22 if ceiling is None else 12}

    monkeypatch.setattr(runner, "LLMClient", Endpoint)
    run_virtual(monkeypatch, run())


@pytest.mark.parametrize("budget", [None, 3])
def test_user_offers_reconcile_busy_slots_and_budget(monkeypatch, budget):
    async def run():
        cfg = arrival_settings().model_copy(update={"concurrency": 1, "max_requests": budget})
        state = runner._Run(cfg, None, None)
        await execute(state, cfg.targets[0], FakeClient(cfg.targets[0], cfg))
        window, = state.observations["service"]["multi_user"]["windows"]
        offers = window["offers"]
        assert len(offers) == 9
        accounting = window["offer_accounting"]
        assert accounting["planned"] == accounting["offered"] + accounting["not_offered"]
        assert accounting["offered"] == sum(accounting[k] for k in
            ("dispatched", "dropped_local", "dropped_late", "unissued"))
        assert accounting["dispatched"] == len(state.records)
        assert accounting["dropped_local"] > 0
        assert all(o["user_id"] and o["cohort"] for o in offers)
        assert all(o["offset_seconds"] >= .1 for o in offers if o["user_id"] == "user-02")
        assert state.slots.qsize() == 1
        if budget:
            assert accounting["offered"] == budget and accounting["not_offered"] == 6
        assert result(state, cfg.targets[0]).metrics["multi_user"]["windows"][0]["fairness"]["status"] != "pass"
    run_virtual(monkeypatch, run())


def test_arrival_schedule_reports_steady_activation_stages_and_burst_offers(monkeypatch):
    from giraffe.models import RunReport
    from giraffe.performance import build_performance

    async def run():
        cfg = arrival_settings().model_copy(update={"concurrency": 8})
        state = runner._Run(cfg, None, None)
        target = cfg.targets[0]
        await execute(state, target, FakeClient(target, cfg))
        observation = state.observations[target.name]
        first, second, drain = observation["schedule_transitions"]
        assert first["end_ms"] == second["start_ms"]
        assert first["end_ms"] - first["start_ms"] == pytest.approx(100)
        assert second["end_ms"] - second["start_ms"] == pytest.approx(100)
        assert [first["intended_rate_rps"], second["intended_rate_rps"]] == [20, 40]
        assert drain["kind"] == "drain"
        assert all(row.traffic_rate_rps is None for row in state.records)
        check = result(state, target)
        window, = check.metrics["multi_user"]["windows"]
        assert window["scheduled_offers"] == 9
        assert window["planned_requests_per_second"] == 45
        assert window["burst_offer_accounting"]["planned"] == 3
        assert window["burst_offer_accounting"]["dispatched"] == 3

        report = RunReport(run_id="arrivals", suite_version="test", overall=check.status,
                           started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:01Z",
                           manifest={"config": cfg.model_dump(mode="json")}, requests=state.records,
                           checks=[check], observations={"targets": {target.name: observation}})
        view = build_performance(report)["targets"][0]
        metrics = view["summaries"][view["default_window"]]["metrics"]
        assert metrics["offered_rate"]["value"] == [20, 40]
        assert metrics["offered_rate"]["label"] == "Scheduled steady arrival rate"
        # Both activation steps share one drain, so they are one stage: its offers
        # ledger covers every offer scheduled while it was sending.
        stage, = [entry for entry in view["windows"] if entry["kind"] == "stage"]
        assert stage["label"] == "20 requests/s → 40 requests/s"
        assert (stage["start_ms"], stage["sending_end_ms"], stage["end_ms"]) == (first["start_ms"], second["end_ms"], drain["end_ms"])
        stage_metrics = build_performance(report, window=stage["id"])["targets"][0]["summaries"][stage["id"]]["metrics"]
        assert stage_metrics["drops"]["value"][0]["planned"] == window["scheduled_offers"] == 9

    run_virtual(monkeypatch, run())


def test_http_single_user_burst_overlaps_under_global_cap(monkeypatch):
    from giraffe.client import LLMClient
    from giraffe.models import Target, required_concurrency
    from tests.sim_endpoint import SimEndpoint

    async def run(endpoint):
        cfg = settings(levels=[1], scenarios=["arrivals"], duration_seconds=.5, profile=PROFILE,
            arrivals={"requests_per_second": 1, "bursts": [
                {"user_id": "user-01", "at_seconds": .1, "requests": 3}]}).model_copy(update={
                    "concurrency": 3, "targets": [Target(name="service", model="fake-model", url=endpoint.url)]})
        assert required_concurrency(cfg)["by_check"]["multi_user"] >= 3
        state = runner._Run(cfg, None, None)
        async with LLMClient(cfg.targets[0], cfg, max_connections=3) as client:
            await execute(state, cfg.targets[0], client)
        assert 2 <= endpoint.peak_active <= 3
        window, = state.observations["service"]["multi_user"]["windows"]
        observed_peak = max(sum(record.dispatch_ms <= start.dispatch_ms < record.completed_ms
                                for record in state.records) for start in state.records)
        assert 2 <= window["peak_in_flight"] == observed_peak <= 3
        assert window["offer_accounting"]["planned"] == 4
        assert sum(window["offer_accounting"][key] for key in
                   ("dispatched", "dropped_local", "dropped_late", "unissued", "not_offered")) == 4
        assert {r.workload["user_id"] for r in state.records} == {"user-01"}
        assert len({r.workload["request_sequence"] for r in state.records}) == len(state.records)
        assert all(r.workload["ready_ms"] == r.workload["scheduled_ms"] for r in state.records)
        assert all(r.workload["ready_ms"] >= window["start_ms"] for r in state.records)
        # Virtual time dispatches a burst at the same instant; overlap still needs a distinct request in flight.
        assert any(a is not b and a.dispatch_ms <= b.dispatch_ms < a.completed_ms
                   for a in state.records for b in state.records)
    async def scenario():
        with SimEndpoint(first_token_delay=.05, chunk_delay=.03) as endpoint:
            await run(endpoint)

    run_virtual(monkeypatch, scenario())


def test_generator_stall_discards_due_user_offers_without_catchup(monkeypatch):
    async def run():
        cfg = settings(levels=[2], scenarios=["arrivals"], duration_seconds=.5, profile=PROFILE,
                       arrivals={"requests_per_second": 20})
        state = runner._Run(cfg, None, None)
        reserve = state.reserve_offer
        count = 0
        def delayed(target):
            nonlocal count
            count += 1
            if count == 3:
                asyncio.get_running_loop().now += .2
            return reserve(target)
        state.reserve_offer = delayed
        await execute(state, cfg.targets[0], FakeClient(cfg.targets[0], cfg))
        window, = state.observations["service"]["multi_user"]["windows"]
        assert window["offer_accounting"]["dropped_late"] == 10
        assert window["offer_accounting"]["not_offered"] == 0
        assert not any(.05 <= o["offset_seconds"] <= .25 and o["dispatched"] for o in window["offers"])
        assert window["scheduler_stalls"]
        assert all(o["user_id"] in {"user-01", "user-02"} for o in window["offers"])
    run_virtual(monkeypatch, run())


def test_reserved_offer_without_http_dispatch_is_unissued(monkeypatch):
    async def run():
        cfg = settings(levels=[1], scenarios=["arrivals"], duration_seconds=.2, profile=PROFILE,
                       arrivals={"requests_per_second": 5})
        state = runner._Run(cfg, None, None)
        async def never_sent(*args, **kwargs):
            return None
        state.request = never_sent
        await execute(state, cfg.targets[0], FakeClient(cfg.targets[0], cfg))
        window, = state.observations["service"]["multi_user"]["windows"]
        assert window["offer_accounting"] == {"planned": 1, "offered": 1, "dispatched": 0,
            "dropped_local": 0, "dropped_late": 0, "unissued": 1, "not_offered": 0}
        assert not state.records
        assert state.slots.qsize() == 5
    run_virtual(monkeypatch, run())


def test_http_interrupt_retains_partial_offers_and_future_recovery_phases():
    from giraffe.client import LLMClient
    from giraffe.models import Target
    from tests.fake_endpoint import FakeEndpoint
    async def run(endpoint):
        cfg = settings(levels=[2], scenarios=["arrivals", "recovery"], duration_seconds=3, profile=PROFILE,
            arrivals={"requests_per_second": 2}).model_copy(update={
                "targets": [Target(name="service", model="fake-model", url=endpoint.url)]})
        state = runner._Run(cfg, None, None)
        async with LLMClient(cfg.targets[0], cfg, max_connections=5) as client:
            task = asyncio.create_task(execute(state, cfg.targets[0], client))
            async with asyncio.timeout(3):
                while len(endpoint.requests) < 2:
                    await asyncio.sleep(.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        windows = state.observations["service"]["multi_user"]["windows"]
        assert windows[0]["cut_short"] and windows[0]["offer_accounting"]["dispatched"] == 2
        assert windows[0]["offer_accounting"]["not_offered"] == 10
        assert len(state.records) == len({r.id for r in state.records}) == 2
        assert all(w["start_ms"] is None and w["offer_accounting"]["not_offered"] > 0 for w in windows[1:])
        assert state.slots.qsize() == 5
    with FakeEndpoint(first_token_delay=.5) as endpoint:
        asyncio.run(run(endpoint))


@pytest.mark.parametrize("changes", [
    {"activations": {"user-03": .1}}, {"activations": {"user-02": .2}},
    {"bursts": [{"user_id": "user-01", "at_seconds": .1, "requests": 3, "spacing_seconds": .1}]},
])
def test_invalid_user_or_out_of_window_schedule_rejected(changes):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        settings(levels=[2], scenarios=["arrivals"], duration_seconds=.2, arrivals=changes)


@pytest.mark.parametrize("delay,duration,stop,expected", [
    (.01, .5, None, "dispatched"), (.1, .5, None, "dispatched"),
    (.2, .5, None, "dropped_late"), (.6, .5, None, "dropped_late"),
    (.06, .05, None, "unissued"), (.2, .05, None, "unissued"),
    (.2, .5, "deadline", "unissued"),
])
@pytest.mark.parametrize("preparation", ["spec", "condition"])
def test_admission_classifies_delays_consistently_during_preparation(monkeypatch, delay, duration, stop, expected, preparation):
    from giraffe import multi_user

    async def run():
        cfg = settings(levels=[1], scenarios=["arrivals"], duration_seconds=duration,
                       profile=PROFILE, arrivals={"requests_per_second": 1})
        state = runner._Run(cfg, None, None)
        if stop == "deadline":
            state.deadline = state.start + .15
        calls = []

        class SpyClient(FakeClient):
            async def execute(self, spec, **kwargs):
                calls.append(spec.workload["offer_index"])
                return await super().execute(spec, **kwargs)

        if preparation == "spec":
            work_hash = multi_user._matched_work_sha256

            def delayed(*args, **kwargs):
                value = work_hash(*args, **kwargs)
                asyncio.get_running_loop().now += delay
                return value

            monkeypatch.setattr(multi_user, "_matched_work_sha256", delayed)
        else:
            condition = state._condition

            def delayed(*args, **kwargs):
                value = condition(*args, **kwargs)
                if kwargs.get("request_parameters") is not None:
                    asyncio.get_running_loop().now += delay
                return value

            monkeypatch.setattr(state, "_condition", delayed)

        await execute(state, cfg.targets[0], SpyClient(cfg.targets[0], cfg))
        await asyncio.sleep(0)  # Run the scheduler's queued slot-release callback.
        window, = state.observations["service"]["multi_user"]["windows"]
        offer, = window["offers"]
        assert offer["outcome"] == expected
        assert offer["scheduler_lag_ms"] == pytest.approx(delay*1000)
        assert len(calls) == len(state.records) == state.attempted == window["peak_in_flight"] == int(expected == "dispatched")
        assert window["offer_accounting"][expected] == 1
        assert state.budget_used == 1
        assert state.slots.qsize() == state.max_connections
    run_virtual(monkeypatch, run())


def test_final_admission_stall_discards_backlog_without_catchup(monkeypatch):
    async def run():
        cfg = settings(levels=[1], scenarios=["arrivals"], duration_seconds=.5,
                       profile=PROFILE, arrivals={"requests_per_second": 20})
        state = runner._Run(cfg, None, None)
        condition = state._condition
        stalled = False

        def delayed(*args, **kwargs):
            nonlocal stalled
            value = condition(*args, **kwargs)
            if kwargs.get("request_parameters") is not None and not stalled:
                stalled = True
                asyncio.get_running_loop().now += .2
            return value

        monkeypatch.setattr(state, "_condition", delayed)
        await execute(state, cfg.targets[0], FakeClient(cfg.targets[0], cfg))
        window, = state.observations["service"]["multi_user"]["windows"]
        assert window["offer_accounting"] == {"planned": 10, "offered": 10, "dispatched": 5,
            "dropped_local": 0, "dropped_late": 5, "unissued": 0, "not_offered": 0}
        assert all(offer["outcome"] == "dropped_late" for offer in window["offers"][:5])
        assert all(record.dispatch_ms > 200 for record in state.records)
        assert window["offers"][0]["scheduler_lag_ms"] == pytest.approx(200)
        assert window["scheduler_stalls"] == [
            {"start_ms": 0, "end_ms": 200}, {"start_ms": 50, "end_ms": 200}]
    run_virtual(monkeypatch, run())


@pytest.mark.parametrize("immediate", [False, True])
def test_scheduled_request_enters_transport_before_blocking_progress(monkeypatch, immediate):
    from tests.test_multi_user_metrics import record as user_record

    async def run():
        cfg = settings(levels=[1], scenarios=["arrivals"], duration_seconds=.05,
                       profile=PROFILE, arrivals={"requests_per_second": 1})
        events, dispatches = [], []

        def progress(event):
            if event.get("user"):
                events.append(event)
                if event["event"] == "request_started":
                    asyncio.get_running_loop().now += .2

        state = runner._Run(cfg, progress, None)

        class SpyClient(FakeClient):
            async def execute(self, spec, **kwargs):
                dispatches.append((asyncio.get_running_loop().now-state.start)*1000)
                if immediate:
                    return user_record("user-01", end=0, scenario=spec.scenario, workload={})
                return await super().execute(spec, **kwargs)

        await execute(state, cfg.targets[0], SpyClient(cfg.targets[0], cfg))
        window, = state.observations["service"]["multi_user"]["windows"]
        record, = state.records
        assert dispatches == pytest.approx([record.dispatch_ms])
        assert record.dispatch_ms < window["planned_end_ms"]
        if immediate:
            assert record.completed_ms == pytest.approx(record.dispatch_ms)
        assert window["offer_accounting"]["dispatched"] == 1
        assert window["offers"][0]["request_id"] == record.id
        assert [event["event"] for event in events] == ["request_started", "request_completed"]
        assert [event["request_slot"] for event in events] == [0, 0]
        assert state.slots.qsize() == state.max_connections

    run_virtual(monkeypatch, run())


@pytest.mark.parametrize(("prepare", "delay", "duration", "global_limit", "response_delay", "expected", "status"), [
    ("hash", .2, .05, 10, 0, "unissued", None),
    ("hash", .2, .5, 10, 0, "dropped_late", None),
    ("hash", .2, .5, .15, 0, "unissued", None),
    ("build", .2, .5, 10, 0, "dropped_late", None),
    ("build", .02, .05, 10, 0, "dispatched", "completed"),
    ("build", .08, .1, 10, .02, "dispatched", "completed"),
    ("build", .08, .1, 10, .05, "dispatched", "timeout"),
    ("build", .08, .1, .095, .05, "dispatched", "cancelled"),
])
def test_scheduled_admission_checks_real_client_preparation(
    monkeypatch, prepare, delay, duration, global_limit, response_delay, expected, status,
):
    import json
    from types import SimpleNamespace

    import httpx

    from giraffe import client as client_module

    async def run():
        cfg = settings(levels=[1], scenarios=["arrivals"], duration_seconds=duration,
                       profile=PROFILE, arrivals={"requests_per_second": 1}).model_copy(
                           update={"request_timeout_seconds": .03})
        events, dispatches = [], []

        def progress(event):
            if event.get("user"):
                events.append(event)
                if event["event"] == "request_started" and not response_delay:
                    asyncio.get_running_loop().now += .2

        def hash_input(value, **kwargs):
            if prepare == "hash" and isinstance(value, dict) and value.keys() == {"messages", "options"}:
                asyncio.get_running_loop().now += delay
            return json.dumps(value, **kwargs)

        class HTTPClient(httpx.AsyncClient):
            def build_request(self, *args, **kwargs):
                request = super().build_request(*args, **kwargs)
                if prepare == "build":
                    asyncio.get_running_loop().now += delay
                return request

        state = runner._Run(cfg, progress, None)
        state.deadline = state.start + global_limit

        async def respond(request):
            dispatches.append((asyncio.get_running_loop().now-state.start)*1000)
            if response_delay:
                await asyncio.sleep(response_delay)
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"1 2"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

        monkeypatch.setattr(client_module, "json", SimpleNamespace(**(vars(json) | {"dumps": hash_input})))
        async with HTTPClient(transport=httpx.MockTransport(respond)) as transport:
            client = client_module.LLMClient(cfg.targets[0], cfg)
            client._client = transport
            await execute(state, cfg.targets[0], client)
        await asyncio.sleep(0)
        window, = state.observations["service"]["multi_user"]["windows"]
        offer, = window["offers"]
        admitted = int(expected == "dispatched")
        assert (offer["outcome"], window["offer_accounting"][expected]) == (expected, 1)
        assert offer["scheduler_lag_ms"] == pytest.approx(delay*1000)
        assert len(dispatches) == len(state.records) == state.attempted == admitted
        assert state.budget_used == 1 and state.slots.qsize() == state.max_connections
        assert [event["event"] for event in events] == ["request_started", "request_completed"] * admitted
        if admitted:
            record, = state.records
            assert record.dispatch_ms == record.timing_start_ms == pytest.approx(dispatches[0])
            assert record.status == status
            response_elapsed = min(response_delay, .03, global_limit-delay)
            assert record.completed_ms == pytest.approx(dispatches[0]+response_elapsed*1000)
            assert offer["request_id"] == record.id
        else:
            assert offer["request_id"] is None

    run_virtual(monkeypatch, run())


def test_scheduled_admission_checks_lazy_http_lane_preparation(monkeypatch):
    import httpx

    from giraffe.client import LLMClient
    from giraffe.transport import HTTPClientPool

    async def run():
        cfg = settings(levels=[2], scenarios=["arrivals"], duration_seconds=.5,
                       profile=PROFILE, arrivals={"requests_per_second": 1})
        state = runner._Run(cfg, None, None)
        requests = []
        lanes = 0

        async def respond(request):
            requests.append(request)
            await asyncio.sleep(.02)
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"1 2"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

        def factory():
            nonlocal lanes
            lanes += 1
            if lanes == 2:
                asyncio.get_running_loop().now += .2
            return httpx.AsyncClient(transport=httpx.MockTransport(respond))

        client = LLMClient(cfg.targets[0], cfg)
        pool = client._client = HTTPClientPool(factory, max_connections=2)
        try:
            await execute(state, cfg.targets[0], client)
        finally:
            await pool.aclose()
        window, = state.observations["service"]["multi_user"]["windows"]
        assert lanes == 2
        assert len(requests) == state.attempted == len(state.records) == 1
        assert [offer["outcome"] for offer in window["offers"]] == ["dispatched", "dropped_late"]
        assert state.budget_used == 2 and state.slots.qsize() == state.max_connections

    run_virtual(monkeypatch, run())


class _CompletedSSETail(httpx.AsyncByteStream):
    def __init__(self, hold, output_delay=0):
        self.hold = hold
        self.output_delay = output_delay

    async def __aiter__(self):
        if self.output_delay:
            await asyncio.sleep(self.output_delay)
        yield b'data: {"choices":[{"delta":{"content":"K7P4"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":128,"completion_tokens":4}}\n\n'
        yield b'data: [DONE]\n\n'
        await asyncio.sleep(self.hold)
        yield b': transport tail\n\n'


@pytest.mark.parametrize(("scenario", "tail", "dispatches"), [
    ("arrivals", .03, [0, 30]),
    ("arrivals", .06, [0]),
    ("repeated_requests", .085, [0]),
])
def test_transport_lane_wait_respects_actual_user_sending_end(monkeypatch, scenario, tail, dispatches):
    from giraffe.client import LLMClient
    from giraffe.models import RunReport
    from giraffe.performance import build_performance
    from giraffe.transport import HTTPClientPool

    async def run():
        scheduled = scenario == "arrivals"
        cfg = settings(levels=[1], scenarios=[scenario], duration_seconds=.2 if scheduled else .06,
                       profile=PROFILE, arrivals={"requests_per_second": 50}).model_copy(
                           update={"max_requests": 2 if scheduled else None, "stream": True})
        target = cfg.targets[0]
        events = []
        state = runner._Run(cfg, events.append, None)
        sent = []

        async def respond(request):
            sent.append((asyncio.get_running_loop().time() - state.start) * 1000)
            return httpx.Response(200, stream=_CompletedSSETail(tail if len(sent) == 1 else 0))

        client = LLMClient(target, cfg)
        client._client = HTTPClientPool(lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)), 1)
        try:
            await execute(state, target, client)
        finally:
            await client.__aexit__(None, None, None)
        observation = state.observations[target.name]
        window, = observation["multi_user"]["windows"]
        accepted = len(dispatches)
        assert sent == pytest.approx(dispatches)
        assert len(state.records) == state.attempted == accepted
        assert all(record.status == "completed" and record.valid for record in state.records)
        assert [record.dispatch_ms for record in state.records] == pytest.approx(sent)
        assert [event["event"] for event in events if event["event"].startswith("request_")] == [
            "request_started", "request_completed",
        ] * accepted
        assert state.slots.qsize() == state.max_connections
        assert window["end_ms"] == pytest.approx(40 if scheduled else 60)
        if scheduled:
            assert state.budget_used == 2
            assert state.dropped_offers == 2 - accepted
            assert window["peak_in_flight"] == 1
            assert window["offer_accounting"] == {"planned": 10, "offered": 2, "dispatched": accepted,
                "dropped_local": 0, "dropped_late": 0, "unissued": 2 - accepted, "not_offered": 8}
            second = window["offers"][1]
            assert second["outcome"] == ("dispatched" if accepted == 2 else "unissued")
            assert second["request_id"] == (state.records[1].id if accepted == 2 else None)
            check = result(state, target)
            report = RunReport(run_id="arrivals", suite_version="test", overall=check.status,
                started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:01Z",
                manifest={"config": cfg.model_dump(mode="json")}, requests=state.records,
                checks=[check], observations={"targets": {target.name: observation}})
            view = build_performance(report)["targets"][0]
            stage, = [entry for entry in view["windows"] if entry["kind"] == "stage"]
            metrics = build_performance(report, window=stage["id"])["targets"][0]["summaries"][stage["id"]]["metrics"]
            assert metrics["dispatch_rate"]["value"] == window["dispatched_requests_per_second"] == accepted / .04
        else:
            assert state.budget_used == 1
            user, = window["users"]
            assert user["dispatched_count"] == 1 and user["ready_count"] == 2
            assert user["pending_observed_ms"] == window["end_ms"]

    run_virtual(monkeypatch, run())


@pytest.mark.parametrize("stall", [False, True])
def test_transport_lane_wait_respects_backlog_discard(monkeypatch, stall):
    from giraffe.client import LLMClient
    from giraffe.transport import HTTPClientPool

    async def run():
        loop = asyncio.get_running_loop()
        loop.now = 10_000.0
        cfg = settings(levels=[3], scenarios=["arrivals"], duration_seconds=.2, profile=PROFILE,
            arrivals={"requests_per_second": 1, "bursts": [
                {"user_id": "user-01", "at_seconds": .01, "requests": 3, "spacing_seconds": .03},
                {"user_id": "user-01", "at_seconds": .13, "requests": 1},
            ]}).model_copy(update={"stream": True, "concurrency": 7})
        target = cfg.targets[0]
        events = []
        state = runner._Run(cfg, events.append, None)
        sent = []

        def stall_generator():
            loop.now = state.start + .13

        async def respond(request):
            sent.append((loop.time() - state.start) * 1000)
            stream = _CompletedSSETail(.09) if len(sent) <= 3 else _CompletedSSETail(0, output_delay=.005)
            return httpx.Response(200, stream=stream)

        client = LLMClient(target, cfg)
        client._client = HTTPClientPool(lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)), 3)
        if stall:
            loop.call_later(.075, stall_generator)
        try:
            await execute(state, target, client)
        finally:
            await client.__aexit__(None, None, None)

        window, = state.observations[target.name]["multi_user"]["windows"]
        steady, bursts = window["offers"][:3], window["offers"][3:]
        assert [offer["outcome"] for offer in steady] == ["dispatched"] * 3
        assert [offer["outcome"] for offer in bursts] == ["dropped_late" if stall else "dispatched"] * 4
        assert sent == pytest.approx([0, 0, 0] if stall else [0, 0, 0, 90, 90, 90, 130])
        assert len(state.records) == state.attempted == len(sent)
        assert all(record.status == "completed" and record.valid for record in state.records)
        assert state.budget_used == 7 and state.slots.qsize() == state.max_connections
        assert state.dropped_offers == sum(event["event"] == "offer_dropped" for event in events) == (4 if stall else 0)
        assert sum(event["event"] == "request_started" for event in events) == len(sent)
        if stall:
            observation, = window["scheduler_stalls"]
            assert observation == pytest.approx({"start_ms": 10, "end_ms": 130})
            assert [offer["scheduler_lag_ms"] for offer in bursts] == pytest.approx([120, 90, 60, 0], abs=1e-8)
            assert all(offer["request_id"] is None for offer in bursts)
        else:
            assert not window["scheduler_stalls"]
            assert window["peak_in_flight"] == 3

    run_virtual(monkeypatch, run())


@pytest.mark.parametrize("scenario", ["arrivals", "recovery"])
@pytest.mark.parametrize("timeout_phase", ["measurement", "warmup"])
def test_scheduled_request_timeouts_stay_in_multi_user(monkeypatch, scenario, timeout_phase):
    from contextvars import ContextVar

    from giraffe.client import LLMClient

    timeout_request = ContextVar("timeout_request", default=False)

    class Endpoint(LLMClient):
        async def execute(self, spec, **kwargs):
            token = timeout_request.set(spec.workload.get("scenario") == scenario
                                        and spec.workload.get("phase") == timeout_phase)
            try:
                return await super().execute(spec, **kwargs)
            finally:
                timeout_request.reset(token)

    async def respond(request):
        if request.method != "POST":
            return httpx.Response(404)
        if timeout_request.get():
            await asyncio.sleep(.25)
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "K7P4"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 64, "completion_tokens": 16, "total_tokens": 80},
        })

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **options: async_client(
        transport=httpx.MockTransport(respond), **options))
    monkeypatch.setattr(runner, "LLMClient", Endpoint)
    cfg = settings(levels=[2], scenarios=[scenario], duration_seconds=.2, profile=PROFILE,
                   warmup_seconds=.15 if timeout_phase == "warmup" else 0,
                   arrivals={"requests_per_second": 2}, recovery={"control_seconds": .2,
                       "sustained_seconds": .2, "lighter_seconds": .2,
                       "sustained_requests_per_second": 10, "lighter_requests_per_second": 5}).model_copy(
        update={"checks": ["access", "serving", "multi_user"], "stream": False,
                "request_timeout_seconds": .06, "concurrency": 2})
    report = run_virtual(monkeypatch, runner.run_suite(cfg))
    requests = [request for request in report.requests if request.workload.get("scenario") == scenario]
    measured = [request for request in requests if request.workload["phase"] == "measurement"]
    assert len(measured) == (2 if scenario == "arrivals" else 8)
    timed_out = [request for request in requests if request.workload["phase"] == timeout_phase]
    assert timed_out
    assert all(request.status == "timeout" and request.check_ids == ["multi_user"] for request in timed_out)
    checks = {check.id: check for check in report.checks}
    assert checks["access"].status == checks["serving"].status == "pass"
    assert checks["serving"].metrics["error_rate"] == 0
    measured_verdict = "fail" if timeout_phase == "measurement" else "pass"
    # The buffered transport cannot supply recovery's streamed overlap evidence.
    check_verdict = "inconclusive" if scenario == "recovery" and timeout_phase == "warmup" else measured_verdict
    assert checks["multi_user"].status == check_verdict
    if timeout_phase == "warmup":
        assert all(request.status == "completed" for request in measured)
    conditions = {row["condition_id"]: row for row in report.conditions}
    for window in checks["multi_user"].metrics["multi_user"]["windows"]:
        condition = conditions[window["id"]]
        if window["phase"] == "warmup":
            assert window["status"] == "warmup"
            assert condition["planned_kind"] == "unknown" and condition["planned"] is None
            assert condition["aggregate_status"] == "failed"
        else:
            verdict = check_verdict if window["role"] == "lighter" else measured_verdict
            assert window["status"] == verdict
            assert condition["aggregate_status"] == {"pass": "passed", "fail": "failed"}.get(verdict, verdict)


@pytest.mark.parametrize("concurrency,budget", [(1, None), (4, 5), (4, None)])
def test_scheduled_conditions_use_exact_offers_and_qualified_window_verdict(monkeypatch, concurrency, budget):
    from giraffe.conditions import ConditionRequestIndex, condition_aggregate, planned_conditions
    from giraffe.models import RunReport

    cfg = settings(levels=[2, 3], scenarios=["arrivals", "recovery"], duration_seconds=.5,
                   profile=PROFILE, arrivals={"requests_per_second": 10},
                   recovery={"control_seconds": .5, "sustained_seconds": .5, "lighter_seconds": .5,
                             "sustained_requests_per_second": 10, "lighter_requests_per_second": 5},
                   pass_criteria={"max_completion_ms": 500}).model_copy(
        update={"concurrency": concurrency, "max_requests": budget})
    events = []
    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    report = run_virtual(monkeypatch, runner.run_suite(cfg, progress=events.append))
    windows = next(check for check in report.checks if check.id == "multi_user").metrics["multi_user"]["windows"]
    assert [window["scheduled_offers"] for window in windows] == [10, 6, 10, 6, 15, 9, 15, 9]
    if concurrency == 1:
        assert windows[0]["offer_accounting"]["dropped_local"] == 5
    elif budget:
        assert windows[0]["offer_accounting"]["not_offered"] > 0
        assert windows[-1]["offer_accounting"]["dispatched"] == 0
    else:
        assert all(window["status"] == "pass" for window in windows)
    assert windows[0]["status"] == ("pass" if concurrency == 4 and budget is None else "inconclusive")

    # Exercise both the current serialized report and a pre-fix saved report
    # whose condition data treated schedule windows as duration-based cells.
    saved = report.model_dump(mode="json")
    restored = RunReport.model_validate(saved)
    for condition in saved["observations"]["targets"]["service"]["conditions"] + saved["conditions"]:
        condition.update(planned_kind="duration", aggregate_status="passed")
        condition.pop("condition_verdict", None)
    legacy = RunReport.model_validate(saved)
    index = ConditionRequestIndex.from_report(saved)
    preview = {row["condition_id"]: row for row in planned_conditions(cfg)}
    actual = {row["condition_id"]: row for row in restored.conditions}
    legacy_rows = {row["condition_id"]: row for row in legacy.conditions}
    for window in windows:
        identifier = window["id"]
        accounting = window["offer_accounting"]
        expected = {"pass": "passed", "fail": "failed", "inconclusive": "inconclusive"}[window["status"]]
        lifecycle = [event for event in events if event["scenario"] == identifier and event.get("condition_summary")]
        final = [event for event in lifecycle if event["event"] == "condition_finished"]
        assert final == lifecycle[-1:]
        assert all(condition_aggregate(event["condition_summary"])["status"] != "passed" for event in lifecycle[:-1])
        assert preview[identifier]["planned_kind"] == "exact"
        assert preview[identifier]["planned"] == accounting["planned"]
        for summary in (final[0]["condition_summary"], actual[identifier], legacy_rows[identifier],
                        index.summaries["service", identifier]):
            assert summary["aggregate_status"] == expected
            assert summary["planned_kind"] == "exact"
            assert summary["planned"] == accounting["planned"]
            assert summary["not_started"] == accounting["planned"] - accounting["dispatched"]


async def test_web_conditions_keep_scheduled_cell_visible_while_awaiting_verdict(tmp_path, monkeypatch):
    import threading

    from tests.test_web import browser, finished, start

    scoring, release = threading.Event(), threading.Event()
    identifier = "multi_user_2_arrivals"
    cfg = settings(levels=[2], scenarios=["arrivals"], duration_seconds=.1, profile=PROFILE,
                   arrivals={"requests_per_second": 10}, pass_criteria={"max_error_percent": 0})

    async def measured(config, *, progress, stop_event):
        def observe(event):
            progress(event)
            if event["event"] == "condition_scoring" and event["scenario"] == identifier:
                scoring.set()
                release.wait(5)

        return await runner.run_suite(config, progress=observe, stop_event=stop_event)

    async def no_metrics(*args):
        pass

    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    monkeypatch.setattr(runner, "_metrics", no_metrics)
    monkeypatch.setattr("giraffe.web.run_suite", measured)
    async with browser(tmp_path) as client:
        run_id = await start(client, cfg.model_dump(mode="json"))
        path = f"/api/runs/{run_id}"
        try:
            assert await asyncio.to_thread(scoring.wait, 5)
            update = (await client.get(path + "/events?after=0")).json()
            cell, = [row for row in update["checks"] if row.get("condition_id") == identifier]
            assert cell["aggregate_status"] == "inconclusive"
            assert cell["planned"] == cell["completed"] == 2
            assert cell["planned_kind"] == "exact"
        finally:
            release.set()
        detail = await finished(client, run_id)
        saved, = [row for row in detail["report"]["conditions"] if row["condition_id"] == identifier]
        assert saved["aggregate_status"] == "passed"
        assert saved["planned"] == 2 and saved["planned_kind"] == "exact"


def test_inconclusive_scheduled_window_condition_records_why():
    from giraffe.conditions import aggregate_conditions

    reason = "Some max_completion_ms measurements are missing or affected by client scheduling delay."
    window = {"id": "multi_user_2_arrivals", "scheduled_offers": 2, "status": "inconclusive",
              "users": [{"user_id": "u1", "reasons": [reason]}, {"user_id": "u2", "reasons": [reason]}]}
    report = {"observations": {"targets": {}}, "requests": [],
              "checks": [{"id": "multi_user", "target": "t", "status": "inconclusive",
                          "metrics": {"multi_user": {"windows": [window]}}}]}
    row, = aggregate_conditions(report)
    assert row["aggregate_status"] == "inconclusive"
    assert row["reasons"] == [reason]
