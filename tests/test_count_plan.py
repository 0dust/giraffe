"""Runtime budget and condition planning reads request counts without the duration estimator."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from giraffe import planning, runner
from giraffe.models import Limits, RunConfig, Target
from tests.test_runner import FakeClient, stop_verified
from tests.virtual_clock import run_virtual


@pytest.fixture(autouse=True)
def fake_endpoint(monkeypatch, local_tokenizer):
    for name, value in {"delay": .004, "active": 0, "peak": 0, "closed": [], "scenarios": [],
                        "bad_target": None, "useful_event": True, "input_usage": True,
                        "bad_sustained": False, "bad_mixed_gap": False,
                        "initial_slow": False}.items():
        monkeypatch.setattr(FakeClient, name, value)
    monkeypatch.setattr(runner, "LLMClient", FakeClient)

    async def unavailable(*args, **kwargs):
        return {"status": "unavailable", "reason": "Fake endpoint has no exporter",
                "samples": [], "elapsed_seconds": 0, "unavailable": []}
    monkeypatch.setattr("giraffe.telemetry.scrape", unavailable)
    monkeypatch.setattr("giraffe.client.LLMClient.token_evidence_probe", lambda self: None)


@pytest.fixture
def estimator_calls(monkeypatch):
    """Record (without replacing) every duration-estimator run after configs are built."""
    calls = []
    original = planning._time_plan

    def recording(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    def install():
        monkeypatch.setattr(planning, "_time_plan", recording)
        return calls
    return install


def config(**updates):
    values = dict(targets=[Target(name="service", model="local", url="http://localhost:1234")],
                  checks=["serving"], samples=2, concurrency=2, max_requests=1000,
                  max_duration_seconds=60, request_timeout_seconds=2,
                  context_limit=512, sustained_seconds=.015, limits=Limits(min_samples=2))
    return RunConfig(**(values | updates))


def load_settings(*, concurrent=False):
    return {"profile": {size: {"input_tokens": n, "output_tokens": cap} for size, n, cap in
                        [("short", 64, 8), ("medium", 96, 16), ("long", 128, 32)]},
            "workloads": {"combinations": {"selected": ["short_short"]}},
            "patterns": {"concurrent": {"enabled": concurrent, "levels": [1]},
                         "constant": {"enabled": True}, "rates": [4]},
            "schedule": {"duration_seconds": 1}}


def two_targets(**updates):
    return config(targets=[Target(name="a", model="local", url="http://localhost:1234"),
                           Target(name="b", model="local", url="http://localhost:1235")], **updates)


RUN_CHECKS = ["access", "correctness", "cancellation", "recovery", "sessions"]


def test_runner_does_not_run_estimator(monkeypatch, estimator_calls):
    from giraffe.concurrent_load import later_reservation
    from giraffe.conditions import planned_conditions
    from giraffe.load_test import _minimum_request_budget

    # Every config is built before recording starts, so only the runner is measured;
    # validation has its own test below.
    everything = config(checks=["access", "serving", "first_output", "correctness", "cancellation",
                                "recovery", "sessions", "load"], load_test=load_settings())
    whole_run = config(checks=RUN_CHECKS)
    later = config(checks=["access", "recovery", "sessions", "consistency", "load"],
                   load_test=load_settings())
    budget = config(checks=["access", "serving", "correctness"], max_requests=3)
    arrivals = config(checks=["serving", "load"], max_requests=3, load_test=load_settings())
    stopped_run = config()
    calls = estimator_calls()

    runner._Run(everything, None, None)
    assert calls == []

    async def scenario():
        return await runner.run_suite(whole_run)
    stop_verified(monkeypatch)  # Every check can pass only with server stop confirmed.
    report = run_virtual(monkeypatch, scenario())
    assert {check.id for check in report.checks} >= set(RUN_CHECKS)
    assert not any(check.metrics.get("reason_code") in {"unfinished", "cancelled", "run_stopped",
                                                        "budget_limited", "time_limited"}
                   for check in report.checks)
    assert report.abort_reason is None and report.limits_reached == []
    assert {check.id: check.status for check in report.checks if check.id in RUN_CHECKS} == dict.fromkeys(
        RUN_CHECKS, "pass")
    assert {check_id for record in report.requests for check_id in record.check_ids} >= set(RUN_CHECKS)
    assert calls == []

    assert planned_conditions(everything)
    reserves = planning.recovery_later_reserves(later)
    assert reserves["service"][0] > 0 and reserves["service"][1]
    assert later_reservation(later) > 0
    guidance = runner._budget_guidance(budget)
    assert guidance.startswith("Raise max_requests")
    remediation = runner._budget_remediation(budget, "correctness")
    assert remediation["limit"] == "max_requests" and remediation["minimum"] > 3
    advised, unknown = _minimum_request_budget(SimpleNamespace(config=arrivals))
    assert unknown is None and advised > 0
    assert calls == []

    # The stopped-by-user summary reads the planned total.
    async def stopped():
        FakeClient.delay = .5
        stop = asyncio.Event()
        task = asyncio.create_task(runner.run_suite(stopped_run, stop_event=stop))
        for _ in range(100):
            if FakeClient.active:
                break
            await asyncio.sleep(.002)
        stop.set()
        return await task
    report = run_virtual(monkeypatch, stopped())
    assert next(check for check in report.checks if check.id == "serving").summary.startswith(
        "Stopped by you after 1 of ")
    assert calls == []


def request_pack():
    return {"version": 1, "cases": [{"fixture_id": "one", "messages": [{"role": "user", "content": "Return A"}],
                                      "scorer": "exact", "expected": "A"}]}


def gateway_config():
    from giraffe.cli import load_configuration
    return RunConfig.model_validate(load_configuration(Path(__file__).parents[1] / "examples" / "gateway-access.yaml"))


def gateway_attribution_unequal_targets():
    # One supported and one unsupported gateway: unequal per-target counts and
    # an attribution limit, so both conditional keys are present.
    from tests.test_gateway_attribution import config as attribution_config
    configuration = attribution_config(stream=True)
    supported = configuration.targets[0]
    unsupported = supported.model_copy(update={"name": "other", "gateway": supported.gateway.model_copy(
        update={"profile": "unsupported"})})
    return configuration.model_copy(update={"targets": [supported, unsupported],
                                            "checks": ["access", "gateway_attribution"], "max_requests": 4})


COMPARED = {
    "default": lambda: RunConfig(targets=[Target(name="local", model="test", url="http://localhost:11434/v1")]),
    "core_and_extras": lambda: config(checks=["access", "serving", "first_output", "generation", "context",
                                              "correctness", "json", "cancellation", "recovery",
                                              "sessions", "consistency", "tools", "prefix"]),
    "tight_requests": lambda: config(checks=["access", "serving", "correctness", "recovery"], max_requests=3),
    "two_targets_unequal_quotas": lambda: two_targets(checks=["access", "serving", "correctness", "recovery"],
                                                      max_requests=7),
    "load_generated": lambda: config(checks=["serving", "load"], load_test=load_settings(concurrent=True)),
    "load_request_pack": lambda: config(checks=["correctness", "load"], request_source="request_pack",
                                        request_pack=request_pack(), load_test=load_settings()),
    "gateway": gateway_config,
    "gateway_attribution_unequal_targets": gateway_attribution_unequal_targets,
}


@pytest.mark.parametrize("name", COMPARED)
def test_count_plan_matches_request_plan(name):
    configuration = COMPARED[name]()
    counts = planning.count_plan(configuration)
    full = planning.request_plan(configuration)
    assert counts == {key: full[key] for key in counts}
    for key in ("known_target_counts", "attribution_request_limit"):
        assert (key in counts) == (key in full)
    if name == "gateway_attribution_unequal_targets":
        assert {"known_target_counts", "attribution_request_limit"} <= set(counts)
    assert set(counts) >= {"rows", "planned_total", "known_per_target", "known_total",
                           "minimum_reserved_per_target", "required_request_limit",
                           "conservative_requests_per_target", "adaptive_estimates"}


def test_request_plan_still_runs_estimator_for_preview(estimator_calls):
    # recovery nests recovery_later_reserves, which must not run a second estimator.
    configuration = config(checks=["access", "serving", "recovery", "load"], load_test=load_settings())
    calls = estimator_calls()
    result = planning.request_plan(configuration)
    assert len(calls) == 1
    assert {"estimated_seconds", "time_timeline", "errors"} <= set(result)


def test_load_config_validation_does_not_run_estimator(estimator_calls):
    from pydantic import ValidationError

    from giraffe.models import ConfigDraft

    calls = estimator_calls()
    base = config().model_dump(exclude_unset=True, mode="json")
    pairs = [("a", 1234), ("b", 1235)]
    variants = [
        {"checks": ["serving", "load"], "load_test": load_settings()},
        {"checks": ["serving", "load"], "load_test": load_settings(concurrent=True)},
        {"checks": ["access", "recovery", "load"], "load_test": load_settings(concurrent=True),
         "targets": [{"name": name, "model": "local", "url": f"http://localhost:{port}"} for name, port in pairs]},
    ]
    for model in (RunConfig, ConfigDraft):
        for variant in variants:
            assert model.model_validate(base | variant).checks[-1] == "load"
    assert calls == []

    # The remaining load validation still runs: a level above the run ceiling is rejected.
    too_high = load_settings(concurrent=True)
    too_high["patterns"]["concurrent"]["levels"] = [4]
    for model in (RunConfig, ConfigDraft):
        with pytest.raises(ValidationError, match="Concurrency levels exceed the run ceiling"):
            model.model_validate(base | {"checks": ["load"], "load_test": too_high})
    assert calls == []
