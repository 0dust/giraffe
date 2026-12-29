"""Known duration components and optional coverage limits share the actual workload."""

import math

import pytest

from giraffe.fixtures import builtin_fixtures
from giraffe.latency import input_bucket, latency_summary
from giraffe.models import ConfigDraft, RunConfig
from giraffe.planning import request_plan
from tests.virtual_clock import run_virtual


TARGET = {"name": "service", "url": "http://endpoint.invalid/v1", "model": "model"}


def config(**updates):
    return RunConfig.model_validate({"targets": [TARGET], "checks": ["correctness"],
                                    "request_timeout_seconds": 30, **updates})


@pytest.fixture(autouse=True)
def isolated_endpoint_preparation(monkeypatch, local_tokenizer):
    # Planning latency tests measure target requests. Discovery and negotiation
    # are setup I/O covered by dedicated integration tests, not fake endpoint work.
    async def unavailable(*args, **kwargs):
        return {"status": "unavailable", "reason": "Fake endpoint has no exporter",
                "samples": [], "elapsed_seconds": 0, "unavailable": []}
    monkeypatch.setattr("giraffe.telemetry.scrape", unavailable)
    monkeypatch.setattr("giraffe.client.LLMClient.token_evidence_probe", lambda self: None)


def tail(p50, p90, *, n=200):
    # Unit-test cohort with an empirical upper tail, as emitted by summaries v2.
    return {"n": n, "p50_ms": p50, "p90_ms": p90, "p99_ms": p90, "max_ms": p90,
            "quantiles_ms": [p50] * 51 + [p50 + (p90 - p50) * index / 40 for index in range(1, 41)] + [p90] * 10,
            "cohort": "observed-run", "batch_timing_coverage": 1}


def observations(configuration, check="correctness", *, p50=10, p90=20, concurrency=None):
    options = configuration.effective_check(check)
    effective = configuration.model_copy(update={key: value for key, value in options.items() if key != "limits"})
    fixtures = builtin_fixtures(effective)[check]
    concurrency = concurrency or options.get("concurrency", 1)
    return {target.name: [{"family": check, "concurrency": concurrency, "stream": spec.stream,
                           "output_cap": spec.max_tokens, "input_bucket": input_bucket(spec.input_chars),
                           **tail(p50, p90)} for spec in fixtures]
            for target in configuration.targets}


def test_observed_finite_batches_use_empirical_tail_and_effective_concurrency():
    configured = config(default_concurrency=2, concurrency=40,
                        test_options={"correctness": {"samples": 9, "request_timeout_seconds": 60}})
    plan = request_plan(configured, observations=observations(configured, p50=100, p90=400))
    # The ordinary request pool replenishes individual completions, so it
    # finishes sooner than the old sum-of-batch-maxima prediction.
    assert plan["estimated_low_seconds"] == .413
    assert plan["estimated_high_seconds"] == 1.478
    assert plan["estimated_seconds"] == .946
    assert plan["confidence"] == "low"
    assert plan["unknown_time_components"] == []
    component, = plan["time_components"]
    assert component["concurrency"] == 2
    assert component["requests"] == 9
    assert plan["estimate_exclusions"] == ["setup/connection", "AI evaluation", "report generation"]
    assert plan["time_estimate_assumptions"] == [
        "Finite request groups model immediate replenishment from comparable recorded distributions; explicit batch "
        "barriers retain batch maxima. Large variable pools use conservative work/drain bounds. A nominal 99% prediction "
        "interval combines service variance and finite-cohort uncertainty across sequential groups, with Student-t and "
        "measured-skew corrections. Medium confidence requires 150 samples from one run or at least 15 samples "
        "per setting across 3 consistent runs, at least 99% accounted timing coverage (including small measured "
        "inter-batch overhead only after 3 runs), no unknown components and a combined relative half-width at most "
        "50% (single-run components also require a prediction half-width at most 40%). Each run has equal total weight, "
        "so recent runs weigh no less than older runs; pooling stops at a detected latency shift.",
        "service · Answer correctness: based on 1 earlier run of this endpoint."]


@pytest.mark.parametrize("field,value", [("family", "json"), ("concurrency", 8),
    ("stream", False), ("output_cap", 4096), ("input_bucket", "chars:999-9999")])
def test_incomparable_observations_never_enter_known_range(field, value):
    configured = config()
    measured = observations(configured)
    for row in measured["service"]:
        row[field] = value
    plan = request_plan(configured, observations=measured)
    assert plan["estimated_seconds"] is plan["estimated_low_seconds"] is plan["estimated_high_seconds"] is None
    assert plan["confidence"] == "low"
    assert plan["unknown_time_components"] == [{"id": "correctness", "title": "Answer correctness",
        "target": "service", "requests": 6, "request_timeout_seconds": 30, "timeout_bound_seconds": 60}]
    assert "6 requests at unknown speed" in plan["time_bound_reasons"][0]
    assert "up to 60 s if every request hits its 30 s timeout" in plan["time_bound_reasons"][0]


def test_unknown_requests_stay_out_of_fixed_window_headline():
    configured = config(checks=["correctness", "load"], request_timeout_seconds=1,
                        load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
                                   "patterns": {"concurrent": {"enabled": False}, "rates": [1]},
                                   "schedule": {"duration_seconds": 20}, "request_timeout_seconds": 1})
    plan = request_plan(configured)
    assert plan["estimated_low_seconds"] == 20
    assert plan["estimated_high_seconds"] == 21
    assert plan["confidence"] == "low"
    assert plan["confidence_details"]["fixed_fraction"] == pytest.approx(20 / 20.5)
    assert plan["confidence_details"]["drain_uncertainty_fraction"] == pytest.approx(1 / 20.5)
    assert plan["unknown_time_components"][0]["requests"] == 6
    assert plan["unknown_time_components"][0]["timeout_bound_seconds"] == 2


def test_medium_requires_every_finite_group_to_have_observations():
    configured = config(checks=["correctness", "json"], test_options={
        "correctness": {"samples": 64}, "json": {"samples": 64}})
    measured = observations(configured)
    assert request_plan(configured, observations=measured)["confidence"] == "low"
    measured["service"] += observations(configured, "json")["service"]
    assert request_plan(configured, observations=measured)["confidence"] == "medium"


def test_older_observations_without_tail_data_remain_low_confidence():
    configured = config()
    measured = observations(configured)
    for row in measured["service"]:
        for field in ("p99_ms", "max_ms", "quantiles_ms"):
            row.pop(field)
    plan = request_plan(configured, observations=measured)
    assert plan["confidence"] == "low"
    assert plan["unknown_time_components"] == []
    assert len(plan["time_components"]) == 1
    assert plan["estimated_low_seconds"] == .015
    assert plan["estimated_high_seconds"] == .036


def test_sequential_targets_sum_and_overlapping_targets_use_per_target_slots():
    configured = config(default_concurrency=4, concurrency=4, targets=[TARGET, {**TARGET, "name": "other"}],
                        test_options={"correctness": {"samples": 8}})
    sequential = request_plan(configured, observations=observations(configured, p50=100, p90=200))
    assert sequential["estimated_low_seconds"] == .411
    assert sequential["estimated_high_seconds"] == .871
    overlap = configured.model_copy(update={"overlap_models": True})
    measured = observations(overlap, p50=100, p90=200, concurrency=2)
    overlapping = request_plan(overlap, observations=measured)
    assert overlapping["estimated_low_seconds"] == .389
    assert overlapping["estimated_high_seconds"] == .734
    assert {item["concurrency"] for item in overlapping["time_components"]} == {2}


def test_time_limit_warns_when_cancellation_work_starts_before_cleanup_wait():
    configured = ConfigDraft.model_validate({"targets": [TARGET], "checks": ["cancellation", "recovery"],
        "max_duration_seconds": 2, "request_timeout_seconds": 30, "test_options": {"cancellation": {"cleanup_seconds": 5},
                                                  "recovery": {"sustained_seconds": 3}}})
    plan = request_plan(configured)
    assert plan["errors"] == []
    coverage = plan["time_warnings"][0]
    assert coverage["kind"] == "incomplete_coverage"
    assert "Recovery after load" in coverage["msg"]
    assert coverage["values"]["fully_known"] is False
    assert coverage["actions"][0] == {"label": "Use 38 s (covers fixed windows only)",
        "field": "max_duration_seconds", "value": 38}
    configured.max_duration_seconds = 6
    partial = request_plan(configured)
    assert partial["errors"] == []
    assert partial["time_warnings"][0]["kind"] == "incomplete_coverage"
    configured.max_duration_seconds = None
    assert request_plan(configured)["time_warnings"] == []


def test_concurrent_load_partial_fixed_windows_warn_instead_of_old_45_block():
    from tests.test_planning import load_config
    configured = load_config(duration=1, finish=30, concurrent=True, max_duration_seconds=.5)
    configured.load_test.patterns.constant.enabled = False
    plan = request_plan(configured)
    assert plan["errors"] == []
    coverage, risk = plan["time_warnings"]
    assert coverage["actions"][0] == {"label": "Use 31 s", "field": "max_duration_seconds", "value": 31}
    assert "Load test" in coverage["msg"]
    assert risk["kind"] == "estimate_risk"


def test_request_limit_names_cut_checks_and_provides_identical_action_data():
    configured = config(checks=["correctness", "json"], max_requests=7)
    plan = request_plan(configured)
    assert plan["planned_total"] == 12
    notice, = plan["request_warnings"]
    assert notice["kind"] == "incomplete_coverage"
    assert notice["cut_checks"] == ["json"]
    assert "JSON correctness" in notice["msg"]
    assert notice["actions"] == [{"label": "Use 12 total requests", "field": "max_requests", "value": 12},
                                  {"label": "Edit JSON correctness", "field": "test_options.json"}]
    assert configured.max_requests == 7
    configured.max_requests = None
    assert request_plan(configured)["request_warnings"] == []


def test_duration_requests_only_show_observation_counts_with_fully_comparable_measurements():
    from tests.test_planning import load_config
    configured = load_config(duration=5, concurrent=True)
    configured.load_test.patterns.concurrent.levels = [2]
    configured.load_test.patterns.constant.enabled = False
    profile = configured.load_test.profile.short
    measured = {"local": [{"family": "load.combinations.concurrent", "concurrency": 2, "stream": configured.stream,
        "output_cap": profile.output_tokens, "input_bucket": input_bucket(profile.input_tokens * 4),
        "n": 30, "p50_ms": 100, "p90_ms": 200}]}
    row = request_plan(configured, observations=measured)["rows"][0]
    assert row["kind"] == "duration"
    assert row["requests_per_target"] is None
    assert row["estimated_requests_per_target"] == 100
    assert row["estimate_source"] == "from your last run"
    for key, value in [("output_cap", profile.output_tokens * 2), ("input_bucket", "chars:0-255")]:
        changed = {"local": [{**measured["local"][0], key: value}]}
        assert "estimated_requests_per_target" not in request_plan(configured, observations=changed)["rows"][0]
    assert "estimated_requests_per_target" not in request_plan(configured)["rows"][0]
    configured.targets.append(configured.targets[0].model_copy(update={"name": "other"}))
    assert "estimated_requests_per_target" not in request_plan(configured, observations=measured)["rows"][0]
    both = measured | {"other": measured["local"]}
    assert request_plan(configured, observations=both)["rows"][0]["estimated_requests_per_target"] == 100
    differing = both | {"other": [{**measured["local"][0], "p50_ms": 200}]}
    assert "estimated_requests_per_target" not in request_plan(configured, observations=differing)["rows"][0]


def test_no_budget_recovery_prime_count_matches_inprocess_run(monkeypatch):
    async def scenario():
        from collections import Counter
        from giraffe import runner
        from tests.test_runner import FakeClient

        monkeypatch.setattr(runner, "LLMClient", FakeClient)
        configured = config(checks=["recovery"], sustained_seconds=0, max_requests=None)
        preview = request_plan(configured)
        report = await runner.run_suite(configured)
        counts = Counter(record.scenario for record in report.requests)
        assert counts["recovery_prime"] == 1
        assert preview["planned_total"] == len(report.requests) == 13
        assert {row["id"]: row["requests_per_target"] for row in preview["rows"]} == counts

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("confidence", ["high", "medium"])
def test_fixed_latency_inprocess_traffic_finishes_inside_estimated_range(monkeypatch, confidence):
    from tests.virtual_clock import run_virtual

    async def scenario():
        from giraffe import runner
        from tests.test_runner import FakeClient

        class FixedLatency(FakeClient):
            delay = .02

        monkeypatch.setattr(runner, "LLMClient", FixedLatency)
        if confidence == "high":
            from tests.test_planning import load_config
            configured = load_config(duration=1, finish=.05, rates=[50], request_timeout_seconds=.05)
        else:
            configured = config(test_options={"correctness": {"samples": 192, "concurrency": 4}})
        previous = await runner.run_suite(configured)
        summary = latency_summary(previous)
        measured = {target["name"]: target["measurements"] for target in summary["targets"]}
        preview = request_plan(configured, observations=measured)
        report = await runner.run_suite(configured)
        elapsed = report.observations["inference_duration_seconds"]
        assert preview["confidence"] == confidence
        assert preview["estimated_low_seconds"] <= elapsed <= preview["estimated_high_seconds"]
        assert math.isfinite(elapsed)

    run_virtual(monkeypatch, scenario())

@pytest.mark.parametrize("confidence", ["high", "medium"])
def test_fixed_latency_httpx_endpoint_finishes_inside_estimated_range(monkeypatch, confidence):
    from tests.virtual_clock import run_virtual
    from giraffe.client import LLMClient

    async def enter_mock_client(self):
        # MockTransport construction performs no real TLS/DNS I/O. Keep it on
        # this deterministic loop rather than scheduling a real worker thread.
        self._client = self._create_client()
        return self

    monkeypatch.setattr(LLMClient, "__aenter__", enter_mock_client)

    async def scenario():
        import asyncio
        import json
        import httpx
        from giraffe import runner

        original = httpx.AsyncClient
        calls = []

        async def endpoint(request):
            payload = json.loads(request.content)
            calls.append(payload)
            await asyncio.sleep(.02)
            prompt = payload["messages"][-1]["content"]
            answer = "25" if "17 cards" in prompt else "B" if "dax means" in prompt else "T8R2"
            return httpx.Response(200, json={"model": "test", "choices": [
                {"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 1}})

        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(endpoint), **kwargs))
        if confidence == "high":
            from tests.test_planning import load_config
            configured = load_config(duration=1, finish=.2, rates=[10], stream=False, request_timeout_seconds=.2)
        else:
            configured = config(stream=False, test_options={"correctness": {"samples": 192, "concurrency": 4}})
        previous = await runner.run_suite(configured)
        summary = latency_summary(previous)
        measured = {target["name"]: target["measurements"] for target in summary["targets"]}
        preview = request_plan(configured, observations=measured)
        report = await runner.run_suite(configured)
        assert calls and all(record.valid and record.status == "completed" for record in report.requests)
        assert preview["confidence"] == confidence
        # HTTPX setup can yield before the first dispatch. The headline explicitly
        # excludes setup/connection; retain all time after traffic starts.
        setup = min(record.dispatch_ms for record in report.requests) / 1000
        elapsed = round(report.observations["inference_duration_seconds"] - setup, 9)
        assert setup >= 0
        assert preview["estimated_low_seconds"] <= elapsed <= preview["estimated_high_seconds"]

    run_virtual(monkeypatch, scenario())

def test_report_latency_summary_drives_next_finite_plan(monkeypatch):
    async def scenario():
        from giraffe import runner
        from tests.test_runner import FakeClient

        monkeypatch.setattr(runner, "LLMClient", FakeClient)
        configured = config(test_options={"correctness": {"samples": 8, "concurrency": 2,
                                                         "max_output_tokens": 512}})
        report = await runner.run_suite(configured)
        summary = latency_summary(report)
        measured = {target["name"]: target["measurements"] for target in summary["targets"]}
        plan = request_plan(configured, observations=measured)
        assert plan["confidence"] == "low"
        assert plan["unknown_time_components"] == []
        assert plan["estimated_high_seconds"] > 0

    run_virtual(monkeypatch, scenario())


def test_long_traffic_plan_cap_and_optional_budgets_are_independent():
    from tests.test_planning import load_config
    configured = load_config(duration=3600, finish=30, rates=[25], max_duration_seconds=300, max_requests=100)
    plan = request_plan(configured)
    assert plan["planned_total"] == 90000
    assert plan["errors"] == []
    assert plan["time_warnings"][0]["kind"] == "incomplete_coverage"
    assert plan["time_warnings"][0]["actions"][0] == {"label": "Use 3,630 s", "field": "max_duration_seconds", "value": 3630}
    assert plan["request_warnings"][0]["kind"] == "incomplete_coverage"
    assert plan["request_warnings"][0]["actions"][0]["value"] == 90000
    assert configured.load_test.patterns.rates == [25]
    assert configured.load_test.schedule.duration_seconds == 3600
    configured.max_requests = configured.max_duration_seconds = None
    assert request_plan(configured)["request_warnings"] == request_plan(configured)["time_warnings"] == []


def test_budget_action_counts_other_checks_and_all_endpoints():
    from tests.test_planning import load_config
    configured = load_config(duration=2, rates=[25], max_requests=20,
        targets=[TARGET, {**TARGET, "name": "other"}])
    configured.checks = ["load", "correctness"]
    plan = request_plan(configured)
    assert plan["planned_per_target"] == 51
    assert plan["planned_total"] == plan["required_request_limit"] == 102
    assert plan["target_quotas"] == {"service": 10, "other": 10}
    notice, = plan["request_warnings"]
    assert notice["cut_checks"] == ["load_combinations"]
    assert notice["targets"] == [{"target": target, "quota": 10, "cut_checks": ["load_combinations"]} for target in ("service", "other")]
    assert "service:" in notice["msg"] and "other:" in notice["msg"]
    assert notice["actions"] == [{"label": "Use 102 total requests", "field": "max_requests", "value": 102},
        {"label": "Edit Load test", "field": "load_test.schedule.duration_seconds"}]
    assert plan["errors"] == []
    assert configured.max_requests == 20


def test_issue_example_suite_fixed_counts_match_inprocess_run(monkeypatch):
    async def scenario():
        from collections import Counter
        from giraffe import runner
        from tests.test_runner import FakeClient

        monkeypatch.setattr(runner, "LLMClient", FakeClient)
        configured = config(checks=["cancellation", "recovery", "prefix", "load", "sessions", "consistency", "tools"],
            max_requests=None, max_duration_seconds=None, stop_after_errors=100,
            forced_tool_diagnostic=True, sustained_seconds=.02,
            sessions={"delay_seconds": 0}, consistency={"levels": [1, 2]},
            test_options={"cancellation": {"cleanup_seconds": .001, "deadline_probe_ms": 5}},
            load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
                       "patterns": {"concurrent": {"levels": [1, 2]}, "constant": {"enabled": False}},
                       "schedule": {"duration_seconds": 1}})
        # Keep the duration-based part short; all finite counts retain issue settings.
        configured.load_test.schedule.duration_seconds = .02
        preview = request_plan(configured)
        report = await runner.run_suite(configured)
        counts = Counter(record.scenario for record in report.requests)
        mapping = {"limits.stop_control": ["stop_control"], "cancellation": ["limits", "cancellation_baseline", "client_cancel", "client_deadline", "cancellation_probe"],
                   "prefix": [name for name in counts if name.startswith("prefix_")],
                   "consistency": [name for name in counts if name.startswith("consistency_")],
                   "tools": [name for name in counts if name.startswith("tools_")]}
        for row in preview["rows"]:
            if row["kind"] == "exact" and row["requests_per_target"]:
                assert sum(counts[name] for name in mapping.get(row["id"], [row["id"]])) == row["requests_per_target"], row
        assert counts["recovery_prime"] == 1
        assert preview["planned_total"] is None
        assert {row["kind"] for row in preview["rows"] if row["id"].startswith("load_") and row["id"] != "load_calibration"} == {"duration"}

    run_virtual(monkeypatch, scenario())


def test_concurrent_load_plan_windows_and_calibration_bounds_match_inprocess_run(monkeypatch):
    async def scenario():
        from giraffe.load_test import execute
        from giraffe.runner import _Run
        from tests.test_load_test_phase_a import Client, config as load_configuration
        configured = load_configuration()
        configured.load_test.schedule.duration_seconds = .06
        preview = request_plan(configured)
        run = _Run(configured, None, None)
        load = await execute(run, configured.targets[0], Client())
        rows = {row["id"]: row for row in preview["rows"]}
        calibration_count = sum("calibration" in record.scenario for record in run.records)
        assert calibration_count == rows["load_calibration"]["requests_per_target"] == 0
        assert rows["load_calibration"]["kind"] == "exact"
        assert load["plan"]["configured_load_seconds"] == preview["configured_load_seconds"] == .06
        assert len(load["points"]) == 1
        assert rows["load_combinations"]["kind"] == "duration"
        assert rows["load_combinations"]["requests_per_target"] is None
        assert len(run.records) > calibration_count

    run_virtual(monkeypatch, scenario())


def test_finite_gather_batches_use_slowest_comparable_fixture_per_batch(monkeypatch):
    from giraffe import planning

    configured = config(checks=["serving"], samples=3)
    generated = builtin_fixtures(configured)
    # Distinct input shapes keep separate latency cohorts even when both use
    # the same configured output allowance.
    generated["short"][1] = generated["short"][1].model_copy(update={"input_chars": 2048})
    monkeypatch.setattr(planning, "builtin_fixtures", lambda *args, **kwargs: generated)
    fixtures = generated["short"]
    measured = {"service": [{"family": "serving", "concurrency": 1, "stream": configured.stream,
        "output_cap": spec.max_tokens, "input_bucket": input_bucket(spec.input_chars),
        **tail(delay, 2 * delay)} for spec, delay in zip(fixtures, [10, 100])]}
    plan = request_plan(configured, observations=measured)
    # Finite-cohort variance uses Student-t rather than known-variance z.
    assert plan["estimated_low_seconds"] == .055
    assert plan["estimated_high_seconds"] == .285
    assert plan["confidence"] == "low"


def test_nonstream_consistency_summary_drives_its_next_estimate(monkeypatch):
    async def scenario():
        from giraffe import runner
        from tests.test_runner import FakeClient

        class NonstreamClient(FakeClient):
            async def execute(self, spec, **kwargs):
                record = await super().execute(spec, **kwargs)
                record.stream = self.config.stream and spec.stream
                return record

        monkeypatch.setattr(runner, "LLMClient", NonstreamClient)
        configured = config(checks=["consistency"], stream=False, consistency={"levels": [1, 2],
                            "shapes": ["short"], "prompts_per_shape": 2, "repetitions": 2})
        report = await runner.run_suite(configured)
        summary = latency_summary(report)
        measured = {target["name"]: target["measurements"] for target in summary["targets"]}
        plan = request_plan(configured, observations=measured)
        assert plan["confidence"] == "low"
        assert plan["unknown_time_components"] == []
        assert plan["estimated_high_seconds"] > 0

    run_virtual(monkeypatch, scenario())


def test_context_preparation_keeps_locally_sized_batch_duration_unknown():
    configured = config(checks=["context"])
    plan = request_plan(configured, observations=observations(configured, "context"))
    assert plan["time_components"] == []
    assert [item["id"] for item in plan["unknown_time_components"]] == ["context_first_batch"]
    assert plan["unknown_time_components"][0]["requests"] == 6
    assert plan["confidence"] == "low"


def test_standalone_tool_observations_do_not_predict_conversation_histories():
    from pathlib import Path
    import yaml
    from giraffe.tool_checks import default_tool_fixture, resolved_tool_fixtures, resolved_tool_modes

    values = yaml.safe_load((Path(__file__).parents[1] / "examples/tool-result-conversation.yaml").read_text())
    values["tool_checks"]["fixtures"] = [default_tool_fixture().model_dump(mode="json")]
    values["samples"] = 1
    configured = RunConfig.model_validate(values)
    measured = {"local": [{"family": "tools", "concurrency": 1, "stream": mode == "stream",
        "output_cap": configured.max_output_tokens,
        "input_bucket": input_bucket(sum(len(message.content) for message in fixture.messages)),
        "n": 10, "p50_ms": 10, "p90_ms": 20}
        for fixture in resolved_tool_fixtures(configured) for mode in resolved_tool_modes(configured)]}
    plan = request_plan(configured, observations=measured)
    assert plan["estimated_seconds"] is None
    assert plan["unknown_time_components"][0]["id"] == "tools"
    assert plan["unknown_time_components"][0]["requests"] == 6
    assert plan["confidence"] == "low"


def test_validation_preview_does_not_build_large_effective_fixture_inputs(monkeypatch):
    from giraffe import planning

    configured = config(checks=["context", "correctness", "consistency"], context_limit=1000000)
    calls, original = [], planning.builtin_fixtures

    def fixture_call(configuration, **kwargs):
        calls.append((configuration.context_limit, kwargs))
        return original(configuration, **kwargs)

    monkeypatch.setattr(planning, "builtin_fixtures", fixture_call)
    request_plan(configured)
    assert calls == [(128, {}), (configured.max_output_tokens + 512, {})]


def test_overlapping_targets_keep_concurrency_bounds_while_refilling(monkeypatch):
    import asyncio
    from giraffe import runner
    from tests.test_runner import FakeClient
    from tests.virtual_clock import run_virtual

    class PooledClient(FakeClient):
        delay = .01

        def __init__(self, target, configuration, *, max_connections=None):
            super().__init__(target, configuration, max_connections=max_connections)
            self.slots = asyncio.Semaphore(max_connections)

        async def execute(self, spec, **kwargs):
            async with self.slots:
                return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", PooledClient)
    configured = config(targets=[TARGET, {**TARGET, "name": "other"}], overlap_models=True, concurrency=4,
                        test_options={"correctness": {"concurrency": 3, "samples": 6}})
    preview = request_plan(configured, observations=observations(configured, concurrency=3, p50=9, p90=15))
    assert preview["estimated_low_seconds"] == .017
    # Worker replenishment removes the old configured gather barriers while
    # retaining both the requested ceiling and shared-pool contention bounds.
    assert preview["estimated_high_seconds"] == .064
    assert {item["configured_concurrency"] for item in preview["time_components"]} == {3}
    assert {item["concurrency"] for item in preview["time_components"]} == {3}
    async def scenario():
        previous = await runner.run_suite(configured)
        summary = latency_summary(previous)
        measured = {target["name"]: target["measurements"] for target in summary["targets"]}
        preview = request_plan(configured, observations=measured)
        report = await runner.run_suite(configured)
        assert preview["confidence"] == "low"
        assert preview["estimated_low_seconds"] <= report.observations["inference_duration_seconds"] <= preview["estimated_high_seconds"]

    run_virtual(monkeypatch, scenario())


def test_arrival_pending_queue_needs_multiple_drain_waves(monkeypatch):
    async def scenario():
        from giraffe.load_test import execute
        from giraffe.runner import _Run
        from tests.test_load_test_phase_a import Client
        from tests.test_planning import load_config
        configured = load_config(duration=1, finish=.2, rates=[10000], concurrency=1)
        preview = request_plan(configured)
        assert preview["estimated_low_seconds"] == 1
        assert preview["estimated_high_seconds"] == 1.2
        assert preview["unknown_time_components"] == []
        assert not any(item["id"] == "arrivals_pending" for item in preview["time_timeline"])
        # Admission never queues full-slot arrivals. Run a tiny point after validating
        # its one-second public config so this regression does not wait on wall time.
        configured.load_test.schedule.duration_seconds = .02
        run = _Run(configured, None, None)
        observation = await execute(run, configured.targets[0], Client((.01,)))
        point = observation["points"][0]
        assert point["local_drops"] > 0
        assert point["dispatched"] + point["not_sent"] == point["scheduled"]
        assert all(record.overlap <= 1 for record in run.records)

    run_virtual(monkeypatch, scenario())


def test_canonical_warnings_include_time_coverage_and_estimate_risk_once():
    configured = config(checks=["load"], max_duration_seconds=5,
                        load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
                                   "patterns": {"concurrent": {"enabled": False}, "rates": [1]},
                                   "schedule": {"duration_seconds": 20}})
    plan = request_plan(configured)
    assert {notice["kind"] for notice in plan["time_warnings"]} == {"incomplete_coverage", "estimate_risk"}
    for notice in plan["time_warnings"]:
        assert plan["warnings"].count(notice["msg"]) == 1


def test_more_endpoints_than_slots_accounts_for_serial_finite_traffic(monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        from giraffe import runner
        from tests.test_runner import FakeClient

        class FixedLatency(FakeClient):
            delay = 3 / 256  # Exact binary delay keeps virtual clock boundaries stable.

        monkeypatch.setattr(runner, "LLMClient", FixedLatency)
        configured = config(targets=[TARGET, {**TARGET, "name": "other"}],
                            overlap_models=True, concurrency=1,
                            test_options={"correctness": {"samples": 3}})
        preview = request_plan(configured, observations=observations(configured, concurrency=1, p50=9, p90=15))
        assert preview["confidence"] == "medium"
        assert preview["estimated_low_seconds"] == .044
        assert preview["estimated_high_seconds"] == .089
        previous = await runner.run_suite(configured)
        summary = latency_summary(previous)
        measured = {target["name"]: target["measurements"] for target in summary["targets"]}
        preview = request_plan(configured, observations=measured)
        report = await runner.run_suite(configured)
        assert len(report.requests) == 6
        assert preview["estimated_low_seconds"] <= report.observations["inference_duration_seconds"] <= preview["estimated_high_seconds"]

    run_virtual(monkeypatch, scenario())


def test_spaced_arrivals_do_not_assume_the_pending_queue_is_full(monkeypatch):
    async def scenario():
        from giraffe.load_test import execute
        from giraffe.runner import _Run
        from tests.test_load_test_phase_a import Client
        from tests.test_planning import load_config
        configured = load_config(duration=1, finish=.2, rates=[25], concurrency=1)
        preview = request_plan(configured)
        assert preview["unknown_time_components"] == []
        assert preview["estimated_low_seconds"] == 1
        assert preview["estimated_high_seconds"] == 1.2
        configured.load_test.schedule.duration_seconds = .1
        run = _Run(configured, None, None)
        observation = await execute(run, configured.targets[0], Client((.005,)))
        point = observation["points"][0]
        assert point["local_drops"] == point["not_sent"] == 0
        assert point["dispatched"] == point["scheduled"] == 3
        assert not any(item["id"] == "arrivals_pending" for item in preview["time_timeline"])

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("global_stream", [False, True])
@pytest.mark.parametrize("response_mode", ["stream", "complete"])
def test_logprob_consistency_uses_exact_response_mode_observations(response_mode, global_stream):
    from giraffe.logprob_workload import logprob_fixtures

    configured = config(checks=["consistency"], stream=global_stream, consistency={"levels": [1, 3], "shapes": ["short"],
                        "repetitions": 2, "logprobs": {"priming_rounds": 1, "response_mode": response_mode}})
    template = logprob_fixtures(configured, builtin_fixtures(configured))["short"]
    measured = {"service": [{"family": "consistency", "concurrency": level, "stream": response_mode == "stream",
        "output_cap": template.max_tokens, "input_bucket": input_bucket(template.input_chars),
        **tail(10, 20, n=6)} for level in (1, 3)]}
    plan = request_plan(configured, observations=measured)
    assert plan["confidence"] == "low"
    assert plan["unknown_time_components"] == []
    # Explicit round batches retain their scheduling model; six-sample cohorts
    # widen the range through finite-cohort t uncertainty, not altered barriers.
    assert plan["estimated_low_seconds"] == .097
    assert plan["estimated_high_seconds"] == .241

    incompatible = {"service": [{**row, "stream": not row["stream"], **tail(1000, 2000, n=6)}
                                for row in measured["service"]]}
    unknown = request_plan(configured, observations=incompatible)
    assert len(unknown["unknown_time_components"]) == 2
    assert unknown["estimated_low_seconds"] is unknown["estimated_high_seconds"] is None

    mixed = request_plan(configured, observations={"service": measured["service"] + incompatible["service"]})
    assert mixed["unknown_time_components"] == []
    assert mixed["estimated_low_seconds"] == plan["estimated_low_seconds"]
    assert mixed["estimated_high_seconds"] == plan["estimated_high_seconds"]


def test_recovery_cleanup_wait_remains_when_sustained_duration_is_zero():
    configured = config(checks=["cancellation", "recovery"], sustained_seconds=0,
                        test_options={"cancellation": {"cleanup_seconds": 4}})
    plan = request_plan(configured)
    assert plan["minimum_seconds"] == 4
    assert {item["id"] for item in plan["time_components"]} == {"recovery_wait"}
    assert plan["estimated_low_seconds"] == 4
    assert plan["estimated_high_seconds"] == 4


@pytest.mark.parametrize("budget, warns", [(89, True), (90, False), (91, False)])
def test_time_risk_uses_full_timeout_bound_and_suppresses_connection_warning_when_it_fits(budget, warns):
    configured = config(checks=["access", "correctness"], max_duration_seconds=budget)
    plan = request_plan(configured)
    assert sum(item["high_seconds"] for item in plan["time_timeline"]) == 90
    assert any(item["kind"] == "estimate_risk" for item in plan["time_warnings"]) is warns
    assert any("Endpoint response for service: the first request" in line for item in plan["time_warnings"] for line in item["details"]) is warns
    if not warns:
        assert plan["time_warnings"] == plan["errors"] == []


def test_time_risk_remains_when_workload_has_no_usable_duration_bound():
    from giraffe.planning import _time_plan

    configured = config(checks=["generation"], max_duration_seconds=7200)
    plan = _time_plan(configured, [{"id": "generation", "title": "Generation speed",
                                   "requests_per_target": None, "kind": "bounded"}], None)
    notice, = plan["time_warnings"]
    assert notice["kind"] == "estimate_risk"
    assert any("completion time cannot be bounded" in line for line in notice["details"])
