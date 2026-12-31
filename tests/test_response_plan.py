"""Shared response work, preparation and check evidence stay in step."""

import pytest

from giraffe import clock, runner, states
from giraffe.conditions import planned_conditions
from giraffe.models import ConfigDraft, RunConfig
from giraffe.planning import count_plan, request_plan
from tests.test_runner import FakeClient
from tests.virtual_clock import run_virtual


CHECKS = ["access", "serving", "first_output", "generation"]
TARGET = {"name": "one", "url": "http://local", "model": "m"}
OPTIONS = {
    "access": {"request_timeout_seconds": 2},
    "serving": {"samples": 2, "max_output_tokens": 80, "request_timeout_seconds": 7},
    "generation": {"samples": 3},
}
COUNTS = [("initial", 1), ("warm", 2), ("access", 0), ("serving", 0),
          ("first_output", 0), ("generation", 3)]


def configured(**overrides):
    return RunConfig(**({"targets": [TARGET], "checks": CHECKS, "test_options": OPTIONS} | overrides))


@pytest.fixture
def sent(monkeypatch):
    calls = []

    class RecordingClient(FakeClient):
        initial_slow = True
        scenarios = []
        closed = []

        async def execute(self, spec, **kwargs):
            calls.append((self.target.name, spec))
            return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", RecordingClient)
    return calls


def run(monkeypatch, config):
    return run_virtual(monkeypatch, runner.run_suite(config))


def selected_specs(sent):
    return [(spec.scenario, spec.fixture_id, spec.request_timeout_seconds, spec.max_tokens,
             spec.deadline_source, spec.timeout_check) for _, spec in sent]


def test_six_shared_requests_and_their_distinct_evidence(monkeypatch, sent):
    config = configured()
    draft = ConfigDraft.model_validate(config.model_dump())
    for settings in [config, draft]:
        for preview in [count_plan, request_plan]:
            plan = preview(settings)
            assert [(row["id"], row["requests_per_target"]) for row in plan["rows"]] == COUNTS
            assert plan["planned_total"] == plan["minimum_reserved_per_target"] == 6
        assert [cell["condition"]["id"] for cell in planned_conditions(settings)] == ["initial", "generation"]
    report = run(monkeypatch, config)
    assert selected_specs(sent) == [
        ("initial", "short.code.v2", 2, 80, "check", "access"),
        ("warm", "short.code.v2", 7, 80, "check", "serving"),
        ("warm", "short.copy.v2", 7, 80, "check", "serving"),
        *[("generation", "generation.copy.v1", 300, config.max_output_tokens, "run", None)] * 3,
    ]
    assert [spec.options for _, spec in sent] == [{"temperature": 0}] * 3 + [{}] * 3
    records = report.requests
    result = {check.id: check for check in report.checks}
    assert [result[check].evidence_ids for check in CHECKS] == [
        [record.id for record in records[start:]] for start in (0, 0, 1, 3)]
    assert "first_output" in records[0].check_ids and records[0].first_output_ms == 500
    assert result["first_output"].metrics["first_output_p95_ms"] == 2
    assert report.manifest["prerequisites"] == {
        "access": ["initial"], "serving": ["warm"], "first_output": ["initial", "warm"]}
    assert report.manifest["effective_initial"] == config.effective_initial()
    assert report.manifest["effective_checks"] == {check: config.effective_check(check) for check in CHECKS}


@pytest.mark.parametrize(("checks", "scenario_timeouts"), [
    (["generation"], [("initial", 300, None), *[("generation", 3, "generation")] * 3]),
    (["first_output"], [("initial", 3, "first_output"), *[("warm", 3, "first_output")] * 4]),
    (["access", "first_output"], [("initial", 2, "access"), *[("warm", 3, "first_output")] * 4]),
    (["first_output", "serving"], [("initial", 7, "serving"), *[("warm", 7, "serving")] * 2]),
    (["access", "first_output", "serving"],
     [("initial", 2, "access"), *[("warm", 7, "serving")] * 2]),
])
def test_initial_and_warm_use_independent_selected_overrides(monkeypatch, sent, checks, scenario_timeouts):
    config = configured(checks=checks, samples=4, test_options=OPTIONS | {
        "generation": {"samples": 3, "request_timeout_seconds": 3},
        "first_output": {"request_timeout_seconds": 3, "max_output_tokens": 48},
    })
    plan = request_plan(config)
    initial = next(row for row in plan["time_timeline"] if row["id"] == "initial")
    legacy_check = "access" if "access" in checks else "serving"
    assert initial["field"] == f"test_options.{legacy_check}.request_timeout_seconds"
    assert initial["high_seconds"] == scenario_timeouts[0][1]
    assert plan["planned_total"] == len(scenario_timeouts)
    run(monkeypatch, config)
    assert [(spec.scenario, spec.request_timeout_seconds, spec.timeout_check)
            for _, spec in sent] == scenario_timeouts


def test_short_budget_keeps_preview_and_only_dispatches_admitted_work(monkeypatch, sent):
    config = configured(max_requests=5)
    plan = count_plan(config)
    assert plan["planned_total"] == 6
    report = run(monkeypatch, config)
    assert [spec.scenario for _, spec in sent] == ["initial", "warm", "warm", "generation", "generation"]
    assert report.abort_reason == "maximum request budget reached"
    assert report.observations["request_counts"]["budget_counted"] == 5


@pytest.mark.parametrize("failed_target", [False, True])
def test_two_targets_and_a_local_restart_abort(monkeypatch, sent, failed_target):
    config = configured(targets=[TARGET, TARGET | {"name": "two"}],
                        restart_target="two" if failed_target else None)
    report = run(monkeypatch, config)
    expected_names = ["one"] if failed_target else ["one", "two"]
    assert [target for target, _ in sent] == [name for name in expected_names for _ in range(6)]
    targets_by_id = {record.id: record.target for record in report.requests}
    for check in report.checks:
        if check.id not in CHECKS:
            continue
        assert all(targets_by_id[id_] == check.target for id_ in check.evidence_ids)
        if check.target == "two" and failed_target:
            assert not check.evidence_ids
        else:
            assert len(check.evidence_ids) == dict(zip(CHECKS, (6, 6, 5, 3)))[check.id]


def test_successful_restart_substitutes_a_budget_exempt_readiness_request(monkeypatch, sent):
    async def complete_hook(run, target):
        run.observations[target.name]["restart"] = {
            "status": states.RESTART_HOOK_COMPLETED, "started_monotonic": clock.monotonic()}
        return True

    monkeypatch.setattr(runner, "_restart", complete_hook)
    config = configured(targets=[TARGET | {"restart_command": ["true"]}], restart_target="one")
    plan = count_plan(config)
    assert [(row["id"], row["requests_per_target"]) for row in plan["rows"]
            if row["id"] in ("initial", "restart_readiness")] == [("initial", 1), ("restart_readiness", None)]
    report = run(monkeypatch, config)
    assert selected_specs(sent)[0] == (states.SETUP_PROBE_READINESS, "short.code.v2", 2, 80, "check", "access")
    assert [spec.scenario for _, spec in sent[1:]] == ["warm", "warm", "generation", "generation", "generation"]
    assert report.observations["request_counts"]["budget_counted"] == 5
    assert report.observations["request_counts"]["budget_exempt_by_reason"] == {"restart_readiness": 1}


def test_first_answer_limit_changes_verdict_without_changing_work(monkeypatch, sent):
    reports, calls = [], []
    for limit in (3, 1):
        config = configured(test_options=OPTIONS | {
            "first_output": {"limits": {"first_output_ms": limit}},
        })
        reports.append(run(monkeypatch, config))
        calls.append([spec.model_dump() for _, spec in sent])
        sent.clear()
    assert calls[0] == calls[1]
    assert reports[0].manifest["fixture_pack"] == reports[1].manifest["fixture_pack"]
    for report, expected in zip(reports, ("pass", "fail")):
        first_answer = next(check for check in report.checks if check.id == "first_output")
        assert first_answer.status == expected
        assert first_answer.metrics["first_output_p95_ms"] == 2


@pytest.mark.parametrize(("budget", "probe_sent"), [(6, False), (7, True)])
def test_token_probe_runs_between_initial_and_warm_only_with_spare_budget(monkeypatch, sent, budget, probe_sent):
    from giraffe.models import RequestSpec

    class ProbeClient(runner.LLMClient):
        observed = False

        def token_evidence_probe(self):
            return RequestSpec(
                fixture_id="performance-evidence", scenario=states.SETUP_PROBE_PERFORMANCE_EVIDENCE,
                check_ids=[], messages=[{"role": "user", "content": "Reply with 1."}],
                max_tokens=16, request_timeout_seconds=self.config.request_timeout_seconds,
                workload={"performance_evidence_probe": True, "role": "setup"},
            ) if not self.observed else None

        def observe_token_evidence_probe(self, record):
            self.observed = True
            return self.finish_token_evidence_probe("Observed")

        def finish_token_evidence_probe(self, reason, *, interrupted=False):
            return {"status": states.TOKEN_EVIDENCE_OBSERVED if self.observed else states.TOKEN_EVIDENCE_UNVERIFIED,
                    "logprobs": states.TOKEN_EVIDENCE_SUPPORTED if self.observed else states.TOKEN_EVIDENCE_UNVERIFIED,
                    "usage": states.TOKEN_EVIDENCE_SUPPORTED if self.observed else states.TOKEN_EVIDENCE_UNVERIFIED,
                    "reason": reason}

    monkeypatch.setattr(runner, "LLMClient", ProbeClient)
    config = configured(max_requests=budget)
    assert count_plan(config)["planned_total"] == 6
    report = run(monkeypatch, config)
    setup = [states.SETUP_PROBE_PERFORMANCE_EVIDENCE] if probe_sent else []
    assert [spec.scenario for _, spec in sent] == [
        "initial", *setup, "warm", "warm", "generation", "generation", "generation"]
    assert report.observations["request_counts"]["budget_counted"] == budget
    for check in report.checks:
        if check.id in CHECKS:
            assert len(check.evidence_ids) == dict(zip(CHECKS, (6, 6, 5, 3)))[check.id]


def test_catalog_covers_all_checks_and_keeps_settings_association_order():
    from giraffe.check_catalog import CHECK_CATALOG, selected_work
    from giraffe.models import CHECK_NAMES, RunConfig
    from giraffe.workloads import WORKLOAD_CHECKS

    assert set(CHECK_CATALOG) == set(CHECK_NAMES)
    assert all(check.id == name and check.work and check.evaluation_family
               for name, check in CHECK_CATALOG.items())
    assert all(set(check.settings_fields) <= RunConfig.model_fields.keys() for check in CHECK_CATALOG.values())
    expected = {
        "prefix": {"prefix"}, "prefill": {"prefill"}, "sessions": {"sessions"}, "multi_user": {"multi_user"},
        "gateway_access": {"gateway_access"}, "gateway_policy": {"gateway_policy"},
        "gateway_attribution": {"gateway_attribution"}, "consistency": {"consistency"},
        "tool_calling": {"tools"}, "forced_tool_diagnostic": {"tools"}, "tool_checks": {"tools"},
        "load_test": {"load"}, "scale_down": {"scale_down"},
    }
    assert list(WORKLOAD_CHECKS.items()) == list(expected.items())
    assert selected_work(reversed(CHECKS)) == {"initial", "warm", "generation"}


@pytest.mark.parametrize("ready", [True, False])
def test_restart_prepares_initial_fixture_even_without_response_batches(monkeypatch, sent, ready):
    async def complete_hook(run, target):
        run.observations[target.name]["restart"] = {
            "status": states.RESTART_HOOK_COMPLETED, "started_monotonic": clock.monotonic()}
        return True

    async def check_ready(self, deadline):
        return ready

    monkeypatch.setattr(runner, "_restart", complete_hook)
    monkeypatch.setattr(runner.LLMClient, "ready", check_ready)
    config = configured(checks=["json"], targets=[TARGET | {"restart_command": ["true"]}],
                        restart_target="one", readiness_timeout_seconds=.2)
    plan = count_plan(config)
    assert "initial" not in {row["id"] for row in plan["rows"]}
    report = run(monkeypatch, config)
    restart = report.observations["targets"]["one"]["restart"]
    if ready:
        assert restart["status"] == states.RESTART_READY
        assert selected_specs(sent)[0] == (states.SETUP_PROBE_READINESS, "short.code.v2",
                                          config.request_timeout_seconds, config.max_output_tokens, "run", None)
        assert report.observations["request_counts"]["budget_exempt_by_reason"] == {"restart_readiness": 1}
    else:
        assert restart["status"] == states.RESTART_BLOCKED
        assert restart["reason"] == "No successful inference within readiness budget"
        assert not sent
        assert report.observations["request_counts"]["budget_counted"] == 0


def test_catalog_rejects_duplicate_ids():
    from giraffe.check_catalog import CheckDefinition, _index_checks

    with pytest.raises(ValueError, match="Duplicate check ID"):
        _index_checks((CheckDefinition("access", ("initial",), "responses"),
                       CheckDefinition("access", ("warm",), "responses")))


# A work probe replaces expensive traffic after dispatch. The other rows run
# their short fake requests through the regular runner and assert the scenarios.
@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize(("check", "work", "family", "work_probe", "eval_probe"), [
    ("access", ("initial",), "responses", None, "runner.evaluate_access"),
    ("serving", ("initial", "warm"), "responses", None, "runner.evaluate_serving"),
    ("first_output", ("initial", "warm"), "responses", None, "runner.evaluate_first_answer"),
    ("generation", ("initial", "generation"), "responses", None, "runner.evaluate_generation"),
    ("context", ("context",), "context", "runner.execute_context", "runner.evaluate_context"),
    ("correctness", ("correctness", "pack_control", "pack_loaded"), "answers", None, "runner.evaluate_answer_counts"),
    ("json", ("json",), "answers", None, "runner.evaluate_answer_counts"),
    ("cancellation", ("cancellation",), "stress", None, "stress_evaluation.evaluate_cancellation"),
    ("recovery", ("recovery",), "stress", None, "stress_evaluation.evaluate_recovery"),
    ("gpu", ("gpu",), "stress", "runner._finish_gpu_observation", "telemetry.assess_gpu"),
    ("prefix", ("prefix",), "stress", "workloads.prefixes", "interaction_evaluation.evaluate_workload"),
    ("prefill", ("prefill",), "stress", "prefill.execute", "prefill.result"),
    ("sessions", ("sessions",), "interactions", "workloads.sessions", "interaction_evaluation.evaluate_workload"),
    ("multi_user", ("multi_user",), "interactions", "multi_user.execute", "multi_user.result"),
    ("consistency", ("consistency",), "interactions", "workloads.consistency", "interaction_evaluation.evaluate_workload"),
    ("tools", ("tools",), "interactions", "workloads.tools", "interaction_evaluation.evaluate_workload"),
    ("load", ("load_test",), "stress", "load_test.execute", "load_test.result"),
    ("knee", ("knee",), "stress", "knee.execute", "knee.result"),
    ("scale_down", ("scale_down",), "stress", "scale_down.execute", "scale_down.result"),
    ("gateway_access", ("gateway_access",), "gateway", "gateway_access.execute", "gateway_access.result"),
    ("gateway_policy", ("gateway_policy",), "gateway", "gateway_policy.execute", "gateway_policy.result"),
    ("gateway_attribution", ("gateway_attribution",), "gateway", "gateway_attribution.execute", "gateway_attribution.result"),
])
def test_selected_catalog_entry_reaches_work_and_evaluator(monkeypatch, sent, check, work, family,
                                                          work_probe, eval_probe):
    from importlib import import_module

    from giraffe.check_catalog import CHECK_CATALOG, selected_work

    entry = CHECK_CATALOG[check]
    assert (entry.work, entry.evaluation_family) == (work, family)
    assert selected_work([check]) == set(work)
    if check == "gateway_access":
        from tests.test_gateway_access import config
        settings = config()
    elif check == "gateway_policy":
        from tests.test_gateway_policy import configuration
        settings = configuration()
    elif check == "gateway_attribution":
        from tests.test_gateway_attribution import config
        settings = config()
    else:
        overrides = {"scale_down": {"target": "one"}} if check == "scale_down" else {}
        settings = configured(checks=[check], samples=2, sustained_seconds=.03, **overrides)

    dispatched = []

    async def record_work(*args, **kwargs):
        dispatched.append(args[1].name)

    if work_probe:
        monkeypatch.setattr(f"giraffe.{work_probe}", record_work)

    evaluated = []
    module, name = eval_probe.split(".")
    owner = import_module(f"giraffe.{module}")
    evaluate = getattr(owner, name)

    def record_evaluation(*args, **kwargs):
        evaluated.append(True)
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(owner, name, record_evaluation)
    report = run(monkeypatch, settings)
    result, = [row for row in report.checks if row.id == check]
    assert result.status != "skipped"
    assert evaluated
    scenarios = list(dict.fromkeys(spec.scenario for _, spec in sent))
    if work_probe:
        assert dispatched == [settings.targets[0].name]
        assert not scenarios
    elif check in {"correctness", "json"}:
        assert {scenario.split("_c")[0] for scenario in scenarios} == {check}
    elif check == "cancellation":
        assert scenarios == ["stop_control", "limits", "cancellation_baseline", "client_cancel",
                             "cancellation_probe", "client_deadline"]
    elif check == "recovery":
        assert scenarios == ["recovery_prime", "recovery_baseline", "sustained", "recovery"]
    else:
        assert scenarios == list(work)


def test_default_check_selection_and_result_order_keep_skips_and_omissions(monkeypatch, sent):

    default = RunConfig(targets=[TARGET])
    assert default.checks == ["access", "serving", "correctness", "first_output"]
    core_order = ["access", "serving", "first_output", "generation", "load", "context", "correctness",
                  "json", "cancellation", "recovery", "gpu"]

    async def reports():
        default_report = await runner.run_suite(default)
        mixed = configured(checks=["tools", "generation", "prefix"])
        return default_report, await runner.run_suite(mixed)

    default_report, mixed_report = run_virtual(monkeypatch, reports())
    assert [row.id for row in default_report.checks] == core_order
    assert {row.id for row in default_report.checks if row.status != "skipped"} == set(default.checks)
    assert [row.id for row in mixed_report.checks] == [*core_order, "prefix", "tools"]
    assert {row.id for row in mixed_report.checks if row.status != "skipped"} == {"generation", "prefix", "tools"}
