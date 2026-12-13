"""The cancellation recipe is the one source for the check's planned and sent requests."""

from collections import Counter

import pytest

from giraffe import planning
from giraffe.cancellation_recipe import BACKEND_STEP, RecipeStep, cancellation_recipe
from giraffe.conditions import planned_conditions
from giraffe.fixtures import builtin_fixtures
from giraffe.models import Limits, RequestRecord, RunConfig, Target
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.virtual_clock import run_virtual


def sim_config(endpoint, *, samples=None, max_requests=200, backend="off"):
    options = {"backend_verification": backend, "cancel_after_chunks": 5, "cleanup_seconds": .03}
    if samples is not None:
        options["samples"] = samples
    return RunConfig(targets=[dict(name="fixture", url=endpoint.url, model="fake-model")],
                     checks=["cancellation"], max_requests=max_requests, max_duration_seconds=60,
                     request_timeout_seconds=2, retention="all", sustained_seconds=.015,
                     limits={"min_samples": 2, "regression_percent": 1000000},
                     test_options={"cancellation": options})


def run_cancellation(monkeypatch, **settings):
    async def scenario():
        with SimEndpoint(first_token_delay=.002, chunk_delay=.003) as endpoint:
            configuration = sim_config(endpoint, **settings)
            report = await run_suite(configuration)
            return configuration, report, len(endpoint.requests)
    return run_virtual(monkeypatch, scenario())


def recipe_for(configuration):
    return cancellation_recipe(configuration.effective_check("cancellation"),
                               builtin_fixtures(configuration)["limits"])


def cancellation_conditions(configuration):
    return [(entry["condition"]["id"], entry["planned"], entry["planned_kind"])
            for entry in planned_conditions(configuration) if entry["condition"]["check"] == "cancellation"]


@pytest.mark.parametrize("samples", [1, None, 4])
def test_preview_counts_equal_requests_sent_on_fake_endpoint(monkeypatch, samples):
    configuration, report, received = run_cancellation(monkeypatch, samples=samples)
    recipe = recipe_for(configuration)
    exact = [step for step in recipe if step.kind == "exact"]
    assert received == len(report.requests)
    sent = [record.scenario for record in report.requests
            if "cancellation" in record.check_ids and not record.scenario.startswith("backend_")]
    assert Counter(sent) == {step.scenario: step.count for step in exact}
    assert list(dict.fromkeys(sent)) == [step.scenario for step in exact]
    assert cancellation_conditions(configuration) == [(step.scenario, step.count, step.kind) for step in exact]
    rows = {row["id"]: row for row in planning.count_plan(configuration)["rows"]}
    assert rows["limits.stop_control"]["requests_per_target"] == exact[0].count
    assert rows["cancellation"]["requests_per_target"] == sum(step.count for step in exact[1:])


def test_recipe_literal():
    def recipe(**options):
        configuration = RunConfig(targets=[Target(name="local", model="test", url="http://localhost:11434/v1")],
                                  checks=["cancellation"], test_options={"cancellation": options})
        return recipe_for(configuration)

    def steps(samples, normal):
        return (RecipeStep("stop_control", 1, "exact"), RecipeStep("limits", normal, "exact"),
                RecipeStep("cancellation_baseline", 1, "exact"), RecipeStep("client_cancel", 1, "exact"),
                RecipeStep("cancellation_probe", samples, "exact"), RecipeStep("client_deadline", 1, "exact"))

    assert recipe() == steps(6, 6)
    assert recipe(samples=1) == steps(1, 2)
    assert recipe(samples=4, backend_verification="required") == steps(4, 4) + (
        RecipeStep("backend_cancellation", 12, "upper_bound"),)


def test_tight_budget_cuts_cancellation_at_the_same_request(monkeypatch):
    # Literals captured before the recipe existed.
    _, report, received = run_cancellation(monkeypatch, samples=2, max_requests=6)
    assert received == len(report.requests) == 6
    assert [(record.scenario, record.fixture_id) for record in report.requests] == [
        ("stop_control", "limits.stop_control.v1"), ("limits", "limits.output_cap.v1"),
        ("limits", "limits.stop.v1"), ("cancellation_baseline", "short.code.v2"),
        ("client_cancel", "limits.client_cancel.v1"), ("cancellation_probe", "short.code.v2")]
    check = next(check for check in report.checks if check.id == "cancellation")
    assert (check.status, check.metrics.get("reason_code")) == ("inconclusive", "unfinished")

    from giraffe.concurrent_load import later_reservation
    configuration = RunConfig(targets=[Target(name="service", model="local", url="http://localhost:1234")],
                              checks=["access", "cancellation", "recovery", "sessions"], samples=2,
                              concurrency=2, max_requests=1000, max_duration_seconds=60,
                              request_timeout_seconds=2, context_limit=512, sustained_seconds=.015,
                              limits=Limits(min_samples=2))
    rows = planning.count_plan(configuration)["rows"]
    assert planning.token_evidence_request_reserve(rows, target="service") == 14
    assert planning.recovery_later_reserves(configuration) == {"service": (0, True)}
    assert later_reservation(configuration) == 1


def backend_config(**changes):
    target = Target(name="local", url="http://127.0.0.1:11435/v1", model="tiny", metrics_profile="ollama",
                    deployment={"serving": {"parallelism": 1, "exclusive": True}})
    return RunConfig(targets=[target], checks=["cancellation"],
                     test_options={"cancellation": {"backend_verification": "required", "samples": 2} | changes})


async def test_backend_stage_sends_at_most_its_recipe_count(tmp_path):
    from giraffe.backend_cancellation import exercise

    path = tmp_path / "server.log"
    path.write_text('Listening on 127.0.0.1:11435\nmsg=load request="{Operation:commit Parallel:1 KvSize:1024}"\n')
    configuration = backend_config(server_log=str(path))
    target = configuration.targets[0]

    class Run:
        observations = {"local": {}}
        backend_cancellation_reasons = {}
        calls = []
        deadline = float("inf")

        def emit(self, *args, **kwargs):
            pass

        async def request(self, target, client, spec):
            self.calls.append(spec)
            return RequestRecord(id=f"r{len(self.calls)}", target="local", fixture_id=spec.fixture_id,
                                 scenario=spec.scenario, check_ids=["cancellation"], started_at="now",
                                 status="completed", valid=True)

    run = Run()
    run.config = configuration
    await exercise(run, target, None, builtin_fixtures(configuration))
    step = recipe_for(configuration)[-1]
    assert step.scenario == BACKEND_STEP and step.kind == "upper_bound"
    assert 0 < len(run.calls) <= step.count


@pytest.mark.parametrize("backend", ["required", "off"])
def test_backend_stage_follows_the_recipe(monkeypatch, backend):
    configuration, report, _ = run_cancellation(monkeypatch, samples=4, backend=backend)
    recipe = recipe_for(configuration)
    assert (recipe[-1].scenario == BACKEND_STEP) == (backend == "required")
    rows = {row["id"]: row for row in planning.count_plan(configuration)["rows"]}
    if backend == "required":
        assert (rows[BACKEND_STEP]["requests_per_target"], rows[BACKEND_STEP]["kind"]) == (None, "bounded")
        assert f"up to {recipe[-1].count} additional verification requests" in rows[BACKEND_STEP]["summary"]
    else:
        assert BACKEND_STEP not in rows
    assert ("backend_cancellation" in report.observations["targets"]["fixture"]) == (backend == "required")


def test_backend_stage_has_no_planned_condition():
    def condition_ids(backend):
        configuration = RunConfig(targets=[Target(name="local", model="test", url="http://localhost:11434/v1")],
                                  checks=["cancellation"],
                                  test_options={"cancellation": {"samples": 4, "backend_verification": backend}})
        return [entry["condition"]["id"] for entry in planned_conditions(configuration)]

    required = condition_ids("required")
    assert not any(identifier.startswith("backend_") for identifier in required)
    assert required == condition_ids("off")


@pytest.mark.parametrize("options", [{}, {"samples": 1}, {"samples": 4},
                                     {"samples": 4, "backend_verification": "required"}])
def test_estimator_cancellation_components_follow_the_recipe(options):
    configuration = RunConfig(targets=[Target(name="local", model="test", url="http://localhost:11434/v1")],
                              checks=["cancellation"], test_options={"cancellation": options})
    plan = planning.request_plan(configuration)
    components = {(component["id"], component["title"]): component.get("requests", 0)
                  for component in plan["time_components"] + plan["unknown_time_components"]
                  if component["id"] in {"cancellation", "cancellation_intentional", "limits.stop_control",
                                         BACKEND_STEP}}
    steps = {step.scenario: step.count for step in recipe_for(configuration)}
    expected = {
        ("limits.stop_control", "Stop-sequence control"): steps["stop_control"],
        ("cancellation", "Cancellation & timeouts"): steps["limits"],
        ("cancellation", "Cancellation health probes"): steps["cancellation_probe"] + steps["cancellation_baseline"],
        ("cancellation_intentional", "Cancellation and deadline self-tests"):
            steps["client_cancel"] + steps["client_deadline"],
    }
    if BACKEND_STEP in steps:
        expected[(BACKEND_STEP, "Backend cancellation verification")] = steps[BACKEND_STEP]
    assert components == expected


def test_tight_cancellation_budget_reconciles_transport_progress_and_journal(monkeypatch, tmp_path):
    from giraffe import runner
    from giraffe.evidence import EvidenceWriter, recover_evidence

    async def scenario():
        events = []
        with SimEndpoint(first_token_delay=.002, chunk_delay=.003) as endpoint:
            configuration = sim_config(endpoint, samples=2, max_requests=6)
            writer = EvidenceWriter(tmp_path, {"config": configuration.model_dump(mode="json")})
            sink = runner.record_sink.set(writer.record_finished)
            try:
                report = await run_suite(configuration, progress=events.append)
            finally:
                runner.record_sink.reset(sink)
                writer.close()
            posts = list(endpoint.requests)
        return report, events, posts

    report, events, posts = run_virtual(monkeypatch, scenario())
    started = [event for event in events if event["event"] == "request_started"]
    completed = [event for event in events if event["event"] == "request_completed"]
    assert len(started) == len(completed) == len(posts) == len(report.requests) == 6
    assert [event["budget_request_slot"] for event in started] == list(range(6))
    assert [event["budget_request_slot"] for event in completed] == list(range(6))
    assert [event["request"]["id"] for event in completed] == [item.id for item in report.requests]
    assert [event["scenario"] for event in events if event["event"] == "condition_started"] == [
        "stop_control", "limits", "cancellation_baseline", "client_cancel", "cancellation_probe", "client_deadline",
    ]
    assert report.requests[4].termination_reason == "generation_chunk_limit"
    assert report.requests[4].intentional
    assert report.requests[4].output
    counts = report.observations["request_counts"]["targets"]["fixture"]
    assert counts["sent"] == counts["budget_counted"] == counts["saved_observations"] == 6
    assert counts["budget_exempt"] == counts["budget_counted_unsent"] == 0
    recovered = recover_evidence(tmp_path, {})
    assert [(r.id, r.status, r.termination_reason, r.output) for r in recovered.requests] == [
        (r.id, r.status, r.termination_reason, r.output) for r in report.requests]
