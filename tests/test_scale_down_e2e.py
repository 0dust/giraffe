"""Real HTTP cross-layer verification, not real deployment qualification."""
import asyncio
import json
import time

import pytest

from giraffe.models import RunConfig, ScaleDownLifecycleExport
from giraffe.runner import run_suite
from tests.clock_helpers import seam_time
from tests.sim_replica_router import SimReplicaRouter
from tests.virtual_clock import run_virtual


def config_for(router, tmp_path, **overrides):
    fixtures = tmp_path / "scale-down-fixtures.json"
    fixtures.write_text(json.dumps([
        dict(fixture_id=name, messages=[dict(role="user", content=prompt)],
             scorer="exact", expected="OK", max_tokens=256, check_ids=["scale_down"])
        for name, prompt in [("long", "LONG"), ("short", "SHORT")]
    ]))
    settings = dict(target="service", long_fixture="long", followup_fixture="short",
                    requests_per_second=5, concurrency=3, long_cohort_size=1,
                    min_baseline_samples=1, min_overlap_samples=1, min_post_samples=2,
                    baseline_timeout_seconds=2, event_timeout_seconds=1,
                    grace_seconds=2, post_seconds=.65, completion_seconds=.5)
    settings.update(overrides.pop("scale_down", {}))
    return RunConfig.model_validate(dict(
        targets=[dict(name="service", url=router.url, model="fake-model",
                      deployment=dict(collector_url=router.collector_url))],
        checks=["scale_down"], scale_down=settings, custom_fixtures=str(fixtures),
        metrics_interval_seconds=.1, metrics_timeout_seconds=.5,
        request_timeout_seconds=4, max_duration_seconds=10, max_requests=80,
        retention="all") | overrides)


async def exercise(router, config, *, marker="valid", mode="graceful", request_delay=0):
    controls = []
    task = asyncio.create_task(run_suite(config, on_scale_down_control=controls.append))
    ack = None
    try:
        async with asyncio.timeout(8):
            while not task.done() and (not controls or controls[0].status()["phase"] != "armed"):
                await asyncio.sleep(.01)
            if not task.done():
                # Capture AFTER arming while the original answer is active. A
                # pre-arming snapshot cannot establish the full polling bracket.
                reads = router.collector_reads
                while router.collector_reads <= reads and not task.done():
                    await asyncio.sleep(.01)
                if marker != "absent" and not task.done():
                    if request_delay:
                        router.request_removal()
                        await asyncio.sleep(request_delay)
                    status = controls[0].status()
                    ack = controls[0].accept_marker(dict(event_id="external-removal", nonce=status["nonce"],
                        target="wrong-target" if marker == "wrong" else status["target"],
                        replica_id=router.b, source="test-operator"))
                    if ack["accepted"]:
                        router.remove(mode)
            report = await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    check = next(check for check in report.checks if check.id == "scale_down")
    return report, check, ack


def statuses(check):
    return {key: value["status"] for key, value in check.metrics["results"].items()}


def test_graceful_http_removal_preserves_original_and_serves_survivors(monkeypatch, tmp_path):
    run_virtual(monkeypatch, _graceful_http_removal_preserves_original_and_serves_survivors_scenario(monkeypatch, tmp_path))


async def _graceful_http_removal_preserves_original_and_serves_survivors_scenario(monkeypatch, tmp_path):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter() as router:
        report, check, ack = await exercise(router, config_for(router, tmp_path))
        assert ack["accepted"]
        assert statuses(check) == dict(continuity="pass", drain="pass", capacity="pass"), check.metrics
        long = next(r for r in report.requests if r.fixture_id == "long")
        assert long.backend_id == router.b and long.server_request_id
        assert long.stream_terminated and long.score is True
        post_ids = check.metrics["results"]["capacity"]["request_ids"]
        post = check.metrics["results"]["capacity"]["metrics"]["windows"]["post_removal"]
        # Exact on the loop clock: 5 rps over the 0.65 s post-exit window.
        assert post["metrics"]["measured_requests"] == post["metrics"]["expected_requests"] == 3, post
        assert len(post["request_ids"]) == 3
        assert post["metrics"]["end_ms"] - post["metrics"]["start_ms"] == pytest.approx(650), post
        assert all(r.backend_id == router.a for r in report.requests if r.id in post_ids)
        export = ScaleDownLifecycleExport.model_validate(router.export()["scale_down_lifecycle"])
        assert export.coverage[0].complete and export.coverage[0].scope == "all"
        assert any(e.request_id == long.server_request_id for e in export.events)
        assert max(e.sequence for e in [*export.events, *export.inventories]) == export.through_sequence


def test_drain_only_http_503s_fail_capacity_even_when_post_exit_traffic_succeeds(monkeypatch, tmp_path):
    run_virtual(monkeypatch, _drain_only_http_503s_fail_capacity_even_when_post_exit_traffic_succeeds_scenario(monkeypatch, tmp_path))


async def _drain_only_http_503s_fail_capacity_even_when_post_exit_traffic_succeeds_scenario(monkeypatch, tmp_path):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter(drain_errors=2) as router:
        report, check, _ = await exercise(router, config_for(router, tmp_path))
        assert router.injected_drain_errors == 2
        assert statuses(check) == dict(continuity="pass", drain="pass", capacity="fail"), check.metrics
        assert check.status == report.overall == "fail"
        windows = check.metrics["results"]["capacity"]["metrics"]["windows"]
        assert windows["drain"]["status"] == "fail"
        assert windows["post_removal"]["status"] == "pass"
        failures = [record for record in report.requests if record.http_status == 503]
        assert len(failures) == 2
        assert all(record.id in windows["drain"]["request_ids"] for record in failures)
        assert all(record.id in check.evidence_ids for record in failures)
        assert not set(windows["drain"]["request_ids"]) & set(windows["post_removal"]["request_ids"])


def test_abrupt_http_removal_keeps_original_failure_despite_successful_survivor(monkeypatch, tmp_path):
    run_virtual(monkeypatch, _abrupt_http_removal_keeps_original_failure_despite_successful_survivor_scenario(monkeypatch, tmp_path))


async def _abrupt_http_removal_keeps_original_failure_despite_successful_survivor_scenario(monkeypatch, tmp_path):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter() as router:
        report, check, _ = await exercise(router, config_for(router, tmp_path), mode="abrupt")
        assert statuses(check) == dict(continuity="fail", drain="fail", capacity="inconclusive"), check.metrics
        assert check.metrics["results"]["capacity"]["metrics"]["windows"]["post_removal"]["status"] == "pass"
        long = next(r for r in report.requests if r.fixture_id == "long")
        assert not long.stream_terminated
        assert long.id in check.metrics["results"]["continuity"]["request_ids"]


def test_late_admission_fails_drain_independently_of_successful_responses(monkeypatch, tmp_path):
    run_virtual(monkeypatch, _late_admission_fails_drain_independently_of_successful_responses_scenario(monkeypatch, tmp_path))


async def _late_admission_fails_drain_independently_of_successful_responses_scenario(monkeypatch, tmp_path):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter() as router:
        report, check, _ = await exercise(router, config_for(router, tmp_path), mode="late_admission")
        assert router.late_admitted and router.late_admission_seen.is_set()
        long = next(r for r in report.requests if r.fixture_id == "long")
        late = next(event for event in router.events if event["kind"] == "request_admitted"
                    and event["replica_id"] == router.b and event["request_id"] != long.server_request_id)
        completed = next(event for event in router.events if event["kind"] == "request_completed"
                         and event["request_id"] == long.server_request_id)
        assert late["sequence"] < completed["sequence"]
        assert statuses(check) == dict(continuity="pass", drain="fail", capacity="pass"), check.metrics
        assert "admitted new work" in check.metrics["results"]["drain"]["summary"]


@pytest.mark.parametrize("terminal", ["sse_error", "eof", "abort"])
def test_http_200_invalid_terminal_response_cannot_pass_continuity(monkeypatch, tmp_path, terminal):
    run_virtual(monkeypatch, _http_200_invalid_terminal_response_cannot_pass_continuity_scenario(monkeypatch, tmp_path, terminal))


async def _http_200_invalid_terminal_response_cannot_pass_continuity_scenario(monkeypatch, tmp_path, terminal):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter(terminal=terminal) as router:
        report, check, _ = await exercise(router, config_for(router, tmp_path))
        assert statuses(check)["continuity"] == "fail", check.metrics
        assert statuses(check)["capacity"] == "pass", check.metrics
        long = next(r for r in report.requests if r.fixture_id == "long")
        assert long.http_status == 200


@pytest.mark.parametrize("marker", ["absent", "wrong"])
def test_missing_or_rejected_marker_cannot_create_transition_pass(monkeypatch, tmp_path, marker):
    run_virtual(monkeypatch, _missing_or_rejected_marker_cannot_create_transition_pass_scenario(monkeypatch, tmp_path, marker))


async def _missing_or_rejected_marker_cannot_create_transition_pass_scenario(monkeypatch, tmp_path, marker):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter() as router:
        _, check, ack = await exercise(router, config_for(router, tmp_path), marker=marker)
        assert set(statuses(check).values()) == {"inconclusive"}
        assert router.mode is None
        assert ack is None if marker == "absent" else not ack["accepted"]


@pytest.mark.parametrize("attribution,long_replica", [(False, "replica-b-boot-1"), (True, "replica-a-boot-1")])
def test_missing_removed_replica_overlap_never_passes_drain(monkeypatch, tmp_path, attribution, long_replica):
    run_virtual(monkeypatch, _missing_removed_replica_overlap_never_passes_drain_scenario(monkeypatch, tmp_path, attribution, long_replica))


async def _missing_removed_replica_overlap_never_passes_drain_scenario(monkeypatch, tmp_path, attribution, long_replica):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter(attribution=attribution, long_replica=long_replica) as router:
        _, check, _ = await exercise(router, config_for(router, tmp_path))
        assert statuses(check)["drain"] == "inconclusive", check.metrics
        assert statuses(check)["capacity"] == ("pass" if long_replica == router.b else "inconclusive"), check.metrics
        assert check.metrics["results"]["capacity"]["metrics"]["windows"]["post_removal"]["status"] == "pass"


def test_grace_expiry_is_a_backend_failure_with_observed_late_termination(monkeypatch, tmp_path):
    run_virtual(monkeypatch, _grace_expiry_is_a_backend_failure_with_observed_late_termination_scenario(monkeypatch, tmp_path))


async def _grace_expiry_is_a_backend_failure_with_observed_late_termination_scenario(monkeypatch, tmp_path):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter(release_delay=.35) as router:
        _, check, _ = await exercise(router, config_for(router, tmp_path,
            scale_down=dict(grace_seconds=.5, grace_anchor="removal_requested")), request_delay=.3)
        assert router.terminated
        assert statuses(check)["drain"] == "fail", check.metrics
        assert "exceeded the declared grace" in check.metrics["results"]["drain"]["summary"]


def test_request_budget_exhaustion_cannot_pass_post_removal_capacity(monkeypatch, tmp_path):
    run_virtual(monkeypatch, _request_budget_exhaustion_cannot_pass_post_removal_capacity_scenario(monkeypatch, tmp_path))


async def _request_budget_exhaustion_cannot_pass_post_removal_capacity_scenario(monkeypatch, tmp_path):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter() as router:
        report, check, _ = await exercise(router, config_for(router, tmp_path, max_requests=4))
        assert len(report.requests) <= 4
        assert statuses(check)["capacity"] == "inconclusive", check.metrics
        assert "pass" not in statuses(check).values(), check.metrics


def test_time_budget_cancellation_is_not_an_endpoint_interruption(monkeypatch, tmp_path):
    run_virtual(monkeypatch, _time_budget_cancellation_is_not_an_endpoint_interruption_scenario(monkeypatch, tmp_path))


async def _time_budget_cancellation_is_not_an_endpoint_interruption_scenario(monkeypatch, tmp_path):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter(release_delay=2) as router:
        report, check, _ = await exercise(router, config_for(router, tmp_path, max_duration_seconds=.6))
        long = next(r for r in report.requests if r.fixture_id == "long")
        assert long.status == "cancelled", long
        assert statuses(check)["continuity"] == "inconclusive", check.metrics
        assert statuses(check)["capacity"] == "inconclusive", check.metrics


@pytest.mark.parametrize("fresh_available", [True, False], ids=["fresh-poll", "exhausted-budget"])
def test_final_collection_retains_termination_after_grace_expires(tmp_path, monkeypatch, fresh_available):
    run_virtual(monkeypatch, _final_collection_retains_termination_after_grace_expires_scenario(tmp_path, monkeypatch, fresh_available))


async def _final_collection_retains_termination_after_grace_expires_scenario(tmp_path, monkeypatch, fresh_available):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    from giraffe import deployment, runner, scale_down

    original_snapshot = deployment.snapshot
    original_ingest = scale_down.ingest_deployment
    original_phase = scale_down.ScaleDownController.set_phase
    original_request = runner._Run.request
    original_gather = asyncio.gather
    long_tasks = []
    settlement = {}
    order = []
    release_stale = asyncio.Event()
    finished = asyncio.Event()
    held = []
    phases = {}
    completion_seconds = .6

    def observed_phase(control, phase):
        phases[phase] = time.monotonic()
        result = original_phase(control, phase)
        if phase == "finished":
            finished.set()
        return result

    with SimReplicaRouter(release_delay=10) as router:
        async def delayed_snapshot(*args, **kwargs):
            row = await original_snapshot(*args, **kwargs)
            snapshot = row.get("scale_down_lifecycle")
            if snapshot and router.mode is not None:
                if not held and not router.terminated:
                    # Hold a real pre-completion response until final cleanup.
                    # The long answer stays active until this barrier is armed.
                    held.append(snapshot)
                    await release_stale.wait()
                    settlement["response_arrived_ms"] = (time.monotonic() - settlement["run"].start) * 1000
                    order.append("response_arrived")
                elif held and not fresh_available and not finished.is_set():
                    await finished.wait()
            return row

        def releasing_ingest(run, target, evidence):
            changed = original_ingest(run, target, evidence)
            if held and run.scale_down_control.phase == "finalizing":
                router.release_delay = 0
            return changed

        async def observed_request(run, target, client, spec, *args, **kwargs):
            if spec.scenario == "scale_down_long":
                long_tasks.append(asyncio.current_task())
                settlement["run"] = run
            return await original_request(run, target, client, spec, *args, **kwargs)

        def releasing_gather(*tasks, **kwargs):
            joined = original_gather(*tasks, **kwargs)
            if held and "finalizing" in phases and any(task in tasks for task in long_tasks):
                def after_join(_):
                    settlement["clients_settled_ms"] = (time.monotonic() - settlement["run"].start) * 1000
                    order.append("clients_settled")
                    # Let execute enter final collection before delivering the
                    # response from its already-completed collector request.
                    asyncio.get_running_loop().call_soon(release_stale.set)
                joined.add_done_callback(after_join)
            return joined

        monkeypatch.setattr(deployment, "snapshot", delayed_snapshot)
        monkeypatch.setattr(runner._Run, "request", observed_request)
        monkeypatch.setattr(asyncio, "gather", releasing_gather)
        monkeypatch.setattr(scale_down, "ingest_deployment", releasing_ingest)
        monkeypatch.setattr(scale_down.ScaleDownController, "set_phase", observed_phase)
        report, check, _ = await exercise(router, config_for(router, tmp_path,
            scale_down=dict(grace_seconds=.15, completion_seconds=completion_seconds)))
        assert held and release_stale.is_set() and router.terminated
        long = next(r for r in report.requests if r.fixture_id == "long")
        assert held[0]["collected_start_ms"] < long.completed_ms <= settlement["clients_settled_ms"]
        # Virtual time is exact: the stale response is delivered in the same instant
        # the clients settle (call_soon), so causal order is asserted on events.
        assert order == ["clients_settled", "response_arrived"], order
        assert settlement["clients_settled_ms"] <= settlement["response_arrived_ms"]
        assert not any(e["kind"] == "replica_terminated" for e in held[0]["export"]["events"])
        snapshots = report.observations["targets"]["service"]["scale_down"]["snapshots"]
        elapsed = phases["finished"] - phases["finalizing"]
        if fresh_available:
            assert any(snapshot["collected_start_ms"] >= settlement["clients_settled_ms"]
                       and any(e["kind"] == "replica_terminated" for e in snapshot["export"]["events"])
                       for snapshot in snapshots), snapshots
            assert statuses(check)["drain"] == "fail", check.metrics
            assert "exceeded the declared grace" in check.metrics["results"]["drain"]["summary"]
        else:
            assert elapsed >= completion_seconds - .02
            assert statuses(check)["drain"] == "inconclusive", check.metrics
            assert not any(e["kind"] == "replica_terminated"
                           for snapshot in snapshots for e in snapshot["export"]["events"])


def test_successful_survivor_attempt_cannot_erase_failed_backend_original(monkeypatch, tmp_path):
    run_virtual(monkeypatch, _successful_survivor_attempt_cannot_erase_failed_backend_original_scenario(monkeypatch, tmp_path))


async def _successful_survivor_attempt_cannot_erase_failed_backend_original_scenario(monkeypatch, tmp_path):
    monkeypatch.setattr('tests.test_scale_down_e2e.time', seam_time())
    with SimReplicaRouter() as router:
        report, check, _ = await exercise(router, config_for(router, tmp_path), mode="retry_survivor")
        # The router keeps the HTTP stream valid across the backend retry, so
        # client continuity passes while the failed original means B did not drain.
        assert statuses(check) == dict(continuity="pass", drain="fail", capacity="inconclusive"), check.metrics
        assert check.metrics["results"]["capacity"]["metrics"]["windows"]["post_removal"]["status"] == "pass"
        long = next(r for r in report.requests if r.fixture_id == "long")
        assert long.valid and long.stream_terminated and long.score is True
        assert long.id in check.metrics["results"]["continuity"]["request_ids"]
        snapshots = report.observations["targets"]["service"]["scale_down"]["snapshots"]
        events = {event["event_id"]: event for snapshot in snapshots
                  for event in snapshot["export"]["events"]
                  if event.get("request_id") == long.server_request_id}
        admissions = [event for event in events.values() if event["kind"] == "request_admitted"]
        completions = [event for event in events.values() if event["kind"] == "request_completed"]
        assert len(admissions) == len(completions) == 2
        assert len({event["attempt_id"] for event in admissions}) == 2
        assert {event["attempt_id"] for event in admissions} == {event["attempt_id"] for event in completions}
        assert {(event["replica_id"], event["outcome"]) for event in completions} == {
            (router.b, "failed"), (router.a, "completed")}
        failed = next(event for event in completions if event["outcome"] == "failed")
        assert failed["event_id"] in check.metrics["results"]["drain"]["evidence_ids"]
