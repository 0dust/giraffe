"""FIX1 lifecycle boundaries: preserve terminal evidence and cancellation semantics."""
import asyncio
import functools
import socket

import pytest

from giraffe import reason_codes as rc, runner
from giraffe.models import CheckResult, Limits, RequestRecord, RunReport
from giraffe.reporting import write_report
from tests.test_runner import client as client, config
from tests.test_runner_stats_revision import VariableClient, spec


async def test_worker_failure_stops_dispatch_and_cancels_inflight_siblings():
    state = runner._Run(config(checks=["correctness"], concurrency=3), None, None)
    transport = VariableClient(failure=KeyError("worker defect"), suppress_cancel=True)
    with pytest.raises(KeyError):
        await state.group(state.config.targets[0], transport, [spec()], "warm", count=12,
                          concurrency=3, checks=["serving"])
    assert len(transport.order) <= 3
    assert len(state.records) == len(transport.order)
    assert transport.active == 0
    assert any(record.status == "cancelled" for record in state.records)
    count = len(transport.order)
    await asyncio.sleep(.02)
    assert len(transport.order) == count


async def test_transport_cancel_without_task_cancellation_stays_local():
    class LocallyCancelled:
        async def execute(self, *args, **kwargs):
            raise asyncio.CancelledError()
    state = runner._Run(config(), None, None)
    record = await state.request(state.config.targets[0], LocallyCancelled(), spec())
    assert record.status == "cancelled"
    assert state.reason is None and not state.stop.is_set()
    assert asyncio.current_task().cancelling() == 0


@pytest.mark.parametrize("error", [OSError(), TimeoutError(), socket.gaierror(), ConnectionResetError()])
def test_os_errors_are_expected_operational_failures(error):
    assert runner._expected_setup_error(error)


@pytest.mark.parametrize("phase", ["score", "evaluate", "emit"])
async def test_record_finished_runs_once_after_terminal_fields_on_callback_error(monkeypatch, phase):
    selected = ["access", "serving", "first_output"]
    def emit(event):
        if phase == "emit" and event["event"] == "request_completed":
            raise KeyError("emit defect")
    state = runner._Run(config(checks=selected), emit, None)
    finalized = []
    def finished(record):
        assert record.completed_ms is not None and record.completed_at is not None
        assert record.intentional is False
        if phase != "emit":
            assert set(record.check_ids) == set(selected)
        finalized.append(record)
    monkeypatch.setattr(state, "record_finished", finished)
    def broken(*args):
        record = args[-1]
        record.valid = False
        raise KeyError("scoring defect")
    if phase == "score":
        monkeypatch.setattr(runner, "score_response", broken)
    with pytest.raises(KeyError):
        await state.request(state.config.targets[0], VariableClient(), spec(),
                            evaluate_record=broken if phase == "evaluate" else None)
    assert len(finalized) == len(state.records) == 1
    assert finalized[0] is state.records[0]
    assert all(row["running"] == 0 for row in state.conditions.values())


async def test_target_setup_error_does_not_replace_existing_failure_or_specific_block(monkeypatch):
    async def target(run, target, fixtures):
        run.observations[target.name]["client_error"] = "Client setup failed (OSError)"
    def checks(run, target):
        return [CheckResult(id="serving", title="Serving", target=target.name,
                            status="fail", summary="Observed invalid responses",
                            reasons=[rc.reason("error_rate_exceeded")]),
                CheckResult(id="first_output", title="First output", target=target.name,
                            status="blocked", summary="Specific check setup unavailable",
                            reasons=[rc.reason("internal_error")])]
    monkeypatch.setattr(runner, "_target", target)
    monkeypatch.setattr(runner, "_checks", checks)
    report = await runner.run_suite(config(checks=["serving", "first_output"]))
    assert report.overall == "fail"
    assert [(check.status, check.summary) for check in report.checks] == [
        ("fail", "Observed invalid responses"), ("blocked", "Specific check setup unavailable")]


def _interrupted_pass(monkeypatch, cause, *, record_reason=True, stop_first=None, targets=("service",), silence=1):
    """A passed serving check per target interrupted by the memory limit or an endpoint abort, through run_suite.

    ``stop_first(run, target)`` latches another stop before the memory sample reports 3 MiB over a 1 MiB limit,
    which interrupts every target's check.
    """
    from giraffe import resources, states
    from giraffe.models import Target
    from tests.virtual_clock import run_virtual

    async def target(run, target, fixtures):
        if cause == "memory":
            if stop_first is not None:
                await stop_first(run, target)
            run.memory_sample(run.rss_at_start_bytes + 3 * 1024**2, {(name, "serving") for name in targets})
        else:
            health = run.endpoint_health[target.name]
            health.update(consecutive_failures=3, first_attempt_seconds=0)
            await asyncio.sleep(silence + 1)  # the run's own watchdog stops the target after ``silence`` seconds

    def checks(run, target):
        if not record_reason:  # the trigger stays set; the cause's reason is lost
            run.memory_limit_reason = None
            run.endpoint_abort_reasons.clear()
        return [CheckResult(id="serving", target=target.name, title="Serving", status="pass", summary="ok")]
    monkeypatch.setattr(resources, "current_rss_bytes", lambda: 1)
    monkeypatch.setattr(runner, "_target", target)
    monkeypatch.setattr(runner, "_checks", checks)
    report = run_virtual(monkeypatch, runner.run_suite(config(
        targets=[Target(name=name, model="local", url="http://localhost:1234") for name in targets],
        checks=["serving"], max_memory_mb=1 if cause == "memory" else 0,
        max_duration_seconds=silence + 4, unresponsive_after_failures=3, unresponsive_for_seconds=silence)))
    return report, states.EXIT_CODES[report.overall]


@pytest.mark.parametrize("cause", ["memory", "endpoint"])
def test_memory_limit_and_endpoint_abort_differ_only_by_reason(monkeypatch, cause):
    """E7: both turn a passed check inconclusive with the same suffix; only the reason tells them apart."""
    from tests.reasons import assert_reasons
    report, _ = _interrupted_pass(monkeypatch, cause)
    [check] = report.checks
    assert check.status == "inconclusive" and check.summary.endswith(". This check was interrupted.")
    assert report.requests == []
    if cause == "memory":
        assert_reasons(check, "memory_limit_reached", sentence="memory limit reached: RAM grew by 3 MiB",
                       growth_mib=3, limit_mib=1)
    else:
        assert_reasons(check, "endpoint_unresponsive",
                       sentence="Endpoint service unresponsive: no response for 1s after 3 consecutive failed requests",
                       consecutive_failures=3)
        assert check.reasons[0].params["silence_seconds"] == pytest.approx(1)


def test_a_long_endpoint_silence_reads_without_an_exponent(monkeypatch):
    from tests.reasons import assert_reasons
    report, _ = _interrupted_pass(monkeypatch, "endpoint", silence=1200)
    assert_reasons(report.checks[0], "endpoint_unresponsive", consecutive_failures=3,
                   sentence="Endpoint service unresponsive: no response for 1,200s after 3 consecutive failed requests")


def test_memory_limit_and_endpoint_abort_are_otherwise_identical(monkeypatch):
    """E7 (plan section 10): same status, overall, exit code and request counts; only reasons[0] differs.

    run_suite does not return an exit code; the CLI derives it from ``overall`` via states.EXIT_CODES.
    """
    import json
    outcomes, codes = [], []
    for cause in ("memory", "endpoint"):
        report, exit_code = _interrupted_pass(monkeypatch, cause)
        [check] = report.checks
        outcomes.append((check.status, report.overall, exit_code, len(report.requests),
                         json.dumps(report.observations.get("request_counts"), sort_keys=True)))
        codes.append(check.reasons[0].code)
    assert outcomes[0] == outcomes[1]
    assert codes == ["memory_limit_reached", "endpoint_unresponsive"]


@pytest.mark.parametrize("cause", ["memory", "endpoint"])
def test_override_without_a_recorded_reason_warns_and_keeps_the_verdict(monkeypatch, caplog, cause):
    """A cause not recorded where it was decided must not cost the run: the verdict stands and G1 warns."""
    import logging
    from giraffe import states
    labelled, _ = _interrupted_pass(monkeypatch, cause)
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    with caplog.at_level(logging.WARNING, logger="giraffe.reason_codes"):
        report, _ = _interrupted_pass(monkeypatch, cause, record_reason=False)
    [check], [expected] = report.checks, labelled.checks
    assert (check.status, check.summary, report.overall) == (expected.status, expected.summary, labelled.overall)
    assert check.reasons == []
    # serving is labelled, so G1 also reports the reason-less inconclusive check.
    assert [record.message for record in caplog.records if record.name == "giraffe.reason_codes"] == [
        "Overlay reason missing; reasons left unchanged",
        "Invalid verdict reasons: service/serving (inconclusive): a non-pass check has no reason"]


def test_memory_interrupted_check_leads_with_the_user_stop_its_sentence_states(monkeypatch):
    """A user stop latched before the memory sample: the sentence states it, so reasons[0] names it too."""
    from tests.reasons import assert_reasons

    async def user_stop(run, target):
        run.stop.set()
    report, _ = _interrupted_pass(monkeypatch, "memory", stop_first=user_stop)
    [check] = report.checks
    assert report.abort_reason == "cancelled by user"
    assert (check.status, check.summary) == ("inconclusive", "cancelled by user. This check was interrupted.")
    assert_reasons(check, "run_stopped_by_user", sentence="cancelled by user. This check was interrupted.")
    assert [(item.code, item.params) for item in check.reasons] == [
        ("run_stopped_by_user", {}), ("memory_limit_reached", {"growth_mib": 3, "limit_mib": 1})]


async def _latch(kind, run, target):
    run._latch_stop(kind)


async def _user(run, target):
    run.stop.set()


async def _shutdown(run, target):
    run.stop.request("shutdown")


async def _errors(run, target):
    run.errors = run.config.stop_after_errors


async def _rate_limited(run, target):
    run.rate_limit_threshold_reached = True


async def _unresponsive(run, target):
    # Silent for 10 s already: the memory sample's own stop check trips the watchdog before the target is stopped.
    run.endpoint_health[target.name].update(consecutive_failures=3, first_attempt_seconds=-10)


MEMORY = {"growth_mib": 3, "limit_mib": 1}
# (stop latched before the memory sample, how, the stop kind that stays latched, code and params of its cause).
STOPS_BEFORE_MEMORY = [
    ("user", _user, "user", "run_stopped_by_user", {}),
    ("shutdown", _shutdown, "shutdown", "run_stopped", {"stop_kind": "shutdown"}),
    ("cancelled", functools.partial(_latch, "cancelled"), "cancelled", "run_stopped", {"stop_kind": "cancelled"}),
    ("duration", functools.partial(_latch, "duration"), "duration", "time_limited", {}),
    # A soft budget gives way to the memory limit.
    ("request_budget", functools.partial(_latch, "request_budget"), "memory", "memory_limit_reached", MEMORY),
    ("error_threshold", _errors, "error_threshold", "error_threshold_reached", {"max_errors": 20}),
    ("rate_limit", _rate_limited, "rate_limit", "run_stopped", {"stop_kind": "rate_limit"}),
    ("endpoints_unresponsive", _unresponsive, "endpoints_unresponsive", "endpoint_unresponsive",
     {"consecutive_failures": 3}),
    ("memory", None, "memory", "memory_limit_reached", MEMORY),
]


def test_every_stop_kind_has_a_case():
    from giraffe import states
    assert [row[0] for row in STOPS_BEFORE_MEMORY] == list(states.STOP_KINDS)


@pytest.mark.parametrize(("stop", "latch", "latched", "code", "params"), STOPS_BEFORE_MEMORY)
def test_memory_interrupted_check_reason_names_the_stop_its_sentence_states(monkeypatch, stop, latch, latched,
                                                                           code, params):
    from tests.reasons import assert_reasons
    report, _ = _interrupted_pass(monkeypatch, "memory", stop_first=latch)
    [check] = report.checks
    cause = report.observations["stop_cause"]
    assert cause["kind"] == latched and report.manifest["config"]["stop_after_errors"] == 20
    assert check.summary == cause["text"] + ". This check was interrupted."
    assert_reasons(check, code, sentence=". This check was interrupted.", **params)
    assert set(check.reasons[0].params) <= set(params) | {"silence_seconds"}
    # The memory limit was exceeded either way: it follows another stop's reason as context.
    assert [(item.code, item.params) for item in check.reasons[1:]] == (
        [] if latched == "memory" else [("memory_limit_reached", MEMORY)])


def test_memory_interrupted_checks_lead_with_their_own_targets_unresponsive_reason(monkeypatch):
    """Both endpoints went silent, each with its own params, before the memory limit: each check leads with its own."""
    from tests.reasons import assert_reasons
    silence = {"a": (3, -10), "b": (5, -20)}

    async def both_unresponsive(run, target):
        for name, (failures, since) in silence.items():
            run.endpoint_health[name].update(consecutive_failures=failures, first_attempt_seconds=since)
    report, _ = _interrupted_pass(monkeypatch, "memory", stop_first=both_unresponsive, targets=tuple(silence))
    assert report.observations["stop_cause"]["kind"] == "endpoints_unresponsive"
    leads = {}
    for check in report.checks:
        failures, _ = silence[check.target]
        assert f"Endpoint {check.target} unresponsive" in check.summary
        assert_reasons(check, "endpoint_unresponsive", sentence=" unresponsive", consecutive_failures=failures)
        assert [item.code for item in check.reasons] == ["endpoint_unresponsive", "memory_limit_reached"]
        assert check.reasons[1].params == MEMORY
        leads[check.target] = check.reasons[0].params
    assert sorted(leads) == ["a", "b"]
    assert leads["b"]["silence_seconds"] - leads["a"]["silence_seconds"] == pytest.approx(10)


def test_first_output_verdict_uses_unrounded_p95():
    state = runner._Run(config(checks=["first_output"], limits=Limits(first_output_ms=500, min_samples=2)), None, None)
    state.records = [RequestRecord(id=str(i), target="service", fixture_id="short", scenario="warm",
        check_ids=["first_output"], started_at="now", status="completed", valid=True,
        elapsed_ms=1000, first_output_ms=500.0004, dispatch_ms=0, timing_start_ms=0, completed_ms=1000)
        for i in range(2)]
    result = next(check for check in runner._checks(state, state.config.targets[0]) if check.id == "first_output")
    assert result.metrics["first_output_p95_ms"] == 500.0004
    assert result.status == "fail"
    assert set(result.metrics["violations"]) == {"0", "1"}


@pytest.mark.parametrize("preparation_delay", [0, .3])
async def test_enclosing_timeout_raises_and_preserves_partial_report_for_existing_writer(
        tmp_path, monkeypatch, client, preparation_delay):
    from giraffe import deployment

    monkeypatch.setattr(client, "delay", 10)
    original_prepare = deployment.preparation_residency
    events, observed = [], {}

    async def prepare(*args, **kwargs):
        await asyncio.sleep(preparation_delay)
        return await original_prepare(*args, **kwargs)

    monkeypatch.setattr(deployment, "preparation_residency", prepare)

    async def run():
        initial = asyncio.current_task().cancelling()
        with pytest.raises(TimeoutError) as timeout:
            async with asyncio.timeout(None) as deadline:
                def progress(event):
                    events.append(event)
                    if event["event"] == "request_started" and deadline.when() is None:
                        observed["armed_at"] = asyncio.get_running_loop().time()
                        deadline.reschedule(observed["armed_at"] + .2)
                await runner.run_suite(config(), progress=progress)
        assert deadline.expired()
        assert deadline.when() - observed["armed_at"] == pytest.approx(.2)
        assert asyncio.current_task().cancelling() == initial
        cancellation = timeout.value.__cause__
        assert isinstance(cancellation, asyncio.CancelledError)
        return cancellation.giraffe_report

    partial = await asyncio.wait_for(asyncio.create_task(run()), 2)
    assert partial.requests and all(record.status == "cancelled" and record.completed_ms is not None
                                    for record in partial.requests)
    assert partial.abort_reason == "run cancelled"
    assert client.active == 0 and client.closed == ["service"]
    assert events[-1]["event"] == "run_finished"
    # The existing report writer/loader works on the partial report carried by
    # the cancellation; timeout conversion must not throw that evidence away.
    path = write_report(partial, tmp_path)
    saved = RunReport.model_validate_json(path.read_text())
    assert saved.run_id == partial.run_id and saved.abort_reason == partial.abort_reason
    assert [record.status for record in saved.requests] == ["cancelled"]


@pytest.mark.parametrize("phase", ["preparation", "traffic"])
@pytest.mark.parametrize("preparation_delay", [0, .08])
@pytest.mark.parametrize("external_cancel", [False, True])
async def test_competing_external_cancel_is_not_converted_to_timeout(
    monkeypatch, client, phase, preparation_delay, external_cancel,
):
    from giraffe import deployment

    monkeypatch.setattr(client, "delay", 10)
    original_prepare = deployment.preparation_residency
    observed = {}

    async def run():
        loop, current = asyncio.get_running_loop(), asyncio.current_task()
        async with asyncio.timeout(None) as deadline:
            observed["timeout"] = deadline

            def arm():
                if deadline.when() is None:
                    observed["armed_at"] = loop.time()
                    when = observed["armed_at"] + .05
                    deadline.reschedule(when)
                    if external_cancel:
                        observed["external_handle"] = loop.call_at(when, current.cancel)

            async def prepare(*args, **kwargs):
                await asyncio.sleep(preparation_delay)
                if phase == "preparation":
                    arm()
                    await asyncio.Event().wait()
                return await original_prepare(*args, **kwargs)

            def progress(event):
                if phase == "traffic" and event["event"] == "request_started":
                    arm()

            monkeypatch.setattr(deployment, "preparation_residency", prepare)
            await runner.run_suite(config(), progress=progress)

    task = asyncio.create_task(run())
    try:
        expected = asyncio.CancelledError if external_cancel else TimeoutError
        with pytest.raises(expected) as stopped:
            await asyncio.wait_for(task, 2)
    finally:
        if handle := observed.get("external_handle"):
            handle.cancel()
    assert observed["timeout"].expired()
    assert observed["timeout"].when() - observed["armed_at"] == pytest.approx(.05)
    assert task.cancelling() == int(external_cancel)
    cancellation = stopped.value if external_cancel else stopped.value.__cause__
    assert isinstance(cancellation, asyncio.CancelledError)
    if phase == "traffic":
        partial = cancellation.giraffe_report
        assert partial.abort_reason == "run cancelled"
        assert partial.requests and all(r.status == "cancelled" and r.completed_ms is not None
                                        and r.score is None for r in partial.requests)
        assert client.active == 0 and client.closed == ["service"]
    else:
        assert not hasattr(cancellation, "giraffe_report")
        assert not client.scenarios and client.active == 0 and not client.closed


@pytest.mark.parametrize("cancel", [False, True])
async def test_terminal_sink_failure_preserves_return_or_cancellation(monkeypatch, caplog, cancel):
    state = runner._Run(config(), None, None)
    seen = []

    def broken(record):
        seen.append(record)
        raise OSError("journal unavailable")

    monkeypatch.setattr(state, "record_sink", broken)
    if cancel:
        task = asyncio.create_task(state.request(state.config.targets[0], VariableClient(), spec()))
        await asyncio.sleep(.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as error:
            await task
        record = error.value.giraffe_record
        assert record.status == "cancelled"
    else:
        record = await state.request(state.config.targets[0], VariableClient(), spec())
        assert record.status == "completed"
    assert seen == [record] and state.records == [record]
    assert "Could not persist terminal request" in caplog.text
