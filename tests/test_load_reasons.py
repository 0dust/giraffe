"""PR 5: the load verdict's reasons, one real situation per code (hand-built conditions say so)."""
import asyncio

import pytest

from giraffe import load_test as load
from giraffe import states
from giraffe.runner import _Run
from tests.reasons import assert_reasons
from tests.test_concurrent_load import Client, configuration, perform, run_load_virtual, short_windows


pytestmark = pytest.mark.usefixtures("local_tokenizer")


def _performed(monkeypatch, config, client=None):
    """The load check of one fake-client run on virtual time."""
    found = []

    async def body():
        found.append((await perform(config, client))[1])

    run_load_virtual(monkeypatch, body())
    return found[0]


def test_serialised_load_is_not_delivered(monkeypatch):
    check = _performed(monkeypatch, configuration(load={"schedule": {"levels": [2]},
                                                         "combinations": {"selected": ["long_short"]}}),
                       Client(serial=True))
    assert check.status == "inconclusive"
    assert_reasons(check, "load_not_delivered", sentence="load conditions unfinished: ", delivery_cause="no_baseline", level=2, peak=1)


def test_cached_long_input(monkeypatch):
    check = _performed(monkeypatch, configuration(load={"schedule": {"levels": [2]},
                                                         "combinations": {"selected": ["long_short"]}}),
                       Client(cached=True))
    assert_reasons(check, "cached_input", sentence="unfinished: long input was mostly cached.")


def test_unreported_input_tokens_are_not_verified(monkeypatch):
    check = _performed(monkeypatch, configuration(load={"combinations": {"enabled": False},
                                                         "stress": {"enabled": True, "large_output": False}}),
                       Client(unknown=True))
    assert_reasons(check, "input_not_verified", sentence="unfinished: input token coverage not verified.", input_cause="tokens_not_reported")


def test_short_answers_leave_output_coverage_insufficient(monkeypatch):
    class EarlyEnd(Client):
        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            record.completion_tokens = record.output_tokens = 1
            return record

    check = _performed(monkeypatch, configuration(load={"combinations": {"enabled": False},
                                                         "stress": {"enabled": True, "large_input": False}}),
                       EarlyEnd())
    assert_reasons(check, "insufficient_coverage", sentence="unfinished: required token coverage not exercised.", coverage_cause="answer_length", covered=0)


def test_known_context_window_blocks_the_condition(monkeypatch):
    async def body():
        c = short_windows(configuration(load={"combinations": {"selected": ["long_short"]}}))
        target = c.targets[0]
        target.deployment.serving["context_limit"] = 100
        target.deployment.discovery = "none"
        run = _Run(c, None, None)
        await load.execute(run, target, Client())
        found.append(load.result(run, target))

    found = []
    run_load_virtual(monkeypatch, body())
    assert found[0].status == "blocked"
    assert_reasons(found[0], "context_exceeded", sentence="blocked: request exceeds the endpoint context window.", context=100)


def test_user_stop_leaves_the_condition_unfinished(monkeypatch):
    class Paused(Client):
        def __init__(self):
            super().__init__()
            self.sent = asyncio.Event()

        async def execute(self, spec, **kw):
            if not spec.scenario.startswith("load_calibration_"):
                self.sent.set()
                await asyncio.Event().wait()
            return await super().execute(spec, **kw)

    async def body():
        c = short_windows(configuration())
        run, client = _Run(c, None, None), Paused()
        task = asyncio.create_task(load.execute(run, c.targets[0], client))
        await asyncio.wait_for(client.sent.wait(), .5)
        run.stop.set()
        task.cancel()
        await asyncio.wait_for(task, .5)
        found.append(load.result(run, c.targets[0]))

    found = []
    run_load_virtual(monkeypatch, body())
    assert_reasons(found[0], "run_stopped_by_user", sentence="unfinished: stopped by you.")


def _assessed(stop=None, **flags):
    """Hand-built: one scored short_short condition with ``flags`` set, re-assessed by ``result``."""
    from tests.test_load_executor_regressions import record
    c = configuration()
    run = _Run(c, None, None)
    run.reason = stop
    point = load.test_points(c.load_test)[0]
    point.update(sending_start_ms=0, sending_end_ms=500, configured_window_seconds=1, delivered_window_seconds=.5,
                 observation_seconds=.5, drain_seconds=0, cut_short=False, not_run=False, **flags)
    run.records = [record(name, start=start) for name, start in (("a", 0), ("b", 50), ("c", 100))]
    for row in run.records:
        row.load_point["point_id"] = point["id"]
    run.observations["local"]["load_test"] = {"points": [point]}
    return load.result(run, c.targets[0])


def test_error_threshold_stop_is_run_stopped():
    # An unfinished condition (no status yet) takes the run's stop as its window reason.
    assert_reasons(_assessed(stop=states.STOP_ERROR_THRESHOLD), "run_stopped", sentence="unfinished: run stopped before sufficient evidence was collected.",
                   stop_kind=states.STOP_KIND_ERROR_THRESHOLD)


def test_schedule_overflow_is_incomplete_delivery():
    assert_reasons(_assessed(status="pass", schedule_overflow=True), "incomplete_delivery", sentence="unfinished: scheduled requests were not delivered.",
                   not_sent=0, local_drops=0, late_arrivals=0, not_offered=0)


def test_unprepared_input_is_not_calibrated():
    assert_reasons(_assessed(status="pass", input_not_calibrated=True, preparation_reason="Tokenizer missing."),
                   "input_not_calibrated", sentence="unfinished: input preparation unavailable.")


def test_interference_slowdown_fails_and_untriggered_probe_is_a_comparison():
    from tests.test_load_test_phase_a import config, record
    from giraffe.load_test import test_points as load_points
    a, b, probe = record(), record(), record()
    for r, phase in ((a, "baseline"), (b, "probe")):
        r.load_point.update(role="short_stream", phase=phase)
        r.answer_chunks = 5
        r.first_output_ms = 1
        r.last_output_ms = r.stream_end_ms = 10
    a.id, b.id, probe.id = "baseline", "short", "probe"
    a.elapsed_ms, b.elapsed_ms = 10, 30
    a.timing_start_ms, b.timing_start_ms, probe.timing_start_ms = 0, 100, 102
    probe.first_output_ms, probe.input_tokens = 3, 2048
    probe.load_point.update(role="probe", phase="probe", shape="long_short")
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
    for r in run.records:
        r.load_point["point_id"] = point["id"]
    # A status already recorded: result re-assesses the condition instead of marking it unfinished.
    point.update(status="pass", cut_short=False, sending_start_ms=0, sending_end_ms=110, delivered_window_seconds=0.02,
                 observation_seconds=0.04, measurement_windows=[
                     {"phase": "baseline", "sending_start_ms": 0, "sending_end_ms": 10},
                     {"phase": "probe", "sending_start_ms": 100, "sending_end_ms": 110, "triggered": 1}])
    run.observations[c.targets[0].name]["load_test"] = {"points": [point]}
    check = load.result(run, c.targets[0])
    assert check.status == "fail"
    assert_reasons(check, "interference_slowdown_exceeded", sentence="1 of 1 load conditions fail: ", slowdown=3)
    point["measurement_windows"][1]["triggered"] = 0
    check = load.result(run, c.targets[0])
    assert check.status == "inconclusive"
    assert_reasons(check, "interference_comparison", sentence="unfinished: comparison workload not sufficiently exercised.", causes=["interference_not_exercised"])



# --- Blocked load check led by an inconclusive cause group -------------------------------------
# A condition over the known context window blocks the check (aggregate: fail > blocked >
# inconclusive), while the sentence and reasons[0] name the cause group that explains the most
# conditions (a server-limited not-delivered group leads at any size): owner decision 2026-12-10,
# option a, lets those codes allow blocked.

def _context_limited(config, limit=100):
    """``long_short`` (128 + 8 tokens) exceeds a known context window of ``limit``; short inputs fit."""
    target = config.targets[0]
    target.deployment.serving["context_limit"] = limit
    target.deployment.discovery = "none"
    return config


def test_blocked_check_led_by_missing_timing(monkeypatch):
    class NoFirstAnswer(Client):
        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            record.first_output_ms = None
            return record

    check = _performed(monkeypatch, _context_limited(configuration(load={
        "combinations": {"selected": ["short_short", "short_long", "long_short"]},
        "pass_criteria": {"max_first_answer_ms": 10_000}})), NoFirstAnswer())
    assert check.status == "blocked"
    assert_reasons(check, "missing_timing", sentence="leading cause (2 of 3): required timing measurements missing.")


def test_blocked_check_led_by_a_serialising_server(monkeypatch):
    from tests.test_load_delivery_diagnosis import QueueServer
    check = _performed(monkeypatch, _context_limited(configuration(load={
        "schedule": {"levels": [1, 4]}, "combinations": {"selected": ["short_short", "long_short"]}})),
        QueueServer(slots=1))
    assert check.status == "blocked"
    assert [p["status"] for p in check.metrics["points"]].count("blocked") == 2
    assert_reasons(check, "load_not_delivered", sentence="the endpoint did not run requests in parallel",
                   delivery_cause="serialised", level=4, peak=1)


def test_blocked_check_led_by_a_user_stop(monkeypatch):
    class Paused(Client):
        def __init__(self):
            super().__init__()
            self.sent = asyncio.Event()

        async def execute(self, spec, **kw):
            if not spec.scenario.startswith("load_calibration_"):
                self.sent.set()
                await asyncio.Event().wait()
            return await super().execute(spec, **kw)

    async def body():
        c = _context_limited(short_windows(configuration(load={
            "combinations": {"selected": ["short_short", "short_long", "long_short"]}})))
        run, client = _Run(c, None, None), Paused()
        task = asyncio.create_task(load.execute(run, c.targets[0], client))
        await asyncio.wait_for(client.sent.wait(), .5)
        run.stop.set()
        task.cancel()
        await asyncio.wait_for(task, .5)
        found.append(load.result(run, c.targets[0]))

    found = []
    run_load_virtual(monkeypatch, body())
    assert found[0].status == "blocked"
    assert_reasons(found[0], "run_stopped_by_user", sentence="leading cause (2 of 3): stopped by you.")


def test_blocked_check_led_by_a_missing_acceptance_limit(monkeypatch):
    check = _performed(monkeypatch, _context_limited(configuration(load={
        "combinations": {"selected": ["short_short", "short_long", "long_short"]},
        "pass_criteria": {"max_first_answer_ms": None, "max_completion_ms": None}})))
    assert check.status == "blocked"
    assert_reasons(check, "missing_acceptance_limit", sentence="leading cause (2 of 3): no latency acceptance limit configured.")


def _inconclusive_condition_codes():
    """Every point code an unfinished (inconclusive) load condition can carry, read from the source.

    score_group's ``result("inconclusive", "<code>", ...)`` branches and its not_dispatched override,
    window_cause's stop codes, and assess_point's ``comparison`` fallback (the interference verdict).
    """
    import ast
    import inspect

    from giraffe.concurrent_load import window_cause
    codes = {"comparison"}
    for node in ast.walk(ast.parse(inspect.getsource(load.score_group))):
        values = (node.args if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "result"
                  else node.value.elts if isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple) else [])
        if (len(values) >= 2 and isinstance(values[0], ast.Constant) and values[0].value == "inconclusive"
                and isinstance(values[1], ast.Constant)):
            codes.add(values[1].value)
    codes |= {node.value.value for node in ast.walk(ast.parse(inspect.getsource(window_cause)))
              if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant)}
    return codes


def _blocked_load_leaders():
    """Codes that can lead a blocked load check: an inconclusive condition's code, or the user stop."""
    from giraffe import reason_codes as rc
    unknown = _inconclusive_condition_codes() - set(rc.LOAD_POINT_REASONS)
    assert not unknown, f"unmapped load condition codes {unknown}"
    return {rc.LOAD_POINT_REASONS[code] for code in _inconclusive_condition_codes()} | {"run_stopped_by_user"}


def test_blocked_load_leaders_are_the_owner_decided_set():
    # Owner decision 2026-12-10, option a: these 18 gained blocked; budget_limited allowed it already.
    assert _blocked_load_leaders() == {
        "run_stopped", "run_stopped_by_user", "time_limited", "client_delayed", "incomplete_delivery", "cancelled",
        "input_not_calibrated", "too_few_samples", "missing_judgments", "load_not_delivered", "not_dispatched",
        "missing_case_coverage", "missing_timing", "cached_input", "insufficient_coverage", "input_not_verified",
        "missing_acceptance_limit", "interference_comparison", "budget_limited"}


@pytest.mark.parametrize("code", sorted(_blocked_load_leaders()))
def test_every_blocked_load_leader_allows_blocked(code):
    from giraffe import reason_codes as rc
    assert rc.BLOCKED in rc.VERDICT_REASONS[code].statuses
