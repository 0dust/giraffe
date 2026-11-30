"""Per-check phases preserve pending work, unfinished flags and watchdog timing."""

from collections import defaultdict
import threading

import pytest

from giraffe import resources, runner, states
from tests.clock_helpers import patch_clock
from tests.test_runner import client as client, config


@pytest.mark.parametrize("judging_pending", [False, True])
@pytest.mark.parametrize("check", ["correctness", "capacity", "load", "serving", "gpu"])
def test_finish_checks_pending_view(monkeypatch, judging_pending, check):
    cfg = config(unresponsive_after_failures=0)
    # Exercise the internal legacy capacity name without config normalization to load.
    cfg.checks = [check]
    if check == "capacity":
        monkeypatch.setattr("giraffe.conditions.planned_conditions", lambda _: [])
        monkeypatch.setattr("giraffe.planning.request_plan", lambda _: {"rows": []})
    cfg.targets.append(cfg.targets[0].model_copy(update={"name": "second"}))
    run = runner._Run(cfg, None, None)
    run.judging_pending = judging_pending
    expected = {("service", check): "inference", ("second", check): "inference"}
    assert run.pending_checks == expected
    assert run.check_phases == expected

    run.finish_checks("missing", [check])
    run.finish_checks("service", ["missing"])
    assert run.pending_checks == expected

    for _ in range(2):
        run.finish_checks("service", [check])
        if judging_pending and check in {"correctness", "capacity", "load"}:
            expected["service", check] = "judging"
        else:
            expected.pop(("service", check), None)
        assert run.pending_checks == expected
        assert list(run.pending_checks.items()) == list(expected.items())
        assert tuple(run.pending_checks) == tuple(expected)
        assert (("service", check) in run.pending_checks) == (("service", check) in expected)

    run.judging_pending = False
    for target in cfg.targets:
        run.finish_checks(target.name, [check])
    assert run.pending_checks == {}
    # A late finish while judging is pending must not resurrect a completed check.
    run.judging_pending = True
    run.finish_checks("service", [check])
    assert run.pending_checks == {}
    assert run.check_phases == {("service", check): "done", ("second", check): "done"}


def test_pending_checks_is_an_independent_read_only_snapshot():
    run = runner._Run(config(checks=["serving", "correctness"]), None, None)
    before = run.pending_checks
    changed = run.pending_checks
    changed.clear()
    changed["unknown", "check"] = "judging"
    assert run.pending_checks == before
    with pytest.raises(AttributeError):
        run.pending_checks = {}
    run.judging_pending = True
    run.finish_checks("service", ["serving", "correctness"])
    assert before == {("service", "serving"): "inference", ("service", "correctness"): "inference"}
    assert run.pending_checks == {("service", "correctness"): "judging"}


def test_check_phase_writer_validates_and_ignores_untracked_keys():
    run = runner._Run(config(), None, None)
    before = run.check_phases.copy()
    run._set_check_phase("unknown", "serving", states.CHECK_PHASE_DONE)
    run._set_check_phase("service", "unknown", states.CHECK_PHASE_JUDGING)
    assert run.check_phases == before
    run._set_check_phase("service", "serving", states.CHECK_PHASE_JUDGING)
    with pytest.raises(AssertionError, match="Undeclared check phase transition"):
        run._set_check_phase("service", "serving", states.CHECK_PHASE_INFERENCE)
    assert run.pending_checks == {("service", "serving"): "judging"}
    run._set_check_phase("service", "serving", states.CHECK_PHASE_DONE)
    for phase in (states.CHECK_PHASE_INFERENCE, states.CHECK_PHASE_JUDGING):
        with pytest.raises(AssertionError, match="Undeclared check phase transition"):
            run._set_check_phase("service", "serving", phase)
    assert run.pending_checks == {}
    assert run.check_phases == {("service", "serving"): "done"}


def test_done_check_can_remain_unfinished():
    run = runner._Run(config(), None, None)
    assert isinstance(run.unfinished, defaultdict) and run.unfinished.default_factory is set
    run.unfinished["service"].add("serving")
    run.unfinished["service"].update({"correctness"})
    run.mark_unfinished("service", ["capacity"])
    run.finish_checks("service", ["serving"])
    assert run.pending_checks == {}
    assert run.unfinished["service"] == {"serving", "correctness", "capacity"}


@pytest.mark.parametrize("judging_pending", [False, True])
@pytest.mark.parametrize("threshold_reached", [False, True])
def test_watchdog_retires_when_last_ordinary_inference_finishes(
    monkeypatch, judging_pending, threshold_reached,
):
    cfg = config(checks=["serving", "correctness"], max_duration_seconds=None, unresponsive_after_failures=1,
                 unresponsive_for_seconds=1)
    # GPU sampling and gateway work do not keep the inference watchdog alive.
    cfg.checks.extend(["gpu", "gateway_access"])
    events = []
    run = runner._Run(cfg, events.append, None)
    run.judging_pending = judging_pending
    now = run.start + .5
    patch_clock(monkeypatch, monotonic=lambda: now)
    run.endpoint_health["service"].update(first_attempt_seconds=0, consecutive_failures=1)
    run.finish_checks("service", ["serving"])
    assert not run._retired_endpoint_watchdogs
    assert run.stop_reason() is None

    now = run.start + (1.1 if threshold_reached else .9)
    run.finish_checks("service", ["correctness"])
    assert run._retired_endpoint_watchdogs == {"service"}
    assert (run.endpoint_health["service"]["abort_reason"] is not None) is threshold_reached
    assert run.pending_checks == {
        **({("service", "correctness"): "judging"} if judging_pending else {}),
        ("service", "gpu"): "inference", ("service", "gateway_access"): "inference",
    }
    now = run.start + 10
    run.finish_checks("service", ["correctness"])
    assert (run.stop_reason() is not None) is threshold_reached
    assert len([event for event in events if event["event"] == "target_stopping"]) == int(threshold_reached)


def test_check_phases_is_read_only_and_batch_validation_is_atomic():
    run = runner._Run(config(checks=["first_output", "serving"]), None, None)
    before = run.check_phases.copy()
    with pytest.raises(TypeError):
        run.check_phases["service", "serving"] = states.CHECK_PHASE_DONE
    with pytest.raises(AttributeError):
        run.check_phases = {}
    run._set_check_phase("service", "serving", states.CHECK_PHASE_DONE)
    after_serving_done = run.check_phases.copy()
    with pytest.raises(AssertionError, match="Undeclared check phase transition"):
        run._set_check_phases([
            ("service", "first_output", states.CHECK_PHASE_DONE),
            ("service", "serving", states.CHECK_PHASE_INFERENCE),
        ])
    # A failed transition in a batch leaves the previous snapshot untouched.
    assert run.check_phases == after_serving_done
    assert run.check_phases != before


def test_finish_checks_and_finish_judging_publish_atomically(monkeypatch):
    cfg = config(checks=["first_output", "serving", "correctness"], unresponsive_after_failures=0)
    cfg.targets.append(cfg.targets[0].model_copy(update={"name": "second"}))
    run = runner._Run(cfg, None, None)
    run.judging_pending = True

    observed_mid_finish = []
    real_check = states.check_check_phase_transition

    def spy_transition(current, new):
        real_check(current, new)
        observed_mid_finish.append(run.pending_checks)

    monkeypatch.setattr(states, "check_check_phase_transition", spy_transition)
    before = run.pending_checks
    run.finish_checks("service", ["first_output", "serving"])
    assert len(observed_mid_finish) == 2
    assert all(snapshot == before for snapshot in observed_mid_finish)
    assert ("service", "first_output") not in run.pending_checks
    assert ("service", "serving") not in run.pending_checks

    run.finish_checks("service", ["correctness"])
    run.finish_checks("second", ["first_output", "serving", "correctness"])
    assert run.pending_checks == {
        ("service", "correctness"): states.CHECK_PHASE_JUDGING,
        ("second", "correctness"): states.CHECK_PHASE_JUDGING,
    }
    observed_mid_finish.clear()
    before_judging_done = run.pending_checks
    run.finish_judging(["service", "second"], cfg.checks)
    assert len(observed_mid_finish) >= 2
    assert all(snapshot == before_judging_done for snapshot in observed_mid_finish)
    assert run.pending_checks == {}


async def test_ram_sampler_reads_consistent_check_phases_across_finish_checks(monkeypatch, client):
    rss_bumped = threading.Event()
    sampler_paused = threading.Event()
    finish_completed = threading.Event()

    monkeypatch.setattr(resources, "current_rss_bytes",
                        lambda: 2 * 1024**2 if rss_bumped.is_set() else 1)
    original_sampler = runner.PhaseSampler
    monkeypatch.setattr(runner, "PhaseSampler", lambda phase: original_sampler(phase, interval=.005))

    class _PauseAfterFirstCheck(str):
        def __ne__(self, other):
            result = super().__ne__(other)
            if (threading.current_thread().name == "giraffe-ram"
                    and rss_bumped.is_set() and not sampler_paused.is_set()):
                sampler_paused.set()
                assert finish_completed.wait(5)
            return result

    monkeypatch.setattr(states, "CHECK_PHASE_DONE", _PauseAfterFirstCheck(states.CHECK_PHASE_DONE))

    original_finish = runner._Run.finish_checks

    def finish_while_sampler_paused(self, target, checks):
        if set(checks) == {"serving", "first_output"} and not rss_bumped.is_set():
            rss_bumped.set()
            assert sampler_paused.wait(5)
            try:
                original_finish(self, target, checks)
            finally:
                finish_completed.set()
            return
        original_finish(self, target, checks)

    monkeypatch.setattr(runner._Run, "finish_checks", finish_while_sampler_paused)

    try:
        report = await runner.run_suite(config(checks=["first_output", "serving"], max_memory_mb=1))
    finally:
        finish_completed.set()

    assert sampler_paused.is_set()
    assert report.overall == "inconclusive"
    assert report.observations["resources"]["memory_interrupted_checks"] == [
        {"target": "service", "id": "first_output"},
        {"target": "service", "id": "serving"},
    ]
    assert {check.id: check.status for check in report.checks if check.id in {"first_output", "serving"}} == {
        "first_output": "inconclusive",
        "serving": "inconclusive",
    }
