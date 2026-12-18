"""Saved answer comparisons account for the pause preceding each request."""

import json

import pytest

from giraffe.cli_parser import load_report
from giraffe.reporting import compare_baseline
from tests.test_answer_change_conditions import saved_pair
from tests.test_multi_user_scenarios import PROFILE

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.mark.parametrize(("baseline_delay", "saved_pause_fault"), [
    (0, None), (.1, None), (.1, "missing"), (.1, "invalid"),
], ids=["changed-pause", "equal-pause", "missing-pause", "invalid-pause"])
def test_fixed_session_followups_pair_at_equal_delays(tmp_path, monkeypatch, baseline_delay, saved_pause_fault):
    def settings(delay):
        return {"checks": ["sessions"], "sessions": {
            "modes": ["fixed"], "sessions": 2, "concurrency": 1, "delay_seconds": delay,
        }}

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="Repeat exactly",
        baseline=settings(baseline_delay), current=settings(.1),
    )
    followups = {}
    for side, report, delay, score in (("baseline", baseline, baseline_delay, True),
                                       ("current", current, .1, False)):
        initial = [record for record in report.requests if record.scenario == "session_fixed_turn0"]
        later = [record for record in report.requests if record.scenario == "session_fixed_turn1"]
        assert len(initial) == len(later) == 2
        assert all(record.score is True and record.workload["configured_delay_seconds"] == 0
                   for record in initial)
        assert all(record.score is score and record.workload["configured_delay_seconds"] == delay
                   for record in later)
        followups[side] = {record.id for record in later}

    if saved_pause_fault:
        for side, ids in followups.items():
            path = tmp_path / side / "report.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            for record in saved["requests"]:
                if record["id"] in ids:
                    if saved_pause_fault == "missing":
                        del record["workload"]["configured_delay_seconds"]
                    else:
                        record["workload"]["configured_delay_seconds"] = "0.1"
            path.write_text(json.dumps(saved), encoding="utf-8")
        baseline = load_report(tmp_path / "baseline")
        current = load_report(tmp_path / "current")

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    expected_flips = 2 if baseline_delay == .1 and not saved_pause_fault else 0
    assert len(flips) == changes["counts"]["correct_to_incorrect"] == expected_flips
    assert changes["counts"]["unchanged_correct"] == 2
    for side, ids in followups.items():
        assert {flip[side]["request_id"] for flip in flips} == (ids if expected_flips else set())
        assert changes["unmatched"][side] == 2 - expected_flips
        if saved_pause_fault:
            assert changes["unmatched"]["reasons"]["unidentified"][side] == 2


@pytest.mark.parametrize(("baseline_pause", "saved_followup_fault"), [
    (0, None), (.1, None), (0, "missing-scenario"), (0, "missing-conditions"),
], ids=["changed-pause", "equal-pause", "missing-scenario", "missing-conditions"])
def test_multi_user_requests_pair_at_equal_preceding_pauses(
    tmp_path, monkeypatch, baseline_pause, saved_followup_fault,
):
    def settings(pause):
        return {"checks": ["multi_user"], "multi_user": {
            "scenarios": ["repeated_requests"], "levels": [2], "duration_seconds": .5,
            "profile": PROFILE, "shapes": ["short_short"], "think_time_seconds": {"values": [pause]},
        }}

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=settings(baseline_pause), current=settings(.1),
    )
    measurements = {}
    for side, report, pause, score in (("baseline", baseline, baseline_pause, True),
                                       ("current", current, .1, False)):
        records = [record for record in report.requests if record.scenario == "multi_user_2_measurement"]
        assert len(records) == (10 if pause else 50)
        assert sum(record.workload["request_sequence"] == 1 for record in records) == 2
        for record in records:
            expected_pause = 0 if record.workload["request_sequence"] == 1 else pause
            assert record.score is score
            assert record.workload["think_time_seconds"] == expected_pause
        measurements[side] = {record.id: record for record in records}
        if saved_followup_fault:
            for record in records:
                if record.workload["request_sequence"] > 1:
                    del record.workload["scenario"]
                    if saved_followup_fault == "missing-conditions":
                        del record.workload["think_time_seconds"]
        if saved_followup_fault == "missing-conditions":
            window, = report.observations["targets"]["local"]["multi_user"]["windows"]
            del window["scenario"]

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    expected_current_ids = {
        record.id for record in measurements["current"].values()
        if baseline_pause == .1 or record.workload["request_sequence"] == 1
    }
    assert len(flips) == changes["counts"]["correct_to_incorrect"] == len(expected_current_ids)
    assert {flip["current"]["request_id"] for flip in flips} == expected_current_ids
    for flip in flips:
        before = measurements["baseline"][flip["baseline"]["request_id"]].workload
        after = measurements["current"][flip["current"]["request_id"]].workload
        assert before["user_id"] == after["user_id"]
        assert before["think_time_seconds"] == after["think_time_seconds"]
        if saved_followup_fault:
            assert before["request_sequence"] == after["request_sequence"] == 1
    for side, records in measurements.items():
        assert changes["unmatched"][side] == len(records) - len(expected_current_ids)
