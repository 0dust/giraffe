"""Saved answer comparisons follow identities across different execution pauses."""

import pytest

from giraffe.reporting import compare_baseline
from tests.test_answer_change_conditions import saved_pair
from tests.test_multi_user_scenarios import PROFILE
from tests.test_workloads import check

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.mark.parametrize("missing_settings", [False, True], ids=["changed", "missing"])
def test_fixed_session_pairs_turns_across_pauses_and_concurrency(tmp_path, monkeypatch, missing_settings):
    def settings(concurrency, delay):
        return {"checks": ["correctness", "sessions"], "sessions": {
            "modes": ["fixed"], "sessions": 2, "concurrency": concurrency, "delay_seconds": delay,
        }}

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="Repeat exactly",
        baseline=settings(1, 0), current=settings(2, .1),
    )
    expected = {}
    for report, concurrency, delay, score in ((baseline, 1, 0, True), (current, 2, .1, False)):
        initial = [row for row in report.requests if row.scenario == "session_fixed_turn0"]
        later = [row for row in report.requests if row.scenario == "session_fixed_turn1"]
        assert len(initial) == len(later) == 2
        assert all(row.score is True and row.workload["configured_delay_seconds"] == 0 for row in initial)
        assert all(row.score is score and row.workload["configured_delay_seconds"] == delay for row in later)
        expected[concurrency] = {
            (row.workload["session_id"], row.fixture_id): row.id for row in later
        }
        assert len(expected[concurrency]) == 2

        if missing_settings:
            for row in later:
                del row.workload["configured_delay_seconds"]
            conditions = report.observations["targets"]["local"]["conditions"]
            session, = [row["condition"] for row in conditions if row["condition"]["id"] == "session_fixed"]
            assert session["parameters"].pop("concurrency") == concurrency

    comparison = compare_baseline(current, baseline)
    assert check(comparison, "sessions") == check(current, "sessions")
    target, = comparison.baseline["targets"]
    if not missing_settings:
        assert target["comparability"] == "not_comparable"
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    assert len(flips) == changes["counts"]["correct_to_incorrect"] == 2
    assert changes["counts"]["unchanged_correct"] == 5
    assert expected[1].keys() == expected[2].keys()
    assert {(pair["baseline_id"], pair["current_id"]) for pair in flips} == {
        (expected[1][position], expected[2][position]) for position in expected[1]
    }
    assert {pair["scenario"] for pair in flips} == {"session_fixed_turn1"}
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == 0


@pytest.mark.parametrize("missing_pause", [False, True], ids=["changed", "missing"])
def test_multi_user_pairs_by_user_and_sequence_across_think_times(tmp_path, monkeypatch, missing_pause):
    def settings(pause):
        return {"checks": ["multi_user"], "multi_user": {
            "scenarios": ["repeated_requests"], "levels": [2], "duration_seconds": .5,
            "profile": PROFILE, "shapes": ["short_short"], "think_time_seconds": {"values": [pause]},
        }}

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=settings(0), current=settings(.1),
    )
    positions = []
    for report, pause, score in ((baseline, 0, True), (current, .1, False)):
        records = [row for row in report.requests if row.scenario == "multi_user_2_measurement"]
        assert len(records) == (10 if pause else 50)
        indexed = {}
        for row in records:
            identity = (row.workload["user_id"], row.workload["request_sequence"])
            assert row.score is score
            assert row.workload["think_time_seconds"] == (0 if identity[1] == 1 else pause)
            if missing_pause:
                del row.workload["think_time_seconds"]
            indexed[identity] = row.id
        assert len(indexed) == len(records)
        positions.append(indexed)

    comparison = compare_baseline(current, baseline)
    assert check(comparison, "multi_user") == check(current, "multi_user")
    target, = comparison.baseline["targets"]
    assert target["comparability"] == "not_comparable"
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    assert len(flips) == changes["counts"]["correct_to_incorrect"] == 10
    before, after = positions
    assert after.keys() <= before.keys()
    assert {(pair["baseline_id"], pair["current_id"]) for pair in flips} == {
        (before[position], after[position]) for position in after
    }
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (40, 0)
