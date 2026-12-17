"""Saved answer matching across scheduled Load admission conditions."""

from collections import Counter

import pytest

from giraffe.reporting import compare_baseline
from tests.test_answer_change_conditions import saved_pair

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.mark.parametrize(
    ("limits", "dispatched", "peaks", "flips"),
    [
        pytest.param((1, 2), (38, 75), (1, 2), 5, id="binding"),
        pytest.param((2, 3), (75, 75), (2, 2), 80, id="nonbinding"),
    ],
)
def test_scheduled_load_admission_change_keeps_only_comparable_answers(
    tmp_path, monkeypatch, limits, dispatched, peaks, flips,
):
    def settings(slots):
        return {
            "checks": ["correctness", "load"],
            "concurrency": slots,
            "test_options": {"correctness": {"concurrency": 1}},
            "load_test": {
                "workloads": {"combinations": {"selected": ["short_short"]}},
                "patterns": {
                    "concurrent": {"enabled": False},
                    "constant": {"enabled": True},
                    "rates": [5, 75],
                },
                "schedule": {"duration_seconds": 1},
                "pass_criteria": {"min_valid_responses": 1, "max_completion_ms": 1000},
            },
        }

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=settings(limits[0]), current=settings(limits[1]),
    )
    for report, slots, sent, peak, correct in zip(
        (baseline, current), limits, dispatched, peaks, (True, False), strict=True,
    ):
        load, = (check for check in report.checks if check.id == "load" and check.target == "local")
        assert {point["rate"] for point in load.metrics["points"]} == {5, 75}
        for point in load.metrics["points"]:
            scheduled = point["rate"]
            delivered, observed_peak = (5, 1) if scheduled == 5 else (sent, peak)
            assert point["admission_limit"] == slots
            assert point["scheduled"] == scheduled
            assert point["dispatched"] == delivered
            assert point["local_drops"] == scheduled - delivered
            assert point["client_peak_inflight"] == observed_peak

            rows = [row for row in report.requests if row.id in point["request_ids"]]
            assert len(rows) == delivered
            assert all(row.score is correct for row in rows)

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["unchanged_correct"] == 3
    assert changes["counts"]["correct_to_incorrect"] == flips
    current_rates = {row.id: row.load_point["rate"] for row in current.requests if row.load_point}
    assert Counter(
        current_rates[change["current"]["request_id"]] for change in changes["changes"]["correct_to_incorrect"]
    ) == ({5: 5, 75: 75} if flips == 80 else {5: 5})
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (
        5 + dispatched[0] - flips, 5 + dispatched[1] - flips,
    )
