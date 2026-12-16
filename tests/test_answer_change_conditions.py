"""Saved answer pairs preserve the effective traffic condition of each request."""

import pytest

from giraffe.cli_parser import load_report
from giraffe.reporting import compare_baseline, write_report
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_multi_user_scenarios import PROFILE
from tests.test_workloads import config
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def saved_pair(tmp_path, monkeypatch, *, fault_contains, baseline, current):
    async def run():
        reports = []
        for label, mode, settings in (("baseline", "healthy", baseline), ("current", "wrong", current)):
            with SimEndpoint(mode=mode, fault_contains=fault_contains,
                             first_token_delay=.012, chunk_delay=.008) as endpoint:
                report = await run_suite(config(endpoint, retention="none", max_memory_mb=0, **settings))
            reports.append(load_report(write_report(report, tmp_path / label)))
        return reports

    return run_virtual(monkeypatch, run())


def answer_changes(current, baseline):
    target, = compare_baseline(current, baseline).baseline["targets"]
    assert target["comparability"] == "not_comparable"
    return target["answer_changes"]


def test_changed_fixed_session_concurrency_keeps_serial_correctness(tmp_path, monkeypatch):
    def settings(concurrency):
        return {"checks": ["correctness", "sessions"], "sessions": {
            "modes": ["fixed"], "sessions": 2, "concurrency": concurrency, "delay_seconds": 0,
        }}

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="Repeat exactly",
        baseline=settings(1), current=settings(2),
    )
    fixed = [[record for record in report.requests if "sessions" in record.check_ids]
             for report in (baseline, current)]
    assert [len(records) for records in fixed] == [4, 4]
    assert sum(record.score is False for record in fixed[1]) == 2
    assert all(record.score is True for record in fixed[0])
    changes = answer_changes(current, baseline)
    assert changes["counts"]["correct_to_incorrect"] == 0
    assert changes["counts"]["unchanged_correct"] == 3
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == 4


def test_changed_sustained_recovery_concurrency_keeps_serial_controls(tmp_path, monkeypatch):
    def settings(concurrency):
        return {"checks": ["recovery"], "concurrency": concurrency, "sustained_seconds": .75}

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="L8N2",
        baseline=settings(1), current=settings(2),
    )
    sustained = [[record for record in report.requests if record.scenario == "sustained"]
                 for report in (baseline, current)]
    assert len(sustained[0]) >= 2 and len(sustained[1]) > len(sustained[0])
    assert any(record.score is False for record in sustained[1])
    assert all(record.score is True for record in sustained[0])
    serial_phases = {"recovery_prime", "recovery_baseline", "recovery"}
    controls = [[record for record in report.requests if record.scenario in serial_phases]
                for report in (baseline, current)]
    assert [len(records) for records in controls] == [5, 5]
    assert all(record.score is True for records in controls for record in records)

    changes = answer_changes(current, baseline)
    assert changes["counts"]["correct_to_incorrect"] == 0
    assert changes["counts"]["unchanged_correct"] == 5
    assert changes["unmatched"]["baseline"] == len(sustained[0])
    assert changes["unmatched"]["current"] == len(sustained[1])


def test_changed_multi_user_arrival_rate_keeps_serial_correctness(tmp_path, monkeypatch):
    def settings(requests_per_second):
        return {"checks": ["correctness", "multi_user"], "multi_user": {
            "scenarios": ["arrivals"], "levels": [1], "duration_seconds": 1, "profile": PROFILE,
            "shapes": ["short_short"], "arrivals": {"requests_per_second": requests_per_second},
        }}

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=settings(5), current=settings(10),
    )
    arrivals = [[record for record in report.requests if "multi_user" in record.check_ids]
                for report in (baseline, current)]
    assert [len(records) for records in arrivals] == [5, 10]
    assert all(record.score is True for record in arrivals[0])
    assert all(record.score is False for record in arrivals[1])
    changes = answer_changes(current, baseline)
    assert changes["counts"]["correct_to_incorrect"] == 0
    assert changes["counts"]["unchanged_correct"] == 3
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (5, 10)


@pytest.mark.parametrize(("baseline_slots", "dropped", "expected_flips"), [(1, 5, 0), (3, 0, 10)])
def test_changed_arrival_slots_only_break_pairs_when_offers_were_dropped(
    tmp_path, monkeypatch, baseline_slots, dropped, expected_flips,
):
    def settings(slots):
        return {
            "checks": ["correctness", "multi_user"], "concurrency": slots,
            "test_options": {"correctness": {"concurrency": 1}},
            "multi_user": {
                "scenarios": ["arrivals"], "levels": [2], "duration_seconds": 1, "profile": PROFILE,
                "shapes": ["short_short"], "arrivals": {"requests_per_second": 5},
            },
        }

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=settings(baseline_slots), current=settings(2),
    )
    for report, slots, local_drops in ((baseline, baseline_slots, dropped), (current, 2, 0)):
        window, = report.observations["targets"]["local"]["multi_user"]["windows"]
        assert window["max_in_flight"] == slots
        assert window["offer_accounting"]["planned"] == 10
        assert window["offer_accounting"]["dropped_local"] == local_drops
        assert window["offer_accounting"]["dispatched"] == 10 - local_drops

    target, = compare_baseline(current, baseline).baseline["targets"]
    assert any(detail["code"] == "user_slots_differs" for detail in target["reason_details"]) == bool(dropped)
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == expected_flips
    assert changes["counts"]["unchanged_correct"] == 3
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (
        10 - dropped - expected_flips, 10 - expected_flips,
    )
