"""Saved answer matching across scheduled Load admission conditions."""

from collections import Counter

import pytest

from giraffe import states
from giraffe.reporting import compare_baseline
from tests.test_answer_change_conditions import saved_pair

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def load_settings(slots, *, duration=1):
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
            "schedule": {"duration_seconds": duration},
            "pass_criteria": {"min_valid_responses": 1, "max_completion_ms": 1000},
        },
    }


def test_default_load_rates_match_equal_numeric_options(tmp_path, monkeypatch):
    defaults, explicit = load_settings(2), load_settings(2)
    del defaults["load_test"]["patterns"]["rates"]
    explicit["load_test"]["patterns"]["rates"] = [1.0, 2.0]
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=defaults, current=explicit,
    )
    points = [
        next(check for check in report.checks if check.id == "load").metrics["points"]
        for report in (baseline, current)
    ]
    assert [{point["rate"] for point in rows} for rows in points] == [{1, 2}, {1, 2}]
    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == 3
    assert changes["counts"]["unchanged_correct"] == 3
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == 0


@pytest.mark.parametrize(("constant", "gaps", "paired"), [
    pytest.param(False, (.5, .5), 4, id="bursts-only"),
    pytest.param(True, (.5, .5), 9, id="constant-and-bursts"),
    pytest.param(False, (2, 3), 2, id="different-gaps-after-window"),
    pytest.param(False, (.5, .6), 2, id="different-observed-burst-offsets"),
])
def test_load_pairs_simultaneous_burst_offers_individually(tmp_path, monkeypatch, constant, gaps, paired):
    def settings(gap):
        config = load_settings(4)
        config["load_test"]["patterns"].update(
            concurrent={"enabled": False, "levels": [1, 2]},
            constant={"enabled": constant},
            poisson={"enabled": False, "seed": 12},
            bursts={"enabled": True, "size": 2, "first_seconds": 0, "gap_seconds": gap},
            rates=[5],
        )
        return config

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=settings(gaps[0]), current=settings(gaps[1]),
    )

    def positions(report, gap):
        load, = [check for check in report.checks if check.id == "load"]
        bursts = [
            offer for point in load.metrics["points"] for offer in point["offers"]
            if offer["origin"] == "burst"
        ]
        assert Counter(offer["offset_seconds"] for offer in bursts) == (
            {0: 2, gap: 2} if gap < 1 else {0: 2}
        )
        offers = {
            (point["id"], index, offer["offset_seconds"]): offer
            for point in load.metrics["points"] for index, offer in enumerate(point["offers"])
        }
        assert sum(offer["origin"] == "arrival" for offer in offers.values()) == (5 if constant else 0)
        return {position: offer["request_id"] for position, offer in offers.items()}, bursts

    before, _ = positions(baseline, gaps[0])
    after, bursts = positions(current, gaps[1])
    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    expected = {(before[position], after[position]) for position in before.keys() & after.keys()}
    assert changes["counts"]["correct_to_incorrect"] == len(expected) == len(flips) == paired
    assert {(pair["baseline_id"], pair["current_id"]) for pair in flips} == expected
    assert changes["counts"]["unchanged_correct"] == 3
    unmatched = len(before) - paired
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == unmatched

    first, second = [offer for offer in bursts if offer["offset_seconds"] == 0]
    damaged_ids = {first["request_id"], second["request_id"]}
    first["request_id"], second["request_id"] = second["request_id"], first["request_id"]
    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    assert changes["counts"]["correct_to_incorrect"] == len(expected) - 2
    assert {(pair["baseline_id"], pair["current_id"]) for pair in flips} == {
        pair for pair in expected if pair[1] not in damaged_ids
    }
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == unmatched + 2


@pytest.mark.parametrize(
    ("limits", "dispatched", "peaks", "flips"),
    [
        pytest.param((1, 2), (38, 75), (1, 2), 43, id="binding"),
        pytest.param((2, 3), (75, 75), (2, 2), 80, id="nonbinding"),
    ],
)
def test_scheduled_load_admission_change_pairs_shared_offers(
    tmp_path, monkeypatch, limits, dispatched, peaks, flips,
):
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=load_settings(limits[0]), current=load_settings(limits[1]),
    )
    scheduled_positions = []
    for report, slots, sent, peak, correct in zip(
        (baseline, current), limits, dispatched, peaks, (True, False), strict=True,
    ):
        load, = (check for check in report.checks if check.id == "load" and check.target == "local")
        assert {point["rate"] for point in load.metrics["points"]} == {5, 75}
        point_positions = {}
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
            positions = {
                offer["request_id"]: index for index, offer in enumerate(point["offers"])
                if offer.get("request_id") in point["request_ids"]
            }
            assert {row.id: row.answer_occurrence for row in rows} == positions
            for index, offer in enumerate(point["offers"]):
                if offer.get("request_id") in positions:
                    point_positions[point["id"], index, offer["offset_seconds"]] = offer["request_id"]
        scheduled_positions.append(point_positions)

    target, = compare_baseline(current, baseline).baseline["targets"]
    assert target["load_test"]["status"] == "fail"
    assert target["status"] == "fail"
    changes = target["answer_changes"]
    assert changes["counts"]["unchanged_correct"] == 3
    assert changes["counts"]["correct_to_incorrect"] == flips
    current_rates = {row.id: row.load_point["rate"] for row in current.requests if row.load_point}
    assert Counter(
        current_rates[change["current_id"]] for change in changes["changes"]["correct_to_incorrect"]
    ) == {5: 5, 75: dispatched[0]}
    before, after = scheduled_positions
    assert {(pair["baseline_id"], pair["current_id"])
            for pair in changes["changes"]["correct_to_incorrect"]} == {
        (before[position], after[position]) for position in before.keys() & after.keys()
    }
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (
        5 + dispatched[0] - flips, 5 + dispatched[1] - flips,
    )


def test_scheduled_load_complementary_drops_do_not_pair(tmp_path, monkeypatch):
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=load_settings(2), current=load_settings(2),
    )
    for parity, report in enumerate((baseline, current)):
        load = next(check for check in report.checks if check.id == "load")
        point = next(point for point in load.metrics["points"] if point["rate"] == 75)
        omitted = set()
        for index, offer in enumerate(point["offers"]):
            if index % 2 != parity:
                omitted.add(offer.pop("request_id"))
                offer["outcome"] = states.OFFER_DROPPED_LOCAL
        point["request_ids"] = [identifier for identifier in point["request_ids"] if identifier not in omitted]
        point["local_drops"] = point["not_sent"] = len(omitted)
        point["dispatched"] = len(point["request_ids"])
        load.evidence_ids = [identifier for identifier in load.evidence_ids if identifier not in omitted]
        report.requests = [row for row in report.requests if row.id not in omitted]
        accounting = report.observations["request_counts"]
        accounting["targets"]["local"]["saved_observations"] -= len(omitted)
        if "saved_observations" in accounting:
            accounting["saved_observations"] -= len(omitted)

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["coverage"] == {"baseline": "known", "current": "known"}
    assert changes["counts"]["correct_to_incorrect"] == 5
    assert changes["counts"]["unchanged_correct"] == 3
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (38, 37)


@pytest.mark.parametrize("damage", [False, True], ids=["extended", "damaged-future-offer"])
def test_scheduled_load_slots_survive_extended_plan(tmp_path, monkeypatch, damage):
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=load_settings(2), current=load_settings(2, duration=2),
    )

    def five_per_second(report):
        check = next(check for check in report.checks if check.id == "load")
        return next(point for point in check.metrics["points"] if point["rate"] == 5)

    old, new = map(five_per_second, (baseline, current))
    assert [len(point["offers"]) for point in (old, new)] == [5, 10]
    if damage:
        new["offers"][-1]["shape"] = None

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    observed = {(pair["baseline_id"], pair["current_id"])
                for pair in changes["changes"]["correct_to_incorrect"]
                if pair["baseline_id"] in old["request_ids"] or pair["current_id"] in new["request_ids"]}
    expected = {(before["request_id"], after["request_id"])
                for before, after in zip(old["offers"], new["offers"][:5], strict=True)}
    assert observed == expected
