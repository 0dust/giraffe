"""Saved answer pairs preserve the effective traffic condition of each request."""

import asyncio
from collections import Counter
from contextlib import ExitStack

import pytest

from giraffe.cli_parser import load_report
from giraffe.reporting import compare_baseline, write_report
from giraffe.runner import run_suite
from tests.clock_helpers import seam_time
from tests.sim_endpoint import SimEndpoint
from tests.sim_replica_router import SimReplicaRouter
from tests.test_multi_user_scenarios import PROFILE
from tests.test_scale_down_e2e import config_for as scale_down_config
from tests.test_scale_down_e2e import exercise as exercise_scale_down
from tests.test_workloads import config
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")


class DelayedPeer(SimEndpoint):
    first_response_sent = False

    async def _play(self, events, to_client):
        if not self.first_response_sent:
            self.first_response_sent = True
            await self._wait(.315)
        return await super()._play(events, to_client)


def saved_pair(tmp_path, monkeypatch, *, fault_contains, baseline, current, target_models=None, delay_peer=False):
    async def run():
        reports = []
        for label, mode, settings in (("baseline", "healthy", baseline), ("current", "wrong", current)):
            endpoint_options = dict(mode=mode, fault_contains=fault_contains, first_token_delay=.012, chunk_delay=.008)
            with ExitStack() as stack:
                endpoint = stack.enter_context(SimEndpoint(**endpoint_options))
                if target_models is not None:
                    peer = stack.enter_context(DelayedPeer(**endpoint_options)) if delay_peer else endpoint
                    settings = {**settings, "targets": [
                        {"name": target, "url": server.url, "model": model}
                        for (target, model), server in zip(target_models.items(), (endpoint, peer), strict=True)
                    ]}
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


@pytest.mark.parametrize("baseline_slots", [1, 2], ids=["binding", "nonbinding"])
def test_closed_loop_slots_only_break_pairs_when_peak_concurrency_changes(tmp_path, monkeypatch, baseline_slots):
    current_slots = baseline_slots + 1

    def settings(slots):
        return {
            "checks": ["correctness", "multi_user"], "concurrency": slots,
            "test_options": {"correctness": {"concurrency": 1}},
            "multi_user": {
                "scenarios": ["repeated_requests"], "levels": [2], "duration_seconds": .3,
                "profile": PROFILE, "shapes": ["short_short"], "think_time_seconds": {"values": [0]},
            },
        }

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline=settings(baseline_slots), current=settings(current_slots),
    )
    counts = []
    for report, expected_peak, score in ((baseline, baseline_slots, True), (current, 2, False)):
        records = [record for record in report.requests if record.scenario == "multi_user_2_measurement"]
        assert records and all(record.score is score for record in records)
        assert max(
            sum(record.dispatch_ms <= start.dispatch_ms < record.completed_ms for record in records)
            for start in records
        ) == expected_peak
        counts.append(len(records))
    if baseline_slots == 1:
        assert counts[0] < counts[1]
        expected_flips = 0
    else:
        assert counts[0] == counts[1]
        expected_flips = counts[0]

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == expected_flips
    assert changes["counts"]["unchanged_correct"] == 3
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == tuple(
        count - expected_flips for count in counts
    )


@pytest.mark.parametrize(("baseline_slots", "delay_peer"), [(2, False), (5, False), (2, True)],
                         ids=["binding", "nonbinding", "staggered"])
def test_shared_closed_loop_slots_only_break_pairs_in_affected_windows(
    tmp_path, monkeypatch, baseline_slots, delay_peer,
):
    settings = {
        "checks": ["multi_user"], "overlap_models": True,
        "multi_user": {
            "scenarios": ["repeated_requests"], "levels": [1, 2], "duration_seconds": .3,
            "profile": PROFILE, "shapes": ["short_short"], "think_time_seconds": {"values": [0]},
        },
    }
    target_models = {"local-a": "model-a", "local-b": "model-b"}
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.", target_models=target_models,
        baseline={**settings, "concurrency": baseline_slots}, current={**settings, "concurrency": 4},
        delay_peer=delay_peer,
    )
    if delay_peer:
        for report in (baseline, current):
            targets = report.observations["targets"]
            _, local_level_two = targets["local-a"]["multi_user"]["windows"]
            peer_level_one, _ = targets["local-b"]["multi_user"]["windows"]
            assert local_level_two["start_ms"] < peer_level_one["end_ms"]
            assert peer_level_one["start_ms"] < local_level_two["end_ms"]

    compared = compare_baseline(current, baseline)
    assert {entry["target"] for entry in compared.baseline["targets"]} == target_models.keys()
    for entry in compared.baseline["targets"]:
        name = entry["target"]
        by_level = {
            level: [[record for record in report.requests if record.target == name
                     and record.scenario == f"multi_user_{level}_measurement"]
                    for report in (baseline, current)]
            for level in (1, 2)
        }
        if delay_peer:
            matched_levels = (1,) if name == "local-a" else (2,)
        elif baseline_slots == 2:
            assert list(map(len, by_level[2])) == [15, 30]
            assert [max(record.overlap for record in records) for records in by_level[2]] == [2, 2]
            matched_levels = (1,)
        else:
            matched_levels = (1, 2)

        expected_flips = sum(15 * level for level in matched_levels)
        changes = entry["answer_changes"]
        flips = changes["changes"]["correct_to_incorrect"]
        assert len(flips) == changes["counts"]["correct_to_incorrect"] == expected_flips
        for index, side in enumerate(("baseline", "current")):
            assert {item[side]["request_id"] for item in flips} == {
                record.id for level in matched_levels for record in by_level[level][index]
            }
            assert changes["unmatched"][side] == sum(
                len(records[index]) for level, records in by_level.items() if level not in matched_levels
            )


def test_noisy_neighbor_slot_change_preserves_the_unaffected_control(tmp_path, monkeypatch):
    settings = {
        "checks": ["multi_user"],
        "multi_user": {
            "scenarios": ["noisy_neighbors"], "levels": [2], "duration_seconds": .3,
            "profile": PROFILE, "shapes": ["short_short"], "think_time_seconds": {"values": [0]},
            "noisy_neighbors": {"heavy_profiles": ["long_short"], "triggers": ["before_output"]},
        },
    }
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="The box label is K7P4.",
        baseline={**settings, "concurrency": 1}, current={**settings, "concurrency": 2},
    )
    controls, probes = ([
        [record for record in report.requests if record.workload.get("role") == role]
        for report in (baseline, current)
    ] for role in ("control", "probe"))
    assert len(controls[0]) == len(controls[1]) > 0
    assert all(max(record.overlap for record in records) == 1 for records in controls)
    assert [max(record.overlap for record in records) for records in probes] == [1, 2]

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    assert len(flips) == changes["counts"]["correct_to_incorrect"] == len(controls[0])
    assert {item["baseline"]["request_id"] for item in flips} == {record.id for record in controls[0]}
    assert {item["current"]["request_id"] for item in flips} == {record.id for record in controls[1]}
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == tuple(map(len, probes))


@pytest.mark.parametrize("condition", [
    "equal", "rate", "concurrency", "equal-effective-cap", "lifecycle-window", "long-cohort",
])
def test_scale_down_followups_pair_within_matching_conditions(tmp_path, monkeypatch, condition):
    monkeypatch.setattr("tests.test_scale_down_e2e.time", seam_time())

    class FollowupRouter(SimReplicaRouter):
        baseline_sent = False
        wrong_followups = False

        async def _completion(self, payload, to_client):
            if payload["messages"][-1]["content"] != "SHORT":
                return await super()._completion(payload, to_client)
            if not self.baseline_sent:
                self.baseline_sent = True
                return await super()._completion(payload, to_client)

            wrong = self.wrong_followups

            class Followup:
                async def write(self, data):
                    if b'"content": "OK"' in data:
                        if condition == "concurrency":
                            await asyncio.sleep(.015)
                        if wrong:
                            data = data.replace(b'"content": "OK"', b'"content": "WRONG"')
                    await to_client.write(data)

            return await super()._completion(payload, Followup())

    async def run():
        reports = []
        for label in ("baseline", "current"):
            baseline = label == "baseline"
            directory = tmp_path / label
            directory.mkdir()
            rate = 50 if baseline and condition == "rate" else 100
            concurrency = 2 if baseline and condition == "concurrency" else 3
            global_limit = {}
            cohort = 1
            if condition == "long-cohort" and not baseline:
                concurrency, cohort = 4, 2
            if condition == "equal-effective-cap":
                global_limit = {"concurrency": 2}
                concurrency = 3 if baseline else 4
            if condition == "lifecycle-window":
                release_delay, post_seconds = (.23, .01) if baseline else (.03, .1)
            else:
                release_delay, post_seconds = .03, .03

            with FollowupRouter(release_delay=release_delay) as router:
                router.wrong_followups = not baseline
                settings = scale_down_config(
                    router, directory, retention="none",
                    scale_down={
                        "requests_per_second": rate, "concurrency": concurrency, "post_seconds": post_seconds,
                        "long_cohort_size": cohort, "min_overlap_samples": cohort,
                    },
                    **global_limit,
                )
                report, check, marker = await exercise_scale_down(router, settings)
                assert marker and marker["accepted"], (label, check.summary)
            reports.append(load_report(write_report(report, directory)))
        return reports

    baseline, current = run_virtual(monkeypatch, run())
    followups = {}
    windows = {}
    peaks = {}
    for label, report in (("baseline", baseline), ("current", current)):
        records = [record for record in report.requests if record.scenario == "scale_down_followup"]
        assert records and all(record.score is (label == "baseline") for record in records)
        expected_rate = 50 if label == "baseline" and condition == "rate" else 100
        assert {record.traffic_rate_rps for record in records} == {expected_rate}
        followups[label] = {record.id for record in records}
        check = next(check for check in report.checks if check.id == "scale_down")
        capacity = check.metrics["results"]["capacity"]["metrics"]["windows"]
        windows[label] = {phase: set(capacity[phase]["request_ids"]) for phase in ("drain", "post_removal")}
        observation = report.observations["targets"]["service"]["scale_down"]
        assert followups[label] == set(observation["followup_request_ids"])
        if condition == "long-cohort":
            assert len(observation["long_request_ids"]) == (1 if label == "baseline" else 2)
        drain_start = capacity["drain"]["metrics"]["start_ms"]
        drain_end = capacity["drain"]["metrics"]["end_ms"]
        post_start = capacity["post_removal"]["metrics"]["start_ms"]
        windows[label]["pre_drain"] = {record.id for record in records if record.dispatch_ms < drain_start}
        windows[label]["transition_gap"] = {record.id for record in records if drain_end <= record.dispatch_ms < post_start}
        assert set.union(*windows[label].values()) == followups[label]
        assert sum(map(len, windows[label].values())) == len(followups[label])
        if condition == "concurrency":
            lifetimes = [(record.timing_start_ms, record.timing_start_ms + record.elapsed_ms) for record in records]
            peaks[label] = max(sum(start <= at < end for start, end in lifetimes) for at, _ in lifetimes)

    if condition == "concurrency":
        assert peaks == {"baseline": 1, "current": 2}
        assert len(followups["baseline"]) < len(followups["current"])
    if condition == "lifecycle-window":
        assert len(windows["baseline"]["drain"]) > len(windows["current"]["drain"])
        assert (len(windows["baseline"]["post_removal"]), len(windows["current"]["post_removal"])) == (1, 10)

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    expected_phase_pairs = {}
    equal_conditions = condition in {"equal", "equal-effective-cap"}
    if equal_conditions or condition == "lifecycle-window":
        for phase, baseline_ids in windows["baseline"].items():
            current_ids = windows["current"][phase]
            if equal_conditions:
                assert len(baseline_ids) == len(current_ids) > 0
            expected_phase_pairs[phase, phase] = min(len(baseline_ids), len(current_ids))
    if condition == "long-cohort":
        for phase in ("transition_gap", "post_removal"):
            assert len(windows["baseline"][phase]) == len(windows["current"][phase]) > 0
            expected_phase_pairs[phase, phase] = len(windows["current"][phase])
    expected_flips = sum(expected_phase_pairs.values())
    assert len(flips) == changes["counts"]["correct_to_incorrect"] == expected_flips

    phases_by_id = {
        label: {request_id: phase for phase, ids in phases.items() for request_id in ids}
        for label, phases in windows.items()
    }
    assert Counter(
        (phases_by_id["baseline"][pair["baseline"]["request_id"]], phases_by_id["current"][pair["current"]["request_id"]])
        for pair in flips
    ) == expected_phase_pairs
    for label in ("baseline", "current"):
        assert len({pair[label]["request_id"] for pair in flips}) == len(flips)
    assert changes["counts"]["unchanged_correct"] == 2
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == tuple(
        len(ids) - expected_flips + (condition == "long-cohort" and label == "current")
        for label, ids in followups.items()
    )

    if condition == "equal":
        check = next(check for check in current.checks if check.id == "scale_down")
        saved_windows = check.metrics["results"]["capacity"]["metrics"]["windows"]
        omitted = saved_windows["post_removal"]["request_ids"].pop()
        target, = compare_baseline(current, baseline).baseline["targets"]
        changes = target["answer_changes"]
        flips = changes["changes"]["correct_to_incorrect"]
        assert changes["counts"]["correct_to_incorrect"] == expected_flips - 1
        assert {pair["current"]["request_id"] for pair in flips} == followups["current"] - {omitted}
        assert changes["counts"]["unchanged_correct"] == 2
        assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == 1
        assert changes["unmatched"]["reasons"]["unidentified"]["current"] == 1

    if condition == "rate":
        for report in (baseline, current):
            for record in report.requests:
                if record.scenario == "scale_down_followup":
                    record.traffic_rate_rps = None
        target, = compare_baseline(current, baseline).baseline["targets"]
        changes = target["answer_changes"]
        assert changes["counts"]["correct_to_incorrect"] == 0
        assert changes["counts"]["unchanged_correct"] == 2
        assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == tuple(map(len, followups.values()))
