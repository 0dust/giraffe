"""Saved answer pairs preserve the effective traffic condition of each request."""

import asyncio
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
from tests.test_workloads import check, config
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


def test_sustained_pairs_across_concurrency_when_repeat_counts_are_invariant(tmp_path, monkeypatch):
    def settings(concurrency):
        return {"checks": ["recovery"], "concurrency": concurrency, "sustained_seconds": .75}

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="L8N2",
        baseline=settings(1), current=settings(2),
    )
    sustained = [[record for record in report.requests if record.scenario == "sustained"]
                 for report in (baseline, current)]
    before, after = sustained
    assert (len(before), len(after)) == (6, 12)
    failing_fixture = "traffic.long_input.v1"
    assert all(row.score is True for row in before)
    assert all(row.score is (row.fixture_id != failing_fixture) for row in after)
    comparison = compare_baseline(current, baseline)
    assert check(baseline, "recovery").status == "pass"
    assert check(current, "recovery").status == "fail"
    assert check(comparison, "recovery") == check(current, "recovery")
    target, = comparison.baseline["targets"]
    assert target["comparability"] == "not_comparable"
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    assert len(flips) == changes["counts"]["correct_to_incorrect"] == 3
    assert all(pair["representative"] is True and pair["repeats"] == 6 for pair in flips)
    assert {pair["baseline_id"] for pair in flips} == {row.id for row in before if row.fixture_id == failing_fixture}
    misses = [row for row in after if row.score is False]
    assert len({pair["current_id"] for pair in flips}) == 3
    assert {pair["current_id"] for pair in flips} <= {row.id for row in misses}
    assert changes["counts"]["unchanged_correct"] == 7
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (0, 6)

    misses[0].score = True
    ambiguous = answer_changes(current, baseline)
    assert ambiguous["counts"]["correct_to_incorrect"] == 0
    assert ambiguous["counts"]["unchanged_correct"] == 7
    assert (ambiguous["unmatched"]["baseline"], ambiguous["unmatched"]["current"]) == (3, 9)
    assert ambiguous["unmatched"]["reasons"]["repeated_unpaired"] == {"baseline": 3, "current": 6}


def test_changed_multi_user_arrival_rate_pairs_only_shared_slots(tmp_path, monkeypatch):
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
    assert changes["counts"]["correct_to_incorrect"] == 1
    assert changes["counts"]["unchanged_correct"] == 3
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (4, 9)
    pair, = changes["changes"]["correct_to_incorrect"]
    before, after = ([row for row in rows if row.workload["offer_index"] == 0] for rows in arrivals)
    assert len(before) == len(after) == 1
    assert before[0].scheduled_offset_ms == after[0].scheduled_offset_ms == 0
    assert (pair["baseline_id"], pair["current_id"]) == (before[0].id, after[0].id)


@pytest.mark.parametrize(("baseline_slots", "dropped", "expected_flips"), [(1, 5, 5), (3, 0, 10)])
def test_changed_arrival_slots_pair_only_shared_offers(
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
    assert target["status"] == ("inconclusive" if dropped else "fail")
    assert any(detail["code"] == "user_slots_differs" for detail in target["reason_details"]) == bool(dropped)
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == expected_flips
    assert changes["counts"]["unchanged_correct"] == 3
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (
        10 - dropped - expected_flips, 10 - expected_flips,
    )
    before, after = (
        {(row.workload["offer_index"], row.scheduled_offset_ms): row.id for row in report.requests
         if "multi_user" in row.check_ids and row.score is score}
        for report, score in ((baseline, True), (current, False))
    )
    assert len(before) == 10 - dropped and len(after) == 10
    assert {(pair["baseline_id"], pair["current_id"])
            for pair in changes["changes"]["correct_to_incorrect"]} == {
        (before[slot], after[slot]) for slot in before.keys() & after.keys()
    }


@pytest.mark.parametrize("baseline_slots", [1, 2], ids=["binding", "nonbinding"])
def test_closed_loop_pairs_across_different_admission_limits(tmp_path, monkeypatch, baseline_slots):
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
    assert (counts[0] < counts[1]) == (baseline_slots == 1)
    expected_flips = counts[0]

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == expected_flips
    assert changes["counts"]["unchanged_correct"] == 3
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (0, counts[1] - counts[0])


@pytest.mark.parametrize(("baseline_slots", "delay_peer"), [(2, False), (5, False), (2, True)],
                         ids=["binding", "nonbinding", "staggered"])
def test_shared_closed_loop_preserves_performance_outcomes(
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
            affected_level = 2 if name == "local-a" else 1
        elif baseline_slots == 2:
            assert list(map(len, by_level[2])) == [15, 30]
            assert [max(record.overlap for record in records) for records in by_level[2]] == [2, 2]
            affected_level = 2
        else:
            affected_level = None

        expected_flips = sum(len(records[0]) for records in by_level.values())
        changes = entry["answer_changes"]
        flips = changes["changes"]["correct_to_incorrect"]
        assert len(flips) == changes["counts"]["correct_to_incorrect"] == expected_flips
        assert entry["status"] == ("inconclusive" if affected_level else "fail")
        for index, side in enumerate(("baseline", "current")):
            by_id = {record.id: record for records in by_level.values() for record in records[index]}
            assert {item[f"{side}_id"] for item in flips} <= by_id.keys()
            assert changes["unmatched"][side] == len(by_id) - expected_flips


def test_noisy_neighbor_pairs_stay_in_their_own_windows(tmp_path, monkeypatch):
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
    expected_flips = len(controls[0]) + len(probes[0])
    assert len(flips) == changes["counts"]["correct_to_incorrect"] == expected_flips
    assert {item["baseline_id"] for item in flips} == {r.id for r in controls[0] + probes[0]}
    assert {r.id for r in controls[1]} <= {item["current_id"] for item in flips}
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (
        0, len(probes[1]) - len(probes[0]),
    )

    control_id = controls[1][0].id
    windows = current.observations["targets"]["local"]["multi_user"]["windows"]
    probe_window = next(window for window in windows if window.get("role") == "probe")
    probe_window["users"][0]["request_ids"].append(control_id)
    target, = compare_baseline(current, baseline).baseline["targets"]
    result = target["answer_changes"]
    assert result["counts"]["correct_to_incorrect"] == expected_flips - 1
    assert result["changes"]["correct_to_incorrect"] == [pair for pair in flips if pair["current_id"] != control_id]


@pytest.mark.parametrize("condition", [
    "equal", "rate", "concurrency", "equal-effective-cap", "lifecycle-window", "long-cohort",
])
def test_scale_down_followups_pair_by_phase_and_scheduled_slot(tmp_path, monkeypatch, condition):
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
                report, scale, marker = await exercise_scale_down(router, settings)
                assert marker and marker["accepted"], (label, scale.summary)
            reports.append(load_report(write_report(report, directory)))
        return reports

    baseline, current = run_virtual(monkeypatch, run())
    followups = {}
    windows = {}
    peaks = {}
    offsets = {}
    occurrences = {}
    for label, report in (("baseline", baseline), ("current", current)):
        records = [record for record in report.requests if record.scenario == "scale_down_followup"]
        assert records and all(record.score is (label == "baseline") for record in records)
        expected_rate = 50 if label == "baseline" and condition == "rate" else 100
        assert {record.traffic_rate_rps for record in records} == {expected_rate}
        assert all("followup_slots" not in record.workload for record in records)
        occurrences[label] = {record.id: record.answer_occurrence for record in records}
        followups[label] = {record.id for record in records}
        offsets[label] = {record.id: record.scheduled_offset_ms for record in records}
        assert 0 in offsets[label].values()
        assert len(set(offsets[label].values())) == len(records)
        positions = [record.answer_occurrence for record in sorted(records, key=lambda row: row.scheduled_offset_ms)]
        assert positions[0] == 0
        assert positions == sorted(set(positions))
        scale = check(report, "scale_down")
        capacity = scale.metrics["results"]["capacity"]["metrics"]["windows"]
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

    comparison = compare_baseline(current, baseline)
    target, = comparison.baseline["targets"]
    changes = target["answer_changes"]
    flips = changes["changes"]["correct_to_incorrect"]
    assert check(comparison, "scale_down") == check(current, "scale_down")
    positions = {
        label: {(phase, occurrences[label][identifier], offsets[label][identifier]): identifier
                for phase in ("drain", "post_removal") for identifier in windows[label][phase]}
        for label in ("baseline", "current")
    }
    expected_pairs = {
        (positions["baseline"][position], positions["current"][position])
        for position in positions["baseline"].keys() & positions["current"].keys()
    }
    expected_flips = len(expected_pairs)
    assert len(flips) == changes["counts"]["correct_to_incorrect"] == expected_flips
    assert {(pair["baseline_id"], pair["current_id"]) for pair in flips} == expected_pairs
    for label in ("baseline", "current"):
        assert len({pair[f"{label}_id"] for pair in flips}) == len(flips)
    assert changes["counts"]["unchanged_correct"] == 2
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (
        len(followups["baseline"]) - expected_flips,
        len(followups["current"]) - expected_flips + (condition == "long-cohort"),
    )
    if condition in {"equal", "lifecycle-window"}:
        for label in ("baseline", "current"):
            pre_drain = windows[label]["pre_drain"]
            gap = windows[label]["transition_gap"]
            assert pre_drain
            assert not {pair[f"{label}_id"] for pair in flips} & (pre_drain | gap)

    if condition == "equal":
        def assert_withheld(*current_ids):
            target, = compare_baseline(current, baseline).baseline["targets"]
            result = target["answer_changes"]
            pairs = {(old, new) for old, new in expected_pairs if new not in current_ids}
            assert result["counts"]["correct_to_incorrect"] == len(pairs)
            assert {(pair["baseline_id"], pair["current_id"])
                    for pair in result["changes"]["correct_to_incorrect"]} == pairs
            assert result["counts"]["unchanged_correct"] == 2
            assert (result["unmatched"]["baseline"], result["unmatched"]["current"]) == tuple(
                len(ids) - len(pairs) for ids in followups.values()
            )
            return result

        scale = check(current, "scale_down")
        saved_windows = scale.metrics["results"]["capacity"]["metrics"]["windows"]
        removed = saved_windows["post_removal"]["request_ids"].pop()
        assert_withheld(removed)
        saved_windows["post_removal"]["request_ids"].append(removed)

        zero, = (identifier for identifier, offset in offsets["current"].items() if offset == 0)
        changed = next(record for record in current.requests if record.id == removed)
        changed.scheduled_offset_ms = 0
        assert zero in windows["current"]["pre_drain"]
        assert removed in windows["current"]["post_removal"]
        assert_withheld(zero, removed)
        changed.scheduled_offset_ms = offsets["current"][removed]

        first, second, *_ = [
            record for record in current.requests if record.id in windows["current"]["drain"]
        ]
        first.scheduled_offset_ms, second.scheduled_offset_ms = second.scheduled_offset_ms, first.scheduled_offset_ms
        result = assert_withheld(first.id, second.id)
        assert result["unmatched"]["reasons"]["unidentified"]["current"] == len(
            windows["current"]["pre_drain"] | windows["current"]["transition_gap"]
        ) + 2
        first.scheduled_offset_ms, second.scheduled_offset_ms = offsets["current"][first.id], offsets["current"][second.id]

        second_occurrence = second.answer_occurrence
        second.answer_occurrence = first.answer_occurrence
        assert_withheld(first.id, second.id)
        second.answer_occurrence = second_occurrence

        for record in current.requests:
            if record.id in offsets["current"]:
                record.scheduled_offset_ms = offsets["current"][record.id] + 1000
        assert_withheld(*followups["current"])

    if condition == "rate":
        # A delayed dispatch can put the shared time-zero offer inside both drain windows.
        zero_ids = []
        for label, report in (("baseline", baseline), ("current", current)):
            zero, = [row for row in report.requests if row.id in followups[label]
                     and row.scheduled_offset_ms == 0]
            assert zero.id in windows[label]["pre_drain"]
            assert zero.answer_occurrence == 0
            capacity = check(report, "scale_down").metrics["results"]["capacity"]["metrics"]["windows"]
            drain = capacity["drain"]
            zero.dispatch_ms = drain["metrics"]["start_ms"]
            drain["request_ids"].append(zero.id)
            zero_ids.append(zero.id)
        target, = compare_baseline(current, baseline).baseline["targets"]
        result = target["answer_changes"]
        observed = {(pair["baseline_id"], pair["current_id"])
                    for pair in result["changes"]["correct_to_incorrect"]}
        assert result["counts"]["correct_to_incorrect"] == expected_flips + 1
        assert observed == expected_pairs | {tuple(zero_ids)}

        for report in (baseline, current):
            for record in report.requests:
                if record.scenario == "scale_down_followup":
                    record.traffic_rate_rps = None
        target, = compare_baseline(current, baseline).baseline["targets"]
        changes = target["answer_changes"]
        assert changes["counts"]["correct_to_incorrect"] == 0
        assert changes["counts"]["unchanged_correct"] == 2
        assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == tuple(map(len, followups.values()))
