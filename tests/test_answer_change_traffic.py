"""Answers pair at the planned position that each workload gave them."""

import asyncio
import json
from itertools import count

import pytest

from giraffe.answer_changes import GAINED, LOST, describe_answer_changes
from giraffe.reporting import compare_baseline
from giraffe.workloads import consistency_text
from tests.answer_change_runs import (
    LABEL, attempts, changed_attempts, changes_between, linked, questions, reasons, reloaded, saved_pair, saved_run,
    saved_target_pair, unmatched,
)
from tests.clock_helpers import seam_time
from tests.sim_endpoint import SimEndpoint
from tests.sim_replica_router import SimReplicaRouter
from tests.test_multi_user_scenarios import PROFILE
from tests.test_request_pack import case, run_choice_pack
from tests.test_scale_down_e2e import config_for as scale_down_config
from tests.test_scale_down_e2e import exercise as exercise_scale_down
from tests.test_workloads import check
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def multi_user(scenario, concurrency=2, **updates):
    return {"checks": ["multi_user"], "concurrency": concurrency, "multi_user": {
        "scenarios": [scenario], "levels": [2], "duration_seconds": 1, "warmup_seconds": 0, "profile": PROFILE,
        "shapes": ["short_short"], "think_time_seconds": {"values": [0]}, **updates,
    }}


def load(slots=2, duration=1, **patterns):
    return {"checks": ["load"], "concurrency": slots, "load_test": {
        "workloads": {"combinations": {"selected": ["short_short"]}},
        "patterns": {"concurrent": {"enabled": False}, "constant": {"enabled": True}, "rates": [5, 75], **patterns},
        "schedule": {"duration_seconds": duration},
        "pass_criteria": {"min_valid_responses": 1, "max_completion_ms": 1000},
    }}


def bursts(gap, constant=False):
    return load(4, constant={"enabled": constant}, rates=[5], concurrent={"enabled": False, "levels": [1, 2]},
                bursts={"enabled": True, "size": 2, "first_seconds": 0, "gap_seconds": gap})


def sessions(concurrency, delay):
    return {"checks": ["sessions"], "sessions": {
        "modes": ["fixed"], "sessions": 2, "concurrency": concurrency, "delay_seconds": delay}}


def conversations(mode="fixed"):
    return multi_user("repeated_requests", 1, levels=[1], duration_seconds=.15,
                      conversations={"modes": [mode], "delay_seconds": 0})


def recovery(rate=None):
    phases = {"sustained_seconds": 2, "lighter_seconds": 2, "control_seconds": 2}
    return multi_user("recovery", recovery=phases | ({"sustained_requests_per_second": rate} if rate else {}))


def noisy(concurrency):
    return multi_user("noisy_neighbors", concurrency, duration_seconds=.3,
                      noisy_neighbors={"heavy_profiles": ["long_short"], "triggers": ["before_output"]})


def by_turn(report):
    """Positions read from the request fields that a person would compare."""
    fields = ("role", "user_id", "session_id", "conversation_sequence", "turn_id")
    return {(row.scenario, row.fixture_id, *(row.workload.get(field) for field in fields),
             None if "conversation_sequence" in row.workload else row.workload.get("request_sequence")): row
            for row in report.requests if row.workload.get("phase") != "warmup"}


def by_offer(report):
    """Positions read from the schedules that Load and Multi-user save beside their requests."""
    windows = report.observations["targets"]["local"].get("multi_user", {}).get("windows", [])
    points = [point for row in report.checks if row.id == "load" for point in row.metrics.get("points", ())]
    fields = ("offset_seconds", "user_id", "work_sequence", "matched_work_sequence", "origin")
    records = {row.id: row for row in report.requests}
    return {(owner["id"], index, *(offer.get(field) for field in fields)): records[offer["request_id"]]
            for owner in (*windows, *points) for index, offer in enumerate(owner["offers"]) if offer.get("request_id")}


@pytest.mark.parametrize("key, baseline, current, fault, expected", [
    # expected is (wrong answers paired, baseline attempts left over, current attempts left over)
    pytest.param(by_offer, multi_user("arrivals", levels=[1], arrivals={"requests_per_second": 5}),
                 multi_user("arrivals", levels=[1], arrivals={"requests_per_second": 10}), LABEL, (1, 4, 9),
                 id="arrival-rate"),
    pytest.param(by_offer, multi_user("arrivals", 1, arrivals={"requests_per_second": 5}),
                 multi_user("arrivals", 2, arrivals={"requests_per_second": 5}), LABEL, (5, 0, 5),
                 id="arrivals-dropped-locally"),
    pytest.param(by_offer, multi_user("arrivals"), multi_user("arrivals", arrivals={"requests_per_second": 1.0}),
                 LABEL, (2, 0, 0), id="arrivals-explicit-default"),
    pytest.param(by_offer, recovery(), recovery(2.0), LABEL, (12, 0, 0), id="recovery-explicit-default"),
    pytest.param(by_offer, recovery(), recovery(3.0), LABEL, (4, 8, 12), id="recovery-faster"),
    pytest.param(by_turn, multi_user("repeated_requests", 1, duration_seconds=.3),
                 multi_user("repeated_requests", 2, duration_seconds=.3), LABEL, (15, 0, 15), id="closed-loop-slots"),
    pytest.param(by_turn, multi_user("repeated_requests", duration_seconds=.5),
                 multi_user("repeated_requests", duration_seconds=.5, think_time_seconds={"values": [.1]}),
                 LABEL, (10, 40, 0), id="think-time"),
    pytest.param(by_turn, conversations(), conversations(), "Remember the name", (4, 4, 4), id="first-turn-fails"),
    pytest.param(by_turn, conversations(), conversations(), "Repeat exactly", (4, 0, 0), id="last-turn-fails"),
    pytest.param(by_turn, noisy(1), noisy(2), LABEL, None, id="noisy-neighbors"),
    pytest.param(by_turn, sessions(1, 0), sessions(2, .1), "Repeat exactly", (2, 0, 0), id="session-pauses"),
    pytest.param(by_offer, load(rates=[1.0, 2.0]), load(rates=[1, 2]), LABEL, (3, 0, 0), id="load-rates"),
    pytest.param(by_offer, load(1), load(2), LABEL, (43, 0, 37), id="load-dropped-locally"),
    pytest.param(by_offer, load(), load(duration=2), LABEL, (80, 0, 70), id="load-longer"),
    pytest.param(by_offer, bursts(.5), bursts(.5), LABEL, (4, 0, 0), id="bursts-share-a-time"),
    pytest.param(by_offer, bursts(.5, True), bursts(.5, True), LABEL, (9, 0, 0), id="bursts-over-constant"),
    pytest.param(by_offer, bursts(.5), bursts(.6), LABEL, (2, 2, 2), id="burst-gap"),
])
def test_attempts_pair_only_at_shared_positions(tmp_path, monkeypatch, key, baseline, current, fault, expected):
    old, new = saved_pair(tmp_path, monkeypatch, fault_contains=fault, baseline=baseline, current=current)
    before, after = key(old), key(new)
    changes = changes_between(new, old)
    assert linked(changes) == {(before[place].id, after[place].id) for place in before.keys() & after.keys()
                               if before[place].score is True and after[place].score is False}
    if expected:
        assert (attempts(changes)[0], *unmatched(changes)) == expected
    assert attempts(changes)[0] > 0 and attempts(changes)[1] == 0
    assert not any(attempt.get("representative") for attempt in changed_attempts(changes))


@pytest.mark.parametrize("gap, duration, wrong_from, counts, left_over", [
    (.5, 1, 500, {"correct_to_incorrect": 1}, (0, 0)),
    (.6, 1, 500, {"not_fully_compared": 1}, (2, 2)),
    (.5, 2, 1000, {"unchanged": 1}, (0, 4)),
])
def test_a_question_left_over_in_both_runs_is_not_unchanged(
        tmp_path, monkeypatch, gap, duration, wrong_from, counts, left_over):
    settings = bursts(gap)
    settings["load_test"]["schedule"]["duration_seconds"] = duration
    baseline = run_virtual(monkeypatch, saved_run(tmp_path / "baseline", bursts(.5)))
    current = run_virtual(monkeypatch, saved_run(tmp_path / "current", settings))
    wrong = {row.id for row in by_offer(current).values() if row.scheduled_offset_ms >= wrong_from}
    assert wrong
    current.requests = [row.model_copy(update={"score": False}) if row.id in wrong else row
                        for row in current.requests]
    changes = changes_between(current, baseline)
    assert {key: value for key, value in changes["counts"].items() if value} == counts
    assert unmatched(changes) == left_over


def test_warmup_does_not_shift_measured_offers(tmp_path, monkeypatch):
    settings = multi_user("arrivals", warmup_seconds=.2, arrivals={"requests_per_second": 5})
    baseline = run_virtual(monkeypatch, saved_run(tmp_path / "baseline", settings, first_token_delay=.032))
    current = run_virtual(monkeypatch, saved_run(tmp_path / "current", settings, mode="wrong", fault_contains=LABEL))
    warmups = [sum(row.workload.get("phase") == "warmup" for row in report.requests) for report in (baseline, current)]
    assert warmups[0] != warmups[1]
    changes = changes_between(current, baseline)
    assert attempts(changes) == (10, 0, 0, 0) and unmatched(changes) == (0, 0)


@pytest.mark.parametrize("scenario, before, after", [
    ("repeated_requests", {"role": "legal"}, {"role": "finance"}),
    ("repeated_requests", {"matched_work_sequence": 7}, {"matched_work_sequence": 7}),
    ("repeated_requests", {}, {"matched_work_sequence": "foo"}),
    ("cancellation", {}, {"cancellation_role": "nurse"}),
])
def test_custom_fixture_metadata_is_not_a_traffic_role(tmp_path, monkeypatch, scenario, before, after):
    def settings(name, metadata):
        fixtures = tmp_path / f"{name}.json"
        fixtures.write_text(json.dumps([{
            "fixture_id": "basic", "messages": [{"role": "user", "content": "Return 42"}],
            "scorer": "exact", "expected": "42", "workload": metadata,
        }]))
        return multi_user(scenario, duration_seconds=.1) | {"custom_fixtures": str(fixtures)}

    baseline, current = saved_pair(tmp_path, monkeypatch, fault_contains="Return 42",
                                   baseline=settings("before", before), current=settings("after", after))
    changes = changes_between(current, baseline)
    old, new = ({(row.workload["user_id"], row.workload["request_sequence"]): row.id
                 for row in report.requests if row.fixture_id == "basic" and not row.intentional}
                for report in (baseline, current))
    assert old and linked(changes) == {(old[place], new[place]) for place in old}
    assert unmatched(changes) == (0, 0)


@pytest.mark.parametrize("metadata", ["selected", "followup"])
def test_a_custom_fixture_cannot_claim_a_cancellation_role(tmp_path, monkeypatch, metadata):
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps([{
        "fixture_id": "basic", "messages": [{"role": "user", "content": "Return 42"}],
        "scorer": "exact", "expected": "42", "workload": {"cancellation_role": metadata},
    }]))
    reports = [run_virtual(monkeypatch, saved_run(tmp_path / user, multi_user(
        "cancellation", duration_seconds=.1, cancellation={"user_id": user}) | {"custom_fixtures": str(fixtures)}))
        for user in ("user-01", "user-02")]
    for user, report in zip(("user-01", "user-02"), reports, strict=True):
        rows = [row for row in report.requests if row.fixture_id == "basic"]
        assert {row.workload["user_id"] for row in rows} == {"user-01", "user-02"}
        assert all(("cancellation_role" in row.workload) is (row.workload["user_id"] == user) for row in rows)
    changes = changes_between(*reversed(reports))
    assert changes["attempts"]["paired"] == 0 and all(unmatched(changes))


def test_overlapping_targets_pair_within_their_own_windows(tmp_path, monkeypatch):
    settings = multi_user("repeated_requests", levels=[1, 2], duration_seconds=.3) | {"overlap_models": True}
    models = {"local-a": "model-a", "local-b": "model-b"}
    baseline, current = saved_target_pair(
        tmp_path, monkeypatch, fault_contains=LABEL, settings=settings, models=models)
    entries = compare_baseline(current, baseline).baseline["targets"]
    assert {entry["target"] for entry in entries} == models.keys()
    for entry in entries:
        before, after = ({(row.scenario, row.workload["user_id"], row.workload["request_sequence"]): row.id
                          for row in report.requests if row.target == entry["target"]
                          and row.workload.get("phase") == "measurement"} for report in (baseline, current))
        assert linked(entry["answer_changes"]) == {(before[place], after[place]) for place in before.keys() & after.keys()}


def test_sustained_repeats_are_representative_pairs(tmp_path, monkeypatch):
    def settings(concurrency):
        return {"checks": ["recovery"], "concurrency": concurrency, "sustained_seconds": .75}

    baseline, current = saved_pair(tmp_path, monkeypatch, fault_contains="L8N2",
                                   baseline=settings(1), current=settings(2))
    rows = [[row for row in report.requests if row.scenario == "sustained"] for report in (baseline, current)]
    assert list(map(len, rows)) == [6, 12]
    changes = changes_between(current, baseline)
    assert questions(changes)[0] == 1
    assert attempts(changes) == (3, 0, 7, 0)
    assert unmatched(changes) == (0, 6)
    assert all(attempt["representative"] for attempt in changed_attempts(changes))


@pytest.mark.parametrize("selected, scenario, marker, wrong", [
    ("correctness", "correctness_c", "T8R2", "wrong"),
    ("json", "json_c", "JSON object", '{"label":"wrong","count":3,"ready":true}'),
    ("first_output", "warm", "Copy exactly, with no extra text:", "wrong"),
])
def test_a_miss_that_moves_between_repeats_is_mixed(tmp_path, monkeypatch, selected, scenario, marker, wrong):
    async def run(label, miss, concurrency):
        class Endpoint(SimEndpoint):
            seen = count()

            def _answer(self, prompt):
                return wrong if marker in prompt and next(self.seen) == miss else super()._answer(prompt)

        # Generation reuses First answer's requests and must not shift their positions.
        checks = [selected, "generation"] if scenario == "warm" else [selected]
        return await saved_run(tmp_path / label, {"checks": checks, "samples": 6, "concurrency": concurrency}, Endpoint)

    baseline, moved, loaded, same = (run_virtual(monkeypatch, run(*row)) for row in (
        ("baseline", 0, 1), ("moved", 1, 1), ("loaded", 1, 4), ("same", 0, 4)))

    def miss(report):
        row, = [row for row in report.requests if row.scenario.startswith(scenario) and row.score is False]
        return row

    assert (miss(baseline).answer_occurrence, miss(moved).answer_occurrence) == (0, 1)
    for current in (moved, loaded):
        current.requests.reverse()
        changes = changes_between(current, baseline)
        assert attempts(changes) == (1, 1, 4, 0) and unmatched(changes) == (0, 0)
        lost, = changed_attempts(changes, LOST)
        assert lost["current_id"] == miss(current).id
        if selected != "first_output":
            assert lost["label"] == f"Concurrency {1 if current is moved else 4} · Attempt 2"
        assert {attempt["baseline_id"] for attempt in changed_attempts(changes, GAINED)} == {miss(baseline).id}
    question, = changes_between(moved, baseline)["changes"]["mixed"]
    assert question["fixture_id"] == miss(baseline).fixture_id
    assert attempts(changes_between(same, baseline)) == (0, 0, 6, 0)


@pytest.mark.parametrize("checks, measured", [
    (["generation"], set()),
    (["generation", "access"], {"initial"}),
    (["first_output"], {"warm"}),
    (["first_output", "access"], {"initial", "warm"}),
])
def test_setup_answers_count_only_when_a_check_measured_them(tmp_path, monkeypatch, checks, measured):
    baseline, current = saved_pair(tmp_path, monkeypatch, fault_contains="K7P4",
                                   baseline={"checks": checks, "samples": 5})
    target, = compare_baseline(current, baseline).baseline["targets"]
    lost = changed_attempts(target["answer_changes"]) if measured else []
    assert ("answer_changes" in target) is bool(measured)
    assert {attempt["current_id"] for attempt in lost} == {
        row.id for row in current.requests if row.scenario in measured}
    assert {(attempt["scenario"], attempt["check"]) for attempt in lost} == {
        (scenario, "access" if scenario == "initial" else "first_output") for scenario in measured}


def test_custom_and_builtin_questions_with_one_id_stay_apart(tmp_path, monkeypatch):
    fixture_id = "correctness.extraction.v2"
    fixtures = tmp_path / "custom.json"
    fixtures.write_text(json.dumps([{
        "fixture_id": fixture_id, "messages": [{"role": "user", "content": "Return 42"}],
        "scorer": "exact", "expected": "42", "condition_id": "authored-condition",
    }]))
    baseline, current = saved_pair(tmp_path, monkeypatch, fault_contains="Return 42", baseline={
        "checks": ["correctness"], "samples": 4, "concurrency": 1, "custom_fixtures": str(fixtures)})
    changes = changes_between(current, baseline)
    assert questions(changes) == (1, 0, 0, 3, 0)
    assert changes["changes"][LOST][0]["fixture_id"] == fixture_id


@pytest.mark.parametrize("extra", ["correctness", "sessions", "multi_user", "prefill"])
def test_custom_metadata_and_shared_checks_do_not_move_a_correctness_answer(tmp_path, monkeypatch, extra):
    tags = {"plain": {}, "live-tag": {"mode": "live"}, "session-tag": {"session_id": "ticket-1"},
            "selection-tag": {"selection": "conversation"}}

    def settings(label, concurrency, rate):
        fixtures = tmp_path / f"{label}.json"
        fixtures.write_text(json.dumps([
            {"fixture_id": name, "messages": [{"role": "user", "content": "Return 42"}], "scorer": "exact",
             "expected": "42", "check_ids": list({"correctness", extra}), "workload": workload}
            for name, workload in {**tags, "traffic-tags": {"concurrency": concurrency, "rate_rps": rate}}.items()
        ]))
        return {"checks": list({"correctness", extra}), "custom_fixtures": str(fixtures), "concurrency": 1, "samples": 8,
                "sessions": {"modes": ["fixed"], "sessions": 1, "concurrency": 1, "delay_seconds": 0},
                "multi_user": {"levels": [1], "duration_seconds": .2, "warmup_seconds": 0}}

    baseline, current = saved_pair(tmp_path, monkeypatch, fault_contains="Return 42",
                                   baseline=settings("before", 12, 4), current=settings("after", 24, 8))
    before, after = ({row.fixture_id: row.id for row in report.requests if row.scenario == "correctness_c1"
                      and row.workload.get("request_source") == "custom_fixtures"} for report in (baseline, current))
    assert before.keys() == {*tags, "traffic-tags"}
    lost = [attempt for attempt in changed_attempts(changes_between(current, baseline))
            if attempt["scenario"] == "correctness_c1"]
    assert {(attempt["baseline_id"], attempt["current_id"]) for attempt in lost} == {
        (before[name], after[name]) for name in before}
    assert {attempt["check"] for attempt in lost} == {"correctness"}


def test_consistency_pairs_measured_rounds_and_ignores_priming(tmp_path, monkeypatch):
    prompt, _ = consistency_text("short", 0, 2048)

    async def run(side, priming, measured, wrong_calls, **levels):
        class Endpoint(SimEndpoint):
            seen = count(1)

            def _answer(self, text):
                return "Wrong" if text == prompt and next(self.seen) in wrong_calls else super()._answer(text)

        return await saved_run(tmp_path / side, {
            "checks": ["consistency"], "concurrency": 2, "consistency": {
                "repetitions": measured, "shapes": ["short"], **levels,
                "logprobs": {"response_mode": "complete", "top_logprobs": 2, "priming_rounds": priming},
            }}, Endpoint, mode="logprob_stable")

    baseline = run_virtual(monkeypatch, run("baseline", 1, 3, {1, 5}))
    current = run_virtual(monkeypatch, run("current", 0, 4, {5}, levels=[1, 2]))
    changes = changes_between(current, baseline)
    assert attempts(changes) == (1, 1, 10, 0) and unmatched(changes) == (0, 4)
    for change, measured_round in ((GAINED, 1), (LOST, 2)):
        assert linked(changes, change) == {tuple(
            row.id for report in (baseline, current) for row in report.requests
            if row.workload.get("phase") == "measured"
            and (row.workload["round"], row.workload["level"], row.workload["corpus_index"]) == (measured_round, 1, 0)
        )}


def pack_run(monkeypatch, directory, names, wrong=(), concurrency=8):
    """Ask each question to return its own name. ``wrong`` holds (name, occurrence) pairs to fail."""
    class Endpoint(SimEndpoint):
        seen = {name: count() for name in names}

        def _answer(self, prompt):
            name = prompt.removeprefix("Return ")
            if name not in self.seen:
                return super()._answer(prompt)
            return "wrong" if (name, next(self.seen[name])) in wrong else name

    return run_virtual(monkeypatch, saved_run(directory, {
        "checks": ["correctness"], "concurrency": concurrency, "default_concurrency": concurrency,
        "request_source": "request_pack", "request_pack": {"version": 1, "cases": [
            case(name, messages=[{"role": "user", "content": f"Return {name}"}], expected=name) for name in names]},
    }, Endpoint))


def test_three_broken_pack_questions_count_as_three(tmp_path, monkeypatch):
    names = "ABCD"
    baseline = pack_run(monkeypatch, tmp_path / "baseline", names, concurrency=4)
    current = pack_run(monkeypatch, tmp_path / "current", names, {(name, i) for name in "ABC" for i in range(2)}, 4)
    changes = changes_between(current, baseline)
    assert questions(changes) == (3, 0, 0, 1, 0)
    assert attempts(changes) == (6, 0, 2, 0)
    assert all(question["baseline"] == {"correct": 2, "total": 2} and question["current"] == {"correct": 0, "total": 2}
               for question in changes["changes"][LOST])


def test_extra_scheduled_cycles_keep_the_chance_line(tmp_path, monkeypatch):
    names = "ABCDEF"
    baseline = pack_run(monkeypatch, tmp_path / "baseline", names, concurrency=6)
    current = pack_run(monkeypatch, tmp_path / "current", names, {(name, i) for name in names for i in range(3)}, 12)
    changes = changes_between(current, baseline)
    assert questions(changes) == (6, 0, 0, 0, 0) and reasons(changes) == {"only_in_one_run": (0, 6)}
    assert describe_answer_changes(changes)["chance_text"].startswith("More questions were lost than random variation")


def test_a_failure_only_under_load_shows_a_partial_fraction(tmp_path, monkeypatch):
    baseline = pack_run(monkeypatch, tmp_path / "baseline", "AB", concurrency=2)
    current = pack_run(monkeypatch, tmp_path / "current", "AB", {("A", 1)}, 2)
    question, = changes_between(current, baseline)["changes"][LOST]
    assert question["baseline"] == {"correct": 2, "total": 2} and question["current"] == {"correct": 1, "total": 2}
    attempt, = question["attempts"]
    assert attempt["label"] == "Concurrent requests · Concurrency 2 · Attempt 1"


def test_pack_attempts_keep_their_cycle_when_questions_are_added(tmp_path, monkeypatch):
    baseline = pack_run(monkeypatch, tmp_path / "BC", "BC")
    loaded = [{row.workload["request_index"]: row for row in baseline.requests if row.scenario == "pack_loaded"}]
    for names, index, paired, left_over in (("ABC", 7, 7, (3, 4)), ("BCD", 6, 8, (2, 3))):
        # B's quiet request is its first, so its fourth is loaded cycle 2.
        current = pack_run(monkeypatch, tmp_path / names, names, {("B", 3)})
        after = {row.workload["request_index"]: row for row in current.requests if row.scenario == "pack_loaded"}
        changes = changes_between(current, baseline)
        assert linked(changes) == {(loaded[0][4].id, after[index].id)}
        assert changes["attempts"]["paired"] == paired and unmatched(changes) == left_over


def test_a_load_pack_counts_its_quiet_and_scheduled_answers_once(monkeypatch):
    _, baseline, _, _ = run_choice_pack(monkeypatch)
    _, current, _, _ = run_choice_pack(monkeypatch, reply="A, because B is wrong.")
    changes = changes_between(current, baseline)
    assert questions(changes) == (1, 0, 0, 0, 0) and attempts(changes) == (4, 0, 0, 0)
    scheduled = sorted((row for row in current.requests if row.load_point), key=lambda row: row.scheduled_offset_ms)
    labels = {attempt["current_id"]: attempt["label"] for attempt in changed_attempts(changes)}
    assert all(f"Attempt {number}" in labels.pop(row.id) for number, row in enumerate(scheduled, start=1))
    quiet, = [attempt for attempt in changed_attempts(changes) if attempt["current_id"] in labels]
    assert (quiet["scenario"], quiet["check"]) == ("pack_control", "correctness")


@pytest.mark.parametrize("mode, paired", [("healthy", 4), ("variable_correct", 2)])
def test_live_sessions_pair_followups_only_with_the_same_history(tmp_path, monkeypatch, mode, paired):
    settings = {"checks": ["sessions"], "sessions": {"modes": ["live"], "sessions": 2, "concurrency": 1, "delay_seconds": 0}}
    baseline = run_virtual(monkeypatch, saved_run(tmp_path / "baseline", settings))
    current = run_virtual(monkeypatch, saved_run(tmp_path / "current", settings, mode=mode))
    changes = changes_between(current, baseline)
    assert attempts(changes) == (0, 0, paired, 0)
    assert unmatched(changes) == (4 - paired, 4 - paired)


def test_live_multi_user_turns_pair_after_retention_removes_their_replies(tmp_path, monkeypatch):
    baseline, current = (run_virtual(monkeypatch, saved_run(tmp_path / side, conversations("live")))
                         for side in ("baseline", "current"))
    followups = [row for row in current.requests if row.workload.get("turn_id") == 1]
    assert followups and all(row.evaluation.messages[1]["content"] == "" for row in followups)
    changes = changes_between(current, baseline)
    assert attempts(changes)[2] == changes["scorable"]["current"] and not reasons(changes)


@pytest.mark.parametrize("condition", ["equal", "rate", "concurrency", "lifecycle-window", "long-cohort"])
def test_scale_down_followups_pair_by_phase_and_scheduled_slot(tmp_path, monkeypatch, condition):
    monkeypatch.setattr("tests.test_scale_down_e2e.time", seam_time())

    class FollowupRouter(SimReplicaRouter):
        baseline_sent = False
        wrong = False

        async def _completion(self, payload, to_client):
            if payload["messages"][-1]["content"] != "SHORT" or not self.baseline_sent:
                self.baseline_sent |= payload["messages"][-1]["content"] == "SHORT"
                return await super()._completion(payload, to_client)
            wrong = self.wrong

            class Followup:
                async def write(self, data):
                    if b'"content": "OK"' in data:
                        if condition == "concurrency":
                            await asyncio.sleep(.015)
                        if wrong:
                            data = data.replace(b'"content": "OK"', b'"content": "WRONG"')
                    await to_client.write(data)

            return await super()._completion(payload, Followup())

    async def run(side):
        baseline = side == "baseline"
        options = {"requests_per_second": 100, "concurrency": 3, "post_seconds": .03,
                   "long_cohort_size": 1, "min_overlap_samples": 1}
        release_delay = .03
        if condition == "rate" and baseline:
            options["requests_per_second"] = 50
        if condition == "concurrency" and baseline:
            options["concurrency"] = 2
        if condition == "long-cohort" and not baseline:
            options |= {"concurrency": 4, "long_cohort_size": 2, "min_overlap_samples": 2}
        if condition == "lifecycle-window":
            release_delay, options["post_seconds"] = (.23, .01) if baseline else (.03, .1)
        directory = tmp_path / side
        directory.mkdir()
        with FollowupRouter(release_delay=release_delay) as router:
            router.wrong = not baseline
            settings = scale_down_config(router, directory, retention="none", scale_down=options)
            report, _, marker = await exercise_scale_down(router, settings)
        assert marker["accepted"]
        return reloaded(report, directory)

    baseline, current = (run_virtual(monkeypatch, run(side)) for side in ("baseline", "current"))
    positions, followups = [], []
    for report in (baseline, current):
        records = {row.id: row for row in report.requests if row.scenario == "scale_down_followup"}
        windows = check(report, "scale_down").metrics["results"]["capacity"]["metrics"]["windows"]
        positions.append({(phase, records[identifier].answer_occurrence, records[identifier].scheduled_offset_ms): identifier
                          for phase in ("drain", "post_removal") for identifier in windows[phase]["request_ids"]})
        followups.append(len(records))
    before, after = positions
    changes = changes_between(current, baseline)
    expected = {(before[place], after[place]) for place in before.keys() & after.keys()}
    assert linked(changes) == expected
    assert bool(expected) == (condition != "rate")  # Another rate moves every offer in both windows.
    assert attempts(changes) == (len(expected), 0, 2, 0)
    assert unmatched(changes) == (followups[0] - len(expected),
                                  followups[1] - len(expected) + (condition == "long-cohort"))
    # Follow-ups sent before the drain or between windows prove neither phase.
    assert reasons(changes)["unidentified"] == tuple(
        total - len(window) for total, window in zip(followups, positions, strict=True))
