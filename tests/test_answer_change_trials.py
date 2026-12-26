"""Answer changes match measured requests to verified workload positions."""

import json

import pytest

from giraffe.cli_parser import load_report
from giraffe.reporting import compare_baseline, write_report
from giraffe.runner import run_suite
from giraffe.workloads import consistency_text
from tests.sim_endpoint import SimEndpoint
from tests.test_answer_change_conditions import saved_pair
from tests.test_multi_user_scenarios import PROFILE
from tests.test_request_pack import case
from tests.test_workloads import check, config
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")
LABEL = "The box label is K7P4."


def _changes(current, baseline):
    target, = compare_baseline(current, baseline).baseline["targets"]
    return target["answer_changes"]


def _multi_user(scenario, **updates):
    return {
        "checks": ["multi_user"], "concurrency": 2,
        "multi_user": {
            "scenarios": [scenario], "levels": [2], "duration_seconds": 1,
            "profile": PROFILE, "shapes": ["short_short"],
            "think_time_seconds": {"values": [0]},
            **updates,
        },
    }


async def _saved_run(tmp_path, side, settings, endpoint=SimEndpoint, **endpoint_options):
    timing = {"first_token_delay": .012, "chunk_delay": .008, **endpoint_options}
    with endpoint(**timing) as server:
        run = await run_suite(config(server, **{"retention": "none", "max_memory_mb": 0, **settings}))
    return load_report(write_report(run, tmp_path / side))


def _position_map(report, field, **workload):
    return {
        row.workload[field]: row
        for row in report.requests
        if field in row.workload and all(row.workload.get(key) == value for key, value in workload.items())
    }


@pytest.mark.parametrize(("check_id", "scenario", "marker"), [
    ("correctness", "correctness_c1", "T8R2"),
    ("json", "json_c1", "J6Q2"),
    ("first_output", "warm", "Copy exactly, with no extra text:"),
])
def test_six_answer_attempts_locate_moved_and_stationary_misses(
    tmp_path, monkeypatch, check_id, scenario, marker,
):
    warm = scenario == "warm"
    settings = {
        "checks": [check_id, "generation"] if warm else [check_id],
        "samples": 6, "concurrency": 1,
    }

    async def run(side, miss, **updates):
        class Endpoint(SimEndpoint):
            seen = 0

            def _answer(self, prompt):
                if marker in prompt:
                    self.seen += 1
                    if self.seen == miss:
                        return "wrong"
                return super()._answer(prompt)

        return await _saved_run(tmp_path, side, settings | updates, Endpoint)

    baseline, current, stationary, clean = [
        run_virtual(monkeypatch, run(side, miss))
        for side, miss in (("baseline", 1), ("current", 2), ("stationary", 1), ("clean", None))
    ]

    def selected(report):
        rows = [row for row in report.requests if row.scenario == scenario]
        assert len(rows) == 6
        if warm:
            generation = [row for row in report.requests if row.scenario == "generation"]
            assert len(generation) == 6
            assert all(row.score is None and row.answer_occurrence is None for row in generation)
        return {(row.fixture_id, row.answer_occurrence): row for row in rows}

    before, after = selected(baseline), selected(current)
    assert len(before) == len(after) == 6
    assert before.keys() == after.keys()
    old_miss, = (position for position, row in before.items() if row.score is False)
    new_miss, = (position for position, row in after.items() if row.score is False)
    assert old_miss == (new_miss[0], 0)
    assert new_miss == (old_miss[0], 1)

    current.requests.reverse()
    moved = _changes(current, baseline)
    assert moved["counts"] == {
        "correct_to_incorrect": 1, "incorrect_to_correct": 1, "unchanged_correct": 4,
        "unchanged_incorrect": 0, "unscored": 0,
    }
    for direction, position in (("correct_to_incorrect", new_miss), ("incorrect_to_correct", old_miss)):
        pair, = moved["changes"][direction]
        assert (pair["baseline_id"], pair["current_id"]) == (before[position].id, after[position].id)

    same = _changes(stationary, baseline)
    loss = _changes(current, clean)
    assert same["counts"] == dict(moved["counts"], correct_to_incorrect=0, incorrect_to_correct=0,
                                  unchanged_correct=5, unchanged_incorrect=1)
    assert loss["counts"] == dict(moved["counts"], incorrect_to_correct=0, unchanged_correct=5)
    for comparison in (moved, same, loss):
        assert comparison["unmatched"]["baseline"] == comparison["unmatched"]["current"] == 0

    if warm:
        after[new_miss].answer_occurrence = None
        damaged = _changes(current, baseline)
        assert damaged["counts"] == dict(moved["counts"], correct_to_incorrect=0)
        assert damaged["changes"]["incorrect_to_correct"] == moved["changes"]["incorrect_to_correct"]
        assert damaged["unmatched"]["baseline"] == damaged["unmatched"]["current"] == 1

    if check_id == "correctness":
        fixture = tmp_path / "extra.json"
        fixture.write_text(json.dumps([{
            "fixture_id": "extra", "messages": [{"role": "user", "content": "Return 42"}],
            "scorer": "exact", "expected": "42",
        }]))
        extended = run_virtual(monkeypatch, run(
            "extended", 2, checks=[check_id, "json"], samples=8, custom_fixtures=str(fixture),
        ))
        assert sum(row.scenario == "json_c1" for row in extended.requests) == 8
        extended_result = _changes(extended, baseline)
        assert extended_result["counts"] == moved["counts"]
        assert (extended_result["unmatched"]["baseline"], extended_result["unmatched"]["current"]) == (0, 10)
        pair, = extended_result["changes"]["correct_to_incorrect"]
        row = next(row for row in extended.requests if row.id == pair["current_id"])
        assert (row.fixture_id, row.answer_occurrence) == new_miss


def test_missing_initial_cycle_withholds_initial_only(tmp_path, monkeypatch):
    settings = {"checks": ["access", "first_output"], "samples": 2}
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="Copy exactly, with no extra text:",
        baseline=settings, current=settings,
    )
    initial, = [row for row in current.requests if row.scenario == "initial"]
    assert initial.answer_occurrence == 0 and initial.score is True
    before = _changes(current, baseline)
    assert before["counts"]["unchanged_correct"] == 2
    assert before["unmatched"]["baseline"] == before["unmatched"]["current"] == 0

    initial.answer_occurrence = None
    damaged = _changes(current, baseline)
    assert damaged["counts"] == dict(before["counts"], unchanged_correct=1)
    assert damaged["changes"] == before["changes"]
    assert damaged["unmatched"]["baseline"] == damaged["unmatched"]["current"] == 1


@pytest.mark.parametrize(("scenario", "rate", "count"), [
    ("arrivals", 1.0, 2),
    ("recovery", 2.0, 12),
    ("recovery", 3.0, 4),
], ids=["arrivals-explicit-default", "recovery-explicit-default", "recovery-faster-sustained"])
def test_multi_user_scheduled_slots_preserve_phase_and_work_identity(tmp_path, monkeypatch, scenario, rate, count):
    settings = _multi_user(scenario, warmup_seconds=0)
    if scenario == "recovery":
        settings["multi_user"]["recovery"] = {
            "sustained_seconds": 2, "lighter_seconds": 2, "control_seconds": 2,
        }
        explicit = {"recovery": settings["multi_user"]["recovery"] | {"sustained_requests_per_second": rate}}
    else:
        explicit = {"arrivals": {"requests_per_second": rate}}
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains=LABEL, baseline=settings,
        current=settings | {"multi_user": settings["multi_user"] | explicit},
    )
    positions = []
    for report, score in ((baseline, True), (current, False)):
        records = {row.id: row for row in report.requests}
        indexed = {}
        for window in report.observations["targets"]["local"]["multi_user"]["windows"]:
            for offer in window["offers"]:
                row = records[offer["request_id"]]
                assert row.score is score
                key = (window["id"], offer["index"], offer["offset_seconds"],
                       offer["user_id"], offer["work_sequence"], offer["matched_work_sequence"])
                assert key not in indexed
                indexed[key] = row.id
        positions.append(indexed)

    comparison = compare_baseline(current, baseline)
    assert check(comparison, "multi_user") == check(current, "multi_user")
    target, = comparison.baseline["targets"]
    if scenario == "recovery" and rate == 3:
        assert target["comparability"] == "not_comparable"
    result = target["answer_changes"]
    before, after = positions
    flips = result["changes"]["correct_to_incorrect"]
    assert len(flips) == result["counts"]["correct_to_incorrect"] == count
    assert {(pair["baseline_id"], pair["current_id"]) for pair in flips} == {
        (before[position], after[position]) for position in before.keys() & after.keys()
    }
    assert (result["unmatched"]["baseline"], result["unmatched"]["current"]) == (
        len(before) - count, len(after) - count,
    )


def test_closed_loop_ignores_a_fixture_role(tmp_path, monkeypatch):
    fixture = tmp_path / "fixtures.json"
    fixture.write_text(json.dumps([{
        "fixture_id": "basic", "messages": [{"role": "user", "content": "Return 42"}],
        "scorer": "exact", "expected": "42", "workload": {"role": "legal"},
    }]))
    settings = _multi_user("repeated_requests", duration_seconds=.1, warmup_seconds=0)
    settings["custom_fixtures"] = str(fixture)
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="Return 42", baseline=settings, current=settings,
    )
    expected = {}
    for side, report, score in (("baseline", baseline, True), ("current", current, False)):
        measured = [row for row in report.requests if row.fixture_id == "basic"]
        assert len(measured) == 10
        assert all(row.workload["role"] == "legal" and row.score is score for row in measured)
        expected[side] = {row.id: (row.workload["user_id"], row.workload["request_sequence"]) for row in measured}
    result = _changes(current, baseline)
    flips = result["changes"]["correct_to_incorrect"]
    assert result["counts"]["correct_to_incorrect"] == len(flips) == 10
    assert all(expected["baseline"][pair["baseline_id"]] == expected["current"][pair["current_id"]]
               for pair in flips)
    assert result["unmatched"]["baseline"] == result["unmatched"]["current"] == 0


def test_multi_user_arrivals_pair_measured_offers_despite_different_warmup_counts(tmp_path, monkeypatch):
    async def runs():
        reports = []
        for side, mode, latency in (("baseline", "healthy", .032), ("current", "wrong", .012)):
            settings = _multi_user("arrivals", warmup_seconds=.2, arrivals={"requests_per_second": 5})
            reports.append(await _saved_run(
                tmp_path, side, settings, mode=mode, fault_contains=LABEL, first_token_delay=latency,
            ))
        return reports

    baseline, current = run_virtual(monkeypatch, runs())
    before, after = (
        {row.id: row for row in report.requests if "offer_index" in row.workload}
        for report in (baseline, current)
    )
    assert len(before) == len(after) == 10
    assert sum(r.workload.get("phase") == "warmup" for r in baseline.requests) != sum(
        r.workload.get("phase") == "warmup" for r in current.requests
    )
    assert all(row.score is True for row in before.values())
    assert all(row.score is False for row in after.values())

    result = _changes(current, baseline)
    flips = result["changes"]["correct_to_incorrect"]
    assert result["counts"]["correct_to_incorrect"] == len(flips) == 10
    assert result["unmatched"]["baseline"] == result["unmatched"]["current"] == 0
    for pair in flips:
        old, new = before[pair["baseline_id"]], after[pair["current_id"]]
        assert old.workload["offer_index"] == new.workload["offer_index"]


def test_closed_loop_multi_user_finds_the_moved_miss(tmp_path, monkeypatch):
    settings = _multi_user(
        "repeated_requests", levels=[1], duration_seconds=.12, warmup_seconds=0,
    ) | {"concurrency": 1}

    async def run(side, miss):
        class Endpoint(SimEndpoint):
            answer_index = 0

            def _answer(self, prompt):
                if LABEL in prompt:
                    self.answer_index += 1
                    if self.answer_index == miss:
                        return "wrong"
                return super()._answer(prompt)

        return await _saved_run(tmp_path, side, settings, Endpoint)

    baseline = run_virtual(monkeypatch, run("baseline", 2))
    current = run_virtual(monkeypatch, run("current", 3))
    before, after = (_position_map(report, "request_sequence", phase="measurement") for report in (baseline, current))
    assert list(before) == list(after) == list(range(1, 7))
    assert [sum(row.score is True for row in rows.values()) for rows in (before, after)] == [5, 5]

    result = _changes(current, baseline)
    assert result["counts"] == {
        "correct_to_incorrect": 1, "incorrect_to_correct": 1, "unchanged_correct": 4,
        "unchanged_incorrect": 0, "unscored": 0,
    }
    assert result["unmatched"]["baseline"] == result["unmatched"]["current"] == 0
    for direction, position in (("incorrect_to_correct", 2), ("correct_to_incorrect", 3)):
        pair, = result["changes"][direction]
        assert (pair["baseline_id"], pair["current_id"]) == (before[position].id, after[position].id)


@pytest.mark.parametrize(
    ("failing_turn", "ledger_fault"),
    [
        pytest.param(0, None, id="first-turn-failure"),
        pytest.param(1, None, id="last-turn-failure"),
        pytest.param(1, "missing-turn", id="missing-turn-membership"),
        pytest.param(1, "duplicate-conversation", id="duplicate-conversation-membership"),
    ],
)
def test_closed_loop_pairs_conversation_turns_after_failures(tmp_path, monkeypatch, failing_turn, ledger_fault):
    settings = _multi_user(
        "repeated_requests", levels=[1], duration_seconds=.15, warmup_seconds=0,
        conversations={"modes": ["fixed"], "delay_seconds": 0},
    ) | {"concurrency": 1}
    fault = "Remember the name" if failing_turn == 0 else "Repeat exactly"
    baseline = run_virtual(monkeypatch, _saved_run(tmp_path, "baseline", settings))
    current = run_virtual(monkeypatch, _saved_run(
        tmp_path, "current", settings, mode="wrong", fault_contains=fault,
    ))

    def failed_turn_candidates(report):
        return {
            record.workload["conversation_sequence"]: record
            for record in report.requests if record.workload.get("turn_id") == failing_turn
        }

    before, after = map(failed_turn_candidates, (baseline, current))
    assert set(before) == {1, 2, 3, 4}
    assert set(after) == (set(range(1, 9)) if failing_turn == 0 else set(before))
    assert all(record.score is True for record in before.values())
    assert all(record.score is False for record in after.values())
    if failing_turn == 0:
        assert (before[2].workload["request_sequence"], after[2].workload["request_sequence"]) == (3, 2)

    expected_pairs = {(before[number].id, after[number].id) for number in before}
    if ledger_fault:
        window, = current.observations["targets"]["local"]["multi_user"]["windows"]
        user, = window["users"]
        conversation = user["conversations"][1]
        assert conversation["turns"][1] == after[2].id
        if ledger_fault == "missing-turn":
            conversation["turns"].pop()
        else:
            user["conversations"].append(conversation.copy())
        expected_pairs.remove((before[2].id, after[2].id))

    unchanged = 4 if failing_turn else 0
    if ledger_fault == "duplicate-conversation":
        unchanged -= 1
    changes = _changes(current, baseline)
    assert changes["counts"] == {
        "correct_to_incorrect": len(expected_pairs), "incorrect_to_correct": 0,
        "unchanged_correct": unchanged, "unchanged_incorrect": 0, "unscored": 0,
    }
    assert {
        (pair["baseline_id"], pair["current_id"]) for pair in changes["changes"]["correct_to_incorrect"]
    } == expected_pairs
    if ledger_fault:
        unavailable = 2 if ledger_fault == "duplicate-conversation" else 1
        assert changes["unmatched"]["reasons"]["unidentified"]["current"] == unavailable


def test_logprob_common_positions_survive_an_extra_level(tmp_path, monkeypatch):
    async def run(side, levels):
        return await _saved_run(tmp_path, side, {
            "checks": ["consistency"], "concurrency": 3,
            "consistency": {
                "levels": levels, "repetitions": 3, "shapes": ["short"],
                "logprobs": {"response_mode": "complete", "top_logprobs": 2, "priming_rounds": 0},
            },
        }, mode="logprob_stable")

    baseline = run_virtual(monkeypatch, run("baseline", [1, 2]))
    current = run_virtual(monkeypatch, run("current", [1, 2, 3]))
    assert _changes(baseline, baseline)["counts"]["unchanged_correct"] == 12
    assert _changes(current, current)["counts"]["unchanged_correct"] == 27
    changes = _changes(current, baseline)
    assert changes["counts"]["unchanged_correct"] == 12
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (0, 15)


def test_logprob_priming_is_excluded_and_measured_rounds_are_kept(tmp_path, monkeypatch):
    prompt, _ = consistency_text("short", 0, 2048)

    async def run(side, priming, measured, wrong_calls, **levels):
        class Endpoint(SimEndpoint):
            answer_index = 0

            def _answer(self, text):
                if text == prompt:
                    self.answer_index += 1
                    if self.answer_index in wrong_calls:
                        return "Wrong"
                return super()._answer(text)

        return await _saved_run(tmp_path, side, {
            "checks": ["consistency"], "concurrency": 2,
            "consistency": {
                "repetitions": measured, "shapes": ["short"], **levels,
                "logprobs": {"response_mode": "complete", "top_logprobs": 2, "priming_rounds": priming},
            },
        }, Endpoint, mode="logprob_stable")

    baseline = run_virtual(monkeypatch, run("baseline", 1, 3, {1, 5}))
    current = run_virtual(monkeypatch, run("current", 0, 4, {5}, levels=[1, 2]))
    assert "levels" not in baseline.manifest["config"]["consistency"]
    priming_scores = [row.score for row in baseline.requests if row.workload.get("phase") == "priming"]
    assert len(priming_scores) == 4 and priming_scores.count(False) == 1
    assert current.manifest["config"]["consistency"]["levels"] == [1, 2]
    current.requests.reverse()
    result = _changes(current, baseline)
    assert result["counts"] == {
        "correct_to_incorrect": 1, "incorrect_to_correct": 1, "unchanged_correct": 10,
        "unchanged_incorrect": 0, "unscored": 0,
    }
    assert (result["unmatched"]["baseline"], result["unmatched"]["current"]) == (0, 4)
    for direction, repeat in (("incorrect_to_correct", 1), ("correct_to_incorrect", 2)):
        pair, = result["changes"][direction]
        for side, report in (("baseline", baseline), ("current", current)):
            rows = _position_map(report, "round", phase="measured", level=1, corpus_index=0)
            assert rows[repeat].id == pair[f"{side}_id"]


@pytest.mark.parametrize("rename_sibling", [False, True])
def test_pack_loaded_retains_opposite_changes_at_two_planned_positions(tmp_path, monkeypatch, rename_sibling):
    async def runs():
        reports = []
        for side, replies in (("baseline", ("A", "A", "B")), ("current", ("A", "B", "A"))):
            answers = iter(replies)

            class PackEndpoint(SimEndpoint):
                def _answer(self, prompt):
                    if prompt == "Return A":
                        return next(answers)
                    return "B" if prompt == "Return B" else super()._answer(prompt)

            sibling = "renamed" if side == "current" and rename_sibling else "sibling"
            reports.append(await _saved_run(tmp_path, side, {
                "checks": ["correctness"], "concurrency": 3, "request_source": "request_pack",
                "request_pack": {"version": 1, "cases": [
                    case(), case(sibling, messages=[{"role": "user", "content": "Return B"}], expected="B"),
                ]},
            }, PackEndpoint))
        return reports

    baseline, current = run_virtual(monkeypatch, runs())
    for report, grades in ((baseline, {0: True, 1: True, 2: False}), (current, {0: False, 1: True, 2: True})):
        assert {r.workload["request_index"]: r.score for r in report.requests if r.scenario == "pack_loaded"} == grades
        assert [row.score for row in report.requests if row.scenario == "pack_control"] == [True, True]

    current.requests.reverse()
    result = _changes(current, baseline)
    assert result["counts"] == {
        "correct_to_incorrect": 1, "incorrect_to_correct": 1, "unchanged_correct": 1 if rename_sibling else 3,
        "unchanged_incorrect": 0, "unscored": 0,
    }
    assert result["unmatched"]["baseline"] == result["unmatched"]["current"] == (2 if rename_sibling else 0)
    for direction, position in (("correct_to_incorrect", 0), ("incorrect_to_correct", 2)):
        pair, = result["changes"][direction]
        for side, report in (("baseline", baseline), ("current", current)):
            row = next(record for record in report.requests if record.id == pair[f"{side}_id"])
            assert row.workload["request_index"] == position


def test_pack_control_duplicate_precedes_expected_answer_split(tmp_path, monkeypatch):
    class PackEndpoint(SimEndpoint):
        def _answer(self, prompt):
            return "A" if prompt == "Return A" else super()._answer(prompt)

    async def run(side, expected):
        settings = {
            "checks": ["correctness"], "request_source": "request_pack",
            "request_pack": {"version": 1, "cases": [case(expected=expected)]},
        }
        return await _saved_run(tmp_path, side, settings, PackEndpoint)

    baseline, current, alternate = [
        run_virtual(monkeypatch, run(side, expected))
        for side, expected in (("baseline", "B"), ("current", "B"), ("alternate", "A"))
    ]
    original, = [row for row in current.requests if row.scenario == "pack_control"]
    duplicate, = [row for row in alternate.requests if row.scenario == "pack_control"]
    assert original.fixture_id == duplicate.fixture_id
    assert original.question_version != duplicate.question_version
    assert original.score is False and duplicate.score is True
    before = _changes(current, baseline)
    assert before["counts"]["unchanged_incorrect"] >= 1

    current.requests.append(duplicate)
    accounting = current.observations["request_counts"]
    accounting["targets"]["local"]["saved_observations"] += 1
    if "saved_observations" in accounting:
        accounting["saved_observations"] += 1
    damaged = _changes(current, baseline)
    assert damaged["counts"] == dict(before["counts"], unchanged_incorrect=before["counts"]["unchanged_incorrect"] - 1)
    assert damaged["unmatched"]["baseline"] == 1
    assert damaged["unmatched"]["current"] == 2


def test_pack_loaded_pairs_item_cycles_after_prepend_and_append(tmp_path, monkeypatch):
    async def run(names):
        class Endpoint(SimEndpoint):
            seen_b = 0

            def _answer(self, prompt):
                if not prompt.startswith("Return "):
                    return super()._answer(prompt)
                answer = prompt.removeprefix("Return ")
                if answer == "B":
                    self.seen_b += 1
                    if names != "BC" and self.seen_b == 4:
                        return "wrong"
                return answer if len(answer) == 1 and answer in names else super()._answer(prompt)

        return await _saved_run(tmp_path, names, {
            "checks": ["correctness"], "concurrency": 8, "default_concurrency": 8,
            "request_source": "request_pack", "request_pack": {"version": 1, "cases": [
                case(item, messages=[{"role": "user", "content": f"Return {item}"}], expected=item)
                for item in names
            ]},
        }, Endpoint)

    def positions(report, names):
        rows = {row.workload["request_index"]: row for row in report.requests if row.scenario == "pack_loaded"}
        assert set(rows) == set(range(8))
        for index, row in rows.items():
            assert row.fixture_id == f"pack:{names[index % len(names)]}"
        return rows

    baseline = run_virtual(monkeypatch, run("BC"))
    before = positions(baseline, "BC")
    assert all(row.score is True for row in before.values())
    for names, missed_index, other_index, paired, unmatched in (
        ("ABC", 7, 5, 7, (3, 4)), ("BCD", 6, 4, 8, (2, 3)),
    ):
        current = run_virtual(monkeypatch, run(names))
        after = positions(current, names)
        assert {index for index, row in after.items() if row.score is False} == {missed_index}
        result = _changes(current, baseline)
        pair, = result["changes"]["correct_to_incorrect"]
        assert (pair["baseline_id"], pair["current_id"]) == (before[4].id, after[missed_index].id)
        assert result["counts"]["unchanged_correct"] == paired - 1
        assert (result["unmatched"]["baseline"], result["unmatched"]["current"]) == unmatched

        del after[missed_index].workload["request_index"]
        result = _changes(current, baseline)
        assert result["counts"]["correct_to_incorrect"] == 0
        assert result["counts"]["unchanged_correct"] == paired - 1
        assert (result["unmatched"]["baseline"], result["unmatched"]["current"]) == tuple(n + 1 for n in unmatched)
        after[missed_index].workload["request_index"] = other_index
        duplicate = _changes(current, baseline)
        assert duplicate["counts"]["correct_to_incorrect"] == 0
        assert duplicate["counts"]["unchanged_correct"] == paired - 2
        assert (duplicate["unmatched"]["baseline"], duplicate["unmatched"]["current"]) == tuple(
            n + 2 for n in unmatched
        )

        damaged = after[missed_index]
        wrong_index = 5 if names == "ABC" else 7
        displaced = after[wrong_index]
        assert displaced.fixture_id != damaged.fixture_id
        del displaced.workload["request_index"]
        damaged.workload["request_index"] = wrong_index
        wrong_case = _changes(current, baseline)
        assert wrong_case["counts"]["correct_to_incorrect"] == 0
        assert wrong_case["counts"]["unchanged_correct"] == paired - 2

        displaced.workload["request_index"] = wrong_index
        damaged.workload["request_index"] = missed_index
        del damaged.workload["concurrency"]
        missing_level = _changes(current, baseline)
        assert missing_level["counts"]["correct_to_incorrect"] == 0
        assert missing_level["counts"]["unchanged_correct"] == paired - 1


def test_missing_user_id_withholds_only_the_damaged_ledger_position(tmp_path, monkeypatch):
    settings = _multi_user("repeated_requests", duration_seconds=.3)
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains=LABEL, baseline=settings, current=settings,
    )
    measured = [
        [row for row in report.requests if row.workload.get("phase") == "measurement"]
        for report in (baseline, current)
    ]
    assert [sum(row.workload["request_sequence"] == 1 for row in rows) for rows in measured] == [2, 2]
    assert len(measured[0]) == len(measured[1]) > 2
    before = _changes(current, baseline)["changes"]["correct_to_incorrect"]
    assert len(before) == len(measured[0])

    damaged = next(row for row in measured[1] if row.workload["request_sequence"] == 2)
    del damaged.workload["user_id"]
    changes = _changes(current, baseline)
    assert changes["counts"]["correct_to_incorrect"] == len(before) - 1
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == 1
    assert changes["unmatched"]["reasons"]["unidentified"]["current"] == 1
    assert changes["changes"]["correct_to_incorrect"] == [pair for pair in before if pair["current_id"] != damaged.id]


def test_correctness_and_prefill_shared_fixture_is_counted_once(tmp_path, monkeypatch):
    fixture = tmp_path / "fixtures.json"
    fixture.write_text(json.dumps([{
        "fixture_id": "shared", "messages": [{"role": "user", "content": "Return 42"}],
        "scorer": "exact", "expected": "42", "check_ids": ["correctness", "prefill"],
    }]))
    settings = {"checks": ["correctness", "prefill"], "custom_fixtures": str(fixture), "concurrency": 1}
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="Return 42", baseline=settings, current=settings,
    )
    rows = []
    for report, score in ((baseline, True), (current, False)):
        row, = [record for record in report.requests if record.fixture_id == "shared"]
        assert set(row.check_ids) == {"correctness", "prefill"}
        assert row.score is score
        assert row.id in check(report, "correctness").evidence_ids
        rows.append(row)

    result = _changes(current, baseline)
    pair, = result["changes"]["correct_to_incorrect"]
    assert result["counts"]["correct_to_incorrect"] == 1
    assert (pair["baseline_id"], pair["current_id"]) == (rows[0].id, rows[1].id)
    assert pair["check"] == "correctness"


@pytest.mark.parametrize(
    ("mode", "matched"), [("healthy", 4), ("variable_correct", 2)],
)
def test_live_sessions_require_equal_complete_history(tmp_path, monkeypatch, mode, matched):
    settings = {
        "checks": ["sessions"], "retention": "all",
        "sessions": {"modes": ["live"], "sessions": 2, "concurrency": 1, "delay_seconds": 0},
    }
    baseline = run_virtual(monkeypatch, _saved_run(tmp_path, "baseline", settings))
    current = run_virtual(monkeypatch, _saved_run(tmp_path, "current", settings, mode=mode))
    for report in (baseline, current):
        assert check(report, "sessions").status == "inconclusive"
        scores = [row.score for row in report.requests if "sessions" in row.check_ids]
        assert scores == [True] * 4

    histories = [
        [row.evaluation.messages[1]["content"] for row in report.requests if row.scenario == "session_live_turn1"]
        for report in (baseline, current)
    ]
    if mode == "variable_correct":
        assert all(old != new for old, new in zip(*histories, strict=True))
    else:
        assert histories[0] == histories[1]

    comparison = compare_baseline(current, baseline)
    assert check(comparison, "sessions") == check(current, "sessions")
    assert [(row.id, row.score) for row in comparison.requests] == [(row.id, row.score) for row in current.requests]
    result = comparison.baseline["targets"][0]["answer_changes"]
    assert result["counts"]["unchanged_correct"] == matched
    assert result["unmatched"]["baseline"] == result["unmatched"]["current"] == 4 - matched


def test_multi_user_live_history_withheld_when_retention_scrubs_it(tmp_path, monkeypatch):
    settings = _multi_user(
        "repeated_requests", levels=[1], duration_seconds=.08, warmup_seconds=0,
        conversations={"modes": ["live"], "delay_seconds": 0},
    ) | {"concurrency": 1, "retention": "all"}
    baseline = run_virtual(monkeypatch, _saved_run(tmp_path, "baseline", settings))
    with SimEndpoint(first_token_delay=.012, chunk_delay=.008) as endpoint:
        fresh = run_virtual(monkeypatch, run_suite(config(
            endpoint, max_memory_mb=0, **(settings | {"retention": "none"}),
        )))
    saved = load_report(write_report(fresh, tmp_path / "current"))

    def prior_replies(report):
        return [row.evaluation.messages[1]["content"] for row in report.requests if row.workload.get("turn_id") == 1]

    live_replies = prior_replies(fresh)
    assert len(live_replies) == 2 and all(live_replies)
    assert live_replies == prior_replies(baseline)
    assert prior_replies(saved) == ["", ""]
    assert _changes(baseline, baseline)["counts"]["unchanged_correct"] == 4
    for report in (fresh, saved):
        result = _changes(report, baseline)
        assert result["counts"]["unchanged_correct"] == 2
        assert result["unmatched"]["baseline"] == result["unmatched"]["current"] == 2
