"""Per-question correctness changes across baseline and current runs."""

import json
from itertools import count
from types import SimpleNamespace

import pytest

from giraffe.answer_changes import answer_change_context, answer_changes
from giraffe.cli import main
from giraffe.cli_parser import load_report
from giraffe.fixtures import score_response
from giraffe.load_test import build_spec, test_points as load_points
from giraffe.judging import aggregate_votes
from giraffe.models import JUDGE_PROMPT_VERSION, JUDGE_VOTING_RULE, JudgeVote, JudgingConfig, RequestRecord, RequestSpec, RunConfig
from giraffe.reporting import compare_baseline, comparison_summary, write_report
from giraffe.request_pack import pack_identity, pack_specs
from giraffe.workloads import prefix_requests
from tests.test_reporting import make_report
from tests.test_request_pack import run_choice_pack
from tests.test_request_prefill_comparison import replay_pair
from tests.virtual_clock import run_virtual


def recorded(run_id, index, spec, output, *, target="local"):
    response = RequestRecord(
        id=f"{run_id}-{index}", target=target, fixture_id=spec.fixture_id, scenario=spec.scenario,
        condition_id=spec.condition_id, check_ids=spec.check_ids, started_at="2026-10-04T10:00:00Z",
        status="completed", http_status=200, valid=True, finish_reason="stop", stream_terminated=True,
        output=output, output_chars=len(output), elapsed_ms=100, first_output_ms=50,
        workload=spec.workload, load_point=spec.load_point, requested_input_tokens=spec.requested_input_tokens,
        requested_output_tokens=spec.requested_output_tokens, requested_max_tokens=spec.max_tokens or 128,
    )
    return score_response(spec, response)


def question_spec(question="Private question", expected="Private expected", **options):
    return RequestSpec(
        fixture_id=options.pop("fixture_id", "arithmetic-v1"), scenario=options.pop("scenario", "warm"),
        check_ids=options.pop("check_ids", ["correctness"]), messages=[{"role": "user", "content": question}],
        scorer=options.pop("scorer", "exact"), expected=expected, **options,
    )


def answer(run_id, index, correct, **options):
    spec = question_spec(**options)
    return recorded(run_id, index, spec, spec.expected if correct else "Private received")


def five_of_six(run_id, miss):
    report = make_report(run_id, count=0)
    report.manifest["config"].update(checks=["correctness"], retention="none")
    report.checks[0].summary = "5/6 answers correct"
    report.requests = [
        answer(run_id, index, index != miss, question=f"Private question {index}",
               expected=f"Private expected {index}")
        for index in range(6)
    ]
    return report


def test_equal_aggregates_preserve_the_inconclusive_comparison_verdict():
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    compared = compare_baseline(current, baseline)
    target, = compared.baseline["targets"]
    correctness, = [row for row in target["comparisons"] if row["metric"] == "correctness_rate"
                    and row["check"] == "correctness"]
    assert correctness["baseline"] == correctness["current"] == 5 / 6
    assert compared.overall == compared.baseline["status"] == target["status"] == "inconclusive"
    assert compared.checks[0] == current.checks[0]


def test_equal_aggregates_report_both_answer_flips():
    compared = compare_baseline(five_of_six("current", 1), five_of_six("baseline", 0))
    target, = compared.baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"] == {"correct_to_incorrect": 1, "incorrect_to_correct": 1, "unchanged_correct": 4,
                                 "unchanged_incorrect": 0, "unscored": 0}
    worse, = changes["changes"]["correct_to_incorrect"]
    better, = changes["changes"]["incorrect_to_correct"]
    assert (worse["baseline"]["request_id"], worse["current"]["request_id"]) == ("baseline-1", "current-1")
    assert (better["baseline"]["request_id"], better["current"]["request_id"]) == ("baseline-0", "current-0")


@pytest.mark.parametrize("changed", [
    {"question": "a" * 32 + "\nThe same final line."},
    {"expected": "Different expected"},
    {"must_not_contain": ["Different forbidden text"]},
])
def test_a_changed_question_or_scoring_rule_cannot_produce_a_flip(changed):
    options = {"question": "b" * 32 + "\nThe same final line.", "must_not_contain": ["Private forbidden"]}
    before = answer("baseline", 0, True, **options)
    after = answer("current", 0, False, **{**options, **changed})
    result = answer_changes([after], [before], "local")
    assert sum(result["counts"].values()) == 0
    assert result["unmatched"]["reasons"]["question_changed"] == {"baseline": 1, "current": 1}


@pytest.mark.parametrize("change", [{"fixture_id": "other"}, {"scenario": "cold"}])
def test_a_different_fixture_or_scenario_is_only_in_one_run(change):
    result = answer_changes([answer("current", 0, False, **change)], [answer("baseline", 0, True)], "local")
    assert sum(result["counts"].values()) == 0
    assert result["unmatched"]["reasons"]["only_in_one_run"] == {"baseline": 1, "current": 1}


@pytest.mark.parametrize("details", [
    {"status": "failed", "valid": False},
    {"valid": False},
    {"evaluation_error": "schema_recursion"},
    {"score": None},
])
def test_unavailable_scores_do_not_turn_into_flips(details):
    before = answer("baseline", 0, True)
    after = answer("current", 0, False).model_copy(update=details)
    result = answer_changes([after], [before], "local")
    assert result["counts"]["unscored"] == 1
    assert result["changes"] == {"correct_to_incorrect": [], "incorrect_to_correct": []}


def test_unsettled_judge_cannot_supply_a_score_even_if_a_boolean_was_recorded():
    spec = question_spec(scorer="judge", rubric="Private rubric")
    pending = recorded("current", 0, spec, "Private received")
    assert pending.judgement is None and pending.score is None
    vote = JudgeVote(judge="judge", url="http://localhost:8001", model="judge", status="completed", verdict=True)
    passed, _ = aggregate_votes([vote])
    judged = recorded("baseline", 0, spec, "Private reply").model_copy(update={"score": True, "judgement": passed})
    failed, _ = aggregate_votes([vote.model_copy(update={"verdict": False})])
    settled = pending.model_copy(update={"score": False, "judgement": failed})
    report = make_report("judging", count=0)
    report.manifest["request_pack"] = {"judging": {
        "prompt_version": JUDGE_PROMPT_VERSION, "voting_rule": JUDGE_VOTING_RULE,
        "settings": JudgingConfig(judges=[{"name": vote.judge, "url": vote.url, "model": vote.model}]).model_dump(),
    }}
    context = answer_change_context(report)
    contexts = {"current_context": context, "baseline_context": context}
    assert answer_changes([settled], [judged], "local", **contexts)["counts"]["correct_to_incorrect"] == 1
    unsettled = pending.model_copy(update={"score": False})
    result = answer_changes([unsettled], [judged], "local", **contexts)
    assert result["counts"]["unscored"] == 1
    assert result["changes"] == {"correct_to_incorrect": [], "incorrect_to_correct": []}


def test_forbidden_only_scoring_uses_recorded_outcomes():
    spec = question_spec(scorer="none", expected=None, must_not_contain=["Private forbidden"])
    before = recorded("baseline", 0, spec, "Clean output")
    after = recorded("current", 0, spec, "Output contains Private forbidden")
    assert (before.score, after.score) == (True, False)
    assert answer_changes([after], [before], "local")["counts"]["correct_to_incorrect"] == 1
    ungraded = question_spec(scorer="none", expected=None)
    assert answer_changes([recorded("current", 1, ungraded, "Output")], [], "local") is None


def test_mixed_repeats_pair_only_when_a_uniform_side_covers_them():
    baseline = [answer("baseline", i, True) for i in range(5)]
    current = [answer("current", i, i < 3) for i in range(4)]
    changes = answer_changes(current, baseline, "local")
    assert changes == answer_changes(current[::-1], baseline[::-1], "local")
    assert changes["counts"] == {"correct_to_incorrect": 1, "incorrect_to_correct": 0, "unchanged_correct": 3,
                                 "unchanged_incorrect": 0, "unscored": 0}
    assert changes["unmatched"]["reasons"]["extra_repeats"] == {"baseline": 1, "current": 0}
    assert changes["changes"]["correct_to_incorrect"][0]["repeats"] == 5

    mixed_baseline = [*baseline[:4], answer("baseline", 4, False)]
    for ambiguous in (mixed_baseline, baseline[:2]):
        changes = answer_changes(current, ambiguous, "local")
        assert sum(changes["counts"].values()) == 0
        assert changes["unmatched"]["reasons"]["repeated_unpaired"] == {
            "baseline": len(ambiguous), "current": len(current),
        }


@pytest.mark.parametrize("details", [
    {"workload": {"session_id": "session-1", "mode": "live"}},
    {"tool_conversation": {"calls": [], "final_content": None}},
])
def test_inputs_depending_on_prior_responses_are_unidentified(details):
    before = answer("baseline", 0, True).model_copy(update=details)
    after = answer("current", 0, False).model_copy(update=details)
    result = answer_changes([after], [before], "local")
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 1}


@pytest.mark.parametrize("messages", [[], [{}], [{"role": "user", "content": None}]])
def test_missing_saved_input_is_unidentified(messages):
    before = answer("baseline", 0, True)
    after = answer("current", 0, False)
    after.evaluation.messages = messages
    result = answer_changes([after], [before], "local")
    assert result["counts"]["correct_to_incorrect"] == 0
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 0, "current": 1}

    before.evaluation.messages = messages
    result = answer_changes([after], [before], "local")
    assert result["counts"]["correct_to_incorrect"] == 0
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 1}


def test_targets_are_separate_and_probes_are_excluded():
    probes = [{"identity": "team-a"}, {"intentional": True}, {"scenario": "client_cancel"}]
    baseline = [answer("baseline", 0, True), answer("baseline", 1, False).model_copy(update={"target": "other"})]
    current = [answer("current", 0, False), answer("current", 1, False).model_copy(update={"target": "other"})]
    for index, details in enumerate(probes, start=2):
        baseline.append(answer("baseline", index, True).model_copy(update=details))
        current.append(answer("current", index, False).model_copy(update=details))
    local, other = answer_changes(current, baseline, "local"), answer_changes(current, baseline, "other")
    assert local["scorable"] == other["scorable"] == {"baseline": 1, "current": 1}
    assert local["counts"]["correct_to_incorrect"] == other["counts"]["unchanged_incorrect"] == 1
    assert answer_changes(current, baseline, "absent") is None


def test_real_prefix_trials_ignore_generated_nonces_but_keep_trial_identity():
    config = RunConfig.model_validate({
        **make_report(count=0).manifest["config"],
        "checks": ["prefix"],
        "prefix": {"prefix_chars": 512, "repeats": 2, "history_turns": 2},
    })
    before = list(prefix_requests(config, nonce=lambda: "a" * 32))
    nonces = count(1)
    after = list(prefix_requests(config, nonce=lambda: f"{next(nonces):032x}"))
    assert [spec.messages for spec in before] != [spec.messages for spec in after]
    baseline = [recorded("baseline", i, spec, spec.expected) for i, spec in enumerate(before)]
    current = [recorded("current", i, spec, "Wrong" if i == 1 else spec.expected)
               for i, spec in enumerate(after)]
    result = answer_changes(current, baseline, "local")
    assert result["counts"]["unchanged_correct"] == len(before) - 1
    worse, = result["changes"]["correct_to_incorrect"]
    assert worse["baseline"]["request_id"] == "baseline-1"
    assert worse["current"]["request_id"] == "current-1"
    assert worse["scenario"] == "prefix_shared"
    assert worse["repeats"] == 1


@pytest.mark.parametrize("check", ["load", "multi_user"])
def test_generated_input_ignores_prepared_filler_only_at_the_same_token_target(check):
    config = RunConfig.model_validate(make_report(count=0).manifest["config"])
    settings = config.load_test
    point = next(point for point in load_points(settings) if point["shape"] == "short_short")

    def spec(filler, nonce):
        calibration = {("short", "short_answer"): {
            "filler_chars": filler, "method": "tokenizer",
            "target_tokens": settings.profile.short.input_tokens,
            "count_scope": "reference_prompt_with_same_width_nonce",
        }}
        spec = build_spec(SimpleNamespace(config=config), settings, point, "short_short", calibration, nonce=nonce)
        if check == "multi_user":
            window = "multi_user_1_measurement"
            spec.scenario = spec.condition_id = window
            spec.check_ids, spec.load_point = ["multi_user"], None
            spec.workload.update(
                window_id=window, user_id="user-01", profile="short_short", population=1,
                phase="measurement", scenario="repeated_requests",
            )
        return spec

    old_spec, new_spec = spec(427, "a" * 32), spec(410, "b" * 32)
    assert old_spec.messages != new_spec.messages
    before = recorded("baseline", 0, old_spec, old_spec.expected)
    after = recorded("current", 0, new_spec, "Wrong")
    assert answer_changes([after], [before], "local")["counts"]["correct_to_incorrect"] == 1
    revised = after.model_copy(update={"requested_input_tokens": after.requested_input_tokens + 1})
    assert answer_changes([revised], [before], "local")["counts"]["correct_to_incorrect"] == 0
    changed_question = new_spec.model_copy(update={"messages": [{
        "role": "user", "content": new_spec.messages[0]["content"].replace("box label", "crate label"),
    }]})
    result = answer_changes([recorded("current", 0, changed_question, "Wrong")], [before], "local")
    assert result["counts"]["correct_to_incorrect"] == 0
    assert result["unmatched"]["reasons"]["question_changed"] == {"baseline": 1, "current": 1}


def test_load_preserves_the_leading_hash_in_a_saved_request_pack_question():
    def record(run_id, leading_hash, output):
        config = RunConfig(targets=[{"name": "local", "url": "http://localhost", "model": "test"}],
                           checks=["load"], request_source="request_pack", request_pack={"version": 1, "cases": [{
                               "fixture_id": "given", "scorer": "exact", "expected": "Private expected",
                               "messages": [{"role": "user",
                                             "content": f"Notes {leading_hash}\nReturn the answer."}],
                           }]})
        settings = config.load_test
        point = next(point for point in load_points(settings) if point["shape"] == "short_short")
        spec = build_spec(SimpleNamespace(config=config), settings, point, "short_short", {},
                          frozen_sources=pack_specs(config))
        return recorded(run_id, 0, spec, output)

    before = record("baseline", "a" * 32, "Private expected")
    same = record("current", "a" * 32, "Private received")
    edited = record("current", "b" * 32, "Private received")
    assert answer_changes([same], [before], "local")["counts"]["correct_to_incorrect"] == 1
    result = answer_changes([edited], [before], "local")
    assert result["counts"]["correct_to_incorrect"] == 0
    assert result["unmatched"]["reasons"]["question_changed"] == {"baseline": 1, "current": 1}


@pytest.mark.parametrize(("current_judge", "settled", "flips", "unscored"), [
    ("first-grader", True, 2, 0),
    ("second-grader", True, 1, 0),
    ("first-grader", False, 1, 1),
])
def test_report_uses_compatible_judging_without_discarding_deterministic_pairs(
    current_judge, settled, flips, unscored,
):
    def report(run_id, judge_model, verdict, *, finished=True):
        report = make_report(run_id, count=0)
        config = RunConfig.model_validate({
            **report.manifest["config"], "checks": ["correctness"], "request_source": "request_pack",
            "request_pack": {"version": 1, "cases": [
                {"fixture_id": "deterministic", "scorer": "exact", "expected": "Private expected",
                 "messages": [{"role": "user", "content": "Private deterministic question"}]},
                {"fixture_id": "judged", "scorer": "judge", "expected": "Private reference",
                 "messages": [{"role": "user", "content": "Private judged question"}], "rubric": "Private rubric"},
            ]},
            "judging": {"judges": [{"name": "judge", "url": "http://localhost:8001", "model": judge_model}]},
        })
        report.manifest.update(config=config.model_dump(), request_pack=pack_identity(config))
        exact, judged = pack_specs(config)
        report.requests = [
            recorded(run_id, 0, exact, exact.expected if verdict else "Private received"),
            recorded(run_id, 1, judged, "Private judged response"),
        ]
        if finished:
            panel, _ = aggregate_votes([JudgeVote(
                judge="judge", url="http://localhost:8001", model=judge_model, observed_model=judge_model,
                status="completed", verdict=verdict, reason="Private judge rationale",
            )])
            report.requests[1].score = verdict
            report.requests[1].judgement = panel
        return report

    baseline = report("baseline", "first-grader", True)
    current = report("current", current_judge, False, finished=settled)
    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == flips
    assert changes["counts"]["unscored"] == unscored
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == 2 - flips - unscored
    assert "Private " not in json.dumps(changes)


def test_shared_load_and_correctness_pack_counts_each_request_once(monkeypatch):
    _, baseline, _, _ = run_choice_pack(monkeypatch)
    _, current, _, _ = run_choice_pack(monkeypatch, reply="A, because B is wrong.")
    control, = [record for record in current.requests if record.scenario == "pack_control"]
    assert set(control.check_ids) == {"correctness", "load"} and control.load_point is None

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["scorable"] == {"baseline": 4, "current": 4}
    assert changes["counts"]["correct_to_incorrect"] == 4
    quiet, = [item for item in changes["changes"]["correct_to_incorrect"] if item["scenario"] == "pack_control"]
    assert quiet["current"]["request_id"] == control.id
    assert quiet["check"] == "correctness"


def test_changed_pack_parallelism_preserves_only_the_serial_control(monkeypatch):
    baseline, current = run_virtual(monkeypatch, replay_pair(concurrency=4))
    assert [sum(record.scenario == "pack_loaded" for record in report.requests)
            for report in (baseline, current)] == [2, 4]

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["unchanged_correct"] == 1
    assert changes["unmatched"]["reasons"]["only_in_one_run"] == {"baseline": 2, "current": 4}


def test_changed_target_model_preserves_answer_changes_and_comparability_limitation():
    current = five_of_six("current", 1)
    current.manifest["config"]["targets"][0]["model"] = "new-model"
    compared = compare_baseline(current, five_of_six("baseline", 0))
    target, = compared.baseline["targets"]
    assert target["comparability"] == "not_comparable"
    assert any(reason["code"] == "target_differs" for reason in target["reason_details"])
    assert target["answer_changes"]["counts"]["incorrect_to_correct"] == 1


def test_safe_answer_changes_survive_no_retention_and_reload(tmp_path):
    current = five_of_six("current", 1)
    current.requests[1].score_message = "Private arbitrary scoring diagnostic"
    compared = compare_baseline(current, five_of_six("baseline", 0))
    target, = compared.baseline["targets"]
    changes = target["answer_changes"]
    worse, = changes["changes"]["correct_to_incorrect"]
    assert set(worse) == {"check", "scenario", "fixture_id", "repeats", "baseline", "current"}
    assert worse["current"] == {"request_id": "current-1", "outcome": "incorrect", "score": False}
    assert "Private " not in json.dumps(changes)
    saved = load_report(write_report(compared, tmp_path))
    assert all(not record.output for record in saved.requests)
    assert saved.baseline["targets"][0]["answer_changes"] == changes
    summary = comparison_summary(saved)
    assert summary["answer_changes"]["counts"] == changes["counts"]
    assert not comparison_summary(make_report(count=0)).get("answer_changes")


def test_compare_command_reports_safe_text_and_json_with_original_exit_code(tmp_path, capsys):
    current = write_report(five_of_six("current", 1), tmp_path / "current")
    baseline = write_report(five_of_six("baseline", 0), tmp_path / "baseline")
    args = ["compare", str(current), "--baseline", str(baseline)]
    assert main(args) == 2
    output = capsys.readouterr().out
    assert "Answer changes: 1 correct → incorrect, 1 incorrect → correct, 4 unchanged" in output
    assert "baseline baseline-1 → current current-1" in output
    assert "Private " not in output
    assert main([*args, "--output-format", "json"]) == 2
    output = capsys.readouterr().out
    assert "Private " not in output
    payload = json.loads(output)
    target, = payload["answer_changes"]
    assert target["target"] == "local"
    worse, = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert (worse["baseline"]["request_id"], worse["current"]["request_id"]) == ("baseline-1", "current-1")
    assert payload["comparison"]["answer_changes"]["counts"]["correct_to_incorrect"] == 1


def test_terminal_details_are_capped_without_losing_full_counts():
    from giraffe.summary_text import answer_change_lines

    before = [answer("baseline", i, True, question=f"Private question {i}") for i in range(13)]
    after = [answer("current", i, False, question=f"Private question {i}") for i in range(13)]
    changes = answer_changes(after, before, "local")
    lines = answer_change_lines([{"target": "gpu", "answer_changes": changes}, {"target": "none"}], True)
    assert lines[0][1].startswith("gpu · Answer changes: 13 correct → incorrect")
    assert len(lines) == 12
    assert "3 more" in lines[-1][1]
    assert all("Private " not in line for _, line in lines)
    assert len(changes["changes"]["correct_to_incorrect"]) == 13


@pytest.mark.parametrize("votes_kind", [
    "complete", "missing", "duplicate", "unrelated", "wrong-url", "wrong-model", "forbidden",
])
def test_saved_judge_scores_require_the_configured_panel(votes_kind, tmp_path):
    judges = [{"name": f"judge-{i}", "url": f"http://localhost:{8001 + i}", "model": f"grader-{i}"}
              for i in range(3)]

    def report(run_id, verdict):
        report = make_report(run_id, count=0)
        config = RunConfig.model_validate({
            **report.manifest["config"], "checks": ["correctness"], "request_source": "request_pack",
            "request_pack": {"version": 1, "cases": [
                {"fixture_id": "judged", "scorer": "judge", "expected": "Private reference",
                 "messages": [{"role": "user", "content": "Private judged question"}], "rubric": "Private rubric",
                 "must_not_contain": ["Private forbidden response"]},
            ]},
            "judging": {"judges": judges},
        })
        report.manifest.update(config=config.model_dump(), request_pack=pack_identity(config))
        spec, = pack_specs(config)
        forbidden = run_id == "current" and votes_kind == "forbidden"
        record = recorded(run_id, 0, spec, "Private forbidden response" if forbidden else "Private judged response")
        votes = [JudgeVote(
            judge=judge["name"], url=judge["url"], model=judge["model"], status="completed", verdict=verdict,
        ) for judge in judges]
        if run_id == "current":
            if votes_kind == "missing":
                votes = votes[:1]
            elif votes_kind == "duplicate":
                votes = [votes[0]] * 3
            elif votes_kind == "unrelated":
                votes = [vote.model_copy(update={"judge": f"other-{i}"}) for i, vote in enumerate(votes)]
            elif votes_kind == "wrong-url":
                votes[0] = votes[0].model_copy(update={"url": "http://localhost:8009"})
            elif votes_kind == "wrong-model":
                votes[0] = votes[0].model_copy(update={"model": "other-model"})
            votes.reverse()
        if not forbidden:
            record.judgement, _ = aggregate_votes(votes)
            record.score = verdict
        else:
            assert record.score is False and record.judgement is None
        report.requests = [record]
        folder = tmp_path / run_id
        folder.mkdir()
        write_report(report, folder)
        return load_report(folder)

    current, baseline = report("current", False), report("baseline", True)
    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    definitive = votes_kind in {"complete", "forbidden"}
    assert changes["counts"]["correct_to_incorrect"] == definitive
    assert changes["counts"]["unscored"] == (not definitive)
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == 0
