"""Per-question correctness changes across baseline and current runs."""

import json
from itertools import count
from types import SimpleNamespace

import pytest

from giraffe.answer_changes import answer_change_context, answer_changes as compare_answers
from giraffe.cli import main
from giraffe.cli_parser import load_report
from giraffe.fixtures import score_response
from giraffe.judging import aggregate_votes
from giraffe.load_test import build_spec, test_points as load_points
from giraffe.models import JUDGE_PROMPT_VERSION, JUDGE_VOTING_RULE, CheckResult, JudgeVote, JudgingConfig, RequestRecord, RequestSpec, RunConfig
from giraffe.question_identity import GRADING_VERSIONS, finalize_question_version
from giraffe.reporting import compare_baseline, comparison_summary, write_report
from giraffe.request_pack import pack_identity, pack_specs
from giraffe.run_wire import api_report
from giraffe.runner import run_suite
from giraffe.scoring_facts import response_constraint_digest
from giraffe.workloads import prefix_requests
from tests.sim_endpoint import SimEndpoint
from tests.test_answer_change_conditions import saved_pair
from tests.test_judging import response, transport
from tests.test_reporting import make_report
from tests.test_request_pack import case, run_choice_pack
from tests.test_request_prefill_comparison import replay_pair
from tests.test_workloads import check, config as endpoint_config
from tests.virtual_clock import run_virtual


def versioned_report(run_id="current"):
    report = make_report(run_id, count=0)
    report.manifest["grading_versions"] = dict(GRADING_VERSIONS)
    return report


def answer_changes(current, baseline, target, *, current_context=None, baseline_context=None):
    def saved_context(run_id, requests):
        report = versioned_report(run_id)
        report.requests = requests
        points = {}
        for record in requests:
            if record.load_point:
                point = record.load_point
                row = points.setdefault(point["point_id"], {
                    **point, "id": point["point_id"], "request_ids": [],
                })
                row["request_ids"].append(record.id)
        windows = {}
        for record in requests:
            work = record.workload
            if "multi_user" in record.check_ids and work.get("window_id"):
                window = windows.setdefault(work["window_id"], {
                    "id": work["window_id"], "scenario": work["scenario"], "phase": work["phase"],
                    "population": work["population"],
                    "users": [{"user_id": work["user_id"], "profile": work["profile"], "request_ids": []}],
                })
                window["users"][0]["request_ids"].append(record.id)
        if windows:
            report.observations["targets"] = {target: {"multi_user": {"windows": list(windows.values())}}}
        if points:
            report.checks.append(CheckResult(
                id="load", target=target, title="Load", status="pass", summary="", metrics={"points": list(points.values())},
            ))
        return answer_change_context(report)

    return compare_answers(
        current, baseline, target,
        current_context=current_context or saved_context("current", current),
        baseline_context=baseline_context or saved_context("baseline", baseline),
    )


def recorded(run_id, index, spec, output, *, target="local"):
    response = RequestRecord(
        id=f"{run_id}-{index}", target=target, fixture_id=spec.fixture_id, scenario=spec.scenario,
        condition_id=spec.condition_id, check_ids=spec.check_ids, started_at="2026-10-04T10:00:00Z",
        status="completed", http_status=200, valid=True, finish_reason="stop", stream_terminated=True,
        output=output, output_chars=len(output), elapsed_ms=100, first_output_ms=50,
        answer_checked=spec.answer_checked, response_constraints_sha256=response_constraint_digest({}),
        workload=spec.workload, load_point=spec.load_point, requested_input_tokens=spec.requested_input_tokens,
        requested_output_tokens=spec.requested_output_tokens, requested_max_tokens=spec.max_tokens or 128,
    )
    return finalize_question_version(score_response(spec, response))


def question_spec(question="Private question", expected="Private expected", **options):
    return RequestSpec(
        fixture_id=options.pop("fixture_id", "arithmetic-v1"), scenario=options.pop("scenario", "sustained"),
        check_ids=options.pop("check_ids", ["correctness"]), messages=[{"role": "user", "content": question}],
        scorer=options.pop("scorer", "exact"), expected=expected, **options,
    )


def answer(run_id, index, correct, **options):
    spec = question_spec(**options)
    return recorded(run_id, index, spec, spec.expected if correct else "Private received")


def five_of_six(run_id, miss):
    report = versioned_report(run_id)
    report.manifest["config"].update(checks=["correctness"], retention="none")
    report.checks[0].summary = "5/6 answers correct"
    report.requests = [
        answer(run_id, index, index != miss, question=f"Private question {index}",
               expected=f"Private expected {index}", fixture_id=f"arithmetic-v{index + 1}")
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
    assert (worse["baseline_id"], worse["current_id"]) == ("baseline-1", "current-1")
    assert (better["baseline_id"], better["current_id"]) == ("baseline-0", "current-0")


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
    report = versioned_report("judging")
    report.manifest["request_pack"] = {"judging": {
        "prompt_version": JUDGE_PROMPT_VERSION, "voting_rule": JUDGE_VOTING_RULE,
        "settings": JudgingConfig(judges=[{"name": vote.judge, "url": vote.url, "model": vote.model}]).model_dump(),
    }}
    report.requests = [settled, judged]
    context = answer_change_context(report)
    contexts = {"current_context": context, "baseline_context": context}
    assert answer_changes([settled], [judged], "local", **contexts)["counts"]["correct_to_incorrect"] == 1
    unsettled = pending.model_copy(update={"score": False})
    report.requests = [unsettled, judged]
    result = answer_changes([unsettled], [judged], "local", **{**contexts, "current_context": answer_change_context(report)})
    assert result["counts"]["unscored"] == 1
    assert result["changes"] == {"correct_to_incorrect": [], "incorrect_to_correct": []}


@pytest.mark.parametrize(("slotted", "baseline_models", "current_models", "paired"), [
    (False, (None, None), ("A", "A"), {0, 1}),
    (False, (None, None), ("A", "B"), set()),
    (True, (None, None), ("A", "A"), {0, 1}),
    (True, (None, None), ("A", "B"), set()),
    (True, ("A", "B"), ("A", "B"), {0, 1}),
    (True, ("A", "B"), ("A", "C"), {0}),
    (True, ("A", "B"), ("A", None), {0}),
    (True, ("A", "B"), ("A", "forbidden"), {0, 1}),
    (True, ("A", None), ("B", "forbidden"), set()),
])
def test_observed_judge_models_match_at_verified_trials(tmp_path, slotted, baseline_models, current_models, paired):
    spec = question_spec(scorer="judge", rubric="Private rubric", must_not_contain=["Private forbidden"])
    judge = {"name": "judge", "url": "http://localhost:8001", "model": "grader"}
    policy = JudgingConfig(judges=[judge])
    pack = {"case_ids": ["judged"],
            "judging": {"prompt_version": JUDGE_PROMPT_VERSION, "voting_rule": JUDGE_VOTING_RULE,
                        "settings": policy.model_dump()}}

    def saved(run, models, verdict):
        report = versioned_report(run)
        report.manifest.update(request_pack=pack, effective_checks={"correctness": {"concurrency": 2}})
        for index, model in enumerate(models):
            vote = JudgeVote(judge=judge["name"], url=judge["url"], model=judge["model"], observed_model=model,
                             status="completed", verdict=verdict)
            request = spec.model_copy(update={
                "fixture_id": "pack:judged", "scenario": "pack_loaded",
                "workload": {"request_index": index, "concurrency": 2, "case_id": "judged", "request_source": "request_pack"},
            }) if slotted else spec
            if model == "forbidden":
                record = recorded(run, index, request, "Private forbidden")
                assert record.score is False and record.judgement is None
            else:
                record = recorded(run, index, request, "Private reply")
                record.judgement, _ = aggregate_votes([vote])
                record.score = verdict
            if verdict:
                record.id = f"{index:032x}"
            report.requests.append(record)
        if not verdict:
            report.requests.reverse()
        return load_report(write_report(report, tmp_path / run))

    baseline = saved("baseline", baseline_models, True)
    current = saved("current", current_models, False)
    compared = compare_baseline(current, baseline)
    target, = compared.baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == len(paired)
    assert changes["unmatched"]["reasons"]["grading_changed"] == dict.fromkeys(
        ("baseline", "current"), len(baseline_models) - len(paired),
    )

    reloaded = load_report(write_report(compared, tmp_path / "compared"))
    projected, = api_report(reloaded)["baseline"]["targets"]
    rows = projected["answer_changes"]["changes"]["correct_to_incorrect"]
    assert {row["current_id"] for row in rows} == {f"current-{index}" for index in paired}
    if slotted:
        assert {(row["baseline_id"], row["current_id"]) for row in rows} == {
            (f"{index:032x}", f"current-{index}") for index in paired
        }


@pytest.mark.parametrize("different", ["answer_key", "constraints"])
def test_duplicate_producer_position_withholds_matching_and_saved_link(tmp_path, different):
    def sample(run, index, correct, *, expected="Private expected", position=None):
        return answer(
            run, index, correct, expected=expected, fixture_id="pack:repeated", scenario="pack_loaded",
            workload={"request_index": index if position is None else position, "concurrency": 2,
                      "case_id": "repeated", "request_source": "request_pack"},
        )

    baseline, current = versioned_report("baseline"), versioned_report("current")
    for report in (baseline, current):
        report.manifest.update(request_pack={"case_ids": ["repeated"]},
                               effective_checks={"correctness": {"concurrency": 2}})
        report.requests = [sample(report.run_id, index, report is baseline) for index in range(2)]
    prior = compare_baseline(current, baseline)
    target, = prior.baseline["targets"]
    assert target["answer_changes"]["counts"]["correct_to_incorrect"] == 2

    expected = "Changed answer key" if different == "answer_key" else "Private expected"
    duplicate = sample("current", 2, False, expected=expected, position=0)
    if different == "constraints":
        duplicate.response_constraints_sha256 = response_constraint_digest({"temperature": 0.5})
    current.requests.append(duplicate)
    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == 1
    assert changes["unmatched"]["baseline"] == 1
    assert changes["unmatched"]["current"] == 2

    prior.requests = current.requests
    saved = load_report(write_report(prior, tmp_path))
    projected, = api_report(saved)["baseline"]["targets"]
    row, = projected["answer_changes"]["changes"]["correct_to_incorrect"]
    assert row["current_id"] == "current-1"


def test_forbidden_only_scoring_uses_recorded_outcomes():
    spec = question_spec(scorer="none", expected=None, must_not_contain=["Private forbidden"])
    before = recorded("baseline", 0, spec, "Clean output")
    after = recorded("current", 0, spec, "Output contains Private forbidden")
    assert (before.score, after.score) == (True, False)
    assert answer_changes([after], [before], "local")["counts"]["correct_to_incorrect"] == 1
    after.forbidden_matches = ["Unconfigured text"]
    assert answer_changes([after], [before], "local")["counts"]["unscored"] == 1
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


def test_tool_conversation_is_unidentified():
    tool_conversation = {"tool_conversation": {"calls": [], "final_content": None}}
    before = answer("baseline", 0, True).model_copy(update=tool_conversation)
    after = answer("current", 0, False).model_copy(update=tool_conversation)
    result = answer_changes([after], [before], "local")
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 1}


@pytest.mark.usefixtures("local_tokenizer")
def test_live_session_followup_without_recorded_history_is_unidentified(tmp_path, monkeypatch):
    async def execute(label):
        with SimEndpoint() as endpoint:
            report = await run_suite(endpoint_config(
                endpoint, checks=["sessions"], retention="all", max_memory_mb=0,
                sessions={"modes": ["live"], "sessions": 1, "concurrency": 1, "delay_seconds": 0},
            ))
        return load_report(write_report(report, tmp_path / label))

    baseline = run_virtual(monkeypatch, execute("baseline"))
    current = run_virtual(monkeypatch, execute("current"))
    followup, = [row for row in current.requests if row.scenario == "session_live_turn1"]
    assert followup.workload["turn_id"] == 1
    assert followup.score is True
    assert [message["role"] for message in followup.evaluation.messages] == ["user", "assistant", "user"]

    target, = compare_baseline(current, baseline).baseline["targets"]
    assert target["answer_changes"]["counts"]["unchanged_correct"] == 2

    followup.evaluation.messages = followup.evaluation.messages[-1:]
    target, = compare_baseline(current, baseline).baseline["targets"]
    result = target["answer_changes"]
    assert result["counts"]["unchanged_correct"] == 1
    assert result["unmatched"]["reasons"]["unidentified"]["current"] == 1


@pytest.mark.parametrize("messages", [[], [{}], [{"role": "user", "content": None}]])
def test_missing_saved_input_is_unidentified(messages):
    before = answer("baseline", 0, True)
    after = answer("current", 0, False)
    after.evaluation.messages = messages
    result = answer_changes([after], [before], "local")
    assert result["counts"]["correct_to_incorrect"] == 0
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 1}

    before.evaluation.messages = messages
    result = answer_changes([after], [before], "local")
    assert result["counts"]["correct_to_incorrect"] == 0
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 1}


def test_targets_are_separate_and_probes_are_excluded():
    probes = [
        {"identity": "team-a"}, {"intentional": True}, {"scenario": "client_cancel"}, {"scenario": "recovery_prime"},
        {"scenario": "consistency_c1_short", "check_ids": ["consistency"],
         "workload": {"logprobs": True, "phase": "priming"}},]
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
    assert worse["baseline_id"] == "baseline-1"
    assert worse["current_id"] == "current-1"
    assert worse["scenario"] == "prefix_shared"
    assert worse["repeats"] == 1


@pytest.mark.parametrize("check", ["load", "multi_user"])
def test_generated_input_ignores_prepared_filler_only_at_the_same_token_target(check):
    config = RunConfig.model_validate(make_report(count=0).manifest["config"])
    settings = config.load_test
    point = next(point for point in load_points(settings) if point["shape"] == "short_short")

    def spec(filler, nonce, *, increased_input=False):
        settings = config.load_test.model_copy(deep=True)
        if increased_input:
            settings.profile.short.input_tokens += 1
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
                phase="measurement", scenario="repeated_requests", request_sequence=1,
            )
        return spec

    old_spec, new_spec = spec(427, "a" * 32), spec(410, "b" * 32)
    assert old_spec.messages != new_spec.messages
    before = recorded("baseline", 0, old_spec, old_spec.expected)
    after = recorded("current", 0, new_spec, "Wrong")
    assert answer_changes([after], [before], "local")["counts"]["correct_to_incorrect"] == 1
    revised = recorded("current", 0, spec(410, "b" * 32, increased_input=True), "Wrong")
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


@pytest.mark.parametrize(("current_judge", "observed_model", "settings", "settled", "flips", "unscored"), [
    ("first-grader", "first-grader", {}, True, 2, 0),
    ("second-grader", "second-grader", {}, True, 1, 0),
    ("first-grader", "second-grader", {}, True, 1, 0),
    ("first-grader", None, {}, True, 2, 0),
    ("first-grader", "first-grader", {"concurrency": 3, "request_timeout_seconds": 60,
                                     "max_duration_seconds": 400, "ca_bundle": "ca.pem"}, True, 2, 0),
    ("first-grader", "first-grader", {"max_output_tokens": 512}, True, 1, 0),
    ("first-grader", "first-grader", {}, False, 1, 1),
    ("first-grader", "first-grader", {"url": "http://localhost:8001/v1/chat/completions"}, True, 2, 0),
    ("first-grader", "second-grader", {"url": "http://localhost:8001/v1/chat/completions"}, True, 1, 0),
])
def test_report_uses_compatible_judging_without_discarding_deterministic_pairs(
    current_judge, observed_model, settings, settled, flips, unscored,
):
    def report(run_id, judge_model, verdict, *, observed, finished=True, settings=None):
        report = versioned_report(run_id)
        settings = dict(settings or {})
        url = settings.pop("url", "http://localhost:8001")
        config = RunConfig.model_validate({
            **report.manifest["config"], "checks": ["correctness"], "request_source": "request_pack",
            "request_pack": {"version": 1, "cases": [
                {"fixture_id": "deterministic", "scorer": "exact", "expected": "Private expected",
                 "messages": [{"role": "user", "content": "Private deterministic question"}]},
                {"fixture_id": "judged", "scorer": "judge", "expected": "Private reference",
                 "messages": [{"role": "user", "content": "Private judged question"}], "rubric": "Private rubric"},
            ]},
            "judging": {"judges": [{"name": "judge", "url": url, "model": judge_model}],
                        **settings},
        })
        report.manifest.update(config=config.model_dump(), request_pack=pack_identity(config))
        exact, judged = pack_specs(config)
        report.requests = [
            recorded(run_id, 0, exact, exact.expected if verdict else "Private received"),
            recorded(run_id, 1, judged, "Private judged response"),
        ]
        if finished:
            panel, _ = aggregate_votes([JudgeVote(
                judge="judge", url=url, model=judge_model, observed_model=observed,
                status="completed", verdict=verdict, reason="Private judge rationale",
            )])
            report.requests[1].score = verdict
            report.requests[1].judgement = panel
        return report

    baseline = report("baseline", "first-grader", True, observed="first-grader")
    current = report("current", current_judge, False, observed=observed_model, finished=settled, settings=settings)
    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == flips
    assert changes["counts"]["unscored"] == unscored
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == 2 - flips - unscored
    assert "Private " not in json.dumps(changes)


def test_saved_judge_comparison_uses_authorization_sent_by_transport(tmp_path, monkeypatch):
    aliases = {"Authorization": "TEST_PANEL_A", "authorization": "TEST_PANEL_B"}
    for key in ("TEST_PANEL_A", "TEST_PANEL_B", "TEST_PANEL_DEFAULT"):
        monkeypatch.setenv(key, f"synthetic-{key}")
    sent = []

    def respond(request):
        if request.url.host == "target":
            return response("A")
        assert request.url.host == "judge"
        authorization = request.headers["authorization"]
        sent.append(authorization)
        return response(json.dumps({"verdict": authorization == "synthetic-TEST_PANEL_B", "reason": "Test vote"}))

    transport(monkeypatch, respond)

    def saved(label, headers, binding):
        settings = RunConfig(
            targets=[{"name": "local", "url": "http://target", "model": "candidate"}],
            checks=["correctness"], request_source="request_pack", concurrency=1, stream=False, max_memory_mb=0,
            request_pack={"version": 1, "cases": [case(scorer="judge")]},
            judging={"judges": [{
                "name": "judge", "url": "http://judge", "model": "grader",
                "api_key_env": "TEST_PANEL_DEFAULT", "headers_env": headers,
            }]},
        )
        sent.clear()
        report = run_virtual(monkeypatch, run_suite(settings))
        assert sent == [f"synthetic-{binding}"] * 2
        return load_report(write_report(report, tmp_path / label))

    baseline = saved("baseline", aliases, "TEST_PANEL_B")
    same_binding = saved("equivalent", {"Authorization": "TEST_PANEL_B"}, "TEST_PANEL_B")
    other_binding = saved("reversed", dict(reversed(aliases.items())), "TEST_PANEL_A")
    assert [row.score for row in baseline.requests] == [row.score for row in same_binding.requests] == [True, True]
    assert [row.score for row in other_binding.requests] == [False, False]
    (equivalent,) = compare_baseline(same_binding, baseline).baseline["targets"]
    assert equivalent["answer_changes"]["counts"]["unchanged_correct"] == 2
    (different,) = compare_baseline(other_binding, baseline).baseline["targets"]
    changes = different["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == 0
    assert changes["unmatched"]["reasons"]["grading_changed"] == {"baseline": 2, "current": 2}


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("selected", ["correctness", "json"])
def test_native_single_batch_pairs_planned_cycles_across_concurrency(tmp_path, monkeypatch, selected):
    marker = "T8R2" if selected == "correctness" else "JSON object"
    wrong = "wrong" if selected == "correctness" else '{"label":"wrong","count":3,"ready":true}'

    class MovingMissEndpoint(SimEndpoint):
        def __init__(self, miss):
            super().__init__()
            self.miss = miss
            self.occurrence = count()

        def _answer(self, prompt):
            if marker in prompt and next(self.occurrence) == self.miss:
                return wrong
            return super()._answer(prompt)

    async def saved(label, miss, concurrency):
        with MovingMissEndpoint(miss) as endpoint:
            report = await run_suite(endpoint_config(
                endpoint, checks=[selected], retention="none", concurrency=concurrency, samples=6,
            ))
        return load_report(write_report(report, tmp_path / label))

    async def runs():
        return [await saved(label, miss, level) for label, miss, level in (
            ("baseline", 0, 1), ("same-level", 1, 1), ("loaded", 1, 4), ("stationary", 0, 4),
        )]

    baseline, *currents = run_virtual(monkeypatch, runs())

    def rows(report, level):
        selected_rows = [row for row in report.requests if row.scenario == f"{selected}_c{level}"]
        assert len(selected_rows) == 6
        assert all(row.score is not None for row in selected_rows)
        assert sum(row.score is True for row in selected_rows) == 5
        indexed = {(row.fixture_id, row.answer_occurrence): row for row in selected_rows}
        assert len(indexed) == 6
        return indexed

    before = rows(baseline, 1)
    for current, level, moved in zip(currents, (1, 4, 4), (True, True, False), strict=True):
        after = rows(current, level)
        assert after.keys() == before.keys()
        expected = {
            "correct_to_incorrect": {(old.id, after[key].id) for key, old in before.items()
                                     if old.score is True and after[key].score is False},
            "incorrect_to_correct": {(old.id, after[key].id) for key, old in before.items()
                                     if old.score is False and after[key].score is True},
        }
        compared = compare_baseline(current, baseline)
        target, = compared.baseline["targets"]
        assert target["comparability"] == ("comparable" if level == 1 else "not_comparable")
        assert [(reason["code"], reason["key"]) for reason in target["reason_details"]] == (
            [] if level == 1 else [("setting_differs", "effective_checks")]
        )
        assert [row for row in compared.checks if row.id != "baseline"] == current.checks
        result = target["answer_changes"]
        assert result["scorable"] == {"baseline": 6, "current": 6}
        assert result["counts"] == {
            "correct_to_incorrect": int(moved), "incorrect_to_correct": int(moved),
            "unchanged_correct": 5 - int(moved), "unchanged_incorrect": int(not moved), "unscored": 0,
        }

        reloaded = load_report(write_report(compared, tmp_path / f"compared-{current.run_id}"))
        saved_target, = reloaded.baseline["targets"]
        wire_target, = api_report(reloaded)["baseline"]["targets"]
        for category, pairs in expected.items():
            links = saved_target["answer_changes"]["changes"][category]
            assert {link["scenario"] for link in links} == ({f"{selected}_c{level}"} if pairs else set())
            for source in (saved_target, wire_target):
                assert {(row["baseline_id"], row["current_id"])
                        for row in source["answer_changes"]["changes"][category]} == pairs


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("condition_id", [None, "authored-custom-condition"])
def test_native_colliding_fixture_ids_pair_only_with_the_same_source(tmp_path, monkeypatch, condition_id):
    fixture_id = "correctness.extraction.v2"
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps([{
        "fixture_id": fixture_id, "messages": [{"role": "user", "content": "Return 42"}],
        "scorer": "exact", "expected": "42", "condition_id": condition_id,
    }]))
    settings = {"checks": ["correctness"], "samples": 4, "concurrency": 1, "custom_fixtures": str(custom)}
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="Return 42", baseline=settings, current=settings,
    )

    def matching_id(report):
        rows = [row for row in report.requests if row.scenario == "correctness_c1" and row.fixture_id == fixture_id]
        assert len(rows) == 2
        builtin, = [row for row in rows if row.workload.get("request_source") != "custom_fixtures"]
        authored, = [row for row in rows if row.workload.get("request_source") == "custom_fixtures"]
        assert builtin.answer_occurrence == authored.answer_occurrence == 0
        assert authored.condition_id == (condition_id or "correctness_c1")
        assert builtin.question_version != authored.question_version
        return builtin, authored

    before_builtin, before = matching_id(baseline)
    after_builtin, after = matching_id(current)
    assert (before_builtin.score, after_builtin.score, before.score, after.score) == (True, True, True, False)
    compared = compare_baseline(current, baseline)
    target, = compared.baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["unchanged_correct"] == 3
    loss, = changes["changes"]["correct_to_incorrect"]
    assert (loss["baseline_id"], loss["current_id"], loss["scenario"]) == (before.id, after.id, "correctness_c1")
    reloaded = load_report(write_report(compared, tmp_path / "compared"))
    wire_target, = api_report(reloaded)["baseline"]["targets"]
    wire_loss, = wire_target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert (wire_loss["baseline_id"], wire_loss["current_id"]) == (before.id, after.id)

    duplicate_id = f"{0:032x}"
    assert duplicate_id not in {row.id for row in current.requests}
    current.requests.append(after.model_copy(update={"id": duplicate_id}))
    target, = compare_baseline(current, baseline).baseline["targets"]
    damaged = target["answer_changes"]
    assert damaged["counts"]["unchanged_correct"] == 3
    assert damaged["counts"]["correct_to_incorrect"] == 0
    assert (damaged["unmatched"]["baseline"], damaged["unmatched"]["current"]) == (1, 2)


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("extra", [None, "sessions", "multi_user"], ids=["ordinary", "sessions", "multi-user"])
def test_custom_correctness_uses_its_own_condition_despite_metadata_and_shared_checks(tmp_path, monkeypatch, extra):
    checks = ["correctness", *([extra] if extra else [])]
    tags = {
        "plain": {},
        "live-tag": {"mode": "live"},
        "session-tag": {"session_id": "ticket-1"},
        "selection-tag": {"selection": "conversation"},
    }

    def settings(label, concurrency, rate):
        metadata = {**tags, "traffic-tags": {"concurrency": concurrency, "rate_rps": rate}}
        fixture = tmp_path / f"{label}.json"
        fixture.write_text(json.dumps([
            {"fixture_id": name, "messages": [{"role": "user", "content": "Return 42"}],
             "scorer": "exact", "expected": "42", "check_ids": checks, "workload": workload}
            for name, workload in metadata.items()
        ]))
        options = {"checks": checks, "custom_fixtures": str(fixture), "concurrency": 1, "samples": 8}
        if extra == "sessions":
            options["sessions"] = {"modes": ["fixed"], "sessions": 1, "concurrency": 1, "delay_seconds": 0}
        if extra == "multi_user":
            options["multi_user"] = {"levels": [1], "duration_seconds": .2, "warmup_seconds": 0}
        return options

    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="Return 42",
        baseline=settings("before", 12, 4), current=settings("after", 24, 8),
    )
    names = {*tags, "traffic-tags"}
    before, after = [
        {row.fixture_id: row for row in report.requests if row.scenario == "correctness_c1" and row.fixture_id in names}
        for report in (baseline, current)
    ]
    assert before.keys() == after.keys() == names
    for report, rows, score in ((baseline, before, True), (current, after, False)):
        evidence = set(check(report, "correctness").evidence_ids)
        assert all(row.score is score and set(row.check_ids) == set(checks) and row.id in evidence
                   for row in rows.values())
    assert all(before[name].request_hash == after[name].request_hash for name in before)
    assert before["traffic-tags"].workload["rate_rps"] != after["traffic-tags"].workload["rate_rps"]
    (target,) = compare_baseline(current, baseline).baseline["targets"]
    flips = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert {(row["baseline_id"], row["current_id"]) for row in flips if row["scenario"] == "correctness_c1"} == {
        (before[name].id, after[name].id) for name in before
    }


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize(("checks", "measured"), [
    (["generation"], set()),
    (["generation", "access"], {"initial"}),
    (["first_output"], {"warm"}),
    (["first_output", "access"], {"initial", "warm"}),
])
def test_initial_setup_is_excluded_but_access_and_measured_warm_answers_are_compared(
    tmp_path, monkeypatch, checks, measured,
):
    settings = {"checks": checks, "samples": 5}
    baseline, current = saved_pair(tmp_path, monkeypatch, fault_contains="K7P4", baseline=settings, current=settings)
    initial, = [row for row in current.requests if row.scenario == "initial"]
    assert initial.score is False
    (target,) = compare_baseline(current, baseline).baseline["targets"]
    changes = target.get("answer_changes")
    losses = changes["changes"]["correct_to_incorrect"] if changes else []
    expected = {row.id for row in current.requests if row.scenario in measured}
    assert {row["scenario"] for row in losses} == measured
    assert {row["current_id"] for row in losses} == expected
    assert all(row["check"] == ("access" if row["scenario"] == "initial" else "first_output") for row in losses)
    if "warm" in measured:
        warm = {row["current_id"] for row in losses if row["scenario"] == "warm"}
        assert warm <= set(check(current, "first_output").evidence_ids)
        assert initial.id not in check(current, "first_output").evidence_ids


def test_shared_answer_uses_the_check_that_cites_the_request():
    baseline, current = (versioned_report(run) for run in ("baseline", "current"))
    for report in (baseline, current):
        record = answer(report.run_id, 0, report is baseline, check_ids=["access", "first_output"])
        report.requests = [record]
        report.checks += [
            CheckResult(id="access", title="Access", target="local", status="pass", summary=""),
            CheckResult(id="first_output", title="First answer", target="local", status="pass", summary="",
                        evidence_ids=[record.id]),
        ]
    target, = compare_baseline(current, baseline).baseline["targets"]
    loss, = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert loss["check"] == "first_output"
    assert loss["current_id"] == current.requests[0].id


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
    assert quiet["current_id"] == control.id
    assert quiet["check"] == "correctness"


def test_changed_pack_parallelism_pairs_shared_cycles_and_the_serial_control(monkeypatch):
    baseline, current = run_virtual(monkeypatch, replay_pair(concurrency=4))
    assert [sum(record.scenario == "pack_loaded" for record in report.requests)
            for report in (baseline, current)] == [2, 4]

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert target["comparability"] == "comparable"
    assert changes["counts"]["unchanged_correct"] == 3
    assert (changes["unmatched"]["baseline"], changes["unmatched"]["current"]) == (0, 2)


def test_changed_target_model_preserves_answer_changes_and_comparability_limitation():
    current = five_of_six("current", 1)
    current.manifest["config"]["targets"][0]["model"] = "new-model"
    compared = compare_baseline(current, five_of_six("baseline", 0))
    target, = compared.baseline["targets"]
    assert target["comparability"] == "not_comparable"
    assert any(reason["code"] == "target_differs" for reason in target["reason_details"])
    assert target["answer_changes"]["counts"]["incorrect_to_correct"] == 1


def test_summary_omits_answer_changes_for_run_without_a_comparison():
    assert "answer_changes" not in comparison_summary(make_report(count=0))


def test_compare_command_reports_safe_text_and_json_with_original_exit_code(tmp_path, capsys):
    current = write_report(five_of_six("current", 1), tmp_path / "current")
    baseline = write_report(five_of_six("baseline", 0), tmp_path / "baseline")
    args = ["compare", str(current), "--baseline", str(baseline)]
    assert main(args) == 2
    output = capsys.readouterr().out
    assert "Answer changes · 1 correct → incorrect, 1 incorrect → correct, 4 unchanged" in output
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


@pytest.mark.parametrize("votes_kind", [
    "complete", "missing", "duplicate", "unrelated", "wrong-url", "equivalent-url", "wrong-model", "forbidden",
])
def test_saved_judge_scores_require_the_configured_panel(votes_kind, tmp_path):
    judges = [{"name": f"judge-{i}", "url": f"http://localhost:{8001 + i}", "model": f"grader-{i}"}
              for i in range(3)]

    def report(run_id, verdict):
        report = versioned_report(run_id)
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
            elif votes_kind == "equivalent-url":
                votes[0] = votes[0].model_copy(update={"url": judges[0]["url"] + "/v1/chat/completions"})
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


@pytest.mark.parametrize(("complete", "saved", "flips"), [(True, 3, 3), (True, 4, 0), (False, 3, 0)])
def test_journal_drops_only_limit_coverage_without_reconciled_final_accounting(complete, saved, flips):
    baseline, current = (versioned_report(run_id) for run_id in ("baseline", "current"))
    for report in baseline, current:
        report.requests = [answer(report.run_id, i, report is baseline, fixture_id=f"case-{i}") for i in range(3)]
        target_counts = {
            "sent": 3, "budget_counted": 3, "budget_counted_unsent": 0, "budget_exempt": 0,
            "budget_exempt_by_reason": {}, "saved_observations": 3 if report is baseline else saved,
        }
        report.observations["request_counts"] = {
            **target_counts, "available": True, "complete": report is baseline or complete,
            "targets": {"local": target_counts},
        }
    current.observations["evidence_dropped_count"] = 1
    result = answer_changes(
        current.requests, baseline.requests, "local",
        current_context=answer_change_context(current), baseline_context=answer_change_context(baseline),
    )
    assert result["counts"]["correct_to_incorrect"] == flips
    assert result["coverage"]["current"] == ("known" if flips else "unavailable")
    assert result["unmatched"]["reasons"]["unidentified"] == dict.fromkeys(["baseline", "current"], 3 - flips)
