"""Which questions changed grade between two saved runs."""

import json

import pytest

from giraffe.answer_changes import GAINED, LOST, describe_answer_changes, split_p_value
from giraffe.judging import aggregate_votes
from giraffe.models import CheckResult, JudgeVote, RunConfig
from giraffe.reporting import compare_baseline, comparison_summary
from giraffe.request_pack import pack_identity, pack_specs
from giraffe.runner import run_suite
from tests.answer_change_runs import (
    answer, attempts, changed_attempts, changes_between, five_of_six, graded, linked, question_spec, questions,
    reasons, recorded, reloaded, unmatched, versioned_report,
)
from tests.test_judging import response, transport
from tests.test_reporting import make_report
from tests.test_request_pack import case
from tests.virtual_clock import run_virtual


def test_equal_scores_show_both_changed_questions_without_changing_the_verdict(tmp_path):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    compared = compare_baseline(current, baseline)
    target, = compared.baseline["targets"]
    row, = [row for row in target["comparisons"] if (row["check"], row["metric"]) == ("correctness", "correctness_rate")]
    assert row["baseline"] == row["current"] == 5 / 6
    assert compared.overall == target["status"] == "inconclusive"
    assert compared.checks[0] == current.checks[0]

    changes = target["answer_changes"]
    assert questions(changes) == (1, 1, 0, 4, 0)
    assert linked(changes, LOST) == {("baseline-1-0", "current-1-0")}
    assert linked(changes, GAINED) == {("baseline-0-0", "current-0-0")}
    assert "Private" not in json.dumps(changes)
    assert reloaded(compared, tmp_path).baseline["targets"][0]["answer_changes"] == changes
    assert "answer_changes" not in comparison_summary(make_report(count=0))


@pytest.mark.parametrize("before, after, counts, fractions", [
    pytest.param("11", "00", (1, 0, 0, 0, 0), ("2/2", "0/2"), id="lost"),
    pytest.param("11", "10", (1, 0, 0, 0, 0), ("2/2", "1/2"), id="lost-on-one-attempt"),
    pytest.param("01", "11", (0, 1, 0, 0, 0), ("1/2", "2/2"), id="gained"),
    pytest.param("10", "01", (0, 0, 1, 0, 0), ("1/2", "1/2"), id="mixed"),
    pytest.param("10", "10", (0, 0, 0, 1, 0), None, id="unchanged"),
])
def test_a_question_counts_once_in_one_direction(before, after, counts, fractions):
    changes = changes_between(graded("current", after), graded("baseline", before))
    assert questions(changes) == counts
    assert changes["attempts"]["paired"] == 2
    if fractions:
        question, = [question for rows in changes["changes"].values() for question in rows]
        assert fractions == tuple(f"{question[side]['correct']}/{question[side]['total']}"
                                  for side in ("baseline", "current"))
        assert len(question["attempts"]) == sum(old != new for old, new in zip(before, after, strict=True))
    if counts[2]:
        assert "1 mixed" in describe_answer_changes(changes)["headline"]


TOO_FEW = "Too few changed questions to rule out random variation."


@pytest.mark.parametrize("before, after, text", [
    pytest.param(["1"] * 4, ["1"] * 4, "", id="nothing-changed"),
    pytest.param(["1"] * 5, ["0"] * 5, TOO_FEW, id="too-few-to-tell"),
    pytest.param(["1"] * 6, ["0"] * 6, "More questions were lost than random variation would usually explain "
                 "(6 lost, 0 gained).", id="lost"),
    pytest.param(["0"] * 12 + ["1"], ["1"] * 12 + ["0"], "More questions were gained than random variation would "
                 "usually explain (12 gained, 1 lost).", id="gained"),
    pytest.param(["1"] * 20 + ["0"] * 16, ["0"] * 20 + ["1"] * 16,
                 "Random variation could explain this split (20 lost, 16 gained).", id="could-be-chance"),
    pytest.param(["1" * 80], ["1" + "0" * 79], "", id="repeats-speak-for-themselves"),
    pytest.param(["11"], ["00"], TOO_FEW, id="two-attempts"),
    pytest.param(["1", "10"], ["0", "01"], TOO_FEW, id="mixed-is-not-a-side"),
    pytest.param(["111"] * 6, ["000"] * 6, "More questions were lost than random variation would usually explain "
                 "(6 lost, 0 gained).", id="clear-split-with-repeats"),
])
def test_chance_line(before, after, text):
    changes = changes_between(graded("current", *after), graded("baseline", *before))
    assert describe_answer_changes(changes)["chance_text"] == text


def test_split_p_value_is_an_exact_two_sided_sign_test():
    assert split_p_value(0, 0) is None
    assert split_p_value(5, 0) == 0.0625
    assert split_p_value(6, 0) == split_p_value(0, 6) == 0.03125
    assert split_p_value(3, 3) == 1.0


@pytest.mark.parametrize("change, reason", [
    ({"question": "a" * 32 + "\nThe same final line."}, "question_changed"),
    ({"expected": "Different expected"}, "question_changed"),
    ({"must_not_contain": ["Different forbidden text"]}, "question_changed"),
    ({"fixture_id": "other"}, "only_in_one_run"),
    ({"scenario": "cold"}, "only_in_one_run"),
])
def test_different_questions_and_scenarios_never_pair(change, reason):
    options = {"question": "b" * 32 + "\nThe same final line.", "must_not_contain": ["Private forbidden"]}
    changes = changes_between(versioned_report("current", [answer("current", 0, False, **options | change)]),
                              versioned_report("baseline", [answer("baseline", 0, True, **options)]))
    assert changes["attempts"]["paired"] == 0
    assert reasons(changes) == {reason: (1, 1)}


@pytest.mark.parametrize("details", [
    {"status": "failed", "valid": False}, {"valid": False}, {"evaluation_error": "schema_recursion"}, {"score": None},
])
def test_a_missing_grade_is_unscored(details):
    current, baseline = five_of_six("current", None), five_of_six("baseline", None)
    current.requests[1] = current.requests[1].model_copy(update={**{"score": False}, **details})
    assert questions(changes_between(current, baseline)) == (0, 0, 0, 5, 1)


def test_forbidden_text_alone_is_graded_and_ungraded_work_is_not():
    checked = question_spec(scorer="none", expected=None, must_not_contain=["Private forbidden"])
    unchecked = question_spec(scorer="none", expected=None, fixture_id="ungraded")

    def report(run_id, output):
        return versioned_report(run_id, [recorded(run_id, 0, checked, output), recorded(run_id, 1, unchecked, output)])

    changes = changes_between(report("current", "Has Private forbidden"), report("baseline", "Clean"))
    assert questions(changes) == (1, 0, 0, 0, 0)
    assert changes["scorable"] == {"baseline": 1, "current": 1}


def test_a_request_that_failed_before_grading_still_counts_as_an_attempt():
    current, baseline = five_of_six("current", None), five_of_six("baseline", None)
    failed = {"status": "failed", "valid": False, "score": None, "evaluation": None, "question_version": None}
    current.requests[1] = current.requests[1].model_copy(update=failed)
    changes = changes_between(current, baseline)
    assert changes["scorable"]["current"] == 6 and changes["coverage"]["current"] == "known"
    assert unmatched(changes) == (1, 1)

    # Older reports did not record whether such a request asked for a grade.
    current.requests[1].answer_checked = None
    current.requests[1].response_constraints_sha256 = None
    changes = changes_between(current, baseline)
    assert changes["scorable"]["current"] == 5 and changes["coverage"]["current"] == "unavailable"


def test_interchangeable_repeats_pair_only_when_one_side_agrees():
    def report(run_id, grades):
        return versioned_report(run_id, [answer(run_id, index, grade == "1") for index, grade in enumerate(grades)])

    current, baseline = report("current", "1110"), report("baseline", "1111")
    changes = changes_between(current, baseline)
    assert attempts(changes) == (1, 0, 3, 0)
    assert reasons(changes) == {}
    assert changed_attempts(changes)[0]["representative"] is True
    current.requests.reverse()
    baseline.requests.reverse()
    assert changes_between(current, baseline) == changes
    for ambiguous in ("11110", "11", "11111"):
        changes = changes_between(current, report("baseline", ambiguous))
        assert reasons(changes) == {"repeated_unpaired": (len(ambiguous), 4)}


def test_leftover_repeats_withhold_the_chance_line():
    def report(run_id, repeats, grade):
        return versioned_report(run_id, [answer(run_id, f"{number}-{index}", grade, fixture_id=f"question-{number}")
                                         for number in range(6) for index in range(repeats)])

    current = report("current", 1, False)
    assert "More questions were lost" in describe_answer_changes(
        changes_between(current, report("baseline", 1, True)))["chance_text"]
    changes = changes_between(current, report("baseline", 2, True))
    assert questions(changes)[0] == 6 and reasons(changes) == {"extra_repeats": (6, 0)}
    assert describe_answer_changes(changes)["chance_text"] == ""


def test_targets_are_separate_and_probes_are_excluded():
    probes = [
        {"identity": "team-a"}, {"intentional": True}, {"scenario": "client_cancel"}, {"scenario": "recovery_prime"},
        {"scenario": "consistency_c1_short", "check_ids": ["consistency"],
         "workload": {"logprobs": True, "phase": "priming"}},
    ]
    reports = []
    for run_id, correct in (("baseline", True), ("current", False)):
        report = versioned_report(run_id, [answer(run_id, 0, correct), answer(run_id, 1, False, fixture_id="other")])
        targets = report.manifest["config"]["targets"]
        targets.append({**targets[0], "name": "other"})
        report.requests[1].target = "other"
        report.requests += [answer(run_id, index, correct).model_copy(update=details)
                            for index, details in enumerate(probes, start=2)]
        reports.append(report)
    baseline, current = reports
    local, other = (entry["answer_changes"] for entry in compare_baseline(current, baseline).baseline["targets"])
    assert local["scorable"] == other["scorable"] == {"baseline": 1, "current": 1}
    assert questions(local) == (1, 0, 0, 0, 0)
    assert questions(other) == (0, 0, 0, 1, 0)


@pytest.mark.parametrize("change", ["irrelevant", "choice", "older-report"])
def test_only_questions_graded_under_other_rules_are_withheld(change):
    choice = question_spec("A) One\nB) Two", "B", fixture_id="choice", scorer="choice")
    baseline, current = (versioned_report(run_id, [recorded(run_id, 0, choice, "B) Two"), answer(run_id, 1, correct)])
                         for run_id, correct in (("baseline", True), ("current", False)))
    if change == "older-report":
        del baseline.manifest["grading_versions"]
    else:
        baseline.manifest["grading_versions"]["json" if change == "irrelevant" else "choice"] += 1
    changes = changes_between(current, baseline)
    assert (questions(changes), reasons(changes)) == {
        "irrelevant": ((1, 0, 0, 1, 0), {}),
        "choice": ((1, 0, 0, 0, 0), {"grading_changed": (1, 1)}),
        "older-report": ((0, 0, 0, 0, 0), {"missing_identity": (2, 0), "only_in_one_run": (0, 2)}),
    }[change]


@pytest.mark.parametrize("complete, lost", [(True, 3), (False, 0)])
def test_lost_records_withhold_interchangeable_repeats(complete, lost):
    reports = []
    for run_id, correct in (("baseline", True), ("current", False)):
        report = versioned_report(run_id, [answer(run_id, i, correct, fixture_id=f"case-{i}") for i in range(3)])
        report.observations["request_counts"] = {"complete": complete or correct}
        reports.append(report)
    baseline, current = reports
    current.observations["evidence_dropped_count"] = 1
    changes = changes_between(current, baseline)
    assert questions(changes)[0] == lost
    assert changes["coverage"]["current"] == ("known" if complete else "unavailable")
    assert changes["counts"]["not_fully_compared"] == 3 - lost
    assert reasons(changes) == ({} if complete else {"repeated_unpaired": (3, 3)})


def judged_report(run_id, verdict, *, model="grader", observed=None, forbidden=False, settled=True, **settings):
    url = settings.pop("url", "http://localhost:8001")
    report = versioned_report(run_id)
    config = RunConfig.model_validate({
        **report.manifest["config"], "request_source": "request_pack",
        "request_pack": {"version": 1, "cases": [
            {"fixture_id": "exact", "scorer": "exact", "expected": "Private expected",
             "messages": [{"role": "user", "content": "Private exact question"}]},
            {"fixture_id": "judged", "scorer": "judge", "expected": "Private reference", "rubric": "Private rubric",
             "must_not_contain": ["Private forbidden"], "messages": [{"role": "user", "content": "Private question"}]},
        ]},
        "judging": {"judges": [{"name": "judge", "url": url, "model": model}], **settings},
    })
    report.manifest.update(config=config.model_dump(), request_pack=pack_identity(config))
    exact, judged = pack_specs(config)
    report.requests = [recorded(run_id, 0, exact, exact.expected if verdict else "Private received"),
                       recorded(run_id, 1, judged, "Private forbidden" if forbidden else "Private reply")]
    if settled and not forbidden:
        report.requests[1].score = verdict
        report.requests[1].judgement, _ = aggregate_votes([JudgeVote(
            judge="judge", url=url, model=model, observed_model=observed, status="completed", verdict=verdict)])
    return report


@pytest.mark.parametrize("options, judged", [
    pytest.param({"observed": "served-a"}, "lost", id="same-judge"),
    pytest.param({"model": "other-grader"}, "withheld", id="other-judge"),
    pytest.param({"observed": "served-b"}, "withheld", id="other-served-model"),
    pytest.param({}, "lost", id="served-model-unreported"),
    pytest.param({"concurrency": 3, "request_timeout_seconds": 60, "max_duration_seconds": 400, "ca_bundle": "ca.pem"},
                 "lost", id="judge-transport"),
    pytest.param({"max_output_tokens": 512}, "withheld", id="judge-output-cap"),
    pytest.param({"url": "http://localhost:8001/v1/chat/completions"}, "lost", id="equivalent-url"),
    pytest.param({"settled": False}, "unscored", id="unsettled"),
    pytest.param({"forbidden": True}, "lost", id="forbidden-text-needs-no-judge"),
])
def test_judged_answers_pair_only_under_the_same_judging_rules(options, judged):
    changes = changes_between(judged_report("current", False, **options),
                              judged_report("baseline", True, observed="served-a"))
    assert questions(changes) == (1 + (judged == "lost"), 0, 0, 0, judged == "unscored")
    assert reasons(changes) == ({"grading_changed": (1, 1)} if judged == "withheld" else {})
    # Another configured judge is another task. The same judge served by another model leaves a gap.
    assert changes["counts"]["not_fully_compared"] == (options == {"observed": "served-b"})


def test_judging_rules_include_the_credential_that_was_sent(tmp_path, monkeypatch):
    for key in ("TEST_PANEL_A", "TEST_PANEL_B", "TEST_PANEL_DEFAULT"):
        monkeypatch.setenv(key, f"synthetic-{key}")

    def respond(request):
        if request.url.host == "target":
            return response("A")
        return response(json.dumps({"verdict": request.headers["authorization"] == "synthetic-TEST_PANEL_B",
                                    "reason": "Test vote"}))

    transport(monkeypatch, respond)

    def run(label, headers):
        report = run_virtual(monkeypatch, run_suite(RunConfig(
            targets=[{"name": "local", "url": "http://target", "model": "candidate"}],
            checks=["correctness"], request_source="request_pack", concurrency=1, stream=False, max_memory_mb=0,
            request_pack={"version": 1, "cases": [case(scorer="judge")]},
            judging={"judges": [{"name": "judge", "url": "http://judge", "model": "grader",
                                 "api_key_env": "TEST_PANEL_DEFAULT", "headers_env": headers}]},
        )))
        return reloaded(report, tmp_path / label)

    # The transport sends the last spelling of a repeated header.
    baseline = run("baseline", {"Authorization": "TEST_PANEL_A", "authorization": "TEST_PANEL_B"})
    same = run("same", {"Authorization": "TEST_PANEL_B"})
    other = run("other", {"authorization": "TEST_PANEL_B", "Authorization": "TEST_PANEL_A"})
    assert attempts(changes_between(same, baseline)) == (0, 0, 2, 0)
    assert reasons(changes_between(other, baseline)) == {"grading_changed": (2, 2)}


def test_a_shared_answer_names_the_check_that_cites_it():
    baseline, current = (versioned_report(run_id, [answer(run_id, 0, correct, check_ids=["access", "first_output"])])
                         for run_id, correct in (("baseline", True), ("current", False)))
    for report in (baseline, current):
        report.checks.append(CheckResult(id="first_output", title="First answer", target="local", status="pass",
                                         summary="", evidence_ids=[report.requests[0].id]))
    attempt, = changed_attempts(changes_between(current, baseline))
    assert attempt["check"] == "first_output"


def test_another_model_keeps_answer_changes_beside_the_comparability_limit():
    current = five_of_six("current", 1)
    current.manifest["config"]["targets"][0]["model"] = "new-model"
    target, = compare_baseline(current, five_of_six("baseline", 0)).baseline["targets"]
    assert target["comparability"] == "not_comparable"
    assert questions(target["answer_changes"]) == (1, 1, 0, 4, 0)
