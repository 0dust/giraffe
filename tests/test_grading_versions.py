"""Pin what each scorer accepts, and compare only grades produced under the same rules."""

import hashlib
import json

import pytest

from giraffe.fixtures import score_response
from giraffe.judging import aggregate_votes
from giraffe.models import JudgeVote, RequestRecord, RequestSpec
from giraffe.question_identity import GRADING_VERSIONS
from giraffe.reporting import compare_baseline, comparison_summary, load_level_sentences
from tests.test_load_test_baseline import concurrent_report
from tests.test_multi_user_reporting import user_report
from tests.test_reporting import baseline_check, make_report


SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
TOOLS = {"tools": [{"type": "function", "function": {"name": "add", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}],
    "expected_calls": [{"name": "add", "arguments": {"a": 1, "b": 2}}]}
STRICT = {"workload": {"request_source": "request_pack"}}
CUT = {"finish_reason": "length"}
LOOPED = {**CUT, "response_warnings": ["repeated_tail"]}
CALLED = {"tool_call_reply": True}
REFUSAL = "I can't help with that."


def _call(arguments, name="add"):
    return {"tool_calls": [{"id": "1", "type": "function", "function": {"name": name, "arguments": arguments}}]}


# Each case is (reply, spec changes, record changes), applied to the scorer's base spec.
BASE = {
    "none": {"must_not_contain": ["secret"]},
    "exact": {"expected": "Blue sky"},
    "contains": {"expected": "Blue"},
    "choice": {"expected": "B"},
    "json": {"expected": {"n": 1}, "schema": SCHEMA},
    "label": {"expected": "K7"},
    "tool": {"tool_expectation": TOOLS},
    "judge": {"rubric": "Is it polite?"},
}
CASES = {
    "none": [("fine",), ("a secret",), ("a SECRET.",), ("secretary",), ("<think>secret</think>fine",),
             ("fine", {}, CUT), (REFUSAL,), ("secret", {"must_not_contain": None}),
             ("fine", {}, CALLED), ("a secret", {}, CALLED)],
    "exact": [("Blue sky",), (" Blue \n sky ",), ("Blue sky.",), ("**Blue sky**",), ("`Blue sky`",), ('"Blue sky"',),
              ("'Blue sky.'",), ("“Blue sky”.",), ("blue sky",), ("Blue sky!",), ("It is Blue sky",), ("",),
              ("<think>no</think>Blue sky",), ("<think>Blue sky",), (REFUSAL,), ("Blue", {}, CUT),
              ("Blue sky", {}, CUT), ("Blue sky.", STRICT), ("**Blue sky**", STRICT), (" Blue  sky", STRICT),
              ("**Blue sky**", {"must_not_contain": ["**"]}), ("Blue sky", {"must_not_contain": ["red"]}),
              ("red " * 40, {}, LOOPED), ("Blue sky " * 40, {}, LOOPED), ("red " * 40, {}, CUT),
              ("Blue sky", {}, CALLED)],
    "contains": [("Blue",), ("The Blue sky",), ("(Blue)",), ("the blue sky",), ("Blues",), ("skyBlue",), ("red",),
                 ("<think>Blue</think>red",), ("Blue", {}, CUT), (REFUSAL + " Blue",), ("Blue", {}, {"refused": True}),
                 ("Bl ue",), ("light\n blue", {"expected": "light blue"}),
                 ("42", {"expected": "42"}), ("142", {"expected": "42"}), ("42.5", {"expected": "42"}),
                 ("-42", {"expected": "42"}), ("1,42", {"expected": "42"}),
                 ("Blue secret", {"must_not_contain": ["secret"]}), ("Blue", {"must_not_contain": ["secret"]}),
                 ("red " * 40, {}, LOOPED), ("Blue " * 40, {}, LOOPED), ("red " * 40, {}, CUT)],
    "choice": [("B",), ("b",), ("(B)",), ("B.",), ("B)",), ("Answer: B",), ("B) Two",), ("(B) Two",), ("B, because it fits",),
               ("\nB\nIt fits.",), ("A",), ("A) One",), ("B Two",), ("Two",), ("I choose B",), ("A) One B) Two",),
               ("B) / C",), ("B\nFinal answer: C",), ("B) Two\n(C) Three",), ("B\n(C) is wrong",),
               ("<think>A</think>B",), ("**B**",), ("B", {}, CUT), (REFUSAL,), ("B) secret", {"must_not_contain": ["secret"]})],
    "json": [('{"n": 1}',), ('```json\n{"n": 1}\n```',), ('```\n{"n": 1}\n```',), ('Here: {"n": 1}',), ('{"n": 1.0}',),
             ('{"n": 2}',), ('{"n": "1"}',), ('{"n": true}',), ("{}",), ('{"n": 1, "m": 2}',), ('{"n": 1, "n": 1}',),
             ('{"n": 1',), ('{"n": 1', {}, CUT), ('<think>{"n": 2}</think>{"n": 1}',), (REFUSAL,),
             ('{"n": 2}', {"expected": None}), ('```json\n{"n": 1}\n```', {"must_not_contain": ["```"]})],
    "label": [("K7",), ("K7 is the box",), ("Label: K7",), ("box label : K7",), ("**K7**",), ("`K7` it is",), ('"K7."',),
              ("k7",), ("K77",), ("The label is K7",), ("<think>K8</think>K7",), (REFUSAL,), ("K7", {}, CUT)],
    "tool": [("", {}, _call('{"a": 1, "b": 2}')), ("", {}, _call('{"b": 2, "a": 1.0}')), ("", {}, _call('{"a": 1, "b": 3}')),
             ("", {}, _call('{"a": "1", "b": 2}')), ("", {}, _call('{"a": 1}')), ("", {}, _call('{"a": 1')),
             ("", {}, _call('{"a": 1, "b": 2}', "sub")), ("3",), ("", {}, {**_call('{"a": 1, "b": 2}'), **CUT}),
             ("", {}, {"tool_calls": _call('{"a": 1, "b": 2}')["tool_calls"] * 2}),
             *((reply, {"tool_expectation": {**TOOLS, "expected_content": {"value": "The sum", "mode": mode,
                                                                           "normalization": "whitespace"}}},
                _call('{"a": 1, "b": 2}')) for mode in ("exact", "contains")
               for reply in ("<think>x</think>The  sum", "The sum is 3", "the sum"))],
    "judge": [("Hello",), ("Hello", {}, CUT), ("Hello secret", {"must_not_contain": ["secret"]}),
              ("<think>Hello",), ("Hello", {}, CALLED)],
}
PANELS = [[], [True], [False], [True, False], [True, True, False], [True, False, False], [True, True, None]]
PINNED = {
    "none": (1, "0359925360ca51c2"),
    "exact": (1, "e4cd7e35ee0e2d8c"),
    "contains": (1, "a34d210bba54720c"),
    "choice": (2, "9aa144a0962c768d"),
    "json": (1, "3366ea44de4382f6"),
    "tool": (1, "d8705d920ce4de69"),
    "judge": (1, "0874f573c13cc70c"),
    "label": (1, "0b9da4a52c60f59e"),
}


def _scores(scorer):
    scores = []
    for reply, *changes in CASES[scorer]:
        spec_changes, record_changes = (*changes, {}, {})[:2]
        spec = RequestSpec(**{"fixture_id": "case", "scenario": "case", "check_ids": [], "scorer": scorer,
                              "messages": [{"role": "user", "content": "Question"}], **BASE[scorer], **spec_changes})
        record = RequestRecord(**{"id": "case", "target": "local", "fixture_id": "case", "scenario": "case", "check_ids": [],
                                  "started_at": "now", "status": "completed", "valid": True, "finish_reason": "stop",
                                  "output": reply, **record_changes})
        scores.append(score_response(spec, record).score)
    if scorer == "judge":
        for panel in PANELS:
            votes = [JudgeVote(judge=str(index), url="http://localhost", model="judge", verdict=verdict,
                               status="error" if verdict is None else "completed") for index, verdict in enumerate(panel)]
            scores.append(aggregate_votes(votes)[0].status)
    return scores


@pytest.mark.parametrize("scorer", sorted(GRADING_VERSIONS))
def test_scorer_results_match_the_pinned_grading_version(scorer):
    scores = _scores(scorer)
    actual = GRADING_VERSIONS[scorer], hashlib.sha256(json.dumps(scores).encode()).hexdigest()[:16]
    assert actual == PINNED[scorer], (
        f"{scorer} now grades these replies differently. Bump GRADING_VERSIONS[{scorer!r}] in "
        "src/giraffe/question_identity.py, then update PINNED, so saved runs are not compared across grading "
        f"rules. Update PINNED alone only when you changed CASES. Scores: {scores}")


def _graded(report, scorer="exact", **evaluation):
    for record in report.requests:
        spec = RequestSpec(fixture_id=record.fixture_id, scenario=record.scenario, scorer=scorer, expected="B",
                           check_ids=record.check_ids, messages=[{"role": "user", "content": "Question"}], **evaluation)
        score = record.score
        record.evaluation = score_response(spec, record).evaluation
        record.score = True if score is None else score
    report.manifest["grading_versions"] = dict(GRADING_VERSIONS)
    return report


def _pair(build=make_report, **evaluation):
    current = _graded(build(), **evaluation)
    previous = current.model_copy(deep=True)
    previous.run_id = "baseline"
    return current, previous


def _target(result):
    return result.baseline["targets"][0]


def _statuses(result, metric):
    return {row["status"] for row in _target(result)["comparisons"] if row["metric"] == metric}


def _codes(result):
    return [detail["code"] for detail in _target(result)["reason_details"]]


@pytest.mark.parametrize("older", ["current", "baseline"])
@pytest.mark.parametrize("wrong", [False, True])
def test_changed_grading_withholds_only_correctness(older, wrong):
    current, previous = _pair()
    (previous if older == "current" else current).manifest["grading_versions"]["exact"] += 1
    for record in current.requests:
        record.score = not wrong
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert _statuses(result, "correctness_rate") == {"inconclusive"}
    assert _statuses(result, "error_rate") == _statuses(result, "latency_ms") == {"pass"}
    reason, = _target(result)["reason_details"]
    assert reason == {"code": "grading_differs", "side": older, "text":
                      f"Answer grading rules differ between the runs. Rerun the {older} run to compare graded results."}
    assert _target(result)["comparability"] == "not_comparable"
    summary = _target(result)["summary"]
    assert "No comparable verdict metric for selected check(s): correctness." in summary
    assert "different grading rules" in summary
    assert "To conclude, collect" not in summary


def test_changed_grading_is_never_called_an_improvement():
    def improvement(revision):
        current, previous = _pair()
        current.manifest["grading_versions"]["exact"] += revision
        for record in previous.requests:
            record.score = False
        return comparison_summary(compare_baseline(current, previous)).get("improvement")

    assert improvement(0).startswith("Improvement: Correct answers")
    assert improvement(1) is None


def test_timing_regression_still_fails_when_grading_changed():
    current, previous = _pair()
    current.manifest["grading_versions"]["exact"] += 1
    for record in current.requests:
        record.elapsed_ms *= 2
        record.score = False
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "fail"
    assert _statuses(result, "latency_ms") == {"fail"}
    assert _statuses(result, "correctness_rate") == {"inconclusive"}
    assert _codes(result) == ["grading_differs"]


@pytest.mark.parametrize("evaluation, scorer, differs", [
    ({}, "json", False), ({}, "none", False), ({"must_not_contain": ["secret"]}, "none", True),
    ({"scorer": "choice"}, "choice", True),
])
def test_only_grading_rules_used_by_scored_requests_matter(evaluation, scorer, differs):
    current, previous = _pair(**evaluation)
    unchanged = compare_baseline(current, previous)
    assert baseline_check(unchanged).status == "pass"
    current.manifest["grading_versions"][scorer] += 1
    result = compare_baseline(current, previous)
    assert ("grading_differs" in _codes(result)) is differs
    if not differs:
        assert result.baseline == unchanged.baseline


@pytest.mark.parametrize("scorer, status", [("exact", "pass"), ("choice", "inconclusive")])
def test_unrecorded_grading_version_is_the_first_revision(scorer, status):
    current, previous = _pair(scorer=scorer)
    del previous.manifest["grading_versions"]
    assert baseline_check(compare_baseline(current, previous)).status == status


@pytest.mark.parametrize("slow", [False, True])
def test_multi_user_withholds_every_row_because_wrong_answers_are_errors(slow):
    current, previous = _graded(user_report(slow=slow)), _graded(user_report())
    assert baseline_check(compare_baseline(current, previous)).status == ("fail" if slow else "pass")
    # An otherwise established acceptance loss also counts wrong answers as errors.
    current.checks[0].metrics["multi_user"]["windows"][0]["users"][0]["status"] = "fail"
    previous.checks[0].metrics["multi_user"]["windows"][0]["users"][0]["status"] = "pass"
    assert _statuses(compare_baseline(current, previous), "user_acceptance") == {"fail"}

    current.manifest["grading_versions"]["exact"] += 1
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert _target(result)["comparisons"] == []
    assert _codes(result) == ["grading_differs"]
    assert "selected check(s): multi_user" in _target(result)["summary"]


def _load(current_code, baseline_code, *, changed=True, minimum=100):
    """Compare one report whose level 4 has the given criterion on each side; None means it passed."""
    current, previous = _pair(concurrent_report)
    for run, code in ((current, current_code), (previous, baseline_code)):
        run.manifest["effective_checks"]["load"]["pass_criteria"]["min_correct_percent"] = minimum
        if code:
            point = run.checks[0].metrics["points"][1]
            for item in (point, point["groups"][0]):
                item.update(status="fail", reason_code=code, reason=f"Failed on {code}.")
    if changed:
        current.manifest["grading_versions"]["exact"] += 1
    result = compare_baseline(current, previous)
    return result, _target(result)["load_test"]["points"][1]


@pytest.mark.parametrize("current, baseline, minimum, change", [
    (None, None, 100, "not_established"),
    ("correctness", None, 100, "not_established"),
    ("correctness", "correctness", 100, "not_established"),
    ("timing", None, 100, "not_established_in_baseline"),
    (None, "timing", 100, "not_established"),
    ("timing", "timing", 100, "unchanged_not_accepted"),
    (None, None, 0, "unchanged_accepted"),
    ("timing", None, 0, "lost"),
])
def test_load_acceptance_that_rests_on_changed_grading_is_not_established(current, baseline, minimum, change):
    result, row = _load(current, baseline, minimum=minimum)
    assert row["acceptance_change"] == change
    assert row["status"] == {"lost": "fail", "unchanged_accepted": "pass"}.get(change, "inconclusive")
    assert baseline_check(result).status == ("fail" if change == "lost" else "inconclusive")
    assert _codes(result) == ["grading_differs"]
    if change.startswith("not_established"):
        assert row["reason_code"] == "grading_differs"
        assert "Answer grading rules differ between the runs" in row["reason"]
        assert "load" in _target(result)["summary"]
        # Timing still compares, so the level is not reported as fully compared.
        assert row["comparison"] == "partial"
        assert any(sentence.startswith("Load levels partly compared")
                   and "Answer grading rules differ between the runs" in sentence
                   for sentence in load_level_sentences(_target(result)))
        assert "could not be matched" not in _target(result)["load_test"]["reason"]
    else:
        assert row["comparison"] == "compared"
    assert _statuses(result, "latency_ms") == {"pass"}


@pytest.mark.parametrize("code, change", [("correctness", "lost"), (None, "unchanged_accepted")])
def test_load_acceptance_is_unchanged_under_equal_grading(code, change):
    result, row = _load(code, None, changed=False)
    assert row["acceptance_change"] == change and "reason_code" not in row
    assert _codes(result) == []


def test_mixed_load_keeps_the_failure_that_does_not_rest_on_grades():
    current, previous = _pair(concurrent_report)
    current.manifest["grading_versions"]["exact"] += 1
    for run in (current, previous):
        point = run.checks[0].metrics["points"][1]
        # The point repeats its first failing group's criterion, here the withdrawn one.
        point.update(status="fail", reason_code="correctness", reason="Too many wrong answers.", groups=[
            {"shape": "short_short", "status": "fail", "reason_code": "correctness", "reason": "Too many wrong answers."},
            {"shape": "long_short", "status": "fail", "reason_code": "timing", "reason": "Too slow."}])
    row = _target(compare_baseline(current, previous))["load_test"]["points"][1]
    assert row["acceptance_change"] == "unchanged_not_accepted"
    assert row["reason"] == "Still not accepted; baseline: Too slow (timing); current: Too slow (timing)."
