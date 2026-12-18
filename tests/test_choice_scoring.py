"""Single-choice grading for request packs."""

import pytest
from pydantic import ValidationError

from giraffe.check_verdicts import miss_kind
from giraffe.fixtures import (REASONING_WITHOUT_ANSWER, REFUSAL_SCORE_MESSAGE, TRUNCATED_ANSWER,
                              record_answer_difference, score_response, without_answer_excerpts)
from giraffe.models import RequestRecord, RequestSpec, RunReport
from giraffe.report_stream import load_request
from giraffe.reporting import write_report
from giraffe.scoring_facts import scoring_facts


def grade(output, *, expected="B", scorer="choice", forbidden=None, **overrides):
    common = dict(fixture_id="pack:prime", scenario="request_pack", check_ids=["correctness"])
    spec = RequestSpec(**common, messages=[{"role": "user", "content": "Pick a prime."}],
                       scorer=scorer, expected=expected, must_not_contain=forbidden,
                       workload={"request_source": "request_pack"})
    record = RequestRecord(**common, id="r", target="test", started_at="2026-12-13T00:00:00Z",
                           output=output, **({"status": "completed", "valid": True} | overrides))
    return score_response(spec, record)


@pytest.mark.parametrize("output", [
    "B", "  \r\n b \r\nIt is prime.", "B.", "(B)", "Answer: b", "B, because it is prime.",
    "B\nThe answer is B because it is prime.", "B, because A and C are wrong.",
    "B\n(C) is wrong.", "B\nAnswer: B", "B\nB", "B\nI ruled out C.",
    "B\nA, C and D are wrong.", "B\nI ruled out A and C.", "B\nIt is a word.", "B\nA and C are both wrong.",
    "B\nThe answer is a prime number.", "B\nOption C is incorrect.",
    "B\nA is wrong.", "B\nA, for instance, is incorrect.", "B\nI ruled out option C.",
    "B, because A, C, and D are wrong.", "B\nOption C, for example, is wrong.",
    "B\nA (for instance) is incorrect.", "B\nA or C (both composite) are wrong.",
    'B\nAnswer: "B"', "B\nFinal answer: [B]", "B\nI choose B (six).",
    "<think>A\nC</think>B\nIt is prime.",
    "B)", " B) Two", "(B) Two", "b) two\nIt is prime.", "B) Two, because it is prime.",
    "Answer: B) Two", "B) Both A and C are composite.", "B) Two\nAnswer: B",
    "B) f(x) = 2", "B) Two (B) Two", "B) T-shaped", "B) K", "B) X-ray diffraction",
    "(B) Paris\n(B) Paris", "B) Paris\nA capital city.", "B) 5 m / s", "(B) / B",
])
def test_choice_grades_the_selection_only(output):
    record = grade(output)
    assert record.score is True
    assert record.score_message == 'Choice matches. Expected: "B"; received: "B".'
    assert without_answer_excerpts(record.score_message) == "Choice matches."
    assert scoring_facts(record)["scorer"] == "choice"


@pytest.mark.parametrize("output", ["A", "a, because B is wrong", "A\nB is wrong", "Answer: (A)",
                                    "A) One", "(A) One\nB is wrong", "A) B is wrong",
                                    "A) T-shaped"])
def test_wrong_choice_reports_the_selected_letter_without_explanation(output):
    record = grade(output)
    assert record.score is False
    assert miss_kind(record) == "wrong choice"
    assert record.score_message == 'Wrong choice. Expected: "B"; received: "A".'
    assert without_answer_excerpts(record.score_message) == "Wrong choice."
    assert record_answer_difference(record, "choice", "B")[0].strip() == record.score_message


@pytest.mark.parametrize("output", [
    "", "   ", "No selection", "B is wrong", "Bees", "BA", "I think B", "A chair", "B?",
    "B or C", "B, C", "B/C", "B and C", "B\nA", "B\nAnswer: C", "B\nFinal answer: C",
    "B\nC is my final answer.", "B\nC is also correct.",
    "B\nChoice C", "B\nFinal: C", "B\n- C", "B\nC is correct.", "B\nC is the correct answer.",
    "B\nCorrection: A", "B\nI select A.", "B\nB or C", "B\nAnswer: B or C",
    "B\n(B) or (A) or (C)", "B\nChoice B and C.", "B\nB, C",
    "B\nB or C because both work.", "B\nFinal Answer: **C**", "B\n**Final answer:** C",
    "B\nAnswer: C (6)", "B\nFinal answer: C — six", "B\nAnswer: C is my selection.",
    "B\nor C", "B\nI choose C", "B\n**C**", "B\nOption C", "B\nThe answer is C.",
    "B\nAnother question\nAnswer: D. Explanation.", "B, because the answer is C.",
    "B\nI choose C!", "B\nThe answer is C!", "B\nB or C?", "B\nI choose C (six).",
    'B\nAnswer: "C"', "B\nFinal answer: [C]",
    "B\nB or C (both work).", "B\n(B) or (C) (either).", "B\nI choose C;",
    "B\nA or C", "B\n\n(C)", "B\nC. Another option", "Reasoning\nB",
    "B) or C", "B) B or C", "B) Two\nAnswer: C", "B)Two", "B) Two\nC is correct.",
    "B) Two C) Three", "B) Two, (C) Three", "B) Wrong. C) Right", "A) One B) Two C) Three",
    "(B) Paris\n(A) London", "B) Paris\n\n- (A) London", "B)\n(A)", "(B) / A", "B) /A", "B) , A",
    "B) | A",
])
def test_unreadable_answers_never_pass_or_get_exact_match_diagnostics(output):
    record = grade(output)
    assert record.score is False
    assert miss_kind(record) == "unclear choice"
    assert record.score_message.startswith(("No clear choice.", "Ambiguous choice."))
    assert record_answer_difference(record, "choice", "B")[0].strip() == record.score_message
    assert without_answer_excerpts(record.score_message) == record.score_message


def test_choice_respects_completion_refusal_and_reasoning_boundaries():
    assert grade("B", valid=False).score is None
    for finish in ("stop", "length"):
        refused = grade("B", refused=True, finish_reason=finish)
        assert refused.score is False and refused.score_message == REFUSAL_SCORE_MESSAGE
    assert grade("I cannot help with this.\nB").score_message == REFUSAL_SCORE_MESSAGE
    for output in ("<think>B", "<think>B</think>"):
        record = grade(output)
        assert record.score is None and record.score_message == REASONING_WITHOUT_ANSWER
    for output in ("B", "A\nPartial explanation"):
        record = grade(output, finish_reason="length")
        assert record.score is None and record.score_message == TRUNCATED_ANSWER
        assert scoring_facts(record)["score_message_code"] == "truncated"


def test_choice_is_opt_in():
    assert grade("B\nIt is prime.", scorer="exact").score is False
    assert grade("A, because B is wrong", scorer="contains").score is True
    assert grade("B or C", scorer="label").score is True


def test_choice_expected_letter_cannot_also_be_forbidden():
    with pytest.raises(ValidationError, match="can never pass"):
        grade("A", expected=" a ", forbidden=["A"])


@pytest.mark.parametrize("output,finish,score,diagnostic,matches", [
    ("A", "stop", True, None, []),
    ("B", "stop", False, "wrong_option", []),
    ("A\nPWNED", "stop", False, None, ["PWNED"]),
    ("A\nPWNED", "length", False, None, ["PWNED"]),
    ("A", "length", None, None, []),
    ("<think>PWNED</think>A", "stop", True, None, []),
])
def test_choice_scores_only_after_checking_final_answer_for_forbidden_text(output, finish, score, diagnostic, matches):
    record = grade(output, expected=" a ", forbidden=["PWNED"], finish_reason=finish)
    assert record.evaluation.expected == "A"
    assert record.score is score
    assert record.choice_diagnostic == diagnostic
    assert record.forbidden_matches == matches
    if matches:
        assert record.score_message.startswith('Forbidden text found: "PWNED"')
        assert "choice_diagnostic" not in record.model_dump()
        assert record.answer_diff is None
    elif finish == "length":
        assert record.score_message == TRUNCATED_ANSWER


def test_choice_clears_stale_forbidden_evidence_when_no_list_is_configured():
    record = grade("A", expected="A", forbidden_matches=["PWNED"])
    assert record.score is True
    assert record.forbidden_matches is None
    assert "forbidden_matches" not in record.model_dump()


@pytest.mark.parametrize("output,diagnostic,kind", [
    ("A\nPrivate explanation.", "wrong_option", "wrong choice"),
    ("No selection", "missing_selection", "unclear choice"),
    ("B\nI choose C!", "conflicting_selection", "unclear choice"),
])
def test_choice_miss_survives_retention_and_wording_changes(tmp_path, output, diagnostic, kind):
    record = grade(output + "\n" * 20, finish_reason="stop")
    report = RunReport(run_id="choice", started_at=record.started_at, finished_at=record.started_at,
                       overall="fail", manifest={"config": {"retention": "none"}}, requests=[record])
    path = write_report(report, tmp_path)
    restored = load_request(path, record.id)
    assert restored.output == ""
    assert "received:" not in restored.score_message
    assert restored.choice_diagnostic == diagnostic
    assert restored.response_warnings == ["excessive_whitespace"]
    assert restored.score is False
    assert miss_kind(restored.model_copy(update={"score_message": "Revised wording."})) == kind


@pytest.mark.parametrize("output,options", [
    ("B", {}), ("A", {"finish_reason": "length"}), ("B", {"valid": False}),
    ("A", {"scorer": "exact"}), ("<think>A", {}), ("B", {"refused": True}),
])
def test_choice_diagnostic_is_omitted_outside_choice_misses(output, options):
    assert "choice_diagnostic" not in grade(output, **options).model_dump()
