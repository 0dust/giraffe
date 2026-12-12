"""Single-choice grading for request packs."""

import pytest

from giraffe.check_verdicts import miss_kind
from giraffe.fixtures import (REASONING_WITHOUT_ANSWER, REFUSAL_SCORE_MESSAGE, TRUNCATED_ANSWER,
                              record_answer_difference, score_response, without_answer_excerpts)
from giraffe.models import RequestRecord, RequestSpec
from giraffe.scoring_facts import scoring_facts


def grade(output, *, expected="B", scorer="choice", **overrides):
    common = dict(fixture_id="pack:prime", scenario="request_pack", check_ids=["correctness"])
    spec = RequestSpec(**common, messages=[{"role": "user", "content": "Pick a prime."}],
                       scorer=scorer, expected=expected, workload={"request_source": "request_pack"})
    record = RequestRecord(**common, id="r", target="test", started_at="2026-12-13T00:00:00Z",
                           output=output, **({"status": "completed", "valid": True} | overrides))
    return score_response(spec, record)


@pytest.mark.parametrize("output", [
    "B", "  \r\n b \r\nIt is prime.", "B.", "(B)", "Answer: b", "B, because it is prime.",
    "B\nThe answer is B because it is prime.", "B, because A and C are wrong.",
    "B\n(C) is wrong.", "B\nAnswer: B", "B\nB", "B\nI ruled out C.",
    "B\nA, C and D are wrong.", "B\nI ruled out A and C.", "B\nIt is a word.", "B\nA and C are both wrong.",
    "B\nThe answer is a prime number.", "B\nOption C is incorrect.",
    "B\nA is wrong.", "B\nI ruled out option C.", "<think>A\nC</think>B\nIt is prime.",
])
def test_choice_grades_the_selection_only(output):
    record = grade(output)
    assert record.score is True
    assert record.score_message == 'Choice matches. Expected: "B"; received: "B".'
    assert without_answer_excerpts(record.score_message) == "Choice matches."
    assert scoring_facts(record)["scorer"] == "choice"


@pytest.mark.parametrize("output", ["A", "a, because B is wrong", "A\nB is wrong", "Answer: (A)"])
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
    "B\nA or C", "B\n\n(C)", "B\nC. Another option", "Reasoning\nB",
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
