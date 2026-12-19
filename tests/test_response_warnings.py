"""Response warnings describe final text independently of any answer check."""

import pytest

from giraffe.fixtures import score_response
from giraffe.models import RequestRecord, RequestSpec
from tests.test_fixtures import record


def _spec(**options):
    return RequestSpec(fixture_id="text", scenario="generation", check_ids=["generation"],
                       messages=[{"role": "user", "content": "Write a paragraph."}], **options)


@pytest.mark.parametrize("tail", [
    "abcdefgh" * 8,
    "Ottawa.\n" * 8,
    ("abc" + "-" * 64) * 8,
    "a" * 64,
    "渥太华。" * 16,
    "K7P4, 1, 2, 3, " + "123, 124, " * 50,
    ("a" * 255 + "b") * 8,
    "Ottawa is the capital.\n" * 30 + "Ottawa is ",
])
def test_repeated_suffix_can_end_mid_phrase(tail):
    spec = _spec()
    original = record(spec, "Answer.\n" + tail, finish_reason="length")
    result = score_response(spec, original)
    assert result.response_warnings == ["repeated_tail"]
    assert result.score is None
    assert result.valid and result.finish_reason == "length"
    assert original.response_warnings == []


@pytest.mark.parametrize("padding,expected", [
    (" ", ["repeated_tail"]),
    ("\n" * 20, ["repeated_tail", "excessive_whitespace"]),
])
def test_padding_after_the_eighth_line_preserves_its_last_newline(padding, expected):
    spec = _spec()
    answer = "Conclusion: " + "Ottawa.\n" * 8 + padding
    result = score_response(spec, record(spec, answer, finish_reason="stop"))
    assert result.response_warnings == expected


@pytest.mark.parametrize("answer", [
    ("The train arrived just before sunrise. A few passengers stepped onto the empty platform while the "
     "station attendant unlocked the ticket office. Across the tracks, workers were carrying crates from a "
     "delivery van. The conductor waited beside the last carriage until the signal turned green, then rang "
     "the bell and closed the doors."),
    "a" * 63,
    "a" * 63 + " ",
    "Ottawa.\n" * 7 + " " * 80,
    "Ottawa." + " \t" * 40,
    "Ottawa.\n" * 7 + "Ottawa. ",
    "this is a longer phrase" * 7,
    ("a" * 256 + "b") * 12,
    "Ottawa. " * 40 + "The answer continues here.",
    "Heading\n" + "-" * 300,
    "K7P4, " + ", ".join(str(i) for i in range(1, 1001)),
    "\n".join(f"{i}. Review item {i}" for i in range(100)),
    "\n".join(f"| Toronto | {i} | Ottawa |" for i in range(100)),
    "First.\n\nSecond.\n" * 3 + "Third.\n",
    "Ottawa.\r\n" + " \r\n" * 14,
    "\n" * 100,
    "\u2028" * 100,
    "Ottawa." + "\u2029" * 16 + "The answer continues here.",
    "<think>" + "think again. " * 40 + "</think>Ottawa.",
    "Ottawa.<think>" + "\n" * 100 + "</think>",
])
def test_no_warning_for_controls_or_reasoning(answer):
    spec = _spec()
    result = score_response(spec, record(spec, answer, finish_reason="stop", reasoning="repeat " * 50))
    assert result.response_warnings == []
    assert "response_warnings" not in result.model_dump()


@pytest.mark.parametrize("separator", [
    "\r\n", "\r", "\n", "\v", "\f", "\x85", "\u2028", "\u2029", " \n\t",
])
def test_both_warnings_survive_serialization_without_changing_scoring(separator):
    answer = "Ottawa is the capital." * 12
    spec = _spec(scorer="exact", expected=answer)
    result = score_response(spec, record(spec, answer + separator * 16, finish_reason="stop"))
    assert result.score is True
    assert result.response_warnings == ["repeated_tail", "excessive_whitespace"]
    assert RequestRecord.model_validate_json(result.model_dump_json()).response_warnings == result.response_warnings


@pytest.mark.parametrize("last_break,expected", [
    ("", []),
    ("\t\x85 ", ["excessive_whitespace"]),
])
def test_mixed_line_breaks_with_padding_use_the_same_threshold(last_break, expected):
    answer = "Ottawa." + " \r\n\t\u2028 " * 7 + "\r\n" + last_break
    spec = _spec()
    result = score_response(spec, record(spec, answer, finish_reason="stop"))
    assert result.response_warnings == expected


@pytest.mark.parametrize("options,fields", [
    ({"identity": "probe"}, {}),
    ({"scorer": "tool"}, {}),
    ({}, {"finish_reason": "tool_calls"}),
    ({}, {"tool_calls": [{"type": "function"}]}),
    ({}, {"valid": False}),
    ({}, {"status": "timeout"}),
])
def test_only_valid_completed_text_answers_are_checked(options, fields):
    spec = _spec(**options)
    original = record(spec, "loop " * 100 + "\n" * 20, **{"finish_reason": "stop", **fields})
    assert score_response(spec, original).response_warnings == []
