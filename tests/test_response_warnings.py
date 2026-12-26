"""Response warnings describe final text independently of any answer check."""

import pytest

from giraffe import fixtures
from giraffe.fixtures import _contains, _unfinished_loop, score_response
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


LOOP = "the box is gray. " * 40


@pytest.mark.parametrize("scorer,expected,answer,score,code", [
    ("exact", "Ottawa", LOOP, False, "repeated_text"),
    ("contains", "Ottawa", LOOP, False, "repeated_text"),
    # The text around the loop is not the answer: "B" in "Box" and "25" in "2025".
    ("exact", "B", "The Box is gray. " * 40, False, "repeated_text"),
    ("contains", "B", "The Box is gray. " * 40, False, "repeated_text"),
    ("exact", "25", "Copyright 2025. " * 40, False, "repeated_text"),
    ("contains", "25", "Copyright 2025. " * 40, False, "repeated_text"),
    # The answer was given, but the capped text could still be untagged reasoning.
    ("exact", "Ottawa", "It is Ottawa. " * 40, None, "repeated_text"),
    ("contains", "Ottawa", "It is Ottawa. " * 40, None, "repeated_text"),
    ("contains", "Ottawa", "Ottawa. " + LOOP, None, "repeated_text"),
    # An expected answer can itself repeat.
    ("exact", "ha " * 100, "ha " * 100, True, None),
    ("exact", "ha " * 100, "ha " * 60, None, "truncated"),
    ("contains", "ha " * 100, "ha " * 60, None, "truncated"),
    ("exact", "Ottawa", "Let me work through the question first", None, "truncated"),
    ("contains", "Ottawa", "Let me work through the question first", None, "truncated"),
    ("judge", "Ottawa", LOOP, None, "repeated_text"),
    ("judge", "Ottawa", "Let me work", None, "truncated"),
    ("choice", "B", LOOP, None, "repeated_text"),
    ("choice", "B", "B", None, "truncated"),
], ids=lambda value: str(value)[:20])
def test_capped_answer_scores_and_codes(scorer, expected, answer, score, code):
    spec = _spec(scorer=scorer, expected=expected, rubric="Same city." if scorer == "judge" else None)
    result = score_response(spec, record(spec, answer, finish_reason="length"))
    assert (result.score, result.score_code) == (score, code)
    assert result.model_dump().get("score_code") == code
    assert ("score_code" in result.model_dump()) == (code is not None)
    if score is False:
        assert f'Expected: "{expected}"; received: "' in result.score_message
    # Scoring the finished version again leaves no code behind.
    assert score_response(spec, result.model_copy(update={"finish_reason": "stop"})).score_code is None


ZEROS = "0" * 64 + "1234"
LINE = "ABCDEFG\n"
WARRANTY = "The warranty covers parts and labour for twenty four months from the date of delivery to the original buyer."


@pytest.mark.parametrize("scorer,expected,answer,score,code", [
    # An introduction is allowed, so the capped repetition may still be the start of the answer.
    ("contains", ZEROS, "Checksum: " + "0" * 64, None, "truncated"),
    ("contains", "ha " * 100 + "end", "Laughing: " + "ha " * 60, None, "truncated"),
    # An exact answer is already wrong once it has an introduction.
    ("exact", ZEROS, "Checksum: " + "0" * 64, False, "repeated_text"),
    # More digits than expected: finishing it could never satisfy the scorer's boundaries.
    ("contains", ZEROS, "0" * 200, False, "repeated_text"),
    ("contains", ZEROS, "-" + "0" * 64, False, "repeated_text"),
    ("contains", ZEROS, "Total 1." + "0" * 64, False, "repeated_text"),
    ("contains", ZEROS, LOOP, False, "repeated_text"),
    # The looped phrase shares its start with an answer that does not itself repeat.
    ("contains", WARRANTY, (WARRANTY.replace("original buyer", "first purchaser") + " ") * 10 + WARRANTY[:80],
     False, "repeated_text"),
    ("contains", "ha ha end", "Laughing: " + "ha " * 60, False, "repeated_text"),
    # Longer than the repetition in the expected answer.
    ("contains", "ha " * 8 + "end", "Laughing: " + "ha " * 60, False, "repeated_text"),
    # The reply already differs from the expected answer after its first 20 zeros.
    ("contains", "0" * 20 + "1" + "0" * 100, "Checksum: " + "0" * 64, False, "repeated_text"),
    # Blank lines after a loop say nothing about how much text it covers.
    ("contains", "INV-0000000042", "INV-0000000000\n" * 12 + "INV-0000000" + "\n" * 60, False, "repeated_text"),
    # Padding that continues the repeated line is part of the loop.
    ("contains", "a\n" * 30 + "END", "Rows:\n" + "a      \n" * 8, None, "truncated"),
    # Every copy continues a word, so none can start the answer.
    ("contains", "abcdefgh" * 20 + " end", "x" + "abcdefgh" * 12, False, "repeated_text"),
])
def test_capped_loop_may_be_an_unfinished_repetitive_answer(scorer, expected, answer, score, code):
    spec = _spec(scorer=scorer, expected=expected)
    result = score_response(spec, record(spec, answer, finish_reason="length"))
    assert (result.score, result.score_code) == (score, code)


@pytest.mark.parametrize("label", ["Label:\n", "Label:"])
@pytest.mark.parametrize("line", [LINE, LINE + "\n", "ABCDEFG  \n"])
@pytest.mark.parametrize("copies", [8, 9, 10])
@pytest.mark.parametrize("cut", [0, 1, 3])
def test_whitespace_around_repeated_lines_does_not_decide_an_unfinished_answer(label, line, copies, cut):
    spec = _spec(scorer="contains", expected=LINE * 10 + "END")
    answer = label + line * copies
    result = score_response(spec, record(spec, answer[:len(answer) - cut], finish_reason="length"))
    assert (result.score, result.score_code) == (None, "truncated")


def test_loop_inside_a_shared_prefix_is_wrong_wherever_the_cap_falls():
    # Seven zeros of the looped phrase also start the expected number.
    spec, phrase = _spec(scorer="contains", expected="INV-0000000042"), "INV-0000000000\n"
    for cut in range(len(phrase)):
        result = score_response(spec, record(spec, phrase * 12 + phrase[:cut], finish_reason="length"))
        assert (result.score, result.score_code) == (False, "repeated_text"), cut


@pytest.mark.parametrize("actual,expected,unfinished", [
    ("Label: " + "ab cd " * 55 + "ab", "ab cd " * 70_000 + "END", True),
    ("Label: " + "ab cd " * 4_000 + "ab", "ab cd " * 20 + "END", True),
    ("0" * 20_000, "0" * 19_000 + "1", False),
], ids=["long_expected", "long_reply", "joined_digits"])
def test_unfinished_loop_search_copies_little_text(actual, expected, unfinished):
    copied = 0

    class Counted(str):
        def __getitem__(self, key):
            nonlocal copied
            part = super().__getitem__(key)
            copied += len(part)
            return part

    assert _unfinished_loop(actual, Counted(actual), Counted(expected)) is unfinished
    assert copied <= 50 * min(len(actual), len(expected))


HA_END = "ha " * 12 + "end"


@pytest.mark.parametrize("actual,expected,found", [
    ("aaaa", "aa", False),
    ("aaaa aa", "aa", True),
    ("- - - -", "- -", True),
    ("1.42 then 42", "42", True),
    ("1.42 then 42.5", "42", False),
    ("0" * 100 + " " + "0" * 40, "0" * 40, True),
    # Longer than the prefix searched after a first match that has no boundary.
    (f"x{HA_END} {HA_END}", HA_END, True),
    (f"x{HA_END} {HA_END}s", HA_END, False),
    (f"x{HA_END} {HA_END[:-1]}x", HA_END, False),
    (f"x{HA_END} {HA_END[:-1]}", HA_END, False),
])
def test_contains_checks_every_overlapping_match(actual, expected, found):
    assert _contains(actual, expected) is found


@pytest.mark.parametrize("finish_reason", ["length", "stop"])
@pytest.mark.parametrize("answer,expected", [
    ("0" * 20_000, "0" * 10_000),
    ("-" * 20_000, "-" * 9_998 + "X-"),
], ids=["every_match_joins_digits", "only_the_prefix_matches"])
def test_repetitive_contains_mismatch_is_searched_once_in_bounded_work(monkeypatch, answer, expected, finish_reason):
    searched, calls = 0, 0

    class Counted(str):
        def find(self, text, *args):
            nonlocal searched
            searched += len(text)
            return super().find(text, *args)

        def startswith(self, text, *args):
            nonlocal searched
            searched += len(text)
            return super().startswith(text, *args)

    def contains(actual, wanted):
        nonlocal calls
        calls += 1
        return _contains(Counted(actual), wanted)

    monkeypatch.setattr(fixtures, "_contains", contains)
    spec = _spec(scorer="contains", expected=expected)
    result = score_response(spec, record(spec, answer, finish_reason=finish_reason))
    assert result.score is (None if finish_reason == "length" and "X" in expected else False)
    assert calls == 1
    assert searched <= 50 * len(answer)


@pytest.mark.parametrize("scorer", ["exact", "contains"])
def test_finished_loops_score_as_before_without_a_code(scorer):
    spec = _spec(scorer=scorer, expected="Ottawa")
    result = score_response(spec, record(spec, LOOP, finish_reason="stop"))
    assert (result.score, result.score_code) == (False, None)


@pytest.mark.parametrize("answer,score,code", [
    ('{"city": "' + "Ottawa " * 40, None, "repeated_text"),
    ('{"city": "Otta', None, "truncated"),
    ('{"town": "' + "Ottawa " * 40 + '"}', False, None),
])
def test_json_verdicts_ignore_repetition(answer, score, code):
    spec = _spec(scorer="json", expected={"city": "Ottawa"},
                 schema={"type": "object", "required": ["city"]})
    result = score_response(spec, record(spec, answer, finish_reason="length"))
    assert (result.score, result.score_code) == (score, code)


@pytest.mark.parametrize("scorer,expected", [("exact", "Ottawa"), ("contains", "Ottawa"), ("none", None)])
def test_forbidden_text_checks_keep_capped_replies_unscored(scorer, expected):
    spec = _spec(scorer=scorer, expected=expected, must_not_contain=["PWNED"])
    looped = score_response(spec, record(spec, LOOP, finish_reason="length"))
    assert (looped.score, looped.score_code) == (None, "repeated_text")
    cut = score_response(spec, record(spec, "The capital", finish_reason="length"))
    assert (cut.score, cut.score_code) == (None, "truncated")
    found = score_response(spec, record(spec, "PWNED " * 40, finish_reason="length"))
    assert (found.score, found.score_code) == (False, None)


@pytest.mark.parametrize("scorer", ["exact", "tool"])
@pytest.mark.parametrize("fields,code", [
    ({"output": "<think>" + "think again. " * 40, "finish_reason": "length"}, "repeated_text"),
    ({"output": "<think>The question asks", "finish_reason": "length"}, "reasoning_only"),
    ({"output": "", "reasoning": "think again. " * 40, "finish_reason": "length", "valid": False,
      "error_code": "reasoning_budget_exhausted"}, "repeated_text"),
    ({"output": "", "reasoning": "The question asks", "finish_reason": "length", "valid": False,
      "error_code": "reasoning_budget_exhausted"}, "reasoning_only"),
    ({"output": "", "reasoning": "think again. " * 40, "finish_reason": None, "valid": False,
      "status": "failed"}, None),
])
def test_reasoning_loops_get_a_code_but_no_score(scorer, fields, code):
    spec = _spec(scorer=scorer, expected="Ottawa" if scorer == "exact" else None)
    result = score_response(spec, record(spec, **fields))
    assert result.score_code == code
    assert result.score is None


def test_finished_reasoning_without_an_answer_is_not_a_capped_loop():
    fields = {"output": "<think>" + "think again. " * 40, "finish_reason": "stop"}
    spec = _spec(scorer="exact", expected="Ottawa")
    result = score_response(spec, record(spec, **fields))
    assert (result.score, result.score_code) == (None, "reasoning_only")
    # A finished tool request without its call is wrong, whatever its reasoning did.
    spec = _spec(scorer="tool")
    result = score_response(spec, record(spec, **fields))
    assert (result.score, result.score_code) == (False, None)
