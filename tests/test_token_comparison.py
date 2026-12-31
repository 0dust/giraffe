"""Exact token comparison between two runs at temperature 0."""

import base64
import functools
import itertools
import json
import shutil
import subprocess
from typing import get_args

import pytest

from giraffe.cli import main
from giraffe.client import REASONING_FIELDS
from giraffe.fixtures import remove_quoted_images
from giraffe.message_content import ImageData, content_text
from giraffe.models import AnswerTokens, RequestRecord
from giraffe.report_html import WRITTEN, write_report_html
from giraffe.reporting import _has_response, _retained, _without_response, compare_baseline, write_report
from giraffe.run_wire import api_report
from giraffe.runner import run_suite
from giraffe.token_comparison import REASONS, _compare, answer_tokens, compare_tokens, describe_token_comparison, separate_ids
from tests.fake_endpoint import _Scenario
from tests.sim_endpoint import SimEndpoint
from tests.test_report_export import page_payload
from tests.test_reporting import make_report
from tests.test_ux_results import run_render_checks
from tests.test_workloads import config
from tests.virtual_clock import run_virtual

PAYLOAD = {"model": "served", "messages": [{"role": "user", "content": "Tell a story"}],
           "temperature": 0, "max_tokens": 64, "stream": True, "logprobs": True, "top_logprobs": 0}


def entries(*pieces, ids=None):
    rows = [{"token": piece, "bytes": list(piece.encode()), "logprob": -.1} for piece in pieces]
    for row, token_id in zip(rows, ids or ()):
        row["id"] = token_id
    return rows


def reply(name, *pieces, reported=None, payload=PAYLOAD, text=None, workload=None, unread_content=False,
          returned_ids=None, **changes):
    reported = entries(*pieces) if reported is None else reported
    record = RequestRecord(**{
        "id": name, "target": "local", "fixture_id": "pack:story", "scenario": "pack_control",
        "check_ids": ["correctness"], "started_at": "now", "status": "completed", "valid": True, "sent": True,
        "finish_reason": "stop", "completion_tokens": len(reported), "output": "".join(pieces) if text is None else text,
        "workload": {"case_id": "story", **(workload or {})}, **changes})
    record.answer_tokens = answer_tokens(record, payload, reported, returned_ids=returned_ids, unread_content=unread_content,
                                         separate_reasoning=bool(record.reasoning or record.reasoning_tokens))
    return record


def compare(before, after):
    row, = compare_tokens(after, before)["rows"]
    return row


STORY = ("Once", " upon", " a", " time")


@pytest.mark.parametrize("after,status,position", [
    (STORY, "same_bytes", None),
    (("Once", " upon", " the", " time"), "different", 3),
    (("Twice", " upon", " a", " time"), "different", 1),
    (STORY[:3], "different", 4),
    ((*STORY, "."), "different", 5),
    # The text is the same. The tokens are not.
    (("Once", " upon", " a t", "ime"), "different", 3),
])
def test_first_different_token(after, status, position):
    row = compare([reply("before", *STORY)], [reply("after", *after)])
    assert (row["status"], row["first_difference"], row["reason"]) == (status, position, None)
    assert (row["baseline"]["request_id"], row["current"]["request_id"]) == ("before", "after")
    assert row["current"]["length"] == len(after)


def broken(**changes):
    return {"reported": [], **changes}


@pytest.mark.parametrize("side", ["baseline", "current"])
@pytest.mark.parametrize("changes,reason", [
    (broken(), "logprobs_not_returned"),
    (broken(payload={**PAYLOAD, "logprobs": None}), "logprobs_not_requested"),
    (broken(status="failed", valid=False), "request_failed"),
    (broken(reported=[{"token": piece, "logprob": -.1} for piece in STORY]), "token_identity_missing"),
    (broken(reported=entries(*STORY[:2])), "token_data_incomplete"),
    (broken(reported=[None] * 4), "token_identity_missing"),
    (broken(reported=[{"bytes": [999]}] * 4), "token_identity_missing"),
    (broken(reported=entries("Once", " \ufffd", "\ufffd", "e"), completion_tokens=4), "token_identity_missing"),
    (broken(reported=entries(*STORY, ids=range(4))), "identity_differs"),
    (broken(reported=entries(*STORY), completion_tokens=None), "token_count_missing"),
    (broken(reported=entries(*STORY), completion_tokens=36, reasoning_tokens=32), "reasoning_or_tool_call"),
    (broken(reported=entries(*STORY), completion_tokens=36), "token_data_incomplete"),
    (broken(reported=entries(*STORY), completion_tokens=5, reasoning_tokens=32), "reasoning_or_tool_call"),
    (broken(reported=entries(*STORY), completion_tokens=5, finish_reason="length"), "token_data_incomplete"),
    (broken(reported=entries(*STORY), unread_content=True), "token_data_incomplete"),
])
def test_missing_evidence_on_either_side_is_unknown(side, changes, reason):
    runs = {"baseline": [reply("before", *STORY)], "current": [reply("after", *STORY)]}
    runs[side] = [reply("broken", *STORY, **changes)]
    row = compare(runs["baseline"], runs["current"])
    assert (row["status"], row["reason"], row["first_difference"]) == ("unknown", reason, None)
    assert row["sides"] == ([] if reason == "identity_differs" else [side])


@pytest.mark.parametrize("changes,reason", [
    (broken(), "logprobs_not_returned"),
    (broken(reported=entries(*STORY[:2])), "token_data_incomplete"),
    (broken(payload={**PAYLOAD, "temperature": .7}, reported=entries(*STORY)), "temperature_not_zero"),
    (broken(payload={k: v for k, v in PAYLOAD.items() if k != "temperature"}, reported=entries(*STORY)),
     "temperature_not_zero"),
])
def test_equally_unusable_evidence_never_reads_as_identical(changes, reason):
    row = compare([reply("before", *STORY, **changes)], [reply("after", *STORY, **changes)])
    assert (row["status"], row["reason"], row["sides"]) == ("unknown", reason, ["baseline", "current"])


def test_matching_tokens_with_other_evidence_that_disagrees():
    before = reply("before", *STORY, completion_tokens=5)
    row = compare([before], [reply("after", *STORY, completion_tokens=4)])
    assert (row["status"], row["reason"]) == ("unknown", "token_counts_differ")
    row = compare([reply("before", *STORY)], [reply("after", *STORY, finish_reason="length")])
    assert (row["status"], row["reason"], row["first_difference"]) == ("different", "finish_reason_differs", None)
    # Servers strip spaces from the reply or keep them.
    row = compare([reply("before", " 1", text=" 1")], [reply("after", " 1", text="1")])
    assert (row["status"], row["reason"]) == ("unknown", "text_differs")


def test_ids_decide_and_equal_ids_with_other_text_are_unknown():
    before = reply("before", *STORY, reported=entries(*STORY, ids=[1, 2, 3, 4]))
    row = compare([before], [reply("after", *STORY, reported=entries(*STORY, ids=[1, 2, 9, 4]))])
    assert (row["status"], row["first_difference"]) == ("different", 3)
    # The servers may use the same IDs for different tokens.
    row = compare([before], [reply("after", *STORY[:3], " ago", reported=entries(*STORY[:3], " ago", ids=[1, 2, 3, 4]))])
    assert (row["status"], row["reason"]) == ("unknown", "text_differs")


def test_ids_compare_with_or_without_text_but_not_with_bytes():
    with_text, by_bytes = reply("a", *STORY, reported=entries(*STORY, ids=[1, 2, 3, 4])), reply("b", *STORY)
    for ids, status, position in (((1, 2, 3, 4), "identical", None), ((1, 9, 3, 4), "different", 2)):
        ids_only = reply("c", *STORY, reported=[{"id": value} for value in ids])
        row = compare([with_text], [ids_only])
        assert (row["status"], row["first_difference"], row["compared_by"]) == (status, position, "ids")
        for runs in ((ids_only, by_bytes), (by_bytes, with_text)):
            row = compare(*([record] for record in runs))
            assert (row["status"], row["reason"]) == ("unknown", "identity_differs")


def test_the_same_stop_token_id_matches_however_its_text_is_shown():
    before, after = (reply("x", reported=entries("4", stop, ids=[1, 2]), text="4") for stop in ("<eos>", ""))
    assert compare([before], [after])["status"] == "identical"


def held(name, listed, ids=(16, 198, 17), *, text="1\n2", **changes):
    """A reply whose entries show ``listed``. llama.cpp shows held back text with a later token."""
    return reply(name, reported=entries(*listed, ids=ids), text=text, **{"finish_reason": "length", **changes})


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("last,status,position", [(17, "identical", None), (18, "different", 3)])
def test_text_shown_with_another_token_does_not_change_the_result(keep, last, status, position):
    waited, direct = held("a", ["1", "", "\n2"]), held("b", ["1", "\n", "2"], (16, 198, last))
    waited, direct = (record if keep else _without_response(record) for record in (waited, direct))
    for before, after in ((waited, direct), (direct, waited)):
        row = compare([before], [after])
        assert (row["status"], row["first_difference"]) == (status, position if keep else None)
        assert row["reason"] == (None if keep or status == "identical" else "sequence_not_saved")


def test_repeats_that_show_text_with_another_token_agree():
    # Only one of the two repeats shows the whole answer before its last token.
    repeats = [held("a", ["4", ""], (1, 2), text="4", finish_reason="stop"),
               held("b", ["", "4"], (1, 2), text="4", finish_reason="stop")]
    for replies in (repeats, repeats[::-1]):
        assert compare(replies, repeats[:1])["status"] == compare(repeats[1:], replies)["status"] == "identical"
        # The last token may be the stop token in one of them, so it decides nothing in either.
        row = compare(replies, [held("c", ["4"], (1,), text="4", finish_reason="stop")])
        assert (row["status"], row["reason"]) == ("unknown", "last_token_unclear")


def ends(name, *stop, text="4", **changes):
    return reply(name, text, *stop, text=text, **{"completion_tokens": 2, **changes})


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("first,second", [
    # Every way of reporting the same reply and stop token, against another.
    (ends("a", "<eos>"), ends("b")),
    (ends("a", "<eos>"), ends("b", completion_tokens=1)),
    (ends("a", "<eos>"), ends("b", "<|end|>")),
    (reply("a", reported=[{"id": 1}, {"id": 2}], text="4"), reply("b", reported=[{"id": 1}], text="4")),
])
def test_the_stop_token_never_decides_the_result(first, second, keep):
    first, second = (record if keep else _without_response(record) for record in (first, second))
    for before, after in ((first, second), (second, first)):
        row = compare([before], [after])
        assert (row["status"], row["reason"], row["first_difference"]) == ("unknown", "last_token_unclear", None)


@pytest.mark.parametrize("first,second,position", [
    (ends("a", "<eos>", text="5"), ends("b"), 1),
    (ends("a"), ends("b", text="5"), 1),
    (ends("a"), reply("b", "4", "2", "<eos>", text="42"), 2),
    (ends("a"), reply("b", "4", "2", text="42", completion_tokens=3), 2),
    (ends("a", "<eos>"), reply("b", "4", "2", finish_reason="length"), 2),
    # A plain answer has at least one token of its own.
    (reply("a", reported=[{"id": 4}], text="4"), reply("b", reported=[{"id": 5}], text="5"), 1),
    # A reply that was cut off has no stop token.
    (reply("a", reported=[{"id": 1}, {"id": 2}], text="4", finish_reason="length"),
     reply("b", reported=[{"id": 1}, {"id": 3}], text="4", finish_reason="length"), 2),
])
def test_a_difference_in_the_reply_itself_is_definite(first, second, position):
    for before, after in ((first, second), (second, first)):
        row = compare([before], [after])
        assert (row["status"], row["reason"], row["first_difference"]) == ("different", None, position)
        row = compare([_without_response(before)], [_without_response(after)])
        assert (row["status"], row["reason"]) == ("different", "sequence_not_saved")


def test_repeated_replies_with_different_endings_are_unknown():
    varied = [reply("a", *STORY), reply("b", *STORY, finish_reason="length")]
    for repeats in (varied, varied[::-1]):
        row = compare([reply("steady", *STORY)], repeats)
        assert (row["status"], row["reason"], row["sides"]) == ("unknown", "replies_vary", ["current"])


@pytest.mark.parametrize("counts", [(1, 2), (2, 1)])
def test_the_order_of_repeated_replies_does_not_matter(counts):
    steady, varied = [ends("a", "<eos>")], [ends(f"b{count}", completion_tokens=count) for count in counts]
    for before, after, side in ((steady, varied, "current"), (varied, steady, "baseline")):
        row = compare(before, after)
        assert (row["status"], row["reason"], row["sides"]) == ("unknown", "replies_vary", [side])


def test_a_stop_token_id_from_only_one_run_is_unknown():
    with_id = reply("before", reported=[*entries("OK"), *entries("<eos>", ids=[2])], text="OK")
    row = compare([with_id], [reply("after", "OK", "<eos>", text="OK")])
    assert (row["status"], row["reason"]) == ("unknown", "token_identity_missing")


STOP_OPTIONS = [{"stop": ["!"], "include_stop_str_in_output": True}, {"stop": "!"}, {"stop_token_ids": [4]}]


@pytest.mark.parametrize("options", STOP_OPTIONS)
def test_a_shown_stop_string_does_not_hide_a_merged_character(options):
    def shown(name, last, merged=True):
        first = [["😀"], [b"\xf0\x9f", b"\x98\x80"]][not merged]
        listed = [piece if isinstance(piece, bytes) else piece.encode() for piece in (*first, last, "!")]
        return reply(name, reported=[{"id": sum(piece), "bytes": list(piece)} for piece in listed], text=f"😀{last}!",
                     completion_tokens=4, payload={**PAYLOAD, **options})

    # The emoji is two tokens. The answers differ at token 3, or not at all.
    for before, after in ((shown("a", "A"), shown("b", "B")), (shown("a", "A", merged=False), shown("b", "A"))):
        row = compare([before], [after])
        assert (row["status"], row["reason"]) == ("unknown", "token_data_incomplete")
    row = compare([shown("a", "A", merged=False)], [shown("b", "B", merged=False)])
    assert (row["status"], row["first_difference"]) == ("different", 3)


@pytest.mark.parametrize("options", STOP_OPTIONS)
def test_a_stop_string_that_only_one_server_shows_is_not_a_difference(options):
    payload = {**PAYLOAD, **options}
    shown = reply("a", "4", "!", payload=payload)
    row = compare([shown], [reply("b", "4", payload=payload)])
    assert (row["status"], row["reason"]) == ("unknown", "last_token_unclear")
    row = compare([shown], [reply("b", "5", "!", payload=payload)])
    assert (row["status"], row["first_difference"]) == ("different", 1)
    # A reply that was cut off has no stop token.
    cut_off = [reply(name, "4", last, payload=payload, finish_reason="length") for name, last in (("a", "!"), ("b", "?"))]
    row = compare(*([record] for record in cut_off))
    assert (row["status"], row["first_difference"]) == ("different", 2)


@pytest.mark.parametrize("options,same", [
    ({}, ("different", None, 1)), *((options, ("unknown", "last_token_unclear", None)) for options in STOP_OPTIONS)])
@pytest.mark.parametrize("evidence", ["ids", "bytes", "ids and bytes"])
def test_a_reply_of_one_token_can_be_only_a_stop_token(evidence, options, same):
    def one(name, token_id, piece):
        entry = {key: value for key, value in (("id", token_id), ("bytes", list(piece.encode()))) if key in evidence}
        return reply(name, reported=[entry], text=piece, payload={**PAYLOAD, **options})

    row = compare([one("a", 9, "!")], [one("b", 10, "?")])
    assert (row["status"], row["reason"], row["first_difference"]) == same
    assert compare([one("a", 9, "!")], [one("b", 9, "!")])["status"] == ("same_bytes" if evidence == "bytes" else "identical")


def schema(*names):
    return {"type": "json_schema", "json_schema": {"name": "point", "schema": {
        "type": "object", "properties": {name: {"type": "integer"} for name in names}}}}


def tool(*names):
    return [{"type": "function", "function": {"name": "move", "parameters": schema(*names)["json_schema"]["schema"]}}]


@pytest.mark.parametrize("before,after", [
    # A chat template can print its arguments in the order and the way they were written.
    ({"chat_template_kwargs": {"hero": "Alice", "villain": "Bob"}}, {"chat_template_kwargs": {"villain": "Bob", "hero": "Alice"}}),
    ({"chat_template_kwargs": {"rate": 1}}, {"chat_template_kwargs": {"rate": 1.0}}),
    ({"chat_template_kwargs": {"temperature": 0}}, {"chat_template_kwargs": {"temperature": 0.0}}),
    ({"chat_template_kwargs": {"on": True}}, {"chat_template_kwargs": {"on": 1}}),
    # The order of a schema's properties is the order in which the model writes them.
    ({"response_format": schema("x", "y")}, {"response_format": schema("y", "x")}),
    ({"tools": tool("x", "y")}, {"tools": tool("y", "x")}),
    ({"rate": 1}, {"rate": 1.0}),
    ({"top_p": 1}, {"top_p": True}),
    ({"top_p": 1.0}, {"top_p": 0.9}),
    ({"top_p": 1}, {}),
    ({"seed": None}, {}),
    ({"stop": ["a", "b"]}, {"stop": ["b", "a"]}),
    ({"max_tokens": 64}, {"max_tokens": 65}),
    ({"stream": True}, {"stream": False}),
    ({"messages": [{"role": "user", "content": "1"}]}, {"messages": [{"role": "user", "content": "1.0"}]}),
    ({"messages": [{"role": "user", "content": "é"}]}, {"messages": [{"role": "user", "content": "e\u0301"}]}),
])
def test_requests_that_can_differ_for_the_model_are_never_compared(before, after):
    runs = [[reply("x", *STORY, payload={**PAYLOAD, **changes})] for changes in (before, after)]
    assert compare_tokens(*runs)["rows"] == []


@pytest.mark.parametrize("changes", [
    {"model": "served-q4"}, {"top_logprobs": 5}, {"stream_options": {"include_usage": True}},
    {"temperature": 0.0, "top_p": 1.0, "min_p": 0.0, "presence_penalty": -0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0},
])
def test_requests_that_are_the_same_for_the_model_are_compared(changes):
    payload = {**PAYLOAD, "top_p": 1, "min_p": 0, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1}
    after = dict(reversed({**payload, **changes}.items()))
    assert compare([reply("a", *STORY, payload=payload)], [reply("b", *STORY, payload=after)])["status"] == "same_bytes"


@pytest.mark.parametrize("options", [{"stop": None}, {"stop": []}, {}])
def test_text_with_accents_compares_when_no_stop_option_is_set(options):
    def cafe(name, last):
        return reply(name, " caf", "é", last, completion_tokens=4, payload={**PAYLOAD, **options})

    assert compare([cafe("a", " 1")], [cafe("b", " 1")])["status"] == "same_bytes"
    assert compare([cafe("a", " 1")], [cafe("b", " 2")])["first_difference"] == 3


def test_a_saved_reply_without_a_token_count_is_unknown():
    before, after = reply("before", *STORY), reply("after", *STORY)
    after.completion_tokens = None
    row = compare([before], [after])
    assert (row["status"], row["reason"], row["sides"]) == ("unknown", "token_count_missing", ["current"])


def test_token_evidence_does_not_keep_the_reply():
    record = reply("x", "<think>", "why", "</think>", "think", "<eos>", text="<think>why</think>think")
    assert record.answer_tokens.count == 5
    saved = _without_response(record).answer_tokens.model_dump(exclude_none=True)
    assert set(saved) == {"request_sha256", "identity", "count", "sha256", "sha256_without_stop", "text_sha256", "quotes_image"}


def test_ids_without_text_need_a_matching_token_count():
    reported = [{"id": value, "logprob": -.1} for value in (5, 6, 7, 8, 2)]
    row = compare([reply("before", *STORY, reported=reported, completion_tokens=5)],
                  [reply("after", *STORY, reported=reported, completion_tokens=5)])
    assert row["status"] == "identical"
    assert reply("x", *STORY, reported=reported, completion_tokens=None).answer_tokens.reason == "token_count_missing"
    assert reply("x", *STORY, reported=reported, completion_tokens=9).answer_tokens.reason == "token_data_incomplete"


@pytest.mark.parametrize("listed,counted", [
    (("Once", " a", " time"), 4), ((*STORY[:2], " time"), 4), (("Once", " a", " time", "<|im_end|>"), 4), (STORY[1:], 4),
])
def test_a_token_missing_from_the_list_is_unknown(listed, counted):
    whole, gap = (reply(name, *STORY, reported=entries(*pieces), completion_tokens=counted)
                  for name, pieces in (("whole", STORY), ("gap", listed)))
    for before, after, sides in ((whole, gap, ["current"]), (gap, whole, ["baseline"]), (gap, gap, ["baseline", "current"])):
        row = compare([before], [after])
        assert (row["status"], row["reason"], row["sides"]) == ("unknown", "token_data_incomplete", sides)


def test_token_id_field_decides_over_equal_bytes():
    def numbered(name, last):
        reported = [{**entry, "token_id": value} for entry, value in zip(entries(*STORY), (1, 2, 3, last))]
        return reply(name, *STORY, reported=reported)

    row = compare([numbered("before", 42)], [numbered("after", 84)])
    assert (row["status"], row["first_difference"]) == ("different", 4)
    assert compare([numbered("before", 42)], [numbered("after", 42)])["status"] == "identical"


STOP_TEXTS = ("<|end|>", "<|eot|>")
STOPS = tuple(stop.encode() for stop in STOP_TEXTS)


# The prompt can open the reasoning, and the model can close it at once.
THOUGHTS = [(), ("<think>", "e", "</think>"), ("<think>", "4", "</think>"), ("</think>",)]
# Some answers are also part of a marker or a stop token.
ANSWERS = [(" 4",), (" 4", " 2"), ("think",), ("e",), ("end",), (b"\xf0\x9f", b"\x98\x80", "A"), (b"\xf0\x9f", b"\x98\x80", "B"),
           # The same last token as in the character before, after another first one.
           (b"\xf2\x9f", b"\x98\x80", "A"), ()]
# How servers report the same tokens. Everything that the token check reads from a plain answer varies here, except what
# other tests cover: earlier usage events, content that the record does not keep, and requests without evidence.
REPORTING = {
    "evidence": ["ids and bytes", "bytes", "ids", "stop without id", "only stop has id", "stop without bytes"],
    "stop": ["listed", "listed without text", "counted only", "neither"],
    "thought_shown": ["inside the answer", "separate", "separate, only spaces", "no"],
    "thought_listed": [True, False], "markers_listed": [True, False],
    "thought_counted": [True, False], "thought_tokens_reported": [False, True],
    "merged_character": [False, True], "text_shown_later": [False, True], "answer_stripped": [False, True],
    # Whether the request sets a stop option, and whether the answer then shows what ended it.
    "stop_option": ["not set", "set", "set and shown"],
}


def reported_reply(thought, answer, stop, habit):
    def raw(pieces):
        return [piece if isinstance(piece, bytes) else piece.encode() for piece in pieces]

    listed = [name for name in raw(thought) if habit["markers_listed" if name.startswith(b"<") else "thought_listed"]]
    listed += raw(answer[1:] if habit["merged_character"] else answer)
    reported = [{"id": name, "bytes": list(name)} for name in listed]
    if habit["merged_character"]:  # One entry has the ID of the last token and the bytes of both.
        reported[-2]["bytes"] = [*answer[0], *answer[1]]
    if habit["text_shown_later"] and len(reported) > 1:
        reported[-1]["bytes"], reported[-2]["bytes"] = reported[-2]["bytes"] + reported[-1]["bytes"], []
    last = []
    if stop and habit["stop"].startswith("listed"):
        last = [{"id": stop[0].encode(), "bytes": list(stop[0].encode()) if habit["stop"] == "listed" else []}]
    for entry in (*reported, *last):
        if habit["evidence"] in {"bytes", "stop without id" if entry in last else "only stop has id"}:
            del entry["id"]
        if habit["evidence"] in {"ids", "stop without bytes" if entry in last else ""}:
            del entry["bytes"]
        if "id" in entry:
            entry["id"] = int.from_bytes(entry["id"], "big")
    text = b"".join(raw(answer)).decode()
    text = text.strip() if habit["answer_stripped"] else text
    if thought and habit["thought_shown"] == "inside the answer":
        text = "".join(thought) + text
    if habit["stop_option"] == "set and shown":
        text += "".join(stop)
    payload = PAYLOAD if habit["stop_option"] == "not set" else {**PAYLOAD, "stop": list(STOP_TEXTS)}
    shown = {"separate": "".join(thought[1:-1]), "separate, only spaces": "\n\n"}.get(habit["thought_shown"], "") if thought else ""
    truth = tuple(raw(thought + answer + stop))
    return truth, bool(last), reply(
        "x", reasoning=shown, text=text, reported=[*reported, *last], payload=payload,
        completion_tokens=len(truth) - (not habit["thought_counted"]) * len(thought) - (habit["stop"] == "neither") * len(stop),
        reasoning_tokens=len(thought) if habit["thought_tokens_reported"] else None,
        finish_reason="stop" if stop else "length")


@functools.cache
def simulated_evidence():
    """The true tokens of every simulated reply, and one reply for each usable evidence they lead to."""
    truths, usable = set(), {}
    for truth, stop_listed, record in simulated_replies():
        truths.add(truth)
        if record.answer_tokens.reason is None:
            evidence = record.answer_tokens.model_dump_json(), record.finish_reason, record.completion_tokens
            usable.setdefault((truth, stop_listed, evidence), record)
    return truths, usable


def simulated_replies():
    """Every (true tokens, whether the stop token was listed, reply) that these ways of reporting produce."""
    for thought, answer, stop in itertools.product(THOUGHTS, ANSWERS, [*((stop,) for stop in STOP_TEXTS), ()]):
        # A habit that changes nothing in this reply keeps its first value.
        applies = {"evidence": True, "stop_option": True, "stop": stop, "merged_character": len(answer) == 3,
                   "text_shown_later": len(answer) > 1,
                   "answer_stripped": answer and str(answer[0]).startswith(" ")}
        varied = {key: values if applies.get(key, thought) else values[:1] for key, values in REPORTING.items()}
        if not stop:
            varied["stop_option"] = varied["stop_option"][:2]
        for values in itertools.product(*varied.values()):
            habit = dict(zip(varied, values, strict=True))
            unlisted = habit["merged_character"] or (
                thought == ("</think>",) and habit["thought_counted"] and not habit["markers_listed"])
            counts_too_few = habit["stop"] == "neither" or thought == ("</think>",) and not habit["thought_counted"]
            if counts_too_few and unlisted:
                continue  # Two server mistakes cancel out, which the docs name as a limit. No known server makes both.
            hidden = habit["thought_shown"] == "no" or thought == ("</think>",) and habit["thought_shown"] == "separate"
            if thought and hidden and not (habit["thought_counted"] or habit["thought_tokens_reported"]):
                continue  # Nothing in such a reply shows that reasoning took place.
            truth, stop_listed, record = reported_reply(thought, answer, stop, habit)
            if record.output:  # An empty reply does not complete.
                yield truth, stop_listed, record


def test_every_definite_result_matches_the_true_tokens():
    """Unknown is always allowed. A match and a position are not, unless they are true.

    The bytes of the simulated tokens are all different, so tokens with the same bytes are the same here.
    """
    truths, usable = simulated_evidence()
    definite = {key: (record, _without_response(record)) for key, record in usable.items()}
    results = set()
    pairs = itertools.combinations_with_replacement(definite.items(), 2)
    for ((first, first_stop, _), before), ((second, second_stop, _), after) in pairs:
        old, new = before[0].answer_tokens, after[0].answer_tokens
        if old.identity != new.identity or old.request_sha256 != new.request_sha256:
            continue  # Always unknown, or never compared.
        # Once retention has removed the replies, only the position may be lost.
        kept, removed = (_compare({"baseline": [old], "current": [new]}) for old, new in zip(before, after))
        assert kept["status"] == removed["status"]
        results.add(kept["status"])
        if kept["status"] in {"identical", "same_bytes"}:
            assert (kept["status"] == "same_bytes") == (old.identity == "bytes")
            # A stop token that neither server lists is taken to match, as the docs say.
            if not (first_stop or second_stop):
                first, second = (truth[:-1] if truth[-1] in STOPS else truth for truth in (first, second))
            assert first == second
        elif kept["status"] == "different":
            assert first != second
            # A stop token on its own never makes two runs different.
            assert first[-1] not in STOPS or second[-1] not in STOPS or first[:-1] != second[:-1], (first, second)
            if kept["first_difference"] is not None:
                position = kept["first_difference"] - 1
                assert first[:position] == second[:position], (first, second)
                assert first[position:position + 1] != second[position:position + 1], (first, second)
    assert results == {"identical", "same_bytes", "different", "unknown"}
    # The rule must still accept complete lists, or this test would prove nothing.
    assert truths == {truth for truth, _, _ in definite}


def test_no_result_depends_on_the_order_of_replies_or_runs():
    usable = {}
    for (truth, _, evidence), record in simulated_evidence()[1].items():
        usable.setdefault((record.answer_tokens.request_sha256, truth), {}).setdefault(evidence, record)
    for (request, _), records in usable.items():
        # Only replies to the same request are ever compared.
        others = [next(iter(found.values())) for (sent, _), found in usable.items() if sent == request]
        for one, two in itertools.combinations(records.values(), 2):
            row, swapped = (_compare({"baseline": [old], "current": [new]}) for old, new in ((one, two), (two, one)))
            assert {**row, "sides": None} == {**swapped, "sides": None}
            for other in (one, *others[:6]):
                results = [_compare({"baseline": before, "current": after}) for repeats in ([one, two], [two, one])
                           for before, after in (([other], repeats), (repeats, [other]))]
                assert len({(row["status"], row["reason"], row["first_difference"]) for row in results}) == 1
                if row["status"] == "unknown":
                    # The repeats disagree, so their run cannot be compared.
                    assert results[0]["status"] == "unknown"


@pytest.mark.parametrize("changes", [
    {"reasoning": "e"}, {"reasoning": "\n\n"}, {"reasoning_tokens": 1},
    *({"finish_reason": finish, "tool_calls": [{"id": "x", "type": "function", "function": {
        "name": "weather", "arguments": '{"city":"New York"}'}}]} for finish in ("tool_calls", "stop", "length")),
])
@pytest.mark.parametrize("listed", [
    ("4",), ("4", "<|end|>"), ("e", "4"), ("<think>", "e", "</think>", "4", "<|end|>"),
    ("4", "<call>", "weather", '{"city":"New York"}'),
])
def test_separate_reasoning_and_tool_calls_are_unknown_however_they_are_listed(listed, changes):
    for reported in (entries(*listed), entries(*listed, ids=range(len(listed))), [{"id": 1}] * len(listed)):
        row = compare(*([reply(name, reported=reported, text="4", **changes)] for name in ("before", "after")))
        assert (row["status"], row["reason"]) == ("unknown", "reasoning_or_tool_call")


def test_reasoning_inside_the_answer_is_compared():
    def reasoned(name, thought):
        pieces = ("<think>", "two", thought, "</think>", "4")
        return reply(name, *pieces, "<|end|>", text="".join(pieces))

    row = compare([reasoned("before", " plus")], [reasoned("after", " and")])
    assert (row["status"], row["first_difference"]) == ("different", 3)
    # IDs do not show whether the list holds the reasoning.
    record = reply("ids", reported=[{"id": 1}, {"id": 2}], text="<think>two</think>4")
    assert record.answer_tokens.reason == "reasoning_or_tool_call"


def numbered(name, ids, *, key="token_id", exact_bytes=True):
    reported = entries(*STORY[:len(ids)])
    for entry, value in zip(reported, ids):
        entry.update({} if value is None else {key: value})
        if not exact_bytes:
            del entry["bytes"]
    return reply(name, *STORY[:len(ids)], reported=reported)


@pytest.mark.parametrize("key", ["id", "token_id"])
@pytest.mark.parametrize("exact_bytes", [True, False])
@pytest.mark.parametrize("first,second", [
    ([42, 2, None], [84, 2, None]), ([-1, -1, -1], [-1, -1, -1]), ([1, 2, 3], [1, -1, 3]), ([1, True, 3], [1, 2, 3]),
])
def test_missing_or_invalid_ids_are_never_dropped_silently(key, exact_bytes, first, second):
    row = compare([numbered("before", first, key=key, exact_bytes=exact_bytes)],
                  [numbered("after", second, key=key, exact_bytes=exact_bytes)])
    assert (row["status"], row["reason"]) == ("unknown", "token_identity_missing")


def test_conflicting_ids_and_partial_bytes_are_unknown():
    conflict = entries(*STORY, ids=(1, 2, 3, 4))
    conflict[2]["token_id"] = 9
    partial = entries(*STORY, ids=(1, 2, 3, 4))
    del partial[2]["bytes"]
    for reported in (conflict, partial):
        assert reply("x", *STORY, reported=reported).answer_tokens.reason == "token_identity_missing"


@pytest.mark.parametrize("ids", [None, (1, 2, 3, 4)])
@pytest.mark.parametrize("separate,reason", [
    ([[1, 2, 3, 4]], None), ([[1, 2, 3, 4], [1, 2, 3, 4]], None),
    ([[1, 2, 3, 4], [1, 2, 9, 4]], "token_identity_missing"), ([[1, 2, 3, 4], [1, 2, None, 4]], "token_identity_missing"),
    ([[None] * 4], "token_identity_missing"), ([[1, 2, 3, 4], [1, 2, 3]], "token_data_incomplete"),
    ([[1, 2, "3", 4]], "token_identity_missing"), ([[1, 2, True, 4]], "token_identity_missing"),
    ([[1, 2, -3, 4]], "token_identity_missing"), ([[]], "token_data_incomplete"), ([[1, 2, 3]], "token_data_incomplete"),
    ([[1, 2, 3, 4, 5]], "token_data_incomplete"),
])
def test_every_separate_list_of_ids_has_to_match_the_token_data(separate, reason, ids):
    evidence = reply("x", *STORY, reported=entries(*STORY, ids=ids), returned_ids=dict(enumerate(separate))).answer_tokens
    assert evidence.reason == reason
    if reason is None:
        assert evidence == reply("x", *STORY, reported=entries(*STORY, ids=(1, 2, 3, 4))).answer_tokens


def test_a_separate_list_of_ids_with_a_gap_or_another_id_is_unknown():
    for reported, ids in ((entries(*STORY), [1, 2, None, 4]), (entries(*STORY, ids=(1, 2, 3, 4)), [1, 2, 9, 4])):
        evidence = reply("x", *STORY, reported=reported, returned_ids={"token_ids": ids}).answer_tokens
        assert evidence.reason == "token_identity_missing"


@pytest.mark.parametrize("count", [1, 2])
def test_an_id_missing_only_for_the_listed_stop_token_is_unknown(count):
    evidence = ends("x", "<eos>", completion_tokens=count, returned_ids={"token_ids": [1]}).answer_tokens
    assert evidence.reason == "token_data_incomplete"


def test_separate_ids_without_token_data_need_the_whole_count():
    def ids_only(*ids, **changes):
        return reply("x", reported=[], text="Once upon", **{
            "returned_ids": {"token_ids": list(ids)}, "completion_tokens": 3, **changes})

    row = compare([ids_only(1, 2, 3)], [ids_only(1, 9, 3)])
    assert (row["status"], row["first_difference"], row["compared_by"]) == ("different", 2, "ids")
    assert ids_only(1, 2).answer_tokens.reason == "token_data_incomplete"
    assert ids_only(returned_ids={"a": [], "b": [1, 2, 3]}).answer_tokens.reason == "token_data_incomplete"
    assert ids_only(completion_tokens=0).answer_tokens.reason == "logprobs_not_returned"


def test_ids_written_in_place_of_the_token_text_decide_over_equal_bytes():
    # vLLM with return_tokens_as_token_ids still sends the bytes of the text.
    before, after = (reply("x", *STORY, reported=[{**entry, "token": f"token_id:{value}"} for entry, value in
                                                  zip(entries(*STORY), (1, 2, last, 4))]) for last in (3, 9))
    row = compare([before], [after])
    assert (row["status"], row["first_difference"]) == ("different", 3)


@pytest.mark.parametrize("choice,extension,expected", [
    ({"token_ids": [1, 2]}, None, {"token_ids": [1, 2]}), ({"token_ids": []}, None, {"token_ids": []}),
    ({"response_token_ids": [1, 2]}, {"output_ids": [[1, 2]]}, {"response_token_ids": [1, 2], "sglext": [1, 2]}),
    ({"meta_info": {"output_token_logprobs": [[-.1, 1, "a"], [-.2, 2, None]]}}, None, {"meta_info": [1, 2]}),
    # Anything else is kept, so that the token check can refuse it.
    ({"token_ids": "1 2"}, None, {"token_ids": ["1 2"]}), ({}, {"output_ids": 7}, {"sglext": [7]}),
    ({}, {"output_ids": [[1], [2]]}, {"sglext": [[1], [2]]}),
    ({"meta_info": {"output_token_logprobs": [[-.1, 1], 5]}}, None, {"meta_info": [[-.1, 1], 5]}),
    ({"meta_info": {"output_token_logprobs": "x"}}, None, {"meta_info": ["x"]}),
    ({"token_ids": None, "meta_info": {"id": "x"}}, {"output_ids": None}, {}), ({"meta_info": "x"}, "x", {}),
])
def test_where_servers_return_separate_ids(choice, extension, expected):
    assert separate_ids({"choices": [choice], "sglext": extension}) == expected


@pytest.mark.parametrize("event", [{}, {"choices": []}, {"choices": [None]}, {"choices": "x"}])
def test_an_event_without_a_choice_has_no_separate_ids(event):
    assert separate_ids(event) == {}


@pytest.mark.parametrize("changes,complete", [
    ({"pieces": STORY}, True),
    ({"pieces": STORY, "finish_reason": "length"}, True),
    # Servers count the stop token but may not list it.
    ({"pieces": STORY, "completion_tokens": 5}, True),
    ({"pieces": STORY, "completion_tokens": 5, "finish_reason": "length"}, False),
    ({"pieces": STORY, "completion_tokens": 6}, False),
    # The server lists more tokens than it counted.
    ({"pieces": STORY, "completion_tokens": 1}, False),
    ({"pieces": STORY, "completion_tokens": 3}, False),
    # Reasoning inside the reply text is listed with its markers, so only the stop token is missing.
    ({"pieces": ("<think>", "two", "</think>", "4"), "completion_tokens": 5}, True),
    ({"pieces": ("<think>", "two", "</think>", "4"), "completion_tokens": 6}, False),
    # Servers strip the spaces around the answer they show.
    ({"pieces": (" 4",), "text": "4"}, True),
    ({"pieces": ("\n\n", "4", "\n", "<|end|>"), "text": "4"}, True),
    ({"pieces": ("4", "2"), "text": "4 2"}, False),
    ({"pieces": ("4",), "text": " 4"}, False),
    # A missing token is taken to be the stop token only next to exactly the answer.
    ({"pieces": ("\n\n", "4"), "text": "4", "completion_tokens": 3}, False),
    # At most the last token can be extra, and only when the reply was not cut off.
    ({"pieces": ("4", "<|end|>"), "text": "4"}, True),
    ({"pieces": ("4", "<|end|>"), "text": "4", "finish_reason": "length"}, False),
    ({"pieces": ("4", "<|end|>", "<|eot|>"), "text": "4"}, False),
    ({"pieces": ("</think>", "4"), "text": "4"}, False),
    ({"pieces": ("e", "<|end|>"), "text": "end"}, False),
    # The stop token is listed without text, so the missing token is another one.
    ({"pieces": (), "reported": entries("😀", "", ids=[7, 8]), "text": "😀", "completion_tokens": 3}, False),
    # IDs alone need the same count, and no token may be missing.
    ({"pieces": (), "reported": [{"id": 1}, {"id": 2}], "text": "4 2"}, True),
    ({"pieces": (), "reported": [{"id": 1}, {"id": 2}], "text": "4 2", "completion_tokens": 3}, False),
    # The server says it made a call, but the reply holds none.
    ({"pieces": STORY, "finish_reason": "tool_calls"}, False),
    # One entry holds a character built from two tokens, so later positions are wrong.
    ({"pieces": ("😀", "A"), "completion_tokens": 3, "finish_reason": "length"}, False),
    ({"pieces": ("😀", "A"), "completion_tokens": 4}, False),
    ({"pieces": ("😀", "A"), "completion_tokens": 3}, True),
])
def test_every_counted_token_must_be_listed(changes, complete):
    changes = dict(changes)
    record = reply("x", *changes.pop("pieces"), **changes)
    assert record.answer_tokens.reason == (None if complete else "token_data_incomplete")


@pytest.mark.parametrize("counts", [(4, 5), (5, 4)])
def test_every_reply_count_is_checked(counts):
    varied = [reply(f"r{index}", *STORY, completion_tokens=count) for index, count in enumerate(counts)]
    steady = [reply("steady", *STORY, completion_tokens=4)]
    for before, after in ((steady, varied), (varied, steady)):
        row = compare(before, after)
        assert (row["status"], row["reason"]) == ("unknown", "replies_vary")
    # Each run agrees with itself, but the servers count the same list differently.
    for before, after in itertools.permutations(varied):
        row = compare([before], [after])
        assert (row["status"], row["reason"]) == ("unknown", "token_counts_differ")


def test_variation_within_a_run_is_not_blamed_on_the_change():
    steady = [reply(f"s{index}", *STORY) for index in range(3)]
    varied = [reply("v0", *STORY), reply("v1", "Twice")]
    row = compare(steady, varied)
    assert (row["status"], row["reason"], row["sides"]) == ("unknown", "replies_vary", ["current"])
    assert (row["baseline"]["replies"], row["current"]["replies"]) == (3, 2)
    assert compare(steady, steady[:1])["status"] == "same_bytes"
    assert compare(steady, [reply("a", *STORY), reply("b", *STORY, reported=[])])["reason"] == "logprobs_not_returned"


@pytest.mark.parametrize("changes", [
    {"payload": {**PAYLOAD, "messages": [{"role": "user", "content": "Tell a joke"}]}},
    {"payload": {**PAYLOAD, "max_tokens": 32}}, {"payload": {**PAYLOAD, "seed": 7}},
    {"payload": {**PAYLOAD, "stream": False}}, {"scenario": "pack_loaded"}, {"workload": {"concurrency": 4}},
])
def test_different_prompts_or_settings_are_not_compared(changes):
    compared = compare_tokens([reply("after", *STORY, **changes)], [reply("before", *STORY)])
    assert compared["rows"] == [] and compared["status"] == "unknown"
    assert compared["unmatched"] == {"baseline": 1, "current": 1}
    described = describe_token_comparison(compared)
    assert described["headline"] == "No prompts could be compared"
    assert "1 only in the baseline run, 1 only in the current run" in described["notes"][0]


def test_asking_for_different_evidence_still_matches_the_prompt():
    other = {key: value for key, value in PAYLOAD.items() if key != "logprobs"} | {
        "model": "renamed", "stream_options": {"include_usage": True}, "return_token_ids": True,
        "return_tokens_as_token_ids": True, "return_output_ids_in_sglext": True, "return_meta_info": True}
    row = compare([reply("before", *STORY)], [reply("after", *STORY, payload=other, reported=[])])
    assert (row["reason"], row["sides"]) == ("logprobs_not_requested", ["current"])


def test_older_report_says_which_run_to_repeat():
    before = reply("before", *STORY)
    before.answer_tokens = None
    described = describe_token_comparison(compare_tokens([reply("after", *STORY)], [before]))
    assert described["notes"] == ["Token data was not recorded in the baseline run. Rerun it with this Giraffe version."]


@pytest.mark.parametrize("change", [
    {"check_ids": ["load"]}, {"identity": "alice"}, {"scenario": "performance_evidence_probe"}])
def test_other_requests_are_ignored(change):
    record = reply("other", *STORY).model_copy(update=change)
    assert compare_tokens([record], [record]) is None


def token_report(name, *pieces, retention="all"):
    report = make_report(name, count=8)
    report.manifest["config"]["retention"] = retention
    for record in report.requests:
        record.sent, record.reasoning, record.output = True, "", "".join(pieces)
        record.completion_tokens, record.reasoning_tokens, record.finish_reason = len(pieces), None, "stop"
        record.answer_tokens = answer_tokens(record, PAYLOAD, entries(*pieces))
    return report


@pytest.mark.parametrize("retention", ["none", "failures"])
def test_retention_keeps_the_answer_but_not_the_position(retention):
    before, after = (_retained(token_report(name, *pieces, retention=retention)) for name, pieces in (
        ("before", STORY), ("after", (*STORY[:2], " the", " time"))))
    assert not any(_has_response(record) for record in before.requests)
    assert b" upon".hex() not in before.model_dump_json()
    comparison = compare_tokens(after.requests, before.requests)
    row, = comparison["rows"]
    assert (row["status"], row["reason"], row["sides"]) == ("different", "sequence_not_saved", ["baseline", "current"])
    assert "both runs did not keep every reply" in describe_token_comparison(comparison)["notes"][0]
    same = _retained(token_report("same", *STORY, retention=retention))
    assert compare(before.requests, same.requests)["status"] == "same_bytes"
    # A live comparison still holds the current run's tokens, so only the baseline is missing.
    live = token_report("after", "Twice", retention=retention)
    assert compare(before.requests, live.requests)["sides"] == ["baseline"]


def test_storage_limit_can_evict_a_token_list():
    record = reply("one", *STORY, text="")
    record.answer_tokens = reply("two", *STORY).answer_tokens
    assert _has_response(record) and not _has_response(_without_response(record))


@pytest.mark.parametrize("after", [STORY, ("Twice",)], ids=["identical", "different"])
def test_tokens_never_change_the_verdict(after):
    before, current = token_report("before", *STORY), token_report("after", *after)
    measured = compare_baseline(current, before)
    assert measured.baseline["targets"][0].pop("token_comparison")["rows"]
    for record in (*before.requests, *current.requests):
        record.check_ids = ["serving"] if record.check_ids == ["load"] else record.check_ids
        record.answer_tokens = None
    control = compare_baseline(current, before)
    assert control.baseline["targets"][0].pop("token_comparison")["rows"] == []
    assert measured.baseline == control.baseline
    assert (measured.overall, measured.checks) == (control.overall, control.checks)


def measured_run(monkeypatch, answer, *, mode="logprob_healthy", retention="all", prompt="Tell a story",
                 deltas=None, ids=None, finish="stop", count=None, reasoning_tokens=0, keep=False,
                 whole=None, usage=None, **options):
    """One saved question asked through the real client, stream parser and runner.

    ``deltas`` replaces the reply with (delta, listed tokens, optional usage) events. ``ids`` adds token IDs next to the
    token data of each event, as vLLM does. ``count`` is the server's own token count. ``keep`` skips retention.
    ``whole`` turns streaming off and adds these fields to the choice. ``usage`` adds fields to the final usage.
    """
    healthy, completion = _Scenario._logprobs, _Scenario._completion

    def complete(self, payload):  # The endpoint reads text only.
        return completion(self, {**payload, "messages": [
            {**message, "content": content_text(message.get("content"))} for message in payload["messages"]]})

    def data(value):
        return "data", f"data: {json.dumps(value)}\n\n".encode()

    def reply_with_usage(self, payload, mode, output):
        if whole is not None:
            yield from self._json(200, {"model": "fake-model", "choices": [{
                "index": 0, "message": {"role": "assistant", "content": output}, "finish_reason": finish, **whole}],
                "usage": {"prompt_tokens": 5, "completion_tokens": count, "total_tokens": 5 + count, **(usage or {})}})
            return
        if deltas is None or output != answer:
            events = list(healthy(self, payload, mode, output))
        else:
            events = [("head", 200, [("Content-Type", "text/event-stream"), ("Connection", "close")])]
            events += [data({"choices": [{"index": 0, "delta": delta, "finish_reason": None,
                                          "logprobs": {"content": entries(*tokens)} if tokens else None,
                                          **({} if returned is None else {"token_ids": returned})}],
                             **({"usage": earlier[0]} if earlier else {})})
                       for (delta, tokens, *earlier), returned in zip(deltas, ids or itertools.repeat(None))]
            events += [data({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}), ("data", b"data: [DONE]\n\n")]
        total = len(output.split()) + 1 if count is None else count
        if total and mode != "logprob_rejected":
            events.insert(-1, data({"choices": [], "usage": {
                "prompt_tokens": 5, "completion_tokens": total, "total_tokens": 5 + total,
                **({} if reasoning_tokens is None else {
                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}), **(usage or {})}}))
        yield from events

    with monkeypatch.context() as patch, SimEndpoint(mode=mode, first_token_delay=.01) as endpoint:
        patch.setattr(_Scenario, "_logprobs", reply_with_usage)
        patch.setattr(_Scenario, "_completion", complete)
        endpoint._answer = lambda question: answer if question == content_text(prompt) else "ready"
        report = run_virtual(patch, run_suite(config(
            endpoint, checks=["correctness"], stream=whole is None, request_source="request_pack", retention=retention, max_memory_mb=0,
            request_options={"temperature": 0, **options}, request_pack={"version": 1, "cases": [{
                "fixture_id": "story", "messages": [{"role": "user", "content": prompt}],
                "scorer": "exact", "expected": answer}]})))
    return report if keep else _retained(report)


def test_two_engines_are_compared_by_ids_alone(monkeypatch, tmp_path, capsys, local_tokenizer):
    def run(name, listed, last=17, retention="all"):
        choice = {"logprobs": {"content": entries(*listed, ids=(16, 198, last))}}
        return saved(measured_run(monkeypatch, "1\n2", whole=choice, finish="length", count=3, retention=retention,
                                  logprobs=True, stop=["\n\n"]), tmp_path / name)

    # llama.cpp waits to see whether a newline begins the stop string. vLLM shows each token's own text.
    waited, unsaved = (run(retention, ["1", "", "\n2"], retention=retention) for retention in ("all", "none"))
    direct, other = run("direct", ["1", "\n", "2"]), run("other", ["1", "\n", "2"], last=18)
    for paths in ((waited, direct), (direct, waited), (unsaved, direct)):
        assert "Identical · 3 tokens" in compare_cli(capsys, *paths)[1]
    for paths in ((waited, other), (other, waited)):
        assert "First difference at token 3 · 3 → 3 tokens" in compare_cli(capsys, *paths)[1]


@pytest.mark.parametrize("ids,same", [(False, "same_bytes"), (True, "identical")])
def test_quoted_image_data_is_compared_but_never_saved(monkeypatch, tmp_path, capsys, local_tokenizer, ids, same):
    # A text-only server can turn the image into prompt text, so its model sees and repeats the data.
    images = [base64.b64encode(bytes(range(first, first + 90))).decode() for first in (0, 100)]
    question = [{"type": "text", "text": "Which fruit?"}, *(
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}} for data in images)]

    def run(name, data, retention="all"):
        pieces = ["apple ", *(data[at:at + 4] for at in range(0, len(data), 4))]
        numbers = [int.from_bytes(piece.encode()) for piece in pieces] if ids else None
        report = measured_run(monkeypatch, "".join(pieces), prompt=question, count=len(pieces), logprobs=True, keep=True,
                              retention=retention, whole={"logprobs": {"content": entries(*pieces, ids=numbers)}})
        path = saved(report, tmp_path / name)
        contents = (tmp_path / name / "report.json").read_text()
        assert not any(str(form) in contents for piece in pieces[5:9]
                       for form in (piece.encode().hex(), int.from_bytes(piece.encode())))
        return path

    def outcomes(before, after):
        _, text, result = compare_cli(capsys, before, after)
        return text, {(row["status"], row["reason"]) for row in result["token_comparison"]["local"]["rows"]}

    before, again, other = (run(name, data) for name, data in zip(("before", "again", "other"), (*images[:1] * 2, images[1])))
    assert outcomes(before, again)[1] == {(same, None)}
    # Retention can remove the answers as well. Keeping them would still not bring the tokens back.
    unsaved = [run(f"{name}-{retention}", data, retention) for retention in ("failures", "none")
               for name, data in zip(("before", "other"), images)]
    for runs in ((before, other), (before, unsaved[1]), unsaved[:2], unsaved[2:]):
        # Both saved answers read "apple [image data omitted ...]". Their tokens still differ.
        text, rows = outcomes(*runs)
        assert rows == {("different", "image_data_removed")}
        assert "Different · position not saved · 31 → 31 tokens" in text
        assert "Giraffe does not save that data or its tokens" in text and "--retention all" not in text


def test_an_image_never_changes_token_evidence_that_does_not_quote_it():
    # Digests and token bytes are hexadecimal, which is also valid image data.
    record = reply("a", "a" * 40, *STORY)
    evidence = record.answer_tokens.model_copy(deep=True)
    remove_quoted_images(record, ImageData([f"{evidence.sha256}{evidence.request_sha256}{evidence.sequence[0]}"]))
    assert record.answer_tokens == evidence


def story_with_ids(monkeypatch, *ids, **changes):
    """The same text and token bytes every time, with token IDs next to them."""
    return measured_run(monkeypatch, "".join(STORY), deltas=[({"content": piece}, [piece]) for piece in STORY],
                        ids=ids, count=len(STORY), **changes)


def saved(report, folder):
    write_report(report, folder)
    return str(folder)


def compare_cli(capsys, before, after):
    """The exit code, text and JSON of ``giraffe compare``."""
    args = ["compare", after, "--baseline", before]
    capsys.readouterr()
    code = main(args)
    text = capsys.readouterr().out
    assert main([*args, "--output-format", "json"]) == code
    return code, text, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("after,status,position,line", [
    ("Once upon a time", "same_bytes", None, "Same token bytes · 4 tokens"),
    ("Once upon the time", "different", 3, "First different bytes at token 3 · 4 → 4 tokens"),
    ("Once upon a", "different", 3, "First different bytes at token 3 · 4 → 3 tokens"),
])
def test_two_measured_runs_agree_in_every_view(
        monkeypatch, tmp_path, capsys, local_tokenizer, after, status, position, line):
    before = measured_run(monkeypatch, "Once upon a time")
    current = measured_run(monkeypatch, after)
    record = next(record for record in current.requests if record.fixture_id == "pack:story")
    assert record.valid and record.output == after
    paths = saved(before, tmp_path / "before"), saved(current, tmp_path / "after")
    _, text, result = compare_cli(capsys, *paths)
    comparison = result["token_comparison"]["local"]
    assert comparison["rows"] and not any(comparison["unmatched"].values())
    for row in comparison["rows"]:
        assert (row["status"], row["first_difference"]) == (status, position)
    assert "Token comparison at temperature 0" in text and line in text

    write_report(compare_baseline(current, before), tmp_path / "compared")
    assert write_report_html(tmp_path / "compared").status == WRITTEN
    target, = page_payload((tmp_path / "compared" / "report.html").read_text())["detail"]["report"]["baseline"]["targets"]
    assert target["token_comparison"] == comparison


@pytest.mark.parametrize("changes,reason", [
    ({"mode": "logprob_missing", "logprobs": True, "top_logprobs": 0}, "logprobs_not_returned"),
    # The setup check found no token data, so later requests do not ask for it.
    ({"mode": "logprob_missing"}, "logprobs_not_requested"),
    ({"mode": "logprob_rejected"}, "logprobs_not_requested"),
    ({"logprobs": False}, "logprobs_not_requested"),
])
def test_server_without_token_data_is_unknown(monkeypatch, tmp_path, capsys, local_tokenizer, changes, reason):
    before = saved(measured_run(monkeypatch, "Once upon a time"), tmp_path / "before")
    after = saved(measured_run(monkeypatch, "Once upon a time", **changes), tmp_path / "after")
    _, text, result = compare_cli(capsys, before, after)
    rows = result["token_comparison"]["local"]["rows"]
    assert {(row["status"], row["reason"], *row["sides"]) for row in rows} == {("unknown", reason, "current")}
    assert "0 different" in text and "0 identical" in text


@pytest.mark.parametrize("damaged", [
    {"request_sha256": "x"}, {"request_sha256": "x", "reason": "unheard_of"},
    {"request_sha256": "x", "reason": "request_failed", "count": 3},
    {"request_sha256": "x", "identity": "id", "count": -4, "sha256": "x", "sha256_without_stop": "x", "text_sha256": "x"},
    {"request_sha256": "x", "identity": "id", "count": 2, "sha256": "x", "sha256_without_stop": "x", "text_sha256": "x", "sequence": ["1"]},
])
def test_damaged_token_evidence_is_a_clear_error(tmp_path, capsys, damaged):
    path = write_report(token_report("before", *STORY), tmp_path / "before")
    after = saved(token_report("after", *STORY), tmp_path / "after")
    raw = json.loads(path.read_text())
    raw["requests"][0]["answer_tokens"] = damaged
    path.write_text(json.dumps(raw))
    assert main(["compare", after, "--baseline", str(path)]) not in (0, 1, 2)
    assert "answer_tokens" in capsys.readouterr().err


@pytest.mark.parametrize("change", [
    {"sequence": [piece.encode().hex() for piece in (*STORY[:3], " times")]}, {"sha256": "0" * 64},
    {"sha256_without_stop": "0" * 64},
])
def test_a_saved_token_list_that_does_not_match_its_digest_is_a_clear_error(tmp_path, capsys, change):
    path = write_report(token_report("before", *STORY), tmp_path / "before")
    after = saved(token_report("after", *STORY), tmp_path / "after")
    raw = json.loads(path.read_text())
    raw["requests"][0]["answer_tokens"].update(change)
    path.write_text(json.dumps(raw))
    assert main(["compare", after, "--baseline", str(path)]) not in (0, 1, 2)
    assert "answer_tokens" in capsys.readouterr().err


def test_every_saved_reason_has_wording():
    saved_reasons = get_args(get_args(AnswerTokens.model_fields["reason"].annotation)[0])
    assert saved_reasons and set(saved_reasons) <= REASONS.keys()


@pytest.mark.parametrize("listed,earlier,final,reason", [
    ("{}", {"completion_tokens": 1}, 2, None),
    ("{}", {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 0}}, 2, None),
    # The final event leaves out a reasoning count that an earlier one gave.
    ("{}", {"completion_tokens": 2, "completion_tokens_details": {"reasoning_tokens": 1}}, 2, "reasoning_or_tool_call"),
    ("{}", {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 1}}, 1, "reasoning_or_tool_call"),
    # SGLang's place for the count.
    ("{}", {"completion_tokens": 2, "reasoning_tokens": 1}, 2, "reasoning_or_tool_call"),
    ("{}", {"completion_tokens": 1, "reasoning_tokens": 0}, 2, None),
    # The same reasoning, with a space that the reply leaves out.
    (" {}", {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 1}}, 1, "reasoning_or_tool_call"),
    (" {}", {"completion_tokens": 1}, 1, None),
    # The events contradict each other.
    ("{}", {"completion_tokens": 3}, 1, "token_data_incomplete"),
    ("{}", {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 9}}, 2, "reasoning_or_tool_call"),
])
def test_every_usage_event_counts(monkeypatch, local_tokenizer, listed, earlier, final, reason):
    four, five = (measured_run(monkeypatch, answer, deltas=[({"content": answer}, [listed.format(answer)],
                                                             {"prompt_tokens": 5, **earlier})],
                               count=final, reasoning_tokens=None) for answer in ("4", "5"))
    # Both runs asked the same question. Only the replies differ.
    for after, status in ((four, "same_bytes"), (five, "different")):
        rows = compare_tokens(after.requests, four.requests)["rows"]
        assert rows and {(row["status"], row["reason"]) for row in rows} == {
            ("unknown", reason) if reason else (status, None)}


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("usage", [{"reasoning_tokens": 2}, {"completion_tokens_details": {"reasoning_tokens": 2}}],
                         ids=["sglang", "nested"])
def test_reasoning_that_the_server_counts_is_unknown_even_inside_the_answer(
        monkeypatch, tmp_path, capsys, local_tokenizer, usage, finish, stream):
    pieces = ("<think>", "two", " plus", " two", "</think>", "4")[:6 if finish == "stop" else 4]

    def run(name, usage):
        shape = ({"deltas": [({"content": piece}, [piece]) for piece in pieces], "reasoning_tokens": None} if stream else
                 {"whole": {"logprobs": {"content": entries(*pieces)}}, "logprobs": True})
        return saved(measured_run(monkeypatch, "".join(pieces), count=len(pieces), finish=finish, usage=usage, **shape), tmp_path / name)

    for before, after, expected in (
            (run("before", usage), run("after", usage), ("unknown", "reasoning_or_tool_call")),
            (run("uncounted", None), run("zero", {"reasoning_tokens": 0}), ("same_bytes", None))):
        rows = compare_cli(capsys, before, after)[2]["token_comparison"]["local"]["rows"]
        assert rows and {(row["status"], row["reason"]) for row in rows} == {expected}


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("extra,usage", [
    *(({field: [{"type": "reasoning.text", "text": "Two."}] if field == "reasoning_details" else "Two."}, None)
      for field in REASONING_FIELDS),
    ({}, {"reasoning_tokens": 1}), ({}, {"completion_tokens_details": {"reasoning_tokens": 1}}),
])
def test_reasoning_that_the_reasoning_check_sees_is_never_compared(monkeypatch, local_tokenizer, extra, usage, stream):
    message = {"role": "assistant", "content": "4", **extra}
    shape = ({"deltas": [(message, ["4"])], "reasoning_tokens": None} if stream else
             {"whole": {"message": message, "logprobs": {"content": entries("4")}}, "logprobs": True})
    report = measured_run(monkeypatch, "4", count=1, usage=usage, reasoning_effort="none", **shape)
    asked = [record for record in report.requests if record.answer_tokens]
    assert asked and {(record.reasoning_off.result, record.answer_tokens.reason) for record in asked} == {
        ("mismatch" if extra else "unverified_usage", "reasoning_or_tool_call")}


@pytest.mark.parametrize("details,usage,comparable,observed", [
    ([{"type": "reasoning.text", "text": "Two."}], {}, False, True),
    (None, {"reasoning_tokens": 1}, False, True),
    ([{"type": "reasoning.text", "text": " "}], {}, False, False),
    ([{"type": "reasoning.encrypted", "data": "opaque"}], {}, False, False),
    (None, {"reasoning_tokens": 0}, True, False),
])
def test_token_comparison_exclusion_does_not_prove_reasoning(monkeypatch, local_tokenizer, details, usage,
                                                          comparable, observed):
    delta = {"content": "4", "reasoning_details": details}
    report = measured_run(monkeypatch, "4", deltas=[(delta, ["4"])], count=1, reasoning_tokens=None,
                          usage=usage, retention="none")
    asked = [record for record in report.requests if record.answer_tokens]
    assert asked
    for record in asked:
        assert record.answer_tokens.reason == (None if comparable else "reasoning_or_tool_call")
        assert record.missing_reasons["first_reasoning_ms"] == ("reasoning_untimed" if observed else "no_reasoning")
        assert record.missing_reasons["reasoning_tokens"] == ("no_reasoning_tokens" if observed else "no_reasoning")


def city_call(city):
    return {"name": "weather", "arguments": json.dumps({"city": city})}


@pytest.mark.parametrize("reason,first,second,server", [
    ("token_data_incomplete", {}, {}, {"count": 33}),
    ("reasoning_or_tool_call", {}, {}, {"count": 2, "reasoning_tokens": 1}),
    ("token_count_missing", {}, {}, {"count": 0}),
    ("token_data_incomplete", {"function_call": city_call("Rome")}, {"function_call": city_call("Oslo")}, {"count": 1}),
    ("token_data_incomplete", {"function_call": city_call("Rome")}, {"function_call": city_call("Oslo")},
     {"count": 1, "finish": "length"}),
    ("reasoning_or_tool_call", {"tool_calls": [{"index": 0, "id": "a", "type": "function", "function": city_call("Rome")}]},
     {"tool_calls": [{"index": 0, "id": "b", "type": "function", "function": city_call("Oslo")}]},
     {"count": 9, "finish": "tool_calls"}),
    ("reasoning_or_tool_call", *({"reasoning_details": [{"type": "reasoning.text", "text": text}]} for text in ("Rome", "Oslo")),
     {"count": 1}),
], ids=["hidden_reasoning", "one_hidden_reasoning_token", "no_count", "function_call", "function_call_cut_off", "tool_call",
        "reasoning_details"])
def test_streamed_replies_with_unlisted_content_are_unknown(monkeypatch, local_tokenizer, reason, first, second, server):
    runs = [measured_run(monkeypatch, "Checking", deltas=[({"content": "Checking"}, ["Checking"]), (extra, None)], **server)
            for extra in (first, second)]
    for before, after in (runs, runs[:1] * 2):
        rows = compare_tokens(after.requests, before.requests)["rows"]
        assert rows and {(row["status"], row["reason"]) for row in rows} == {("unknown", reason)}


@pytest.mark.parametrize("changes", [{"prompt": "Tell a joke"}, {"seed": 7}, {"temperature": .5}])
def test_measured_runs_with_other_prompts_or_settings_do_not_match(
        monkeypatch, tmp_path, capsys, local_tokenizer, changes):
    before = saved(measured_run(monkeypatch, "Once upon a time"), tmp_path / "before")
    after = saved(measured_run(monkeypatch, "Once upon a time", **changes), tmp_path / "after")
    _, text, result = compare_cli(capsys, before, after)
    assert result["token_comparison"]["local"]["rows"] == []
    assert "No prompts could be compared" in text


@pytest.mark.parametrize("browser", [False, True], ids=["command line", "browser"])
def test_a_saved_configuration_that_runs_again_asks_the_same_requests(monkeypatch, tmp_path, capsys, local_tokenizer, browser):
    options = {"temperature": 0.0, "top_p": 1.0, "seed": 7, "logprobs": True, "top_logprobs": 0, "response_format": schema("y", "x"),
               "chat_template_kwargs": {"villain": "Bob", "hero": "Alice", "rate": 0.5}}
    before = saved(measured_run(monkeypatch, "Once upon a time", **options), tmp_path / "before")
    text = json.dumps(json.loads((tmp_path / "before" / "report.json").read_text())["manifest"]["config"]["request_options"])
    if browser:
        if not (node := shutil.which("node")):
            pytest.skip("Node.js is not installed")
        script = "process.stdout.write(JSON.stringify(JSON.parse(process.argv[1])))"
        text = subprocess.run([node, "-e", script, text], capture_output=True, text=True, check=True).stdout
        assert '"temperature":0,"top_p":1,' in text
    after = saved(measured_run(monkeypatch, "Once upon a time", **json.loads(text)), tmp_path / "after")
    comparison = compare_cli(capsys, before, after)[2]["token_comparison"]["local"]
    assert {row["status"] for row in comparison["rows"]} == {"same_bytes"}
    assert comparison["unmatched"] == {"baseline": 0, "current": 0}


def test_ids_returned_next_to_the_token_data_decide_over_equal_bytes(monkeypatch, tmp_path, capsys, local_tokenizer):
    before = saved(story_with_ids(monkeypatch, [10], [11], [12], [13]), tmp_path / "before")
    after = saved(story_with_ids(monkeypatch, [10], [11], [99], [13]), tmp_path / "after")
    assert "First difference at token 3 · 4 → 4 tokens" in compare_cli(capsys, before, after)[1]
    # An event without its IDs leaves the list incomplete.
    partial = saved(story_with_ids(monkeypatch, [10], None, [12], [13]), tmp_path / "partial")
    rows = compare_cli(capsys, before, partial)[2]["token_comparison"]["local"]["rows"]
    assert {(row["status"], row["reason"], *row["sides"]) for row in rows} == {("unknown", "token_data_incomplete", "current")}


def whole_story(monkeypatch, **fields):
    """The same text and token bytes every time, in one reply that is not streamed."""
    return measured_run(monkeypatch, "".join(STORY), whole={"logprobs": {"content": entries(*STORY)}, **fields},
                        count=len(STORY), logprobs=True)


def test_ids_in_sglang_meta_info_decide_over_equal_bytes(monkeypatch, tmp_path, capsys, local_tokenizer):
    before, again, after = (saved(whole_story(monkeypatch, response_token_ids=ids, meta_info={
        "output_token_logprobs": [[-.1, token_id, piece] for token_id, piece in zip(ids, STORY)]}), tmp_path / name)
        for name, ids in (("before", [10, 11, 12, 13]), ("again", [10, 11, 12, 13]), ("after", [10, 11, 99, 13])))
    assert "First difference at token 3 · 4 → 4 tokens" in compare_cli(capsys, before, after)[1]
    _, text, result = compare_cli(capsys, before, again)
    assert "Identical · 4 tokens" in text and "0 different, 0 unknown, 2 identical" in text
    assert {row["compared_by"] for row in result["token_comparison"]["local"]["rows"]} == {"ids"}


def test_equal_bytes_never_read_as_identical_tokens(monkeypatch, tmp_path, capsys, local_tokenizer):
    # The server sends IDs in a field that Giraffe does not know.
    before, after = (saved(whole_story(monkeypatch, new_field={"ids": ids}), tmp_path / str(ids[2]))
                     for ids in ([10, 11, 12, 13], [10, 11, 99, 13]))
    _, text, result = compare_cli(capsys, before, after)
    assert "Same token bytes · 4 tokens" in text and "0 different, 0 unknown, 2 with the same bytes, 0 identical" in text
    assert "Different tokens can have the same bytes." in text
    comparison = result["token_comparison"]["local"]
    assert comparison["status"] == "same_bytes"
    assert {(row["status"], row["compared_by"]) for row in comparison["rows"]} == {("same_bytes", "bytes")}


@pytest.mark.parametrize("ids,line", [
    (None, "Same token bytes, different ending · stop → length"), ((1, 2, 3, 4), "Same tokens, different ending · stop → length")])
def test_a_different_ending_says_what_was_compared(ids, line):
    before, after = (reply("x", *STORY, reported=entries(*STORY, ids=ids), finish_reason=end) for end in ("stop", "length"))
    row, = describe_token_comparison(compare_tokens([after], [before]))["rows"]
    assert row["result"] == line


def test_only_a_live_comparison_can_use_tokens_that_are_not_saved(monkeypatch, tmp_path, capsys, local_tokenizer):
    before = story_with_ids(monkeypatch, [10], [11], [12], [13])
    live = story_with_ids(monkeypatch, [10], [11], [99], [13], retention="none", keep=True)
    rows = compare_baseline(live, before).baseline["targets"][0]["token_comparison"]["rows"]
    assert {(row["status"], row["first_difference"]) for row in rows} == {("different", 3)}
    # The saved runs give the same verdict. Only the position is gone.
    paths = saved(before, tmp_path / "before"), saved(live, tmp_path / "after")
    rows = compare_cli(capsys, *paths)[2]["token_comparison"]["local"]["rows"]
    assert {(row["status"], row["reason"], *row["sides"]) for row in rows} == {("different", "sequence_not_saved", "current")}


def test_run_with_baseline_prints_the_comparison(monkeypatch, local_tokenizer):
    from giraffe.summary_text import token_comparison_lines

    before = measured_run(monkeypatch, "Once upon a time", retention="failures")
    current = measured_run(monkeypatch, "Once upon the time")
    target, = api_report(compare_baseline(current, before))["baseline"]["targets"]
    lines = token_comparison_lines(target["token_comparison"], "local")
    assert any("Different · position not saved · 4 → 4 tokens" in line for _, line in lines)
    assert any("the baseline run did not keep every reply" in line for _, line in lines)


@pytest.mark.realtime(reason="Runs the browser's result code in Node.")
def test_browser_shows_the_same_rows_without_a_verdict_colour():
    records = [reply("a", *STORY), reply("b", *STORY, payload={**PAYLOAD, "seed": 1}, workload={"case_id": "<b>odd</b>"}),
               reply("c", *STORY, payload={**PAYLOAD, "seed": 2}, reported=[])]
    after = [records[0], reply("b2", "Twice", payload={**PAYLOAD, "seed": 1}, workload={"case_id": "<b>odd</b>"}), records[2]]
    comparison = describe_token_comparison(compare_tokens(after, records))
    run_render_checks("const comparison=" + json.dumps(comparison) + r""";
const page=token_comparison=>detail(report([check('correctness','pass')],
  {baseline:{status:'inconclusive',summary:'',targets:[{target:'local',checks:[],token_comparison}]}}));
const html=page(comparison),section=html.slice(html.indexOf('token-comparison'));
assert(html.includes('Token comparison at temperature 0'));
assert(html.includes('1 different, 1 unknown, 1 with the same bytes, 0 identical'));
for(const row of comparison.rows)assert(section.includes(row.result));
assert(!html.includes('<b>odd</b>')&&html.includes('&lt;b&gt;odd&lt;/b&gt;'));
assert(!page(null).includes('Token comparison at temperature 0'));
assert(html.includes('No check-level measurements were compared.'));
assert(page({...comparison,rows:comparison.rows.filter(row=>row.status==='unknown')}).includes('No measurements were compared.'));
""")
