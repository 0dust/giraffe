"""Exact token comparison between two runs at temperature 0."""

import functools
import itertools
import json
from typing import get_args

import pytest

from giraffe.cli import main
from giraffe.models import AnswerTokens, RequestRecord
from giraffe.report_html import WRITTEN, write_report_html
from giraffe.reporting import _has_response, _retained, _without_response, compare_baseline, write_report
from giraffe.run_wire import api_report
from giraffe.runner import run_suite
from giraffe.token_comparison import REASONS, _compare, answer_tokens, compare_tokens, describe_token_comparison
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


def reply(name, *pieces, reported=None, payload=PAYLOAD, text=None, workload=None, unread_content=False, **changes):
    reported = entries(*pieces) if reported is None else reported
    record = RequestRecord(**{
        "id": name, "target": "local", "fixture_id": "pack:story", "scenario": "pack_control",
        "check_ids": ["correctness"], "started_at": "now", "status": "completed", "valid": True, "sent": True,
        "finish_reason": "stop", "completion_tokens": len(reported), "output": "".join(pieces) if text is None else text,
        "workload": {"case_id": "story", **(workload or {})}, **changes})
    record.answer_tokens = answer_tokens(record, payload, reported, unread_content=unread_content)
    return record


def compare(before, after):
    row, = compare_tokens(after, before)["rows"]
    return row


STORY = ("Once", " upon", " a", " time")


@pytest.mark.parametrize("after,status,position", [
    (STORY, "identical", None),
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
    (broken(reported=entries(*STORY), completion_tokens=36, reasoning_tokens=32), "token_data_incomplete"),
    (broken(reported=entries(*STORY), completion_tokens=36), "token_data_incomplete"),
    (broken(reported=entries(*STORY), completion_tokens=5, reasoning_tokens=32), "token_data_incomplete"),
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


def test_ids_decide_over_equal_bytes_and_bytes_over_equal_ids():
    before = reply("before", *STORY, reported=entries(*STORY, ids=[1, 2, 3, 4]))
    row = compare([before], [reply("after", *STORY, reported=entries(*STORY, ids=[1, 2, 9, 4]))])
    assert (row["status"], row["first_difference"]) == ("different", 3)
    # llama.cpp reports only the last token's ID for a character made of several tokens.
    row = compare([reply("before", "a", "😀", reported=entries("a", "😀", ids=[1, 7]))],
                  [reply("after", "a", "🦀", reported=entries("a", "🦀", ids=[1, 7]))])
    assert (row["status"], row["first_difference"]) == ("different", 2)


def ends(name, *stop, text="4", **changes):
    return reply(name, text, *stop, text=text, **{"completion_tokens": 2, **changes})


def calls(*arguments):
    return {"finish_reason": "tool_calls", "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": "city", "arguments": value}} for value in arguments]}


OK_IDS = [1, 2]


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("first,second", [
    # Every way of reporting the same reply and stop token, against another.
    (ends("a", "<eos>"), ends("b")),
    (ends("a", "<eos>"), ends("b", completion_tokens=1)),
    (ends("a", "<eos>"), ends("b", "<|end|>")),
    (reply("a", reported=entries("4", "<eos>", ids=OK_IDS), text="4"), reply("b", reported=entries("4", "", ids=OK_IDS), text="4")),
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


def test_a_saved_reply_without_a_token_count_is_unknown():
    before, after = reply("before", *STORY), reply("after", *STORY)
    after.completion_tokens = None
    row = compare([before], [after])
    assert (row["status"], row["reason"], row["sides"]) == ("unknown", "token_count_missing", ["current"])


def test_token_evidence_does_not_keep_the_reply():
    # The answer also appears inside the reasoning marker.
    record = reply("x", reported=entries("<think>", "why", "</think>", "think"), reasoning="why", text="think")
    assert record.answer_tokens.count == 4
    saved = _without_response(record).answer_tokens.model_dump(exclude_none=True)
    assert set(saved) == {"request_sha256", "identity", "count", "sha256", "sha256_without_stop",
                          "text_sha256"}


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


def test_reasoning_markers_do_not_make_the_list_incomplete():
    pieces = ("<think>", "two", "</think>", " 4", "<|im_end|>")
    record = reply("marked", reported=entries(*pieces), reasoning="two", text="4", completion_tokens=5)
    assert (record.answer_tokens.reason, record.answer_tokens.count) == (None, 5)


def test_token_id_field_decides_over_equal_bytes():
    def numbered(name, last):
        reported = [{**entry, "token_id": value} for entry, value in zip(entries(*STORY), (1, 2, 3, last))]
        return reply(name, *STORY, reported=reported)

    row = compare([numbered("before", 42)], [numbered("after", 84)])
    assert (row["status"], row["first_difference"]) == ("different", 4)
    assert compare([numbered("before", 42)], [numbered("after", 42)])["status"] == "identical"


STOP_TEXTS = ("<|end|>", "<|eot|>")
STOPS = tuple(stop.encode() for stop in STOP_TEXTS)


THOUGHTS = [(), ("<think>", "two", "</think>"), ("<think>", "4", "</think>")]
ANSWERS = [(" 4",), (" 4", " 2"), ("think",), (b"\xf0\x9f", b"\x98\x80", "A"), (b"\xf0\x9f", b"\x98\x80", "B"), ()]
CALLS = [(), ("<call>", "weather", "(Rome)"), ("<call>", "weather", "(Oslo)")]
# How servers report the same tokens. Everything that the token check reads from one reply varies here, except what
# other tests cover: earlier usage events, content that the record does not keep, and requests without evidence.
REPORTING = {
    "evidence": ["ids and bytes", "bytes", "ids", "stop without id", "only stop has id", "stop without bytes"],
    "stop": ["listed", "listed without text", "counted only", "neither"],
    "thought_shown": ["separate", "separate, only spaces", "inside the answer", "no"],
    "thought_listed": [True, False], "markers_listed": [True, False],
    "thought_counted": [True, False], "thought_tokens_reported": [True, False],
    "call_listed": ["all", "name only", "no"],
    "merged_character": [False, True], "answer_stripped": [False, True],
}


def reported_reply(thought, answer, call, stop, habit):
    def raw(pieces):
        return [piece if isinstance(piece, bytes) else piece.encode() for piece in pieces]

    listed = [(name, name) for name in raw(thought)
              if habit["markers_listed" if name.startswith(b"<") else "thought_listed"]]
    pieces = [b"\xf0\x9f\x98\x80", *raw(answer[2:])] if habit["merged_character"] else raw(answer)
    listed += [(name, name) for name in pieces]
    listed += [(name, name) for name in raw(call[:{"all": 3, "name only": 2, "no": 0}[habit["call_listed"]]])]
    reported = [{"id": name, "bytes": list(piece)} for name, piece in listed]
    if stop and habit["stop"].startswith("listed"):
        reported.append({"id": stop[0].encode(), "bytes": list(stop[0].encode()) if habit["stop"] == "listed" else []})
        last = reported[-1:]
    else:
        last = []
    for entry in reported:
        is_stop = any(entry is item for item in last)
        if habit["evidence"] in {"bytes", "stop without id" if is_stop else "only stop has id"}:
            del entry["id"]
        if habit["evidence"] in {"ids", "stop without bytes" if is_stop else ""}:
            del entry["bytes"]
        if "id" in entry:
            entry["id"] = int.from_bytes(entry["id"], "big")
    text, inner = b"".join(raw(answer)).decode(), "".join(thought[1:-1])
    text = text.strip() if habit["answer_stripped"] else text
    if thought and habit["thought_shown"] == "inside the answer":
        text = "".join(thought) + text
    shown = {"separate": inner, "separate, only spaces": "\n\n"}.get(habit["thought_shown"], "") if thought else ""
    truth = tuple(raw(thought + answer + call + stop))
    return truth, bool(last), reply(
        "x", reasoning=shown, text=text, reported=reported,
        completion_tokens=len(truth) - (not habit["thought_counted"]) * len(thought) - (habit["stop"] == "neither") * len(stop),
        reasoning_tokens=len(thought) if habit["thought_tokens_reported"] else None,
        finish_reason="tool_calls" if call else "stop" if stop else "length",
        tool_calls=[{"id": "x", "type": "function", "function": {"name": "weather", "arguments": call[2]}}] if call else [])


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
    for thought, answer, call, stop in itertools.product(THOUGHTS, ANSWERS, CALLS, [*((stop,) for stop in STOP_TEXTS), ()]):
        if not (answer or call or thought and not stop):
            continue  # Such a reply does not complete.
        if call and answer not in {ANSWERS[0], ()}:
            continue  # Other answers before a call add time and no new case.
        # A habit that changes nothing in this reply keeps its first value.
        applies = {"stop": stop, "call_listed": call, "merged_character": len(answer) == 3,
                   "answer_stripped": answer and str(answer[0]).startswith(" ")}
        varied = {key: values if applies.get(key, thought if key.startswith(("thought", "markers")) else True) else values[:1]
                  for key, values in REPORTING.items()}
        if not thought:
            varied["thought_tokens_reported"] = [False]
        for values in itertools.product(*varied.values()):
            habit = dict(zip(varied, values, strict=True))
            if habit["merged_character"] and habit["stop"] == "neither":
                continue  # A missing part of a character would look like the stop token. No known server does both.
            if thought and habit["thought_shown"] == "no" and not (
                    habit["thought_counted"] or habit["thought_tokens_reported"]):
                continue  # Nothing in such a reply shows that reasoning took place.
            yield reported_reply(thought, answer, call, stop, habit)


def test_every_definite_result_matches_the_true_tokens():
    """Unknown is always allowed. Identical and a position are not, unless they are true."""
    truths, usable = simulated_evidence()
    definite = {key: (record, _without_response(record)) for key, record in usable.items()}
    results = set()
    pairs = itertools.combinations_with_replacement(definite.items(), 2)
    for ((first, first_stop, _), before), ((second, second_stop, _), after) in pairs:
        if before[0].answer_tokens.identity != after[0].answer_tokens.identity:
            continue  # Always unknown.
        # Once retention has removed the replies, only the position may be lost.
        kept, removed = (_compare({"baseline": [old], "current": [new]}) for old, new in zip(before, after))
        assert kept["status"] == removed["status"]
        results.add(kept["status"])
        if kept["status"] == "identical":
            # A stop token that neither server lists is taken to match, as the docs say.
            if not (first_stop or second_stop):
                first, second = (truth[:-1] if truth[-1] in STOPS else truth for truth in (first, second))
            assert first == second
        elif kept["status"] == "different":
            assert first != second
            if kept["first_difference"] is not None:
                position = kept["first_difference"] - 1
                assert first[:position] == second[:position], (first, second)
                assert first[position:position + 1] != second[position:position + 1], (first, second)
    assert results == {"identical", "different", "unknown"}
    # The rule must still accept complete lists, or this test would prove nothing.
    never = truths - {truth for truth, _, _ in definite}
    # Nothing can show the end of reasoning when a call follows it directly.
    assert all(truth[2:4] == (b"</think>", b"<call>") for truth in never)


def test_no_result_depends_on_the_order_of_replies_or_runs():
    usable = {}
    for (truth, _, evidence), record in simulated_evidence()[1].items():
        if b"two" not in truth and b"(Oslo)" not in truth:
            usable.setdefault(truth, {}).setdefault(evidence, record)
    others = [next(iter(records.values())) for records in usable.values()]
    for records in usable.values():
        for one, two in itertools.combinations(records.values(), 2):
            row, swapped = (_compare({"baseline": [old], "current": [new]}) for old, new in ((one, two), (two, one)))
            assert {**row, "sides": None} == {**swapped, "sides": None}
            for other in (one, *others[:6]):
                # The repeats disagree, so their run cannot be compared, whichever reply comes first.
                for repeats in ([one, two], [two, one]):
                    assert _compare({"baseline": [other], "current": repeats})["status"] == "unknown"
                    assert _compare({"baseline": repeats, "current": [other]})["status"] == "unknown"


def tool_reply(name, city, **changes):
    call = {"id": name, "type": "function", "function": {"name": "weather", "arguments": json.dumps({"city": city})}}
    return reply(name, "Checking", **{"finish_reason": "tool_calls", "tool_calls": [call], "completion_tokens": 9, **changes})


@pytest.mark.parametrize("count", [1, 9])
@pytest.mark.parametrize("finish", ["tool_calls", "stop", "length"])
def test_text_beside_a_tool_call_does_not_prove_the_call(finish, count):
    for city in ("Oslo", "Rome"):
        row = compare(*([tool_reply(city_seen, city_seen, finish_reason=finish, completion_tokens=count)]
                        for city_seen in ("Rome", city)))
        assert (row["status"], row["reason"]) == ("unknown", "token_data_incomplete")


def test_tool_call_covered_by_the_token_list():
    def covered(name, city, listed_city):
        # The server writes the arguments with other spaces than the model did.
        reported = entries("Checking", "<call>", "weather", '{"city":', f'"{listed_city}"', "}", "</call>")
        return tool_reply(name, city, reported=reported, completion_tokens=len(reported))

    before = covered("before", "Rome", "Rome")
    assert compare([before], [covered("after", "Rome", "Rome")])["status"] == "identical"
    row = compare([before], [covered("after", "Oslo", "Oslo")])
    assert (row["status"], row["first_difference"]) == ("different", 5)
    assert covered("wrong", "Oslo", "Rome").answer_tokens.reason == "token_data_incomplete"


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
    # A counted reasoning token that the reply does not show is not the stop token.
    ({"pieces": ("4",), "completion_tokens": 2, "reasoning_tokens": 1}, False),
    ({"pieces": ("4",), "completion_tokens": 1, "reasoning_tokens": 1}, False),
    ({"pieces": ("😀",), "completion_tokens": 4, "reasoning_tokens": 3, "finish_reason": "length"}, False),
    ({"pieces": ("<think>", "two", "</think>", "4"), "completion_tokens": 4, "reasoning_tokens": 1}, True),
    # Reasoning inside the reply text is listed with its markers, so only the stop token is missing.
    ({"pieces": ("<think>", "two", "</think>", "4"), "completion_tokens": 5}, True),
    ({"pieces": ("<think>", "two", "</think>", "4"), "completion_tokens": 6}, False),
    # Spaces that differ between the list and the reply do not excuse hidden reasoning.
    ({"pieces": (" 4",), "text": "4", "completion_tokens": 1, "reasoning_tokens": 1}, False),
    ({"pieces": ("4",), "text": " 4", "completion_tokens": 1, "reasoning_tokens": 1}, False),
    ({"pieces": (" 4",), "text": "4", "completion_tokens": 1, "reasoning_tokens": 0}, True),
    # The stop token is listed without text, so the missing token is another one.
    ({"pieces": (), "reported": entries("😀", "", ids=[7, 8]), "text": "😀", "completion_tokens": 3}, False),
    # An empty stop token is not the marker that ends reasoning.
    ({"pieces": (), "reported": entries("why", "4", "", ids=[7, 8, 9]), "reasoning": "why", "text": "4"}, False),
    # The reasoning and the answer can be the same text.
    ({"pieces": ("4", "</think>", "4"), "reasoning": "4", "text": "4"}, True),
    # Only the listed text can show whether the missing token is the stop token.
    ({"pieces": ("two", "</think>", "4"), "text": "4", "completion_tokens": 4}, False),
    # The server counts more reasoning than the whole reply. IDs alone cannot show what the list leaves out.
    ({"pieces": (), "reported": [{"id": 1}, {"id": 2}], "reasoning": "two", "text": "4", "reasoning_tokens": 3}, False),
    ({"pieces": (), "reported": [{"id": 1}, {"id": 2}], "reasoning": "two", "text": "4", "reasoning_tokens": 1}, False),
    # IDs alone are enough for a plain answer only.
    ({"pieces": (), "reported": [{"id": 1}, {"id": 2}], "text": "4 2"}, True),
    ({"pieces": (), "reported": [{"id": 1}, {"id": 2}], "reasoning": "two", "text": "4"}, False),
    ({"pieces": (), "reported": [{"id": 1}, {"id": 2}], "reasoning": "\n\n", "text": "4"}, False),
    ({"pieces": (), "reported": [{"id": 1}, {"id": 2}], "text": "<think>two</think>4"}, False),
    # Reasoning that is only spaces is still reasoning, and its marker has to be listed.
    ({"pieces": ("4", "<eos>"), "reasoning": "\n\n", "text": "4"}, False),
    ({"pieces": ("\n\n", "4", "<eos>"), "reasoning": "\n\n", "text": "4"}, False),
    ({"pieces": ("<think>", "\n\n", "</think>", "\n\n", "4", "<eos>"), "reasoning": "\n\n", "text": "4"}, True),
    # A reply that was cut off while reasoning has no marker yet.
    ({"pieces": ("<think>", "two"), "reasoning": "two", "text": "", "finish_reason": "length"}, True),
    ({"pieces": ("<think>", "two"), "reasoning": "two", "text": "", "finish_reason": "stop"}, False),
    # The server counts every token as reasoning, but the reply also has an answer.
    ({"pieces": ("<think>", "two", "</think>", "4"), "reasoning": "two", "text": "4", "reasoning_tokens": 4}, False),
    # Each call has to be listed, with its arguments.
    ({"pieces": ("Hi", "<call>", "city", "(Rome)"), "text": "Hi", **calls("(Rome)")}, True),
    ({"pieces": ("Hi", "<call>", "city", "(Rome)"), "text": "Hi", **calls("(Rome)", "(Rome)")}, False),
    ({"pieces": ("Hi", "<call>", "city"), "text": "Hi", **calls("")}, False),
    ({"pieces": ("<think>", "two", "<call>", "city", "(Rome)"), "reasoning": "two", "text": "",
      **calls("(Rome)"), "finish_reason": "length"}, False),
    ({"pieces": (), "reported": [{"id": 1}, {"id": 2}], "text": "Hi", **calls("(Rome)")}, False),
    # The server says it made a call, but the reply holds none.
    ({"pieces": STORY, "finish_reason": "tool_calls"}, False),
    # One listed token cannot be both the reasoning and the answer.
    ({"pieces": ("4",), "reasoning": "4", "text": "4", "completion_tokens": 1}, False),
    # The count leaves out reasoning, which hides that the markers are not listed.
    ({"pieces": ("two", "4"), "reasoning": "two", "text": "4", "completion_tokens": 2}, False),
    ({"pieces": (), "reported": entries("two", "", "4", ids=[7, 8, 9]), "reasoning": "two", "text": "4"}, True),
    # One entry holds a character built from two tokens, so later positions are wrong.
    ({"pieces": ("😀", "A"), "completion_tokens": 3, "finish_reason": "length"}, False),
    ({"pieces": ("😀", "A"), "completion_tokens": 4}, False),
    ({"pieces": ("😀", "A"), "completion_tokens": 3}, True),
    # Ollama counts the markers around reasoning but does not list them.
    ({"pieces": ("two", "4"), "reasoning": "two", "text": "4", "completion_tokens": 7}, False),
    ({"pieces": ("two", "4"), "reasoning": "two", "text": "4", "completion_tokens": 3}, False),
    ({"pieces": ("<think>", "two", "</think>", "4"), "reasoning": "two", "text": "4"}, True),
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


def test_reasoning_tokens_are_part_of_the_sequence():
    def reasoned(name, *thought):
        return reply(name, reported=entries(*thought, "</think>", "4"), reasoning="".join(thought), text="4")

    row = compare([reasoned("before", "two", " plus")], [reasoned("after", "two", " and")])
    assert (row["status"], row["first_difference"]) == ("different", 2)


def test_variation_within_a_run_is_not_blamed_on_the_change():
    steady = [reply(f"s{index}", *STORY) for index in range(3)]
    varied = [reply("v0", *STORY), reply("v1", "Twice")]
    row = compare(steady, varied)
    assert (row["status"], row["reason"], row["sides"]) == ("unknown", "replies_vary", ["current"])
    assert (row["baseline"]["replies"], row["current"]["replies"]) == (3, 2)
    assert compare(steady, steady[:1])["status"] == "identical"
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
        "model": "renamed", "stream_options": {"include_usage": True}}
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
    assert compare(before.requests, same.requests)["status"] == "identical"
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
                 deltas=None, finish="stop", count=None, reasoning_tokens=0, **options):
    """One saved question asked through the real client, stream parser and runner.

    ``deltas`` replaces the reply with (delta, listed tokens, optional usage) events. ``count`` is the server's own token count.
    """
    healthy = _Scenario._logprobs

    def data(value):
        return "data", f"data: {json.dumps(value)}\n\n".encode()

    def reply_with_usage(self, payload, mode, output):
        if deltas is None or output != answer:
            events = list(healthy(self, payload, mode, output))
        else:
            events = [("head", 200, [("Content-Type", "text/event-stream"), ("Connection", "close")])]
            events += [data({"choices": [{"index": 0, "delta": delta, "finish_reason": None,
                                          "logprobs": {"content": entries(*tokens)} if tokens else None}],
                             **({"usage": usage[0]} if usage else {})})
                       for delta, tokens, *usage in deltas]
            events += [data({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}), ("data", b"data: [DONE]\n\n")]
        total = len(output.split()) + 1 if count is None else count
        if total and mode != "logprob_rejected":
            events.insert(-1, data({"choices": [], "usage": {
                "prompt_tokens": 5, "completion_tokens": total, "total_tokens": 5 + total,
                **({} if reasoning_tokens is None else {
                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}})}}))
        yield from events

    with monkeypatch.context() as patch, SimEndpoint(mode=mode, first_token_delay=.01) as endpoint:
        patch.setattr(_Scenario, "_logprobs", reply_with_usage)
        endpoint._answer = lambda question: answer if question == prompt else "ready"
        report = run_virtual(patch, run_suite(config(
            endpoint, checks=["correctness"], request_source="request_pack", retention=retention, max_memory_mb=0,
            request_options={"temperature": 0, **options}, request_pack={"version": 1, "cases": [{
                "fixture_id": "story", "messages": [{"role": "user", "content": prompt}],
                "scorer": "exact", "expected": answer}]})))
    return _retained(report)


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
    ("Once upon a time", "identical", None, "Identical · 4 tokens"),
    ("Once upon the time", "different", 3, "First difference at token 3 · 4 → 4 tokens"),
    ("Once upon a", "different", 3, "First difference at token 3 · 4 → 3 tokens"),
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


def test_every_saved_reason_has_wording():
    saved_reasons = get_args(get_args(AnswerTokens.model_fields["reason"].annotation)[0])
    assert saved_reasons and set(saved_reasons) <= REASONS.keys()


@pytest.mark.parametrize("listed,earlier,final,complete", [
    ("{}", {"completion_tokens": 1}, 2, True),
    ("{}", {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 0}}, 2, True),
    # The final event leaves out a reasoning count that an earlier one gave.
    ("{}", {"completion_tokens": 2, "completion_tokens_details": {"reasoning_tokens": 1}}, 2, False),
    ("{}", {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 1}}, 1, False),
    # The same reasoning, with a space that the reply leaves out.
    (" {}", {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 1}}, 1, False),
    (" {}", {"completion_tokens": 1}, 1, True),
    # The events contradict each other.
    ("{}", {"completion_tokens": 3}, 1, False),
    ("{}", {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 9}}, 2, False),
])
def test_every_usage_event_counts(monkeypatch, local_tokenizer, listed, earlier, final, complete):
    four, five = (measured_run(monkeypatch, answer, deltas=[({"content": answer}, [listed.format(answer)],
                                                             {"prompt_tokens": 5, **earlier})],
                               count=final, reasoning_tokens=None) for answer in ("4", "5"))
    # Both runs asked the same question. Only the replies differ.
    for after, status in ((four, "identical"), (five, "different")):
        rows = compare_tokens(after.requests, four.requests)["rows"]
        assert rows and {(row["status"], row["reason"]) for row in rows} == {
            (status, None) if complete else ("unknown", "token_data_incomplete")}


def city_call(city):
    return {"name": "weather", "arguments": json.dumps({"city": city})}


@pytest.mark.parametrize("reason,first,second,server", [
    ("token_data_incomplete", {}, {}, {"count": 33}),
    ("token_data_incomplete", {}, {}, {"count": 2, "reasoning_tokens": 1}),
    ("token_count_missing", {}, {}, {"count": 0}),
    ("token_data_incomplete", {"function_call": city_call("Rome")}, {"function_call": city_call("Oslo")}, {"count": 1}),
    ("token_data_incomplete", {"function_call": city_call("Rome")}, {"function_call": city_call("Oslo")},
     {"count": 1, "finish": "length"}),
    ("token_data_incomplete", {"tool_calls": [{"index": 0, "id": "a", "type": "function", "function": city_call("Rome")}]},
     {"tool_calls": [{"index": 0, "id": "b", "type": "function", "function": city_call("Oslo")}]},
     {"count": 9, "finish": "tool_calls"}),
], ids=["hidden_reasoning", "one_hidden_reasoning_token", "no_count", "function_call", "function_call_cut_off", "tool_call"])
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
assert(html.includes('1 different, 1 unknown, 1 identical'));
for(const row of comparison.rows)assert(section.includes(row.result));
assert(!html.includes('<b>odd</b>')&&html.includes('&lt;b&gt;odd&lt;/b&gt;'));
assert(!page(null).includes('Token comparison at temperature 0'));
assert(html.includes('No check-level measurements were compared.'));
assert(page({...comparison,rows:comparison.rows.filter(row=>row.status==='unknown')}).includes('No measurements were compared.'));
""")
