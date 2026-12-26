"""Compare the exact tokens two runs generated for the same prompt at temperature 0.

When a result is definite:

1. Every reply in both runs has complete evidence. The list is as long as the server's own token count. Only a
   stop token may be missing, when the listed text is exactly the reply. The list also has to hold the whole reply:
   - Tokens with bytes, with or without IDs: the bytes hold everything the reply shows, in order. That is the
     reasoning, a marker that ends it, the answer, and the name and arguments of each call.
   - Tokens with IDs only: nothing shows which text an ID stands for, so only the count speaks for the list.
     That is enough for a plain answer, but never for a reply with reasoning or a tool call.
   Tokens that a server neither shows, counts nor lists cannot be noticed.
2. All replies in one run agree on their tokens, text, token count and finish reason.
3. Servers report the stop token in different ways, so it never decides a result. When the last listed token may be
   the stop token, the reply has two readings: with that token and without it. The runs are different only
   when no reading of one matches a reading of the other.
4. The runs are identical only when their listed tokens, text, token counts and finish reasons all match.
   When only the finish reasons differ, the result is "same tokens, different ending".

Everything else is unknown.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import hashlib
import json
from typing import Any

from . import states
from .conditions import condition_for
from .models import AnswerTokens, RequestRecord, RequestSpec

IDENTICAL, DIFFERENT, UNKNOWN = "identical", "different", "unknown"
SIDES = ("baseline", "current")
# These checks ask the same prompts in every run. Load and multi-user tests vary what runs together.
CHECKS = frozenset({"correctness", "json", "context"})
# Options that only ask the server to report more leave the generated tokens unchanged.
_EVIDENCE_OPTIONS = frozenset({"logprobs", "top_logprobs", "stream_options"})
_REPLACEMENT_CHARACTER = "\ufffd".encode()

# Why a prompt has no result, and what to change. A null step means the reason already says it.
REASONS: dict[str, tuple[str, str | None]] = {
    "temperature_not_zero": ("Temperature was not 0", "Set request_options.temperature to 0."),
    "request_failed": ("A request did not complete", None),
    "logprobs_not_requested": (
        "The request did not ask for token data",
        "Set request_options.logprobs to true. Giraffe adds it on its own only to streamed plain-text requests "
        "when the server returns token data."),
    "logprobs_not_returned": (
        "The server returned no token data",
        "llama.cpp needs request_options logprobs: true and top_logprobs: 1. "
        "mlx-lm needs stream: false and request_options.logprobs: true."),
    "token_identity_missing": ("The server did not give every token an ID or exact bytes", None),
    "token_count_missing": (
        "The server did not say how many tokens it generated",
        "For streamed requests, set request_options.stream_options.include_usage to true. Giraffe adds it on its own "
        "unless the server refuses it or request_options sets stream_options."),
    "token_data_incomplete": ("The token data does not match every token the server counted", None),
    "last_token_unclear": ("The replies match up to a last token that may be the stop token", None),
    "identity_differs": ("The runs identify tokens in different ways", None),
    "replies_vary": ("Repeated replies differ within one run", None),
    "text_differs": ("The reported tokens match but the reply text differs", None),
    "token_counts_differ": ("The reported tokens match but the server's token counts differ", None),
}
SEQUENCE_NOT_SAVED = "sequence_not_saved"
FINISH_REASON_DIFFERS = "finish_reason_differs"


def compares_tokens(request: RequestSpec | RequestRecord) -> bool:
    return (request.identity is None and request.scenario not in states.SETUP_PROBE_SCENARIOS
            and not CHECKS.isdisjoint(request.check_ids))


def _entry(value: Any) -> tuple[int | None, bytes | None]:
    if not isinstance(value, dict):
        return None, None
    # llama.cpp and mlx-lm call it "id". Other servers call it "token_id".
    ids = [value[key] for key in ("id", "token_id") if value.get(key) is not None]
    if any(type(item) is not int or item < 0 or item != ids[0] for item in ids):
        return None, None
    raw = value.get("bytes")
    try:
        raw = bytes(raw) if isinstance(raw, list) else None
    except (TypeError, ValueError):
        raw = None
    return ids[0] if ids else None, raw


def _reply_text(record: RequestRecord) -> bytes:
    """What the reply said, without the call IDs a server makes up for each reply."""
    text = record.reasoning + record.output
    if record.tool_calls:
        text += json.dumps([call["function"] for call in record.tool_calls], sort_keys=True)
    return text.encode()


def _shows_reply(record: RequestRecord, pieces: list[bytes]) -> bool:
    """Whether the listed text holds all the reply shows: reasoning, the marker that ends it, answer and calls."""
    # A marker's text may be empty. A byte that no text contains keeps its place in the list.
    joined = b"".join(piece or b"\xff" for piece in pieces)
    start = joined.find(record.reasoning.encode())
    end = start + len(record.reasoning.encode())
    position = joined.find(record.output.encode(), end)
    if start < 0 or position < 0:
        return False
    if record.reasoning:
        if not record.output.strip():
            # Call syntax looks like a marker, so only reasoning that was cut off needs none.
            return record.finish_reason == "length" and not record.tool_calls
        if not joined[end:position].strip():
            return False
    # Servers change the spaces in arguments.
    rest = b"".join(joined[position + len(record.output.encode()):].split())
    for call in record.tool_calls:
        for part in (call["function"]["name"], call["function"].get("arguments") or ""):
            text = b"".join(part.encode().split())
            if not text or text not in rest:
                return False
            rest = rest.partition(text)[2]
    return True


def answer_tokens(record: RequestRecord, payload: dict[str, Any], reported: list[Any],
                  *, unread_content: bool = False, usage_consistent: bool = True,
                  earlier_reasoning_tokens: int | None = None) -> AnswerTokens:
    """Keep what the server reported about this reply's tokens, or why that cannot be compared.

    The record holds the final usage event only. ``usage_consistent`` says whether earlier events agree with it,
    and ``earlier_reasoning_tokens`` is a count that the final event may leave out. ``unread_content`` says the
    reply also held content that the record does not keep.
    """
    options = {key: value for key, value in payload.items() if key not in _EVIDENCE_OPTIONS | {"model"}}
    request_sha256 = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()

    def unusable(reason: str) -> AnswerTokens:
        return AnswerTokens(request_sha256=request_sha256, reason=reason)

    if payload.get("temperature") != 0:
        return unusable("temperature_not_zero")
    if record.status != "completed":
        return unusable("request_failed")
    if not reported:
        return unusable("logprobs_not_returned" if payload.get("logprobs") is True else "logprobs_not_requested")
    if record.completion_tokens is None:
        return unusable("token_count_missing")
    from .fixtures import final_answer
    answer, inline_reasoning, _ = final_answer(record.output)
    reasoning_tokens = record.reasoning_tokens or earlier_reasoning_tokens or 0
    if (unread_content or not usage_consistent
            # A call that the record does not hold.
            or record.finish_reason not in {"stop", "length"} and not record.tool_calls
            # Reasoning that the server counted but does not show, or left out of the count.
            or reasoning_tokens and not (record.reasoning.strip() or inline_reasoning)
            or reasoning_tokens + bool(answer.strip()) > record.completion_tokens):
        return unusable("token_data_incomplete")

    entries = [_entry(value) for value in reported]
    pieces = [raw for _, raw in entries]
    # An ID or bytes given for only some tokens would hide a difference if it were ignored.
    has_id, has_bytes = ({entry[part] is not None for entry in entries} for part in (0, 1))
    if len(has_id) > 1 or len(has_bytes) > 1:
        return unusable("token_identity_missing")
    if has_id == {True}:
        # llama.cpp gives a character built from several tokens the last token's ID and all of its bytes.
        identity = "id+bytes" if has_bytes == {True} else "id"
    elif all(raw and _REPLACEMENT_CHARACTER not in raw for raw in pieces):
        identity = "bytes"
    else:
        # vLLM writes a partial character as U+FFFD, so different tokens can look the same.
        return unusable("token_identity_missing")

    # The server has to list every token it counted. One missing token makes every later position wrong.
    unlisted = record.completion_tokens - len(pieces)
    # Servers count the stop token but may not list it. It comes last, so it moves no position.
    # An entry without text may be the stop token itself, and then something else is missing.
    only_stop_unlisted = (unlisted == 1 and record.finish_reason == "stop"
                          and all(pieces) and b"".join(pieces) == record.output.encode())
    ids_only = None in pieces
    covered = (not (record.reasoning or inline_reasoning or record.tool_calls) if ids_only
               else _shows_reply(record, pieces))
    if not (unlisted == 0 or only_stop_unlisted) or not covered:
        return unusable("token_data_incomplete")

    # The last token is certainly not the stop token when the reply was cut off or needs that token.
    may_end_with_stop = record.finish_reason != "length" and (
        len(pieces) > 1 if ids_only else _shows_reply(record, pieces[:-1]))

    def digest(tokens: list[str]) -> str:
        return hashlib.sha256("\n".join(tokens).encode()).hexdigest()

    sequence = [f"{token_id}:{raw.hex()}" if identity == "id+bytes" else str(token_id) if identity == "id" else raw.hex()
                for token_id, raw in entries]
    return AnswerTokens(request_sha256=request_sha256, identity=identity, count=len(sequence), sequence=sequence,
                        sha256=digest(sequence),
                        sha256_without_stop=digest(sequence[:-1] if may_end_with_stop else sequence),
                        text_sha256=hashlib.sha256(_reply_text(record)).hexdigest())


def _first_difference(old: list[str], new: list[str]) -> int:
    return next((position for position, (left, right) in enumerate(zip(old, new), 1) if left != right),
                min(len(old), len(new)) + 1)


def _compare(replies: dict[str, list[RequestRecord]]) -> dict[str, Any]:
    def result(status: str, reason: str | None = None, sides: Iterable[str] = (), position: int | None = None):
        return {"status": status, "reason": reason, "sides": list(sides), "first_difference": position}

    for reason in REASONS:
        if sides := [side for side in SIDES if any(reply.answer_tokens.reason == reason for reply in replies[side])]:
            return result(UNKNOWN, reason, sides)
    if sides := [side for side in SIDES if any(reply.completion_tokens is None for reply in replies[side])]:
        return result(UNKNOWN, "token_count_missing", sides)
    if len({reply.answer_tokens.identity for side in SIDES for reply in replies[side]}) > 1:
        return result(UNKNOWN, "identity_differs")
    if sides := [side for side in SIDES if len({
            (reply.answer_tokens.sha256, reply.answer_tokens.sha256_without_stop, reply.answer_tokens.text_sha256,
             reply.completion_tokens, reply.finish_reason) for reply in replies[side]}) > 1]:
        return result(UNKNOWN, "replies_vary", sides)
    # The replies in a run agree on all of that, so any one of them stands for the run.
    old, new = (replies[side][0] for side in SIDES)
    if old.answer_tokens.sha256 != new.answer_tokens.sha256:
        readings = ({reply.answer_tokens.sha256, reply.answer_tokens.sha256_without_stop} for reply in (old, new))
        if set.intersection(*readings):
            return result(UNKNOWN, "last_token_unclear")
        sequences = {side: next((reply.answer_tokens.sequence for reply in replies[side]
                                 if reply.answer_tokens.sequence is not None), None) for side in SIDES}
        if missing := [side for side in SIDES if sequences[side] is None]:
            return result(DIFFERENT, SEQUENCE_NOT_SAVED, missing)
        return result(DIFFERENT, position=_first_difference(sequences["baseline"], sequences["current"]))
    if old.answer_tokens.text_sha256 != new.answer_tokens.text_sha256:
        return result(UNKNOWN, "text_differs")
    if old.completion_tokens != new.completion_tokens:
        return result(UNKNOWN, "token_counts_differ")
    if old.finish_reason != new.finish_reason:
        return result(DIFFERENT, FINISH_REASON_DIFFERS)
    return result(IDENTICAL)


def _scope(record: RequestRecord) -> str:
    label = condition_for(record.scenario)["label"]
    concurrency = record.workload.get("concurrency")
    return f"{label} · {concurrency} at once" if concurrency else label


def compare_tokens(current: list[RequestRecord], baseline: list[RequestRecord]) -> dict[str, Any] | None:
    """Compare one target's replies. Repeats of a prompt must agree within a run before the runs are compared."""
    prompts: dict[tuple, dict[str, list[RequestRecord]]] = defaultdict(lambda: {side: [] for side in SIDES})
    not_recorded = dict.fromkeys(SIDES, 0)
    for side, records in zip(SIDES, (baseline, current)):
        for record in records:
            if not compares_tokens(record) or record.sent is False:
                continue
            if record.answer_tokens is None:
                not_recorded[side] += 1
                continue
            key = record.scenario, record.workload.get("concurrency"), record.answer_tokens.request_sha256
            prompts[key][side].append(record)
    if not not_recorded["current"] and not any(replies["current"] for replies in prompts.values()):
        return None
    rows, unmatched = [], dict.fromkeys(SIDES, 0)
    for replies in prompts.values():
        if missing := [side for side in SIDES if not replies[side]]:
            unmatched["current" if missing == ["baseline"] else "baseline"] += 1
            continue
        sample = replies["current"][0]
        rows.append({"prompt": sample.workload.get("case_id") or sample.fixture_id, "scope": _scope(sample),
                     "scenario": sample.scenario, **_compare(replies),
                     **{side: {"request_id": replies[side][0].id, "replies": len(replies[side]),
                               "length": replies[side][0].answer_tokens.count,
                               "finish_reason": replies[side][0].finish_reason} for side in SIDES}})
    order = (DIFFERENT, UNKNOWN, IDENTICAL)
    rows.sort(key=lambda row: (order.index(row["status"]), row["prompt"], row["scenario"], row["scope"]))
    counts = {status: sum(row["status"] == status for row in rows) for status in order}
    return {"status": next((status for status in order if counts[status]), UNKNOWN), "counts": counts, "rows": rows,
            "unmatched": unmatched, "not_recorded": not_recorded}


def _count(number: int, noun: str) -> str:
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _runs(sides: list[str]) -> str:
    return "both runs" if len(sides) == 2 else f"the {sides[0]} run"


def _result_text(row: dict[str, Any]) -> str:
    old, new = (row[side] for side in SIDES)
    lengths = f"{old['length']:,} → {_count(new['length'], 'token')}" if None not in (old["length"], new["length"]) else ""
    if row["status"] == IDENTICAL:
        return f"Identical · {_count(new['length'], 'token')}"
    if row["reason"] == FINISH_REASON_DIFFERS:
        return f"Same tokens, different ending · {old['finish_reason'] or 'unknown'} → {new['finish_reason'] or 'unknown'}"
    if row["status"] == DIFFERENT:
        position = (f"First difference at token {row['first_difference']:,}" if row["first_difference"] is not None
                    else "Different · position not saved")
        return f"{position} · {lengths}"
    reason = REASONS[row["reason"]][0]
    return f"Unknown · {reason}" + (f" ({_runs(row['sides'])})" if row["sides"] else "")


def describe_token_comparison(comparison: dict[str, Any]) -> dict[str, Any]:
    """Add the wording shared by the terminal, browser and exported report."""
    rows, counts = comparison["rows"], comparison["counts"]
    notes = []
    if unsaved := {side for row in rows if row["reason"] == SEQUENCE_NOT_SAVED for side in row["sides"]}:
        sides = [side for side in SIDES if side in unsaved]
        notes.append(f"The first different token is unavailable because {_runs(sides)} did not keep every reply. "
                     f"Rerun {'them' if len(sides) == 2 else 'it'} keeping response text for all requests (--retention all).")
    if any(row["status"] == DIFFERENT and 1 in (row[side]["replies"] for side in SIDES) for row in rows):
        notes.append("Some prompts that differ were sent once in a run, so normal variation between replies was not measured. "
                     "Requests sent at the same time can change tokens even at temperature 0.")
    notes.extend(REASONS[reason][1] for reason in dict.fromkeys(row["reason"] for row in rows)
                 if reason in REASONS and REASONS[reason][1])
    # Without a record on the other side, nothing shows whether that run asked the prompt.
    if only := [f"{comparison['unmatched'][side]:,} only in the {side} run" for side, other in zip(SIDES, reversed(SIDES))
                if comparison["unmatched"][side] and not comparison["not_recorded"][other]]:
        notes.append(f"Prompts not compared: {', '.join(only)}. The prompt, request settings or concurrency differ.")
    if sides := [side for side in SIDES if comparison["not_recorded"][side]]:
        notes.append(f"Token data was not recorded in {_runs(sides)}. Rerun {'them' if len(sides) == 2 else 'it'} "
                     "with this Giraffe version.")
    return {**comparison, "title": "Token comparison at temperature 0",
            "headline": f"{counts[DIFFERENT]:,} different, {counts[UNKNOWN]:,} unknown, {counts[IDENTICAL]:,} identical"
                        if rows else "No prompts could be compared",
            "rows": [{**row, "result": _result_text(row),
                      "replies": f"{row['baseline']['replies']:,} → {row['current']['replies']:,}"}
                     for row in rows],
            "notes": notes}
