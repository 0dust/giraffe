"""Compare the exact tokens two runs generated for the same prompt at temperature 0.

When a result is definite:

1. Every reply in both runs is a plain answer with complete evidence. A reply with separate reasoning or a tool call
   is unknown, because servers do not show which tokens they leave out around those. The list has to be as long as
   the server's own token count, and it has to be the whole answer:
   - IDs may come with the log probabilities or in a list of their own. A list of its own has to give every listed
     token one ID, and IDs given twice have to agree.
   - Tokens with bytes, with or without IDs: the listed text equals the answer. Only spaces around it and one
     last token, which may be the stop token, can be extra. One counted token may be missing from the list when
     the text matches exactly and the request sets no stop option. Then only the model's own stop token can have
     ended the reply, so that is the missing one. With a stop option, the answer may already show what ended it,
     and the missing token could be part of a character that the server lists as one entry.
   - Tokens with IDs only: nothing shows which text an ID stands for, so only the count speaks for the list.
     An answer with reasoning inside is unknown.
   The server's count is trusted. Tokens that it neither shows, counts nor lists cannot be noticed, and neither can
   a count that is too low by as many tokens as the list leaves out or merges.
2. All replies in one run agree on their tokens, text, token count and finish reason.
3. Servers report the stop token in different ways, so it never decides a result. The last listed token may
   be the stop token when the answer is complete without it or the request sets a stop option. Then the reply has
   two readings: with that token and without it. The runs are different only when no reading of one matches a
   reading of the other.
4. The runs are identical only when their listed tokens, text, token counts and finish reasons all match.
   When only the finish reasons differ, the result is "same tokens, different ending".

Everything else is unknown.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import hashlib
from itertools import repeat
import json
import re
from typing import Any

from . import states
from .conditions import condition_for
from .models import AnswerTokens, RequestRecord, RequestSpec, tokens_sha256

IDENTICAL, DIFFERENT, UNKNOWN = "identical", "different", "unknown"
SIDES = ("baseline", "current")
# These checks ask the same prompts in every run. Load and multi-user tests vary what runs together.
CHECKS = frozenset({"correctness", "json", "context"})
# Options that only ask the server to report more leave the generated tokens unchanged.
_EVIDENCE_OPTIONS = frozenset({"logprobs", "top_logprobs", "stream_options", "return_token_ids",
                               "return_tokens_as_token_ids", "return_output_ids_in_sglext"})
# Numbers that no prompt can show. The browser sends a saved 0.0 as 0 when it runs a configuration again.
_SAMPLING_NUMBERS = frozenset({"temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"})
_REPLACEMENT_CHARACTER = "\ufffd".encode()

# Why a prompt has no result, and what to change. A null step means the reason already says it.
REASONS: dict[str, tuple[str, str | None]] = {
    "temperature_not_zero": ("Temperature was not 0", "Set request_options.temperature to 0."),
    "request_failed": ("A request did not complete", None),
    "reasoning_or_tool_call": (
        "The reply has separate reasoning or a tool call, so nothing shows that every token is listed",
        "To compare reasoning, have the server return it inside the answer: start llama.cpp with "
        "--reasoning-format none, or vLLM without --reasoning-parser."),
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


def separate_ids(data: dict[str, Any]) -> list[Any] | None:
    """The token IDs that one response event gives outside its log probabilities, or None when it gives none."""
    choices, extension = data.get("choices"), data.get("sglext")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    # vLLM, then SGLang. SGLang's extension holds one list for each choice, and a request asks for one choice.
    groups = [choice.get("token_ids"), choice.get("response_token_ids")]
    if isinstance(extension, dict):
        output_ids = extension.get("output_ids")
        groups += output_ids if isinstance(output_ids, list) else [output_ids]
    found = [group if isinstance(group, list) else [group] for group in groups if group is not None]
    return [token_id for group in found for token_id in group] if found else None


def _entry(value: Any, separate_id: Any = None) -> tuple[int | None, bytes | None]:
    if not isinstance(value, dict):
        return None, None
    # llama.cpp and mlx-lm call it "id". Other servers call it "token_id".
    ids = [item for item in (value.get("id"), value.get("token_id"), separate_id) if item is not None]
    # vLLM's return_tokens_as_token_ids writes the ID in place of the token's text.
    if isinstance(token := value.get("token"), str) and (named := re.fullmatch("token_id:([0-9]{1,19})", token)):
        ids.append(int(named[1]))
    if any(type(item) is not int or item < 0 or item != ids[0] for item in ids):
        return None, None
    raw = value.get("bytes")
    try:
        raw = bytes(raw) if isinstance(raw, list) else None
    except (TypeError, ValueError):
        raw = None
    return ids[0] if ids else None, raw


def _spells(pieces: list[bytes], answer: bytes) -> bool:
    """Whether the listed text is the answer. Servers may strip the spaces around the answer they show."""
    listed = b"".join(pieces)
    return listed.strip() == answer.strip() and answer in listed


def answer_tokens(record: RequestRecord, payload: dict[str, Any], reported: list[Any],
                  *, returned_ids: list[Any] | None = None, unread_content: bool = False, usage_consistent: bool = True,
                  earlier_reasoning_tokens: int | None = None) -> AnswerTokens:
    """Keep what the server reported about this reply's tokens, or why that cannot be compared.

    ``returned_ids`` are the IDs that the server gave outside the log probabilities, in ``reported``.
    The record holds the final usage event only. ``usage_consistent`` says whether earlier events agree with it,
    and ``earlier_reasoning_tokens`` is a count that the final event may leave out. ``unread_content`` says the
    reply also held content that the record does not keep.
    """
    # The model name is left out, because the runs may serve two builds of a model under different names.
    options = {key: value for key, value in payload.items() if key not in _EVIDENCE_OPTIONS | {"model"}}
    for key in _SAMPLING_NUMBERS & options.keys():
        if isinstance(options[key], float) and options[key].is_integer():
            options[key] = int(options[key])
    # Only the order of the options themselves is free. Inside one, such as template arguments or a JSON schema, the
    # order can change the prompt or the reply, so everything there stays as it was sent.
    request_sha256 = hashlib.sha256(json.dumps(sorted(options.items())).encode()).hexdigest()

    def unusable(reason: str) -> AnswerTokens:
        return AnswerTokens(request_sha256=request_sha256, reason=reason)

    if payload.get("temperature") != 0:
        return unusable("temperature_not_zero")
    if record.status != "completed":
        return unusable("request_failed")
    if record.reasoning or record.reasoning_tokens or earlier_reasoning_tokens or record.tool_calls:
        return unusable("reasoning_or_tool_call")
    if not reported and returned_ids:
        reported = [{} for _ in returned_ids]
    if not reported:
        return unusable("logprobs_not_returned" if payload.get("logprobs") is True else "logprobs_not_requested")
    if record.completion_tokens is None:
        return unusable("token_count_missing")
    if unread_content or not usage_consistent or record.finish_reason not in {"stop", "length"}:
        return unusable("token_data_incomplete")

    if returned_ids is not None and len(returned_ids) != len(reported):
        return unusable("token_data_incomplete")
    entries = [_entry(*pair) for pair in zip(reported, repeat(None) if returned_ids is None else returned_ids)]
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
    stopped = record.finish_reason == "stop"
    # Options such as stop, stop_token_ids and include_stop_str_in_output. With one, the answer may show what ended
    # it, so the last token may be the stop token even when the answer needs it.
    sets_stop = any(value and "stop" in key for key, value in options.items())
    may_end_with_stop = stopped and sets_stop
    if identity == "id":
        from .fixtures import final_answer
        if final_answer(record.output)[1]:
            return unusable("reasoning_or_tool_call")  # Only listed text shows that the list holds it.
        complete = unlisted == 0
        may_end_with_stop |= stopped and len(pieces) > 1
    else:
        answer = record.output.encode()
        extra_token = stopped and _spells(pieces[:-1], answer)
        may_end_with_stop |= extra_token
        complete = unlisted == 0 and (extra_token or _spells(pieces, answer))
        # Servers count the stop token but may not list it. It comes last, so it moves no position.
        # An entry without text may be the stop token itself, and then something else is missing.
        complete |= unlisted == 1 and stopped and not sets_stop and all(pieces) and b"".join(pieces) == answer
    if not complete:
        return unusable("token_data_incomplete")

    sequence = [f"{token_id}:{raw.hex()}" if identity == "id+bytes" else str(token_id) if identity == "id" else raw.hex()
                for token_id, raw in entries]
    return AnswerTokens(request_sha256=request_sha256, identity=identity, count=len(sequence), sequence=sequence,
                        sha256=tokens_sha256(sequence),
                        sha256_without_stop=tokens_sha256(sequence[:-1] if may_end_with_stop else sequence),
                        text_sha256=hashlib.sha256(record.output.encode()).hexdigest())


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
