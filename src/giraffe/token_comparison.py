"""Compare the exact tokens two runs generated for the same prompt at temperature 0.

When a result is definite:

1. Every reply in both runs is a plain answer with complete evidence. A reply with a tool call, or with reasoning
   that the server returns or counts separately, is unknown, because servers do not show which tokens they leave out
   around those. The list has to be as long as the server's own token count, and it has to be the whole answer:
   - IDs may come with the log probabilities or in lists of their own. Each such list has to give every listed
     token one ID, and all IDs given for a token have to agree.
   - Tokens with bytes, with or without IDs: the listed text equals the answer. Only spaces around it and one
     last token, which may be the stop token, can be extra. One counted token may be missing from the list when
     the text matches exactly and the request sets no stop option. Then only the model's own stop token can have
     ended the reply, so that is the missing one. With a stop option, the answer may already show what ended it,
     and the missing token could be part of a character that the server lists as one entry.
   - Tokens with IDs only: nothing shows which text an ID stands for, so only the count speaks for the list.
     An answer with reasoning inside is unknown.
   The server's count is trusted. Tokens that it neither shows, counts nor lists cannot be noticed, and neither can
   a count that is too low by as many tokens as the list leaves out or merges.
2. All replies in one run agree on their tokens, text, token count and finish reason. The run has the readings of
   rule 3 that any of its replies has.
3. Servers report the stop token in different ways, so it never decides a result. The last listed token may
   be the stop token when the answer is complete without it or the request sets a stop option. Then the reply has
   two readings: with that token and without it. The runs are different only when no reading of one matches a
   reading of the other.
4. Tokens with IDs are compared by their IDs alone. Their bytes only show that the list is complete, because servers
   can show a token's text with a later token, as llama.cpp does while the text may begin a stop string. For the
   same reason, IDs in one run are never compared with bytes in the other.
5. The runs are identical only when their token IDs, text, token counts and finish reasons all match. Different
   tokens can have the same bytes, so without IDs the result is "same bytes", and a position is the first token
   whose bytes differ.
   When only the finish reasons differ, the result is "same tokens, different ending".

Everything else is unknown.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import hashlib
import json
import re
from typing import Any

from . import states
from .conditions import condition_for
from .models import AnswerTokens, RequestRecord, RequestSpec, tokens_sha256

IDENTICAL, SAME_BYTES, DIFFERENT, UNKNOWN = "identical", "same_bytes", "different", "unknown"
SIDES = ("baseline", "current")
# These checks ask the same prompts in every run. Load and multi-user tests vary what runs together.
CHECKS = frozenset({"correctness", "json", "context"})
# Options that only ask the server to report more leave the generated tokens unchanged.
_EVIDENCE_OPTIONS = frozenset({"logprobs", "top_logprobs", "stream_options", "return_token_ids",
                               "return_tokens_as_token_ids", "return_output_ids_in_sglext", "return_meta_info"})
# Numbers that no prompt can show. The browser sends a saved 0.0 as 0 when it runs a configuration again.
_SAMPLING_NUMBERS = frozenset({"temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"})
_REPLACEMENT_CHARACTER = "\ufffd".encode()

# Why a prompt has no result, and what to change. A null step means the reason already says it.
REASONS: dict[str, tuple[str, str | None]] = {
    "temperature_not_zero": ("Temperature was not 0", "Set request_options.temperature to 0."),
    "request_failed": ("A request did not complete", None),
    "reasoning_or_tool_call": (
        "The reply has reasoning or a tool call, and nothing shows that every token is listed",
        "To compare reasoning, have the server return it inside the answer: start llama.cpp with "
        "--reasoning-format none, or vLLM without --reasoning-parser. This does not work when the server also counts "
        "reasoning tokens."),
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
    "identity_differs": (
        "Only some replies have token IDs",
        "Token IDs cannot be compared with token bytes. Request token IDs in both runs or in neither."),
    "replies_vary": ("Repeated replies differ within one run", None),
    "text_differs": ("The reported tokens match but the reply text differs", None),
    "token_counts_differ": ("The reported tokens match but the server's token counts differ", None),
}
COMPARED_BY_BYTES = (
    "Giraffe found no token IDs in some replies and compared the bytes of their tokens. Different tokens can have the "
    "same bytes. To get token IDs, set request_options.return_token_ids to true on vLLM, or "
    "request_options.return_output_ids_in_sglext to true on SGLang.")
SEQUENCE_NOT_SAVED = "sequence_not_saved"
IMAGE_DATA_REMOVED = "image_data_removed"
FINISH_REASON_DIFFERS = "finish_reason_differs"


def compares_tokens(request: RequestSpec | RequestRecord) -> bool:
    return (request.identity is None and request.scenario not in states.SETUP_PROBE_SCENARIOS
            and not CHECKS.isdisjoint(request.check_ids))


def separate_ids(data: dict[str, Any]) -> dict[str, list[Any]]:
    """The token IDs that one response event gives outside its log probabilities, by the field that holds them.

    Servers can add fields that are not read here. Then the tokens are compared by their bytes, and the result says so.
    """
    choices, extension = data.get("choices"), data.get("sglext")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    found = {name: choice.get(name) for name in ("token_ids", "response_token_ids")}  # vLLM, then SGLang.
    if isinstance(extension, dict):
        # One list for each choice, and a request asks for one choice.
        lists = extension.get("output_ids")
        found["sglext"] = lists[0] if isinstance(lists, list) and len(lists) == 1 else lists
    if isinstance(meta := choice.get("meta_info"), dict):
        # SGLang's (log probability, token ID, text) for each token.
        triples = meta.get("output_token_logprobs")
        found["meta_info"] = ([triple[1] if isinstance(triple, list) and len(triple) == 3 else triple for triple in triples]
                              if isinstance(triples, list) else triples)
    return {name: ids if isinstance(ids, list) else [ids] for name, ids in found.items() if ids is not None}


def _entry(value: Any, *separate: Any) -> tuple[int | None, bytes | None]:
    if not isinstance(value, dict):
        return None, None
    # llama.cpp and mlx-lm call it "id". Other servers call it "token_id".
    ids = [*(item for item in (value.get("id"), value.get("token_id")) if item is not None), *separate]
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
                  *, returned_ids: dict[str, list[Any]] | None = None, separate_reasoning: bool = False,
                  unread_content: bool = False, usage_consistent: bool = True) -> AnswerTokens:
    """Keep what the server reported about this reply's tokens, or why that cannot be compared.

    ``reported`` is the log probability list, and ``returned_ids`` are the IDs given outside it, by field.
    The record holds the final usage event only. ``usage_consistent`` says whether earlier events agree with it,
    and ``separate_reasoning`` whether any event returned reasoning apart from the answer or counted its tokens.
    ``unread_content`` says the reply also held content that the record does not keep.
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
    if separate_reasoning or record.tool_calls:
        return unusable("reasoning_or_tool_call")
    separate = list((returned_ids or {}).values())
    if not reported:
        reported = [{} for _ in max(separate, key=len, default=[])]
    if not reported:
        return unusable("logprobs_not_returned" if payload.get("logprobs") is True else "logprobs_not_requested")
    if record.completion_tokens is None:
        return unusable("token_count_missing")
    if unread_content or not usage_consistent or record.finish_reason not in {"stop", "length"}:
        return unusable("token_data_incomplete")

    if any(len(ids) != len(reported) for ids in separate):
        return unusable("token_data_incomplete")
    entries = [_entry(*parts) for parts in zip(reported, *separate)]
    pieces = [raw for _, raw in entries]
    # An ID or bytes given for only some tokens would hide a difference if it were ignored.
    has_id, has_bytes = ({entry[part] is not None for entry in entries} for part in (0, 1))
    if len(has_id) > 1 or len(has_bytes) > 1:
        return unusable("token_identity_missing")
    if has_id == {True}:
        identity = "id"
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
    if has_bytes == {False}:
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

    sequence = [str(token_id) if identity == "id" else raw.hex() for token_id, raw in entries]
    return AnswerTokens(request_sha256=request_sha256, identity=identity, count=len(sequence), sequence=sequence,
                        sha256=tokens_sha256(sequence),
                        sha256_without_stop=tokens_sha256(sequence[:-1] if may_end_with_stop else sequence),
                        text_sha256=hashlib.sha256(record.output.encode()).hexdigest())


def _first_difference(old: list[str], new: list[str]) -> int:
    return next((position for position, (left, right) in enumerate(zip(old, new), 1) if left != right),
                min(len(old), len(new)) + 1)


def _compare(replies: dict[str, list[RequestRecord]]) -> dict[str, Any]:
    def result(status: str, reason: str | None = None, sides: Iterable[str] = (), position: int | None = None):
        return {"status": status, "reason": reason, "sides": list(sides), "first_difference": position,
                "compared_by": None if status == UNKNOWN else "bytes" if by_bytes else "ids"}

    for reason in REASONS:
        if sides := [side for side in SIDES if any(reply.answer_tokens.reason == reason for reply in replies[side])]:
            return result(UNKNOWN, reason, sides)
    if sides := [side for side in SIDES if any(reply.completion_tokens is None for reply in replies[side])]:
        return result(UNKNOWN, "token_count_missing", sides)
    if len({reply.answer_tokens.identity for side in SIDES for reply in replies[side]}) > 1:
        return result(UNKNOWN, "identity_differs")
    if sides := [side for side in SIDES if len({
            (reply.answer_tokens.sha256, reply.answer_tokens.text_sha256, reply.completion_tokens, reply.finish_reason)
            for reply in replies[side]}) > 1]:
        return result(UNKNOWN, "replies_vary", sides)
    # The replies in a run agree on all of that, so any one of them stands for the run.
    old, new = (replies[side][0] for side in SIDES)
    by_bytes = old.answer_tokens.identity == "bytes"
    if old.answer_tokens.sha256 != new.answer_tokens.sha256:
        readings = ({digest for reply in replies[side] for digest in (
            reply.answer_tokens.sha256, reply.answer_tokens.sha256_without_stop)} for side in SIDES)
        if set.intersection(*readings):
            return result(UNKNOWN, "last_token_unclear")
        sequences = {side: next((reply.answer_tokens.sequence for reply in replies[side]
                                 if reply.answer_tokens.sequence is not None), None) for side in SIDES}
        if missing := [side for side in SIDES if sequences[side] is None]:
            quotes_image = any(replies[side][0].answer_tokens.quotes_image for side in missing)
            return result(DIFFERENT, IMAGE_DATA_REMOVED if quotes_image else SEQUENCE_NOT_SAVED, missing)
        return result(DIFFERENT, position=_first_difference(sequences["baseline"], sequences["current"]))
    if old.answer_tokens.text_sha256 != new.answer_tokens.text_sha256:
        return result(UNKNOWN, "text_differs")
    if old.completion_tokens != new.completion_tokens:
        return result(UNKNOWN, "token_counts_differ")
    if old.finish_reason != new.finish_reason:
        return result(DIFFERENT, FINISH_REASON_DIFFERS)
    return result(SAME_BYTES if by_bytes else IDENTICAL)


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
    order = (DIFFERENT, UNKNOWN, SAME_BYTES, IDENTICAL)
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
    if row["status"] == SAME_BYTES:
        return f"Same token bytes · {_count(new['length'], 'token')}"
    if row["reason"] == FINISH_REASON_DIFFERS:
        return f"Same {'token bytes' if row['compared_by'] == 'bytes' else 'tokens'}, different ending · {old['finish_reason'] or 'unknown'} → {new['finish_reason'] or 'unknown'}"
    if row["status"] == DIFFERENT:
        first = "First different bytes" if row["compared_by"] == "bytes" else "First difference"
        position = (f"{first} at token {row['first_difference']:,}" if row["first_difference"] is not None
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
    if any(row["reason"] == IMAGE_DATA_REMOVED for row in rows):
        notes.append("The first different token is unavailable for replies that repeat image data, because Giraffe "
                     "does not save that data or its tokens.")
    if any(row["compared_by"] == "bytes" for row in rows):
        notes.append(COMPARED_BY_BYTES)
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
            "headline": f"{counts[DIFFERENT]:,} different, {counts[UNKNOWN]:,} unknown, "
                        + (f"{counts[SAME_BYTES]:,} with the same bytes, " if counts[SAME_BYTES] else "")
                        + f"{counts[IDENTICAL]:,} identical"
                        if rows else "No prompts could be compared",
            "rows": [{**row, "result": _result_text(row),
                      "replies": f"{row['baseline']['replies']:,} → {row['current']['replies']:,}"}
                     for row in rows],
            "notes": notes}
