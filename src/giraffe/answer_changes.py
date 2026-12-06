"""Per-question correctness changes between a baseline and a current run (observed, never a verdict input)."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any

from .models import RequestRecord
from .reporting import _without_answer_excerpts

CATEGORIES = ("correct_to_incorrect", "incorrect_to_correct", "unchanged_correct", "unchanged_incorrect", "unscored")
CHANGED = ("correct_to_incorrect", "incorrect_to_correct")
REASONS = ("only_in_one_run", "question_changed", "repeated_unpaired", "extra_repeats", "unidentified")
METHOD = ("Requests are matched when they ask the same question with the same expected answer in the same scenario; "
          "scenario names include concurrency and load point, so changed settings leave requests unmatched. "
          "Generated cache-busting first lines are ignored. Repeated questions are paired only when one run "
          "gave the same outcome every time, so the changes do not depend on request order. "
          "Tool conversations and live multi-user turns depend on earlier answers and stay unmatched. "
          "These are observed changes; they do not change pass/fail or the regression verdict.")
_SIDES = ("baseline", "current")
_EXCLUDED_SCENARIOS = {"client_cancel", "client_deadline", "sglang_cancel", "backend_cancel"}
_GENERIC_CHECKS = {"access", "serving", "first_output", "generation"}
_NONCE = re.compile(r"\A(?:Notes )?[0-9a-f]{32}\n")
_QUESTION_CHARS = 160


def _scorable(record: RequestRecord, target: str) -> bool:
    return (record.target == target and record.identity is None and not record.intentional
            and record.scenario not in _EXCLUDED_SCENARIOS
            and record.evaluation is not None and record.evaluation.scorer != "none")


def _state(record: RequestRecord) -> str:
    return {True: "correct", False: "incorrect"}.get(record.score, "unscored")


def _without_nonce(message: Any) -> Any:
    # Load, Prefix and Multi-user prompts start with a generated cache-busting line; only a leading one is removed.
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return {**message, "content": _NONCE.sub("", message["content"], count=1)}
    return message


def _last_line(text: str) -> str:
    return next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")


def _without_filler(message: Any) -> Any:
    # Generated filler is sized per run to a token target, so its length differs between runs;
    # the instruction (last line) and the token targets identify the question instead.
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return {**message, "content": _last_line(message["content"])}
    return message


def item_identity(record: RequestRecord) -> str | None:
    """A cross-run identity for the question asked, or None when its input may depend on an earlier answer."""
    evaluation = record.evaluation
    if (evaluation is None or not evaluation.messages or record.tool_conversation is not None
            or (record.workload.get("session_id") and record.workload.get("mode") == "live")):
        return None
    evidence = evaluation.model_dump(mode="json", by_alias=True)
    body = {name: evidence.get(name) for name in
            ("scorer", "expected", "expected_provided", "rubric", "schema", "tool_expectation")}
    messages = [_without_nonce(message) for message in evidence["messages"]]
    # Set only where Giraffe generated filler to a token target (Load combinations, prepared sessions);
    # saved-prompt and request-pack inputs carry real text and keep their full messages.
    preparation = record.workload.get("input_preparation")
    if preparation is not None:
        messages = [_without_filler(message) for message in messages]
        body["input_target"] = {"requested_input_tokens": record.requested_input_tokens,
                                "requested_output_tokens": record.requested_output_tokens,
                                "target_tokens": (preparation or {}).get("target_tokens")}
    body["messages"] = messages
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def _check(record: RequestRecord) -> str:
    return str(next((check for check in record.check_ids if check not in _GENERIC_CHECKS),
                    record.check_ids[0] if record.check_ids else record.scenario))


def _question(record: RequestRecord) -> str | None:
    messages = record.evaluation.messages if record.evaluation else []
    content = next((message.get("content") for message in reversed(messages)
                    if isinstance(message, dict) and message.get("role") == "user"), None)
    if not isinstance(content, str):
        return None
    # The question is at the end; Load and context prompts start with filler.
    content = _last_line(_NONCE.sub("", content, count=1))
    if not content:
        return None
    return content if len(content) <= _QUESTION_CHARS else content[:_QUESTION_CHARS - 1].rstrip() + "…"


def _side(record: RequestRecord) -> dict[str, Any]:
    return {"request_id": record.id, "outcome": _state(record), "score": record.score,
            "score_message": _without_answer_excerpts(record.score_message) if record.score_message else record.score_message}


def _pair(old: list[RequestRecord], new: list[RequestRecord]):
    """Pair a repeated question only when one side is uniform and covers the other side (order independent)."""
    old = sorted(old, key=lambda record: (_state(record), record.id))
    new = sorted(new, key=lambda record: (_state(record), record.id))
    for label, uniform, other in (("baseline", old, new), ("current", new, old)):
        if len({_state(record) for record in uniform}) == 1 and len(uniform) >= len(other):
            taken = uniform[:len(other)]
            pairs = list(zip(taken, other)) if label == "baseline" else list(zip(other, taken))
            return pairs, label, len(uniform) - len(other)
    return None


def _category(old: RequestRecord, new: RequestRecord) -> str:
    before, after = _state(old), _state(new)
    if "unscored" in (before, after):
        return "unscored"
    if before == after:
        return f"unchanged_{before}"
    return f"{before}_to_{after}"


def answer_changes(current: list[RequestRecord], baseline: list[RequestRecord], target: str) -> dict[str, Any] | None:
    """Count per-question correctness transitions for one target; None when neither run has a scorable request."""
    records = {"baseline": [r for r in baseline if _scorable(r, target)],
               "current": [r for r in current if _scorable(r, target)]}
    if not any(records.values()):
        return None
    unmatched = {reason: dict.fromkeys(_SIDES, 0) for reason in REASONS}
    groups: dict[str, dict[tuple[str, str, str], list[RequestRecord]]] = {side: defaultdict(list) for side in _SIDES}
    hashes: dict[str, dict[tuple[str, str], set[str]]] = {side: defaultdict(set) for side in _SIDES}
    for side in _SIDES:
        for record in records[side]:
            digest = item_identity(record)
            if digest is None:
                unmatched["unidentified"][side] += 1
                continue
            groups[side][(record.scenario, record.fixture_id, digest)].append(record)
            hashes[side][(record.scenario, record.fixture_id)].add(digest)
    counts = dict.fromkeys(CATEGORIES, 0)
    changes: dict[str, list[dict[str, Any]]] = {category: [] for category in CHANGED}
    for key in sorted(set(groups["baseline"]) | set(groups["current"])):
        old, new = groups["baseline"].get(key, []), groups["current"].get(key, [])
        if not old or not new:
            side = "baseline" if old else "current"
            item = key[:2]
            reason = ("question_changed" if len(hashes["baseline"].get(item, ())) == 1 == len(hashes["current"].get(item, ()))
                      else "only_in_one_run")
            unmatched[reason][side] += len(old or new)
            continue
        paired = _pair(old, new)
        if paired is None:
            unmatched["repeated_unpaired"]["baseline"] += len(old)
            unmatched["repeated_unpaired"]["current"] += len(new)
            continue
        pairs, surplus_side, surplus = paired
        unmatched["extra_repeats"][surplus_side] += surplus
        repeats = max(len(old), len(new))
        for before, after in pairs:
            category = _category(before, after)
            counts[category] += 1
            if category in changes:
                changes[category].append({"check": _check(after), "scenario": after.scenario,
                                          "fixture_id": after.fixture_id, "question": _question(after),
                                          "repeats": repeats, "baseline": _side(before), "current": _side(after)})
    for items in changes.values():
        items.sort(key=lambda item: (item["check"], item["scenario"], item["fixture_id"], item["current"]["request_id"]))
    return {"counts": counts,
            "scorable": {side: len(records[side]) for side in _SIDES},
            "unmatched": {**{side: sum(reason[side] for reason in unmatched.values()) for side in _SIDES},
                          "reasons": unmatched},
            "changes": changes, "method": METHOD}


def total_answer_changes(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Sum per-target counts for the comparison summary; None when no target recorded them."""
    entries = [entry for entry in entries if entry]
    if not entries:
        return None
    return {"counts": {category: sum(entry["counts"].get(category, 0) for entry in entries) for category in CATEGORIES},
            "unmatched": {side: sum(entry["unmatched"].get(side, 0) for entry in entries) for side in _SIDES}}
