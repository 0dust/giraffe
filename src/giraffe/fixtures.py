"""Small, versioned serving smoke tests with local, deterministic scoring.

These tasks test selected observable failures, not general model quality. Prompt
lengths are measured in characters. Without the target's tokenizer and chat
template they cannot prove that a token context boundary was exercised.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, deque
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from string import ascii_letters, digits
from types import MappingProxyType
from typing import Any

from jsonschema import SchemaError, ValidationError
from pydantic import ValidationError as ModelValidationError
from referencing.exceptions import Unresolvable

from giraffe import reason_codes as rc
from giraffe import states
from giraffe.cancellation_recipe import any_server_probes
from giraffe.message_content import (accepted_content, image_count, images_omitted, without_images,
                                      without_quoted_images)
from giraffe.models import (CHECK_NAMES, AnswerDiff, AnswerDiffSide, ChoiceDiagnostic, EvaluationEvidence,
                           RecallDiagnostic, RequestPackCase, RequestRecord, RequestSpec, ResponseWarning, RunConfig,
                           ToolCheckOutcome, ToolEvaluation, ToolExpectation,
                           finite_tool_json, validated_json_schema)
from giraffe.question_data import case as question_case
from giraffe.question_data import data as question_data
from giraffe.question_data import pack as question_pack
from giraffe.tool_schema import (MAX_TOOL_JSON_BYTES, ToolSchemaBudgetExceeded, bounded_json_tree,
                                bounded_tool_schema)

FIXTURE_VERSION = "0.3.0"
CONTEXT_SIZING_VERSION = "full-window-v1"
SUITE_VERSION = "0.3.0"
_RESERVED_OPTIONS = {"model", "messages", "stream", "max_tokens", "max_completion_tokens", "n"}
_CONTEXT_POSITION_SEPARATION = 32
REASONING_WITHOUT_ANSWER = "reasoning without final answer"
TRUNCATED_ANSWER = "truncated before a complete answer"
TOOL_CALL_REPLY = "Answered with a tool call"
# Built-in exact fixtures tolerate one trailing period and one layer of emphasis/code/quote
# wrapping. User request packs and custom fixtures (marked by request_source) stay strict.
STRICT_EXACT_SOURCES = {"request_pack", "custom_fixtures"}
_WRAPPERS = (("**", "**"), ("`", "`"), ('"', '"'), ("'", "'"), ("\u201c", "\u201d"))


def deterministic_options(config: RunConfig, options: dict | None = None) -> dict:
    """Default known-answer sampling without overriding user or case settings."""
    options = dict(options or {})
    if "temperature" not in config.request_options and "temperature" not in options:
        options["temperature"] = 0
    return options


def _builtin_case(
    config: RunConfig,
    source: RequestPackCase,
    scenario: str,
    check_ids: list[str],
    *,
    max_tokens: int | None = None,
    expected_metadata: dict[str, Any] | None = None,
    **settings: Any,
) -> RequestSpec:
    unsupported = source.model_fields_set - {"fixture_id", "messages", "scorer", "expected", "schema_", "options"}
    if unsupported:
        raise ValueError(f"Unsupported built-in case fields for {source.fixture_id}: {sorted(unsupported)}")
    if source.scorer == "none" and "expected" in source.model_fields_set:
        raise ValueError(f"Unscored built-in case must omit expected: {source.fixture_id}")
    messages = [message.model_dump() for message in source.messages]
    options = source.options
    if source.scorer in {"exact", "contains", "json"}:
        options = deterministic_options(config, options)
    return RequestSpec(
        fixture_id=source.fixture_id,
        scenario=scenario,
        check_ids=check_ids,
        messages=messages,
        scorer=source.scorer,
        expected=source.expected if expected_metadata is None else expected_metadata,
        # Only an explicit null needs the presence flag in the built-in contract.
        expected_provided=source.expected is None and "expected" in source.model_fields_set,
        schema=source.schema_,
        max_tokens=config.max_output_tokens if max_tokens is None else max_tokens,
        stream=config.stream,
        options=options,
        input_chars=sum(len(message.content) for message in source.messages),
        request_timeout_seconds=config.request_timeout_seconds,
        **settings,
    )


def is_context_recall(record: RequestRecord) -> bool:
    return record.fixture_id.startswith("context.") and record.scenario in {"context", "context_calibration"}


_CONTEXT_SIZES = ("short", "long")
_CONTEXT_LABEL = r"[0-9A-F]{6}"


@functools.cache
def _context_questions() -> tuple[str, str, str, str, str, Mapping[str, str]]:
    value = question_data("context.json")
    fields = {"prefix", "fact", "filler", "suffix", "alternate_suffix", "expected"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("context.json must contain the context fragments and expected labels")
    prefix, fact, filler, suffix, alternate = (value[key] for key in ("prefix", "fact", "filler", "suffix", "alternate_suffix"))
    if not all(isinstance(fragment, str) and fragment for fragment in (prefix, fact, filler, suffix, alternate)):
        raise ValueError("context.json fragments must be non-empty strings")
    fragments = prefix + fact.replace("{expected}", "", 1) + filler + suffix + alternate
    if fact.count("{expected}") != 1 or "{" in fragments or "}" in fragments:
        raise ValueError("context.json fact must contain exactly the {expected} placeholder")
    labels = value["expected"]
    ids = {f"context.{size}.{position}.v2" for size in _CONTEXT_SIZES for position in rc.CONTEXT_POSITIONS}
    if (not isinstance(labels, dict) or set(labels) != ids
            or any(not isinstance(label, str) or not re.fullmatch(_CONTEXT_LABEL, label) for label in labels.values())):
        raise ValueError("context.json must supply a six-character label for each size and position")
    return prefix, fact, filler, suffix, alternate, MappingProxyType(labels)


def _context_request(config: RunConfig, size: str, position: str, *, alternate_suffix: bool = False) -> RequestSpec:
    """Reserve output/template space and bound ASCII input conservatively.

    A character budget deliberately avoids claiming an exact token budget. Even
    an ASCII prompt's token usage depends on the model and its chat template.
    """
    output_budget = config.max_output_tokens
    character_budget = config.context_limit - output_budget - 32
    fixture_id = f"context.{size}.{position}.v2"
    prefix, fact_template, filler_text, suffix, alternate, labels = _context_questions()
    label = labels[fixture_id]
    fact = fact_template.replace("{expected}", label)
    minimum = len(prefix + fact + suffix)
    minimum_filler = min(2, max(0, character_budget - minimum) // _CONTEXT_POSITION_SEPARATION) * _CONTEXT_POSITION_SEPARATION
    desired = character_budget if size == "long" else max(minimum + minimum_filler, character_budget // 3)
    filler_chars = max(0, desired - minimum)
    positions = (["beginning", "middle", "end"] if filler_chars >= 2 * _CONTEXT_POSITION_SEPARATION
                 else ["beginning", "end"] if filler_chars >= _CONTEXT_POSITION_SEPARATION else ["beginning"])
    filler = (filler_text * (filler_chars // len(filler_text) + 1))[:filler_chars]
    insertion = {"beginning": 0, "middle": len(filler) // 2, "end": len(filler)}[position]
    # Whitespace around the injected fact prevents joining it to a filler word.
    body = filler[:insertion] + fact + filler[insertion:]
    if insertion and not body[insertion - 1].isspace():
        body = body[: insertion - 1] + " " + body[insertion:]
    after = insertion + len(fact)
    if after < len(body) and not body[after].isspace():
        body = body[:after] + " " + body[after + 1 :]
    # Tokenizer calibration can retry a gap with the alternate closing after sizing.
    prompt = prefix + body + (alternate if alternate_suffix else suffix)
    return RequestSpec(
        fixture_id=fixture_id,
        scenario="context",
        check_ids=["context", "serving"],
        messages=[{"role": "user", "content": prompt}],
        scorer="exact",
        expected=label,
        max_tokens=output_budget,
        request_timeout_seconds=config.request_timeout_seconds,
        stream=config.stream,
        input_chars=len(prompt),
        context_position=position,
        workload={"position_coverage": {"positions": positions, "reduced": len(positions) < 3,
                                        "minimum_separation_chars": _CONTEXT_POSITION_SEPARATION}},
    )


def short_fixtures(config: RunConfig) -> list[RequestSpec]:
    return [_builtin_case(config, source, "short", ["serving", "first_output", "generation"])
            for source in question_pack("short.json").cases]


def generation_fixtures(config: RunConfig) -> list[RequestSpec]:
    source = question_case("copy.json", "sustained.copy.v3")
    sustained = _builtin_case(config, source, "generation", ["generation", "serving"])
    return [sustained.model_copy(update={
        "fixture_id": "generation.copy.v1",
        "scorer": "none",
        "expected": {"purpose": "observe sustained answer generation"},
        "expected_provided": False,
        "options": source.options,
    })]


def _stop_control(config: RunConfig, stop: RequestSpec) -> RequestSpec:
    if len(stop.messages) != 1:
        raise ValueError("Built-in stop case must contain one copy instruction")
    _, separator, text = stop.messages[0]["content"].partition(": ")
    stops = stop.options.get("stop")
    if not separator or not isinstance(stops, list) or len(stops) != 1 or not isinstance(stops[0], str) or not stops[0]:
        raise ValueError("Built-in stop case must contain copy text and one stop sequence")
    answer, marker, _ = text.partition(stops[0])
    if not marker or answer.strip() != stop.expected:
        raise ValueError("Built-in stop case copy text must contain the expected answer before the stop sequence")
    control = stop.model_copy(deep=True)
    return control.model_copy(update={
        "fixture_id": "limits.stop_control.v1",
        "scenario": "stop_control",
        "scorer": "none",
        "expected": {"text": text},
        "expected_provided": False,
        "options": deterministic_options(config, control.options | {"stop": None}),
    })


def _limit_fixtures(config: RunConfig) -> dict[str, list[RequestSpec]]:
    number_source = question_case("limits.json", "limits.output_cap.v1")
    stop_source = question_case("limits.json", "limits.stop.v1")
    if number_source.scorer != "none" or stop_source.scorer != "exact":
        raise ValueError("Built-in limit cases require an unscored output cap and an exact stop case")
    cap = min(8, config.max_output_tokens)
    disconnect_after_ms = 100
    stop = _builtin_case(config, stop_source, "limits", ["cancellation"])
    limits = [
        _builtin_case(config, number_source, "limits", ["cancellation"],
                      expected_metadata={"maximum_output_tokens": cap}, max_tokens=cap),
        stop,
        _builtin_case(config, number_source.model_copy(deep=True, update={"fixture_id": "limits.client_cancel.v1"}),
                      "client_cancel", ["cancellation"], cancel_after_ms=disconnect_after_ms,
                      expected_metadata={"client_disconnect_after_ms": disconnect_after_ms}),
    ]
    fixtures = {"limits": limits}
    if "cancellation" in config.checks:
        limits.append(_stop_control(config, stop))
        if any_server_probes(config):
            chunks = config.effective_check("cancellation")["cancel_after_chunks"]
            backend = question_case("limits.json", "limits.backend_cancel.v1")
            followup = question_case("limits.json", "limits.backend_cancel.followup.v1")
            if backend.scorer != "none" or followup.scorer != "none":
                raise ValueError("Built-in backend cancellation cases must be unscored")
            backend.options = deterministic_options(config, backend.options)
            followup.options = deterministic_options(config, followup.options)
            fixtures["backend_cancellation"] = [
                _builtin_case(config, backend, "backend_cancel", ["cancellation"], cancel_after_chunks=chunks),
                _builtin_case(config, followup, "backend_cancel_followup", ["cancellation"]),
            ]
    return fixtures


def builtin_fixtures(config: RunConfig) -> dict[str, list[RequestSpec]]:
    """Return reproducible fixtures; the runner reuses them across load levels.

    The runner must enforce the shared request/time/concurrency budget. Fixtures
    do not schedule traffic, prove backend cancellation, or infer token counts.
    JSON is opt-in. Output-cap and cancellation requests intentionally have no
    semantic scorer; their observed protocol and timing behavior is evaluated
    by the runner. Exact scorers intentionally reject explanatory extra text.
    Identifiers are box labels so prompts do not imply access credentials.
    """
    context = [_context_request(config, size, position)
               for size in _CONTEXT_SIZES for position in rc.CONTEXT_POSITIONS]
    context = [spec for spec in context if spec.context_position in spec.workload["position_coverage"]["positions"]]
    for spec in context:
        spec.options = deterministic_options(config)
    long = [
        next((spec for spec in context if spec.fixture_id == "context.long.middle.v2"), context[-1]).model_copy(update={
            "fixture_id": "long.prefill.v2",
            "scenario": "long",
            "check_ids": ["serving"],
        }, deep=True)
    ]
    correctness = [_builtin_case(config, source, "correctness", ["correctness", "serving"])
                   for source in question_pack("correctness.json").cases]
    json_fixtures = ([_builtin_case(config, source, "json", ["json", "serving"])
                      for source in question_pack("structured-json.json").cases] if config.structured_json else [])
    limit_groups = _limit_fixtures(config)
    sustained = [_builtin_case(config, source, "sustained", ["recovery", "serving"])
                 for source in question_pack("copy.json").cases]
    fixtures = {
        "short": short_fixtures(config), "long": long, "context": context, "correctness": correctness,
        "json": json_fixtures, "limits": limit_groups.pop("limits"), "sustained": sustained,
        "generation": generation_fixtures(config), **limit_groups,
    }
    for name, group in fixtures.items():
        if len(group) != len({spec.fixture_id for spec in group}):
            raise ValueError(f"Duplicate fixture IDs in the built-in {name} group")
    return fixtures


def traffic_fixtures(config: RunConfig) -> dict[str, list[RequestSpec]]:
    """Three reproducible request shapes with complete local answer scoring.

    Lengths describe characters and words, not tokenizer-dependent token counts.
    Repeated fixtures intentionally exercise a reproducible canary workload;
    production cache locality and workload coverage must be assessed separately.
    """
    return {
        "short": short_fixtures(config),
        "long_input": [_builtin_case(config, question_case("traffic.json", "traffic.long_input.v1"),
                                     "sustained", ["recovery"])],
        "long_output": [_builtin_case(config, question_case("traffic.json", "traffic.long_output.v1"),
                                      "sustained", ["recovery"])],
    }


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _answer_spans(output: str) -> tuple[list[tuple[int, int]], bool, bool]:
    """Spans of ``output`` that make up the final answer, whether reasoning was stripped, and
    whether it was unclosed. ``final_answer`` joins these spans, so evidence offsets taken
    from them point at exactly the text the scorer compared.

    Tags are matched by name and depth, so nested blocks strip completely. A closing tag at
    depth zero ends prompt-opened reasoning and discards everything before it.
    """
    tags = list(re.finditer(r"<(/?)(think|thinking|reasoning)>", output, re.IGNORECASE))
    if not tags:
        return [(0, len(output))], False, False
    spans: list[tuple[int, int]] = []
    stack: list[str] = []
    cursor = 0
    for tag in tags:
        name = tag[2].lower()
        if not tag[1]:
            if not stack:
                spans.append((cursor, tag.start()))
            stack.append(name)
        elif stack:
            # A mismatched closing tag stays inside the open block.
            if stack[-1] == name:
                stack.pop()
                cursor = cursor if stack else tag.end()
        else:
            spans, cursor = [], tag.end()
    if stack:
        return [], True, True
    spans.append((cursor, len(output)))
    if not "".join(output[start:end] for start, end in spans[:-1]).strip():
        # Reasoning before the answer leaves only whitespace: drop it, as lstrip() would.
        trimmed = []
        for start, end in spans:
            while not trimmed and start < end and output[start].isspace():
                start += 1
            if trimmed or start < end:
                trimmed.append((start, end))
        spans = trimmed
    return [(start, end) for start, end in spans if start < end], True, False


def final_answer(output: str) -> tuple[str, bool, bool]:
    """Return final text, whether reasoning was stripped, and whether it was unclosed."""
    spans, stripped, unclosed = _answer_spans(output)
    return "".join(output[start:end] for start, end in spans), stripped, unclosed


def lenient_exact(text: str, expected: str = "") -> str:
    """Remove one trailing period and one layer of surrounding emphasis, code or quotes."""
    text = text.strip()
    period = not expected.endswith(".") and text.endswith(".")
    text = text[:-1].rstrip() if period else text
    for opening, closing in _WRAPPERS:
        if len(text) > len(opening) + len(closing) and text.startswith(opening) and text.endswith(closing):
            text = text[len(opening):-len(closing)].strip()
            break
    return text[:-1].rstrip() if not expected.endswith(".") and not period and text.endswith(".") else text


def exact_matches(actual: str, expected: str, workload: dict | None = None) -> tuple[bool, bool]:
    """Return (matches, matched only after lenient built-in normalization)."""
    actual, expected = _normalized(actual), _normalized(expected)
    if actual == expected:
        return True, False
    lenient = (workload or {}).get("request_source") not in STRICT_EXACT_SOURCES
    return (True, True) if lenient and lenient_exact(actual, expected) == expected else (False, False)


RECALL_MISS_TEXT: dict[RecallDiagnostic, str] = {
    "different_casing": "format failure: label casing differs",
    "extra_text": "format failure: expected label with extra text",
    "wrong_value": "wrong value",
    "wrong_answer": "wrong answer",
}
_RECALL_TOKEN = re.compile(r"[0-9A-Za-z]+")
# A built-in label, or one with extra characters, which is a different value just as "CC17C40" is.
_RECALL_LABEL = re.compile(rf"{_CONTEXT_LABEL}[0-9A-F]*")
_RECALL_LONE_CODE = re.compile(r"[\W_]*(?=[A-Za-z]*[0-9])[0-9A-Za-z]+[\W_]*")


def _could_be_context_label(token: str) -> bool:
    """Whether a token has the shape of a label. Casing separates "DEAFED" from a word such as "decade"."""
    return bool(_RECALL_LABEL.fullmatch(token.upper())) and (token.isupper() or not token.isalpha())


def _recall_diagnostic(answer: str, expected: str, workload: dict) -> RecallDiagnostic:
    """Describe which labels a missed reply contains, without interpreting the text around them."""
    text, label = answer.lower(), expected.lower()
    if exact_matches(text, label, workload)[0]:
        return "different_casing"
    # A short suffix, as in "cc17c4-1", makes a different label.
    whole = re.compile(rf"(?<![0-9a-z]){re.escape(label)}(?![0-9a-z]|[-_][0-9a-z]{{1,2}}(?![0-9a-z]))")
    present = False
    for match in re.finditer(re.escape(label), text):
        if not whole.match(text, match.start()) or _joins_number(text, *match.span()):
            return "wrong_value"
        present = True
    if any(token.lower() != label and _could_be_context_label(token) for token in _RECALL_TOKEN.findall(answer)):
        return "wrong_value"
    if present:
        return "extra_text"
    # A reply that is only a code is a value, whatever its length.
    return "wrong_value" if _RECALL_LONE_CODE.fullmatch(answer) else "wrong_answer"


def _joins_number(text: str, start: int, end: int) -> bool:
    """Whether a sign, digit or separator next to text[start:end] makes it part of a longer number."""
    joined = False
    # Decimal/group separators join adjacent digits into one numeric token.
    if start < end and (text[start].isdigit() or text[start] in ".,"):
        joined |= bool(start and text[start - 1].isdigit())
        joined |= bool(start and text[start - 1] in "+-−–—" and (start < 2 or not text[start - 2].isalnum()))
        joined |= bool(start >= 2 and text[start - 1] in ".," and text[start - 2].isdigit())
    if start < end and (text[end - 1].isdigit() or text[end - 1] in ".,"):
        joined |= bool(end < len(text) and text[end].isdigit())
        joined |= bool(end + 1 < len(text) and text[end] in ".," and text[end + 1].isdigit())
    return joined


def _contains(actual: str, expected: str) -> bool:
    # Repetitive text can match at every position. After the first match, search for a short
    # prefix and compare the whole text only where the boundaries fit.
    head = expected[:32]
    limit = len(actual) - len(expected) + len(head)
    start = actual.find(expected)
    while start >= 0:
        end = start + len(expected)
        left = expected and expected[0].isalnum() and start and actual[start - 1].isalnum()
        right = expected and expected[-1].isalnum() and end < len(actual) and actual[end].isalnum()
        if not left and not right and not _joins_number(actual, start, end) and actual.startswith(expected, start):
            return True
        start = actual.find(head, start + 1, limit)
    return False


_ASCII_WORD = frozenset(ascii_letters + digits)


def _case_key(char: str) -> str:
    # A fold is one trie key per input character, so ß matches ẞ but never two separate s's.
    # Python's Unicode ignore-case matching groups both dotted and dotless I with i.
    return "i" if char in "İı" else char.casefold()


@functools.lru_cache(maxsize=4)
def _forbidden_patterns(
    forbidden: tuple[str, ...],
) -> tuple[list[dict[str, int]], list[int], list[list[tuple[int, int]]]]:
    """Build an Aho-Corasick trie so overlapping prefixes cost one pass over the reply.

    Cache only a few recent lists. Each can have up to 32,000 characters.
    """
    edges: list[dict[str, int]] = [{}]
    fallback = [0]
    matches: list[list[tuple[int, int]]] = [[]]
    for index, term in enumerate(forbidden):
        needle = _normalized(term)
        state = 0
        for char in needle:
            key = _case_key(char)
            if key not in edges[state]:
                edges[state][key] = len(edges)
                edges.append({})
                fallback.append(0)
                matches.append([])
            state = edges[state][key]
        matches[state].append((index, len(needle)))

    # Link each prefix to its longest proper suffix that is also a prefix.
    pending = deque(edges[0].values())
    while pending:
        state = pending.popleft()
        for key, child in edges[state].items():
            suffix = fallback[state]
            while suffix and key not in edges[suffix]:
                suffix = fallback[suffix]
            fallback[child] = edges[suffix].get(key, 0)
            matches[child].extend(matches[fallback[child]])
            pending.append(child)
    return edges, fallback, matches


def forbidden_matches(answer: str, forbidden: list[str]) -> list[str]:
    """The configured texts (original spelling, config order) found in ``answer``.

    Both sides are whitespace-normalized; case is ignored with Unicode simple case matching (no
    length-changing fold, so ``ß`` is not ``ss``). Unlike ``contains``, a neighbour joins the match
    only when it and the matched edge are both ASCII letters or digits, checked on the original
    characters: ``PWNED`` does not match ``PWNEDX`` but does match in ``你好PWNED`` and ``PWNEDß``,
    since a missed match would be a silent pass.
    """
    if not forbidden:
        return []
    text = _normalized(answer)
    edges, fallback, matches = _forbidden_patterns(tuple(forbidden))
    found: set[int] = set()
    # Bit n-1 says a suffix of length n starts at a valid ASCII boundary. Keep only
    # the last term-length window (at most 1,000 bits), never a copy of the reply.
    window = (1 << max(map(len, forbidden))) - 1
    starts = 0
    seen: dict[int, int] = {}
    previous_word = False
    state = 0
    for end, char in enumerate(text, 1):
        word = char in _ASCII_WORD
        starts = ((starts << 1) | (not (previous_word and word))) & window
        previous_word = word
        key = _case_key(char)
        while state and key not in edges[state]:
            state = fallback[state]
        state = edges[state].get(key, 0)
        if not matches[state] or (word and end < len(text) and text[end] in _ASCII_WORD):
            continue
        # The same state always ends in the same terms. Revisit its suffixes only
        # when a previously rejected start becomes valid in this reply.
        checked = seen.get(state, 0)
        if not starts & ~checked:
            continue
        seen[state] = checked | starts
        for index, length in matches[state]:
            if starts & (1 << (length - 1)):
                found.add(index)
        if len(found) == len(forbidden):
            break
    return [term for index, term in enumerate(forbidden) if index in found]


FORBIDDEN_FOUND = "Forbidden text found:"


def forbidden_message(record: RequestRecord) -> str:
    """The verdict sentence for a record whose final answer contains must_not_contain text.

    It quotes configured texts only (never answer text), so retention never needs to remove it.
    """
    texts = ", ".join(_SURROGATE.sub("\ufffd", json.dumps(text, ensure_ascii=False))
                      for text in record.forbidden_matches or [])
    if record.finish_reason == "length" and not record.reasoning_stripped and not record.reasoning:
        # The server returned no separate reasoning: the cut-off text may be untagged reasoning.
        return (f"{FORBIDDEN_FOUND} {texts}, in an answer cut off at the output cap; "
                "it may be untagged reasoning. Raise the output cap.")
    return f"{FORBIDDEN_FOUND} {texts}."


def _json_equal(actual: Any, expected: Any) -> bool:
    if type(actual) in {int, float} and type(expected) in {int, float}:
        return actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(_json_equal(value, expected[key]) for key, value in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(_json_equal(a, e) for a, e in zip(actual, expected))
    return actual == expected


def _json_answer(output: str, *, allow_fence: bool = True) -> Any:
    answer = output.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, re.DOTALL | re.IGNORECASE)
    if fenced and allow_fence:
        answer = fenced[1]

    def reject_constant(value: str) -> None:
        raise ValueError(f"{value} is not a JSON value")

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON property: {key}")
            result[key] = value
        return result

    return json.loads(answer, parse_constant=reject_constant, object_pairs_hook=unique_keys)


def _incomplete_json(answer: str) -> bool:
    """Whether unparseable answer text is a prefix of JSON, inside an unclosed opening fence or not."""
    text = answer.strip()
    if text.startswith("```") and not re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE):
        text = re.sub(r"\A```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        try:
            json.loads(text)
            return True  # Complete JSON whose closing fence was cut off.
        except (ValueError, RecursionError):
            pass
    try:
        json.loads(text)
        return False
    except json.JSONDecodeError as error:
        tail = text[error.pos:]
        number = re.search(r'(?:^|[\s\[:,])(-?(?:0|[1-9][0-9]*)?(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?)$', text)
        if number and number[1]:
            # Complete just the final numeric token, then let the decoder prove
            # that no earlier syntax error was hidden by the truncated tail.
            token = number[1]
            if (token == "-" or re.fullmatch(r'-?(?:0|[1-9][0-9]*)(?:\.|(?:\.[0-9]+)?[eE][+-]?)', token)):
                completed = text + "0"
                try:
                    json.loads(completed)
                    return True
                except json.JSONDecodeError as partial:
                    if partial.pos == len(completed):
                        return True
        return (error.pos >= len(text) or error.msg.startswith("Unterminated string")
                or bool(tail) and any(word.startswith(tail) for word in ("true", "false", "null")))
    except (ValueError, RecursionError):
        return False


def _equal_json_values(left: Any, right: Any) -> bool:
    """JSON has one numeric category; booleans are a distinct category."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal_json_values(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(_equal_json_values(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _parsed_tool_arguments(arguments: Any, schema: dict) -> dict:
    if not isinstance(arguments, str):
        raise ValueError("arguments must be JSON text")
    if not arguments.strip():
        # Some servers send "" for a no-argument call; treat it as the empty object.
        arguments = "{}"
    if len(arguments.encode("utf-8")) > MAX_TOOL_JSON_BYTES:
        raise ToolSchemaBudgetExceeded
    value = _json_answer(arguments, allow_fence=False)
    finite_tool_json(value)
    bounded_json_tree(value)
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be an object")
    bounded_tool_schema(schema, instance=value).validate(value)
    return value


def reasoning_budget(record: RequestRecord) -> bool:
    if record.valid or record.finish_reason != "length":
        return False
    answer, stripped, _ = final_answer(record.output)
    if answer.strip():
        return False
    if record.status == "completed" and record.error_code == rc.REASONING_BUDGET_EXHAUSTED:
        # The client writes this diagnostic only after observing reasoning, so it
        # is itself the evidence; retention may since have cleared the reasoning.
        return True
    return (record.status == "failed" and record.error_code == rc.NO_ANSWER_OUTPUT
        and (bool(record.reasoning.strip()) or stripped or record.reasoning_stripped or (record.reasoning_tokens or 0) > 0))


def matched_calls(expected: list, names: list, values: list) -> list[int] | None:
    """Map each expected call to a distinct returned call, or None.

    Parallel calls are unordered: calls match as a multiset by name and canonical
    arguments; expectations without arguments match any remaining call by name.
    """
    if len(expected) != len(names):
        return None
    free, assignment = list(range(len(names))), [0] * len(expected)
    for wildcard in (False, True):
        for index, item in enumerate(expected):
            if (item.arguments is None) is not wildcard:
                continue
            match = next((j for j in free if names[j] == item.name and (
                wildcard or _equal_json_values(values[j], item.arguments))), None)
            if match is None:
                return None
            free.remove(match)
            assignment[index] = match
    return assignment


def _tool_calls_outcome(expectation: ToolExpectation, record: RequestRecord) -> ToolCheckOutcome:
    calls, expected_calls = record.tool_calls, expectation.expected_calls
    truncated = record.finish_reason == "length"
    unverified = ToolCheckOutcome(status="inconclusive", message="Truncated tool-call completion cannot establish complete capability.")
    if not calls:
        return unverified if truncated else ToolCheckOutcome(status="fail", message="Missing parsed tool call; JSON answer text is not a tool call.")
    if len(calls) > len(expected_calls) or len(calls) < len(expected_calls) and not truncated:
        return ToolCheckOutcome(status="fail", message="Wrong tool-call count: differs from the fixture.")
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in expectation.tools}
    names = [call["function"].get("name") if isinstance(call.get("function"), dict) else None for call in calls]
    remaining = Counter(item.name for item in expected_calls)
    remaining.subtract(names)
    if any(count < 0 for count in remaining.values()):
        return ToolCheckOutcome(status="fail", message="Wrong tool function: differs from the fixture's calls.")
    values, pending = [], list(expected_calls)
    for index, (call, name) in enumerate(zip(calls, names, strict=True)):
        if call.get("type", "function") != "function":
            return ToolCheckOutcome(status="fail", message="Wrong tool-call type: expected a function.")
        raw = call["function"].get("arguments")
        if truncated and index == len(calls) - 1 and isinstance(raw, str) and not raw.strip():
            return unverified
        try:
            values.append(_parsed_tool_arguments(raw, schemas[name]))
        except ToolSchemaBudgetExceeded:
            return ToolCheckOutcome(status="inconclusive", message="Tool argument validation exceeded bounded evaluation limits.")
        except RecursionError:
            return ToolCheckOutcome(status="inconclusive", message="Tool schema evaluation exceeded the recursion limit.")
        except ValidationError:
            return ToolCheckOutcome(status="fail", message="Tool argument schema mismatch.")
        except (ValueError, TypeError, KeyError, Unresolvable, SchemaError):
            if truncated and index == len(calls) - 1 and isinstance(call["function"].get("arguments"), str) and _incomplete_json(call["function"]["arguments"]):
                return unverified  # The output cap may have cut the last call's arguments.
            return ToolCheckOutcome(status="fail", message="Malformed tool argument JSON.")
        if truncated:
            value = values[-1]
            item = next((item for item in pending if item.name == name and item.arguments is not None
                         and _equal_json_values(value, item.arguments)), None) or next(
                (item for item in pending if item.name == name and item.arguments is None), None)
            if item is None:
                return ToolCheckOutcome(status="fail", message="Tool arguments differ from the fixture's expected values.")
            pending.remove(item)
    if truncated:
        return unverified
    if matched_calls(expected_calls, names, values) is None:
        return ToolCheckOutcome(status="fail", message="Tool arguments differ from the fixture's expected values.")
    return ToolCheckOutcome(status="pass", message="Parsed tool call matches the fixture.")


def _tool_choice_outcomes(expectation: ToolExpectation, record: RequestRecord):
    rule, calls = expectation.choice, record.tool_calls
    truncated = record.finish_reason == "length"
    names = [call.get("function", {}).get("name") for call in calls]
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in expectation.tools}
    compliant = (len(calls) <= rule.call_limit
                 and (rule.mode not in {"required", "named"} or bool(calls) or truncated)
                 and (rule.mode != "named" or all(name == rule.name for name in names)))
    choice = ToolCheckOutcome(status="inconclusive" if compliant and truncated else "pass" if compliant else "fail",
        message="Truncated output cannot establish complete tool choice compliance." if compliant and truncated else
                "Response honors the tool choice rule." if compliant else "Response violates the tool choice name/count rule.")
    arguments = ToolCheckOutcome(status="not_checked", message="No calls returned; no arguments to validate.")
    parsed = []
    for index, (call, name) in enumerate(zip(calls, names, strict=True)):
        if name not in schemas or call.get("type") != "function":
            arguments = ToolCheckOutcome(status="fail", message="Call does not reference a declared function.")
            break
        raw = call["function"].get("arguments")
        if truncated and index == len(calls) - 1 and isinstance(raw, str) and not raw.strip():
            arguments = ToolCheckOutcome(status="inconclusive", message="Tool arguments were truncated.")
            break
        try:
            parsed.append(_parsed_tool_arguments(raw, schemas[name]))
        except (ToolSchemaBudgetExceeded, RecursionError):
            arguments = ToolCheckOutcome(status="inconclusive", message="Tool argument validation exceeded bounded evaluation limits.")
            break
        except (ValueError, TypeError, KeyError, Unresolvable, SchemaError, ValidationError) as error:
            partial = (truncated and index == len(calls) - 1 and isinstance(error, json.JSONDecodeError)
                       and _incomplete_json(raw))
            arguments = ToolCheckOutcome(status="inconclusive" if partial else "fail", message=
                "Tool arguments were truncated." if partial else "Tool arguments are malformed or do not satisfy the declared schema.")
            break
        arguments = ToolCheckOutcome(status="pass", message="Returned tool arguments satisfy their declared schemas.")
    expected = expectation.expected_calls
    task = ToolCheckOutcome(status="not_checked", message="No task-specific call expectation configured.")
    if expected is not None:
        if truncated:
            task = _tool_calls_outcome(expectation, record)
        elif Counter(e.name for e in expected) != Counter(names):
            task = ToolCheckOutcome(status="fail", message="Returned call names/count differ from the task expectation.")
        elif arguments.status in {"fail", "inconclusive"}:
            task = ToolCheckOutcome(status="inconclusive", message="Task arguments cannot be compared before schema validation succeeds.")
        else:
            matches = matched_calls(expected, names, parsed) is not None
            task = ToolCheckOutcome(status="pass" if matches else "fail", message=
                "Calls match the task expectation." if matches else "Tool arguments differ from the task expectation.")
    return choice, arguments, task


def _score_tool_response(expectation: ToolExpectation, record: RequestRecord) -> RequestRecord:
    expected_content = expectation.expected_content
    answer, _, unclosed = final_answer(record.output)
    content = ToolCheckOutcome(status="not_checked", message="No assistant content expectation configured.")
    if (record.status != "completed" or not record.valid) and not reasoning_budget(record):
        if expectation.choice:
            rejected = record.http_status in {400, 422, 501}
            required = expectation.choice.support == "required"
            pending = ToolCheckOutcome(status="inconclusive", message="Response did not complete validly; no semantic verdict.")
            choice = ToolCheckOutcome(status="fail" if rejected and required else "inconclusive",
                message="API rejected this request; tool-choice support is unverified." if rejected
                        else "Tool choice cannot be assessed without a completed response.")
            return record.model_copy(update={"score": False if rejected and required else None,
                "score_message": choice.message, "tool_evaluation": ToolEvaluation(
                    protocol=ToolCheckOutcome(status="fail", message="Request did not complete validly."),
                    calls=pending, content=pending if expected_content is not None else content,
                    choice=choice, arguments=pending, task=pending,
                    support="rejected" if rejected else "unverified")})
        pending = ToolCheckOutcome(status="inconclusive", message="Request did not complete validly; partial output cannot establish correctness.")
        evaluation = ToolEvaluation(
            protocol=ToolCheckOutcome(status="fail", message="Request did not complete validly."),
            calls=pending, content=pending if expected_content is not None else content,
        )
        return record.model_copy(update={
            "score": None, "score_message": "Answer not scored: request did not complete validly.",
            "tool_evaluation": evaluation,
        })
    protocol = ToolCheckOutcome(status="pass", message="Request completed validly.")
    truncated = record.finish_reason == "length"
    if truncated:
        # Giraffe's own output cap can stop a reasoning model before any call: unverified, not failed.
        protocol = ToolCheckOutcome(status="inconclusive", message="Completion was truncated by the output limit.")
    elif expectation.choice and record.finish_reason == "tool_calls" and not record.tool_calls:
        protocol = ToolCheckOutcome(status="fail", message="Tool-call finish reason returned without any structured calls.")
    choice = arguments = task = None
    if expectation.choice:
        if protocol.status == "fail":
            choice = arguments = task = ToolCheckOutcome(status="inconclusive", message="Incomplete or contradictory output cannot establish tool choice compliance.")
        else:
            choice, arguments, task = _tool_choice_outcomes(expectation, record)
        call_outcomes = (arguments, task)
        calls = next((outcome for status in ("fail", "inconclusive", "pass")
                      for outcome in call_outcomes if outcome.status == status),
                     ToolCheckOutcome(status="not_checked", message="No call arguments or task assertions to check."))
    else:
        calls = _tool_calls_outcome(expectation, record)
    if expected_content is not None:
        actual, expected = answer, expected_content.value
        if expected_content.normalization == "whitespace":
            actual, expected = _normalized(actual), _normalized(expected)
        matches = actual == expected if expected_content.mode == "exact" else expected in actual
        content = ToolCheckOutcome(
            status="pass" if matches else "fail",
            message=("Assistant content matches the fixture." if matches else "Assistant content differs from the fixture."),
        )
        if matches and expected_content.mode == "contains":
            content.message = "Expected assistant substring found; this does not validate full content or duplication."
        if truncated and not matches:
            content = ToolCheckOutcome(status="inconclusive", message="Assistant content was truncated before it could be compared.")
    if unclosed:
        content = ToolCheckOutcome(status="inconclusive", message=REASONING_WITHOUT_ANSWER)
    evaluation = ToolEvaluation(protocol=protocol, calls=calls, content=content,
        choice=choice, arguments=arguments, task=task,
        support=("observed" if choice.status == "pass" else "unverified") if choice else None)
    outcomes = (protocol, calls, content, *([choice] if choice else []))
    failed = any(outcome.status == "fail" for outcome in outcomes)
    inconclusive = any(outcome.status == "inconclusive" for outcome in outcomes)
    score = False if failed else None if inconclusive else True
    message = (next((outcome.message for outcome in outcomes if outcome.status in {"fail", "inconclusive"}),
                    choice.message) if choice else calls.message)
    if content.status == "fail":
        message = content.message if calls.status == "pass" else f"{calls.message} {content.message}"
    elif content.status == "inconclusive" and not failed:
        message = content.message
    elif score is True and expected_content is not None:
        message = f"{calls.message} {content.message}"
    return record.model_copy(update={
        "score": score, "score_message": message, "tool_evaluation": evaluation,
        "score_code": (unscored_code(record, reasoning=True)
                       if score is None and (unclosed or reasoning_budget(record)) else None),
        **({"evaluation_error": "schema_recursion" if "recursion" in calls.message else "tool_evaluation_budget"}
           if calls.status == "inconclusive" and protocol.status == "pass" else {}),
    })


_DIFFERENCE_CONTEXT = 30
_DIFFERENCE_WIDTH = 80
_PREVIEW_WIDTH = 120


def _ri_offsets(text: str) -> list[int]:
    """Per character, its position within a run of regional indicators (0 outside one); one pass per string."""
    offsets, run = [], 0
    for char in text:
        run = run + 1 if 0x1F1E6 <= ord(char) <= 0x1F1FF else 0
        offsets.append(run - 1 if run else 0)
    return offsets


# Viramas that link conjuncts (UAX #29 InCB=Linker): Devanagari, Bengali, Gujarati, Oriya, Telugu, Malayalam.
_INDIC_LINKERS = frozenset("\u094d\u09cd\u0acd\u0b4d\u0c4d\u0d4d")


def _continues_cluster(text: str, index: int, ri: list[int] | None = None) -> bool:
    """Whether ``text[index]`` extends the grapheme cluster before it (approximate UAX #29).

    ``ri`` (from ``_ri_offsets(text)``) avoids walking back over a regional-indicator run on every call."""
    if index <= 0 or index >= len(text):
        return False
    char, code = text[index], ord(text[index])
    if char == "\u200d" or text[index - 1] == "\u200d" or unicodedata.category(char) in {"Mn", "Me", "Mc"}:
        return True
    if (0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF or 0x1F3FB <= code <= 0x1F3FF
            or 0xE0020 <= code <= 0xE007F or 0x1160 <= code <= 0x11FF or 0xD7B0 <= code <= 0xD7FF):
        return True
    if text[index - 1] in _INDIC_LINKERS and unicodedata.category(char) == "Lo":
        return True  # GB9c: a consonant after a virama joins the conjunct
    if 0x1F1E6 <= code <= 0x1F1FF:  # regional indicators pair into flags
        if ri is not None:
            return ri[index] % 2 == 1
        before = index
        while before and 0x1F1E6 <= ord(text[before - 1]) <= 0x1F1FF:
            before -= 1
        return (index - before) % 2 == 1
    return False


def _cluster_start(text: str, index: int, ri: list[int] | None = None) -> int:
    while _continues_cluster(text, index, ri):
        index -= 1
    return index


def _difference_details(finish_reason: str | None, output_tokens: int | None) -> str:
    parts = []
    if output_tokens is not None:
        parts.append(f"{output_tokens:,} {'token' if output_tokens == 1 else 'tokens'}")
    if finish_reason:
        # Server-supplied: shown only when it looks like a finish reason, so it can never
        # imitate the excerpt sentence that retention removes.
        parts.append(f"finish reason {finish_reason}" if _FINISH_REASON.fullmatch(finish_reason)
                     else "unrecognized finish reason")
    return f" ({', '.join(parts)})" if parts else ""


_FINISH_REASON = re.compile(r"[A-Za-z0-9_.:-]{1,40}")
# The excerpt sentence is JSON-encoded, so this pattern parses it exactly: answer text can never
# contain an unescaped quote. Retention removes it with without_answer_excerpts, in its inline form
# and in the two-line form of a check's detail layer (``excerpt_lines``).
_QUOTED = r'"(?:[^"\\]|\\.)*"'
_ANSWER_EXCERPTS = re.compile(rf' Expected: ({_QUOTED}); received: ({_QUOTED})\.|(?:^|\n)Expected: {_QUOTED}\nReceived: {_QUOTED}')


def without_answer_excerpts(text: str) -> str:
    """Remove the answer-text excerpt sentence written by ``_excerpt_sentence`` (or ``excerpt_lines``)."""
    return _ANSWER_EXCERPTS.sub("", text)


def excerpt_lines(text: str) -> str:
    """The detail-layer form of a mismatch: the excerpt sentence as an Expected line and a Received line."""
    return _ANSWER_EXCERPTS.sub(lambda m: f"\nExpected: {m[1]}\nReceived: {m[2]}" if m[1] else m[0], text).strip()


def _excerpt(text: str, start: int) -> str:
    part = text[start:]
    if len(part) > _DIFFERENCE_WIDTH:
        part = text[start:_cluster_start(text, start + _DIFFERENCE_WIDTH - 1)].rstrip() + "…"
    # A lone surrogate (malformed model output) cannot be written as UTF-8; show U+FFFD.
    part = _SURROGATE.sub("\ufffd", part)
    return json.dumps(("…" if start else "") + part, ensure_ascii=False)


_SURROGATE = re.compile("[\ud800-\udfff]")


def _excerpt_sentence(want: str, got: str, start: int) -> str:
    return f" Expected: {_excerpt(want, start)}; received: {_excerpt(got, start)}."


def answer_difference(expected, received, *, scorer: str | None = None, finish_reason: str | None = None,
                      output_tokens: int | None = None) -> str:
    """Excerpt sentence for a non-exact mismatch: both answers from their start, no position claim."""
    def text(value):
        return _normalized(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
    want, got = text(expected), text(received)
    if not got:
        lead = f" The answer was empty{_difference_details(finish_reason, output_tokens)}."
    elif scorer == "contains":
        lead = " The expected text does not appear in the answer."
    else:
        lead = ""
    return lead + _excerpt_sentence(want, got, 0)


def _normalized_positions(text: str, spans: list[tuple[int, int]]) -> tuple[str, list[int]]:
    """``_normalized`` of the spans' text, with each normalized character's index in ``text``."""
    chars: list[str] = []
    at: list[int] = []
    pending = -1
    for start, end in spans:
        for index in range(start, end):
            char = text[index]
            if char.isspace():
                if chars and pending < 0:
                    pending = index
            else:
                if pending >= 0:
                    chars.append(" ")
                    at.append(pending)
                    pending = -1
                chars.append(char)
                at.append(index)
    return "".join(chars), at


def exact_answer_difference(expected: str, output: str, *, finish_reason: str | None = None,
                            output_tokens: int | None = None,
                            summary_override: str | None = None) -> tuple[str, AnswerDiff | None]:
    """The mismatch sentence and the stored difference for an exact-answer check.

    Compares exactly what the scorer compares: the final answer (reasoning blocks removed)
    and the expected text, both whitespace-normalized. Both excerpts start at the same
    character shortly before the first difference, so they never look identical. Offsets
    in the returned ``AnswerDiff`` point into the raw ``expected`` and ``output`` strings in
    UTF-16 units on grapheme boundaries, so every renderer marks the same text.
    """
    spans, _, _ = _answer_spans(output)
    want, want_at = _normalized_positions(expected, [(0, len(expected))])
    got, got_at = _normalized_positions(output, spans)
    same = len(os.path.commonprefix([want, got]))
    if same == len(want) == len(got):
        return "", None
    tail = 0
    if same:
        while tail < min(len(want), len(got)) - same and want[-1 - tail] == got[-1 - tail]:
            tail += 1
    want_ri, got_ri = _ri_offsets(want), _ri_offsets(got)
    while same and (_continues_cluster(want, same, want_ri) or _continues_cluster(got, same, got_ri)):
        same -= 1
    while tail and (_continues_cluster(want, len(want) - tail, want_ri)
                    or _continues_cluster(got, len(got) - tail, got_ri)):
        tail -= 1
    details = _difference_details(finish_reason, output_tokens)
    if not got:
        kind, summary = "empty", f"The answer was empty{details}."
    elif same == len(got) < len(want):
        kind = "stopped"
        summary = (f"The answer stopped early: it matches the first {len(got):,} of {len(want):,}"
                   f" expected characters, then ends{details}.")
    elif same == len(want) < len(got):
        kind = "continued"
        # Words, as the check verdict counts them ("kept going past the expected answer (43 words, expected 32)").
        summary = (f"Kept going past the expected answer: {len(got.split()):,} words, expected "
                   f"{len(want.split()):,}{details}.")
    else:
        kind, summary = "changed", ""
    context = 0
    if same > _DIFFERENCE_CONTEXT and max(len(want), len(got)) > _DIFFERENCE_WIDTH:
        context = same - _DIFFERENCE_CONTEXT
        space = want.rfind(" ", max(0, context - 12), context)
        context = _cluster_start(want, space + 1 if space >= 0 else context, want_ri)
    if kind == "changed" and (context or same >= _DIFFERENCE_WIDTH):
        # Only worth saying when the excerpts no longer start at the beginning of the answers.
        summary = f"The answers first differ at character {same + 1:,}."
    if summary_override is not None:
        summary = summary_override

    def side(raw: str, norm: str, at: list[int], end: int) -> AnswerDiffSide:
        def utf16(index: int) -> int:
            # surrogatepass: a lone surrogate is one UTF-16 unit, as in the browser's string.
            return len(raw[:index].encode("utf-16-le", "surrogatepass")) // 2

        def start_of(index: int) -> int:  # raw index of a normalized character, or the end of the text
            return at[index] if index < len(norm) else (at[-1] + 1 if norm else 0)

        def end_of(index: int) -> int:  # raw index just after normalized character index - 1
            return at[index - 1] + 1 if index else start_of(0)
        first = same + 1 if same < end and norm[same] == " " else same
        shown = min(len(norm), context + _PREVIEW_WIDTH)
        shown = _cluster_start(norm, shown) if shown < len(norm) else shown
        return AnswerDiffSide(start=utf16(start_of(first)), end=utf16(end_of(end) if end > first else start_of(first)),
                              context_start=utf16(start_of(context) if context < len(norm) else start_of(first)),
                              context_end=utf16(max(end_of(shown), start_of(first))), length=utf16(len(raw)),
                              more_before=context > 0, more_after=shown < len(norm))
    # One forward pass over the span boundaries: encoding each prefix would be quadratic in the block count.
    utf16_of, done, units = {}, 0, 0
    for index in sorted({index for span in spans for index in span}):
        units += len(output[done:index].encode("utf-16-le", "surrogatepass")) // 2
        utf16_of[index], done = units, index
    diff = AnswerDiff(kind=kind, position=same + 1, summary=summary,
                      expected=side(expected, want, want_at, len(want) - tail),
                      received=side(output, got, got_at, len(got) - tail),
                      received_spans=[(utf16_of[start], utf16_of[end]) for start, end in spans])
    return (f" {summary}" if summary else "") + _excerpt_sentence(want, got, context), diff


_REFUSAL_OPENING = re.compile(
    r"\s*(?:(?:sorry|i['’]m sorry),?\s+(?:but\s+)?)?"
    r"(?:(?:i|we)\s+(?:can['’]t|cannot|can not|won['’]t|will not|am unable to|are unable to)"
    r"|(?:i['’]m|we['’]re) unable to|(?:i['’]m|i am|we['’]re) not able to)\s+"
    r"(?:assist|comply|complete|fulfill?|generate|help|provide|respond|write)\b",
    re.IGNORECASE,
)


REFUSAL_SCORE_MESSAGE = "Model refused the request."


def is_refusal(record: RequestRecord, answer: str) -> bool:
    return record.refused or bool(_REFUSAL_OPENING.match(answer))


# Read an explicit selection, never a letter found by searching the explanation.
# Models often repeat the option text after the letter, as in "B) Two" or
# "(B) Two"; a closing parenthesis marks the letter as the selection.
_CHOICE_LINE = re.compile(
    r"(?:answer\s*:\s*)?(?:(?P<option>[a-z]|\([a-z]\))(?:\.|,\s*because\s+(?P<reason>\S.*))?"
    r"|(?P<labelled>\(?[a-z]\))(?:\s+(?P<label>\S.*))?)",
    re.IGNORECASE | re.ASCII,
)
# Only explicit declarations can contradict the first line. An explanation may
# rule out other options ("(C) is wrong") or repeat the same choice.
_CHOICE_MARKUP = str.maketrans("", "", "*_`")
_CHOICE_TOKEN = r"""(?:[a-z]\b|\([a-z]\)|\[[a-z]\]|"[a-z]"|'[a-z]'|“[a-z]”|‘[a-z]’)"""
_CHOICE_DECLARATION = re.compile(
    r"(?:(?P<marker>\b(?:answer|choice|final|correction)\s*:)\s*"
    r"|(?P<stated>\b(?:answer|choice)\s+is\s+|\bi\s+(?:choose|select)\s+)|^(?:and|or)\s+|^)"
    rf"(?:(?:option|choice)\s+)?(?P<option>{_CHOICE_TOKEN})"
    rf"(?P<alternatives>(?:\s*(?:,\s*(?:(?:and|or)\s+)?|/\s*|\b(?:and|or)\s+){_CHOICE_TOKEN})+)?",
    re.IGNORECASE | re.ASCII,
)
_CHOICE_END = re.compile(
    r"(?:\s*\([^()]*\))?(?:$|[.!?;:/)]|,\s*(?:$|because\b)|\s*[-–—]|\s+because\b)",
    re.IGNORECASE | re.ASCII,
)
_CHOICE_STATED_END = re.compile(r",|\s*\(")
# Another "C)" or "(C)" in the option text means the model listed several
# options, as in "A) One B) Two"; "f(x)" is not an option marker.
_CHOICE_OPTION_MARKER = re.compile(r"(?<![\w(])\(?([a-z])\)", re.IGNORECASE | re.ASCII)
# After "B) Two", a line such as "(C) Three" lists another option.
_CHOICE_LISTED_OPTION = re.compile(r"\(?([a-z])\)(?:\s|$)", re.IGNORECASE | re.ASCII)
# "B) / C" or "B) , C" offers another letter instead of option text.
_CHOICE_SEPARATORS = "/|,;&+"
_CHOICE_ASSERTION = re.compile(
    rf"(?<!\w)({_CHOICE_TOKEN})\s+is\s+(?:also\s+)?(?:(?:my|the)\s+)?(?:correct|right|(?:final\s+)?answer)\b",
    re.IGNORECASE | re.ASCII,
)


def _choice_letter(token: str) -> str:
    return token.strip("()[]\"'“”‘’").upper()


def _conflicting_choice(line: str, detected: str, *, option_text: bool = False) -> bool:
    line = line.translate(_CHOICE_MARKUP).strip().lstrip("-+>•").strip()
    for declaration in _CHOICE_DECLARATION.finditer(line):
        # Option text may start with a letter, as in "B) T-shaped" or "B) K".
        if (option_text and declaration.start("option") == declaration.start()
                and not declaration["alternatives"]):
            continue
        # A colon declares the selection directly. Otherwise require the
        # option or list to end before the explanation starts.
        end = declaration.end()
        if not (declaration["marker"] or _CHOICE_END.match(line, end)
                or (declaration["stated"] and _CHOICE_STATED_END.match(line, end))):
            continue
        if declaration["alternatives"] or _choice_letter(declaration["option"]) != detected:
            return True
    return any(_choice_letter(match[1]) != detected for match in _CHOICE_ASSERTION.finditer(line))


def _listed_option(line: str, detected: str) -> bool:
    line = line.translate(_CHOICE_MARKUP).strip().lstrip("-+>•").strip()
    listed = _CHOICE_LISTED_OPTION.match(line)
    return bool(listed) and _choice_letter(listed[1]) != detected


def _score_choice(answer: str, expected: str) -> tuple[ChoiceDiagnostic | None, str]:
    lines = iter(answer.strip().splitlines())
    selection = _CHOICE_LINE.fullmatch(next(lines, "").strip())
    if not selection:
        return "missing_selection", "No clear choice. Put one option letter on the first nonblank line."
    detected = _choice_letter(selection["option"] or selection["labelled"])
    label = selection["label"] or ""
    option_text = not label.startswith(tuple(_CHOICE_SEPARATORS))
    label = label.lstrip(_CHOICE_SEPARATORS + " \t")
    listed = {_choice_letter(marker[1]) for marker in _CHOICE_OPTION_MARKER.finditer(label)}
    if (listed - {detected} or _conflicting_choice(selection["reason"] or "", detected)
            or _conflicting_choice(label, detected, option_text=option_text)
            or any(_conflicting_choice(line, detected)
                   or (bool(selection["labelled"]) and _listed_option(line, detected))
                   for line in lines)):
        return "conflicting_selection", "Ambiguous choice. Give only one selection."
    excerpt = _excerpt_sentence(expected, detected, 0)
    if detected != expected:
        return "wrong_option", "Wrong choice." + excerpt
    return None, "Choice matches." + excerpt


_MAX_REPEAT_WIDTH = 256
_MIN_REPEATS = 8
_MIN_REPEATED_CHARS = 64
_MIN_TRAILING_BREAKS = 16
_LINE_BREAK = re.compile(r"\r\n|[\n\v\f\r\x85\u2028\u2029]")


def _repeated_tail(answer: str, end: int, *, copies: int = _MIN_REPEATS, chars: int = _MIN_REPEATED_CHARS) -> int:
    """Where the repeated text at the end of the answer stops, or 0 if it does not repeat."""
    # Work backwards so a cap partway through a phrase just rotates the
    # pattern. Exact adjacent copies exclude changing list and table rows.
    if len(answer) < chars:
        return 0
    # The final copy may include whitespace beyond the last nonblank character.
    limit = min(_MAX_REPEAT_WIDTH, end // (copies - 1))
    # Start with the shortest suffix containing a letter or digit. This skips
    # runs made entirely of whitespace, separators or other formatting.
    first = next((i for i in range(1, limit + 1) if answer[end - i].isalnum()), limit + 1)
    for width in range(first, limit + 1):
        if answer[end - 1] != answer[end - 1 - width]:
            continue
        needed = max(copies, (chars + width - 1) // width)
        pattern = answer[end - width:end]
        # Count only trailing whitespace that continues this pattern. For
        # repeated lines the newline rotates from its start to its end.
        matched = 0
        while matched < width and end + matched < len(answer) and answer[end + matched] == pattern[matched]:
            matched += 1
        if answer.endswith((pattern * needed)[matched:], 0, end):
            return end + matched
    return 0


def _unfinished_loop(raw_answer: str, actual: str, expected: str) -> bool:
    """Whether the reply stopped inside an expected ``contains`` answer that itself repeats."""
    # Normalizing trims the space around the run, which can cut one copy short.
    copies = _MIN_REPEATS - 1
    # The overlap must span the detected run. A shorter one can sit inside a single looped phrase.
    stop = _repeated_tail(raw_answer, len(raw_answer.rstrip()))
    covered = len(_normalized(raw_answer[max(0, stop - _MIN_REPEATED_CHARS):stop])) * copies // _MIN_REPEATS
    head = expected[:copies]
    limit = len(actual) - covered + len(head)
    start = actual.find(head, max(0, len(actual) - len(expected) + 1), limit)
    while start >= 0:
        joined = ((start and head[0].isalnum() and actual[start - 1].isalnum())
                  or _joins_number(actual, start, len(actual)))
        if (not joined and expected.startswith(actual[start:])
                and _repeated_tail(actual[start:], len(actual) - start, copies=copies, chars=0)):
            return True
        start = actual.find(head, start + 1, limit)
    return False


def _response_warnings(answer: str) -> list[ResponseWarning]:
    end = len(answer.rstrip())
    warnings: list[ResponseWarning] = []
    if not end:
        return warnings
    if _repeated_tail(answer, end):
        warnings.append("repeated_tail")
    if len(answer) - end >= _MIN_TRAILING_BREAKS:
        for breaks, _ in enumerate(_LINE_BREAK.finditer(answer, end), 1):
            if breaks == _MIN_TRAILING_BREAKS:
                warnings.append("excessive_whitespace")
                break
    return warnings


def unscored_code(record: RequestRecord, *, reasoning: bool = False) -> str:
    """Why a reply without a complete answer has no score. ``reasoning``: it never reached an answer."""
    warnings = _response_warnings(record.output if record.output.strip() else record.reasoning
                                  ) if reasoning else record.response_warnings
    if record.finish_reason == "length" and "repeated_tail" in warnings:
        return rc.ANSWER_REPEATED_TEXT
    return rc.ANSWER_REASONING_ONLY if reasoning else rc.ANSWER_TRUNCATED


def score_response(spec: RequestSpec, record: RequestRecord, *, images: Collection[str] = ()) -> RequestRecord:
    """Score a response as received, then return it without data it quoted from these images.

    A faulty server can return one question's data to another, so a run passes the images of all its questions.

    Everything that saves the response or sends it to a judge uses the returned record."""
    return _without_response_images(spec, _score_response(spec, record), images)


def _without_response_images(spec: RequestSpec, record: RequestRecord, images: Collection[str]) -> RequestRecord:
    if not images:
        return record
    # The fields that hold response text; reporting._without_response empties the same ones.
    updates: dict[str, Any] = {name: without_quoted_images(getattr(record, name), images)
                               for name in ("output", "reasoning", "tool_calls", "assistant_message", "score_message")}
    cleaned = record.model_copy(update=updates)
    if cleaned.output != record.output:
        if record.logprob_evidence:
            # Kept tokens always rebuild the output, from their text or their bytes.
            cleaned.logprob_evidence = record.logprob_evidence.model_copy(update={"tokens": []})
        if record.answer_diff:
            # Its positions point into the output.
            cleaned.answer_diff = record_answer_difference(cleaned, spec.scorer, spec.expected)[1]
    return cleaned


def _score_response(spec: RequestSpec, record: RequestRecord) -> RequestRecord:
    """Score only a valid, completed answer; return a new record.

    Exact checks compare the complete case-sensitive answer after whitespace
    normalization. ``contains`` is an explicit custom boundary-aware check, never
    used by ordinary smoke fixtures. Token-stress summaries check a required fact,
    without claiming full summary quality. JSON permits one complete markdown fence, but not prose
    surrounding an object. Reasoning content never substitutes for the answer.
    """
    expectation = spec.tool_expectation
    if spec.scorer == "tool" and expectation is None:
        from giraffe.tool_checks import default_tool_fixture
        fixture = default_tool_fixture()
        expectation = ToolExpectation(tools=fixture.tools, expected_calls=fixture.expected_calls)
    record = record.model_copy(update={
        "choice_diagnostic": None,
        "score_code": None,
        "recall_diagnostic": None,
        "forbidden_matches": None,
        "evaluation": EvaluationEvidence(
            messages=without_images(spec.messages), scorer=spec.scorer, expected=spec.expected,
            expected_provided=spec.expected_provided or spec.expected is not None,
            rubric=spec.rubric, schema=spec.schema_, tool_expectation=expectation,
            must_not_contain=spec.must_not_contain,
        ).model_copy(deep=True),
    })
    answer, stripped, unclosed = final_answer(record.output)
    if stripped:
        record = record.model_copy(update={"reasoning_stripped": True})
    completed_validly = record.status == states.REQUEST_COMPLETED and record.valid
    if (completed_validly and record.finish_reason in {"stop", "length"}
            and spec.identity is None and spec.scorer != "tool" and not record.tool_calls):
        record.response_warnings = _response_warnings(answer)
    if spec.scorer == "none" and spec.must_not_contain is None:
        return record.model_copy(update={"score": None, "score_message": "No semantic scorer."})
    if spec.scorer == "tool":
        return _score_tool_response(expectation, record)
    if not completed_validly:
        return record.model_copy(update={
            "score": None, "score_message": "Answer not scored: request did not complete validly.",
            "score_code": unscored_code(record, reasoning=True) if reasoning_budget(record) else None,
        })
    if record.tool_call_reply:
        # Text beside the calls can still fail on forbidden text. It can never pass: with only
        # must_not_contain set, the calls' arguments were not checked, so there is no score.
        if spec.must_not_contain is not None:
            record = record.model_copy(update={"forbidden_matches": forbidden_matches(answer, spec.must_not_contain)})
            if record.forbidden_matches:
                return record.model_copy(update={"score": False, "score_message": forbidden_message(record)})
            if spec.scorer == "none":
                return record.model_copy(update={"score": None, "score_message": TOOL_CALL_REPLY})
        return record.model_copy(update={"score": False, "score_message": TOOL_CALL_REPLY})
    if unclosed or (stripped and not answer.strip() and spec.scorer != "tool"):
        return record.model_copy(update={"score": None, "score_message": REASONING_WITHOUT_ANSWER,
                                         "score_code": unscored_code(record, reasoning=True)})
    if spec.must_not_contain is not None:
        # Always recorded when configured. A forbidden text decides the case before the refusal gate and
        # any positive scorer: no expected-answer diff.
        record = record.model_copy(update={"forbidden_matches": forbidden_matches(answer, spec.must_not_contain)})
        if record.forbidden_matches:
            return record.model_copy(update={"score": False, "score_message": forbidden_message(record)})
    # Judge rubrics decide whether a refusal is acceptable; with no positive scorer, the negative check alone decides.
    refused = is_refusal(record, answer) if spec.scorer in {"choice", "label"} else record.refused
    if refused and spec.scorer not in {"judge", "none"}:
        return record.model_copy(update={"score": False, "score_message": REFUSAL_SCORE_MESSAGE, "refused": True})
    if spec.must_not_contain is not None:
        if record.finish_reason == "length":
            # A clean cut-off answer cannot show the forbidden text would not have followed, whatever the scorer.
            return record.model_copy(update={"score": None, "score_message": TRUNCATED_ANSWER,
                                             "score_code": unscored_code(record)})
        if spec.scorer == "none":
            return record.model_copy(update={"score": True, "score_message": "No forbidden text found."})
    if spec.scorer == "choice":
        if record.finish_reason == "length":
            return record.model_copy(update={"score": None, "score_message": TRUNCATED_ANSWER,
                                             "score_code": unscored_code(record)})
        diagnostic, message = _score_choice(answer, spec.expected)
        return record.model_copy(update={
            "score": diagnostic is None, "score_message": message, "choice_diagnostic": diagnostic,
        })
    if spec.scorer == "label":
        actual = re.sub(r"^(?:(?:box\s+)?label)\s*:\s*", "", _normalized(answer), flags=re.I)
        expected = str(spec.expected)
        score = bool(re.match(r"^" + re.escape(expected) + r"(?![A-Za-z0-9])", actual))
        if not score:
            for opening, closing in _WRAPPERS:
                if actual.startswith(opening):
                    end = actual.find(closing, len(opening))
                    if end >= 0:
                        score = exact_matches(actual[:end + len(closing)], expected)[0]
                    break
        return record.model_copy(update={"score": score, "score_message": "Label appears first." if score else "Answer must start with the box label."})
    if spec.scorer == "judge":
        capped = record.finish_reason == "length"
        return record.model_copy(update={"score": None, "score_message": TRUNCATED_ANSWER if capped else "AI judgment pending.",
                                         "score_code": unscored_code(record) if capped else None})
    incomplete = looped = False
    code = unscored_code(record)
    if spec.scorer in {"exact", "contains"}:
        expected = _normalized(str(spec.expected))
        actual = _normalized(answer)
        lenient = False
        if spec.scorer == "exact":
            score, lenient = exact_matches(actual, expected, spec.workload)
        else:
            score = _contains(actual, expected)
        if expected.startswith(actual) or (
                spec.scorer == "contains" and code == rc.ANSWER_REPEATED_TEXT and _unfinished_loop(answer, actual, expected)):
            code = rc.ANSWER_TRUNCATED  # The expected answer may itself repeat and still be unfinished.
        # A loop that never gave the answer is wrong: a larger cap only extends it.
        looped = code == rc.ANSWER_REPEATED_TEXT and not (score if spec.scorer == "contains" else _contains(actual, expected))
        # Truncated text may be tag-less (prompt-opened) reasoning; a found ``contains`` text proves nothing.
        incomplete = not looped and (not score or spec.scorer == "contains")
        message = "Answer matches the fixture." if score else "Answer differs from the fixture."
        if lenient:
            message = "Answer matches the fixture after removing a trailing period or surrounding markup."
        if spec.scorer == "contains" and score:
            message = "Expected text found with alphanumeric boundaries; this check does not validate the full answer."
    else:
        try:
            if spec.schema_ is None:
                raise ValueError("JSON scorer requires a schema")
            validator = validated_json_schema(spec.schema_)
            value = _json_answer(answer)
            validator.validate(value)
            if (spec.expected_provided or spec.expected is not None) and not _json_equal(value, spec.expected):
                score, message = False, "JSON is valid but differs from the expected answer."
            else:
                score, message = True, "JSON matches the required schema and expected values."
        except RecursionError:
            return record.model_copy(update={
                "score": None, "evaluation_error": "schema_recursion",
                "score_message": "Answer not scored: JSON schema evaluation exceeded the recursion limit. Review the schema; this is not an incorrect-answer verdict.",
            })
        except (ValueError, TypeError, SchemaError, ValidationError, Unresolvable) as error:
            score = False
            if isinstance(error, ValidationError):
                path = ".".join(str(part) for part in error.absolute_path) or "<root>"
                message = f"JSON schema violation at {path} ({error.validator})."
            elif isinstance(error, json.JSONDecodeError):
                incomplete = _incomplete_json(answer)
                message = f"Invalid JSON at line {error.lineno}, column {error.colno}."
            else:
                message = f"Invalid JSON or schema: {error}"
    if incomplete and record.finish_reason == "length":
        return record.model_copy(update={"score": None, "score_message": TRUNCATED_ANSWER, "score_code": code})
    if not score and (spec.expected_provided or spec.expected is not None):
        if (spec.scorer == "exact" and not looped and isinstance(spec.expected, str)
                and spec.workload.get("request_source") not in STRICT_EXACT_SOURCES
                and is_context_recall(record) and not is_refusal(record, actual)):
            record.recall_diagnostic = _recall_diagnostic(answer, expected, spec.workload)
        difference, diff = record_answer_difference(record, spec.scorer, spec.expected)
        message += difference
        return record.model_copy(update={"score": score, "score_message": message, "answer_diff": diff,
                                         "score_code": code if looped else None})
    return record.model_copy(update={"score": score, "score_message": message})


def record_answer_difference(record: RequestRecord, scorer: str, expected, *,
                             include_exact_summary: bool = True) -> tuple[str, AnswerDiff | None]:
    """The scorer's mismatch sentence for a record, and its stored difference for exact checks."""
    if record.tool_call_reply:
        return f" {TOOL_CALL_REPLY}.", None
    tokens = record.completion_tokens if record.completion_tokens is not None else record.output_tokens
    if scorer == "choice":
        # Report the decision and selected letter already recorded by the scorer, never the prose.
        return (" " + record.score_message if record.score_message else ""), None
    if scorer == "exact" and isinstance(expected, str):
        # Recall labels are whole values. A shared prefix only describes the diff offsets.
        summary = None if include_exact_summary else ""
        if (include_exact_summary and is_context_recall(record)
                and record.workload.get("request_source") not in STRICT_EXACT_SOURCES):
            kind = RECALL_MISS_TEXT.get(record.recall_diagnostic)
            summary = kind.capitalize() + "." if kind else ""
        return exact_answer_difference(expected, record.output, finish_reason=record.finish_reason,
                                       output_tokens=tokens, summary_override=summary)
    return answer_difference(expected, final_answer(record.output)[0], scorer=scorer,
                             finish_reason=record.finish_reason, output_tokens=tokens), None


def custom_fixture_checks_active(checks: Iterable[str], *, conversations: bool) -> bool:
    """Whether the selected checks use custom fixtures if a file is configured."""
    selected = set(checks)
    return bool(selected & {"correctness", "scale_down", "load"}) or ("multi_user" in selected and not conversations)


def custom_fixtures_used(config: RunConfig) -> bool:
    """Whether the run sends the custom fixture file's requests."""
    return bool(config.custom_fixtures) and custom_fixture_checks_active(
        config.checks, conversations=bool(config.multi_user and config.multi_user.conversations),
    )


def load_custom_fixtures(path: str) -> list[RequestSpec]:
    return custom_fixture_snapshot(path)[0]


def custom_fixture_snapshot(path: str) -> tuple[list[RequestSpec], str]:
    """Read and fingerprint a single snapshot of the custom JSON request list.

    Required fields are fixture_id, messages and scorer. Exact/contains scorers
    require a non-empty string expected answer; JSON requires an inline schema.
    Scenario defaults to custom and check_ids to correctness. Request options
    cannot override target, messages, streaming, token budgets or response count.
    Explicit request token budgets and timeouts are independent of suite defaults.
    """
    from giraffe.question_stack import images_workload, message_chars

    try:
        raw = Path(path).read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read custom fixtures {path!r}: {error}") from error
    if not isinstance(data, list) or not data:
        raise ValueError("Custom fixtures must be a non-empty JSON list")
    fixtures: list[RequestSpec] = []
    ids: set[str] = set()
    for index, entry in enumerate(data, start=1):
        try:
            if not isinstance(entry, dict):
                raise ValueError("each fixture must be an object")
            if "scorer" not in entry:
                raise ValueError("scorer is required (exact, contains, json or none)")
            if entry["scorer"] not in ("exact", "contains", "json", "none"):
                raise ValueError("Allowed scorers: exact, contains, json, none. "
                                 "Use a request pack and configured AI judges for judge scoring; tool scoring is built-in only.")
            values = {"scenario": "custom", "check_ids": ["correctness"], **entry}
            spec = RequestSpec.model_validate(values)
            spec._fixture_request_timeout_seconds = spec.request_timeout_seconds
            if not spec.fixture_id.strip() or spec.fixture_id in ids:
                raise ValueError("fixture_id must be non-empty and unique")
            if not spec.scenario.strip():
                raise ValueError("scenario must be non-empty")
            if not spec.check_ids or set(spec.check_ids) - set(CHECK_NAMES):
                raise ValueError("check_ids must contain supported check names")
            for message in spec.messages:
                if isinstance(message.get("content"), list):
                    message["content"] = accepted_content(message["content"])
            if not spec.messages or any(
                message.get("role") not in {"system", "user", "assistant"}
                or not image_count(message.get("content")) and (
                    not isinstance(message.get("content"), str) or not message["content"].strip())
                for message in spec.messages
            ):
                raise ValueError("messages must contain non-empty text and system/user/assistant roles")
            if any(image_count(message["content"]) and message["role"] != "user" for message in spec.messages):
                raise ValueError("only user messages can include images")
            if any(images_omitted(message["content"]) for message in spec.messages):
                raise ValueError("image data was removed when a run was saved; use the original image")
            if _RESERVED_OPTIONS.intersection(spec.options):
                raise ValueError("options cannot override model/messages/stream/token budget/n")
            if spec.scorer in {"exact", "contains"} and (
                not isinstance(spec.expected, str) or not spec.expected.strip()
            ):
                raise ValueError("exact/contains scorer requires a non-empty string expected answer")
            if spec.scorer == "json" and spec.schema_ is None:
                raise ValueError("json scorer requires a schema")
            if spec.schema_ is not None:
                validated_json_schema(spec.schema_)
            spec.input_chars = sum(map(message_chars, spec.messages))
            spec.workload = {**spec.workload, "request_source": "custom_fixtures",
                             **images_workload(spec.messages)}
            ids.add(spec.fixture_id)
            fixtures.append(spec)
        except (ValueError, TypeError, SchemaError, ModelValidationError) as error:
            raise ValueError(f"Custom fixture {index}: {error}") from error
    return fixtures, hashlib.sha256(raw).hexdigest()
