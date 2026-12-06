"""Question variants: copies of saved questions linked to the question they were made from.

Saved questions are request-pack cases. A variant names its source in ``parent`` and
may carry a "What changed" ``note`` and an ``include_in_runs`` switch. Helpers here
operate on plain JSON dicts and validate every result with ``RequestPack``.
"""

from __future__ import annotations

import copy
import difflib
import json
import os
import stat
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .caps import MAX_REQUEST_PACK_BYTES, MAX_REQUEST_PACK_CASES

FAMILY_FIELDS = ("parent", "note", "include_in_runs")
IDENTITY_FIELDS = ("fixture_id", *FAMILY_FIELDS)
CASE_FIELDS = ("messages", "scorer", "expected", "rubric", "schema", "max_tokens", "max_completion_tokens",
               "options", "tools", "weight")
# Missing draft fields compare equal to their saved defaults.
_DEFAULTS = {"weight": 1, "options": {}, "rubric": None, "schema": None, "max_tokens": None,
             "max_completion_tokens": None, "tools": None}
_FIELD_LINES = {"scorer": "answer check changed", "expected": "answer check changed",
                "rubric": "answer check changed", "schema": "answer check changed",
                "max_tokens": "output limit changed", "max_completion_tokens": "output limit changed",
                "options": "request settings changed", "tools": "tools changed",
                "weight": "Load test frequency changed"}


def message_label(message: Any) -> str:
    """Name one message in change summaries: "tool call" (assistant with tool calls),
    "tool result" (role tool) or "message"."""
    if not isinstance(message, dict):
        return "message"
    if message.get("role") == "tool":
        return "tool result"
    if message.get("role") == "assistant" and message.get("tool_calls"):
        return "tool call"
    return "message"


def _value(case: Any, field: str, default: Any = None) -> Any:
    if isinstance(case, dict):
        return case.get(field, default)
    return getattr(case, "schema_" if field == "schema" else field, default)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _normal_message(message: Any) -> Any:
    from .models import RequestPackMessage

    try:
        return RequestPackMessage.model_validate(message).model_dump(mode="json")
    except (ValidationError, TypeError, ValueError):
        return message


def _content(case: dict) -> dict:
    """Request content of a case: everything except its name and family fields."""
    values = {key: value for key, value in case.items() if key not in IDENTITY_FIELDS}
    for key, default in _DEFAULTS.items():
        values.setdefault(key, copy.deepcopy(default))
    if "expected" not in values and values.get("scorer") != "json":
        # Only the json scorer distinguishes a null assertion from no expected answer.
        values["expected"] = None
    if type(values["weight"]) is int:
        values["weight"] = float(values["weight"])  # Saved weights are floats: 1 and 1.0 are the same.
    values["messages"] = [_normal_message(message) for message in values.get("messages") or []] \
        if isinstance(values.get("messages"), list) else values.get("messages")
    return values


def variant_changes(parent: dict, variant: dict) -> dict:
    """Summarize how a variant differs from its parent; message indices are 0-based."""
    old, new = _content(parent if isinstance(parent, dict) else {}), _content(variant if isinstance(variant, dict) else {})
    old_messages = old.pop("messages") if isinstance(old.get("messages"), list) else []
    new_messages = new.pop("messages") if isinstance(new.get("messages"), list) else []
    old.pop("messages", None)
    new.pop("messages", None)
    summary, statuses, removed = [], ["same"] * len(new_messages), []
    matcher = difflib.SequenceMatcher(None, [_canonical(m) for m in old_messages],
                                      [_canonical(m) for m in new_messages], autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        paired = min(i2 - i1, j2 - j1) if tag == "replace" else 0
        for offset in range(paired):
            statuses[j1 + offset] = "edited"
            summary.append(f"{message_label(new_messages[j1 + offset])} [{j1 + offset}] edited")
        for index in range(j1 + paired, j2):
            statuses[index] = "added"
            summary.append(f"{message_label(new_messages[index])} added at [{index}]")
        for index in range(i1 + paired, i2):
            removed.append(index)
            summary.append(f"{message_label(old_messages[index])} [{index}] removed")
    fields = []
    for key in [*CASE_FIELDS, *sorted(set(old) | set(new))]:
        if key == "messages" or key in fields:
            continue
        fields.append(key)
    lines = []
    for key in fields:
        if _canonical(old.get(key)) != _canonical(new.get(key)) or (key in old) != (key in new):
            line = _FIELD_LINES.get(key, f"{key} changed")
            if line not in lines:
                lines.append(line)
    summary += lines
    return {"identical": not summary, "summary": summary, "messages": statuses, "removed": removed}


def _case_dict(case: Any) -> dict:
    return case if isinstance(case, dict) else case.model_dump(mode="json", by_alias=True)


def validate_families(pack: Any) -> None:
    """Parent links must resolve without loops.

    "No changes from <parent>" is not checked here: it applies only when a variant is made
    or its own content is saved (``require_changes``), so editing a parent or removing a
    middle variant still succeeds."""
    cases = {case.fixture_id: case for case in pack.cases}
    for case in pack.cases:
        if case.parent is None:
            continue
        if case.parent == case.fixture_id:
            raise ValueError(f"Question '{case.fixture_id}' cannot be a variant of itself")
        if case.parent not in cases:
            raise ValueError(f"Question '{case.fixture_id}': parent '{case.parent}' not found")
        seen, current = {case.fixture_id}, cases[case.parent]
        while current.parent is not None:
            if current.fixture_id in seen:
                raise ValueError(f"Question '{case.fixture_id}' is part of a variant loop")
            seen.add(current.fixture_id)
            current = cases.get(current.parent)
            if current is None:
                break


def require_changes(parent: dict, variant: dict) -> None:
    """Refuse saving a variant whose request content is the same as its parent's."""
    if variant_changes(parent, variant)["identical"]:
        raise ValueError(f"No changes from {variant.get('parent') or parent.get('fixture_id')}")


def in_runs(case: Any) -> bool:
    """Originals always run; a variant runs only with Include in runs on."""
    return _value(case, "parent") is None or bool(_value(case, "include_in_runs", False))


def run_cases(pack: Any) -> list:
    """Questions that normal runs send: originals plus variants with Include in runs on."""
    if pack is None:
        return []
    cases = pack.get("cases", []) if isinstance(pack, dict) else pack.cases
    return [case for case in cases if in_runs(case)]


def excluded_variant_count(pack: Any) -> int:
    cases = (pack.get("cases", []) if isinstance(pack, dict) else pack.cases) if pack is not None else []
    return len(cases) - len(run_cases(pack))


def _ids(cases: list[dict]) -> dict[str, dict]:
    return {case["fixture_id"]: case for case in cases}


def _root(cases: list[dict], fixture_id: str) -> str:
    by_id, seen = _ids(cases), set()
    while by_id.get(fixture_id, {}).get("parent") in by_id and fixture_id not in seen:
        seen.add(fixture_id)
        fixture_id = by_id[fixture_id]["parent"]
    return fixture_id


def next_variant_name(cases: list, source_id: str) -> str:
    """First free ``<root>.vN`` (N >= 2), where root is the family's original."""
    cases = [_case_dict(case) for case in cases]
    root, taken = _root(cases, source_id), {case["fixture_id"] for case in cases}
    number = 2
    while f"{root}.v{number}" in taken:
        number += 1
    return f"{root}.v{number}"


def family_order(cases: list) -> list[tuple[Any, int]]:
    """Originals in pack order, each followed depth-first by its variants in pack order."""
    ids = {_value(case, "fixture_id") for case in cases}
    children: dict[str | None, list] = {}
    for case in cases:
        parent = _value(case, "parent")
        children.setdefault(parent if parent in ids else None, []).append(case)
    ordered, seen = [], set()

    def visit(case, depth):
        identifier = _value(case, "fixture_id")
        if identifier in seen:
            return
        seen.add(identifier)
        ordered.append((case, depth))
        for child in children.get(identifier, []):
            visit(child, depth + 1)

    for case in children.get(None, []):
        visit(case, 0)
    for case in cases:  # Unreachable cases (only in invalid packs) still appear once.
        visit(case, 0)
    return ordered


def pack_bytes(cases: list) -> int:
    """Encoded size of saved questions, measured exactly as the request-pack limit is."""
    from .models import RequestPack, RequestPackCase, request_pack_bytes

    models = [case if isinstance(case, RequestPackCase) else RequestPackCase.model_validate(case) for case in cases]
    return request_pack_bytes(RequestPack.model_construct(version=1, cases=models))


def capacity_error(cases: list, action: str) -> str | None:
    """Refusal for ``action`` ("make variant", "paste request") when these saved questions
    exceed the request-pack limits, with the numbers; None if they fit."""
    if len(cases) > MAX_REQUEST_PACK_CASES:
        return (f"Cannot {action}: Saved questions would hold {len(cases):,} of "
                f"{MAX_REQUEST_PACK_CASES:,} allowed questions.")
    size = pack_bytes(cases)
    if size > MAX_REQUEST_PACK_BYTES:
        return f"Cannot {action}: {size_error(size, MAX_REQUEST_PACK_BYTES)}"
    return None


def size_error(size: int, limit: int) -> str:
    """Shared wording for every saved-question size refusal."""
    return f"Saved questions would use {size:,} of {limit:,} allowed bytes."


def validation_message(error: ValidationError) -> str:
    """User-facing text for a request-pack validation failure."""
    messages = []
    for item in error.errors(include_input=False, include_context=False):
        message = item["msg"].removeprefix("Value error, ").removeprefix("Assertion failed, ")
        loc = [str(part) for part in item["loc"]]
        if loc and item["type"] != "value_error":
            message = ".".join(loc) + ": " + message
        elif len(loc) > 2 and loc[0] == "cases":
            message = ".".join(loc[2:]) + ": " + message
        messages.append(message)
    return "; ".join(dict.fromkeys(messages))


def _validated(pack: dict) -> dict:
    from .models import RequestPack

    try:
        return RequestPack.model_validate(pack).model_dump(mode="json")
    except ValidationError as error:
        raise ValueError(validation_message(error)) from None


def _cases(pack: Any) -> list[dict]:
    if not isinstance(pack, dict) or not isinstance(pack.get("cases"), list):
        raise ValueError("Saved questions must be a request pack with a cases list")
    return [copy.deepcopy(case) for case in pack["cases"]]


def _find(cases: list[dict], fixture_id: str) -> dict:
    case = next((case for case in cases if isinstance(case, dict) and case.get("fixture_id") == fixture_id), None)
    if case is None:
        raise ValueError(f"No saved question named '{fixture_id}'")
    return case


def variant_draft(pack: dict, source_id: str) -> dict:
    """Unsaved copy of a question named as its next variant; refuses only when the question
    count is full. Size is checked after the edits, since a variant often trims a big question."""
    cases = _cases(pack)
    source = _find(cases, source_id)
    item = {key: copy.deepcopy(value) for key, value in source.items() if key not in FAMILY_FIELDS}
    item["fixture_id"] = next_variant_name(cases, source_id)
    item["parent"] = source_id
    if len(cases) >= MAX_REQUEST_PACK_CASES:
        raise ValueError(capacity_error([*cases, item], "make variant"))
    return {"fixture_id": item.pop("fixture_id"), **item}


def make_variant(pack: dict, source_id: str, *, edits: dict, name: str | None = None,
                 note: str | None = None, include_in_runs: bool = False) -> dict:
    """Return the pack with a new variant of ``source_id`` appended."""
    if not isinstance(edits, dict):
        raise ValueError("Edited question must be a JSON object")
    unknown = sorted(set(edits) - set(CASE_FIELDS))
    if unknown:
        raise ValueError(f"Edited question has unsupported fields: {', '.join(unknown)}; "
                         f"use {', '.join(CASE_FIELDS)}")
    cases = _cases(pack)
    item = variant_draft(pack, source_id)
    if name is not None:
        if not name.strip():
            raise ValueError("Question name must contain text")
        if any(case.get("fixture_id") == name for case in cases):
            raise ValueError(f"A question named '{name}' already exists")
        item["fixture_id"] = name
    edits = copy.deepcopy(edits)
    # An output limit applies to the question's existing limit field (max_tokens or max_completion_tokens).
    for given, existing in (("max_tokens", "max_completion_tokens"), ("max_completion_tokens", "max_tokens")):
        if given in edits and existing not in edits and item.get(existing) is not None:
            item[existing] = edits.pop(given)
    item.update(edits)
    if note is not None and note.strip():
        item["note"] = note
    if include_in_runs:
        item["include_in_runs"] = True
    problem = capacity_error([*cases, item], "make variant")
    if problem:
        raise ValueError(problem)
    result = _validated({**pack, "cases": [*cases, item]})
    require_changes(_find(result["cases"], source_id), result["cases"][-1])
    from .paste_request import _json_numbers

    # The new variant's whole numbers are saved as the web UI saves them, so CLI and UI give the same pack
    # identity; every other question keeps its values.
    result["cases"][-1] = _json_numbers(result["cases"][-1])
    return result


def rename_question(pack: dict, old: str, new: str) -> dict:
    """Rename a saved question; its variants keep pointing at it."""
    cases = _cases(pack)
    case = _find(cases, old)
    if not new.strip():
        raise ValueError("Question name must contain text")
    if new != old and any(other.get("fixture_id") == new for other in cases):
        raise ValueError(f"A question named '{new}' already exists")
    case["fixture_id"] = new
    for other in cases:
        if other.get("parent") == old:
            other["parent"] = new
    return _validated({**pack, "cases": cases})


def _detach(case: dict) -> None:
    for key in FAMILY_FIELDS:
        case.pop(key, None)


def remove_questions(pack: dict, fixture_ids: list[str]) -> dict | None:
    """Remove questions. A removed variant's variants move to its parent; a removed
    original's variants become originals. Returns None when nothing is left."""
    cases = _cases(pack)
    by_id = _ids(cases)
    removed = set()
    for fixture_id in fixture_ids:
        _find(cases, fixture_id)
        removed.add(fixture_id)
    kept = [case for case in cases if case["fixture_id"] not in removed]
    for case in kept:
        parent = case.get("parent")
        seen = set()
        while parent in removed and parent not in seen:
            seen.add(parent)
            parent = by_id[parent].get("parent")
        if parent is None:
            _detach(case)
        else:
            case["parent"] = parent
    if not kept:
        return None
    return _validated({**pack, "cases": kept})


def _variant(cases: list[dict], fixture_id: str) -> dict:
    case = _find(cases, fixture_id)
    if case.get("parent") is None:
        raise ValueError(f"'{fixture_id}' is an original question, not a question variant")
    return case


def set_note(pack: dict, fixture_id: str, note: str | None) -> dict:
    """Set or clear ("" or None) a variant's What changed note."""
    cases = _cases(pack)
    case = _variant(cases, fixture_id)
    if note is None or not note.strip():
        case.pop("note", None)
    else:
        case["note"] = note
    return _validated({**pack, "cases": cases})


def set_include_in_runs(pack: dict, fixture_id: str, include: bool) -> dict:
    cases = _cases(pack)
    case = _variant(cases, fixture_id)
    if include:
        case["include_in_runs"] = True
    else:
        case.pop("include_in_runs", None)
    return _validated({**pack, "cases": cases})


def detach_missing_parents(pack: Any) -> tuple[Any, list[str]]:
    """Make variants whose parent is absent ordinary questions, with a warning for each."""
    if not isinstance(pack, dict) or not isinstance(pack.get("cases"), list):
        return pack, []
    cases = [copy.deepcopy(case) for case in pack["cases"]]
    ids = {case.get("fixture_id") for case in cases if isinstance(case, dict)}
    warnings = []
    for case in cases:
        if isinstance(case, dict) and "parent" in case and case["parent"] is not None and case["parent"] not in ids:
            warnings.append(f"Question '{case.get('fixture_id')}': parent '{case['parent']}' not found; "
                            "imported as an ordinary question.")
            _detach(case)
    return ({**pack, "cases": cases}, warnings) if warnings else (pack, [])


def strip_family(case: dict) -> dict:
    """A standalone copy of one question without variant fields."""
    return {key: value for key, value in case.items() if key not in FAMILY_FIELDS}


def read_request_pack_json(path: Path) -> dict:
    """Read a request-pack JSON file ({"version": 1, "cases": [...]}) as a plain object."""
    try:
        document = json.loads(path.read_bytes())
    except FileNotFoundError:
        raise ValueError(f"File not found: {path}") from None
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ValueError(f"Cannot read {path}: expected a request-pack JSON") from None
    if not isinstance(document, dict) or "cases" not in document:
        raise ValueError(f"{path}: expected a request-pack JSON object ({{\"version\": 1, \"cases\": [...]}})")
    return document


def saved_questions(pack: Any, source: str) -> tuple[dict, list[str]]:
    """The validated saved questions of ``source`` and a warning for each variant whose parent is missing.
    A request-pack JSON whose questions were all removed has an empty cases list."""
    if not isinstance(pack, dict):
        raise ValueError(f"{source} has no saved questions (request_pack)")
    if pack.get("cases") == []:
        return {**pack, "cases": []}, []
    pack, warnings = detach_missing_parents(pack)
    return _validated(pack), warnings


def write_questions_file(path: Path, document: dict, key: str | None, pack: dict | None) -> None:
    """Replace the saved questions atomically, keeping the file's other keys.

    ``key`` is the key holding the questions (``request_pack`` in a configuration), or None for a request-pack JSON."""
    from .models import RequestPack
    from .reporting import _atomic_write_chunks

    if pack is None:  # Every question removed: the questions list becomes empty, as in the web UI.
        value = {**document, "cases": []} if key is None else {**document, key: None}
    else:
        pack = RequestPack.model_validate(pack).model_dump(mode="json", by_alias=True, exclude_defaults=True)
        value = {**document, **pack} if key is None else {**document, key: pack}
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    # Write through a symlink to its target, and keep the file's permissions, as Paste request does.
    target = Path(os.path.realpath(path))
    mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
    _atomic_write_chunks(target, (text,), mode=mode)
