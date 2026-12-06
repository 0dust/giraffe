"""Paste request: turn raw chat request bodies into saved questions.

Every pasted field lands in one of four lists: Kept (stored exactly), Ignored
(`model`, `stream`, `n`, top-level nulls, empty response-only message fields), Added by run settings (what Giraffe adds when sending) or
Rejected (cannot be sent exactly as given). The match check compares the body
Giraffe would send for the saved question with the pasted one.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .client import build_request_payload
from .dataset_import import _unique_object
from .fixtures import deterministic_options
from .models import (MAX_REQUEST_PACK_BYTES, MAX_REQUEST_PACK_CASES, ConfigDraft, RequestPack,
                     RequestPackCase, RunConfig, credential_option_paths, validate_tool_definitions)
from .question_stack import stack_details
from .question_variants import capacity_error, require_changes
from .request_pack import pack_specs

IGNORED = {
    "model": "Each target's own model is used.",
    "stream": "The run's Streaming setting decides streaming.",
    "n": "Giraffe asks for one answer per request.",
}
NULL_REASON = "Null means server default; not sent."
MESSAGE_FIELDS = {"role", "content", "tool_calls", "tool_call_id"}
# Fields the OpenAI SDK adds to assistant messages it returns (message.model_dump()).
RESPONSE_ONLY_FIELDS = {"refusal", "audio", "function_call", "annotations"}
RESPONSE_ONLY_REASON = "Response-only field, not sent."
NULL_TOOL_FIELDS = {"tool_calls", "tool_call_id"}
NULL_TOOL_REASON = "Null means not set; not sent."
ROLES = {"system", "user", "assistant", "tool"}
TOKEN_FIELDS = ("max_tokens", "max_completion_tokens")
IMAGE_PARTS = {"image_url", "input_image", "image"}
MATCH_TEXT = "Matches the pasted request"
DIFFER_TEXT = "Differs from the pasted request"
CREDENTIAL_REASON = ("Looks like a credential. Saved questions never store credentials; "
                     "set API keys and headers on the target instead.")
DETAIL_CHARS = 60
MAX_SAFE_INTEGER = 2 ** 53 - 1
UNSAFE_INTEGER_REASON = "Whole numbers beyond ±9,007,199,254,740,991 cannot be stored exactly."
MAX_NESTING = 64
NESTING_REASON = f"Nested more than {MAX_NESTING} levels deep; saved questions cannot hold it."


def _refuse_constant(value: str):
    raise ValueError(f"JSON must contain finite numbers, not {value}")


def _loads(text: str) -> Any:
    value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_refuse_constant)
    try:
        # Overflowing literals such as 1e999 parse to infinity without parse_constant.
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, UnicodeError) as error:
        raise ValueError("JSON must contain finite numbers and valid Unicode text") from error
    return value


def parse_requests(text: str) -> tuple[list[tuple[int | None, dict[str, Any]]], list[str]]:
    """(line or None, body) per request, and file-level errors.

    One JSON object is one request; otherwise each non-blank line is one request (JSONL)."""
    if len(text.encode("utf-8", "surrogatepass")) > MAX_REQUEST_PACK_BYTES:
        return [], ["Pasted text exceeds 1 MiB."]
    text = text.lstrip("﻿")
    if not text.strip():
        return [], ["Nothing to preview: paste a request body or choose a file."]
    not_object = "Paste one request object, or a JSONL file with one request object per line."
    try:
        value = _loads(text)
    except json.JSONDecodeError as whole_error:
        # Only \n ends a JSONL line: str.splitlines() would also split on U+2028 inside JSON strings.
        lines = [(number, line.removesuffix("\r")) for number, line in enumerate(text.split("\n"), 1)
                 if line.strip()]
        try:
            _loads(lines[0][1])
        except (json.JSONDecodeError, ValueError, RecursionError):
            # The first line is not a whole object: report the single-object syntax error.
            return [], [f"Not valid JSON: {whole_error.msg} (line {whole_error.lineno}, column {whole_error.colno})."]
        requests, errors = [], []
        for number, line in lines:
            try:
                body = _loads(line)
            except json.JSONDecodeError as error:
                errors.append(f"Line {number}: not valid JSON: {error.msg} (column {error.colno}).")
                continue
            except (ValueError, RecursionError) as error:
                errors.append(f"Line {number}: {error}.")
                continue
            if not isinstance(body, dict):
                errors.append(f"Line {number}: each line must be one request object.")
                continue
            requests.append((number, body))
        return requests, errors
    except (ValueError, RecursionError) as error:
        return [], [f"{error}."]
    if not isinstance(value, dict):
        return [], [not_object]
    return [(None, value)], []


def _path(loc: tuple) -> str:
    path = ""
    for part in loc:
        path += f"[{part}]" if isinstance(part, int) else (f".{part}" if path else str(part))
    return path


def _detail(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= DETAIL_CHARS else text[:DETAIL_CHARS - 1] + "…"


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _same(left: Any, right: Any) -> bool:
    # JSON does not tell 1 from 1.0, but true is never the number 1.
    if _is_number(left) and _is_number(right):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def _too_deep(value: Any) -> bool:
    pending = [(value, 1)]
    while pending:
        current, depth = pending.pop()
        if isinstance(current, (dict, list)):
            if depth > MAX_NESTING:
                return True
            children = current.values() if isinstance(current, dict) else current
            pending.extend((child, depth + 1) for child in children)
    return False


def _response_only(field: str, value: Any) -> bool:
    return field in RESPONSE_ONLY_FIELDS and (value is None or value == [])


def _null_tool_field(field: str, value: Any) -> bool:
    """Saved questions drop null tool_calls/tool_call_id, as SDK-dumped messages carry them."""
    return field in NULL_TOOL_FIELDS and value is None


def _sendable(body: dict[str, Any]) -> dict[str, Any]:
    """The pasted body without the fields classify() lists as Ignored for not being sent."""
    sendable = {field: value for field, value in body.items() if value is not None}
    messages = sendable.get("messages")
    if isinstance(messages, list):
        sendable["messages"] = [
            {field: value for field, value in message.items()
             if not _response_only(field, value) and not _null_tool_field(field, value)}
            if isinstance(message, dict) else message for message in messages]
    return sendable


def _unsafe_integers(value: Any, path: str) -> list[str]:
    """Paths of whole numbers a browser (JavaScript number) would round when saving."""
    if isinstance(value, int) and not isinstance(value, bool):
        return [path] if abs(value) > MAX_SAFE_INTEGER else []
    if isinstance(value, dict):
        return [found for key, child in value.items() for found in _unsafe_integers(child, f"{path}.{key}")]
    if isinstance(value, list):
        return [found for index, child in enumerate(value) for found in _unsafe_integers(child, f"{path}[{index}]")]
    return []


def _message_rejections(index: int, message: Any, ignored: list[dict[str, str]]) -> list[dict[str, str]]:
    where = f"messages[{index}]"
    if not isinstance(message, dict):
        return [{"field": where, "reason": "Each message must be a JSON object."}]
    rejected = []
    role = message.get("role")
    if not isinstance(role, str) or role not in ROLES:
        rejected.append({"field": f"{where}.role", "reason": (
            f"Role {_detail(role)} is not supported; saved questions hold "
            "system, user, assistant and tool messages.")})
    for field, value in message.items():
        if _response_only(field, value):
            ignored.append({"field": f"{where}.{field}", "reason": RESPONSE_ONLY_REASON})
        elif _null_tool_field(field, value):
            ignored.append({"field": f"{where}.{field}", "reason": NULL_TOOL_REASON})
        elif field not in MESSAGE_FIELDS:
            rejected.append({"field": f"{where}.{field}", "reason": (
                f"Message field \"{field}\" is not supported; saving would drop it.")})
    content = message.get("content")
    if isinstance(content, list):
        images = any(isinstance(part, dict) and isinstance(part.get("type"), str) and part["type"] in IMAGE_PARTS
                     for part in content)
        rejected.append({"field": f"{where}.content", "reason": (
            "Images are not supported; saved questions hold text only." if images else
            "Multi-part content is not supported; paste the content as one text string.")})
    elif content is not None and not isinstance(content, str):
        rejected.append({"field": f"{where}.content", "reason": "Message content must be text."})
    return rejected


def _token_limit_rejection(field: str, value: Any) -> dict[str, str] | None:
    if type(value) is int and value >= 1:
        return None
    return {"field": field, "reason": "The token limit must be a whole number of at least 1."}


def _validation_rejections(error: ValidationError) -> list[dict[str, str]]:
    rejected = []
    for item in error.errors(include_input=False, include_context=False, include_url=False):
        reason = item["msg"].removeprefix("Value error, ")
        loc = tuple(item["loc"])
        if loc[:1] == ("options",):
            loc = loc[1:]
        elif loc[:1] == ("fixture_id",):
            loc = ("name",)
        field = _path(loc)
        stack = re.match(r"message \[(\d+)\]: (.*)", reason, re.S)
        if stack and not field:
            field, reason = f"messages[{stack.group(1)}]", stack.group(2)
        rejected.append({"field": field or "request", "reason": reason[:1].upper() + reason[1:]})
    return rejected


def classify(body: dict[str, Any], name: str) -> tuple[dict[str, list], RequestPackCase | None]:
    """Sort one pasted body into Kept / Ignored / Rejected and build its saved question."""
    kept, ignored, rejected = [], [], []
    case: dict[str, Any] = {"fixture_id": name, "scorer": "none", "options": {}}
    if "messages" not in body:
        rejected.append({"field": "messages", "reason": "Missing: a chat request needs a messages list."})
    for field, value in body.items():
        if field in IGNORED:
            ignored.append({"field": field, "reason": IGNORED[field]})
            continue
        if value is None and field != "messages":
            ignored.append({"field": field, "reason": NULL_REASON})
            continue
        if _too_deep(value):
            rejected.append({"field": field, "reason": NESTING_REASON})
            continue
        unsafe = _unsafe_integers(value, field)
        if unsafe:
            rejected.extend({"field": path, "reason": UNSAFE_INTEGER_REASON} for path in unsafe)
        elif field == "messages":
            if not isinstance(value, list) or not value:
                rejected.append({"field": field, "reason": "Messages must be a non-empty list."})
                continue
            problems = [item for index, message in enumerate(value)
                        for item in _message_rejections(index, message, ignored)]
            rejected.extend(problems)
            if not problems:
                case["messages"] = _sendable({"messages": value})["messages"]
                kept.append({"field": field, "detail": _plural(len(value), "message")})
        elif field == "tools":
            try:
                if not isinstance(value, list) or not value:
                    raise ValueError("Tools must be a non-empty list of function definitions.")
                validate_tool_definitions(value, require_parameters=False)
            except ValueError as error:
                reason = str(error)
                rejected.append({"field": field, "reason": reason[:1].upper() + reason[1:]})
                continue
            case["tools"] = value
            kept.append({"field": field, "detail": _plural(len(value), "tool")})
        elif field in TOKEN_FIELDS:
            other = TOKEN_FIELDS[1 - TOKEN_FIELDS.index(field)]
            problem = _token_limit_rejection(field, value)
            # A null token field means not set (it is Ignored above), so it does not conflict.
            if body.get(other) is not None and field == "max_completion_tokens":
                problem = {"field": field, "reason": "max_tokens and max_completion_tokens cannot both be set."}
            if problem:
                rejected.append(problem)
                continue
            case[field] = value
            kept.append({"field": field, "detail": str(value)})
        else:
            secrets = credential_option_paths({field: value})
            if secrets:
                rejected.extend({"field": path, "reason": CREDENTIAL_REASON} for path in secrets)
                continue
            case["options"][field] = value
            kept.append({"field": field, "detail": _detail(value)})
    lists = {"kept": kept, "ignored": ignored, "added": [], "rejected": rejected}
    if rejected:
        return lists, None
    try:
        built = RequestPackCase.model_validate(case)
    except ValidationError as error:
        rejected.extend(_validation_rejections(error))
        return lists, None
    return lists, built


def _consumer_payload(config: RunConfig, case: RequestPackCase, checks: list[str]) -> dict[str, Any]:
    """The static body pack_specs + the client build for this case alone."""
    trial = config.model_copy(update={
        "checks": checks, "request_source": "request_pack",
        "request_pack": RequestPack(version=1, cases=[case])})
    spec = pack_specs(trial)[0]
    if "load" in checks:
        # Load test sends every request with temperature 0 unless the request or request_options set it.
        spec.options = deterministic_options(trial, spec.options)
    model = config.targets[0].model if config.targets else ""
    return build_request_payload(trial, model, spec)


def _output_source(config: RunConfig) -> str:
    options = config.test_options.get("correctness")
    return ("test_options.correctness.max_output_tokens" if options and options.max_output_tokens is not None
            else "max_output_tokens")


def _added_reason(config: RunConfig, field: str, load: bool) -> str:
    if field in TOKEN_FIELDS:
        return (_load_reason(field) if load else
                f"No token limit was pasted, so Giraffe sends the run's output limit ({_output_source(config)}).")
    if field == "stream_options.include_usage":
        return "Streaming runs ask the server to report token usage."
    top = field.split(".", 1)[0]
    if top in config.request_options:
        return f"Run setting request_options.{top}; the pasted request did not set it."
    if load and field == "temperature":
        return _load_reason(field)
    return "Added by run settings."


def _compare(config: RunConfig, pasted: dict[str, Any], sent: dict[str, Any], path: str,
             added: list, differences: list, load: bool) -> None:
    for key in [*pasted, *(key for key in sent if key not in pasted)]:
        where = f"{path}.{key}" if path else key
        if not path and key in IGNORED:
            continue
        if key not in pasted and isinstance(sent[key], dict) and sent[key]:
            _compare(config, {}, sent[key], where, added, differences, load)
        elif key not in pasted:
            added.append({"field": where, "value": sent[key], "reason": _added_reason(config, where, load)})
        elif key not in sent:
            differences.append({"field": where, "pasted": pasted[key], "sent": None})
        elif isinstance(pasted[key], dict) and isinstance(sent[key], dict):
            _compare(config, pasted[key], sent[key], where, added, differences, load)
        elif not _same(pasted[key], sent[key]):
            differences.append({"field": where, "pasted": pasted[key], "sent": sent[key]})


def _load_reason(field: str) -> str:
    if field in TOKEN_FIELDS:
        return "When Load test is selected, saved questions are sent with the run's output limit (max_output_tokens)."
    if field == "temperature":
        return ("When Load test is selected, saved questions are sent with temperature 0 unless the request "
                "or request_options sets it.")
    return "When Load test is selected: added by run settings."


STREAM_OPTIONS_REASON = "Saved, but sent only while streaming; the run's Streaming setting is off."


def match_check(config: RunConfig, body: dict[str, Any], case: RequestPackCase) -> tuple[list, dict[str, Any], list]:
    """Added-by-run-settings entries, the match check and extra Ignored entries for one saved question."""
    added: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []
    ignored: list[dict[str, str]] = []
    body = _sendable(body)
    # Saved questions are sent once per run: with Load test's settings when it is selected (pack_specs).
    checks = [check for check in ("load", "correctness") if check in config.checks] or ["correctness"]
    sent = _consumer_payload(config, case, checks)
    if "stream_options" in body and not sent.get("stream") and "stream_options" not in sent:
        # Like stream itself, stream_options follows the run's Streaming setting; it is kept for streaming runs.
        body = {key: value for key, value in body.items() if key != "stream_options"}
        ignored.append({"field": "stream_options", "reason": STREAM_OPTIONS_REASON})
    _compare(config, body, sent, "", added, differences, "load" in checks)
    if sent.get("stream"):
        # Runtime additions: they depend on what the server showed during this run.
        options = sent.get("stream_options")
        if isinstance(options, dict) and "include_usage" not in options:
            added.append({"field": "stream_options.include_usage", "value": True,
                          "reason": "Added while streaming when the server reports token usage."})
        if not sent.get("tools") and not sent.get("response_format") and "logprobs" not in sent:
            reason = ("Added only while streaming, when Giraffe's token-evidence probe finds the server "
                      "returns logprobs; never sent with tools or a response format.")
            added.append({"field": "logprobs", "value": True, "reason": reason})
            if "top_logprobs" not in sent:
                added.append({"field": "top_logprobs", "value": 0, "reason": reason})
    clean = not differences
    return added, {"clean": clean, "text": MATCH_TEXT if clean else DIFFER_TEXT, "differences": differences}, ignored


def _count_error(total: int) -> str:
    # Same wording as capacity_error, which needs the built questions this early check has not made yet.
    return (f"Cannot paste request: Saved questions would hold {total:,} of "
            f"{MAX_REQUEST_PACK_CASES:,} allowed questions.")


def _json_numbers(value: Any) -> Any:
    """Whole-number floats as integers, as a browser saves them (JSON.stringify(1.0) is "1")."""
    if isinstance(value, float) and value.is_integer() and abs(value) <= MAX_SAFE_INTEGER:
        return int(value)
    if isinstance(value, dict):
        return {key: _json_numbers(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_json_numbers(child) for child in value]
    return value


def _saved(case: RequestPackCase) -> dict[str, Any]:
    # CLI and UI save these exact values, so both give the same pack identity.
    return _json_numbers(case.model_dump(mode="json"))


def preview_paste(config: RunConfig, text: str, names: list[str | None] | None = None) -> dict[str, Any]:
    """Preview pasted request bodies as saved questions added to config.request_pack."""
    existing = list(config.request_pack.cases) if config.request_pack is not None else []
    used = {case.fixture_id for case in existing}
    bodies, errors = parse_requests(text)
    if len(existing) + len(bodies) > MAX_REQUEST_PACK_CASES:
        # Refuse before sorting each request: a large JSONL would otherwise build a preview per line.
        return {"requests": [], "errors": [*errors, _count_error(len(existing) + len(bodies))],
                "can_save": False, "cases": None}
    names = list(names or [])
    extra = [name for name in names[len(bodies):] if isinstance(name, str) and name.strip()]
    if bodies and extra:
        errors.append(f"{_plural(len(names), 'name')} given for {_plural(len(bodies), 'request')}; "
                      "give at most one name per request, in request order.")
    chosen = [(names[index].strip() if index < len(names) and isinstance(names[index], str) else "") or None
              for index in range(len(bodies))]
    # Name errors are kept per request too, so the UI can show each under its line's name field.
    name_errors = {name: (f"Name \"{name}\" is already used by a saved question." if name in used else
                          f"Name \"{name}\" is used by more than one pasted request." if chosen.count(name) > 1 else None)
                   for name in chosen if name is not None}
    taken = used | {name for name in chosen if name is not None}
    counter = 0
    requests, cases = [], []
    for (line, body), name in zip(bodies, chosen, strict=True):
        if name is None:
            counter += 1
            while f"request-{counter}" in taken:
                counter += 1
            name = f"request-{counter}"
        lists, case = classify(body, name)
        warnings = []
        model = body.get("model")
        if isinstance(model, str):
            warnings = [f"Pasted model \"{model}\" differs from target \"{target.name}\" model \"{target.model}\"."
                        for target in config.targets if target.model and target.model != model]
        match = None
        if case is not None:
            lists["added"], match, ignored = match_check(config, body, case)
            lists["ignored"] += ignored
            cases.append(case)
        requests.append({"line": line, "name": name, **lists, "warnings": warnings, "match": match,
                         "name_error": name_errors.get(name),
                         "stack": stack_details(case) if case is not None else None,
                         "case": _saved(case) if case is not None else None})
    complete = bool(requests) and all(request["case"] is not None for request in requests)
    if complete and not errors:
        problem = capacity_error(existing + cases, "paste request")
        if problem:
            errors.append(problem)
    errors += [error for error in name_errors.values() if error is not None]
    can_save = complete and not errors
    return {"requests": requests, "errors": errors, "can_save": can_save,
            "cases": [_saved(case) for case in cases] if can_save else None}


def _list_lines(title: str, items: list[str]) -> list[str]:
    return [f"{title}:", *(f"  {item}" for item in items)] if items else [f"{title}: none"]


def preview_text(preview: dict[str, Any]) -> str:
    """The CLI text form of a Paste request preview."""
    from .question_stack import stack_text

    blocks = []
    for request in preview["requests"]:
        header = f"Request {request['name']}" + (f" (line {request['line']})" if request["line"] is not None else "")
        lines = [header]
        lines += _list_lines("Kept", [f"{item['field']} ({item['detail']})" for item in request["kept"]])
        lines += _list_lines("Ignored", [f"{item['field']}: {item['reason']}" for item in request["ignored"]])
        lines += _list_lines("Added by run settings", [
            f"{item['field']} = {json.dumps(item['value'], ensure_ascii=False)}: {item['reason']}"
            for item in request["added"]])
        lines += _list_lines("Rejected", [f"{item['field']}: {item['reason']}" for item in request["rejected"]])
        match = request["match"]
        if match is None:
            lines.append("Match check: not run; fix the Rejected fields first")
        else:
            lines.append(f"Match check: {match['text']}")
            for difference in match["differences"]:
                lines.append(f"  {difference['field']}: pasted {json.dumps(difference['pasted'], ensure_ascii=False)}, "
                             f"sent {json.dumps(difference['sent'], ensure_ascii=False)}")
        lines += [f"Warning: {warning}" for warning in request["warnings"]]
        lines.append("Answer check: No answer check")
        if request["case"] is not None:
            lines.append(stack_text(RequestPackCase.model_validate(request["case"])))
        blocks.append("\n".join(lines))
    blocks += [f"Error: {error}" for error in preview["errors"]]
    if preview["can_save"]:
        count = len(preview["cases"])
        blocks.append(f"Ready to save {_plural(count, 'question')}.")
    else:
        blocks.append("Nothing can be saved until every request is free of Rejected fields and errors.")
    return "\n\n".join(blocks)



# Saved-question files for the CLI: --request-pack PATH, --output PATH, else the JSON --config file.

def read_request_text(path: Path) -> str:
    """Pasted request text from a file, or stdin for -."""
    raw = (sys.stdin.buffer.read(MAX_REQUEST_PACK_BYTES + 1) if path == Path("-") else
           path.open("rb").read(MAX_REQUEST_PACK_BYTES + 1))
    if len(raw) > MAX_REQUEST_PACK_BYTES:
        raise ValueError("Request file exceeds 1 MiB")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeError as error:
        raise ValueError("Request file must be UTF-8 text") from error


class QuestionFile:
    """Where saved questions are read from and written to, preserving other content."""

    def __init__(self, config_path: Path, pack_path: str | None, output: Path | None = None):
        from .cli_parser import load_configuration

        if pack_path is not None and output is not None:
            raise ValueError("Pass --request-pack or --output, not both")
        self.config_path = config_path
        self.pack_path = Path(pack_path) if pack_path is not None else None
        self.output = output
        self.values = load_configuration(config_path)
        if self.pack_path is not None:
            if self.values.get("request_pack") is not None:
                raise ValueError("Do not combine an inline request_pack with --request-pack; pass --output PATH "
                                 "to write the configuration with its saved questions to a JSON file instead")
            if "://" in pack_path:
                raise ValueError("--request-pack requires a local JSON file path")
        self.cases = self._raw_cases()

    def _raw_cases(self) -> list[dict[str, Any]]:
        from .question_variants import detach_missing_parents

        if self.pack_path is None:
            pack = self.values.get("request_pack")
            if not (isinstance(pack, dict) and isinstance(pack.get("cases"), list)):
                return []
        else:
            if not self.pack_path.exists():
                return []
            from .request_pack import load_request_pack

            if self._emptied():
                return []  # Every question was removed.
            load_request_pack(self.pack_path)
            pack = json.loads(self.pack_path.read_bytes())
        # A variant whose parent is missing becomes an ordinary question, with a warning.
        pack, warnings = detach_missing_parents(pack)
        for warning in warnings:
            print(f"Warning: {warning}", file=sys.stderr)
        return list(pack["cases"])

    def _emptied(self) -> bool:
        try:
            pack = json.loads(self.pack_path.read_bytes())
        except (OSError, ValueError):
            return False
        return isinstance(pack, dict) and pack.get("cases") == []

    def config(self) -> ConfigDraft:
        """The draft config holding the current saved questions."""
        values = dict(self.values)
        if self.cases:
            values.update(request_pack={"version": 1, "cases": self.cases}, request_source="request_pack")
        return ConfigDraft.model_validate(values)

    def check_writable(self) -> None:
        """Refuse before previewing when saving could only fail or lose data: a YAML or stdin --config
        cannot be rewritten, and --output never replaces an existing file."""
        if self.output is not None and (self.output.exists() or self.output.is_symlink()):
            raise ValueError(f"Configuration already exists: {self.output}; --output writes a new file. To change "
                             f"its saved questions, pass --config {self.output} (a JSON configuration is rewritten "
                             "in place) instead of --output")
        if self.pack_path is not None or self.output is not None:
            return
        if self.config_path == Path("-") or self.config_path.suffix.lower() != ".json":
            output = "--output PATH to write the configuration with its saved questions to a JSON file"
            # An inline request_pack cannot be combined with --request-pack, so only --output works then.
            routes = (output if self.values.get("request_pack") is not None else
                      f"--request-pack PATH to save the questions to a request-pack JSON file, or {output}")
            raise ValueError(f"Saving rewrites the configuration file, which must be JSON; pass {routes} instead")

    def write(self, cases: list[dict[str, Any]]) -> Path:
        """Replace the saved questions atomically: all of them are written, or nothing changes."""
        from .reporting import _atomic_write_chunks

        self.check_writable()
        pack = {"version": 1, "cases": cases}
        RequestPack.model_validate(pack)
        if self.pack_path is not None:
            path, document = self.pack_path, pack
        else:
            document = {**self.values, "request_pack": pack, "request_source": "request_pack"}
            ConfigDraft.model_validate(document)
            path = self.output or self.config_path
        # Write through a symlink to its target, and keep the file's permissions.
        target = Path(os.path.realpath(path))
        mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
        _atomic_write_chunks(target, (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",),
                             mode=mode)
        self.cases = cases
        return path


SCORER_LABELS = {"none": "No answer check", "exact": "Exact match", "contains": "Contains text",
                 "json": "JSON check", "judge": "AI evaluator"}


def change_answer_check(cases: list[dict[str, Any]], fixture_id: str, scorer: str, *, expected: str | None = None,
                        schema: dict[str, Any] | None = None, rubric: str | None = None) -> list[dict[str, Any]]:
    """The saved questions with one question's answer check replaced, validated as a saved question."""
    index = next((index for index, case in enumerate(cases)
                  if isinstance(case, dict) and case.get("fixture_id") == fixture_id), None)
    if index is None:
        raise ValueError(f"No saved question with ID {fixture_id!r}")
    case = {key: value for key, value in cases[index].items() if key not in {"scorer", "expected", "schema", "rubric"}}
    case["scorer"] = scorer
    if expected is not None:
        if scorer == "json":
            try:
                case["expected"] = _loads(expected)
            except (ValueError, RecursionError) as error:
                raise ValueError("--expected must be a JSON value for the json answer check") from error
        else:
            case["expected"] = expected
    if schema is not None:
        case["schema"] = schema
    if rubric is not None:
        case["rubric"] = rubric
    validated = _json_numbers(RequestPackCase.model_validate(case).model_dump(mode="json"))
    parent = next((item for item in cases if isinstance(item, dict) and validated.get("parent") is not None
                   and item.get("fixture_id") == validated["parent"]), None)
    if parent is not None:  # A question variant must still differ from its parent, as in the web UI.
        require_changes(parent, validated)
    return [*cases[:index], validated, *cases[index + 1:]]
