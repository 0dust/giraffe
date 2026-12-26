"""Stack details for a saved question: one numbered row per message, sizes in chars.

The size formula is shared with the web UI: code points of the text plus the code points
of the compact JSON of any tool calls; images are counted, not sized; offered tools count their compact JSON. Compact
JSON is written as the browser's JSON.stringify writes it (numbers such as 1.0 as 1,
integer-like keys first), so both sides count the same characters.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any

from .message_content import content_text, image_count, images_label
from .models import RequestPackCase, RequestPackMessage

OPENING_CHARS = 60
ROLE_LABELS = {"system": "System", "developer": "Developer", "user": "User", "assistant": "Assistant", "tool": "Tool result"}


def _js_number(value: float) -> str:
    """ECMAScript Number::toString for a finite float (shortest round-trip digits)."""
    if value == 0:
        return "0"
    sign, digits, exponent = Decimal(repr(abs(value))).normalize().as_tuple()
    text = "".join(map(str, digits))
    size, point = len(text), len(text) + exponent
    prefix = "-" if value < 0 else ""
    if size <= point <= 21:
        return prefix + text + "0" * (point - size)
    if 0 < point <= 21:
        return prefix + text[:point] + "." + text[point:]
    if -6 < point <= 0:
        return prefix + "0." + "0" * -point + text
    power = point - 1
    return f"{prefix}{text[0]}{'.' + text[1:] if size > 1 else ''}e{'+' if power >= 0 else '-'}{abs(power)}"


def _js_key_order(key: str) -> tuple[int, int]:
    index = key.isascii() and key.isdigit() and (key == "0" or key[0] != "0") and int(key) < 2**32 - 1
    return (0, int(key)) if index else (1, 0)


def _compact(value: Any) -> str:
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda item: _js_key_order(item[0]))
        return "{" + ",".join(f"{_compact(key)}:{_compact(item)}" for key, item in items) + "}"
    if isinstance(value, list):
        return "[" + ",".join(map(_compact, value)) + "]"
    if isinstance(value, float):
        return _js_number(value)
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 2**53:
        # The browser holds such integers as doubles (1e21 is written 1e+21). Sizing
        # only: the stored and sent bytes keep the integer as written.
        try:
            return _js_number(float(value))
        except OverflowError:
            return "null"
    return json.dumps(value, ensure_ascii=False)


def _message(message: RequestPackMessage | dict[str, Any]) -> dict[str, Any]:
    return message.model_dump() if isinstance(message, RequestPackMessage) else message


def message_chars(message: RequestPackMessage | dict[str, Any]) -> int:
    """Text characters sent for one message, including its tool-call JSON. Images have no known size."""
    value = _message(message)
    calls = value.get("tool_calls")
    return len(content_text(value.get("content"))) + (len(_compact(calls)) if calls else 0)


def images_workload(messages: list[RequestPackMessage] | list[dict[str, Any]]) -> dict[str, int]:
    """The request's image count, recorded only when it has images."""
    count = sum(image_count(_message(message).get("content")) for message in messages)
    return {"images": count} if count else {}


def tools_chars(tools: list[dict[str, Any]] | None) -> int:
    return len(_compact(tools)) if tools else 0


def stack_details(case: RequestPackCase) -> dict[str, Any]:
    names: dict[str, str] = {}
    rows = []
    for index, message in enumerate(case.messages):
        calls = message.tool_calls or []
        for call in calls:
            names[call["id"]] = call["function"]["name"]
        content, images = content_text(message.content), image_count(message.content)
        rows.append({
            "index": index, "role": message.role,
            "label": "Assistant tool call" if calls else ROLE_LABELS[message.role],
            "chars": message_chars(message), "opening": content[:OPENING_CHARS],
            **({"images": images} if images else {}),
            "tool_names": [call["function"]["name"] for call in calls],
            "answers_call": message.tool_call_id,
            "answers_tool": names.get(message.tool_call_id) if message.tool_call_id else None,
        })
    tools = case.tools or []
    return {"fixture_id": case.fixture_id, "messages": rows,
            "tools": {"count": len(tools), "chars": tools_chars(tools),
                      "names": [tool["function"]["name"] for tool in tools]},
            "uses_tools": case.uses_tools}


def _quoted(content: str) -> str:
    """Opening words as the editor shows them: verbatim, line breaks collapsed, empty shows nothing."""
    if not content:
        return ""
    shown = re.sub(r"\s*[\r\n]+\s*", " ", content[:OPENING_CHARS])
    return f'"{shown}{"…" if len(content) > OPENING_CHARS else ""}"'


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def stack_text(case: RequestPackCase) -> str:
    details = stack_details(case)
    header = [case.fixture_id, _plural(len(case.messages), "message")]
    if details["uses_tools"]:
        header.append("uses tools")
    lines = [" · ".join(header)]
    for row, message in zip(details["messages"], case.messages, strict=True):
        parts = [f"[{row['index']}] {row['label']}", f"{row['chars']:,} chars"]
        if images := row.get("images"):
            parts.append(images_label(images))
        if message.tool_calls:
            parts.append(", ".join(f"{call['function']['name']} ({call['id']})" for call in message.tool_calls))
        if row["answers_call"] is not None:
            tool = f" ({row['answers_tool']})" if row["answers_tool"] else ""
            parts.append(f"answers {row['answers_call']}{tool}")
        if opening := _quoted(content_text(message.content)):
            parts.append(opening)
        lines.append(" · ".join(parts))
    tools = details["tools"]
    if tools["count"]:
        lines.append(" · ".join(["Tools", _plural(tools["count"], "tool"), f"{tools['chars']:,} chars",
                                 ", ".join(tools["names"])]))
    return "\n".join(lines)
