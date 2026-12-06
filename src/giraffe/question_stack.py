"""Stack details for a saved question: one numbered row per message, sizes in chars.

The size formula is shared with the web UI: content code points plus the code points
of the compact JSON of any tool calls; offered tools count their compact JSON.
"""

from __future__ import annotations

import json
from typing import Any

from .models import RequestPackCase, RequestPackMessage

OPENING_CHARS = 60
ROLE_LABELS = {"system": "System", "user": "User", "assistant": "Assistant", "tool": "Tool result"}


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _message(message: RequestPackMessage | dict[str, Any]) -> dict[str, Any]:
    return message.model_dump() if isinstance(message, RequestPackMessage) else message


def message_chars(message: RequestPackMessage | dict[str, Any]) -> int:
    """Characters sent for one message, including its tool-call JSON."""
    value = _message(message)
    calls = value.get("tool_calls")
    return len(value.get("content") or "") + (len(_compact(calls)) if calls else 0)


def tools_chars(tools: list[dict[str, Any]] | None) -> int:
    return len(_compact(tools)) if tools else 0


def stack_details(case: RequestPackCase) -> dict[str, Any]:
    names: dict[str, str] = {}
    rows = []
    for index, message in enumerate(case.messages):
        calls = message.tool_calls or []
        for call in calls:
            names[call["id"]] = call["function"]["name"]
        content = message.content or ""
        rows.append({
            "index": index, "role": message.role,
            "label": "Assistant tool call" if calls else ROLE_LABELS[message.role],
            "chars": message_chars(message), "opening": content[:OPENING_CHARS],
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
    opening = json.dumps(content[:OPENING_CHARS], ensure_ascii=False)
    return opening[:-1] + "…\"" if len(content) > OPENING_CHARS else opening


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
        if message.tool_calls:
            parts.append(", ".join(f"{call['function']['name']} ({call['id']})" for call in message.tool_calls))
        if row["answers_call"] is not None:
            tool = f" ({row['answers_tool']})" if row["answers_tool"] else ""
            parts.append(f"answers {row['answers_call']}{tool}")
        if message.content or not message.tool_calls:
            parts.append(_quoted(message.content or ""))
        lines.append(" · ".join(parts))
    tools = details["tools"]
    if tools["count"]:
        lines.append(" · ".join(["Tools", _plural(tools["count"], "tool"), f"{tools['chars']:,} chars",
                                 ", ".join(tools["names"])]))
    return "\n".join(lines)
