"""The servers' own error messages a run's verdicts rest on: one derivation for the terminal and the run page.

Read from the retained report, so retention ``none`` and storage eviction leave nothing to show. The lines are
never part of check summaries or details, so JUnit, CI Markdown and ``--json`` never carry them.
"""
from __future__ import annotations

from typing import Any

from . import reason_codes as rc, states

MAX_SERVER_ERROR_ENTRIES = 3
_PROBE_SCENARIOS = frozenset({"client_cancel", "client_deadline", "deadline_probe"})


def server_error_lines(report: Any) -> dict[str, dict]:
    """Per target, distinct (HTTP status, message) pairs of failed requests behind a non-passing check.

    ``{target: {"entries": [{"http_status", "message", "count"}], "omitted": n}}``, first occurrence first,
    at most ``MAX_SERVER_ERROR_ENTRIES`` entries; ``omitted`` counts the further distinct messages.
    A failed cold-start readiness probe (sent without check ids) counts when its target has a non-passing check.
    """
    open_checks: dict[str, set[str]] = {}
    for check in report.checks:
        if check.status != states.CHECK_PASS:
            open_checks.setdefault(check.target, set()).add(check.id)
    groups: dict[str, dict[tuple[int | None, str], int]] = {}
    for record in report.requests:
        checks = open_checks.get(record.target)
        if (not record.server_message or record.status != "failed" or not checks or record.intentional
                or record.error_code == rc.INTENTIONAL_CANCELLATION or record.scenario in _PROBE_SCENARIOS):
            continue
        if record.scenario == states.SETUP_PROBE_READINESS or checks.intersection(record.check_ids):
            counts = groups.setdefault(record.target, {})
            key = (record.http_status, record.server_message)
            counts[key] = counts.get(key, 0) + 1
    return {target: {"entries": [{"http_status": status, "message": message, "count": count}
                                 for (status, message), count in list(counts.items())[:MAX_SERVER_ERROR_ENTRIES]],
                     "omitted": max(0, len(counts) - MAX_SERVER_ERROR_ENTRIES)}
            for target, counts in groups.items()}


def server_error_text(group: dict) -> list[str]:
    """The lines shown for one target's group, identically in the terminal and on the run page."""
    lines = [f"Server said (HTTP {entry['http_status']}): {entry['message']}"
             + (f" ×{entry['count']}" if entry["count"] > 1 else "") for entry in group["entries"]]
    if group["omitted"]:
        lines.append(f"{group['omitted']} more server {'message' if group['omitted'] == 1 else 'messages'} in the request evidence.")
    return lines
