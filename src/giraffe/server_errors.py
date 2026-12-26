"""The servers' own error messages a run's verdicts rest on: one derivation for the terminal and the run page.

Read from the retained report, so retention ``none`` and storage eviction leave nothing to show. The lines are
never part of check summaries or details, so JUnit, CI Markdown and ``--json`` never carry them.
"""
from __future__ import annotations

from . import reason_codes as rc, states
from .models import RunReport

MAX_SERVER_ERROR_ENTRIES = 3
_PROBE_SCENARIOS = frozenset({"client_cancel", "client_deadline", "deadline_probe",
                             states.SETUP_PROBE_PERFORMANCE_EVIDENCE})


def server_error_lines(report: RunReport) -> dict[str, dict]:
    """Per target, distinct (HTTP status, message) pairs of failed requests behind a non-passing check.

    ``{target: {"entries": [{"http_status", "message", "count"}], "omitted": n}}``, first occurrence first,
    at most ``MAX_SERVER_ERROR_ENTRIES`` entries; ``omitted`` counts the further distinct messages.
    Readiness probes can also explain a blocked restart when the target has affected checks.
    """
    if report.manifest.get("config", {}).get("retention") == "none":
        return {}
    evidence_by_target: dict[str, set[str]] = {}
    for check in report.checks:
        if check.status in states.PROBLEM_STATUSES:
            evidence_by_target.setdefault(check.target, set()).update(check.evidence_ids)
    targets = report.observations.get("targets", {})
    blocked_restarts = {
        target for target in evidence_by_target
        if ((targets.get(target) or {}).get("restart") or {}).get("status") == states.RESTART_BLOCKED
    }
    groups: dict[str, dict[tuple[int | None, str], int]] = {}
    for record in report.requests:
        if (not record.server_message or record.status != states.REQUEST_FAILED or record.identity is not None
                or record.intentional or record.error_code == rc.INTENTIONAL_CANCELLATION
                or record.scenario in _PROBE_SCENARIOS):
            continue
        is_blocked_readiness = record.scenario == states.SETUP_PROBE_READINESS and record.target in blocked_restarts
        if record.id in evidence_by_target.get(record.target, ()) or is_blocked_readiness:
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
