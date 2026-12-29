"""Evidence journal lines as EvidenceWriter formats them, for hand-built journals."""

from giraffe.evidence import _json_line
from giraffe.models import CURRENT_SCHEMA


def line(kind, **fields):
    return _json_line({"type": kind, **fields})


def header(**fields):
    return line("header", schema_version=CURRENT_SCHEMA, **fields)


def record(slot, **fields):
    return line("record", request_slot=slot, budget_request_slot=slot, budget_exempt=False, record={
        "id": str(slot), "target": "service", "fixture_id": "fixture", "scenario": "warm",
        "check_ids": ["serving"], "started_at": "2026-10-27T10:00:00Z", "status": "completed", **fields})


def stop_cause(kind="user", text="cancelled by user", scope=None):
    return line("stop_cause", stop_cause={"kind": kind, "text": text, "scope": scope})
