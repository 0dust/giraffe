"""Every surface that looks at an unfinished run reads its evidence journal the same way."""

import json
import os
import socket
from datetime import datetime, timezone

import pytest

from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.models import RequestRecord
from giraffe.storage import journal_intact, write_metadata
from tests import journal_lines as lines
from tests.test_web import browser
from tests.test_web_metadata_reconcile import WEB_THREADS_REALTIME

pytestmark = pytest.mark.realtime(reason=WEB_THREADS_REALTIME)

USER = lines.stop_cause("user", "cancelled by user")
WARNING = {"key": "service|2|run", "target": "service", "deadline_seconds": 2, "deadline_source": "run",
           "setting": "request_timeout_seconds", "finished": 3, "timed_out": 3, "answer_started": 0,
           "reasoning_only": 0, "no_output": 3}


def warning_line(**changes):
    warning = {key: value for key, value in {**WARNING, **changes}.items() if value is not None}
    return lines.line("progress", progress={"event": "timeout_warning", "timeout_warning": warning})


def journal(*body, header=None):
    header = lines.header(run_id="cli", manifest={}) if header is None else header
    return (header + "".join(body)).encode()


RECORDS = lines.record(0) + lines.record(1)
UNUSABLE = (None, 0, 0, None, False)
# (recovered requests, live requests, timeout warnings, stop kind, intact); one stop kind for all surfaces.
CASES = {
    "valid": (journal(RECORDS, warning_line(), USER), (2, 2, 1, "user", True)),
    "unfinished_last_line": (journal(RECORDS, USER.removesuffix("\n")), (2, 2, 0, None, True)),
    "invalid_json": (journal(RECORDS, '{"type":"record",\n', USER), (2, 2, 0, "user", True)),
    "unknown_type": (journal(RECORDS, lines.line("future", stop_cause=None), USER), (2, 2, 0, "user", True)),
    "invalid_stop_kind": (journal(RECORDS, lines.stop_cause("future")), (2, 2, 0, None, True)),
    "invalid_stop_scope": (journal(RECORDS, lines.stop_cause(scope="other")), (2, 2, 0, None, True)),
    "invalid_scope_after_valid_cause": (
        journal(RECORDS, USER, lines.stop_cause("request_budget", "budget", "other")), (2, 2, 0, "user", True)),
    "cleared_cause": (journal(RECORDS, USER, lines.line("stop_cause", stop_cause=None)), (2, 2, 0, None, True)),
    # json.dumps's default spacing, which EvidenceWriter does not use.
    "spaced_cleared_cause": (journal(RECORDS, USER, json.dumps({"type": "stop_cause", "stop_cause": None}) + "\n"),
                             (2, 2, 0, None, True)),
    "type_not_first": (journal(RECORDS, USER, '{"stop_cause":null,"type":"stop_cause"}\n'), (2, 2, 0, "user", True)),
    "repeated_type": (journal(RECORDS, USER, '{"type":"record","type":"stop_cause","stop_cause":null}\n'),
                      (2, 2, 0, "user", True)),
    "repeated_header_type": (journal(RECORDS, header='{"type":"record",' + lines.header().removeprefix("{")), UNUSABLE),
    "invalid_utf8": (journal(lines.record(0), lines.record(1, output="bad@byte"), USER).replace(b"@", b"\xff"),
                     (2, 2, 0, "user", True)),
    "incomplete_record": (journal(lines.record(0), lines.line(
        "record", request_slot=1, budget_request_slot=1, record={"id": "1", "target": "service",
                                                                 "status": "completed"}), USER),
                          (1, 1, 0, "user", True)),
    "invalid_optional_envelope": (journal(lines.record(0), lines.line(
        "record", request_slot="x", budget_request_slot=1, sent="yes",
        record=json.loads(lines.record(1))["record"]), USER), (2, 2, 0, "user", True)),
    "invalid_timeout_warning": (journal(RECORDS, warning_line(finished=None), USER), (2, 2, 0, "user", True)),
    "timeout_warning_with_huge_deadline": (
        journal(lines.record(0), warning_line(deadline_seconds=10 ** 310), lines.record(1), USER),
        (2, 2, 0, "user", True)),
    "timeout_warning_without_key": (journal(RECORDS, warning_line(key=None), USER), (2, 2, 0, "user", True)),
    "missing_header": (journal(RECORDS, USER, header=""), UNUSABLE),
    "older_header": (journal(RECORDS, USER, header=lines.line("header", schema_version="7")), UNUSABLE),
    "header_after_record": (journal(RECORDS, lines.header(), USER, header=""), UNUSABLE),
}


def running(tmp_path):
    directory = tmp_path / "cli"
    write_metadata(directory, {"id": "cli", "state": "running",
        "heartbeat_at": datetime.now(timezone.utc).isoformat(),
        "owner_pid": os.getpid(), "owner_host": socket.gethostname()})
    return directory


@pytest.mark.parametrize("case", CASES)
async def test_surfaces_agree(tmp_path, case):
    content, (recovered_requests, live_requests, warnings, kind, intact) = CASES[case]
    directory = running(tmp_path)
    (directory / "evidence.jsonl").write_bytes(content)
    async with browser(tmp_path) as api:
        detail = (await api.get("/api/runs/cli")).json()
        row = (await api.get("/api/runs")).json()["runs"][0]
    report = recover_evidence(directory, {})
    assert (len(detail["live_requests"]), len(detail["timeout_warnings"])) == (live_requests, warnings)
    assert detail["stop_kind"] == row["stop_kind"] == kind
    assert detail["abort_reason"] == row["abort_reason"] == ("cancelled by user" if kind else None)
    assert journal_intact(directory) is intact
    if recovered_requests is None:
        assert report is None
    else:
        assert len(report.requests) == recovered_requests
        assert (report.observations["stop_cause"] or {}).get("kind") == kind
        assert len(report.observations["targets"].get("service", {}).get("timeout_warnings", [])) == warnings


async def test_live_requests_show_only_recorded_measurements(tmp_path):
    directory = running(tmp_path)
    zeros = {"valid": False, "score": None, "elapsed_ms": 0, "first_output_ms": 0, "input_chars": 0,
             "requested_max_tokens": 0, "requested_input_tokens": 0, "tool_calls_stripped": True}
    (directory / "evidence.jsonl").write_bytes(journal(lines.record(0), lines.record(1, **zeros)))
    async with browser(tmp_path) as api:
        rows = (await api.get("/api/runs/cli")).json()["live_requests"]
        assert (await api.get("/api/runs/cli/events?after=0")).json()["records"] == rows
    recorded = {"target": "service", "fixture_id": "fixture", "scenario": "warm", "check_ids": ["serving"],
                "started_at": "2026-10-27T10:00:00Z", "status": "completed", "intentional": False}
    # The request window always carries the three request sizes; null means not recorded.
    unknown = {"input_chars": None, "requested_max_tokens": None, "requested_input_tokens": None}
    assert rows == [{"id": "0", "slot": 0, **recorded, **unknown}, {"id": "1", "slot": 1, **recorded, **zeros}]


async def test_live_requests_outlive_an_answer_check_that_cannot_be_read_back(tmp_path):
    directory = running(tmp_path)
    # Accepted from YAML, where 200 is a number. As JSON text the key matches the argument, which is not an integer.
    parameters = {"type": "object", "properties": {200: {"type": "integer"}}, "additionalProperties": True}
    evaluation = {"messages": [], "scorer": "tool", "tool_expectation": {
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": parameters}}],
        "expected_calls": [{"name": "lookup", "arguments": {"200": "good"}}]}}
    writer = EvidenceWriter(directory)
    for index, check in enumerate((None, evaluation)):
        request = RequestRecord(id=str(index), target="service", fixture_id="fixture", scenario="tools",
            check_ids=["tools"], started_at="2026-10-27T10:00:00Z", status="completed", valid=True, score=False,
            elapsed_ms=12, output="private answer", evaluation=check)
        request._request_slot = request._budget_request_slot = index
        writer.record_finished(request)
    writer.close()
    with (directory / "evidence.jsonl").open("a") as stream:  # Other invalid fields still reject the row.
        stream.write(lines.record(2, elapsed_ms="soon", evaluation={"scorer": 1}))
    async with browser(tmp_path) as api:
        detail = (await api.get("/api/runs/cli")).json()
        events = (await api.get("/api/runs/cli/events?after=0")).json()
    rows = detail["live_requests"]
    assert events["records"] == rows and detail["live_request_count"] == 2
    assert [(row["id"], row["status"], row["score"], row["elapsed_ms"]) for row in rows] == [
        ("0", "completed", False, 12), ("1", "completed", False, 12)]
    assert not any(key in row for row in rows for key in ("evaluation", "output"))
    # Recovery does not report a request whose answer check it cannot state.
    assert [request.id for request in recover_evidence(directory, {}).requests] == ["0"]


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("case_id", ["stop_cause", "stop_reason"])
@pytest.mark.parametrize("header", [True, False])
async def test_listing_decodes_no_request_row(tmp_path, monkeypatch, case_id, stopped, header):
    directory = running(tmp_path)
    writer = EvidenceWriter(directory)
    if stopped:
        writer.record_stop_cause({"kind": "user", "text": "cancelled by user", "scope": None})
    for index in range(100):
        # The output quotes a whole stop-cause line, which is escaped inside the row.
        writer.record_finished(RequestRecord(id=str(index), target="service", fixture_id="fixture",
            scenario="warm", check_ids=["serving"], started_at="2026-10-27T10:00:00Z", status="completed",
            output="\n" + USER, workload={"case_id": case_id}))
    writer.close()
    path = directory / "evidence.jsonl"
    assert path.read_text().count(f'"case_id":"{case_id}"') == 100
    if not header:
        rows = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(sorted(rows[1:], key=lambda row: b'"type":"record"' not in row)))
        assert path.read_bytes().startswith(b'{"type":"record",')
    decoded = []
    loads = json.loads

    def watch(raw, *args, **kwargs):
        value = loads(raw, *args, **kwargs)
        if isinstance(value, dict) and value.get("type") == "record":
            decoded.append(value)
        return value

    async with browser(tmp_path) as api:
        monkeypatch.setattr(json, "loads", watch)
        # The first listing probes the journal; later ones use what the server cached.
        listed = [(await api.get("/api/runs")).json()["runs"][0] for _ in range(3)]
        assert decoded == []
        assert (await api.get("/api/runs/cli")).status_code == 200
        # The detail view does decode rows, so the watch works; without a header it stops at the first.
        assert len(decoded) == (100 if header else 1)
    assert [row["stop_kind"] for row in listed] == ["user" if stopped and header else None] * 3
    assert journal_intact(directory) is header
