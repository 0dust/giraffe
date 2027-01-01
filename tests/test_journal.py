"""The journal's line types, its resumable reader, and the live view built on them."""

import ast
import errno
import inspect
import io
import json
import threading
from collections import OrderedDict
from typing import get_args

import pytest

from giraffe import evidence, journal, storage
from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.live_journal import LiveJournals
from giraffe.models import RequestRecord
from giraffe.web import _track_live_request
from tests import journal_lines as lines

DEFINED = {get_args(model.model_fields["type"].annotation)[0] for model in get_args(journal.JournalLine)}
CAUSE = {"kind": "user", "text": "cancelled by user", "scope": None}


def live_journals():
    return LiveJournals(lambda directory: {}, _track_live_request, (OrderedDict(), threading.Lock()))


def written_types():
    """The line types named where EvidenceWriter serializes, enqueues or snapshots a line."""
    types = set()
    for node in ast.walk(ast.parse(inspect.getsource(evidence))):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "type":
                    if isinstance(value, ast.Constant):
                        types.add(value.value)
                    else:
                        # The kind enqueued or snapshotted below.
                        assert ast.unparse(value) == "kind"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "_enqueue":
                types.add(ast.literal_eval(node.args[0].elts[0]))
            elif node.func.attr == "_record_snapshot":
                types.add(ast.literal_eval(node.args[0]))
    return types


def test_every_type_the_writer_names_is_defined():
    assert written_types() == DEFINED


def test_a_real_journal_reads_back_as_every_defined_type(tmp_path):
    writer = EvidenceWriter(tmp_path)
    writer.request_counts_start({"service": 1})
    writer.record_finished(RequestRecord(id="0", target="service", fixture_id="fixture", scenario="warm",
        check_ids=["serving"], started_at="2026-10-27T10:00:00Z", status="completed"))
    counts = {"sent": 1, "budget_counted": 1, "budget_counted_unsent": 0, "budget_exempt": 0,
              "saved_observations": 1, "budget_exempt_by_reason": {}}
    writer.request_counts_snapshot({**counts, "available": True, "complete": True, "targets": {"service": counts}})
    writer.progress({"event": "check_finished"})
    writer.dropped_count += 1
    writer.record_stop_cause(CAUSE)
    writer.close()
    writer.append_final_stop_cause(None)
    raw = (tmp_path / "evidence.jsonl").read_bytes().splitlines()
    with evidence.open_journal(tmp_path / "evidence.jsonl") as stream:
        read = [line for line, _ in journal.read_lines(stream)]
    assert {line.type for line in read} == DEFINED
    assert [line.type for line in read] == [json.loads(line)["type"] for line in raw]
    # The lookup finds stop-cause lines from the running writer and after it stops.
    stops = [text for text, line in zip(raw, read) if line.type == "stop_cause"]
    assert json.loads(stops[0])["stop_cause"] == CAUSE and json.loads(stops[-1])["stop_cause"] is None
    for stop in stops:
        text = raw[0] + b"\n" + stop + b"\n"
        found, _ = journal.last_stop_cause(io.BytesIO(text), 0, len(text))
        assert found.stop_cause == json.loads(stop)["stop_cause"]
    assert raw[0].startswith(journal.CURRENT_HEADER_PREFIXES)


@pytest.mark.parametrize("content", ['{}', '{"type":"future"}', '{"type":[]}', '{"type":null}', '[]', 'null', '"header"',
                                     '3', '', '{"type":"dropped"}', '{"type":"request_counts","available":true}',
                                     '{"type":"request_counts_start","preflight":"x"}', '{"type":"stop_cause"}'])
def test_unmatched_line_is_reported_as_invalid_with_its_offset(content):
    text = (lines.header() + content + "\n" + lines.stop_cause()).encode()
    read = list(journal.read_lines(io.BytesIO(text)))
    assert [getattr(line, "type", None) for line, _ in read] == ["header", None, "stop_cause"]
    assert read[1][1] == len(lines.header()) + len(content) + 1 and read[2][1] == len(text)


def test_reading_resumes_after_an_unfinished_line():
    complete = lines.header() + lines.record(0)
    text = complete + lines.stop_cause()
    read = list(journal.read_lines(io.BytesIO(text[:-1].encode())))
    assert read[-1][1] == len(complete)
    [(line, end)] = journal.read_lines(io.BytesIO(text.encode()), read[-1][1])
    assert line.stop_cause == CAUSE and end == len(text)


@pytest.mark.parametrize("shift", range(-2, 30))
@pytest.mark.parametrize("separators", [(",", ":"), (", ", ": ")])
def test_stop_cause_is_found_across_a_chunk_boundary(monkeypatch, shift, separators):
    stop = json.dumps({"type": "stop_cause", "stop_cause": CAUSE}, separators=separators)
    head = (lines.header() + stop + "\n").encode()
    tail = lines.record(0).encode()
    # The search reads back from the last newline, so one chunk starts ``shift`` bytes into the line.
    monkeypatch.setattr(journal, "STOP_SEARCH_CHUNK",
                        len(head + tail) - 1 - (len(lines.header()) - 1 + shift))
    line, end = journal.last_stop_cause(io.BytesIO(head + tail), 0, len(head + tail))
    assert line.stop_cause == CAUSE and end == len(head + tail)


def test_stop_cause_is_found_at_the_stored_offset():
    head, stop = (lines.header() + lines.record(0)).encode(), lines.stop_cause().encode()
    stream = io.BytesIO(head + stop)
    assert journal.last_stop_cause(stream, 0, len(head)) == (None, len(head))
    assert journal.last_stop_cause(stream, len(head), len(head + stop) - 1) == (None, len(head))
    line, end = journal.last_stop_cause(stream, len(head), len(head + stop))
    assert line.stop_cause == CAUSE and end == len(head + stop)
    assert journal.last_stop_cause(stream, end, end) == (None, end)


def test_live_view_follows_appends_and_resets_with_the_file(tmp_path, monkeypatch):
    path, live = tmp_path / "evidence.jsonl", live_journals()
    read_lines, offsets = journal.read_lines, []
    monkeypatch.setattr("giraffe.live_journal.read_lines",
                        lambda stream, offset: offsets.append(offset) or read_lines(stream, offset))
    complete = lines.header() + lines.record(0) + "invalid\n"
    path.write_text(complete + lines.record(1).removesuffix("\n"))
    first = live.state(tmp_path)
    assert list(first["requests"]) == [0]
    with path.open("a") as stream:
        stream.write("\n")
    second = live.state(tmp_path, first["seq"])
    # Only the completed line is read; the invalid one before it is not read again.
    assert offsets == [0, len(complete)]
    assert list(second["requests"]) == [1] and second["seq"] == first["seq"] + 1 and not second["reset"]
    assert live.state(tmp_path, second["seq"])["idle"]
    path.write_text(lines.header() + lines.record(5))  # truncated
    truncated = live.state(tmp_path, second["seq"])
    assert truncated["reset"] and list(truncated["requests"]) == [5]
    replacement = tmp_path / "replacement"
    replacement.write_text(path.read_text())
    replacement.replace(path)
    replaced = live.state(tmp_path, truncated["seq"])
    assert replaced["reset"] and list(replaced["requests"]) == [5]


def test_stop_lookup_keeps_the_last_valid_cause_across_appends(tmp_path):
    path, live = tmp_path / "evidence.jsonl", live_journals()
    assert live.stop_fields(tmp_path) == {}
    path.write_text(lines.header() + lines.record(0))
    assert live.stop_fields(tmp_path)["stop_kind"] is None
    for appended, kind in ((lines.stop_cause(), "user"), (lines.stop_cause(scope="other"), "user"),
                           (lines.stop_cause("future") + lines.record(1), "user"),
                           (lines.line("stop_cause", stop_cause=None), None),
                           (lines.stop_cause("duration", "late") + lines.stop_cause(scope="other"), "duration")):
        with path.open("a") as stream:
            stream.write(appended)
        assert live.stop_fields(tmp_path)["stop_kind"] == live.state(tmp_path)["stop_kind"] == kind


def test_read_error_stays_transient(tmp_path, monkeypatch):
    (tmp_path / "evidence.jsonl").write_text(lines.header() + lines.record(0))

    class Unreadable(io.BytesIO):
        def readline(self, *args):
            raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(evidence, "open_journal", lambda path: Unreadable())
        with pytest.raises(OSError, match="Input/output"):
            recover_evidence(tmp_path, {})
        with pytest.raises(storage.JournalUnreadableError):
            storage.journal_intact(tmp_path)
    assert storage.journal_intact(tmp_path) is True
    assert len(recover_evidence(tmp_path, {}).requests) == 1


def test_replay_checks_repeated_tool_schemas_once(tmp_path, monkeypatch):
    from giraffe import models, tool_schema

    tools = [{"type": "function", "function": {"name": f"tool_{index}", "parameters": {
        "type": "object", "properties": {f"value_{index}": {"type": "string"}}}}} for index in range(3)]
    evaluation = {"messages": [], "scorer": "tool", "tool_expectation": {
        "tools": tools, "expected_calls": [{"name": "tool_0", "arguments": {"value_0": "x"}}]}}
    rows = [lines.record(index, evaluation=evaluation) for index in range(20)]
    evaluation["tool_expectation"]["expected_calls"][0]["arguments"] = {"value_0": 1}  # breaks tool_0's schema
    (tmp_path / "evidence.jsonl").write_text(lines.header() + "".join(rows) + lines.record(20, evaluation=evaluation))
    checked, check = [], models.validated_json_schema
    monkeypatch.setattr(models, "validated_json_schema", lambda schema: checked.append(schema) or check(schema))
    tool_schema._json_validator.cache_clear()
    assert len(live_journals().state(tmp_path)["requests"]) == 21
    # Each row's arguments are still checked, so recovery rejects the last row.
    assert len(recover_evidence(tmp_path, {}).requests) == 20
    assert checked == [tool["function"]["parameters"] for tool in tools]


@pytest.mark.realtime(reason="two real threads read different journals")
@pytest.mark.parametrize("view", ["state", "stop_fields"])
def test_a_slow_read_does_not_delay_another_run(tmp_path, monkeypatch, view):
    live, reading, release = live_journals(), threading.Event(), threading.Event()
    for name in ("slow", "other"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "evidence.jsonl").write_text(lines.header() + lines.stop_cause())
    opener = evidence.open_journal

    def open_journal(path):
        if path.parent.name == "slow":
            reading.set()
            assert release.wait(10)
        return opener(path)

    monkeypatch.setattr("giraffe.live_journal.open_journal", open_journal)
    results = {}
    threads = {name: threading.Thread(target=lambda name=name: results.update({name: getattr(live, view)(tmp_path / name)}))
               for name in ("slow", "other")}
    try:
        threads["slow"].start()
        assert reading.wait(10)
        threads["other"].start()
        threads["other"].join(10)
        assert results["other"]["stop_kind"] == "user" and "slow" not in results
    finally:
        release.set()
        for thread in threads.values():
            if thread.ident is not None:
                thread.join(10)
    assert results["slow"]["stop_kind"] == "user"


def test_a_stop_cause_naming_many_targets_is_kept(tmp_path):
    text = "; ".join(f"target-{index:064}: endpoint stopped responding (1 failed attempts)" for index in range(700))
    writer = EvidenceWriter(tmp_path)
    writer.record_stop_cause(CAUSE)
    writer.close()
    writer.append_final_stop_cause({"kind": "endpoints_unresponsive", "text": text, "scope": None})
    live, stop = live_journals(), {"stop_kind": "endpoints_unresponsive", "abort_reason": text}
    assert len(text) > 64 * 1024
    assert live.stop_fields(tmp_path) == stop
    assert live.state(tmp_path).items() >= stop.items()
    assert recover_evidence(tmp_path, {}).observations["stop_cause"]["text"] == text


@pytest.mark.parametrize("saved,expected", [(None, 3), ("4", 3), (True, 3), (-1, 3), (2, 3), (5, 5)])
def test_recovery_ignores_an_invalid_saved_dropped_count(tmp_path, saved, expected):
    (tmp_path / "evidence.jsonl").write_text(lines.header() + lines.line("dropped", count=3) + lines.record(0))
    report = recover_evidence(tmp_path, {"evidence_dropped_count": saved})
    assert report.observations["evidence_dropped_count"] == expected
    assert [request.id for request in report.requests] == ["0"]


@pytest.mark.parametrize("invalid", [
    *({"type": "request_counts_start", "preflight": {"service": count}} for count in ("1_2", 1.0, True, -1, None)),
    *({"type": "dropped", "count": count} for count in ("1_2", 12.0, True, -1, None)),
    {"type": "request_counts", "available": True, "complete": True, "sent": "1_2", "targets": {}},
])
def test_recovery_skips_counts_that_are_not_whole_numbers(tmp_path, invalid):
    counts = {"sent": 3, "budget_counted": 1, "budget_counted_unsent": 0, "budget_exempt": 2,
              "saved_observations": 0, "budget_exempt_by_reason": {"preflight": 2}}
    valid = [lines.header(), lines.line("request_counts_start", preflight={"service": 4}), lines.line("dropped", count=2),
             lines.line("request_counts", **counts, available=True, complete=True, targets={"service": counts}),
             lines.record(0)]

    def recovered(content):
        (tmp_path / "evidence.jsonl").write_text("".join(content))
        return recover_evidence(tmp_path, {}).observations

    expected = recovered(valid)
    # The four preflight requests sent include the two the snapshot already counts.
    assert expected["request_counts"]["sent"] == 5 and expected["evidence_dropped_count"] == 2
    assert recovered([*valid, json.dumps(invalid) + "\n"]) == expected


@pytest.mark.parametrize("view", ["state", "stop_fields"])
def test_a_rejected_header_is_not_read_again_until_the_file_is_replaced(tmp_path, monkeypatch, view):
    path, live = tmp_path / "evidence.jsonl", live_journals()
    read = getattr(live, view)
    parsed, parse = [], journal._parse
    monkeypatch.setattr(journal, "_parse", lambda raw: parsed.append(raw) or parse(raw))
    older = lines.line("header", schema_version="7", manifest={})
    path.write_text(older.removesuffix("\n"))
    assert read(tmp_path)["stop_kind"] is None and parsed == []  # unfinished: tried again below
    with path.open("a") as stream:
        stream.write("\n")
    assert read(tmp_path)["stop_kind"] is None and parsed == [older.encode()]
    with path.open("a") as stream:
        stream.write(lines.stop_cause())
    assert read(tmp_path)["stop_kind"] is None and len(parsed) == 1
    replacement = tmp_path / "replacement"
    replacement.write_text(lines.header() + lines.stop_cause())
    replacement.replace(path)
    # A failed read is not remembered either.
    with monkeypatch.context() as patch:
        patch.setattr("giraffe.live_journal.open_journal", lambda path: (_ for _ in ()).throw(OSError(errno.EIO, "x")))
        assert read(tmp_path) == {}
    assert read(tmp_path)["stop_kind"] == "user"
