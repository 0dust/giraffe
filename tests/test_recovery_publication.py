"""A recovered report may consume only the journal revision it was built from."""

import json
import multiprocessing
import threading
from unittest.mock import patch

import pytest

from giraffe import evidence, reporting, storage
from giraffe.models import RequestRecord
from giraffe.reporting import write_report
from tests.test_web_metadata_reconcile import journal, meta_of


def _rebuild(directory):
    meta = meta_of(directory)
    selection = storage.select_recovery(directory, meta)
    assert selection is not None
    return evidence.recover_evidence(directory, meta), selection


def _late_record():
    return RequestRecord(id="late", target="local", fixture_id="tiny", scenario="warm",
                         check_ids=["correctness"], started_at="now", status="completed")


def _append_late(directory):
    writer = evidence.EvidenceWriter(directory)
    writer.record_finished(_late_record())
    writer.close()


def test_append_during_publication_is_rebuilt_on_retry(tmp_path):
    journal(tmp_path, {"state": "interrupted"})
    recovered, selection = _rebuild(tmp_path)

    def append_then_write(*args, **kwargs):
        _append_late(tmp_path)
        return write_report(*args, **kwargs)

    assert not storage.publish_recovered_report(tmp_path, recovered, selection=selection, writer=append_then_write)
    assert not (tmp_path / "report.json").exists()
    recovered, selection = _rebuild(tmp_path)
    assert "late" in [request.id for request in recovered.requests]
    assert storage.publish_recovered_report(tmp_path, recovered, selection=selection)
    assert "late" in [request["id"] for request in json.loads((tmp_path / "report.json").read_text())["requests"]]
    assert not (tmp_path / "evidence.jsonl").exists()


def _live_writer(directory, connection):
    # Hand control back only after the real writer has opened and synced its journal.
    with patch.object(evidence, "fsync_directory", side_effect=lambda _: connection.send("open")):
        writer = evidence.EvidenceWriter(directory)
        try:
            if connection.recv() == "append":
                writer.record_finished(_late_record())
        finally:
            writer.close()


@pytest.mark.realtime(reason="the independent evidence process synchronizes with recovery over a pipe")
def test_recovery_defers_while_another_process_can_still_append(tmp_path):
    journal(tmp_path, {"state": "interrupted"})
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_live_writer, args=(tmp_path, child))
    process.start()
    child.close()
    try:
        assert parent.poll(10) and parent.recv() == "open"
        recovered, selection = _rebuild(tmp_path)
        published = storage.publish_recovered_report(tmp_path, recovered, selection=selection)
        parent.send("append")
        process.join(10)
        assert process.exitcode == 0
        assert not published and not (tmp_path / "report.json").exists()
        recovered, selection = _rebuild(tmp_path)
        assert "late" in [request.id for request in recovered.requests]
        assert storage.publish_recovered_report(tmp_path, recovered, selection=selection)
    finally:
        if process.is_alive():
            process.terminate()
        process.join(10)
        parent.close()


def test_uncoordinated_append_after_report_rename_preserves_journal(tmp_path, monkeypatch):
    journal(tmp_path, {"state": "interrupted"})
    recovered, selection = _rebuild(tmp_path)
    replace = reporting.replace_run_file

    def append_after_rename(source, target):
        result = replace(source, target)
        if target == tmp_path / "report.json":
            with (tmp_path / "evidence.jsonl").open("a") as stream:
                stream.write(json.dumps({"type": "record", "record": _late_record().model_dump(mode="json")}) + "\n")
        return result

    monkeypatch.setattr(reporting, "replace_run_file", append_after_rename)
    assert storage.publish_recovered_report(tmp_path, recovered, selection=selection)
    retained = evidence.recover_evidence(tmp_path, meta_of(tmp_path))
    assert retained and "late" in [request.id for request in retained.requests]


@pytest.mark.parametrize("modern_writer_appended", [False, True])
def test_legacy_open_descriptor_survives_recovery(tmp_path, modern_writer_appended):
    journal(tmp_path, {"state": "interrupted"})
    path = tmp_path / "evidence.jsonl"
    # An existing header from before the locking protocol. Even a leftover lock
    # file or another writer appending a new header cannot certify this journal.
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0].pop("journal_lock", None)
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    with path.open("a") as old_writer:
        if modern_writer_appended:
            _append_late(tmp_path)
        recovered, selection = _rebuild(tmp_path)
        assert storage.publish_recovered_report(tmp_path, recovered, selection=selection)
        row = {"type": "record", "record": _late_record().model_copy(update={"id": "old-writer"}).model_dump()}
        old_writer.write(json.dumps(row) + "\n")
    retained = evidence.recover_evidence(tmp_path, {})
    assert retained and "old-writer" in [request.id for request in retained.requests]


def test_unversioned_recovery_preserves_the_source(tmp_path):
    journal(tmp_path, {"state": "interrupted"})
    recovered, _ = _rebuild(tmp_path)
    _append_late(tmp_path)
    assert storage.publish_recovered_report(tmp_path, recovered)
    assert "late" in [request.id for request in evidence.recover_evidence(tmp_path, {}).requests]


@pytest.mark.realtime(reason="the test starts a real evidence thread while recovery holds the journal lock")
def test_writer_starting_during_commit_opens_a_new_journal(tmp_path, monkeypatch):
    journal(tmp_path, {"state": "interrupted"})
    recovered, selection = _rebuild(tmp_path)
    replace = reporting.replace_run_file
    attempt = threading.Event()
    writer = None

    def start_after_rename(source, target):
        nonlocal writer
        result = replace(source, target)
        if target == tmp_path / "report.json":
            lock = evidence.evidence_lock

            def signal_before_lock(directory, *, appending):
                attempt.set()
                return lock(directory, appending=appending)

            monkeypatch.setattr(evidence, "evidence_lock", signal_before_lock)
            writer = evidence.EvidenceWriter(tmp_path)
            writer.record_finished(_late_record())
            assert attempt.wait(5)
        return result

    monkeypatch.setattr(reporting, "replace_run_file", start_after_rename)
    try:
        assert storage.publish_recovered_report(tmp_path, recovered, selection=selection)
    finally:
        if writer is not None:
            writer.close()
    assert [record.id for record in evidence.recover_evidence(tmp_path, {}).requests] == ["late"]
