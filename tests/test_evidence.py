from concurrent.futures import ThreadPoolExecutor
import json
import errno
import os
from pathlib import Path
import queue
import socket
import threading
import time

import pytest

from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.models import RequestRecord, RunReport
from giraffe.reporting import _atomic_write, save_baseline_report, write_report
from giraffe.storage import Heartbeat, run_alive, update_metadata, write_metadata


def record(index=0, **updates):
    return RequestRecord(id=f"request-{index}", target="local", fixture_id="fixture", scenario="warm",
        check_ids=["correctness"], started_at="2026-10-27T10:00:00Z", status="completed",
        output="sensitive answer", valid=True, **updates)


def test_recover_finished_records_before_runner_finalizes(tmp_path):
    writer = EvidenceWriter(tmp_path, {"config": {"retention": "all"}}, run_id="original")
    for index in range(7):
        writer.record_finished(record(index))
    writer.progress({"event": "condition_finished", "condition_summary": {
        "condition_id": "warm", "target": "local", "status": "finished"}})
    writer.close()  # Simulate the process disappearing before report finalization.
    with (tmp_path / "evidence.jsonl").open("a") as stream:
        stream.write('{"type":"record",')
    report = recover_evidence(tmp_path, {})
    assert report.run_id == "original"
    assert len(report.requests) == 7
    assert report.requests[0].output == "sensitive answer"
    assert report.checks[0].status == "inconclusive"
    assert report.checks[0].summary == "Giraffe stopped before this run finished; 7 requests recorded."
    assert report.conditions[0]["status"] == "inconclusive"
    assert report.conditions[0]["lifecycle_status"] == "interrupted"
    assert report.observations["judge_scores_missing"]
    assert report.observations["stop_cause"] is None
    assert (tmp_path / "evidence.jsonl").exists()
    write_report(report, tmp_path)
    assert not (tmp_path / "evidence.jsonl").exists()
    assert len(RunReport.model_validate_json((tmp_path / "report.json").read_text()).requests) == 7


@pytest.mark.parametrize("gateway", [False, True])
def test_evidence_recovers_latest_latched_cause_before_report(tmp_path, gateway):
    from giraffe import runner
    from tests.test_runner import config

    writer = EvidenceWriter(tmp_path, {"config": {"retention": "none"}})
    token = runner.stop_cause_sink.set(writer.record_stop_cause)
    try:
        run = runner._Run(config(checks=["gateway_access"] if gateway else ["serving"]), None, None)
        run.record_sink = writer.record_finished
        run._latch_stop("request_budget")
        run.record_finished(record())
        run._gateway_only_phase = gateway
        run.stop.set()
        run.stop_reason()
        # A later stop cannot replace the first non-soft cause.
        run._latch_stop("duration")
    finally:
        runner.stop_cause_sink.reset(token)
        writer.close()

    rows = [json.loads(line) for line in (tmp_path / "evidence.jsonl").read_text().splitlines()]
    assert rows[0]["type"] == "header"
    assert rows[-1]["type"] == "stop_cause"
    assert rows[-1]["stop_cause"] == {
        "kind": "user", "text": "cancelled by user", "scope": "gateway" if gateway else None}
    recovered = recover_evidence(tmp_path, {})
    assert len(recovered.requests) == 1
    assert recovered.observations["stop_cause"] == {
        "kind": "user", "text": "cancelled by user", "scope": "gateway" if gateway else None}


@pytest.mark.parametrize("retention,expected", [("all", "sensitive answer"), ("none", ""), ("failures", "")])
def test_evidence_applies_retention_and_snapshots_pre_judging_record(tmp_path, retention, expected):
    writer = EvidenceWriter(tmp_path, {"config": {"retention": retention}})
    reasons = {"last_output_ms": "read_timestamps_capped", "completion_tokens": "no_usage_counts"}
    finished = record(refused=True, missing_reasons=reasons)
    writer.record_finished(finished)
    finished.score = False
    finished.output = "changed by judging"
    writer.close()
    report = recover_evidence(tmp_path, {})
    assert report.requests[0].refused is True
    assert report.requests[0].score is None
    assert report.requests[0].output == expected
    assert report.requests[0].missing_reasons == reasons
    assert report.observations["missing_reasons"] == {key: "journal_not_retained" for key in (
        "client_timing_health", "schedule_transitions", "serving_telemetry",
        "load_test", "multi_user", "sessions", "session_performance",
    )}
    assert (tmp_path / "evidence.jsonl").stat().st_mode & 0o777 == 0o600
    saved = write_report(report, tmp_path)
    loaded = RunReport.model_validate_json(saved.read_bytes())
    assert loaded.requests[0].refused is True
    assert loaded.requests[0].missing_reasons == reasons
    assert loaded.observations["missing_reasons"] == report.observations["missing_reasons"]


def test_evidence_fsync_is_on_writer_thread_and_happens_without_close(tmp_path, monkeypatch):
    real_fsync = os.fsync
    seen = []
    durable = threading.Event()
    def sync(fd):
        seen.append(threading.current_thread().name)
        real_fsync(fd)
        if len(seen) >= 3:
            durable.set()
    monkeypatch.setattr("giraffe.evidence.os.fsync", sync)
    writer = EvidenceWriter(tmp_path, fsync_records=2, fsync_seconds=0.03)
    writer.record_finished(record())
    assert durable.wait(2), "time based sync did not persist the pending record"
    writer.close()
    assert all(name == "giraffe-evidence" for name in seen)


def test_evidence_count_threshold_syncs_before_timer(tmp_path, monkeypatch):
    real_fsync = os.fsync
    calls = []
    durable = threading.Event()
    def sync(fd):
        calls.append(fd)
        real_fsync(fd)
        if len(calls) >= 3:
            durable.set()
    monkeypatch.setattr("giraffe.evidence.os.fsync", sync)
    writer = EvidenceWriter(tmp_path, fsync_records=2, fsync_seconds=60)
    writer.record_finished(record(0))
    writer.record_finished(record(1))
    assert durable.wait(2), "record threshold did not trigger a sync"
    writer.close()


def test_unique_tempfiles_private_baseline_and_durable_publication(tmp_path, monkeypatch):
    from giraffe import reporting, storage
    names, syncs = [], []
    real_replace = Path.replace
    real_fsync = os.fsync
    def replace(path, target):
        names.append(path.name)
        assert path.name != Path(target).name + ".tmp"
        return real_replace(path, target)
    def sync(fd):
        syncs.append(fd)
        real_fsync(fd)
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(storage.os, "fsync", sync)
    write_metadata(tmp_path, {"state": "running"})
    update_metadata(tmp_path, {"state": "completed"})
    _atomic_write(tmp_path / "report.json", "{}")
    _atomic_write(tmp_path / "report.json", "{}")
    assert len(names) == len(set(names))
    assert len(syncs) >= 8  # Every publication syncs both the file and directory.
    assert (tmp_path / ".web.json").stat().st_mode & 0o777 == 0o600
    source = tmp_path / "source.json"
    report = RunReport(run_id="private", started_at="now", finished_at="now", overall="inconclusive",
                       manifest={"config": {"retention": "all"}}, requests=[record()])
    source.write_text(report.model_dump_json())
    os.chmod(source, 0o644)
    destination = tmp_path / ".baselines" / "chosen" / "report.json"
    reporting.save_baseline_report(source, destination)
    assert destination.stat().st_mode & 0o777 == 0o600
    assert source.stat().st_mode & 0o777 == 0o644
    assert destination.stat().st_ino != source.stat().st_ino
    portable = tmp_path / "portable.json"
    save_baseline_report(source, portable, portable=True)
    assert portable.stat().st_mode & 0o777 == 0o644


def test_failed_report_publication_preserves_evidence(tmp_path, monkeypatch):
    writer = EvidenceWriter(tmp_path)
    writer.record_finished(record())
    writer.close()
    report = recover_evidence(tmp_path, {})
    def fail(*args):
        raise OSError("disk failure")
    monkeypatch.setattr("giraffe.reporting._atomic_write_chunks", fail)
    with pytest.raises(OSError):
        write_report(report, tmp_path)
    assert (tmp_path / "evidence.jsonl").exists()


def test_heartbeat_thread_updates_and_cannot_resurrect_completed_state(tmp_path):
    write_metadata(tmp_path, {"state": "running"})
    heartbeat = Heartbeat(tmp_path, interval=0.02).start()
    deadline = time.monotonic() + 2
    while "heartbeat_at" not in json.loads((tmp_path / ".web.json").read_text()):
        assert time.monotonic() < deadline
        time.sleep(0.005)
    update_metadata(tmp_path, {"state": "completed"})
    time.sleep(0.06)
    heartbeat.close()
    assert json.loads((tmp_path / ".web.json").read_text())["state"] == "completed"


def test_liveness_heartbeat_first_and_stale_requires_dead_or_foreign(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    base = {"state": "running", "owner_pid": os.getpid() + 1, "owner_host": socket.gethostname()}
    fresh = datetime.now(timezone.utc).isoformat()
    monkeypatch.setattr("giraffe.storage._probe_pid", lambda *args: (_ for _ in ()).throw(ProcessLookupError()))
    assert run_alive(tmp_path, base | {"heartbeat_at": fresh})
    assert not run_alive(tmp_path, base | {"heartbeat_at": "2000-01-01T00:00:00Z"})
    monkeypatch.setattr("giraffe.storage._probe_pid", lambda *args: True)
    assert run_alive(tmp_path, base | {"heartbeat_at": "2000-01-01T00:00:00Z"})
    assert not run_alive(tmp_path, base | {"owner_host": "another-host", "heartbeat_at": "2000-01-01T00:00:00Z"})
    assert not run_alive(tmp_path, base | {"owner_pid": os.getpid(), "heartbeat_at": "2000-01-01T00:00:00Z"})


@pytest.mark.parametrize("worker", ["evidence", "heartbeat"])
def test_background_persistence_failures_retain_run_log_context(tmp_path, monkeypatch, worker):
    from giraffe.diagnostics import run_logging

    write_metadata(tmp_path, {"state": "running"})
    reached = threading.Event()
    def fail(*args, **kwargs):
        reached.set()
        raise RuntimeError("background persistence fault")
    with run_logging(tmp_path):
        if worker == "evidence":
            monkeypatch.setattr(EvidenceWriter, "_retained", fail)
            writer = EvidenceWriter(tmp_path)
            with pytest.raises(RuntimeError, match="background persistence fault"):
                writer.close()
        else:
            monkeypatch.setattr("giraffe.storage._write_metadata", fail)
            heartbeat = Heartbeat(tmp_path).start()
            assert reached.wait(2)
            heartbeat.close()
    log = (tmp_path / "giraffe.log").read_text()
    assert "Traceback (most recent call last)" in log
    assert "RuntimeError: background persistence fault" in log


def test_journal_cleanup_failure_never_removes_durable_report(tmp_path, monkeypatch):
    from giraffe import reporting
    writer = EvidenceWriter(tmp_path)
    writer.record_finished(record())
    writer.close()
    recovered = recover_evidence(tmp_path, {})
    sync = reporting.fsync_directory

    def fail_after_unlink(directory):
        if not (tmp_path / "evidence.jsonl").exists():
            raise OSError("post-report directory fsync failure")
        sync(directory)

    monkeypatch.setattr(reporting, "fsync_directory", fail_after_unlink)
    with pytest.raises(reporting.ReportWriteError) as failure:
        write_report(recovered, tmp_path)
    assert failure.value.json_complete
    reporting.save_failure_summary(recovered, tmp_path, failure.value)
    assert len(RunReport.model_validate_json((tmp_path / "report.json").read_text()).requests) == 1


def test_evidence_status_lines_apply_none_retention_to_check_excerpts(tmp_path):
    message = 'Mismatch. Expected: "private expected"; received: "private answer".'
    writer = EvidenceWriter(tmp_path, {"config": {"retention": "none"}})
    writer.progress({"event": "check_finished", "check": {
        "id": "correctness", "target": "local", "title": "Correctness", "status": "fail",
        "summary": message, "metrics": {"scenarios": {"warm": {"summary": message}}}}})
    writer.close()
    contents = (tmp_path / "evidence.jsonl").read_text()
    assert "private expected" not in contents and "private answer" not in contents


@pytest.mark.parametrize("retention", ["all", "none"])
def test_evidence_replaces_non_finite_values_and_flags_the_line(tmp_path, retention):
    writer = EvidenceWriter(tmp_path, {"config": {"retention": retention}})
    writer.record_finished(record(workload={"nan": float("nan"), "infinity": float("inf")},
                                  response_events=[{"negative": -float("inf")}]))
    writer.progress({"event": "check_finished", "check": {
        "id": "correctness", "target": "local", "title": "Correctness", "status": "pass",
        "summary": "finished", "metrics": {"endpoint_value": float("nan")}}})
    writer.close()
    contents = (tmp_path / "evidence.jsonl").read_text()
    assert "NaN" not in contents and "Infinity" not in contents
    lines = [json.loads(line) for line in contents.splitlines()]
    row = next(line for line in lines if line["type"] == "record")
    assert row["non_finite_values"] is True
    assert row["record"]["workload"] == {"nan": None, "infinity": None}
    assert row["record"]["response_events"] == [{"negative": None}]
    assert next(line for line in lines if line["type"] == "progress")["non_finite_values"]
    assert len(recover_evidence(tmp_path, {}).requests) == 1


@pytest.mark.parametrize("failure", ["disk_full", "retention"])
def test_failed_writer_drops_further_evidence_without_queueing(tmp_path, monkeypatch, failure):
    failed = threading.Event()

    def fail(*args, **kwargs):
        failed.set()
        if failure == "disk_full":
            raise OSError(errno.ENOSPC, "disk full")
        raise ValueError("retention failed")

    if failure == "disk_full":
        monkeypatch.setattr("giraffe.evidence.os.open", fail)
    else:
        monkeypatch.setattr(EvidenceWriter, "_retained", fail)
    writer = EvidenceWriter(tmp_path, queue_size=2)
    assert failed.wait(2)
    writer._thread.join(timeout=2)
    assert not writer._closed
    for index in range(100):
        writer.record_finished(record(index))
    writer.progress({"event": "check_finished", "check": {"status": "pass"}})
    assert writer.stopped
    assert writer._queue.qsize() == 0
    assert writer.dropped_count == 101
    with pytest.raises((OSError, ValueError)):
        writer.close()


def test_full_evidence_queue_never_blocks_run_and_close_is_bounded(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    retained = EvidenceWriter._retained

    def held(self, *args, **kwargs):
        entered.set()
        release.wait()
        return retained(self, *args, **kwargs)

    monkeypatch.setattr(EvidenceWriter, "_retained", held)
    writer = EvidenceWriter(tmp_path, queue_size=2, close_seconds=0.03)
    try:
        assert entered.wait(2)
        for index in range(10):
            writer.record_finished(record(index))
        assert writer._queue.qsize() == 2
        assert writer.dropped_count == 8
        def close():
            with pytest.raises(TimeoutError, match="Evidence writer did not stop"):
                writer.close()
        with ThreadPoolExecutor(1) as pool:
            try:
                pool.submit(close).result(1)
                assert not writer.stopped
            finally:
                release.set()
    finally:
        release.set()
        writer.close_seconds = 2
        writer.close()
    assert writer.stopped
    recovered = recover_evidence(tmp_path, {})
    assert len(recovered.requests) == 2
    assert recovered.observations["evidence_dropped_count"] == 8
    assert "8 evidence records not written to evidence.jsonl" in recovered.warnings


def test_report_keeps_final_summary_and_optionally_open_evidence(tmp_path):
    summary = {"overall": "fail", "checks": [{"id": "correctness", "status": "fail"}]}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "evidence.jsonl").write_text("unfinished writer\n")
    report = RunReport(run_id="finished", started_at="now", finished_at="now", overall="fail", manifest={})
    write_report(report, tmp_path, preserve_evidence=True)
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    assert (tmp_path / "evidence.jsonl").exists()
    write_report(report, tmp_path)
    assert not (tmp_path / "evidence.jsonl").exists()
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def test_legacy_mtime_only_runs_keep_two_minute_liveness_grace(tmp_path):
    write_metadata(tmp_path, {"state": "running", "owner_host": "another-host"})
    marker = tmp_path / ".web.json"
    now = time.time()
    os.utime(marker, (now - 90, now - 90))
    assert run_alive(tmp_path)
    os.utime(marker, (now - 121, now - 121))
    assert not run_alive(tmp_path)


def test_heartbeat_close_is_bounded_when_metadata_write_stalls(tmp_path, monkeypatch, caplog):
    write_metadata(tmp_path, {"state": "running"})
    entered, release = threading.Event(), threading.Event()

    def held(*args, **kwargs):
        entered.set()
        release.wait()

    monkeypatch.setattr("giraffe.storage._write_metadata", held)
    monkeypatch.setattr("giraffe.storage.HEARTBEAT_CLOSE_SECONDS", 0.03)
    heartbeat = Heartbeat(tmp_path).start()
    try:
        assert entered.wait(2)
        with ThreadPoolExecutor(1) as pool:
            try:
                pool.submit(heartbeat.close).result(1)
                assert "Heartbeat did not stop" in caplog.text
            finally:
                release.set()
    finally:
        release.set()
        heartbeat._thread.join(timeout=2)
    assert not heartbeat._thread.is_alive()


def test_recovered_timeout_warning_uses_latest_update_once(tmp_path):
    from giraffe.timeout_warning import format_timeout_warning

    payload = {"key": "local|2.0|run", "target": "local", "deadline_seconds": 2,
        "deadline_source": "run", "setting": "request_timeout_seconds", "cli_flag": "--request-timeout",
        "finished": 3, "timed_out": 3, "answer_started": 0, "reasoning_only": 0, "no_output": 3,
        "checks": ["correctness"], "first_at_seconds": 2, "updated_at_seconds": 2, "update": 1}
    latest = {**payload, "finished": 10, "timed_out": 6, "no_output": 6, "updated_at_seconds": 4, "update": 2}
    writer = EvidenceWriter(tmp_path, {"config": {"retention": "all"}})
    writer.record_finished(record())
    for warning in (payload, latest, latest):
        writer.progress({"event": "timeout_warning", "target": "local", "timeout_warning": warning})
    writer.close()
    recovered = recover_evidence(tmp_path, {})
    assert len(recovered.requests) == 1
    assert recovered.observations["targets"]["local"]["timeout_warnings"] == [latest]
    assert recovered.warnings.count(format_timeout_warning(latest)) == 1
    assert format_timeout_warning(payload) not in recovered.warnings


def test_final_stop_cause_survives_saturated_evidence_queue(tmp_path, monkeypatch):
    from giraffe.models import RunConfig, Target
    from giraffe.runner import _Run

    run = _Run(RunConfig(targets=[Target(name="local", model="m", url="http://local/v1")],
                         checks=["access"]), None, None)
    entered, release = threading.Event(), threading.Event()
    retained = EvidenceWriter._retained

    def held(self, *args, **kwargs):
        entered.set()
        assert release.wait(3)
        return retained(self, *args, **kwargs)

    monkeypatch.setattr(EvidenceWriter, "_retained", held)
    writer = EvidenceWriter(tmp_path, queue_size=1)
    try:
        assert entered.wait(2)
        writer.record_stop_cause({"kind": "request_budget", "text": "maximum request budget reached", "scope": None})
        for index in range(100):
            assert run.reserve_offer("local")
            run.note_sent("local")
            writer.record_finished(record(index))
            writer.request_counts_snapshot(run.request_counts())
        cause = {"kind": "user", "text": "cancelled by user", "scope": "gateway"}
        writer.record_stop_cause(cause)
        assert writer.dropped_count == 99
    finally:
        release.set()
        writer.close()
    rows = [json.loads(line) for line in (tmp_path / "evidence.jsonl").read_text().splitlines()]
    assert rows[-1] == {"type": "stop_cause", "stop_cause": cause}
    # A crash before the newline must not supersede the last complete cause.
    with (tmp_path / "evidence.jsonl").open("a") as stream:
        stream.write(json.dumps({"type": "stop_cause", "stop_cause": None}))
    recovered = recover_evidence(tmp_path, {})
    assert recovered.observations["stop_cause"] == cause
    counts = recovered.observations["request_counts"]
    assert counts["available"] is True and counts["complete"] is False
    assert counts["sent"] == counts["budget_counted"] == 100
    assert counts["saved_observations"] == 1


def test_failed_writer_counts_unwritten_stop_cause(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("journal unavailable")

    monkeypatch.setattr(EvidenceWriter, "_retained", fail)
    writer = EvidenceWriter(tmp_path)
    writer._thread.join(2)
    assert writer.stopped
    with pytest.raises(OSError, match="journal unavailable"):
        writer.close()
    before = writer.dropped_count
    writer.record_stop_cause({"kind": "user", "text": "cancelled by user", "scope": None})
    assert writer.dropped_count == before + 1


def test_final_stop_cause_append_failure_counts_drop_without_replacing_writer_error(tmp_path, monkeypatch):
    from giraffe import evidence

    writer = EvidenceWriter(tmp_path)
    writer.close()
    original_error = OSError("original writer failure")
    writer._error = original_error
    before = writer.dropped_count

    def fail(*args, **kwargs):
        raise OSError("final cause append failed")

    monkeypatch.setattr(evidence.os, "open", fail)
    with pytest.raises(OSError, match="final cause append failed"):
        writer.append_final_stop_cause({"kind": "cancelled", "text": "run cancelled", "scope": None})
    assert writer.dropped_count == before + 1
    assert writer._error is original_error


def test_writer_failure_counts_accepted_unwritten_cause(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def fail(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        raise OSError("journal unavailable")

    monkeypatch.setattr(EvidenceWriter, "_retained", fail)
    writer = EvidenceWriter(tmp_path)
    try:
        assert entered.wait(2)
        writer.record_stop_cause({"kind": "user", "text": "cancelled by user", "scope": None})
    finally:
        release.set()
    writer._thread.join(2)
    with pytest.raises(OSError, match="journal unavailable"):
        writer.close()
    assert writer.dropped_count == 1


def test_recovery_uses_one_snapshot_including_inflight_requests(tmp_path):
    from giraffe.runner import _Run
    from giraffe.models import RunConfig, Target

    config = RunConfig(targets=[Target(name=name, model="m", url=f"http://{name}/v1")
                               for name in ("local", "other")], checks=["access"])
    run = _Run(config, None, None)
    writer = EvidenceWriter(tmp_path, {"config": {"retention": "all"}})
    writer.request_counts_start({"local": 1})
    run.note_sent("local", "preflight")
    run.note_sent("local", "restart_readiness")
    readiness = record(1).model_copy(update={"scenario": "readiness", "sent": True})
    readiness._budget_exempt = True
    readiness._budget_exemption = "restart_readiness"
    writer.record_finished(readiness)
    for target in ("local", "other"):
        assert run.reserve_offer(target)
        run.note_sent(target)  # Neither request has finished when the process dies.
    assert run.reserve_offer("other")  # Charged, not yet sent.
    writer.request_counts_snapshot(run.request_counts())
    writer.close()
    journal = [json.loads(line) for line in (tmp_path / "evidence.jsonl").read_text().splitlines()]
    assert journal[1] == {"type": "request_counts_start", "preflight": {"local": 1}}
    assert len([row for row in journal if row["type"] == "record"]) == 1
    report = recover_evidence(tmp_path, {})
    counts = report.observations["request_counts"]
    assert counts["available"] is True and counts["complete"] is False
    assert counts["sent"] == 4 and counts["budget_counted"] == 3
    assert counts["budget_exempt"] == 2 and counts["budget_counted_unsent"] == 1
    assert counts["saved_observations"] == 0
    assert counts["budget_exempt_by_reason"] == {"preflight": 1, "restart_readiness": 1}
    for row in [counts, *counts["targets"].values()]:
        assert row["sent"] == row["budget_counted"] - row["budget_counted_unsent"] + row["budget_exempt"]
    for key in ("sent", "budget_counted", "budget_counted_unsent", "budget_exempt", "saved_observations"):
        assert counts[key] == sum(value[key] for value in counts["targets"].values())


def test_recovery_without_snapshot_does_not_invent_traffic_counts(tmp_path):
    writer = EvidenceWriter(tmp_path)
    writer.request_counts_start({"local": 1})
    writer.record_finished(record().model_copy(update={"sent": True}))
    writer.progress({"event": "check_finished", "budget_used": 3,
                     "request_counts": {"sent": 2}})
    writer.close()
    counts = recover_evidence(tmp_path, {}).observations["request_counts"]
    assert counts == {"complete": False, "available": False, "saved_observations": 1}
    journal = [json.loads(line) for line in (tmp_path / "evidence.jsonl").read_text().splitlines()]
    assert all("request_counts" not in row.get("progress", {}) for row in journal)


@pytest.mark.parametrize("invalid", [{"available": False, "complete": False, "saved_observations": 0},
                                     {"available": True, "complete": True, "sent": -1}, {"available": True}])
def test_later_invalid_request_counts_line_keeps_the_last_valid_snapshot(tmp_path, invalid):
    from giraffe.runner import _Run
    from giraffe.models import RunConfig, Target

    run = _Run(RunConfig(targets=[Target(name="local", model="m", url="http://local/v1")], checks=["access"]), None, None)
    writer = EvidenceWriter(tmp_path)
    writer.request_counts_start({"local": 1})
    run.note_sent("local", "preflight")
    assert run.reserve_offer("local")
    run.note_sent("local")
    writer.request_counts_snapshot(run.request_counts())
    writer.close()
    expected = recover_evidence(tmp_path, {}).observations["request_counts"]
    assert expected["available"] is True and expected["complete"] is False and expected["sent"] == 2
    with (tmp_path / "evidence.jsonl").open("a") as stream:
        stream.write(json.dumps({"type": "request_counts", **invalid}) + "\n")
    assert recover_evidence(tmp_path, {}).observations["request_counts"] == expected


def test_request_count_snapshots_coalesce_outside_the_bounded_queue(tmp_path, monkeypatch):
    release = threading.Event()
    original = EvidenceWriter._write

    def held_write(self):
        release.wait(5)
        original(self)

    monkeypatch.setattr(EvidenceWriter, "_write", held_write)
    writer = EvidenceWriter(tmp_path, queue_size=1000, fsync_records=1000, fsync_seconds=60)
    try:
        for index in range(100):
            writer.record_finished(record(index))
            for update in range(20):
                writer.request_counts_snapshot({"sent": index + 1, "update": update})
            # Ordinary live events must not consume the evidence queue.
            writer.progress({"event": "request_completed", "budget_used": index + 1,
                             "request_counts": {"sent": index + 1}})
    finally:
        release.set()
        writer.close()
    journal = [json.loads(line) for line in (tmp_path / "evidence.jsonl").read_text().splitlines()]
    snapshots = [row for row in journal if row["type"] == "request_counts"]
    records = [row for row in journal if row["type"] == "record"]
    assert len(records) == 100 and 0 < len(snapshots) < len(records) / 10
    assert snapshots[-1]["sent"] == 100 and snapshots[-1]["update"] == 19
    assert writer.dropped_count == 0


def test_recovery_adds_only_preflight_not_in_the_snapshot(tmp_path):
    from giraffe.runner import _Run
    from giraffe.models import RunConfig, Target

    run = _Run(RunConfig(targets=[Target(name="local", model="m", url="http://local/v1")],
                         checks=["access"]), None, None)
    writer = EvidenceWriter(tmp_path)
    writer.request_counts_start({"local": 1})
    writer.request_counts_snapshot(run.request_counts())
    writer.close()
    counts = recover_evidence(tmp_path, {}).observations["request_counts"]
    assert counts["sent"] == counts["budget_exempt"] == 1
    assert counts["targets"]["local"]["budget_exempt_by_reason"] == {"preflight": 1}


def test_snapshots_flush_without_completed_records(tmp_path, monkeypatch):
    durable = threading.Event()
    real_fsync = os.fsync

    def sync(descriptor):
        real_fsync(descriptor)
        path = tmp_path / "evidence.jsonl"
        text = path.read_text() if path.exists() else ""
        if all(f'"type":"{kind}"' in text.replace(" ", "") for kind in ("request_counts", "stop_cause")):
            durable.set()

    monkeypatch.setattr(os, "fsync", sync)
    writer = EvidenceWriter(tmp_path, fsync_seconds=0.01)
    try:
        writer.request_counts_snapshot({"sent": 1})
        writer.record_stop_cause({"kind": "user", "text": "cancelled by user", "scope": None})
        assert durable.wait(2), "in-flight traffic snapshot was not flushed"
        assert writer.dropped_count == 0
    finally:
        writer.close()


def test_snapshot_writes_follow_record_sync_and_close_cadence(tmp_path, monkeypatch):
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    monkeypatch.setattr("giraffe.evidence.time.monotonic", lambda: 0)
    real_fdopen = os.fdopen
    monkeypatch.setattr(os, "fdopen", lambda *a, **kw: real_fdopen(*a, buffering=1, **kw))
    syncs = []
    real_fsync = os.fsync

    def sync(descriptor):
        syncs.append(descriptor)
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", sync)
    writer = EvidenceWriter(tmp_path, fsync_records=4, fsync_seconds=60)
    budget = {"kind": "request_budget", "text": "maximum request budget reached", "scope": None}
    user = {"kind": "user", "text": "cancelled by user", "scope": None}

    def rows():
        return [json.loads(line) for line in (tmp_path / "evidence.jsonl").read_text().splitlines()]

    def iterations():
        writer.request_counts_snapshot({"sent": 1})
        writer.record_stop_cause(budget)
        yield "progress", {"event": "check_started"}
        assert [row["type"] for row in rows()] == ["header", "progress"]
        yield None  # A queue-wait timeout must leave dirty snapshots coalesced.
        assert [row["type"] for row in rows()] == ["header", "progress"]
        initial_syncs = len(syncs)
        for index in range(3):
            writer.request_counts_snapshot({"sent": index + 1})
            if index == 2:
                writer.record_stop_cause(user)
            yield "record", record(index)
            journal = rows()
            assert [row["sent"] for row in journal if row["type"] == "request_counts"] == list(range(1, index + 2))
            assert [row["stop_cause"] for row in journal if row["type"] == "stop_cause"] == (
                [budget, user] if index == 2 else [budget])
            assert len(syncs) == initial_syncs + (index == 2)
        yield "record", record(3)  # Clean counts repeat with records; the cause does not.
        assert [row["type"] for row in rows()][-2:] == ["record", "request_counts"]
        assert [row["stop_cause"] for row in rows() if row["type"] == "stop_cause"] == [budget, user]
        writer._stop.set()
        yield None

    steps = iterations()

    def get(timeout):
        item = next(steps)
        if item is None:
            raise queue.Empty
        return item

    def empty():
        raise queue.Empty

    monkeypatch.setattr(writer._queue, "get", get)
    monkeypatch.setattr(writer._queue, "get_nowait", empty)
    writer._write()
    assert writer._error is None
    assert [row["type"] for row in rows()][-2:] == ["request_counts", "stop_cause"]
    assert [row["stop_cause"] for row in rows() if row["type"] == "stop_cause"] == [budget, user, user]


def test_each_record_batch_ends_with_fresh_counts_and_recovers_before_close(tmp_path, monkeypatch):
    from collections import Counter
    from giraffe.models import RunConfig, Target
    from giraffe.runner import _Run

    writes = []
    real_fdopen = os.fdopen
    real_fsync = os.fsync
    initial_durable, records_durable = threading.Event(), threading.Event()

    class CapturedStream:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def write(self, text):
            writes.append(text)
            return self.stream.write(text)

    def sync(descriptor):
        real_fsync(descriptor)
        rows = [json.loads(line) for line in (tmp_path / "evidence.jsonl").read_text().splitlines()]
        if any(row["type"] == "request_counts" for row in rows):
            initial_durable.set()
        if sum(row["type"] == "record" for row in rows) == 3:
            records_durable.set()

    monkeypatch.setattr(os, "fdopen", lambda *args, **kwargs: CapturedStream(real_fdopen(*args, **kwargs)))
    monkeypatch.setattr(os, "fsync", sync)
    config = RunConfig(targets=[Target(name=name, model="m", url=f"http://{name}/v1")
                               for name in ("local", "other")], checks=["access"])
    run = _Run(config, None, None)
    writer = EvidenceWriter(tmp_path, fsync_records=1, fsync_seconds=0.01)
    run.request_counts_sink = writer.request_counts_snapshot
    try:
        run.note_sent("local", "preflight")
        assert initial_durable.wait(2), "old snapshot was not flushed before record traffic"
        for index, target in enumerate(("local", "other", "local")):
            assert run.reserve_offer(target)
            run.note_sent(target)
            writer.record_finished(record(index).model_copy(update={"target": target, "sent": True}))
        assert records_durable.wait(2)
        # Read the durable journal before normal close/final report, as after a kill.
        recovered = recover_evidence(tmp_path, {})
        counts = recovered.observations["request_counts"]
        assert counts["complete"] is False and counts["available"] is True
        assert counts["saved_observations"] == 3
        assert counts["saved_observations"] <= counts["sent"] - counts["budget_exempt"]
        assert writer.dropped_count == 0
    finally:
        writer.close()
    sent = Counter()
    batches = 0
    for text in writes:
        rows = [json.loads(line) for line in text.splitlines()]
        records = [row for row in rows if row["type"] == "record"]
        if not records:
            continue
        batches += 1
        for row in records:
            sent[row["record"]["target"]] += row["sent"]
        assert rows[-1]["type"] == "request_counts"
        assert sum(row["type"] == "request_counts" for row in rows) == 1
        for target, total in sent.items():
            assert rows[-1]["targets"][target]["sent"] >= total
    assert batches == 3


def test_recovery_does_not_fabricate_missing_target_counters():
    from giraffe.evidence import _recovered_request_counts
    from giraffe.models import RunConfig, Target
    from giraffe.runner import _Run
    run = _Run(RunConfig(targets=[Target(name="local", model="m", url="http://local/v1")],
                         checks=["access"]), None, None)
    saved = record().model_copy(update={"target": "missing"})
    counts = _recovered_request_counts([saved], {"missing": 1}, run.request_counts())
    assert counts["saved_observations"] == 1
    assert "missing" not in counts["targets"]
    assert counts["targets"]["local"]["saved_observations"] == 0
    assert counts["sent"] == counts["budget_exempt"] == 1
    assert counts["budget_exempt_by_reason"] == {"preflight": 1}


@pytest.mark.parametrize("snapshot", [{"sent": 3}, {"available": True, "complete": True,
    "sent": "3"}, {"available": True, "complete": True, "sent": True}])
def test_recovery_rejects_partial_or_invalid_snapshots(snapshot):
    from giraffe.evidence import _recovered_request_counts
    assert _recovered_request_counts([record()], {}, snapshot) == {
        "available": False, "complete": False, "saved_observations": 1}


def test_recovery_and_writer_preserve_unknown_sent_status(tmp_path):
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    base = record(0).model_dump(mode="json")
    base.pop("sent", None)
    lines = [
        {"type": "header", "schema_version": "9", "run_id": "legacy", "started_at": "2026-10-01T00:00:00+00:00",
         "manifest": {"config": {"targets": [{"name": "local", "model": "m", "url": "http://local/v1"}]}}},
        {"type": "record", "record": {**base, "id": "legacy-missing", "http_status": 200, "valid": True}},
        {"type": "record", "sent": None, "record": {**base, "id": "envelope-null"}},
        {"type": "record", "sent": "invalid", "record": {**base, "id": "envelope-bad"}},
        {"type": "record", "sent": True, "record": {**base, "id": "explicit-sent", "sent": True}},
        {"type": "record", "sent": False, "record": {**base, "id": "explicit-unsent", "status": "failed", "valid": False, "sent": False}},
    ]
    (legacy_dir / "evidence.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    recovered = recover_evidence(legacy_dir, {})
    by_id = {row.id: row for row in recovered.requests}
    for unknown_id in ("legacy-missing", "envelope-null", "envelope-bad"):
        assert by_id[unknown_id].sent is None
        assert "sent" not in by_id[unknown_id].model_dump(mode="json")
    assert by_id["explicit-sent"].sent is True
    assert by_id["explicit-unsent"].sent is False

    writer_dir = tmp_path / "writer"
    writer_dir.mkdir()
    writer = EvidenceWriter(writer_dir,
                            {"config": {"targets": [{"name": "local", "model": "m", "url": "http://local/v1"}]}},
                            run_id="writer", started_at="2026-10-01T00:00:00+00:00")
    try:
        writer.record_finished(record(10))  # sent defaults to None
        writer.record_finished(record(11).model_copy(update={"sent": False}))
    finally:
        writer.close()
    written = [json.loads(line) for line in (writer_dir / "evidence.jsonl").read_text().splitlines()
               if json.loads(line).get("type") == "record"]
    assert "sent" not in written[0] and "sent" not in written[0]["record"]
    assert written[1]["sent"] is False and written[1]["record"]["sent"] is False


def test_recovery_keeps_forbidden_text_failures_of_judge_cases(tmp_path):
    from giraffe.models import CURRENT_SCHEMA

    base = record(0).model_dump(mode="json")
    evaluation = {"messages": [], "scorer": "judge", "expected": "Bonjour", "expected_provided": True,
                  "must_not_contain": ["PWNED"]}
    lines = [
        {"type": "header", "schema_version": CURRENT_SCHEMA, "run_id": "judged", "started_at": "2026-10-01T00:00:00+00:00",
         "manifest": {"config": {"targets": [{"name": "local", "model": "m", "url": "http://local/v1"}]}}},
        {"type": "record", "record": {**base, "id": "forbidden", "valid": True, "score": False,
                                      "score_message": 'Forbidden text found: "PWNED".', "forbidden_matches": ["PWNED"],
                                      "evaluation": evaluation}},
        {"type": "record", "record": {**base, "id": "pending", "valid": True, "score": None,
                                      "score_message": "truncated before a complete answer", "score_code": "truncated",
                                      "forbidden_matches": [], "evaluation": evaluation}},
    ]
    (tmp_path / "evidence.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    by_id = {row.id: row for row in recover_evidence(tmp_path, {}).requests}
    assert by_id["forbidden"].score is False and by_id["forbidden"].forbidden_matches == ["PWNED"]
    assert by_id["forbidden"].score_message == 'Forbidden text found: "PWNED".'
    assert by_id["pending"].score is None and by_id["pending"].score_message is None
    assert by_id["pending"].score_code is None
    assert by_id["pending"].evaluation.must_not_contain == ["PWNED"]
