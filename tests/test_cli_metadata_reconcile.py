"""CLI metadata reconciliation after interrupted writes (issue #223, sequences S1-S3).

Every fault leaves report.json and .web.json disagreeing at some durable step; the
first exit code is fixed by the table below, and a fault-free retry of the same
command must exit 0 with .web.json equal to what the files on disk imply.
Strict run-state transitions are on for the whole suite (tests/conftest.py).
"""
import errno
import json
import logging
import os
import shutil
import socket
from pathlib import Path

import pytest

from giraffe import reporting, states, storage
from giraffe.cli import main
from giraffe.evidence import EvidenceWriter
from giraffe.models import RunConfig, RunReport
from tests.test_web import config, report

pytestmark = pytest.mark.usefixtures("local_tokenizer")

DEAD_PID = 999_999
STALE = "2000-01-01T00:00:00Z"
RUN = ["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness", "--skip-preflight"]


@pytest.fixture(autouse=True)
def no_undeclared(caplog):
    """Every CLI sequence here must only make declared run-state transitions."""
    caplog.set_level(logging.WARNING)
    yield
    assert "Undeclared" not in caplog.text


def meta_of(directory: Path) -> dict:
    return json.loads((directory / ".web.json").read_text())


def write_journal(directory: Path, meta: dict | None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if meta is not None:
        storage.write_metadata(directory, {"id": directory.name, "config": config(), **meta})
    writer = EvidenceWriter(directory, manifest={"config": config()})
    writer.record_finished(report(RunConfig.model_validate(config())).requests[0])
    writer.close()


def assert_names_report(directory: Path) -> None:
    """The run ID, finish time and identity all describe the report.json on disk."""
    meta, saved = meta_of(directory), json.loads((directory / "report.json").read_text())
    assert {key: meta.get(key) for key in ("run_id", "finished_at", "report_identity")} == {
        "run_id": saved["run_id"], "finished_at": saved["finished_at"],
        "report_identity": storage.report_identity(directory / "report.json")}


def assert_consistent(directory: Path) -> None:
    meta = meta_of(directory)
    _, changes, remove = storage.derived_run_metadata(directory)
    assert not changes and not remove, (meta, changes, remove)
    assert not set(states.RUN_RECOVERY_KEYS) & meta.keys(), meta
    assert "error_id" not in meta or meta.get("error"), meta
    if (directory / "report.json").is_file():
        error = meta.get("error") or ""
        assert meta.get("error_kind") not in states.ERROR_KINDS_RESOLVED_BY_REPORT, meta
        assert "Recovery failed" not in error and error != states.ERROR_WRITER_STOPPED, meta
        assert not ("HTML report could not be saved" in error and (directory / "report.html").is_file()), meta
    assert meta["state"] not in states.RUN_OWNED_STATES, meta


@pytest.mark.parametrize("state,expected_exit", [(None, 0), (states.RUN_COMPLETED, 0), (states.RUN_INTERRUPTED, 4)])
def test_report_on_read_only_run_with_superseded_summary(tmp_path, monkeypatch, state, expected_exit):
    directory = tmp_path / "run"
    directory.mkdir()
    saved = report(RunConfig.model_validate(config()))
    (directory / "report.json").write_text(saved.model_dump_json())
    summary = directory / "summary.json"
    summary.write_text('{"error": "superseded"}')
    metadata_path = directory / ".web.json"
    if state:
        metadata_path.write_text(json.dumps({"id": directory.name, "state": state, "run_id": saved.run_id,
                                             "finished_at": saved.finished_at}))

    def read_only(path):
        raise OSError(errno.EROFS, "Read-only file system", str(path))

    monkeypatch.setattr(storage, "_open_lock_file", read_only)
    assert main(["report", str(directory)]) == expected_exit
    assert summary.is_file()
    if state is None:
        assert not metadata_path.exists()
    else:
        assert meta_of(directory)["state"] == state


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("repair", [{}, {"state": states.RUN_INTERRUPTED},
                                    {"run_id": "stale"}, {"abort_reason": "stale"},
                                    {"finished_at": "stale"}, {"finished_at": None}],
                         ids=["identity-only", "lifecycle", "run-id", "stop-field", "finish-time", "no-finish-time"])
def test_report_on_copied_run_refreshes_identity_when_writable(tmp_path, monkeypatch, read_only, repair):
    finished_run(monkeypatch)
    original = tmp_path / "original" / "run"
    assert main([*RUN, "--no-html", "--output", str(original)]) == 0
    directory = tmp_path / "copy" / "run"
    shutil.copytree(original, directory)
    metadata_path = directory / ".web.json"
    metadata_path.write_text(json.dumps(meta_of(directory) | repair))
    before = metadata_path.read_bytes()
    current_identity = storage.report_identity(directory / "report.json")
    assert meta_of(directory)["report_identity"] != current_identity
    files = [path for path in directory.iterdir() if path.is_file()]
    if read_only:
        for path in files:
            path.chmod(0o444)
        directory.chmod(0o555)
    try:
        # A finish time that differs is refreshed with the identity, so it can wait too.
        required = repair and repair != {"finished_at": "stale"}
        assert main(["report", str(directory)]) == (4 if read_only and required else 0)
        if read_only:
            assert metadata_path.read_bytes() == before
        else:
            assert meta_of(directory)["report_identity"] == current_identity
            assert_names_report(directory)
            assert_consistent(directory)
    finally:
        directory.chmod(0o755)
        for path in files:
            path.chmod(0o644)


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("stamped", [False, True])
def test_report_leaves_a_settled_row_unchanged(tmp_path, monkeypatch, read_only, stamped):
    """A finish time that differs, or no recorded identity, is no reason to write a settled row."""
    finished_run(monkeypatch)
    directory = tmp_path / "run"
    assert main([*RUN, "--no-html", "--output", str(directory)]) == 0
    metadata_path = directory / ".web.json"
    settled = {**meta_of(directory), "finished_at": STALE}
    if not stamped:
        del settled["report_identity"]
    metadata_path.write_text(json.dumps(settled))
    before = metadata_path.read_bytes()
    if read_only:
        directory.chmod(0o555)
    try:
        assert main(["report", str(directory)]) == 0
        assert metadata_path.read_bytes() == before
    finally:
        directory.chmod(0o755)


def test_report_cleans_summary_symlink_without_reading_target(tmp_path, monkeypatch):
    finished_run(monkeypatch)
    directory = tmp_path / "run"
    assert main([*RUN, "--no-html", "--output", str(directory)]) == 0
    protected = tmp_path / "protected"
    protected.mkdir()
    target = protected / "summary.json"
    target.write_text('{"error": "superseded"}')
    summary = directory / "summary.json"
    summary.symlink_to(target)
    before = (directory / ".web.json").read_bytes()
    protected.chmod(0)
    try:
        assert main(["report", str(directory)]) == 0
        assert not summary.is_symlink()
        assert (directory / ".web.json").read_bytes() == before
    finally:
        protected.chmod(0o755)
    assert target.read_text() == '{"error": "superseded"}'


def fail_metadata(monkeypatch, fired):
    original = storage._write_metadata

    def failing(directory, values):
        # latency_summary writes before report.json are best effort; fail the first one after.
        if not fired and (Path(directory) / "report.json").exists():
            fired.append(1)
            raise OSError(errno.ENOSPC, "No space left on device")
        original(directory, values)
    monkeypatch.setattr(storage, "_write_metadata", failing)


def fail_fsync_after_report(monkeypatch, fired):
    original = reporting.fsync_directory

    def failing(directory):
        if (Path(directory) / "report.json").exists() and not fired:
            fired.append(1)
            raise OSError(errno.EIO, "I/O error")
        original(directory)
    monkeypatch.setattr(reporting, "fsync_directory", failing)


def interrupt_after_write_report(monkeypatch, fired):
    original = reporting.write_report

    def interrupting(*args, **kwargs):
        result = original(*args, **kwargs)
        if not fired:
            fired.append(1)
            raise KeyboardInterrupt
        return result
    monkeypatch.setattr(reporting, "write_report", interrupting)


FAULTS = {"metadata_enospc": fail_metadata, "fsync_after_report": fail_fsync_after_report,
          "interrupt_after_write_report": interrupt_after_write_report}

GIVEN_UP = {"state": "error", "recovery_attempts": 5, "recovery_retry_at": 1.0, "error_id": "deadbeef",
            "error_kind": states.ERROR_KIND_RECOVERY_FAILED,
            "error": "Recovery failed: disk full (attempt 5/5). [error deadbeef]"}
STARTS = {
    "dead_running": {"state": "running", "heartbeat_at": STALE, "owner_pid": DEAD_PID,
                     "owner_host": socket.gethostname()},
    "interrupted_attempt_2": {"state": "interrupted", "heartbeat_at": STALE, "recovery_attempts": 2,
                              "run_id": "old", "finished_at": STALE,
                              "recovery_retry_at": 1.0, "error_id": "bbbb2222",
                              "error_kind": states.ERROR_KIND_RECOVERY_FAILED,
                              "error": "Recovery failed: disk full (attempt 2/5). [error bbbb2222]"},
    "given_up": {"heartbeat_at": STALE, **GIVEN_UP},
    # Scale-down keeps its journal; report.json lost. completed -> interrupted is undeclared.
    "completed_journal_only": {"state": "completed", "run_id": "old", "finished_at": STALE},
    "no_metadata": None,
}


# S2: giraffe report <dir> --html from each starting state, with each fault.
@pytest.mark.parametrize("fault", [None, *FAULTS])
@pytest.mark.parametrize("start", list(STARTS))
def test_report_recovery_converges(tmp_path, monkeypatch, start, fault):
    directory = tmp_path / "run"
    write_journal(directory, STARTS[start])
    has_meta = STARTS[start] is not None
    fired = []
    if fault:
        with monkeypatch.context() as patch:
            FAULTS[fault](patch, fired)
            first = main(["report", str(directory), "--html"])
        expected = {"metadata_enospc": 4, "fsync_after_report": 4, "interrupt_after_write_report": 130}[fault]
        if fault == "metadata_enospc" and not fired:
            expected = 0  # No metadata to write, so nothing to fail.
        assert first == expected
        published = (directory / "report.json").read_bytes()
    else:
        published = None
    assert main(["report", str(directory), "--html"]) == 0
    assert (directory / "report.html").is_file()
    if published is not None:
        assert (directory / "report.json").read_bytes() == published  # Reconcile never rewrites it.
    if not has_meta:
        # Never adopted: write_report's best-effort latency_summary may add a marker, but
        # reconcile gives it no state. (.baselines: tests/test_baselines_untouched.py.)
        saved = meta_of(directory) if (directory / ".web.json").exists() else {}
        assert saved.get("state") == (STARTS[start] or {}).get("state"), saved
        assert not set(states.RUN_ERROR_KEYS) & saved.keys(), saved
    else:
        assert_consistent(directory)
        # Once the recovery's own write failed, a completed row that never named a report looks settled.
        if start != "completed_journal_only" or fault is None:
            assert_names_report(directory)
        expected_state = states.RUN_COMPLETED if start == "completed_journal_only" else states.RUN_INTERRUPTED
        assert meta_of(directory)["state"] == expected_state
        assert not meta_of(directory).get("error"), meta_of(directory)
        # A further retry is a no-op.
        before = (directory / ".web.json").read_bytes()
        assert main(["report", str(directory)]) == 0
        assert (directory / ".web.json").read_bytes() == before


# R-c: a terminal row is not "still running" just because its owner PID is alive.
@pytest.mark.parametrize("state, code", [("error", 0), ("interrupted", 0), ("running", 4)])
def test_report_live_owner_pid_only_blocks_active_rows(tmp_path, capsys, state, code):
    directory = tmp_path / "run"
    extra = {"heartbeat_at": STALE} if state == "running" else {"error": "Run could not finish (RuntimeError).",
                                                                 "error_kind": states.ERROR_KIND_RUN_FAILED}
    write_journal(directory, {"state": state, "owner_pid": os.getppid(), "owner_host": socket.gethostname(), **extra})
    assert main(["report", str(directory)]) == code
    if code:
        assert "Run may still be running" in capsys.readouterr().err
        assert meta_of(directory)["state"] == "running"
    else:
        assert (directory / "report.json").is_file()
        assert meta_of(directory)["state"] == states.RUN_INTERRUPTED


def finished_run(monkeypatch, *, interrupted=False):
    async def run(configuration, **kwargs):
        return RunReport(run_id="finished-run", started_at="now", finished_at="now", overall="pass",
                         observations={"interrupted": True} if interrupted else {},
                         manifest={"config": configuration.model_dump(mode="json")})
    monkeypatch.setattr("giraffe.cli._run", run)


def make_dead(directory: Path) -> None:
    """The CLI process is gone: stale heartbeat, dead owner."""
    meta = meta_of(directory)
    if meta["state"] in states.RUN_OWNED_STATES:
        storage._write_metadata(directory, {**meta, "heartbeat_at": STALE, "owner_pid": DEAD_PID})


# S1: giraffe run (report.html by default, or --no-html); interruption or ENOSPC after report.json is published.
@pytest.mark.parametrize("html", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
def test_run_interrupt_after_publish_keeps_derived_state(tmp_path, monkeypatch, html, interrupted):
    finished_run(monkeypatch, interrupted=interrupted)
    directory = tmp_path / "run"
    with monkeypatch.context() as patch:
        interrupt_after_write_report(patch, [])
        assert main([*RUN, *([] if html else ["--no-html"]), "--output", str(directory)]) == 130
    meta = meta_of(directory)
    assert meta["state"] == (states.RUN_INTERRUPTED if interrupted else states.RUN_COMPLETED), meta
    assert meta["run_id"] == "finished-run" and meta["abort_reason"] is None, meta
    assert_names_report(directory)
    assert_consistent(directory)


def test_run_interrupt_before_publish_names_no_report(tmp_path, monkeypatch):
    finished_run(monkeypatch)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(reporting, "write_report", interrupted)
    directory = tmp_path / "run"
    assert main([*RUN, "--output", str(directory)]) == 130
    meta = meta_of(directory)
    assert meta["state"] == states.RUN_INTERRUPTED and meta["finished_at"], meta
    assert not {"run_id", "report_identity", "resources"} & meta.keys(), meta


@pytest.mark.parametrize("html", [False, True])
def test_run_completed_metadata_enospc_then_report_repairs(tmp_path, monkeypatch, capsys, html):
    finished_run(monkeypatch)
    directory = tmp_path / "run"
    original = storage._write_metadata

    def failing(target, values):
        if values.get("state") == "completed":
            raise OSError(errno.ENOSPC, "No space left on device")
        original(target, values)
    with monkeypatch.context() as patch:
        patch.setattr(storage, "_write_metadata", failing)
        assert main([*RUN, *([] if html else ["--no-html"]), "--output", str(directory)]) == 0
    assert "run metadata could not be saved" in capsys.readouterr().err
    assert meta_of(directory)["state"] == "running"
    make_dead(directory)
    published = (directory / "report.json").read_bytes()
    assert main(["report", str(directory)]) == 0
    assert meta_of(directory)["state"] == states.RUN_COMPLETED
    assert (directory / "report.json").read_bytes() == published
    assert_names_report(directory)
    assert_consistent(directory)


# S1 + S3: the HTML write fails during the run, then giraffe report --html regenerates it.
@pytest.mark.parametrize("failed_file, kind", [("report.html", states.ERROR_KIND_HTML_EXPORT)])
def test_html_warning_cleared_by_regenerated_html(tmp_path, monkeypatch, failed_file, kind):
    finished_run(monkeypatch)
    directory = tmp_path / "run"
    original = Path.replace

    def failing(path, target):
        # report.html is published by renaming its rendered temporary file into place.
        if Path(target).name == failed_file:
            raise OSError(errno.ENOSPC, "No space left on device")
        return original(path, target)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", failing)
        assert main([*RUN, "--output", str(directory)]) == 0
    meta = meta_of(directory)
    assert meta["state"] == states.RUN_COMPLETED and meta["error_kind"] == kind
    assert "HTML report could not be saved" in meta["error"]
    # Without --html the warning is still true and stays.
    assert main(["report", str(directory)]) == 0
    assert meta_of(directory)["error_kind"] == kind
    assert main(["report", str(directory), "--html"]) == 0
    meta = meta_of(directory)
    assert "error" not in meta and "error_kind" not in meta, meta
    assert_consistent(directory)


def test_report_unsaved_error_is_tagged(tmp_path, monkeypatch):
    finished_run(monkeypatch)
    directory = tmp_path / "run"
    original = reporting._atomic_write_chunks

    def failing(path, chunks):
        if Path(path).name == "report.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        original(path, chunks)
    with monkeypatch.context() as patch:
        patch.setattr(reporting, "_atomic_write_chunks", failing)
        assert main([*RUN, "--output", str(directory)]) == 4
    meta = meta_of(directory)
    assert meta["state"] == states.RUN_ERROR and meta["error_kind"] == states.ERROR_KIND_REPORT_UNSAVED


def test_run_failure_error_is_tagged(tmp_path, monkeypatch):
    async def run(configuration, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr("giraffe.cli._run", run)
    directory = tmp_path / "run"
    with pytest.raises(RuntimeError):
        main([*RUN, "--output", str(directory)])
    meta = meta_of(directory)
    assert meta["state"] == states.RUN_ERROR and meta["error_kind"] == states.ERROR_KIND_RUN_FAILED


@pytest.mark.parametrize("journal", [True, False])
def test_report_on_baseline_without_metadata_creates_none(tmp_path, journal):
    directory = tmp_path / ".baselines" / "saved-run"
    if journal:
        write_journal(directory, None)
        # A baseline journal is never recovered into the baseline (#239 re-review).
        assert main(["report", str(directory), "--html"]) != 0
        assert not (directory / "report.json").exists()
    else:
        directory.mkdir(parents=True)
        reporting.write_report(report(RunConfig.model_validate(config())), directory)
        assert main(["report", str(directory), "--html"]) == 0
        assert (directory / "report.json").is_file()
    assert not (directory / ".web.json").exists()
    assert not (directory / ".web.json.lock").exists()


# R-e: report.json fails (summary saved), then save_state(error) fails too; the row must
# not stay running. With the journal intact, giraffe report rebuilds the report (F14).
def test_summary_run_with_unsaved_error_state_converges(tmp_path, monkeypatch, capsys):
    async def run(configuration, **kwargs):
        value = report(configuration)
        writer = EvidenceWriter(directory, manifest={"config": configuration.model_dump(mode="json")})
        writer.record_finished(value.requests[0])
        writer.close()
        return value
    monkeypatch.setattr("giraffe.cli._run", run)
    directory = tmp_path / "run"
    chunks, metadata = reporting._atomic_write_chunks, storage._write_metadata

    def no_report(path, parts):
        if path.name == "report.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        chunks(path, parts)

    def no_error_state(target, values):
        if values.get("state") == states.RUN_ERROR:
            raise OSError(errno.ENOSPC, "No space left on device")
        metadata(target, values)
    with monkeypatch.context() as patch:
        patch.setattr(reporting, "_atomic_write_chunks", no_report)
        patch.setattr(storage, "_write_metadata", no_error_state)
        assert main([*RUN, "--output", str(directory)]) == states.EXIT_CODE_USAGE
    assert "kept for recovery" in json.loads((directory / "summary.json").read_text())["error"]
    assert meta_of(directory)["state"] == states.RUN_RUNNING  # R-e: stranded
    make_dead(directory)
    assert main(["report", str(directory), "--html"]) == 0
    meta = meta_of(directory)
    assert meta["state"] == states.RUN_INTERRUPTED and "error" not in meta, meta
    assert (directory / "report.json").is_file() and not (directory / "summary.json").exists()
    assert_consistent(directory)


def test_summary_run_without_journal_converges_to_error(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    storage.write_metadata(directory, {"id": "run", "state": "running", "heartbeat_at": STALE,
                                       "owner_pid": DEAD_PID, "owner_host": socket.gethostname()})
    (directory / "summary.json").write_text(json.dumps({"error": "Report could not be saved (disk full)."}))
    assert main(["report", str(directory)]) == states.EXIT_CODE_USAGE
    meta = meta_of(directory)
    assert meta["state"] == states.RUN_ERROR and meta["error_kind"] == states.ERROR_KIND_REPORT_UNSAVED


# Re-review (rebase onto #233): a planning warning printed before the run is not the
# export warning; an interruption must never persist it as the run's error.
def test_interrupt_never_persists_a_planning_warning_as_error(tmp_path, monkeypatch):
    import giraffe.planning

    original = giraffe.planning.request_plan

    def warning_plan(*args, **kwargs):
        plan = original(*args, **kwargs)
        return {**plan, "warnings": [*plan["warnings"], "planning-only warning"]}

    monkeypatch.setattr(giraffe.planning, "request_plan", warning_plan)
    finished_run(monkeypatch)
    interrupt_after_write_report(monkeypatch, [])  # published, then interrupted
    directory = tmp_path / "run"
    assert main([*RUN, "--output", str(directory)]) == 130
    meta = meta_of(directory)
    assert "planning-only warning" not in (meta.get("error") or ""), meta
    assert meta.get("error") is None or meta.get("error_kind"), meta
