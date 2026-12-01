"""Issue 223 server phase: the recovery sweep reconciles .web.json with the files on disk.

Fault injection runs with strict run transitions on (tests/conftest.py). After the
fault is removed and the server restarts (or its idle sweep runs), every run must be
``consistent``: its state equals the derived state, no recovery bookkeeping or orphan
error id is left, no stale error sits next to a valid report, and the run detail and
list agree.
"""

import asyncio
import errno
import json
import logging
import socket

import pytest

from giraffe import reporting, states, storage, web
from giraffe.evidence import EvidenceWriter
from giraffe.models import RunConfig
from giraffe.storage import apply_cleanup, derived_run_metadata, set_kept, write_metadata
from tests.test_web import browser, config, finished, report, start, successful_runner

pytestmark = pytest.mark.usefixtures("local_tokenizer")

# The web server awaits starlette's run_in_threadpool (anyio worker threads) and the
# giraffe-run measurement thread; VirtualLoop cannot see those cross-thread hand-offs,
# so a virtual clock would jump past _FINALIZE_SECONDS / recovery backoff mid-write.
WEB_THREADS_REALTIME = ("web server: run_in_threadpool workers and the giraffe-run thread hand "
                        "results to the server loop across OS threads, untrackable by VirtualLoop")

STALE_ERRORS = ("Recovery failed", states.ERROR_WRITER_STOPPED, "Run status could not be saved")


def journal(directory, meta):
    directory.mkdir(parents=True, exist_ok=True)
    write_metadata(directory, {"id": directory.name, "config": config(),
                               "heartbeat_at": "2000-01-01T00:00:00Z", **meta})
    writer = EvidenceWriter(directory, manifest={"config": config()})
    writer.record_finished(report(RunConfig.model_validate(config())).requests[0])
    writer.close()


def meta_of(directory):
    return json.loads((directory / ".web.json").read_text())


async def views(client, identifier):
    detail = (await client.get(f"/api/runs/{identifier}")).json()
    listing = await client.get("/api/runs")
    assert listing.status_code == 200, listing.text
    row = next(row for row in listing.json()["runs"] if row["id"] == identifier)
    return detail, row


async def assert_consistent(client, directory):
    meta = meta_of(directory)
    _, changes, remove = derived_run_metadata(directory)
    assert not changes and not remove, (meta, changes, remove)
    assert not set(states.RUN_RECOVERY_KEYS) & meta.keys(), meta
    if meta.get("error_id"):
        assert meta.get("error") and meta["error_id"] in meta["error"], meta
    if storage._valid_report(directory / "report.json") is not None:
        assert not any(text in (meta.get("error") or "") for text in STALE_ERRORS), meta
    if meta.get("error_kind") == states.ERROR_KIND_HTML_EXPORT:
        assert not (directory / "report.html").exists()
    assert meta.get("state") not in states.RUN_OWNED_STATES
    detail, row = await views(client, directory.name)
    for key in ("state", "error", "recoverable", "abort_reason"):
        assert detail[key] == row[key], (key, detail[key], row[key])
    assert detail["state"] == meta["state"]
    return meta, detail


@pytest.fixture
def no_undeclared(caplog):
    caplog.set_level(logging.WARNING)
    yield
    assert "Undeclared" not in caplog.text


@pytest.fixture
def faults():
    # A private MonkeyPatch: undoing faults must keep conftest's client auth patches.
    monkeypatch = pytest.MonkeyPatch()

    def install(kind):
        fired = []
        if kind in ("fsync_enospc", "fsync_eio"):
            code = errno.ENOSPC if kind == "fsync_enospc" else errno.EIO
            original = reporting.fsync_directory

            def failing(directory):
                directory = web.Path(directory)
                if ((directory / "report.json").exists() and not (directory / "evidence.jsonl").exists()
                        and not fired):
                    fired.append(kind)
                    raise OSError(code, "injected")
                original(directory)
            monkeypatch.setattr(reporting, "fsync_directory", failing)
        else:
            original = storage._write_metadata

            def failing(directory, values):
                if values.get("run_id") and (directory / "report.json").exists() and not fired:
                    fired.append(kind)
                    raise OSError(errno.ENOSPC, "No space left on device")
                original(directory, values)
            monkeypatch.setattr(storage, "_write_metadata", failing)
        return fired
    install.undo = monkeypatch.undo
    yield install
    monkeypatch.undo()


# S4: server lifespan recovery (F4, F5, F6, F12), restart after each fault.
@pytest.mark.parametrize("attempts", [0, 4])
@pytest.mark.parametrize("fault", ["fsync_enospc", "fsync_eio", "save_enospc"])
async def test_s4_server_recovery_fault_then_restart_is_consistent(tmp_path, faults, no_undeclared,
                                                                  attempts, fault):
    directory = tmp_path / "run"
    preset = ({"state": states.RUN_RUNNING, "owner_pid": 999999, "owner_host": socket.gethostname()} if not attempts
              else {"state": states.RUN_INTERRUPTED, "recovery_attempts": attempts, "recovery_retry_at": 1.0,
                    "error_id": "aaaa1111", "error_kind": states.ERROR_KIND_RECOVERY_FAILED,
                    "error": f"Recovery failed: disk full (attempt {attempts}/5). [error aaaa1111]"})
    journal(directory, preset)
    fired = faults(fault)
    async with browser(tmp_path):
        pass
    assert fired
    faults.undo()
    assert (directory / "report.json").exists() and not (directory / "evidence.jsonl").exists()
    async with browser(tmp_path) as client:
        meta, detail = await assert_consistent(client, directory)
    assert meta["state"] == states.RUN_INTERRUPTED and detail["error"] is None
    assert detail["abort_reason"] and not detail["recoverable"]


# R-d: server recovery leaves the same notice as `giraffe report` recovery (no error).
async def test_server_recovery_matches_cli_notice(tmp_path, no_undeclared):
    from giraffe.cli import main

    served, manual = tmp_path / "served", tmp_path / "manual"
    for directory in (served, manual):
        journal(directory, {"state": states.RUN_INTERRUPTED})
    assert main(["report", str(manual)]) == 0
    async with browser(tmp_path) as client:
        a, _ = await assert_consistent(client, served)
        b, _ = await assert_consistent(client, manual)
    for key in ("state", "error", "error_kind", "error_id", "abort_reason", "stop_kind"):
        assert a.get(key) == b.get(key), key


# S5: web run export/finalize faults, server kept alive, disk freed afterwards.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("fault", ["status_unsaved", "fsync_after_rename", "report_enospc"])
async def test_s5_web_run_fault_then_disk_freed_is_consistent(tmp_path, monkeypatch, no_undeclared, fault):
    monkeypatch.setattr("giraffe.web.run_suite", successful_runner)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 0.02)
    broken = {"on": True}
    if fault == "status_unsaved":  # F10
        original = storage._write_metadata

        def failing(directory, values):
            if broken["on"] and values.get("state") == states.RUN_COMPLETED:
                raise OSError(errno.ENOSPC, "No space left on device")
            original(directory, values)
        monkeypatch.setattr(storage, "_write_metadata", failing)
    elif fault == "fsync_after_rename":  # F13
        original = reporting.fsync_directory

        def failing(directory):
            directory = web.Path(directory)
            if broken["on"] and (directory / "report.json").exists() and (directory / "evidence.jsonl").exists():
                broken["on"] = False
                raise OSError(errno.EIO, "I/O error")
            original(directory)
        monkeypatch.setattr(reporting, "fsync_directory", failing)
    else:  # F14
        original = reporting._atomic_write_chunks

        def failing(path, chunks):
            if broken["on"] and path.name == "report.json":
                raise OSError(errno.ENOSPC, "No space left on device")
            original(path, chunks)
        monkeypatch.setattr(reporting, "_atomic_write_chunks", failing)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        detail = await finished(client, identifier)
        directory = tmp_path / identifier
        if fault == "status_unsaved":
            assert "Run status could not be saved" in detail["error"]
            assert meta_of(directory)["state"] == states.RUN_RUNNING
        elif fault == "fsync_after_rename":
            assert (directory / "report.json").exists() and not (directory / "summary.json").exists()
        else:
            # The sweep may already have retried against the still-full disk; that
            # attempt is counted, and the run stays recoverable either way.
            assert detail["recoverable"], detail
            assert ("kept for recovery" in detail["error"]
                    or detail["error"].startswith("Recovery failed: disk full (attempt 1/5)")), detail
        broken["on"] = False
        for _ in range(200):
            meta = meta_of(directory)
            if meta["state"] not in states.RUN_OWNED_STATES and (directory / "report.json").exists():
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.1)  # one more sweep: idempotent
        meta, detail = await assert_consistent(client, directory)
    assert (directory / "report.json").exists() and not (directory / "summary.json").exists()
    if fault == "status_unsaved":
        assert meta["state"] == states.RUN_COMPLETED and "error" not in meta
    elif fault == "fsync_after_rename":
        assert meta["state"] == states.RUN_COMPLETED and meta["error_kind"] == states.ERROR_KIND_REPORT_CLEANUP
    else:
        assert meta["state"] == states.RUN_INTERRUPTED and "error" not in meta
        assert not (directory / "evidence.jsonl").exists()


# S6: a CLI-style run dies after the server is already idle (F8, F9).
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("files", ["journal", "report"])
async def test_s6_run_killed_after_server_idle_is_swept(tmp_path, monkeypatch, no_undeclared, files):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 0.02)
    async with browser(tmp_path) as client:
        await asyncio.sleep(0.05)  # the startup pass finished with nothing pending
        directory = tmp_path / "cli-run"
        dead = {"state": states.RUN_RUNNING, "owner_pid": 999999, "owner_host": socket.gethostname(),
                "started_at": "2026-01-01T00:00:00Z"}
        if files == "journal":
            journal(directory, dead)
        else:
            directory.mkdir()
            write_metadata(directory, {"id": directory.name, "config": config(),
                                       "heartbeat_at": "2000-01-01T00:00:00Z", **dead})
            reporting.write_report(report(RunConfig.model_validate(config())), directory)
        for _ in range(200):
            if meta_of(directory)["state"] not in states.RUN_OWNED_STATES:
                break
            await asyncio.sleep(0.02)
        meta, _ = await assert_consistent(client, directory)
    assert meta["state"] == (states.RUN_INTERRUPTED if files == "journal" else states.RUN_COMPLETED)
    assert (directory / "report.json").exists()


# S7: keep/cleanup changes during a sweep's recover_evidence (R-a, R-f).
@pytest.mark.parametrize("action", ["release", "cleanup"])
async def test_s7_concurrent_keep_and_cleanup_during_sweep(tmp_path, monkeypatch, no_undeclared, action):
    directory = tmp_path / "run"
    journal(directory, {"state": states.RUN_INTERRUPTED, "started_at": "2000-01-01T00:00:00Z"})
    (directory / ".keep").touch()
    original = web.recover_evidence
    raced = []

    def barrier(path, meta, **kwargs):
        recovered = original(path, meta, **kwargs)
        if not raced:  # Runs while the sweep holds its stale metadata snapshot.
            raced.append(action)
            set_kept(directory, False)
            if action == "cleanup":
                result = apply_cleanup(tmp_path, [directory.name], older_than_days=0)
                assert result["deleted"] == [directory.name], result
        return recovered

    monkeypatch.setattr(web, "recover_evidence", barrier)
    async with browser(tmp_path) as client:
        assert raced
        if action == "cleanup":
            assert not directory.exists()  # never resurrected by write_report or metadata
            return
        meta, _ = await assert_consistent(client, directory)
    assert "released_evidence" in meta and meta["state"] == states.RUN_INTERRUPTED
    # #213 (4751070565): the release saved mid-sweep wins; nothing is published over it.
    assert not (directory / "report.json").exists() and (directory / "evidence.jsonl").exists()


# R-b: a row whose final status lives only in unsaved_metadata is never served from the
# file-revision detail cache, so detail and list agree before and after the flush.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_unsaved_status_bypasses_detail_cache(tmp_path, monkeypatch, no_undeclared):
    monkeypatch.setattr("giraffe.web.run_suite", successful_runner)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)  # no flush while we look
    original = storage._write_metadata
    broken = {"on": True}

    def failing(directory, values):
        if broken["on"] and values.get("state") == states.RUN_COMPLETED:
            raise OSError(errno.ENOSPC, "No space left on device")
        original(directory, values)
    monkeypatch.setattr(storage, "_write_metadata", failing)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        await finished(client, identifier)
        directory = tmp_path / identifier
        assert meta_of(directory)["state"] == states.RUN_RUNNING  # disk is stale
        for _ in range(2):  # a second read would hit a revision-keyed cache entry
            detail, row = await views(client, identifier)
            assert detail["state"] == row["state"] == states.RUN_COMPLETED
            assert detail["error"] == row["error"] and "Run status could not be saved" in detail["error"]
            assert detail["recoverable"] == row["recoverable"]
