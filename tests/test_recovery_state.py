"""#213: one evidence recovery state per run folder, the same on every surface and in the sweep.

Every surface (run detail, history, events, /api/storage, ``giraffe runs list``) and the
server's recovery sweep decide recovery with ``storage.run_recovery`` over one metadata
snapshot. Each reported state's documented next action works.
"""

import asyncio
import errno
import json
import os
import shutil
import threading
import time
from pathlib import Path
from datetime import datetime

import pytest

from giraffe import run_wire, states, storage, web
from giraffe.cli import main
from giraffe.models import RunConfig
from giraffe.storage import set_kept, update_metadata, write_metadata
from tests.test_web_metadata_reconcile import WEB_THREADS_REALTIME, config, journal, meta_of, report
from tests.test_web_recovery_review import closure_value, served

pytestmark = pytest.mark.usefixtures("local_tokenizer")

NONE = {"state": "none", "attempts": 0, "max_attempts": 5, "retry_at": None}


def interrupted(root, *, attempts=None, **meta):
    directory = root / "saved"
    journal(directory, {"state": states.RUN_INTERRUPTED, **meta})
    if attempts is not None:
        update_metadata(directory, {"recovery_attempts": attempts})
    return directory


def given_up(root):
    return interrupted(root, attempts=5, state=states.RUN_ERROR, error_kind=states.ERROR_KIND_RECOVERY_FAILED,
                       error_id="old00005", error="Recovery failed: OSError (attempt 5/5). [error old00005]",
                       recovery_retry_at=time.time() + 3600)


def runs_list(root, capsys):
    capsys.readouterr()
    assert main(["runs", "list", "--runs-dir", str(root), "--output-format", "json"]) == 0
    return json.loads(capsys.readouterr().out)["runs"][0]


async def surfaces(client, identifier="saved"):
    """Detail, history, events and storage agree; returns the detail."""
    detail = (await client.get(f"/api/runs/{identifier}")).json()
    history = next(row for row in (await client.get("/api/runs")).json()["runs"] if row["id"] == identifier)
    events = (await client.get(f"/api/runs/{identifier}/events")).json()
    storage_row = next(row for row in (await client.get("/api/storage")).json()["runs"] if row["id"] == identifier)
    assert detail["recovery"] == history["recovery"] == events["recovery"] == storage_row["recovery"], (
        detail["recovery"], history["recovery"], events["recovery"], storage_row["recovery"])
    assert detail["recoverable"] is history["recoverable"] is events["recoverable"] is (
        detail["recovery"]["state"] in {"pending", "retrying"})
    assert detail["state"] == history["state"] == events["state"]
    return detail


async def test_describe_lists_recovery_states():
    described = states.describe()
    assert described["recovery_states"] == ["none", "pending", "retrying", "given_up"]
    assert described["recovery_max_attempts"] == states.RECOVERY_MAX_ATTEMPTS == 5


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_sweep_backs_off_then_gives_up_after_max_attempts(tmp_path, monkeypatch, capsys):
    directory = interrupted(tmp_path)
    evidence = (directory / "evidence.jsonl").read_bytes()
    calls = []
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "recover_evidence", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(
        OSError("could not recover")))
    for attempt in range(1, 7):
        before = time.time()
        async with served(tmp_path) as (_, client):
            detail = await surfaces(client)
        recovery = detail["recovery"]
        last = min(attempt, 5)
        assert recovery["attempts"] == last and recovery["max_attempts"] == 5
        assert recovery["state"] == ("retrying" if last < 5 else "given_up")
        assert detail["state"] == ("interrupted" if last < 5 else "error") and detail["terminal"] is True
        assert f"(attempt {last}/5)." in detail["error"]
        assert runs_list(tmp_path, capsys)["recovery"] == recovery
        if last < 5:
            retry_at = datetime.fromisoformat(recovery["retry_at"])
            assert retry_at.utcoffset().total_seconds() == 0
            assert retry_at.timestamp() >= before + 3600 * 2 ** (attempt - 1)
            update_metadata(directory, {"recovery_retry_at": 1.0})  # skip the backoff, never wait
        else:
            assert recovery["retry_at"] is None
    assert len(calls) == 5  # given_up is never retried
    assert (directory / "evidence.jsonl").read_bytes() == evidence


# 4750472990: a successful recovery clears the recovery failure's error (by error_kind,
# even with a malformed attempt count) and keeps an unrelated error.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("kind,error,cleared", [
    (states.ERROR_KIND_RECOVERY_FAILED, "Recovery failed: OSError (attempt 4/5). [error old00004]", True),
    (None, "Some other problem. [error old00004]", False),
])
async def test_successful_recovery_clears_only_the_recovery_failure(tmp_path, monkeypatch, kind, error, cleared):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path, error=error, error_id="old00004",
                            **({"error_kind": kind} if kind else {}))
    update_metadata(directory, {"recovery_attempts": None, "recovery_retry_at": 1.0})
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"] == NONE and detail["report"] is not None
    meta = meta_of(directory)
    assert not {"recovery_attempts", "recovery_retry_at"} & meta.keys()
    if cleared:
        assert not {"error", "error_id", "error_kind"} & meta.keys() and detail["error_id"] is None
    else:
        assert meta["error_id"] == detail["error_id"] == "old00004"


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("field,value,expected_state,expected_attempts", [
    *[("recovery_attempts", value, "pending", 0) for value in (None, True, False, "3", 2.5, {}, [], -1)],
    *[("recovery_retry_at", value, "retrying", 1) for value in
      (None, True, "1700000000", {}, [], 10 ** 1000, 1e100, float("inf"), -1e100)],
])
async def test_malformed_recovery_metadata_reads_as_zero_or_null(
        tmp_path, monkeypatch, capsys, field, value, expected_state, expected_attempts):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "recover_evidence", lambda *a, **k: pytest.fail("not swept in this test"))
    async with served(tmp_path) as (_, client):  # started first: the sweep found nothing
        directory = interrupted(tmp_path, attempts=1)
        update_metadata(directory, {field: value})
        detail = await surfaces(client)
    expected = {"state": expected_state, "attempts": expected_attempts, "max_attempts": 5, "retry_at": None}
    assert detail["recovery"] == expected and type(detail["recovery"]["attempts"]) is int
    assert runs_list(tmp_path, capsys)["recovery"] == expected


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("value", ["1700000000", None, [], 10 ** 1000, -1e100])
@pytest.mark.parametrize("attempts", [1, None, True, "2"])
async def test_sweep_tolerates_malformed_retry_metadata(tmp_path, monkeypatch, value, attempts):
    """The worker reads attempts and deadlines through the same normalization as the API."""
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path, attempts=attempts)
    update_metadata(directory, {"recovery_retry_at": value})
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"] == NONE and detail["report"] is not None


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("attempts", [0, "2", 1])
async def test_sweep_waits_only_for_a_projected_retry_deadline(tmp_path, monkeypatch, attempts):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    deadline = int(time.time()) + 3600
    async with served(tmp_path) as (_, client):
        directory = interrupted(tmp_path, attempts=attempts, recovery_retry_at=deadline)
        before = (await surfaces(client))["recovery"]
    if attempts == 1:
        assert before["state"] == "retrying" and datetime.fromisoformat(before["retry_at"]).timestamp() == deadline
    else:
        assert before["state"] == "pending" and before["retry_at"] is None

    async with served(tmp_path) as (_, client):  # startup runs one sweep
        detail = await surfaces(client)
    if attempts == 1:
        assert detail["recovery"] == before and not (directory / "report.json").exists()
    else:
        assert detail["recovery"] == NONE and detail["report"] is not None


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_failed_attempt_with_malformed_count_counts_from_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "recover_evidence", lambda *a, **k: (_ for _ in ()).throw(OSError("nope")))
    interrupted(tmp_path, attempts="4")
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"]["state"] == "retrying" and detail["recovery"]["attempts"] == 1


# 4750472937: the sweep honors a journal release exactly as the API reports it.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("state", [states.RUN_INTERRUPTED, states.RUN_RUNNING])
async def test_released_journal_is_never_recovered_automatically(tmp_path, monkeypatch, capsys, state):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path, attempts=2, recovery_retry_at=1.0, state=state)
    set_kept(directory, False)
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"] == NONE and detail["terminal"] is True
    assert not (directory / "report.json").exists()  # the server did not publish after reporting none
    assert runs_list(tmp_path, capsys)["recovery"] == NONE


# 4750472981: appending evidence to a released journal protects it again and keeps the
# run's earlier retry outcome.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_append_to_released_journal_restores_protection_and_keeps_outcome(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = given_up(tmp_path)
    row = runs_list(tmp_path, capsys)
    assert row["recovery"]["state"] == "given_up" and row["protected_reason"] == "unrecovered request evidence"
    set_kept(directory, False)
    row = runs_list(tmp_path, capsys)
    assert row["recovery"] == NONE and row["protected"] is False
    with (directory / "evidence.jsonl").open("a") as stream:
        stream.write("\n")
    row = runs_list(tmp_path, capsys)
    assert row["protected_reason"] == "unrecovered request evidence"
    assert row["recovery"] == {"state": "given_up", "attempts": 5, "max_attempts": 5, "retry_at": None}
    async with served(tmp_path) as (_, client):
        assert (await surfaces(client))["recovery"] == row["recovery"]
    assert not (directory / "report.json").exists()


# 4750472962: a release saved after the server cached a status it could not save wins.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_release_wins_over_cached_unsaved_metadata(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    async with served(tmp_path) as (app, client):
        directory = given_up(tmp_path)
        closure_value(app, "unsaved_metadata")[directory.name] = meta_of(directory)
        assert (await surfaces(client))["recovery"]["state"] == "given_up"
        response = await client.post("/api/runs/saved/keep", json={"keep": False})
        assert response.status_code == 200, response.text
        assert directory.name in closure_value(app, "unsaved_metadata")
        assert (await surfaces(client))["recovery"] == NONE
    assert runs_list(tmp_path, capsys)["recovery"] == NONE


# 4750472967: run state and recovery come from one metadata snapshot.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_detail_never_mixes_two_recovery_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "recover_evidence", lambda *a, **k: pytest.fail("not swept in this test"))
    original = run_wire.merged_condition_rows
    async with served(tmp_path) as (_, client):
        directory = interrupted(tmp_path, attempts=4, recovery_retry_at=time.time() + 3600,
                                error_kind=states.ERROR_KIND_RECOVERY_FAILED, error_id="old00004",
                                error="Recovery failed: OSError (attempt 4/5). [error old00004]")

        def fifth_failure_lands_midway(*args, **kwargs):
            # The fifth failure persists after the request read attempt four.
            update_metadata(directory, {"state": states.RUN_ERROR, "recovery_attempts": 5, "error_id": "new00005",
                                        "error": "Recovery failed: OSError (attempt 5/5). [error new00005]"})
            return original(*args, **kwargs)

        # Runs after the request read its metadata, before it builds the recovery object.
        monkeypatch.setattr(run_wire, "merged_condition_rows", fifth_failure_lands_midway)
        detail = (await client.get("/api/runs/saved")).json()
        assert (detail["state"], detail["recovery"]["state"], detail["recovery"]["attempts"], detail["error_id"]) == (
            "interrupted", "retrying", 4, "old00004")
        monkeypatch.setattr(run_wire, "merged_condition_rows", original)
        detail = (await client.get("/api/runs/saved")).json()
        assert (detail["state"], detail["recovery"]["state"], detail["recovery"]["attempts"], detail["error_id"]) == (
            "error", "given_up", 5, "new00005")


# 4750472944: a writer that dies after a clean server start is recovered by the lifetime sweep.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_dead_writer_found_after_clean_start_is_recovered(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 0.05)
    async with served(tmp_path) as (_, client):
        directory = tmp_path / "saved"
        journal(directory, {"state": states.RUN_RUNNING})
        first = await surfaces(client)
        assert first["recovery"]["state"] == "pending"
        for _ in range(300):
            if (directory / "report.json").exists():
                break
            await asyncio.sleep(0.02)
        detail = await surfaces(client)
    assert detail["recovery"] == NONE and detail["report"] is not None and detail["terminal"] is True


# 4750472954: a journal truncated before its first complete record is not recoverable,
# so no surface waits on it.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("state", [states.RUN_RUNNING, states.RUN_INTERRUPTED])
async def test_journal_truncated_before_first_record_is_settled(tmp_path, monkeypatch, state):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = tmp_path / "saved"
    journal(directory, {"state": state})
    data = (directory / "evidence.jsonl").read_bytes()
    (directory / "evidence.jsonl").write_bytes(data[:len(data.split(b"\n", 1)[0]) // 2])
    for _ in range(2):
        async with served(tmp_path) as (_, client):
            detail = await surfaces(client)
        assert detail["terminal"] is True and detail["recovery"] == NONE


# 4750472972: given_up means the server will not retry, and its documented manual
# recovery works when report.json is corrupt. The CLI never replaces an existing
# report.json (test_report_keeps_final_artifacts_authoritative); its error names the step.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("setup", ["given_up", "completed"])
async def test_corrupt_report_with_intact_journal_is_given_up_and_cli_recovers(
        tmp_path, monkeypatch, capsys, setup):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "recover_evidence", lambda *a, **k: pytest.fail("the server must not retry"))
    if setup == "given_up":
        directory = given_up(tmp_path)
    else:
        directory = interrupted(tmp_path, state=states.RUN_COMPLETED, finished_at="2000-01-01T00:00:01Z")
    (directory / "report.json").write_text('{"run_id": "trunc')
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"]["state"] == "given_up" and detail["recoverable"] is False
    summary = tmp_path / "summary.md"
    capsys.readouterr()
    assert main(["report", str(directory), "--summary-md", str(summary)]) == 4
    assert "move report.json aside" in capsys.readouterr().err
    assert (directory / "report.json").read_text() == '{"run_id": "trunc' and not summary.exists()
    (directory / "report.json").rename(tmp_path / "corrupt-report.json")
    assert main(["report", str(directory), "--summary-md", str(summary)]) == 0
    assert summary.is_file()
    storage.report_facts.cache_clear()
    assert isinstance(storage.report_facts(directory / "report.json"), storage.ReportFacts)
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"] == NONE and detail["report"] is not None
    if setup == "given_up":
        assert detail["state"] == "interrupted" and detail["error_id"] is None


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_interrupted_run_with_corrupt_report_is_pending_and_swept(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    async with served(tmp_path) as (_, client):
        directory = interrupted(tmp_path)
        (directory / "report.json").write_text("{")
        assert (await surfaces(client))["recovery"]["state"] == "pending"
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"] == NONE and detail["report"] is not None


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_cli_manual_recovery_of_given_up_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = given_up(tmp_path)
    assert states.STRICT_TRANSITIONS is True
    assert main(["report", str(directory), "--summary-md", str(tmp_path / "summary.md")]) == 0
    meta = meta_of(directory)
    assert meta["state"] == "interrupted"
    assert not {"error", "error_id", "error_kind", "recovery_attempts", "recovery_retry_at"} & meta.keys()
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"] == NONE and detail["error"] is None
    assert runs_list(tmp_path, capsys)["recovery"] == NONE


def test_runs_list_text_names_recovery(tmp_path, capsys):
    given_up(tmp_path)
    capsys.readouterr()
    assert main(["runs", "list", "--runs-dir", str(tmp_path)]) == 0
    assert "recovery: given_up (5/5 failed attempts)" in capsys.readouterr().out


def test_write_metadata_rows_without_journal_have_no_recovery(tmp_path, capsys):
    write_metadata(tmp_path / "saved", {"id": "saved", "state": states.RUN_INTERRUPTED, "recovery_attempts": 3})
    assert runs_list(tmp_path, capsys)["recovery"] == NONE


# 4751070553: cleanup protection and journal release use the same report-validity
# decision as recovery: a corrupt report.json does not own an intact journal.
def test_corrupt_report_keeps_journal_protected_and_releasable(tmp_path, capsys):
    directory = interrupted(tmp_path, state=states.RUN_COMPLETED, finished_at="2000-01-01T00:00:01Z")
    (directory / "report.json").write_text('{"run_id": "trunc')
    row = runs_list(tmp_path, capsys)
    assert row["recovery"]["state"] == "given_up"
    assert row["protected"] is True and row["protected_reason"] == "unrecovered request evidence"
    assert storage.apply_cleanup(tmp_path, ["saved"], keep_latest=0)["deleted"] == []
    assert (directory / "evidence.jsonl").is_file()
    set_kept(directory, False)
    assert meta_of(directory)["released_evidence"] == storage.evidence_version(directory)
    row = runs_list(tmp_path, capsys)
    assert row["recovery"] == NONE and row["protected"] is False


# 4751070565: a release saved after the sweep selected the run wins: nothing is published,
# no attempt is counted and the journal stays.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_release_after_sweep_selection_is_honored(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path)
    evidence = (directory / "evidence.jsonl").read_bytes()
    original = web.recover_evidence

    def released_midway(path, *args, **kwargs):
        recovered = original(path, *args, **kwargs)
        set_kept(path, False)  # POST /keep {"keep": false} lands after eligibility was checked
        return recovered

    monkeypatch.setattr(web, "recover_evidence", released_midway)
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"] == NONE
    assert not (directory / "report.json").exists()
    assert (directory / "evidence.jsonl").read_bytes() == evidence
    assert "recovery_attempts" not in meta_of(directory)
    assert runs_list(tmp_path, capsys)["recovery"] == NONE


# 4751070572: failed rebuilds over a corrupt report count toward the same limit as over a
# missing report, and end in given_up.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_failed_rebuilds_over_corrupt_report_give_up(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path)
    (directory / "report.json").write_text("{")
    writes = []

    def disk_full(*args, **kwargs):
        writes.append(1)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(web, "write_report", disk_full)
    for attempt in range(1, 8):
        async with served(tmp_path) as (_, client):
            detail = await surfaces(client)
        last = min(attempt, 5)
        assert detail["recovery"]["attempts"] == last, detail["recovery"]
        assert detail["recovery"]["state"] == ("retrying" if last < 5 else "given_up")
        if last < 5:
            update_metadata(directory, {"recovery_retry_at": 1.0})  # skip the backoff, never wait
    assert len(writes) == 5


# 4751070579: a completed feed whose saved report later turns corrupt reports the same
# state and recovery on the event stream as run detail.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_events_follow_detail_when_completed_report_turns_corrupt(tmp_path, monkeypatch):
    from tests.test_web import finished, start, successful_runner

    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "run_suite", successful_runner)
    source = interrupted(tmp_path / "source")
    async with served(tmp_path / "runs") as (_, client):
        identifier = await start(client)
        assert (await finished(client, identifier))["state"] == "completed"
        cursor = (await client.get(f"/api/runs/{identifier}/events")).json()["seq"]
        directory = tmp_path / "runs" / identifier
        (directory / "evidence.jsonl").write_bytes((source / "evidence.jsonl").read_bytes())
        (directory / "report.json").write_text('{"run_id": "trunc')
        detail = (await client.get(f"/api/runs/{identifier}")).json()
        assert detail["recovery"]["state"] == "given_up"
        for _ in range(2):  # the second poll sees unchanged files and keeps the same answer
            events = (await client.get(f"/api/runs/{identifier}/events", params={"after": cursor})).json()
            assert (events["state"], events["recovery"]) == (detail["state"], detail["recovery"])


# ---------------------------------------------------------------------------------------
# The recovery contract as matrices (I1-I8). Each row is one snapshot (S, J, R, M) or one
# concurrent event at one point between the sweep's selection and its commit.
# ---------------------------------------------------------------------------------------

REPORTS = ("absent", "valid", "other_schema", "corrupt", "unreadable")
JOURNALS = ("absent", "intact", "truncated", "unreadable")
MARKERS = ("none", "current", "stale")
SNAPSHOTS = ("interrupted", "dead_running", "queued_dead", "live_owner", "retrying_1", "retrying_4",
             "attempts_over_cap", "recovery_failed_5", "report_unsaved", "completed", "not_adoptable")
OWNING = {"valid", "other_schema"}
RETRY_AT = 4102444800  # 2100-01-01T00:00:00Z: a backoff that has not elapsed


def _snapshot_meta(kind):
    return {
        "interrupted": {"state": states.RUN_INTERRUPTED},
        "dead_running": {"state": states.RUN_RUNNING, "owner_host": "other-host"},
        "queued_dead": {"state": states.RUN_QUEUED, "owner_host": "other-host"},
        "live_owner": {"state": states.RUN_RUNNING, "owner_host": "other-host",
                       "heartbeat_at": "2100-01-01T00:00:00Z"},  # fresh for the whole test
        "retrying_1": {"state": states.RUN_INTERRUPTED, "recovery_attempts": 1, "recovery_retry_at": RETRY_AT,
                       "error_kind": states.ERROR_KIND_RECOVERY_FAILED, "error_id": "old00001",
                       "error": "Recovery failed: OSError (attempt 1/5). [error old00001]"},
        "retrying_4": {"state": states.RUN_INTERRUPTED, "recovery_attempts": 4, "recovery_retry_at": RETRY_AT,
                       "error_kind": states.ERROR_KIND_RECOVERY_FAILED, "error_id": "old00004",
                       "error": "Recovery failed: OSError (attempt 4/5). [error old00004]"},
        # Attempts at the cap on a run still labelled interrupted: given_up, never "retrying 7/5".
        "attempts_over_cap": {"state": states.RUN_INTERRUPTED, "recovery_attempts": 7},
        # A renamed or copied folder: its .web.json names another folder, so the server never adopts it.
        "not_adoptable": {"state": states.RUN_INTERRUPTED, "id": "renamed-from"},
        "recovery_failed_5": {"state": states.RUN_ERROR, "error_kind": states.ERROR_KIND_RECOVERY_FAILED,
                              "error_id": "old00005", "recovery_attempts": 5,
                              "error": "Recovery failed: OSError (attempt 5/5). [error old00005]"},
        "report_unsaved": {"state": states.RUN_ERROR, "error_kind": states.ERROR_KIND_REPORT_UNSAVED,
                           "error_id": "old00001", "error": "The report could not be saved. [error old00001]"},
        "completed": {"state": states.RUN_COMPLETED, "finished_at": "2000-01-01T00:00:01Z"},
    }[kind]


def _report_bytes(kind, directory=None):
    value = json.loads(report(RunConfig.model_validate(config())).model_dump_json())
    if directory is not None:
        from giraffe.evidence import journal_coverage

        # A synthetic settled publication must cover the journal actually beside it.
        value["journal_coverage"] = journal_coverage(directory)
    if kind == "other_schema":
        value["schema_version"] = "5"
    return json.dumps(value).encode()


def _historical_journal_bytes(directory):
    """A retained journal from before portable publication identities existed."""
    lines = (directory / "evidence.jsonl").read_bytes().splitlines(keepends=True)
    header = json.loads(lines[0])
    header.pop("journal_id", None)
    lines[0] = (json.dumps(header, separators=(",", ":")) + "\n").encode()
    return b"".join(lines)


def _state_combinations():
    # Pruned: a release marker needs a journal version to name, so with no journal only
    # M=none exists (set_kept records nothing without evidence.jsonl).
    for r in REPORTS:
        for j in JOURNALS:
            for m in MARKERS:
                if j == "absent" and m != "none":
                    continue
                for s in SNAPSHOTS:
                    yield r, j, m, s


def build_case(directory, r, j, m, s):
    journal(directory, _snapshot_meta(s))
    if j == "absent":
        (directory / "evidence.jsonl").unlink()
    elif j == "truncated":
        (directory / "evidence.jsonl").write_bytes(b'{"kind": "hea')
    version = storage.evidence_version(directory)
    if m == "current":
        update_metadata(directory, {"released_evidence": version})
    elif m == "stale":
        update_metadata(directory, {"released_evidence": [version[0], version[1], version[2] - 1, version[3] + 1]})
    if r in ("valid", "other_schema"):
        (directory / "report.json").write_bytes(_report_bytes(r, directory))
    elif r in ("corrupt", "unreadable"):
        (directory / "report.json").write_text('{"run_id": "trunc')
    if r == "unreadable":
        (directory / "report.json").chmod(0)
    if j == "unreadable":
        (directory / "evidence.jsonl").chmod(0)


def expected_recovery(r, j, m, s):
    """The contract's projection, written independently of storage.run_recovery. An
    unreadable journal (J unknown) reads as intact: the sweep's failed read of it counts."""
    if j in ("absent", "truncated") or r != "absent" and r != "corrupt" or m == "current" or s == "live_owner":
        return NONE  # no intact journal; a report owns it or cannot be read now (I5: none); released; live
    if s in ("interrupted", "dead_running", "queued_dead", "report_unsaved"):
        return {"state": "pending", "attempts": 0, "max_attempts": 5, "retry_at": None}
    if s in ("retrying_1", "retrying_4"):
        return {"state": "retrying", "attempts": int(s[-1]), "max_attempts": 5,
                "retry_at": "2100-01-01T00:00:00+00:00"}
    attempts = {"recovery_failed_5": 5, "attempts_over_cap": 7}.get(s, 0)
    return {"state": "given_up", "attempts": attempts, "max_attempts": 5, "retry_at": None}


def expected_protected(r, j, m, s):
    """I1: an existing journal is protected unless a report confirmed by a read owns it or
    the current version was released. An unreadable report or journal is never "owns". A
    live writer's run, and a folder not proven to be a Giraffe run, are always protected."""
    if s == "live_owner" or s == "not_adoptable" and r not in OWNING:
        return True
    return j != "absent" and (r not in OWNING or j == "unreadable") and m != "current"


@pytest.fixture
def restore_modes(tmp_path):
    yield
    for path in tmp_path.rglob("*"):
        if not path.is_symlink() and path.is_file():
            path.chmod(0o600)


@pytest.mark.parametrize("r,j,m,s", list(_state_combinations()))
def test_state_matrix_storage_and_cli(tmp_path, capsys, restore_modes, r, j, m, s):
    """One snapshot: /api/storage's row, `giraffe runs list --json` and the projection agree with
    the contract; protection follows I1; cleanup never removes a protected journal."""
    directory = tmp_path / "saved"
    build_case(directory, r, j, m, s)
    expected = expected_recovery(r, j, m, s)
    meta = meta_of(directory)
    assert storage.run_recovery(directory, meta) == expected
    row = next(row for row in storage.storage_summary(tmp_path, limits={})["runs"] if row["id"] == "saved")
    assert row["recovery"] == expected
    assert row["protected"] is expected_protected(r, j, m, s), row
    if s == "live_owner":
        assert row["protected_reason"] == "run is running"
    assert runs_list(tmp_path, capsys)["recovery"] == expected
    journal_bytes_present = (directory / "evidence.jsonl").exists()
    storage.apply_cleanup(tmp_path, ["saved"], keep_latest=0)
    if expected_protected(r, j, m, s):
        assert (directory / "evidence.jsonl").exists() is journal_bytes_present  # I1


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("s", SNAPSHOTS)
async def test_state_matrix_surfaces_and_one_sweep_pass(tmp_path, monkeypatch, capsys, restore_modes, s):
    """Every (R, J, M) for one S in one runs directory: one sweep pass (server start) rebuilds
    exactly the rows the projection reads pending, publishing the ones it can read and
    counting one failed attempt for an unreadable journal; afterwards detail, history,
    events, /api/storage and `giraffe runs list` report the same recovery, unknown files
    included."""
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    # The matrix reads current projections; waiting through each idle run's long poll adds no state.
    monkeypatch.setattr(web, "_EVENT_WAIT_SECONDS", 0)
    rebuilt = []
    original = web.recover_evidence
    monkeypatch.setattr(web, "recover_evidence", lambda path, *a, **k: rebuilt.append(Path(path).name)
                        or original(path, *a, **k))
    cases = {}
    for r, j, m, _ in (combo for combo in _state_combinations() if combo[3] == s):
        name = f"{r}-{j}-{m}".replace("_", "")
        directory = tmp_path / name
        build_case(directory, r, j, m, s)
        report_before = None if r in ("absent", "unreadable") else (directory / "report.json").read_bytes()
        cases[name] = (r, j, m, expected_recovery(r, j, m, s), report_before, meta_of(directory))
    async with served(tmp_path) as (_, client):
        for name, (r, j, m, expected, report_before, meta_before) in cases.items():
            directory = tmp_path / name
            selected = expected["state"] == "pending"
            published = selected and j != "unreadable"
            assert (name in rebuilt) is selected, (name, expected)
            counted = storage.recovery_attempts(meta_of(directory)) - storage.recovery_attempts(meta_before)
            if published:
                assert isinstance(storage.report_facts(directory / "report.json"), storage.ReportFacts)
                assert not (directory / "evidence.jsonl").exists()
                after = NONE
            else:
                if report_before is not None:
                    assert (directory / "report.json").read_bytes() == report_before, name  # I5/I8
                if j != "absent":
                    assert (directory / "evidence.jsonl").exists(), name
                after = expected
            if selected and j == "unreadable":
                assert counted == 1, name  # an unreadable journal is a failed attempt: it settles
                after = {**expected, "state": "retrying", "attempts": 1}
            else:
                # Counts nothing (a report that owns the evidence may clear the count when reconciled).
                assert counted <= 0, name
            detail = await surfaces(client, name)
            if after["state"] == "retrying" and j == "unreadable":
                assert detail["recovery"]["retry_at"] is not None
                after = {**after, "retry_at": detail["recovery"]["retry_at"]}
            assert detail["recovery"] == after, (name, detail["recovery"])
            assert runs_list_row(tmp_path, capsys, name)["recovery"] == detail["recovery"], name


def runs_list_row(root, capsys, identifier):
    capsys.readouterr()
    assert main(["runs", "list", "--runs-dir", str(root), "--output-format", "json"]) == 0
    return next(row for row in json.loads(capsys.readouterr().out)["runs"] if row["id"] == identifier)


# Interleavings: a concurrent event injected at each point between the sweep's selection
# and its commit. I3: a write happens only while the selection holds; I4: only an
# eligible, unreleased rebuild of the current journal version counts; I5: an unreadable
# report is never replaced and counts nothing.

POINTS = ("during_rebuild", "before_failure_commit", "publish_fails", "before_unrecoverable_commit",
          "after_publish")
EVENTS = ("release", "append", "corrupt_report", "unreadable_report", "cli_publishes", "metadata_save_fails")


def _inject(directory, event, monkeypatch):
    if event == "release":
        set_kept(directory, False)  # POST /keep {"keep": false}
    elif event == "append":
        with open(directory / "evidence.jsonl", "ab") as stream:
            stream.write(b"\n")
        os.utime(directory / "evidence.jsonl", ns=(1, 1))
    elif event == "corrupt_report":
        (directory / "report.json").write_text("{")
    elif event == "unreadable_report":
        (directory / "report.json").write_text("{")
        (directory / "report.json").chmod(0)
    elif event == "cli_publishes":
        (directory / "report.json").write_bytes(_report_bytes("valid", directory))
    elif event == "metadata_save_fails":
        real = storage._write_metadata

        def full(path, values):
            monkeypatch.setattr(storage, "_write_metadata", real)
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(storage, "_write_metadata", full)


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("event", EVENTS)
@pytest.mark.parametrize("point", POINTS)
@pytest.mark.parametrize("attempts", [0, 4])
async def test_interleaving_matrix(tmp_path, monkeypatch, restore_modes, point, event, attempts):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path, attempts=attempts or None)
    (directory / "summary.json").write_text(json.dumps({"error": "summary text"}))
    original_recover, original_write = web.recover_evidence, web.write_report

    def recover(path, *args, **kwargs):
        recovered = original_recover(path, *args, **kwargs)
        if point == "during_rebuild":
            _inject(directory, event, monkeypatch)
        elif point == "before_failure_commit":
            _inject(directory, event, monkeypatch)
            raise OSError(errno.EIO, "Input/output error")
        elif point == "before_unrecoverable_commit":
            _inject(directory, event, monkeypatch)
            return None
        return recovered

    def write(*args, **kwargs):
        if point == "publish_fails":
            _inject(directory, event, monkeypatch)
            raise OSError(errno.ENOSPC, "No space left on device")
        path = original_write(*args, **kwargs)
        if point == "after_publish":
            _inject(directory, event, monkeypatch)
        return path

    monkeypatch.setattr(web, "recover_evidence", recover)
    monkeypatch.setattr(web, "write_report", write)
    before = meta_of(directory)
    async with served(tmp_path):
        pass
    meta = meta_of(directory)
    counted = storage.recovery_attempts(meta) - attempts
    if event == "unreadable_report":
        directory.joinpath("report.json").chmod(0o600)
    failure_path = point in ("before_failure_commit", "publish_fails")
    untouched = all(meta.get(key) == before.get(key) for key in (
        "state", "error_kind", "error_id", "recovery_attempts", "recovery_retry_at"))
    if point == "after_publish":
        # The derived commit and summary.json removal are tied to the report read after
        # publishing: made only while report.json is still that valid report.
        owns = event in ("release", "append", "cli_publishes")
        assert counted <= 0
        assert (directory / "summary.json").exists() is not (owns or event == "metadata_save_fails"), meta
        if owns:
            assert meta.get("state") in states.RUN_TERMINAL_STATES and meta.get("error_kind") is None, meta
            assert "recovery_attempts" not in meta and meta.get("report_identity") == storage.report_identity(
                directory / "report.json")
        else:
            # The metadata commit failed, or report.json changed since: no derived commit.
            assert all(meta.get(key) == before.get(key) for key in (
                "state", "recovery_attempts", "recovery_retry_at")), meta
        return
    if event == "corrupt_report" and failure_path:
        # The selection still holds: exactly one attempt counts; the fifth gives up.
        assert counted == 1, meta
        assert meta.get("error_kind") == states.ERROR_KIND_RECOVERY_FAILED
        assert meta.get("state") == (states.RUN_ERROR if attempts == 4 else states.RUN_INTERRUPTED), meta
        assert storage.run_recovery(directory, meta)["state"] == ("given_up" if attempts == 4 else "retrying")
        return
    if event == "corrupt_report" and point == "before_unrecoverable_commit":
        assert meta.get("state") == states.RUN_ERROR and "recovery_attempts" not in meta, meta
        assert meta.get("error_kind") == states.ERROR_KIND_RECOVERY_FAILED
        return
    if event == "corrupt_report" or event == "metadata_save_fails" and point == "during_rebuild":
        # Still eligible when the report is published (a failed latency-summary save is
        # only a warning): recovered, nothing counted.
        assert counted <= 0 and storage.run_recovery(directory, meta) == NONE, meta
        assert isinstance(storage.report_facts(directory / "report.json"), storage.ReportFacts)
        return
    if event == "metadata_save_fails":
        # The commit itself could not be saved: nothing changed, the journal stays.
        assert counted == 0 and untouched, meta
        assert (directory / "evidence.jsonl").exists() and not (directory / "report.json").exists()
        return
    if event == "cli_publishes":
        # I8: the CLI's report stays; the sweep adopts it and never counts.
        assert counted <= 0, meta
        assert (directory / "report.json").read_bytes() == _report_bytes("valid", directory)
        assert storage.run_recovery(directory, meta) == NONE
        return
    # release, append, unreadable_report: the selection no longer holds, so nothing is
    # written or counted and the journal is never consumed (I3/I4/I5).
    assert counted == 0 and untouched, (point, event, meta)
    assert (directory / "evidence.jsonl").exists()
    assert storage.report_facts(directory / "report.json") is None  # I5: never replaced
    if event == "release":
        assert storage.run_recovery(directory, meta) == NONE
        with open(directory / "evidence.jsonl", "ab") as stream:  # new evidence: protected again
            stream.write(b"\n")
        assert storage.run_recovery(directory, meta_of(directory))["attempts"] == attempts


# 4752285793 exactly: four failures, the fifth rebuild paused, the journal released, its read
# fails with EIO. Nothing is counted; appending afterwards restores retrying with 4 attempts.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_released_rebuild_never_uses_the_last_retry(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path, attempts=4)

    def released_then_eio(path, *args, **kwargs):
        set_kept(path, False)
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(web, "recover_evidence", released_then_eio)
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"] == NONE and detail["state"] == states.RUN_INTERRUPTED
    assert storage.recovery_attempts(meta_of(directory)) == 4
    with open(directory / "evidence.jsonl", "ab") as stream:
        stream.write(b"\n")
    assert runs_list(tmp_path, capsys)["recovery"]["state"] == "retrying"
    assert runs_list(tmp_path, capsys)["recovery"]["attempts"] == 4


# 4752285777 exactly: a corrupt readable report protects the journal; made unreadable, it still
# does, and cleanup with keep_latest=0 deletes nothing. A release then records the version.
def test_unreadable_report_keeps_the_journal_protected(tmp_path, capsys, restore_modes):
    directory = interrupted(tmp_path, state=states.RUN_COMPLETED, finished_at="2000-01-01T00:00:01Z")
    (directory / "report.json").write_text('{"run_id": "trunc')
    assert runs_list(tmp_path, capsys)["protected"] is True
    (directory / "report.json").chmod(0)
    row = runs_list(tmp_path, capsys)
    assert row["protected"] is True and row["protected_reason"] == "unrecovered request evidence"
    assert storage.apply_cleanup(tmp_path, ["saved"], keep_latest=0)["deleted"] == []
    assert (directory / "evidence.jsonl").is_file()
    set_kept(directory, False)  # I6: an unknown report is not "owns"
    assert meta_of(directory)["released_evidence"] == storage.evidence_version(directory)
    assert runs_list(tmp_path, capsys)["protected"] is False


# 4752285762 exactly, both orderings: overlapping event polls never leave recovery stuck.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("ordering", ["older_poll_resumes_last", "poll_during_first_read_of_new_revision"])
async def test_overlapping_event_polls(tmp_path, monkeypatch, ordering):
    from tests.test_web import finished, start, successful_runner

    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "run_suite", successful_runner)
    source = interrupted(tmp_path / "source")
    async with served(tmp_path / "runs") as (_, client):
        identifier = await start(client)
        assert (await finished(client, identifier))["state"] == "completed"
        directory = tmp_path / "runs" / identifier
        cursor = (await client.get(f"/api/runs/{identifier}/events")).json()["seq"]
        # The retained journal changes the run's files, so the next poll re-derives.
        (directory / "evidence.jsonl").write_bytes(_historical_journal_bytes(source))
        real = web.run_wire.run_detail
        gate = {"armed": False, "entered": threading.Event(), "release": threading.Event()}

        def paused(*args, **kwargs):
            if kwargs.get("report_content") is False and gate["armed"]:
                gate["armed"] = False
                result = real(*args, **kwargs) if ordering == "older_poll_resumes_last" else None
                gate["entered"].set()
                gate["release"].wait(10)
                return result if result is not None else real(*args, **kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(web.run_wire, "run_detail", paused)
        poll = lambda: client.get(f"/api/runs/{identifier}/events", params={"after": cursor})  # noqa: E731
        if ordering == "poll_during_first_read_of_new_revision":
            (directory / "report.json").write_text('{"run_id": "trunc')
        gate["armed"] = True
        first = asyncio.ensure_future(poll())
        try:
            assert await asyncio.to_thread(gate["entered"].wait, 10)
        except BaseException:
            gate["release"].set()
            raise
        if ordering == "older_poll_resumes_last":
            (directory / "report.json").write_text('{"run_id": "trunc')  # after poll 1 read the valid report
        try:
            second = (await poll()).json()
            detail = (await client.get(f"/api/runs/{identifier}")).json()
        finally:
            gate["release"].set()
            first = (await first).json()
        assert detail["recovery"]["state"] == "given_up"
        assert (second["state"], second["recovery"]) == (detail["state"], detail["recovery"])
        assert first["recovery"]["state"] in ("none", "given_up")
        for _ in range(2):
            events = (await poll()).json()
            assert (events["state"], events["recovery"]) == (detail["state"], detail["recovery"])


# A: the projection is the sweep's whole decision. A renamed or copied folder (its .web.json
# names another folder) is one the server never adopts: every surface reads given_up, the
# sweep never rebuilds it, a release that cannot be recorded errors, and the documented
# manual step (`giraffe report RUN_DIR`) recovers it.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_folder_the_server_never_adopts_reads_given_up(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "recover_evidence", lambda *a, **k: pytest.fail("never adopted, never rebuilt"))
    directory = interrupted(tmp_path)
    directory = directory.rename(tmp_path / "saved-copy")
    given = {"state": "given_up", "attempts": 0, "max_attempts": 5, "retry_at": None}
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client, "saved-copy")
        assert detail["recovery"] == given
        keep = await client.post("/api/runs/saved-copy/keep", json={"keep": False})
    assert keep.status_code == 409 and "giraffe report" in keep.json()["detail"]
    assert "released_evidence" not in meta_of(directory)
    with pytest.raises(ValueError):
        set_kept(directory, False)
    assert runs_list(tmp_path, capsys)["recovery"] == given
    assert main(["report", str(directory), "--summary-md", str(tmp_path / "summary.md")]) == 0
    assert isinstance(storage.report_facts(directory / "report.json"), storage.ReportFacts)
    assert runs_list(tmp_path, capsys)["recovery"] == NONE


# A: a journal that cannot be read settles by one rule, whether or not its probe is cached:
# each sweep's failed read counts as an attempt, backing off, then given_up at the cap.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("warm", [False, True])
async def test_unreadable_journal_settles_at_the_cap(tmp_path, monkeypatch, restore_modes, warm):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path)
    storage._journal_probes.clear()
    if warm:
        assert storage.journal_intact(directory)  # a listing probed it while it was readable
    (directory / "evidence.jsonl").chmod(0)
    with pytest.raises(storage.JournalUnreadableError):
        storage.journal_intact(directory)  # opened every call, never answered from the cache
    seen = []
    for attempt in range(1, states.RECOVERY_MAX_ATTEMPTS + 2):
        async with served(tmp_path) as (_, client):
            detail = await surfaces(client)
        seen.append((detail["recovery"]["state"], detail["recovery"]["attempts"]))
        update_metadata(directory, {"recovery_retry_at": 1.0})  # the backoff elapsed
    assert seen == [("retrying", n) for n in range(1, 5)] + [("given_up", 5)] * 2, seen
    meta = meta_of(directory)
    assert meta["state"] == states.RUN_ERROR and meta["error_kind"] == states.ERROR_KIND_RECOVERY_FAILED
    assert (directory / "evidence.jsonl").exists()
    assert storage.storage_summary(tmp_path, limits={})["runs"][0]["protected"] is True  # I1: J unknown


# F4: an explicit release names the unreadable journal's stat revision. A saved report
# cannot prove its generation/length still matches a journal whose header cannot be read.
@pytest.mark.parametrize("case", ["released", "valid_report"])
def test_unreadable_journal_requires_release_before_cleanup(tmp_path, restore_modes, case):
    directory = interrupted(tmp_path)
    if case == "released":
        set_kept(directory, False)
    else:
        (directory / "report.json").write_bytes(_report_bytes("valid", directory))
    (directory / "evidence.jsonl").chmod(0)
    row = storage.storage_summary(tmp_path, limits={})["runs"][0]
    assert row["recovery"] == NONE
    assert row["protected"] is (case != "released")
    deleted = storage.apply_cleanup(tmp_path, ["saved"], keep_latest=0)["deleted"]
    assert deleted == (["saved"] if case == "released" else [])


# B/F2: the token covers attempts and retry_at. A second server sharing the runs directory
# that records this journal version's failure first leaves this sweep's failure uncounted.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_concurrent_sweeper_never_double_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path)
    retry_at = time.time() + 30

    def other_sweeper_then_fail(path, *args, **kwargs):
        update_metadata(path, {"recovery_attempts": 1, "recovery_retry_at": retry_at,
                               "error_kind": states.ERROR_KIND_RECOVERY_FAILED, "error_id": "other001",
                               "error": "Recovery failed: OSError (attempt 1/5). [error other001]"})
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(web, "recover_evidence", other_sweeper_then_fail)
    async with served(tmp_path):
        pass
    meta = meta_of(directory)
    assert storage.recovery_attempts(meta) == 1 and meta["recovery_retry_at"] == retry_at
    assert meta["error_id"] == "other001"


# B/F3: when the act-time check itself cannot read, the selection does not hold: nothing is
# written and nothing is counted.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_check_that_cannot_read_writes_and_counts_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path)
    armed = {"on": False}
    real_projection, real_recover = storage.run_recovery, web.recover_evidence

    def projection(*args, **kwargs):
        if armed["on"]:
            armed["on"] = False
            raise OSError(errno.EIO, "Input/output error")  # e.g. a stat inside the publish check
        return real_projection(*args, **kwargs)

    def recover(*args, **kwargs):
        armed["on"] = True  # the next check is the publish's
        return real_recover(*args, **kwargs)

    monkeypatch.setattr(storage, "run_recovery", projection)
    monkeypatch.setattr(web, "recover_evidence", recover)
    async with served(tmp_path):
        pass
    meta = meta_of(directory)
    assert storage.recovery_attempts(meta) == 0 and "error_kind" not in meta, meta
    assert not (directory / "report.json").exists() and (directory / "evidence.jsonl").exists()


# B/F3: the same when the check as a whole raises (any OSError it lets escape).
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_check_that_raises_counts_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path)
    real = storage.selection_holds
    calls = {"n": 0}

    def flaky(selection):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(errno.EIO, "Input/output error")  # the publish's check
        return real(selection)

    monkeypatch.setattr(storage, "selection_holds", flaky)
    async with served(tmp_path):
        pass
    assert calls["n"] >= 1 and storage.recovery_attempts(meta_of(directory)) == 0
    assert not (directory / "report.json").exists() and (directory / "evidence.jsonl").exists()


# B: a derived commit re-establishes the report it was computed from under the run lock.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_saved_report_commit_backs_off_when_the_report_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = interrupted(tmp_path, attempts=2)
    (directory / "report.json").write_bytes(_report_bytes("valid", directory))
    (directory / "summary.json").write_text(json.dumps({"error": "summary text"}))
    real = storage.validated_report_identity

    def corrupt_meanwhile(path, facts):
        identity = real(path, facts)
        Path(path).write_text("{")  # after the sweep read it, before its commit
        return identity

    monkeypatch.setattr(web, "validated_report_identity", corrupt_meanwhile)
    async with served(tmp_path):
        pass
    meta = meta_of(directory)
    assert storage.recovery_attempts(meta) == 2 and "report_identity" not in meta, meta
    assert (directory / "summary.json").exists()


# D: a report.json Giraffe wrote or validated, unchanged since, is never parsed again by
# listing, storage or cleanup, in any later process.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_listing_trusts_a_validated_report_without_parsing(tmp_path, monkeypatch, capsys):
    from giraffe import models

    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    for index in range(3):
        directory = tmp_path / f"run{index}"
        journal(directory, {"state": states.RUN_COMPLETED, "finished_at": "2000-01-01T00:00:01Z"})
        (directory / "report.json").write_bytes(_report_bytes("valid", directory))  # not written by Giraffe
    calls = []
    original = models.RunReport.model_validate_json
    monkeypatch.setattr(models.RunReport, "model_validate_json",
                        lambda text, *a, **k: calls.append(1) or original(text, *a, **k))

    def parses(command):
        storage.report_facts.cache_clear()  # a fresh process
        calls.clear()
        capsys.readouterr()
        json_output = [] if command[0] == "cleanup" else ["--output-format", "json"]
        assert main([*command, "--runs-dir", str(tmp_path), *json_output]) == 0
        capsys.readouterr()
        return len(calls)

    assert parses(["runs", "list"]) == 3  # no recorded identity: parsed
    storage.report_facts.cache_clear()
    async with served(tmp_path):
        pass  # the sweep validates each report and records its identity
    for command in (["runs", "list"], ["storage"], ["cleanup", "--older-than", "0"]):
        assert parses(command) == 0, command
    (tmp_path / "run0" / "report.json").write_text("{")
    assert parses(["runs", "list"]) == 1  # a changed report is parsed again
    rows = {row["id"]: row for row in storage.storage_summary(tmp_path, limits={})["runs"]}
    assert rows["run0"]["protected"] is True and rows["run1"]["protected"] is False


@pytest.mark.realtime(reason="real CLI runs against a FakeEndpoint HTTP server thread")
def test_cli_run_records_report_identity_so_listings_never_parse(tmp_path, monkeypatch, capsys):
    """A finished CLI run records the identity of its report.json in its final .web.json write,
    so a fresh `runs list` / `storage` / `cleanup` never parses it, even beside a kept journal
    (scale-down runs keep it)."""
    from giraffe import models
    from tests.fake_endpoint import FakeEndpoint

    with FakeEndpoint() as endpoint:
        for index in range(3):
            directory = tmp_path / f"run{index}"
            # Untimed checks only: a runner stall must not turn the run inconclusive.
            assert main(["run", "--url", endpoint.url, "--model", "fake-model", "--checks", "access,serving,correctness",
                         "--output", str(directory)]) == 0
            assert meta_of(directory)["report_identity"] == storage.report_identity(directory / "report.json")
            kept = tmp_path / f"journal{index}"
            journal(kept, {})
            (directory / "evidence.jsonl").write_bytes(_historical_journal_bytes(kept))
    capsys.readouterr()
    calls = []
    original = models.RunReport.model_validate_json
    monkeypatch.setattr(models.RunReport, "model_validate_json",
                        lambda text, *a, **k: calls.append(1) or original(text, *a, **k))
    for command in (["runs", "list", "--output-format", "json"], ["storage", "--output-format", "json"],
                    ["cleanup", "--older-than", "0"]):
        storage.report_facts.cache_clear()  # a fresh process
        calls.clear()
        assert main([*command, "--runs-dir", str(tmp_path)]) == 0
        capsys.readouterr()
        assert calls == [], command


def test_legacy_report_identity_is_revalidated(tmp_path):
    path = tmp_path / "report.json"
    path.write_text("{}")
    info = path.stat()
    # Previous versions persisted only these four fields. A matching legacy identity
    # cannot establish that the current bytes passed validation.
    legacy = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
    assert storage.report_ownership(tmp_path, meta={"report_identity": legacy}) == storage.REPORT_NOT_OWNS


def test_recorded_identity_never_makes_an_unreadable_report_owner(tmp_path):
    directory = tmp_path / "saved"
    journal(directory, {"state": states.RUN_COMPLETED, "finished_at": "2000-01-01T00:00:01Z"})
    (directory / "report.json").write_bytes(_report_bytes("valid", directory))
    update_metadata(directory, {"report_identity": storage.report_identity(directory / "report.json")})
    storage.report_facts.cache_clear()
    assert storage.report_ownership(directory, meta=meta_of(directory)) == storage.REPORT_OWNS
    (directory / "report.json").chmod(0)  # unreadable now: unknown even with a matching identity
    try:
        assert storage.report_ownership(directory, meta=meta_of(directory)) == storage.REPORT_UNKNOWN
    finally:
        (directory / "report.json").chmod(0o600)


# C2: polls of a terminal in-memory feed with an unchanged report never parse it.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("retained", [False, True])
async def test_terminal_feed_polls_never_parse_an_unchanged_report(tmp_path, monkeypatch, retained):
    from giraffe import models
    from tests.test_web import finished, start, successful_runner

    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "run_suite", successful_runner)
    monkeypatch.setattr(web, "_REPORT_CACHE_BYTES", 0)
    source = interrupted(tmp_path / "source")
    async with served(tmp_path / "runs") as (_, client):
        identifier = await start(client)
        assert (await finished(client, identifier))["state"] == "completed"
        if retained:
            (tmp_path / "runs" / identifier / "evidence.jsonl").write_bytes(_historical_journal_bytes(source))
        await client.get(f"/api/runs/{identifier}/events")  # warm
        calls = []
        original = models.RunReport.model_validate_json
        monkeypatch.setattr(models.RunReport, "model_validate_json",
                            lambda data, *a, **k: calls.append(1) or original(data, *a, **k))
        for _ in range(5):
            assert (await client.get(f"/api/runs/{identifier}/events")).json()["state"] == "completed"
        assert calls == []


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("invalid_fields", [None, {"observations": None},
                                           {"schema_version": "future", "manifest": None}],
                         ids=["missing-start", "null-observations", "unsupported-schema"])
async def test_terminal_feed_tracks_schema_invalid_and_repaired_report(tmp_path, monkeypatch, invalid_fields):
    from giraffe import models
    from tests.test_web import finished, start, successful_runner

    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "run_suite", successful_runner)
    async with served(tmp_path) as (_, client):
        identifier = await start(client)
        assert (await finished(client, identifier))["state"] == "completed"
        path = tmp_path / identifier / "report.json"
        original = path.read_bytes()
        url = f"/api/runs/{identifier}"
        assert (await client.get(f"{url}/events")).json()["state"] == "completed"
        if invalid_fields is None:
            # An in-place edit can preserve inode, size and even mtime. On POSIX its
            # change time still invalidates both the compact fields and the schema verdict.
            before = path.stat()
            path.write_bytes(original.replace(b'"started_at"', b'"ignored_at"', 1))
            if os.name == "posix":
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        else:
            path.write_text(json.dumps(json.loads(original) | invalid_fields))

        async def check_revision(expected):
            first = (await client.get(f"{url}/events")).json()
            detail = (await client.get(url)).json()
            assert first["state"] == detail["state"] == expected
            assert first["error"] == detail["error"]
            # Further polls keep the same cursor and never parse this revision again.
            with monkeypatch.context() as patch:
                patch.setattr(models.RunReport, "model_validate_json",
                              lambda *a, **k: pytest.fail("reparsed an unchanged report"))
                again = (await client.get(f"{url}/events", params={"after": first["seq"]})).json()
            assert (again["state"], again["seq"], again["events"]) == (expected, first["seq"], [])
            return first["seq"]

        failed_seq = await check_revision("error")
        path.write_bytes(original)
        assert await check_revision("completed") > failed_seq


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_terminal_feed_validation_error_uses_last_unstable_snapshot(tmp_path, monkeypatch):
    from copy import deepcopy
    from tests.test_web import finished, start, successful_runner

    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "run_suite", successful_runner)
    async with served(tmp_path) as (app, client):
        identifier = await start(client)
        assert (await finished(client, identifier))["state"] == "completed"
        url = f"/api/runs/{identifier}"
        await client.get(f"{url}/events")
        path = tmp_path / identifier / "report.json"
        original = path.read_bytes()
        invalid = json.loads(original)
        del invalid["started_at"]
        path.write_text(json.dumps(invalid))
        feed = closure_value(app, "feeds")[identifier]
        before = deepcopy({key: value for key, value in feed.items() if key not in {"changed", "slot_invariant_log"}})
        changed = feed["changed"].is_set()
        revisions = closure_value(app, "metadata_revisions")
        lock = closure_value(app, "metadata_lock")
        real = web.run_wire.run_detail
        reads = []

        def read_then_change(*args, **kwargs):
            detail = real(*args, **kwargs)
            if kwargs.get("report_content") is False:
                reads.append(detail)
                with lock:
                    revisions[identifier] += 1
            return detail

        with monkeypatch.context() as patch:
            patch.setattr(web.run_wire, "run_detail", read_then_change)
            events = (await client.get(f"{url}/events", params={"after": before["seq"]})).json()
        assert len(reads) == 3
        assert {key: value for key, value in feed.items() if key not in {"changed", "slot_invariant_log"}} == before
        assert feed["changed"].is_set() == changed
        assert events["seq"] == before["seq"] and events["events"] == []
        assert events["state"] == "error"
        assert events["error"] == reads[-1]["error"] == "Saved report is unreadable."
        for key in ("recovery", "error_id", "abort_reason", "stop_kind"):
            assert events[key] == reads[-1].get(key)

        # A stable poll can publish the invalid state, then a repaired report clears it.
        stable = (await client.get(f"{url}/events")).json()
        assert stable["state"] == feed["state"] == "error"
        assert stable["error"] == feed["meta"]["error"] == events["error"]
        assert stable["seq"] > before["seq"]
        path.write_bytes(original)
        repaired = (await client.get(f"{url}/events")).json()
        assert repaired["state"] == feed["state"] == "completed"
        assert repaired["error"] is feed["meta"]["error"] is None
        assert repaired["seq"] > stable["seq"]


async def _completed_feed_with_journal(tmp_path, client):
    from tests.test_web import finished, start

    source = interrupted(tmp_path / "source")
    identifier = await start(client)
    assert (await finished(client, identifier))["state"] == "completed"
    directory = tmp_path / "runs" / identifier
    (directory / "evidence.jsonl").write_bytes(_historical_journal_bytes(source))
    return identifier, directory


# C (I7): report.json changes inside a paused poll's read. The poll answers one consistent
# (state, recovery) pair, the newer one, never a mix and never the superseded read.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_events_poll_answers_one_snapshot_when_files_change_mid_read(tmp_path, monkeypatch):
    from tests.test_web import successful_runner

    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "run_suite", successful_runner)
    async with served(tmp_path / "runs") as (_, client):
        identifier, directory = await _completed_feed_with_journal(tmp_path, client)
        assert (await client.get(f"/api/runs/{identifier}/events")).json()["recovery"] == NONE
        real = web.run_wire.run_detail
        changed = {"done": False}

        def read_then_change(*args, **kwargs):
            result = real(*args, **kwargs)
            if kwargs.get("report_content") is False and not changed["done"]:
                changed["done"] = True
                (directory / "report.json").write_text('{"run_id": "trunc')  # after this read
            return result

        monkeypatch.setattr(web.run_wire, "run_detail", read_then_change)
        events = (await client.get(f"/api/runs/{identifier}/events")).json()
        monkeypatch.setattr(web.run_wire, "run_detail", real)
        detail = (await client.get(f"/api/runs/{identifier}")).json()
    assert changed["done"] and detail["recovery"]["state"] == "given_up"
    assert (events["state"], events["recovery"]) == (detail["state"], detail["recovery"])
    assert events["recoverable"] is False and events["terminal"] is True


# C (I7): when no read is stable (the files keep changing), the poll answers the last read's
# pair from one snapshot and stores nothing; never NO_RECOVERY by default.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_events_poll_under_constant_churn_answers_the_last_read(tmp_path, monkeypatch):
    from tests.test_web import successful_runner

    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    monkeypatch.setattr(web, "run_suite", successful_runner)
    async with served(tmp_path / "runs") as (_, client):
        identifier, directory = await _completed_feed_with_journal(tmp_path, client)
        (directory / "report.json").write_text('{"run_id": "trunc')
        detail = (await client.get(f"/api/runs/{identifier}")).json()
        assert detail["recovery"]["state"] == "given_up"
        real = web._file_revision
        counter = {"n": 0}

        def churn(path):
            value = real(path)
            if path.name == "report.json":
                counter["n"] += 1
                return (*value[:3], counter["n"])
            return value

        monkeypatch.setattr(web, "_file_revision", churn)
        events = (await client.get(f"/api/runs/{identifier}/events")).json()
        assert counter["n"] >= 6  # three unstable reads
    assert (events["state"], events["recovery"]) == (detail["state"], detail["recovery"])


# One storage row shape: a run whose files cannot be read gets the same keys as every
# other row (recovery included), so `giraffe runs list`/`storage`/`cleanup` and
# /api/storage still list the remaining runs instead of failing on that row.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("error", [OSError(errno.EIO, "I/O error"), ValueError("bad"), TypeError("bad"),
                                   RecursionError("deep")])
async def test_unreadable_run_row_has_the_same_shape_and_the_rest_still_list(tmp_path, monkeypatch, capsys, error):
    good, bad = tmp_path / "good-run", tmp_path / "bad-run"
    journal(good, {"state": states.RUN_INTERRUPTED, "finished_at": "2000-01-01T00:00:01Z"})
    journal(bad, {"state": states.RUN_INTERRUPTED, "finished_at": "2000-01-01T00:00:01Z"})
    real_run = storage._run

    def failing_run(directory, *args, **kwargs):
        if directory.name == "bad-run":
            raise error
        return real_run(directory, *args, **kwargs)

    monkeypatch.setattr(storage, "_run", failing_run)
    rows = {row["id"]: row for row in storage.storage_summary(tmp_path, limits={})["runs"]}
    assert rows.keys() == {"good-run", "bad-run"} and rows["bad-run"].keys() == rows["good-run"].keys()
    assert rows["bad-run"]["recovery"] == storage.NO_RECOVERY and rows["bad-run"]["protected"] is True
    assert rows["good-run"]["recovery"]["state"] == states.RECOVERY_PENDING
    for command in (["runs", "list"], ["runs", "list", "--output-format", "json"], ["storage"],
                    ["storage", "--output-format", "json"], ["cleanup", "--older-than", "0"]):
        capsys.readouterr()
        assert main([*command, "--runs-dir", str(tmp_path)]) == 0, command
        out = capsys.readouterr().out
        assert "good-run" in out and "bad-run" in out, (command, out)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    for directory in (good, bad):  # a valid report owns each journal: the startup sweep has nothing to do
        (directory / "report.json").write_bytes(_report_bytes("valid", directory))
    async with served(tmp_path) as (app, client):
        # A status the server could not save for that run: the recompute never fails the listing.
        closure_value(app, "unsaved_metadata")["bad-run"] = meta_of(bad)
        disk = {row["id"]: row for row in (await client.get("/api/storage")).json()["runs"]}
        history = {row["id"]: row for row in (await client.get("/api/runs")).json()["runs"]}
    assert disk["bad-run"].keys() == disk["good-run"].keys() and disk["bad-run"]["recovery"] == storage.NO_RECOVERY
    assert disk["good-run"]["recovery"] == history["good-run"]["recovery"]


# The metadata committed after a rebuild is published comes from the report the commit's
# token names (report_identity), never from the rebuilt object: a report another
# publisher put in place meanwhile is not recorded under the rebuild's run ID.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_post_publish_metadata_matches_the_report_on_disk(tmp_path, monkeypatch):
    directory = interrupted(tmp_path)
    real_publish = web.publish_recovered_report

    def publish_then_replaced(path, *args, **kwargs):
        published = real_publish(path, *args, **kwargs)
        replacement = json.loads(_report_bytes("valid", Path(path)))
        replacement["run_id"] = "replacement-run"
        (Path(path) / "report.json").write_text(json.dumps(replacement))  # another publisher wins
        return published

    monkeypatch.setattr(web, "publish_recovered_report", publish_then_replaced)
    async with served(tmp_path):
        pass
    meta = meta_of(directory)
    on_disk = json.loads((directory / "report.json").read_text())
    assert on_disk["run_id"] == "replacement-run"
    assert meta.get("run_id") in (None, "replacement-run"), meta
    if "report_identity" in meta:
        assert meta["report_identity"] == storage.report_identity(directory / "report.json")
        assert meta["run_id"] == "replacement-run", meta


def test_saved_failure_summary_protects_evidence_when_the_final_status_write_failed(tmp_path, monkeypatch):
    """The summary was saved but the report_unsaved status was not: the summary still protects."""
    from giraffe import reporting
    from giraffe.evidence import EvidenceWriter
    from tests.test_report_write_failures import tiny_report

    directory = tmp_path / "saved"
    older = tiny_report()
    older.run_id = "old"
    report_path = reporting.write_report(older, directory)
    original = report_path.read_bytes()
    write_metadata(directory, {"id": directory.name, "state": states.RUN_RUNNING, "owner_host": "other-host",
                               "heartbeat_at": "2000-01-01T00:00:00Z"})
    failed = tiny_report()
    failed.run_id = "new"
    failed.requests[0].id = "new-answer"
    writer = EvidenceWriter(directory, failed.manifest, started_at=failed.started_at)
    writer.record_finished(failed.requests[0])
    writer.close()
    replace = Path.replace

    def no_space(path, target):
        if target == report_path:
            raise OSError(errno.ENOSPC, "full")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", no_space)
        with pytest.raises(reporting.ReportWriteError) as error:
            reporting.write_report(failed, directory)
        reporting.save_failure_summary(failed, directory, error.value)
    meta = storage.read_metadata(directory)
    assert meta.get("error_kind") is None  # the final status write never happened
    assert not storage.cleanup_plan(tmp_path, keep_latest=0)["candidates"]
    assert storage.run_recovery(directory, meta)["state"] == "given_up"
    assert report_path.read_bytes() == original


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("recover_with,missing,foreign_schema", [
    ("cli", None, False), ("cli", "metadata", False), ("sweep", "summary", False), ("sweep", "summary", True),
])
async def test_failed_export_preserves_previous_report_and_protects_new_evidence(
        tmp_path, monkeypatch, capsys, recover_with, missing, foreign_schema):
    from giraffe import reporting
    from giraffe.evidence import EvidenceWriter
    from giraffe.report_html import write_report_html
    from tests.test_report_write_failures import tiny_report

    directory = tmp_path / "saved"
    older = tiny_report()
    older.run_id = "old"
    report_path = reporting.write_report(older, directory)
    page = write_report_html(directory).path
    if foreign_schema:
        value = json.loads(report_path.read_bytes())
        value["schema_version"] = "5"
        report_path.write_text(json.dumps(value))
    original_json, original_html = report_path.read_bytes(), page.read_bytes()
    old_identity = storage.report_identity(report_path)

    failed = tiny_report()
    failed.run_id = "new"
    failed.requests[0].id = "new-answer"
    writer = EvidenceWriter(directory, failed.manifest, started_at=failed.started_at)
    writer.record_finished(failed.requests[0])
    writer.close()
    replace = Path.replace

    def no_space(path, target):
        if target == report_path or (missing == "summary" and target.name == "summary.json"):
            raise OSError(errno.ENOSPC, "full")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", no_space)
        with pytest.raises(reporting.ReportWriteError) as error:
            reporting.write_report(failed, directory)
        message = reporting.save_failure_summary(failed, directory, error.value)
    meta = update_metadata(directory, {"id": directory.name, "state": states.RUN_ERROR,
                           "error_kind": states.ERROR_KIND_REPORT_UNSAVED, "error": message,
                           "run_id": failed.run_id, "report_identity": old_identity})
    if missing == "metadata":
        (directory / ".web.json").unlink()
        meta = {}
    assert "kept for recovery" in message
    assert storage.run_recovery(directory, meta)["state"] == "given_up"
    if missing:
        # A transient read failure of the sole ownership record must never make cleanup eligible.
        marker = directory / ("summary.json" if missing == "metadata" else ".web.json")
        marker.chmod(0)
        try:
            assert not storage.cleanup_plan(tmp_path, keep_latest=0)["candidates"]
            assert storage.reconcile_run_metadata(directory) is None
            async with served(tmp_path) as (_, client):
                assert (await client.get(f"/api/runs/{directory.name}")).status_code == 200
            assert marker.is_file()
        finally:
            marker.chmod(0o600)
    # Touching the older report changes its cached identity without settling the journal.
    info = report_path.stat()
    os.utime(report_path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
    assert storage.run_recovery(directory, meta)["state"] == "given_up"
    plan = storage.cleanup_plan(tmp_path, keep_latest=0)
    assert not plan["candidates"] and plan["protected"][0]["protected_reason"] == "unrecovered request evidence"
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
        assert detail["recovery"]["state"] == "given_up" and detail["report"] is None
        assert detail["error"] == message
    assert main(["report", str(directory), "--summary-md", str(tmp_path / "blocked.md")]) == 4
    assert "Move the existing report.json" in capsys.readouterr().err
    assert report_path.read_bytes() == original_json and page.read_bytes() == original_html
    if recover_with == "cli":
        assert detail["summary"]["run_id"] == failed.run_id
        assert (directory / "summary.json").is_file()
    else:
        assert detail["summary"] is None

    if meta:  # Only a run with lifecycle metadata can be explicitly released.
        set_kept(directory, False)
        assert storage.run_recovery(directory, meta_of(directory)) == NONE
        with (directory / "evidence.jsonl").open("a") as stream:
            stream.write("\n")
        assert runs_list(tmp_path, capsys)["protected_reason"] == "unrecovered request evidence"
    report_path.rename(tmp_path / "old.json")
    page.rename(tmp_path / "old.html")
    if meta:
        assert storage.run_recovery(directory, meta_of(directory))["state"] == "pending"
    if recover_with == "cli":
        assert main(["report", str(directory), "--summary-md", str(tmp_path / "recovered.md")]) == 0
    async with served(tmp_path) as (_, client):
        detail = await surfaces(client)
    assert detail["recovery"] == NONE
    assert detail["report"]["run_id"] == failed.run_id
    assert [row["id"] for row in detail["report"]["requests"]] == ["new-answer"]
    assert not (directory / "summary.json").exists()
    assert (tmp_path / "old.json").read_bytes() == original_json
    assert (tmp_path / "old.html").read_bytes() == original_html


@pytest.mark.parametrize("placement", ["existing", "restored after start", "copied folder", "existing legacy journal"])
def test_occupied_report_is_known_before_disk_fills(tmp_path, monkeypatch, placement):
    from giraffe import reporting
    from giraffe.evidence import EvidenceWriter, recover_evidence
    from tests.test_report_write_failures import tiny_report

    directory = tmp_path / "saved"
    older = tiny_report()
    older.run_id = directory.name  # A prior manual recovery may already have the folder ID.
    directory.mkdir()
    restore = placement in ("restored after start", "existing legacy journal")
    source = reporting.write_report(older, tmp_path / "backup" if restore else directory)
    if placement == "existing legacy journal":
        (directory / "evidence.jsonl").write_text('{"type":"header","run_id":"legacy"}\n')
    report_path = directory / "report.json"
    old_bytes = source.read_bytes()
    meta = update_metadata(directory, {"id": directory.name, "state": states.RUN_RUNNING,
                           "owner_host": "other-host", "heartbeat_at": "2000-01-01T00:00:00Z"})
    newer = tiny_report()
    newer.run_id = "new"
    newer.requests[0].id = "new-answer"
    writer = EvidenceWriter(directory, newer.manifest, started_at=newer.started_at)
    writer.record_finished(newer.requests[0])
    writer.close()
    journal = directory / "evidence.jsonl"
    evidence = journal.read_bytes()
    if restore:
        shutil.copyfile(source, report_path)

    def full(source, target):
        raise OSError(errno.ENOSPC, "full")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", full)
        with pytest.raises(reporting.ReportWriteError) as error:
            reporting.write_report(newer, directory)
        assert "no summary could be saved" in reporting.save_failure_summary(newer, directory, error.value)
        with pytest.raises(OSError, match="full"):
            update_metadata(directory, {"state": states.RUN_ERROR, "error_kind": states.ERROR_KIND_REPORT_UNSAVED,
                                        "run_id": newer.run_id})
    assert not (directory / "summary.json").exists() and meta_of(directory) == meta
    if placement == "copied folder":
        directory = shutil.copytree(directory, tmp_path / "copies" / directory.name)
        journal, report_path = directory / "evidence.jsonl", directory / "report.json"
    report_path.touch()
    assert storage.run_recovery(directory, meta)["state"] == "given_up"
    assert directory.name not in {row["id"] for row in storage.cleanup_plan(directory.parent, keep_latest=0)["candidates"]}
    storage.apply_cleanup(directory.parent, [directory.name], keep_latest=0)
    assert report_path.read_bytes() == old_bytes and journal.read_bytes() == evidence

    # Free the destination, then recover. Keeping this journal after publication is safe.
    report_path.rename(tmp_path / "old.json")
    recovered = recover_evidence(directory, meta)
    assert [request.id for request in recovered.requests] == ["new-answer"]
    assert storage.publish_recovered_report(directory, recovered, preserve_evidence=True)
    assert storage.run_recovery(directory, meta) == NONE


def test_copy_of_old_format_failed_folder_retains_existing_report_origin(tmp_path):
    from giraffe import reporting
    from tests.test_report_write_failures import tiny_report

    directory = tmp_path / "older"
    path = reporting.write_report(tiny_report(), directory)
    journal = directory / "evidence.jsonl"
    journal.write_text('{"type":"header","run_id":"unpublished"}\n')
    # The previous release stored a fingerprint of the displaced report and local inode identities.
    with journal.open("rb") as stream:
        storage.record_evidence_origin(directory, stream.fileno())
    copied = shutil.copytree(directory, tmp_path / "copy")
    assert path.stat().st_ino != (copied / "report.json").stat().st_ino
    assert storage.report_ownership(copied) == storage.REPORT_CONFLICT
    (copied / storage.EVIDENCE_ORIGIN).unlink()
    # Settled historical runs without an origin or portable generation retain their legacy semantics.
    assert storage.report_ownership(copied) == storage.REPORT_OWNS


def test_new_writer_on_retained_journal_remembers_the_report_already_there(tmp_path):
    from giraffe import reporting
    from giraffe.evidence import EvidenceWriter, recover_evidence
    from tests.test_report_write_failures import tiny_report

    directory = tmp_path / "saved"
    report = tiny_report()
    writer = EvidenceWriter(directory)
    writer.record_finished(report.requests[0])
    writer.close()
    report.journal_coverage = writer.coverage
    path = reporting.write_report(report, directory, preserve_evidence=True)
    assert not (directory / storage.EVIDENCE_ORIGIN).exists()
    assert storage.report_ownership(directory) == storage.REPORT_OWNS

    writer = EvidenceWriter(directory)
    writer.close()
    assert storage.report_ownership(directory) == storage.REPORT_CONFLICT
    # Copying the former report back changes the directory entry, but still leaves the journal unpublished.
    copied = tmp_path / "copy"
    copied.write_bytes(path.read_bytes())
    with path.open("ab") as stream:
        stream.write(b"\n")
    assert storage.report_ownership(directory) == storage.REPORT_CONFLICT
    copied.replace(path)
    assert storage.report_ownership(directory) == storage.REPORT_CONFLICT

    reporting.write_report(report, directory)
    assert (directory / "evidence.jsonl").exists()
    assert storage.report_ownership(directory) == storage.REPORT_CONFLICT
    recovered = recover_evidence(directory, {})
    reporting.write_report(recovered, directory, preserve_evidence=True)
    assert storage.report_ownership(directory) == storage.REPORT_OWNS
    assert not storage._run(directory, None, set(), False)["protected"]


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("publisher", ["web", "cli"])
async def test_final_writer_waits_for_recovery_metadata(tmp_path, monkeypatch, publisher):
    from concurrent.futures import ThreadPoolExecutor

    from giraffe import reporting
    from giraffe.evidence import journal_coverage

    directory = interrupted(tmp_path, attempts=1)
    replacement = report(RunConfig.model_validate(config())).model_copy(update={"run_id": "authoritative"})
    replacement.journal_coverage = journal_coverage(directory)
    commit_started, probed = threading.Event(), threading.Event()
    original_write = storage._write_metadata

    def pause_commit(path, values):
        if values.get("run_id") and not commit_started.is_set():
            commit_started.set()
            assert probed.wait(10)
        original_write(path, values)

    def final_writer():
        assert commit_started.wait(10)
        # Try once without waiting while the recovery commit is paused, then publish
        # normally. A separate thread starts with its own lock context.
        try:
            with storage.run_folder_lock(directory, blocking=False):
                blocked = False
        except storage.FolderBusy:
            blocked = True
        finally:
            probed.set()
        with storage.run_folder_lock(directory):
            before = meta_of(directory)
            recovered_id = json.loads((directory / "report.json").read_text())["run_id"]
            reporting.write_report(replacement, directory)
        return blocked, before, recovered_id

    monkeypatch.setattr(storage, "_write_metadata", pause_commit)
    with ThreadPoolExecutor(max_workers=1) as pool:
        contender = pool.submit(final_writer)
        if publisher == "web":
            async with served(tmp_path):
                pass
        else:
            assert main(["report", str(directory)]) == 0
        blocked, before, recovered_id = contender.result(timeout=10)
    assert blocked and before["run_id"] == recovered_id
    assert not set(states.RUN_RECOVERY_KEYS) & before.keys()
    async with served(tmp_path):  # repair the earlier identity after the authoritative export
        pass
    after = meta_of(directory)
    assert after["run_id"] == replacement.run_id
    assert after["report_identity"] == storage.report_identity(directory / "report.json")
    assert after["state"] == states.RUN_COMPLETED and after.get("abort_reason") is None


def test_cli_reconciles_the_current_report_after_its_read(tmp_path, monkeypatch):
    from giraffe import cli, reporting
    from giraffe.evidence import journal_coverage

    directory = interrupted(tmp_path)
    earlier = report(RunConfig.model_validate(config()))
    earlier.journal_coverage = journal_coverage(directory)
    reporting.write_report(earlier, directory)
    replacement = earlier.model_copy(update={"run_id": "later-writer", "abort_reason": "later stop"})
    original_load = cli.load_report

    def read_then_publish(path):
        loaded = original_load(path)
        reporting.write_report(replacement, directory)
        return loaded

    monkeypatch.setattr(cli, "load_report", read_then_publish)
    assert main(["report", str(directory)]) == 0
    meta = meta_of(directory)
    assert meta["run_id"] == replacement.run_id
    assert meta["abort_reason"] == replacement.abort_reason


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_first_validated_identity_names_the_report_on_disk(tmp_path):
    from giraffe import reporting
    from giraffe.evidence import journal_coverage

    directory = interrupted(tmp_path, run_id="previous")
    current = report(RunConfig.model_validate(config()))
    current.journal_coverage = journal_coverage(directory)
    reporting.write_report(current, directory)
    assert "report_identity" not in meta_of(directory)

    async with served(tmp_path):
        pass
    meta = meta_of(directory)
    assert meta["report_identity"] == storage.report_identity(directory / "report.json")
    assert meta["run_id"] == current.run_id


@pytest.mark.realtime(reason="a separate process probes the report lock during the latency summary write")
def test_final_report_latency_summary_is_published_under_its_report_lock(tmp_path, monkeypatch):
    from giraffe import reporting
    from tests.test_folder_operations import taken_elsewhere

    observed = []
    original_update = reporting.update_metadata

    def update(path, changes):
        if "latency_summary" in changes:
            observed.append(taken_elsewhere(path))
        return original_update(path, changes)

    monkeypatch.setattr(reporting, "update_metadata", update)
    reporting.write_report(report(RunConfig.model_validate(config())), tmp_path)
    assert observed == [True]
