"""#213: one evidence recovery state per run folder, the same on every surface and in the sweep.

Every surface (run detail, history, events, /api/storage, ``giraffe runs list``) and the
server's recovery sweep decide recovery with ``storage.run_recovery`` over one metadata
snapshot. Each reported state's documented next action works.
"""

import asyncio
import json
import time
from datetime import datetime

import pytest

from giraffe import run_wire, states, storage, web
from giraffe.cli import main
from giraffe.storage import set_kept, update_metadata, write_metadata
from tests.test_web_metadata_reconcile import WEB_THREADS_REALTIME, journal, meta_of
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
