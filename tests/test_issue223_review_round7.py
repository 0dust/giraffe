"""PR 239 review round on 39aa082b: run files are read lazily in precedence order (F14).

A valid report.json decides after its retained journal coverage is verified; else an
intact journal; else summary.json; else nothing. An unreadable journal leaves report
ownership unknown, without changing saved metadata or allowing cleanup.
"""

import errno
import itertools
import json
import os
from datetime import datetime, timezone

import httpx
import pytest

from giraffe import cli, states, storage, web
from giraffe.evidence import journal_coverage
from giraffe.models import RunConfig
from giraffe.reporting import write_report
from giraffe.storage import derived_run_metadata, write_metadata
from tests.test_issue223_review_round5 import sweep_of
from tests.test_web import config, report
from tests.test_web_metadata_reconcile import journal, meta_of
from tests.test_web_recovery_review import served

pytestmark = pytest.mark.usefixtures("local_tokenizer")

NOW = "2001-01-01T00:00:00Z"
REPORTS = ("valid", "absent", "invalid", "unreadable", "foreign")
JOURNALS = ("intact", "absent", "invalid", "unreadable")
SUMMARIES = ("valid", "absent", "invalid", "unreadable")
MATRIX = list(itertools.product(REPORTS, JOURNALS, SUMMARIES))


@pytest.fixture(autouse=True)
def fresh_caches():
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()
    yield
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()


def unreadable(monkeypatch, *names):
    """Every read-only open of these run files fails with EIO (transient)."""
    real = os.open

    def flaky(path, flags, *args, **kwargs):
        if not flags & (os.O_WRONLY | os.O_RDWR) and os.path.basename(str(path)) in names:
            raise OSError(errno.EIO, "Input/output error")
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", flaky)


def build(directory, report_case, journal_case, summary_case):
    """A dead `running` run with the given files; returns the file names to make unreadable."""
    directory.mkdir(parents=True)
    if journal_case in ("intact", "unreadable"):
        journal(directory, {})
    elif journal_case == "invalid":
        (directory / "evidence.jsonl").write_text("")
    if report_case in ("valid", "unreadable", "foreign"):
        saved = report(RunConfig.model_validate(config()))
        saved.journal_coverage = journal_coverage(directory)
        write_report(saved, directory, preserve_evidence=True)
        if report_case == "foreign":
            value = json.loads((directory / "report.json").read_text())
            value["schema_version"] = "5"
            (directory / "report.json").write_text(json.dumps(value))
    elif report_case == "invalid":
        (directory / "report.json").write_text('{"schema_version": "6", "run_id"')
    if summary_case in ("valid", "unreadable"):
        (directory / "summary.json").write_text(json.dumps({"error": "Disk full", "run_id": "r-1"}))
    elif summary_case == "invalid":
        (directory / "summary.json").write_text("[1]")
    write_metadata(directory, {"id": directory.name, "config": config(), "state": states.RUN_RUNNING,
                               "owner_host": "other-host", "heartbeat_at": "2000-01-01T00:00:00Z"})
    return tuple(name for name, case in (("report.json", report_case), ("evidence.jsonl", journal_case),
                                         ("summary.json", summary_case)) if case == "unreadable")


def decider(report_case, journal_case, summary_case):
    """(report, journal, summary) of the run holding only the deciding file, or None for no change."""
    if report_case == "valid":
        return None if journal_case == "unreadable" else ("valid", "absent", "absent")
    if report_case in ("foreign", "unreadable"):
        return None
    if journal_case == "intact":
        return "absent", "intact", "absent"
    if journal_case == "unreadable":
        return None
    if summary_case == "valid":
        return "absent", "absent", "valid"
    if summary_case == "unreadable":
        return None
    return "absent", "absent", "absent"


def derived(directory):
    _, changes, remove = derived_run_metadata(directory, alive=False, now=NOW)
    return changes, remove


@pytest.mark.parametrize(("report_case", "journal_case", "summary_case"), MATRIX)
def test_derivation_reads_only_the_deciding_file(tmp_path, monkeypatch, report_case, journal_case, summary_case):
    clean = decider(report_case, journal_case, summary_case)
    if clean is None:
        expected = ({}, ())
    else:
        build(tmp_path / "oracle", *clean)
        expected = derived(tmp_path / "oracle")
        assert expected[0].get("state") in (states.RUN_COMPLETED, states.RUN_INTERRUPTED, states.RUN_ERROR)
        storage.report_facts.cache_clear()
        storage._journal_probes.clear()
    directory = tmp_path / "run"
    unreadable(monkeypatch, *build(directory, report_case, journal_case, summary_case))
    assert derived(directory) == expected
    before = meta_of(directory)
    reconciled = storage.reconcile_run_metadata(directory, alive=False, now=NOW)
    after = meta_of(directory)
    if clean is None:
        assert after == before
    else:
        assert reconciled == after
        assert after == {key: value for key, value in (before | expected[0]).items() if key not in expected[1]}


@pytest.mark.parametrize("journal_case", JOURNALS)
@pytest.mark.parametrize("summary_case", SUMMARIES)
async def test_web_views_follow_the_deciding_file(tmp_path, monkeypatch, journal_case, summary_case):
    """Detail and listing (state, recoverable) agree under lower-precedence faults."""
    directory = tmp_path / "run"
    faults = build(directory, "valid", journal_case, summary_case)
    unreadable(monkeypatch, *faults)
    async with served(tmp_path) as (_app, client):
        detail = (await client.get("/api/runs/run")).json()
        row = next(row for row in (await client.get("/api/runs")).json()["runs"] if row["id"] == "run")
    expected = states.RUN_ERROR if journal_case == "unreadable" else states.RUN_COMPLETED
    assert detail["state"] == row["state"] == expected
    assert detail["terminal"] is row["terminal"] is True
    assert detail["recoverable"] is row["recoverable"] is False


# Repro 1: the public CLI declines unknown ownership, then completes after the read recovers.
def test_cli_report_retries_after_unreadable_journal(tmp_path, monkeypatch, capsys):
    directory = tmp_path / "run"
    build(directory, "valid", "intact", "absent")
    before = {name: (directory / name).read_bytes() for name in ("report.json", "evidence.jsonl", ".web.json")}
    with monkeypatch.context() as fault:
        unreadable(fault, "evidence.jsonl")
        assert cli.main(["report", str(directory), "--html"]) == 4
        assert "Input/output error" in capsys.readouterr().err
        assert not (directory / "report.html").exists()
        assert storage.apply_cleanup(tmp_path, [directory.name], keep_latest=0)["deleted"] == []
    assert {name: (directory / name).read_bytes() for name in before} == before
    assert cli.main(["report", str(directory), "--html"]) == 0
    assert (directory / "report.html").is_file()
    assert meta_of(directory)["state"] == states.RUN_COMPLETED
    assert derived(directory) == ({}, ())


@pytest.mark.parametrize("live", [False, True])
async def test_ownership_read_error_distinguishes_dead_and_live_runs(tmp_path, monkeypatch, live):
    monkeypatch.setattr(web, "_EVENT_WAIT_SECONDS", 0)
    directory = tmp_path / "run"
    build(directory, "valid", "intact", "absent")
    if live:
        write_metadata(directory, {**meta_of(directory), "heartbeat_at": datetime.now(timezone.utc).isoformat()})
    before = {name: (directory / name).read_bytes() for name in ("report.json", "evidence.jsonl", ".web.json")}
    app = web.create_app(tmp_path)
    with monkeypatch.context() as fault:
        unreadable(fault, "evidence.jsonl")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8787") as client:
            detail = (await client.get("/api/runs/run")).json()
            row = (await client.get("/api/runs")).json()["runs"][0]
            events = (await client.get("/api/runs/run/events")).json()
            for value in (detail, row, events):
                assert value["state"] == (states.RUN_RUNNING if live else states.RUN_ERROR)
                assert value["terminal"] is not live
                assert value["recovery"]["state"] == "none"
                if live:
                    assert value.get("error") is None
                else:
                    assert "ownership could not be verified" in value["error"]
            assert detail["report"] is None
            assert (await client.get("/api/runs/run/report.json")).status_code == 404
            assert storage.apply_cleanup(tmp_path, [directory.name], keep_latest=0)["deleted"] == []
            assert (directory / ".web.json").read_bytes() == before[".web.json"]
            fault.undo()
            assert {name: (directory / name).read_bytes() for name in before} == before
            if not live:
                await sweep_of(app)()
                recovered = (await client.get("/api/runs/run")).json()
                assert recovered["state"] == states.RUN_COMPLETED
                assert recovered["report"] is not None
                assert recovered["error"] is None


# Repro 2: an unreadable summary.json no longer stops the sweep recovering an intact journal.
async def test_sweep_recovers_intact_journal_despite_unreadable_summary(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    build(directory, "absent", "intact", "unreadable")
    unreadable(monkeypatch, "summary.json")
    async with served(tmp_path) as (app, _client):  # the startup sweep runs here
        await sweep_of(app)()
        assert isinstance(storage.report_facts(directory / "report.json"), storage.ReportFacts)
        assert meta_of(directory)["state"] == states.RUN_INTERRUPTED
        assert not (directory / "summary.json").exists()
