"""PR 239 review round on 39aa082b: run files are read lazily in precedence order (F14).

A valid report.json decides alone; else an intact journal; else summary.json; else
nothing. A transient error matters only on the file that decides: a lower-precedence
file is never read once a higher one decided, so its I/O error never blocks that decision.
"""

import errno
import itertools
import json
import os

import pytest

from giraffe import cli, states, storage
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
        write_report(report(RunConfig.model_validate(config())), directory, preserve_evidence=True)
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
        return "valid", "absent", "absent"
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
        # A repair decided by the report also records which report it came from.
        named = {"report_identity": storage.report_identity(directory / "report.json")} if report_case == "valid" else {}
        assert after == {key: value for key, value in (before | expected[0] | named).items() if key not in expected[1]}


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
    assert detail["state"] == row["state"] == states.RUN_COMPLETED
    assert detail["recoverable"] is row["recoverable"] is False


# Repro 1: one EIO on a retained journal no longer leaves a valid saved report `running`.
def test_cli_report_with_unreadable_journal_completes_the_row(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    build(directory, "valid", "intact", "absent")
    unreadable(monkeypatch, "evidence.jsonl")
    deferred = []
    cli._report_for_render(directory, deferred)
    assert deferred == []
    assert meta_of(directory)["state"] == states.RUN_COMPLETED
    monkeypatch.undo()
    assert derived(directory) == ({}, ())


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
