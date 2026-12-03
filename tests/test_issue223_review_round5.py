"""PR 239 review round on 0ba55c0c, one test per failure class.

P2-a report.json has four outcomes: valid, another schema (complete, never rewritten or
     recovered), invalid (recovery may replace it) and unreadable now (never cached,
     replaced or used to change state).
P2-b per-run caches hold one entry per path: repeat sweeps over any history size parse 0.
P3   a decision taken from the journal's absence re-checks report.json afterwards.
"""

import errno
import json
import os
from inspect import getclosurevars
from pathlib import Path

import pytest

from giraffe import cli, models, states, storage
from giraffe.models import RunConfig
from giraffe.evidence import journal_coverage
from giraffe.reporting import write_report
from tests.test_issue223_review_round import completed_run
from tests.test_web import config, report
from giraffe.storage import write_metadata
from tests.test_web_metadata_reconcile import journal, meta_of
from tests.test_web_recovery_review import served

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.fixture(autouse=True)
def fresh_caches():
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()
    yield
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()


def eio_once(monkeypatch):
    """The next open of any report.json fails once with EIO."""
    armed = {"left": 1}
    real = os.open

    def flaky(path, *args, **kwargs):
        if str(path).endswith("report.json") and armed["left"]:
            armed["left"] -= 1
            raise OSError(errno.EIO, "Input/output error")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", flaky)
    return armed


def published_with_journal(directory: Path) -> bytes:
    """An interrupted run whose journal `giraffe report` already published (journal kept)."""
    journal(directory, {"state": states.RUN_INTERRUPTED, "owner_host": "other-host"})
    saved = report(RunConfig.model_validate(config()))
    saved.journal_coverage = journal_coverage(directory)
    write_report(saved, directory, preserve_evidence=True)
    return (directory / "report.json").read_bytes()


def foreign_with_journal(directory: Path) -> bytes:
    published_with_journal(directory)
    value = json.loads((directory / "report.json").read_text())
    value["schema_version"] = "5"
    del value["journal_coverage"]
    (directory / "report.json").write_text(json.dumps(value))
    # Neither artifact in a genuine old archive carries a portable publication identity.
    path = directory / "evidence.jsonl"
    header, records = path.read_bytes().split(b"\n", 1)
    header = json.loads(header)
    del header["journal_id"]
    path.write_bytes(json.dumps(header, separators=(",", ":")).encode() + b"\n" + records)
    return (directory / "report.json").read_bytes()


def stale_running_with_report(directory: Path) -> None:
    """A complete report.json whose writer died before .web.json said so."""
    saved = report(RunConfig.model_validate(config()))
    write_report(saved, directory)
    write_metadata(directory, {"id": directory.name, "config": config(), "state": states.RUN_RUNNING,
                               "owner_host": "other-host", "heartbeat_at": "2000-01-01T00:00:00Z"})


def sweep_of(app):
    return getclosurevars(app.router.lifespan_context.__wrapped__).nonlocals["recover_interrupted"]


# P2-a UNREADABLE: one EIO on the publisher's re-check never replaces the report.
def test_publisher_never_replaces_a_report_it_could_not_read(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    before = published_with_journal(directory)
    other = report(RunConfig.model_validate(config())).model_copy(update={"run_id": "other"})
    eio_once(monkeypatch)
    with pytest.raises(storage.ReportUnreadableError):
        storage.publish_recovered_report(directory, other)
    assert (directory / "report.json").read_bytes() == before
    assert (directory / "evidence.jsonl").exists()
    # Not cached: the next read sees the valid report and backs off.
    assert storage.publish_recovered_report(directory, other) is False
    assert (directory / "report.json").read_bytes() == before


async def test_sweep_keeps_the_cli_report_and_journal_through_one_eio(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    before = published_with_journal(directory)
    meta_before = meta_of(directory)
    armed = eio_once(monkeypatch)
    async with served(tmp_path) as (app, client):
        assert armed["left"] == 0  # the startup sweep hit it
        assert (directory / "report.json").read_bytes() == before
        assert (directory / "evidence.jsonl").exists()
        assert meta_of(directory) == meta_before  # not a failed attempt, not downgraded
        await sweep_of(app)()
        assert (directory / "report.json").read_bytes() == before
        assert (directory / "evidence.jsonl").exists()
        meta = meta_of(directory)
        assert meta["state"] == states.RUN_COMPLETED and meta["run_id"] == json.loads(before)["run_id"]
        assert not set(states.RUN_RECOVERY_KEYS) & meta.keys()


async def test_one_eio_never_leaves_a_complete_report_classified_interrupted(tmp_path, monkeypatch):
    directory = tmp_path / "done"
    stale_running_with_report(directory)
    armed = eio_once(monkeypatch)
    async with served(tmp_path) as (app, client):
        assert armed["left"] == 0
        assert meta_of(directory)["state"] == states.RUN_RUNNING  # unchanged, retried later
        await sweep_of(app)()
        assert meta_of(directory)["state"] == states.RUN_COMPLETED


def test_derivation_and_reconcile_skip_an_unreadable_report(tmp_path, monkeypatch):
    directory = tmp_path / "done"
    stale_running_with_report(directory)
    eio_once(monkeypatch)
    assert storage.reconcile_run_metadata(directory, alive=False) is None
    assert meta_of(directory)["state"] == states.RUN_RUNNING
    assert storage.reconcile_run_metadata(directory, alive=False)["state"] == states.RUN_COMPLETED


# P2-a FOREIGN: complete, never overwritten, never recoverable, journal kept (main's 410).
async def test_foreign_schema_report_is_never_replaced_nor_recoverable(tmp_path):
    directory = tmp_path / "old"
    before = foreign_with_journal(directory)
    meta_before = meta_of(directory)
    assert isinstance(storage.report_facts(directory / "report.json"), storage.ForeignReport)
    other = report(RunConfig.model_validate(config()))
    assert storage.publish_recovered_report(directory, other) is False
    assert storage.reconcile_run_metadata(directory, alive=False) is None
    async with served(tmp_path) as (app, client):
        await sweep_of(app)()
        detail = (await client.get("/api/runs/old")).json()
        row = next(row for row in (await client.get("/api/runs")).json()["runs"] if row["id"] == "old")
        assert detail["recoverable"] is False and row["recoverable"] is False
        assert "older Giraffe" in detail["error"]
    assert (directory / "report.json").read_bytes() == before
    assert (directory / "evidence.jsonl").exists()
    assert meta_of(directory) == meta_before


# P2-a INVALID: a partial report is not published; recovery replaces it.
def test_invalid_report_is_not_published(tmp_path):
    directory = tmp_path / "partial"
    published_with_journal(directory)
    (directory / "report.json").write_text('{"schema_version": "6", "run_id"')
    assert storage.report_facts(directory / "report.json") is None
    assert storage.publish_recovered_report(directory, report(RunConfig.model_validate(config()))) is True


# P2-b: repeat sweeps over more runs than any constant never re-parse settled runs.
def test_repeat_scans_of_a_large_history_parse_nothing(tmp_path, monkeypatch):
    source = tmp_path / "source"
    completed_run(source)
    (source / "evidence.jsonl").write_text("garbage\n")
    runs = 1100  # above any former LRU bound (512 reports, 1024 journals)
    for index in range(runs):
        target = tmp_path / f"run-{index}"
        target.mkdir()
        for name in ("report.json", "evidence.jsonl"):
            os.link(source / name, target / name)
    parses, probes = [], []
    real_parse, real_probe = models.RunReport.model_validate_json, storage._probe_journal
    monkeypatch.setattr(models.RunReport, "model_validate_json",
                        lambda data, *a, **k: parses.append(1) or real_parse(data, *a, **k))
    monkeypatch.setattr(storage, "_probe_journal", lambda path: probes.append(1) or real_probe(path))
    counts = []
    for _ in range(3):
        before = len(parses), len(probes)
        for index in range(runs):
            assert isinstance(storage.report_facts(tmp_path / f"run-{index}" / "report.json"), storage.ReportFacts)
            storage.journal_intact(tmp_path / f"run-{index}")
        counts.append((len(parses) - before[0], len(probes) - before[1]))
    assert counts == [(runs, runs), (0, 0), (0, 0)], counts


def test_per_path_cache_prunes_vanished_runs(tmp_path):
    source = tmp_path / "source"
    completed_run(source)
    for index in range(600):
        target = tmp_path / f"run-{index}"
        target.mkdir()
        os.link(source / "report.json", target / "report.json")
        storage.report_facts(target / "report.json")
        (target / "report.json").unlink()
        target.rmdir()
    assert len(storage._report_facts_cache) <= 512


# P3: the web sweep publishes report.json and removes the journal between the CLI's
# first load and its journal check; `giraffe report` renders the published report.
def test_cli_rechecks_the_report_after_the_journal_is_gone(tmp_path, monkeypatch):
    directory = tmp_path / "raced"
    journal(directory, {"state": states.RUN_INTERRUPTED, "owner_host": "other-host"})
    staging = tmp_path / "staging"
    saved = report(RunConfig.model_validate(config()))
    write_report(saved, staging)
    published = (staging / "report.json").read_bytes()

    def publisher_won(path):
        (path / "report.json").write_bytes(published)  # rename report.json in, then
        (path / "evidence.jsonl").unlink()  # remove the journal
        return False

    monkeypatch.setattr(storage, "journal_intact", publisher_won)
    rendered = cli._report_for_render(directory, [])
    assert rendered.run_id == saved.run_id
