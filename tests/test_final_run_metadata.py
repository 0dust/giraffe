"""A finished run's .web.json holds the same shared fields from the CLI, the web app and recovery (issue #420)."""

import asyncio
import errno
import json

import pytest

from giraffe import models, reporting, runner, states, storage, web
from giraffe.cli import main
from giraffe.models import RunConfig, RunReport
from tests.fake_endpoint import FakeEndpoint
from tests.test_web import browser, finished, start
from tests.test_web_metadata_reconcile import WEB_THREADS_REALTIME, journal, meta_of

pytestmark = [pytest.mark.usefixtures("local_tokenizer"), pytest.mark.realtime(reason=WEB_THREADS_REALTIME)]

RESOURCES = {"sampled_peak_rss_bytes": {"traffic": 7}, "rss_at_start_bytes": 5,
             "memory_measurement": "not measured on this platform", "sampling": "traffic sampling"}


@pytest.fixture(autouse=True)
def no_sweep(monkeypatch):
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)


def both(tmp_path, values, *, cli_error=None):
    """The same configuration run by the CLI and the web app; each run folder."""
    source = tmp_path / "config.json"
    source.write_text(json.dumps(values))
    cli = tmp_path / "cli" / "run"
    arguments = ["run", "--config", str(source), "--no-html", "--json", "--skip-preflight", "--output", str(cli)]
    if cli_error is None:
        main(arguments)
    else:
        with pytest.raises(cli_error):
            main(arguments)

    async def served():
        async with browser(tmp_path / "web") as client:
            identifier = await start(client, values)
            await finished(client, identifier)
            return tmp_path / "web" / identifier
    return cli, asyncio.run(served())


def values(url="http://localhost", **updates):
    return RunConfig(targets=[{"name": "local", "url": url, "model": "fake-model"}],
                     checks=["access", "serving"], **updates).model_dump(mode="json")


def stubbed(monkeypatch, run):
    monkeypatch.setattr(runner, "run_suite", run)
    monkeypatch.setattr(web, "run_suite", run)


async def partial_run(configuration, **kwargs):
    return RunReport(run_id="partial", started_at="2026-10-04T10:00:00+00:00", finished_at="2026-10-04T10:00:01+00:00",
                     overall="inconclusive", abort_reason="cancelled by user",
                     observations={"resources": dict(RESOURCES),
                                   "stop_cause": {"kind": "user", "text": "cancelled by user", "scope": None}},
                     manifest={"config": configuration.model_dump(mode="json")})


def assert_from_report(directory):
    meta, saved = meta_of(directory), json.loads((directory / "report.json").read_text())
    assert (meta["run_id"], meta["finished_at"], meta["abort_reason"]) == (
        saved["run_id"], saved["finished_at"], saved["abort_reason"])
    assert meta["report_identity"] == storage.report_identity(directory / "report.json")
    return meta, saved


def list_parses(root, monkeypatch, capsys):
    """How many reports a fresh-process `runs list` parses."""
    storage.report_facts.cache_clear()
    calls = []
    original = models.RunReport.model_validate_json
    with monkeypatch.context() as patch:
        patch.setattr(models.RunReport, "model_validate_json",
                      lambda text, *a, **k: calls.append(1) or original(text, *a, **k))
        assert main(["runs", "list", "--runs-dir", str(root), "--output-format", "json"]) == 0
    capsys.readouterr()
    return len(calls)


def test_completed_run_is_finished_alike(tmp_path, monkeypatch, capsys):
    completed = []
    original = storage._write_metadata

    def recording(directory, metadata):
        if metadata.get("state") == states.RUN_COMPLETED:
            completed.append(metadata)
        original(directory, metadata)
    monkeypatch.setattr(storage, "_write_metadata", recording)
    with FakeEndpoint() as endpoint:
        folders = both(tmp_path, values(endpoint.url))
    rows = []
    for directory in folders:
        meta, saved = assert_from_report(directory)
        assert meta["state"] == states.RUN_COMPLETED and "error" not in meta
        assert meta["resources"]["memory_measurement"] == saved["observations"]["resources"]["memory_measurement"]
        rows.append(meta)
    assert rows[0]["resources"].keys() == rows[1]["resources"].keys()
    assert [rows[0][key] for key in ("stop_kind", "abort_reason")] == [rows[1][key] for key in ("stop_kind", "abort_reason")]
    # The web app's first completed write already names the report; no later pass adds it.
    first = next(item for item in completed if item["id"] == rows[1]["id"])
    assert first["report_identity"] == rows[1]["report_identity"]
    # Without a kept journal the listing never needs the report.
    kept = tmp_path / "kept"
    journal(kept, {})
    (folders[1] / "evidence.jsonl").write_bytes((kept / "evidence.jsonl").read_bytes())
    assert list_parses(tmp_path / "web", monkeypatch, capsys) == 0


def test_user_stop_is_finished_alike(tmp_path, monkeypatch):
    real = runner.run_suite

    async def stopped(configuration, *, progress, stop_event, **kwargs):
        def stopping(event):
            progress(event)
            if event["event"] == "request_completed":
                stop_event.request(states.STOP_KIND_USER)
        return await real(configuration, progress=stopping, stop_event=stop_event, **kwargs)
    stubbed(monkeypatch, stopped)
    with FakeEndpoint() as endpoint:
        rows = [assert_from_report(directory)[0] for directory in both(tmp_path, values(endpoint.url))]
    for key in ("state", "stop_kind", "abort_reason"):
        assert rows[0][key] == rows[1][key], key
    assert rows[0]["stop_kind"] == states.STOP_KIND_USER


def test_run_error_without_a_report_is_finished_alike(tmp_path, monkeypatch):
    async def failed(configuration, **kwargs):
        raise RuntimeError("boom")
    stubbed(monkeypatch, failed)
    for directory in both(tmp_path, values(), cli_error=RuntimeError):
        meta = meta_of(directory)
        assert (meta["state"], meta["error_kind"]) == (states.RUN_ERROR, states.ERROR_KIND_RUN_FAILED)
        assert meta["finished_at"]
        assert not {"run_id", "resources", "report_identity"} & meta.keys(), meta


def test_run_error_with_a_report_in_memory_is_finished_alike(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("export failed")
    stubbed(monkeypatch, partial_run)
    monkeypatch.setattr(reporting, "write_report", broken)
    monkeypatch.setattr(web, "write_report", broken)
    # The CLI takes the same path when a baseline comparison raises.
    monkeypatch.setattr("giraffe.invocation.cli_invocation", broken)
    for directory in both(tmp_path, values(), cli_error=RuntimeError):
        meta = meta_of(directory)
        assert (meta["state"], meta["error_kind"]) == (states.RUN_ERROR, states.ERROR_KIND_RUN_FAILED)
        assert (meta["run_id"], meta["finished_at"]) == ("partial", "2026-10-04T10:00:01+00:00")
        assert (meta["stop_kind"], meta["abort_reason"]) == ("user", "cancelled by user")
        assert not {"resources", "report_identity"} & meta.keys(), meta


def test_unsaved_report_is_finished_alike(tmp_path, monkeypatch):
    original = reporting._atomic_write_chunks

    def failing(path, chunks):
        if path.name == "report.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        original(path, chunks)
    stubbed(monkeypatch, partial_run)
    monkeypatch.setattr(reporting, "_atomic_write_chunks", failing)
    for directory in both(tmp_path, values()):
        meta, summary = meta_of(directory), json.loads((directory / "summary.json").read_text())
        assert (meta["state"], meta["error_kind"]) == (states.RUN_ERROR, states.ERROR_KIND_REPORT_UNSAVED)
        for key in ("run_id", "finished_at", "stop_kind", "abort_reason"):
            assert meta[key] == summary[key], key
        assert "report_identity" not in meta
        resources = meta["resources"]
        assert resources["sampled_peak_rss_bytes"].keys() == {"traffic", "export"}
        assert resources["rss_at_start_bytes"] == 5
        assert resources["memory_measurement"] == RESOURCES["memory_measurement"]


def test_web_report_saved_but_not_cleaned_up_names_it(tmp_path, monkeypatch, capsys):
    original = reporting.fsync_directory
    fired = []

    def failing(directory):
        if (web.Path(directory) / "report.json").exists() and not fired:
            fired.append(1)
            raise OSError(errno.EIO, "I/O error")
        original(directory)
    stubbed(monkeypatch, partial_run)

    async def served():
        async with browser(tmp_path) as client:
            with monkeypatch.context() as patch:
                patch.setattr(reporting, "fsync_directory", failing)
                identifier = await start(client, values())
                await finished(client, identifier)
            return tmp_path / identifier
    directory = asyncio.run(served())
    assert fired and (directory / "evidence.jsonl").exists()
    meta, _ = assert_from_report(directory)
    assert (meta["state"], meta["error_kind"]) == (states.RUN_COMPLETED, states.ERROR_KIND_REPORT_CLEANUP)
    assert meta["error_id"] in meta["error"]
    assert list_parses(tmp_path, monkeypatch, capsys) == 0


@pytest.mark.parametrize("surface", ["cli", "web"])
def test_recovered_run_describes_the_recovered_report(tmp_path, surface):
    directory = tmp_path / "run"
    journal(directory, {"state": states.RUN_INTERRUPTED, "run_id": "old", "finished_at": "2000-01-01T00:00:00Z"})
    if surface == "cli":
        assert main(["report", str(directory)]) == 0
    else:
        async def served():
            async with browser(tmp_path):
                for _ in range(500):
                    if "report_identity" in meta_of(directory):
                        return
                    await asyncio.sleep(0.01)
        asyncio.run(served())
    meta, _ = assert_from_report(directory)
    assert meta["state"] == states.RUN_INTERRUPTED and meta["finished_at"] > "2000-01-02"


def test_recovery_finished_by_a_retry_describes_the_report(tmp_path, monkeypatch, capsys):
    directory = tmp_path / "run"
    journal(directory, {"state": states.RUN_ERROR, "error": "Report could not be saved (disk full).",
                        "error_kind": states.ERROR_KIND_REPORT_UNSAVED,
                        "run_id": "old", "finished_at": "2000-01-01T00:00:00Z"})
    kept = (directory / "evidence.jsonl").read_bytes()
    original = storage._write_metadata

    def failing(target, metadata):
        if (directory / "report.json").exists():
            raise OSError(errno.ENOSPC, "No space left on device")
        original(target, metadata)
    with monkeypatch.context() as patch:
        patch.setattr(storage, "_write_metadata", failing)
        assert main(["report", str(directory)]) == 4
    published = (directory / "report.json").read_bytes()
    assert meta_of(directory)["run_id"] == "old"
    assert main(["report", str(directory)]) == 0
    assert (directory / "report.json").read_bytes() == published
    meta, _ = assert_from_report(directory)
    assert meta["state"] == states.RUN_INTERRUPTED and "error" not in meta
    (directory / "evidence.jsonl").write_bytes(kept)
    assert list_parses(tmp_path, monkeypatch, capsys) == 0
