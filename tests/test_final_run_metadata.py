"""A finished run's .web.json holds the same shared fields from the CLI, the web app and recovery (issue #420)."""

import asyncio
import errno
import json

import pytest

from giraffe import cli, models, reporting, runner, states, storage, web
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
    folder = tmp_path / "cli" / "run"
    arguments = ["run", "--config", str(source), "--no-html", "--json", "--skip-preflight", "--output", str(folder)]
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
    return folder, asyncio.run(served())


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


async def saved_row(client, root):
    """A finished web run by its saved row; its page would read the report again."""
    directory = root / await start(client, values())
    for _ in range(500):
        if meta_of(directory)["state"] not in states.RUN_OWNED_STATES:
            break
        await asyncio.sleep(0.01)
    return directory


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


@pytest.mark.parametrize("first_write_fails", [False, True])
def test_a_recovery_without_an_identity_still_describes_the_report(tmp_path, monkeypatch, first_write_fails):
    """The identity cannot be read; the run ID and finish time come from the validated report anyway."""
    directory = tmp_path / "run"
    journal(directory, {"state": states.RUN_ERROR, "error": "Report could not be saved (disk full).",
                        "error_kind": states.ERROR_KIND_REPORT_UNSAVED,
                        "run_id": "old", "finished_at": "2000-01-01T00:00:00Z"})

    def failing(target, metadata):
        raise OSError(errno.ENOSPC, "No space left on device")
    with monkeypatch.context() as patch:
        patch.setattr(storage, "_identity", lambda *args: None)
        if first_write_fails:
            with monkeypatch.context() as full:
                full.setattr(storage, "_write_metadata", failing)
                assert main(["report", str(directory)]) == 4
            assert meta_of(directory)["run_id"] == "old"
        assert main(["report", str(directory)]) == 0
    saved = json.loads((directory / "report.json").read_text())
    for _ in range(2):
        meta = meta_of(directory)
        assert (meta["state"], meta["run_id"], meta["finished_at"]) == (
            states.RUN_INTERRUPTED, saved["run_id"], saved["finished_at"])
        assert not {"report_identity", "error"} & meta.keys()
        assert main(["report", str(directory)]) == 0  # a retry without the fault


def test_a_web_recovery_retry_without_an_identity_still_describes_the_report(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    journal(directory, {"state": states.RUN_ERROR, "error": "Report could not be saved (disk full).",
                        "error_kind": states.ERROR_KIND_REPORT_UNSAVED,
                        "run_id": "old", "finished_at": "2000-01-01T00:00:00Z"})
    original = storage._write_metadata
    failed = []

    def failing(target, metadata):
        if (directory / "report.json").exists() and not failed:
            failed.append(1)
            raise OSError(errno.ENOSPC, "No space left on device")
        original(target, metadata)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 0.02)
    monkeypatch.setattr(storage, "_write_metadata", failing)

    async def served(done):
        async with browser(tmp_path):
            for _ in range(500):
                if done(meta_of(directory)):
                    return
                await asyncio.sleep(0.01)
            pytest.fail(f"The sweep never finished: {meta_of(directory)}")
    with monkeypatch.context() as patch:
        patch.setattr(storage, "_identity", lambda *args: None)
        asyncio.run(served(lambda meta: "error" not in meta))
    assert failed
    saved = json.loads((directory / "report.json").read_text())

    def named():
        meta = meta_of(directory)
        assert (meta["state"], meta["run_id"], meta["finished_at"]) == (
            states.RUN_INTERRUPTED, saved["run_id"], saved["finished_at"])
        return meta
    assert "report_identity" not in named()
    assert main(["report", str(directory)]) == 0
    named()
    asyncio.run(served(lambda meta: "report_identity" in meta))  # a healthy sweep adds it
    named()


def cut(path):
    path.write_bytes(path.read_bytes()[:40])


def malformed(path):
    """Valid JSON whose nested data RunReport cannot rebuild."""
    saved = json.loads(path.read_text())
    saved["performance"]["targets"] = [{}]
    path.write_text(json.dumps(saved))


def linked(path):
    saved = path.rename(path.with_name("elsewhere.json"))
    path.symlink_to(saved)


def another_publisher(path):
    saved = json.loads(path.read_text())
    path.write_text(json.dumps({**saved, "run_id": "another", "finished_at": "2026-10-04T11:00:00+00:00"}))


@pytest.mark.parametrize("replace", [cut, malformed, linked, another_publisher, None],
                         ids=["cut", "malformed", "linked", "another-publisher", "unchanged"])
@pytest.mark.parametrize("ending", ["cli-completed", "cli-interrupted", "web-completed", "web-cleanup-failed"])
def test_a_replaced_report_is_never_recorded_as_this_runs(tmp_path, monkeypatch, ending, replace):
    """Only the report this run published is trusted unparsed; anything else keeps the journal protected."""
    evidence = tmp_path / "evidence"
    journal(evidence, {})
    write, load = reporting.write_report, cli._report_published
    replaced = []
    exits = []

    def change(directory):
        if replace is not None:
            replace(directory / "report.json")
        replaced.append(1)

    def writing(report, directory, **kwargs):
        path = write(report, directory, **kwargs)
        (directory / "evidence.jsonl").write_bytes((evidence / "evidence.jsonl").read_bytes())
        if ending == "cli-interrupted":
            raise KeyboardInterrupt
        change(directory)
        if ending == "web-cleanup-failed":
            raise reporting.ReportWriteError(OSError(errno.EIO, "I/O error"), "report.json", json_complete=True)
        return path

    def published(directory, report):
        found = load(directory, report)
        change(directory)  # after the interrupted CLI saw its report
        return found
    stubbed(monkeypatch, partial_run)
    monkeypatch.setattr(reporting, "write_report", writing)
    monkeypatch.setattr(web, "write_report", writing)
    monkeypatch.setattr(cli, "_report_published", published)
    source = tmp_path / "config.json"
    source.write_text(json.dumps(values()))
    root = tmp_path / "runs"
    if ending.startswith("cli"):
        directory = root / "run"
        exits.append(main(["run", "--config", str(source), "--no-html", "--json", "--skip-preflight",
                           "--output", str(directory)]))
    else:
        async def served():
            async with browser(root) as client:
                return await saved_row(client, root)
        directory = asyncio.run(served())
    assert replaced
    # The run's own outcome never depends on what happened to the file afterwards.
    assert exits == {"cli-completed": [states.EXIT_CODES["inconclusive"]],
                     "cli-interrupted": [states.EXIT_CODE_CANCELLED]}.get(ending, [])
    meta = meta_of(directory)
    assert (meta["state"], meta["run_id"], meta["finished_at"]) == (
        states.RUN_COMPLETED, "partial", "2026-10-04T10:00:01+00:00")
    if ending == "web-cleanup-failed":
        assert meta["error_kind"] == states.ERROR_KIND_REPORT_CLEANUP
    if replace is None:
        assert meta["report_identity"] == storage.report_identity(directory / "report.json")
    else:
        assert "report_identity" not in meta
    if replace is malformed:
        return
    storage.report_facts.cache_clear()
    assert storage.report_ownership(directory, meta=meta) == (
        storage.REPORT_NOT_OWNS if replace in (cut, linked) else storage.REPORT_OWNS)
    # An unreadable report never lets cleanup take the only intact evidence.
    planned = [run["id"] for run in storage.cleanup_plan(root, keep_latest=0)["candidates"]]
    assert planned == ([] if replace in (cut, linked) else [directory.name])


def test_finishing_a_run_never_parses_its_report(tmp_path, monkeypatch):
    """The report is exported as a stream; a second full copy in memory could exhaust it."""
    def parsed(path):
        pytest.fail("Parsed the report just written")
    stubbed(monkeypatch, partial_run)
    monkeypatch.setattr(storage, "_parse_report_facts", parsed)
    source = tmp_path / "config.json"
    source.write_text(json.dumps(values()))
    directory = tmp_path / "run"
    main(["run", "--config", str(source), "--no-html", "--json", "--skip-preflight", "--output", str(directory)])
    assert_from_report(directory)


def swap_name(temporary, stream):
    temporary.unlink()
    temporary.write_text("{")


def overwrite_byte(temporary, stream):
    reporting.os.pwrite(stream, b"x", 0)


def truncate(temporary, stream):
    reporting.os.ftruncate(stream, 1)


@pytest.mark.parametrize("change", [swap_name, overwrite_byte, truncate])
def test_a_report_changed_while_writing_is_never_recorded(tmp_path, monkeypatch, change):
    """The published bytes are not the ones Giraffe wrote, so the kept journal stays protected."""
    fsync, fsync_directory = reporting.os.fsync, reporting.fsync_directory
    changed = []

    def changing(descriptor):
        fsync(descriptor)
        for temporary in tmp_path.glob("*/report.json.*.tmp"):
            with temporary.open("r+b") as file:
                change(temporary, file.fileno())
            changed.append(1)

    def failing(directory):
        if changed and (web.Path(directory) / "report.json").exists():
            raise OSError(errno.EIO, "I/O error")  # keeps the journal
        fsync_directory(directory)
    stubbed(monkeypatch, partial_run)
    monkeypatch.setattr(reporting.os, "fsync", changing)
    monkeypatch.setattr(reporting, "fsync_directory", failing)

    async def served():
        async with browser(tmp_path) as client:
            return await saved_row(client, tmp_path)
    directory = asyncio.run(served())
    meta = meta_of(directory)
    assert changed and storage.journal_intact(directory)
    assert (meta["state"], meta["error_kind"]) == (states.RUN_COMPLETED, states.ERROR_KIND_REPORT_CLEANUP)
    assert "report_identity" not in meta
    assert storage.report_ownership(directory, meta=meta) == storage.REPORT_NOT_OWNS
    assert storage.cleanup_plan(tmp_path, keep_latest=0)["candidates"] == []


@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("call", ["fstat", "close"])
def test_an_unreadable_identity_never_loses_the_report(tmp_path, monkeypatch, call, cleanup_fails):
    fstat, original, fsync_directory = storage.os.fstat, getattr(storage.os, call), reporting.fsync_directory
    failed = []

    def failing(descriptor):
        inode = fstat(descriptor).st_ino
        result = original(descriptor)
        for path in (*tmp_path.glob("*/*/report.json.*.tmp"), *tmp_path.glob("*/*/report.json")):
            if path.stat().st_ino == inode:
                failed.append(1)
                raise OSError(errno.EIO, "I/O error")
        return result

    def unsynced(directory):
        if (web.Path(directory) / "report.json").exists():
            raise OSError(errno.EIO, "I/O error")
        fsync_directory(directory)
    stubbed(monkeypatch, partial_run)
    with monkeypatch.context() as patch:
        patch.setattr(storage.os, call, failing)
        if cleanup_fails:
            patch.setattr(reporting, "fsync_directory", unsynced)
        source = tmp_path / "config.json"
        source.write_text(json.dumps(values()))
        cli_run = tmp_path / "cli" / "run"
        assert main(["run", "--config", str(source), "--no-html", "--json", "--skip-preflight",
                     "--output", str(cli_run)]) == states.EXIT_CODES["inconclusive"]

        async def served():
            async with browser(tmp_path / "web") as client:
                return await saved_row(client, tmp_path / "web")
        web_run = asyncio.run(served())
    assert failed
    for directory in (cli_run, web_run):
        meta = meta_of(directory)
        assert meta["state"] == states.RUN_COMPLETED and "report_identity" not in meta
        if cleanup_fails:
            assert meta["error_kind"] == states.ERROR_KIND_REPORT_CLEANUP
        assert not (directory / "summary.json").exists()
        assert RunReport.model_validate_json((directory / "report.json").read_text()).run_id == "partial"


def remove(path):
    path.unlink()
    return None


def replace_and_record(path):
    """Another writer publishes a report and records it."""
    another_publisher(path)
    recorded = {"report_identity": storage.report_identity(path), "run_id": "another",
                "finished_at": "2026-10-04T11:00:00+00:00"}
    storage.update_metadata(path.parent, recorded)
    return recorded


@pytest.mark.parametrize("after_rename", [False, True])
@pytest.mark.parametrize("change", [remove, replace_and_record, None])
def test_a_retried_final_write_checks_the_report_again(tmp_path, monkeypatch, change, after_rename):
    original = storage._write_metadata
    failed, recorded = [], []

    def failing(directory, metadata):
        if metadata.get("state") != states.RUN_COMPLETED or failed:
            return original(directory, metadata)
        failed.append(1)
        if after_rename:
            original(directory, metadata)
        if change is not None:
            recorded.append(change(directory / "report.json"))
        raise OSError(errno.EIO, "I/O error")
    stubbed(monkeypatch, partial_run)
    monkeypatch.setattr(storage, "_write_metadata", failing)

    async def served():
        async with browser(tmp_path) as client:
            directory = await saved_row(client, tmp_path)
            for _ in range(500):  # the second final write also saves the completion cursor
                if "seq" in meta_of(directory):
                    break
                await asyncio.sleep(0.01)
            return directory
    directory = asyncio.run(served())
    meta = meta_of(directory)
    assert failed and meta["state"] == states.RUN_COMPLETED and "seq" in meta
    if change is remove:
        assert "report_identity" not in meta
    elif change is replace_and_record:
        assert {key: meta[key] for key in recorded[0]} == recorded[0]
    else:
        assert_from_report(directory)
