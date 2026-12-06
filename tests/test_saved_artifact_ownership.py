"""#247: report.json owns evidence.jsonl iff its journal_id equals the journal's first-header ID."""

import errno
import json
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from giraffe import reporting, states, storage, web
from giraffe.cli import main
from giraffe.evidence import EvidenceWriter
from giraffe.models import RunConfig
from giraffe.report_html import write_report_html
from tests.test_web import config, report
from tests.test_issue223_review_round7 import unreadable
from tests.test_web_recovery_review import WEB_THREADS_REALTIME, served

pytestmark = pytest.mark.usefixtures("local_tokenizer")

PARTIAL_TAIL = b'{"type":"record","rec'


def journaled(directory):
    """A run's report value and the intact journal its writer left (with the writer's ID)."""
    value = report(RunConfig.model_validate(config(retention="all")))
    writer = EvidenceWriter(directory, value.manifest, started_at=value.started_at)
    writer.record_finished(value.requests[0])
    writer.close()
    assert writer.journal_id and storage.journal_id(directory) == writer.journal_id
    value.journal_id = writer.journal_id
    return value


@asynccontextmanager
async def client_for(root):
    # No startup sweep: read the folder exactly as it was left on disk.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web.create_app(root)),
                                 base_url="http://localhost:8787") as client:
        yield client


def protected(root, name):
    plan = storage.cleanup_plan(root, keep_latest=0)
    return name not in {row["id"] for row in plan["candidates"]}


def build(directory, r, j, m):
    value = journaled(directory)
    own = value.journal_id
    if j == "partial":
        with (directory / "evidence.jsonl").open("ab") as stream:
            stream.write(PARTIAL_TAIL)
    elif j == "different":
        own = uuid.uuid4().hex  # the journal carries another run's ID
    elif j == "no_id":  # a journal whose first header carries no ID (never another run's)
        path = directory / "evidence.jsonl"
        header, rest = path.read_bytes().split(b"\n", 1)
        header = json.loads(header)
        del header["journal_id"]
        path.write_bytes(json.dumps(header, separators=(",", ":")).encode() + b"\n" + rest)
    elif j == "absent":
        (directory / "evidence.jsonl").unlink()
    if r == "corrupt":
        (directory / "report.json").write_text('{"run_id": "trunc')
    else:
        value.journal_id = {"own": own, "foreign": own, "other": uuid.uuid4().hex, "none": None}[r]
        data = json.loads(value.model_dump_json())
        if r == "foreign":
            data["schema_version"] = "5"
        (directory / "report.json").write_text(json.dumps(data))
    if m == "saved":
        storage.write_metadata(directory, {"id": directory.name, "state": states.RUN_ERROR, "run_id": value.run_id,
                                           "error": "Report could not be saved",
                                           "error_kind": states.ERROR_KIND_REPORT_UNSAVED})
        (directory / "summary.json").write_text(json.dumps({"state": "error", "run_id": value.run_id,
                                                            "error": "Report could not be saved", "checks": []}))


def expected_ownership(r, j):
    if r == "corrupt":
        return storage.REPORT_NOT_OWNS
    if j in ("absent", "no_id") or (r in ("own", "foreign") and j in ("same", "partial")):
        return storage.REPORT_OWNS
    return storage.REPORT_CONFLICT


@pytest.mark.parametrize("m", ["saved", "full_disk"])
@pytest.mark.parametrize("j", ["same", "partial", "different", "no_id", "absent"])
@pytest.mark.parametrize("r", ["own", "other", "none", "foreign", "corrupt"])
async def test_ownership_matrix(tmp_path, r, j, m):
    directory = tmp_path / "saved"
    build(directory, r, j, m)
    meta = storage.read_metadata(directory) if m == "saved" else {}
    ownership = expected_ownership(r, j)
    assert storage.report_ownership(directory, meta=meta) == ownership
    recovery = storage.run_recovery(directory, meta)["state"]
    if ownership == storage.REPORT_CONFLICT:
        assert recovery == states.RECOVERY_GIVEN_UP
    elif ownership == storage.REPORT_OWNS or j == "absent" or m == "full_disk":
        assert recovery == states.RECOVERY_NONE
    else:
        assert recovery == states.RECOVERY_PENDING
    if j != "absent":
        assert protected(tmp_path, "saved") is (ownership != storage.REPORT_OWNS)
    async with client_for(tmp_path) as client:
        detail = (await client.get("/api/runs/saved")).json()
        download = await client.get("/api/runs/saved/report.json")
    if ownership == storage.REPORT_CONFLICT:
        assert detail["state"] == states.RUN_ERROR and download.status_code == 404
        assert detail["recovery"]["state"] == states.RECOVERY_GIVEN_UP
    elif r == "own":
        assert download.status_code == 200


@pytest.mark.parametrize("page", ["giraffe", "custom"])
def test_failed_replace_keeps_existing_report_files(tmp_path, monkeypatch, page):
    directory = tmp_path / "saved"
    older = report(RunConfig.model_validate(config(retention="all")))
    older.run_id = "older-report"
    reporting.write_report(older, directory)
    if page == "giraffe":
        assert write_report_html(directory).path is not None
    else:
        (directory / "report.html").write_text("<html>my notes</html>")
    before = {name: (directory / name).read_bytes() for name in ("report.json", "report.html")}
    newer = journaled(directory)
    replace = Path.replace

    def full(source, target):
        if Path(target) == directory / "report.json":
            raise OSError(errno.ENOSPC, "full")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", full)
    with pytest.raises(reporting.ReportWriteError) as raised:
        reporting.write_report(newer, directory)
    message = reporting.save_failure_summary(newer, directory, raised.value)
    monkeypatch.undo()
    assert {name: (directory / name).read_bytes() for name in before} == before
    assert message.endswith(storage.RECOVERY_DESTINATION_GUIDANCE)
    assert storage.report_ownership(directory) == storage.REPORT_CONFLICT
    assert protected(tmp_path, "saved")


async def test_own_report_with_partial_journal_tail_owns(tmp_path):
    directory = tmp_path / "saved"
    value = journaled(directory)
    with (directory / "evidence.jsonl").open("ab") as stream:
        stream.write(PARTIAL_TAIL)
    reporting.write_report(value, directory, preserve_evidence=True)
    storage.update_metadata(directory, {"id": directory.name, "state": states.RUN_COMPLETED})
    assert storage.report_ownership(directory) == storage.REPORT_OWNS
    assert storage.run_recovery(directory, storage.read_metadata(directory))["state"] == states.RECOVERY_NONE
    async with client_for(tmp_path) as client:
        assert (await client.get("/api/runs/saved")).json()["state"] == states.RUN_COMPLETED
        assert (await client.get("/api/runs/saved/report.json")).status_code == 200
    assert not protected(tmp_path, "saved")


def test_copied_folder_keeps_the_conflict(tmp_path):
    build(tmp_path / "saved", "other", "same", "saved")
    shutil.copytree(tmp_path / "saved", tmp_path / "copy")
    assert storage.report_ownership(tmp_path / "copy") == storage.REPORT_CONFLICT
    assert storage.run_recovery(tmp_path / "copy", storage.read_metadata(tmp_path / "copy"))["state"] == (
        states.RECOVERY_GIVEN_UP)
    assert protected(tmp_path, "copy")


def test_cli_recovers_after_moving_the_other_report_aside(tmp_path, capsys):
    directory = tmp_path / "saved"
    build(directory, "other", "same", "saved")
    assert main(["report", str(directory), "--summary-md", str(tmp_path / "blocked.md")]) == 4
    assert storage.RECOVERY_DESTINATION_GUIDANCE in capsys.readouterr().err
    (directory / "report.json").rename(tmp_path / "moved-report.json")
    main(["report", str(directory), "--summary-md", str(tmp_path / "summary.md")])
    assert storage.report_ownership(directory) == storage.REPORT_OWNS
    assert storage.run_recovery(directory, storage.read_metadata(directory))["state"] == states.RECOVERY_NONE


def test_header_fsync_failure_keeps_the_report_owner(tmp_path, monkeypatch):
    import os

    directory = tmp_path / "saved"
    value = report(RunConfig.model_validate(config(retention="all")))
    real, failed = os.fsync, []

    def fail_once(fd):
        if not failed:
            failed.append(fd)
            raise OSError(errno.EIO, "fsync failed")
        return real(fd)

    monkeypatch.setattr(os, "fsync", fail_once)
    writer = EvidenceWriter(directory, value.manifest, started_at=value.started_at)
    with pytest.raises(OSError):
        writer.close()
    monkeypatch.undo()
    assert failed and storage.journal_id(directory) is not None
    value.journal_id = writer.journal_id
    assert value.journal_id == storage.journal_id(directory)
    reporting.write_report(value, directory, preserve_evidence=True)
    assert storage.report_ownership(directory) == storage.REPORT_OWNS


@pytest.mark.parametrize("command", [
    ["export", "{run}"], ["inspect", "{run}"], ["report", "{run}"],
    ["baseline", "save", "{run}", "--name", "other", "--runs-dir", "{root}"],
    ["compare", "{run}", "--baseline", "{run}"], ["run", "--from", "{run}", "--output", "{root}/out"],
], ids=["export", "inspect", "report", "baseline-save", "compare", "from"])
def test_every_cli_run_loader_refuses_another_runs_report(tmp_path, capsys, command):
    build(tmp_path / "saved", "other", "same", "saved")
    capsys.readouterr()
    code = main([part.format(run=tmp_path / "saved", root=tmp_path) for part in command])
    output = capsys.readouterr()
    assert code not in (0, None)
    assert storage.RECOVERY_DESTINATION_GUIDANCE in output.out + output.err
    assert not (tmp_path / ".baselines").exists() or not any((tmp_path / ".baselines").rglob("*.json"))


def test_unreadable_report_with_recorded_identity_is_unknown(tmp_path, monkeypatch):
    import os

    directory = tmp_path / "saved"
    value = journaled(directory)
    reporting.write_report(value, directory, preserve_evidence=True)
    storage.update_metadata(directory, {"id": directory.name, "state": states.RUN_COMPLETED})
    facts = storage.report_facts(directory / "report.json")
    storage.update_metadata(directory, {"report_identity": storage.validated_report_identity(
        directory / "report.json", facts)})
    meta = storage.read_metadata(directory)
    assert storage.report_ownership(directory, meta=meta) == storage.REPORT_OWNS

    def eio(*args, **kwargs):
        raise OSError(errno.EIO, "Input/output error")

    real_open = os.open

    def flaky(path, flags, *args, **kwargs):
        if os.path.basename(str(path)) == "report.json" and not flags & (os.O_WRONLY | os.O_RDWR):
            raise OSError(errno.EIO, "Input/output error")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(storage, "_report_fields", eio)
    storage.report_facts.cache_clear()
    monkeypatch.setattr(os, "open", flaky)
    assert storage.report_ownership(directory, meta=meta) == storage.REPORT_UNKNOWN
    assert storage.run_recovery(directory, meta)["state"] != states.RECOVERY_GIVEN_UP


def test_writer_id_is_known_before_the_journal_opens(tmp_path):
    value = report(RunConfig.model_validate(config(retention="all")))
    writer = EvidenceWriter(tmp_path / "new", value.manifest, started_at=value.started_at)
    early = writer.journal_id
    assert isinstance(early, str) and len(early) == 32 and int(early, 16) >= 0
    writer.close()
    assert storage.journal_id(tmp_path / "new") == early == writer.journal_id
    existing = journaled(tmp_path / "old").journal_id
    again = EvidenceWriter(tmp_path / "old", value.manifest, started_at=value.started_at)
    again.close()
    assert again.journal_id == existing == storage.journal_id(tmp_path / "old")


def record_identity(directory):
    facts = storage.report_facts(directory / "report.json")
    storage.update_metadata(directory, {"report_identity": storage.validated_report_identity(
        directory / "report.json", facts)})
    return storage.read_metadata(directory)


async def test_saved_report_gate_uses_the_recorded_identity(tmp_path, monkeypatch):
    directory = tmp_path / "saved"
    reporting.write_report(journaled(directory), directory, preserve_evidence=True)
    storage.update_metadata(directory, {"id": directory.name, "state": states.RUN_COMPLETED})
    record_identity(directory)
    parsed = []
    real = storage.report_facts

    def counting(*args, **kwargs):
        parsed.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(storage, "report_facts", counting)
    async with client_for(tmp_path) as client:
        assert (await client.get("/api/runs/saved/report.json")).status_code == 200
    assert parsed == []


def test_fast_path_falls_back_when_the_prefix_lacks_journal_id(tmp_path):
    directory = tmp_path / "saved"
    value = journaled(directory)
    data = json.loads(value.model_dump_json())
    owner = data.pop("journal_id")
    keys = list(data)
    data = {**{key: data[key] for key in keys[:keys.index("manifest") + 1]}, "journal_id": owner,
            **{key: data[key] for key in keys[keys.index("manifest") + 1:]}}
    (directory / "report.json").write_text(json.dumps(data))
    storage.write_metadata(directory, {"id": directory.name, "state": states.RUN_COMPLETED})
    meta = record_identity(directory)
    assert meta["report_identity"] is not None
    assert storage.report_ownership(directory, meta=meta) == storage.REPORT_OWNS


def test_unknown_ownership_keeps_the_newer_runs_summary(tmp_path, monkeypatch):
    # An older run's valid report beside the newer run's journal, whose report save failed.
    directory = tmp_path / "run"
    directory.mkdir()
    build(directory, "other", "intact", "saved")
    meta = json.loads((directory / ".web.json").read_text())
    storage.write_metadata(directory, {**meta, "run_id": "newer"})

    def unreadable(_directory):
        raise OSError(errno.EIO, "transient read error")

    monkeypatch.setattr(storage, "journal_id", unreadable)
    assert storage.derived_run_metadata(directory)[1:] == ({}, ())
    storage.reconcile_run_metadata(directory)
    assert (directory / "summary.json").exists()
    assert json.loads((directory / ".web.json").read_text())["run_id"] == "newer"


@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_startup_sweep_keeps_the_newer_runs_summary_while_ownership_is_unknown(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    directory.mkdir()
    build(directory, "other", "intact", "saved")
    meta = json.loads((directory / ".web.json").read_text())
    storage.write_metadata(directory, {**meta, "run_id": "newer"})
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()
    unreadable(monkeypatch, "evidence.jsonl")
    async with served(tmp_path):  # the startup sweep runs here
        pass
    assert (directory / "summary.json").exists()
    assert json.loads((directory / ".web.json").read_text())["run_id"] == "newer"


def unknown_owner_run(tmp_path, monkeypatch):
    # An older run's valid report beside the newer run's journal; the journal ID cannot be read now.
    directory = tmp_path / "run"
    directory.mkdir()
    build(directory, "other", "intact", "full_disk")
    storage.write_metadata(directory, {"id": directory.name, "state": states.RUN_COMPLETED})
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()
    unreadable(monkeypatch, "evidence.jsonl")
    assert storage.report_ownership(directory) == storage.REPORT_UNKNOWN
    return directory


def no_baselines(root):
    return not (root / ".baselines").exists() or not any((root / ".baselines").rglob("*.json"))


async def test_web_baseline_waits_while_ownership_is_unknown(tmp_path, monkeypatch):
    unknown_owner_run(tmp_path, monkeypatch)
    async with client_for(tmp_path) as client:
        response = await client.post("/api/baselines", json={"run_id": "run", "name": "x"})
    assert response.status_code == 409, response.text
    assert "Wait for the run report" in response.text
    assert no_baselines(tmp_path)


def test_cli_baseline_waits_while_ownership_is_unknown(tmp_path, monkeypatch, capsys):
    directory = unknown_owner_run(tmp_path, monkeypatch)
    code = main(["baseline", "save", str(directory), "--name", "x", "--runs-dir", str(tmp_path)])
    output = capsys.readouterr()
    assert code not in (0, None)
    assert "try again" in output.out + output.err
    assert no_baselines(tmp_path)


@pytest.mark.parametrize("form", ["name", "destination"])
@pytest.mark.parametrize("alias", ["symlink", "uppercase"])
def test_cli_baseline_waits_for_an_aliased_report(tmp_path, monkeypatch, capsys, alias, form):
    directory = unknown_owner_run(tmp_path, monkeypatch)
    if alias == "uppercase":
        source = directory / "REPORT.JSON"
        if not source.exists():
            pytest.skip("case-sensitive file system")
    else:
        source = tmp_path / "saved-report.json"
        source.symlink_to(directory / "report.json")
    destination = tmp_path / "out.json"
    target = ["--name", "x"] if form == "name" else [str(destination)]
    code = main(["baseline", "save", str(source), *target, "--runs-dir", str(tmp_path)])
    output = capsys.readouterr()
    assert code not in (0, None)
    assert "try again" in output.out + output.err
    assert no_baselines(tmp_path) and not destination.exists()


def test_load_report_refuses_a_conflict_report_through_a_symlink(tmp_path):
    from giraffe.cli_parser import load_report

    directory = tmp_path / "saved"
    build(directory, "other", "different", "saved")
    assert storage.report_ownership(directory) == storage.REPORT_CONFLICT
    alias = tmp_path / "saved-report.json"
    alias.symlink_to(directory / "report.json")
    with pytest.raises(ValueError) as caught:
        load_report(alias)
    assert storage.RECOVERY_DESTINATION_GUIDANCE in str(caught.value)


def test_cli_baseline_reports_a_symlink_loop_as_a_cli_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path("report-alias.json").symlink_to("report-alias.json")
    code = main(["baseline", "save", "report-alias.json", "baseline.json"])
    output = capsys.readouterr()
    assert code == 4
    assert "Not a regular report file" in output.out + output.err
    assert not Path("baseline.json").exists()


def refused_owner_run(tmp_path, monkeypatch, ownership):
    """A completed run whose report is refused (CONFLICT) or unconfirmed (UNKNOWN) against its journal."""
    if ownership == storage.REPORT_UNKNOWN:
        return unknown_owner_run(tmp_path, monkeypatch)
    directory = tmp_path / "run"
    directory.mkdir()
    build(directory, "other", "different", "full_disk")
    storage.write_metadata(directory, {"id": directory.name, "state": states.RUN_COMPLETED})
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()
    assert storage.report_ownership(directory) == storage.REPORT_CONFLICT
    return directory


def durable_state(directory):
    def snapshot(name):
        path = directory / name
        return (path.read_bytes(), path.stat().st_mtime_ns) if path.exists() else None
    return snapshot("report.json"), snapshot("report.html")


PERSIST_SITES = ["web_baseline", "cli_baseline_name", "cli_baseline_destination", "web_compare", "cli_report_html",
                 "finished_page"]


@pytest.mark.parametrize("ownership", [storage.REPORT_CONFLICT, storage.REPORT_UNKNOWN])
@pytest.mark.parametrize("site", PERSIST_SITES)
async def test_every_persist_site_refuses_an_unowned_report(tmp_path, monkeypatch, capsys, site, ownership):
    reference = None
    if site == "web_compare":  # a saved baseline from another run, saved before the fault starts
        base = tmp_path / "base"
        base.mkdir()
        build(base, "own", "same", "full_disk")
        data = json.loads((base / "report.json").read_text())
        data["run_id"] = "base-run"  # a baseline from a different run
        (base / "report.json").write_text(json.dumps(data))
        storage.write_metadata(base, {"id": "base", "state": states.RUN_COMPLETED})
        assert main(["baseline", "save", str(base), "--name", "ref", "--runs-dir", str(tmp_path)]) in (0, None)
        reference = next(iter(web.baselines.saved_baselines(tmp_path)))["id"]
        capsys.readouterr()
    directory = refused_owner_run(tmp_path, monkeypatch, ownership)
    before = durable_state(directory)
    destination = tmp_path / "out.json"
    html = tmp_path / "out.html"
    if site in ("web_baseline", "web_compare"):
        async with client_for(tmp_path) as client:
            if site == "web_baseline":
                response = await client.post("/api/baselines", json={"run_id": "run", "name": "x"})
            else:
                response = await client.post("/api/runs/run/compare", json={"baseline_id": reference})
        assert response.status_code == 409, response.text
        if ownership == storage.REPORT_UNKNOWN:
            assert "Wait for the run report" in response.text
    elif site == "finished_page":  # the gate of the web after_run and CLI end-of-run report.html writers
        assert storage.finished_page_due(directory) is False
    else:
        target = {"cli_baseline_name": ["baseline", "save", str(directory), "--name", "x", "--runs-dir", str(tmp_path)],
                  "cli_baseline_destination": ["baseline", "save", str(directory), str(destination),
                                               "--runs-dir", str(tmp_path)],
                  "cli_report_html": ["report", str(directory), "--html", "--output", str(html)]}[site]
        code = main(target)
        output = capsys.readouterr()
        assert code not in (0, None)
        if ownership == storage.REPORT_UNKNOWN:
            assert "try again" in output.out + output.err
    assert durable_state(directory) == before
    assert not destination.exists() and not html.exists()
    if site != "web_compare":
        assert no_baselines(tmp_path)


@pytest.mark.parametrize("r, j, m", [("own", "same", "full_disk"), ("corrupt", "same", "full_disk")])
def test_finished_page_still_due_for_owned_and_unowned_reports(tmp_path, r, j, m):
    directory = tmp_path / "run"
    directory.mkdir()
    build(directory, r, j, m)
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()
    assert storage.report_ownership(directory) in (storage.REPORT_OWNS, storage.REPORT_NOT_OWNS)
    assert storage.finished_page_due(directory) is True
