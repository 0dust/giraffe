"""Saved artifacts must belong to the run whose URL serves them."""

import errno
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from giraffe import reporting, report_html, run_wire, states, storage, web
from giraffe.evidence import EvidenceWriter
from giraffe.models import RunConfig
from tests.test_web import config, report


def saved_run(root):
    directory = root / "saved"
    older = report(RunConfig.model_validate(config(retention="all")))
    older.run_id = "older-report"
    older.requests[0].scenario = "generation"
    older.requests[0].condition_id = "generation"
    reporting.write_report(older, directory)
    return directory, older


def fail_replacement(directory, monkeypatch, *, full_disk=False):
    newer = report(RunConfig.model_validate(config()))
    newer.run_id = "newer-report"
    writer = EvidenceWriter(directory, newer.manifest, started_at=newer.started_at)
    writer.record_finished(newer.requests[0])
    writer.close()
    replace = Path.replace
    blocked = {"report.json", "summary.json", ".web.json"} if full_disk else {"report.json"}

    def full(source, target):
        target = Path(target)
        if target.parent == directory and target.name in blocked:
            raise OSError(errno.ENOSPC, "full")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", full)
        with pytest.raises(reporting.ReportWriteError) as raised:
            reporting.write_report(newer, directory)
        message = reporting.save_failure_summary(newer, directory, raised.value)
        final = {"id": directory.name, "state": states.RUN_ERROR, "run_id": newer.run_id,
                 "error": message, "error_kind": states.ERROR_KIND_REPORT_UNSAVED}
        if full_disk:
            with pytest.raises(OSError, match="full"):
                storage.update_metadata(directory, final)
        else:
            storage.update_metadata(directory, final)


@asynccontextmanager
async def client_for(root):
    # No startup sweep: exercise reads of the failed export as it was left on disk.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web.create_app(root)),
                                base_url="http://localhost:8787") as client:
        yield client


@pytest.mark.parametrize("warm", [False, True], ids=["cold-error", "warm-success"])
@pytest.mark.parametrize("reader", ["local", "helper", "child"])
async def test_retained_journal_detail_rechecks_transient_ownership(tmp_path, monkeypatch, warm, reader):
    directory = tmp_path / "saved"
    value = report(RunConfig.model_validate(config()))
    writer = EvidenceWriter(directory, value.manifest)
    writer.record_finished(value.requests[0])
    writer.close()
    value.journal_coverage = writer.coverage
    reporting.write_report(value, directory, preserve_evidence=True)
    storage.update_metadata(directory, {"id": directory.name, "state": states.RUN_COMPLETED})
    before = (directory / ".web.json").read_bytes()
    calls = []
    if reader != "local":
        monkeypatch.setattr(web, "_ISOLATED_REPORT_BYTES", 0)
        monkeypatch.setattr(web, "_IN_REPORT_PROCESS", reader == "child")

        def read(*args):
            calls.append(1)
            return 200, json.dumps(run_wire.saved_run_detail(directory, value)).encode()

        monkeypatch.setattr(web._ReportProcess, "read", read)
    original_open = os.open

    def unreadable(path, flags, *args, **kwargs):
        if not flags & (os.O_WRONLY | os.O_RDWR) and Path(path) == directory / "evidence.jsonl":
            raise OSError(errno.EIO, "Input/output error")
        return original_open(path, flags, *args, **kwargs)

    async with client_for(tmp_path) as client:
        url = "/api/runs/saved"
        if warm:
            assert (await client.get(url)).json()["report"] is not None
        with monkeypatch.context() as fault:
            fault.setattr(os, "open", unreadable)
            unavailable = (await client.get(url)).json()
            assert unavailable["report"] is None
            assert unavailable["state"] == states.RUN_ERROR and unavailable["terminal"]
            assert "ownership could not be verified" in unavailable["error"]
        restored = (await client.get(url)).json()
        assert restored["state"] == states.RUN_COMPLETED and restored["report"] is not None
        assert restored["error"] is None
    assert (directory / ".web.json").read_bytes() == before
    assert len(calls) == (2 + int(warm) if reader == "helper" else 0)


async def test_markerless_failure_keeps_the_earlier_report_out_of_all_run_views(tmp_path, monkeypatch):
    directory, _ = saved_run(tmp_path)
    storage.update_metadata(directory, {"id": directory.name, "state": states.RUN_RUNNING,
                                       "owner_host": "other-host", "heartbeat_at": "2000-01-01T00:00:00Z"})
    prefix = "/api/runs/saved"
    async with client_for(tmp_path) as client:
        assert (await client.get(prefix + "/performance")).status_code == 200
        fail_replacement(directory, monkeypatch, full_disk=True)
        detail = (await client.get(prefix)).json()
        history = (await client.get("/api/runs")).json()["runs"][0]
        events = (await client.get(prefix + "/events")).json()
        for view in (detail, history, events):
            assert view["state"] == states.RUN_ERROR and view["terminal"]
            assert view["recovery"]["state"] == states.RECOVERY_GIVEN_UP
        assert detail["report"] is None
        assert "Move the existing report.json" in detail["error"]
        for route in ("performance", "report.json", "report.html"):
            assert (await client.get(prefix + "/" + route)).status_code == 404
        storage.set_kept(directory, False)
        released = (await client.get(prefix)).json()
        assert released["state"] == states.RUN_ERROR and released["terminal"]
        assert released["recovery"]["state"] == states.RECOVERY_NONE
        storage.update_metadata(directory, {"heartbeat_at": web._now()})
        live_owner = (await client.get(prefix)).json()
        assert live_owner["state"] == states.RUN_RUNNING and not live_owner["terminal"]
        assert live_owner["report"] is None


@pytest.mark.parametrize("isolated", [False, True])
async def test_performance_rechecks_ownership_before_warm_and_cold_cache(tmp_path, monkeypatch, isolated):
    directory, _ = saved_run(tmp_path)
    calls = []
    if isolated:
        monkeypatch.setattr(web, "_ISOLATED_REPORT_BYTES", 0)

        def read(*args):
            calls.append(1)
            return 200, b'{"selected_target":"local"}'

        monkeypatch.setattr(web._ReportProcess, "read", read)
    async with client_for(tmp_path) as client:
        url = "/api/runs/saved/performance"
        before = await client.get(url)
        assert before.status_code == 200
        fail_replacement(directory, monkeypatch)
        assert (await client.get(url)).status_code == 404
        assert (await client.get(url, params={"target": "local"})).status_code == 404
    assert calls == ([1] if isolated else [])


@pytest.mark.parametrize("route", [
    "requests/request-one", "conditions/generation/requests", "config.json",
    "reproduction.json", "report.json", "report.html",
])
async def test_saved_artifacts_reject_a_preserved_earlier_report(tmp_path, monkeypatch, route):
    directory, _ = saved_run(tmp_path)
    assert report_html.write_report_html(directory).status == report_html.WRITTEN
    async with client_for(tmp_path) as client:
        url = "/api/runs/saved/" + route
        assert (await client.get(url)).status_code == 200  # Warm every relevant cache.
        before = (directory / "report.json").read_bytes()
        fail_replacement(directory, monkeypatch)
        assert (directory / "report.json").read_bytes() == before
        assert (await client.get(url)).status_code == 404
        if route == "report.html":
            (directory / "report.html").unlink(missing_ok=True)
            assert (await client.get(url)).status_code == 404


@pytest.mark.parametrize("extension", ["json", "html"])
async def test_download_rechecks_ownership_after_response_is_created(tmp_path, monkeypatch, extension):
    directory, _ = saved_run(tmp_path)
    assert report_html.write_report_html(directory).status == report_html.WRITTEN
    original = web._ReportDownload.__call__

    async def fail_then_send(response, *args):
        fail_replacement(directory, monkeypatch)
        return await original(response, *args)

    monkeypatch.setattr(web._ReportDownload, "__call__", fail_then_send)
    async with client_for(tmp_path) as client:
        response = await client.get(f"/api/runs/saved/report.{extension}")
    assert response.status_code == 404
    assert json.loads((directory / "report.json").read_text())["run_id"] == "older-report"


@pytest.mark.parametrize("extension", ["json", "html"])
@pytest.mark.parametrize("phase", ["before_generation", "after_generation"])
async def test_download_rechecks_ownership_around_generation(tmp_path, monkeypatch, extension, phase):
    directory, _ = saved_run(tmp_path)
    original = web._ReportDownload.generate

    def generate(response, output):
        if phase == "before_generation":
            fail_replacement(directory, monkeypatch)
        original(response, output)
        if phase == "after_generation":
            fail_replacement(directory, monkeypatch)

    monkeypatch.setattr(web._ReportDownload, "generate", generate)
    async with client_for(tmp_path) as client:
        response = await client.get(f"/api/runs/saved/report.{extension}")
    assert response.status_code == 404
