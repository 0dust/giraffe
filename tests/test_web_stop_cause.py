"""Stop outcomes stay consistent through live views and report export."""

import asyncio
import json
import os
import socket
import threading
from datetime import datetime, timezone

import pytest

from giraffe import evidence, web
from giraffe.storage import write_metadata
from tests.test_runner import FakeClient, client as client, config
from tests.test_stop_cause_contract import assert_stop_contract, wait_event
from tests.test_ux_results import run_render_checks
from tests.test_web import browser, finished, start


@pytest.mark.parametrize("kind,text,announced", [
    ("request_budget", "maximum request budget reached", None),
    ("user", "cancelled by user", "user"),
])
async def test_live_cli_journal_uses_announced_cause(tmp_path, monkeypatch, kind, text, announced):
    monkeypatch.setattr(web, "_EVENT_WAIT_SECONDS", .001)
    directory = tmp_path / "cli"
    directory.mkdir()
    write_metadata(directory, {"id": directory.name, "state": "running",
        "heartbeat_at": datetime.now(timezone.utc).isoformat(),
        "owner_pid": os.getpid(), "owner_host": socket.gethostname(), "config": config().model_dump(mode="json")})
    (directory / "evidence.jsonl").write_text(json.dumps({"type": "stop_cause",
        "stop_cause": {"kind": kind, "text": text, "scope": None}}) + "\n")
    async with browser(tmp_path) as api:
        detail = (await api.get("/api/runs/cli")).json()
        row = (await api.get("/api/runs")).json()["runs"][0]
        feed = (await api.get("/api/runs/cli/events?after=0")).json()
        assert detail["stop_kind"] == row["stop_kind"] == feed["stop_kind"] == announced
        for surface in (detail, row, feed):
            assert surface["abort_reason"] == (text if announced else None)


async def test_cli_listing_does_not_copy_request_rows(tmp_path, monkeypatch):
    directory = tmp_path / "cli"
    directory.mkdir()
    write_metadata(directory, {"id": directory.name, "state": "running",
        "heartbeat_at": datetime.now(timezone.utc).isoformat(),
        "owner_pid": os.getpid(), "owner_host": socket.gethostname(), "config": config().model_dump(mode="json")})
    (directory / "evidence.jsonl").write_text(json.dumps({"type": "record", "request_slot": 0, "budget_request_slot": 0,
        "record": {"id": "request-sentinel", "target": "service", "status": "completed"}}) + "\n")
    original = web.deepcopy
    copied = []

    def copy(value, *args, **kwargs):
        if isinstance(value, dict) and any(isinstance(row, dict) and row.get("id") == "request-sentinel"
                                          for row in value.values()):
            copied.append(value)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(web, "deepcopy", copy)
    async with browser(tmp_path) as api:
        assert (await api.get("/api/runs")).status_code == 200
        assert copied == []
        assert (await api.get("/api/runs/cli")).json()["live_requests"][0]["id"] == "request-sentinel"
        assert len(copied) == 1
        copied.clear()
        assert (await api.get("/api/runs")).status_code == 200
        assert copied == []


@pytest.mark.parametrize("cause,expected", [
    ({"kind": "user", "text": "cancelled by user", "scope": None, "future_field": "ignored"}, "user"),
    ({"kind": [], "text": {}}, None),
    (["user"], None),
    ("user", None),
])
async def test_saved_malformed_cause_keeps_detail_and_listing_readable(tmp_path, client, cause, expected):
    async with browser(tmp_path) as api:
        identifier = await start(api, config(samples=2, concurrency=1).model_dump(mode="json"))
        await finished(api, identifier)
    path = tmp_path / identifier / "report.json"
    report = json.loads(path.read_text())
    report["observations"]["stop_cause"] = cause
    path.write_text(json.dumps(report))
    async with browser(tmp_path) as api:
        response = await api.get(f"/api/runs/{identifier}")
        assert response.status_code == 200
        detail = response.json()
        row = (await api.get("/api/runs")).json()["runs"][0]
        assert not detail["error"] and not row["error"]
        assert detail["stop_kind"] == row["stop_kind"] == expected


async def test_summary_only_export_failure_keeps_stop_outcome(tmp_path, client, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(web, "write_report", fail)
    FakeClient.delay = .2
    async with browser(tmp_path) as api:
        identifier = await start(api, config(samples=6, concurrency=1, max_requests=None).model_dump(mode="json"))
        await wait_event(api, identifier, "request_started")
        await api.post(f"/api/runs/{identifier}/cancel", json={})
        detail = await finished(api, identifier)
        feed = (await api.get(f"/api/runs/{identifier}/events?after=0")).json()
        row = (await api.get("/api/runs")).json()["runs"][0]
        summary = json.loads((tmp_path / identifier / "summary.json").read_text())
        metadata = json.loads((tmp_path / identifier / ".web.json").read_text())
        # The journal is intact, so the run stays recoverable beside summary.json (F14, #223).
        assert detail["state"] == "interrupted" and detail["recoverable"] and detail["report"] is None
        for surface in (detail, feed, row, summary, metadata, feed["events"][-1]):
            assert surface["stop_kind"] == "user"
            assert surface["abort_reason"] == "cancelled by user"


@pytest.mark.realtime(reason="runs a web job and renders its page in a Node subprocess")
async def test_summary_only_run_saved_before_check_reasons_keeps_its_unselected_checks(tmp_path, client, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(web, "write_report", fail)
    async with browser(tmp_path) as api:
        identifier = await start(api, config().model_dump(mode="json"))
        coded = await finished(api, identifier)
        path = tmp_path / identifier / "summary.json"
        summary = json.loads(path.read_text())
        for row in summary["checks"]:
            row.pop("reasons", None)
            row["summary"] = "Reworded."
        # A selected check that was skipped stays a result.
        summary["checks"].append({"id": "serving", "target": "other", "title": "Serving", "status": "skipped", "summary": "Off."})
        path.write_text(json.dumps(summary))
        uncoded = (await api.get(f"/api/runs/{identifier}")).json()
    assert coded["report"] is None and uncoded["report"] is None
    unselected = {name: {row["id"] for row in detail["summary"]["checks"] if row.get("reasons") == [
        {"code": "not_selected", "params": {}}]} for name, detail in (("coded", coded), ("uncoded", uncoded))}
    assert unselected["uncoded"] == unselected["coded"] == {row["id"] for row in summary["checks"]} - {"serving"}
    run_render_checks(f"""
state.detail={json.dumps(uncoded)};renderDetail();
assert.match(document.querySelector('.check-count').textContent,/^2 checks · 1 need attention · 1 passed/);
""", dom=True)


def _save_summary_run(root, name, checks):
    directory = root / name
    directory.mkdir()
    write_metadata(directory, {"id": name, "state": "error", "error": "Disk full.",
                               "config": config(checks=["serving"]).model_dump(mode="json")})
    (directory / "summary.json").write_text(json.dumps({
        "run_id": name, "overall": "pass", "started_at": "2026-12-12T00:00:00Z", "error": "Disk full.", "checks": checks}))


SAVED_ROW = {"id": "serving", "target": "service", "title": "Serving", "status": "pass", "summary": "Recorded."}


@pytest.mark.realtime(reason="reads saved runs through the web app; no asserted durations")
@pytest.mark.parametrize("checks", [[None], [SAVED_ROW, "row"], "rows"])
async def test_a_malformed_summary_does_not_hide_other_runs(tmp_path, checks):
    _save_summary_run(tmp_path, "healthy", [SAVED_ROW])
    _save_summary_run(tmp_path, "malformed", checks)
    async with browser(tmp_path) as api:
        history = await api.get("/api/runs")
        assert history.status_code == 200
        rows = {row["id"]: row for row in history.json()["runs"]}
        assert rows["healthy"]["overall"] == "pass" and rows["healthy"]["check_counts"]["pass"] == 1
        assert rows["malformed"]["error"] == "Saved run files are unreadable."
        assert (await api.get("/api/runs/malformed")).status_code == 200
        assert (await api.get("/api/runs/malformed/events?after=0")).status_code == 200


@pytest.mark.realtime(reason="renders the run page in a Node subprocess")
@pytest.mark.parametrize("reasons", [[None], {"code": "not_selected"}, "not_selected", None, [{"code": 1}, []]])
async def test_malformed_summary_reasons_keep_the_other_saved_checks_visible(tmp_path, reasons):
    _save_summary_run(tmp_path, "saved", [SAVED_ROW, {**SAVED_ROW, "id": "load", "status": "skipped", "reasons": reasons},
                                          {**SAVED_ROW, "target": "other", "status": "skipped", "reasons": reasons}])
    async with browser(tmp_path) as api:
        detail = (await api.get("/api/runs/saved")).json()
    run_render_checks(f"""
state.detail={json.dumps(detail)};renderDetail();
assert.match(document.querySelector('.check-count').textContent,/^2 checks · 1 need attention · 1 passed/);
assert.equal(document.querySelector('.checks-not-selected summary').textContent,'Not selected: Load test');
""", dom=True)


async def test_cancellation_during_evidence_close_preserves_head_fallback_and_journals_cause(tmp_path, client, monkeypatch):
    from giraffe.evidence import EvidenceWriter

    entered, release = threading.Event(), threading.Event()
    workers = []
    close, initialize, write = EvidenceWriter.close, web._RunThread.__init__, web.write_report

    def hold_close(writer):
        entered.set()
        assert release.wait(5)
        close(writer)

    def worker_init(worker, *args, **kwargs):
        initialize(worker, *args, **kwargs)
        workers.append(worker)

    monkeypatch.setattr(EvidenceWriter, "close", hold_close)
    monkeypatch.setattr(web._RunThread, "__init__", worker_init)
    monkeypatch.setattr(web, "write_report", lambda *args, **kwargs: write(
        *args, **{**kwargs, "preserve_evidence": True}))
    try:
        async with browser(tmp_path) as api:
            identifier = await start(api, config(samples=2, concurrency=1, max_requests=None).model_dump(mode="json"))
            assert await asyncio.to_thread(entered.wait, 5)
            workers[0].request_stop(cancel=True)
            for _ in range(500):
                if workers[0].cancel_delivered:
                    break
                await asyncio.sleep(.001)
            assert workers[0].cancel_delivered
            release.set()
            detail, _ = await assert_stop_contract(api, tmp_path, identifier, "cancelled")
            assert detail["abort_reason"] == "run cancelled"
    finally:
        release.set()


@pytest.mark.parametrize("kind,reason", [("user", "cancelled by user"), ("duration", "maximum run duration reached")])
async def test_web_metadata_persists_announced_cause_before_cancel(tmp_path, client, monkeypatch, kind, reason):
    from giraffe import runner

    release, trigger = threading.Event(), threading.Event()
    emit, write = runner._Run.emit, web.write_report

    def hold_announced(run, event, *args, **kwargs):
        emit(run, event, *args, **kwargs)
        if event == "request_started" and kind == "duration":
            assert trigger.wait(5)
            run.deadline = 0
            run.stop_reason()
        if event == "run_stopping":
            assert release.wait(5)

    monkeypatch.setattr(runner._Run, "emit", hold_announced)
    monkeypatch.setattr(web, "write_report", lambda *args, **kwargs: write(
        *args, **{**kwargs, "preserve_evidence": True}))
    FakeClient.delay = .2
    try:
        async with browser(tmp_path) as api:
            identifier = await start(api, config(samples=6, concurrency=1, max_requests=None).model_dump(mode="json"))
            await wait_event(api, identifier, "request_started")
            path = tmp_path / identifier / ".web.json"
            initial = json.loads(path.read_text())
            assert initial["stop_kind"] is initial["abort_reason"] is None
            if kind == "duration":
                trigger.set()
            else:
                await api.post(f"/api/runs/{identifier}/cancel", json={})
            for _ in range(500):
                metadata = json.loads(path.read_text())
                if metadata["stop_kind"] == kind:
                    break
                await asyncio.sleep(.001)
            else:
                pytest.fail("Runner announcement was not saved")
            assert metadata["abort_reason"] == reason
            ack = (await api.post(f"/api/runs/{identifier}/cancel", json={})).json()
            assert ack["stop_kind"] == kind
            assert ack["abort_reason"] == reason
            release.set()
            await assert_stop_contract(api, tmp_path, identifier, kind)
    finally:
        trigger.set()
        release.set()


async def test_web_live_export_uses_runner_finished_fields(tmp_path, client, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    write = web.write_report

    def export(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return write(*args, **kwargs)

    monkeypatch.setattr(web, "write_report", export)
    try:
        async with browser(tmp_path) as api:
            identifier = await start(api, config(samples=4, concurrency=1, max_requests=1).model_dump(mode="json"))
            assert await asyncio.to_thread(entered.wait, 5)
            detail = (await api.get(f"/api/runs/{identifier}")).json()
            row = (await api.get("/api/runs")).json()["runs"][0]
            feed = (await api.get(f"/api/runs/{identifier}/events?after=0")).json()
            for _ in range(500):
                meta = json.loads((tmp_path / identifier / ".web.json").read_text())
                if meta.get("stop_kind") == "request_budget":
                    break
                await asyncio.sleep(.001)
            for surface in (detail, row, feed, meta):
                assert surface["state"] == "running"
                assert surface["stop_kind"] == "request_budget"
                assert surface["abort_reason"] == "maximum request budget reached"
            release.set()
            assert (await finished(api, identifier))["stop_kind"] == "request_budget"
    finally:
        release.set()


async def test_events_poll_paused_across_recovery_stays_consistent(tmp_path, client, monkeypatch):
    import httpx
    from giraffe import runner
    from giraffe.evidence import recover_evidence

    suite, write = runner.run_suite, web.write_report

    async def interrupted(cfg, *, progress, stop_event, **kwargs):
        def stop(event):
            if event["event"] not in {"run_stopping", "run_finished"}:
                progress(event)
            if event["event"] == "request_started":
                stop_event.set()
        await suite(cfg, progress=stop, stop_event=stop_event, **kwargs)
        raise asyncio.CancelledError

    monkeypatch.setattr(web, "run_suite", interrupted)
    monkeypatch.setattr(web, "write_report", lambda *args, **kwargs: write(
        *args, **{**kwargs, "preserve_evidence": True}))
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 60.0)
    app = web.create_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8787") as api:
        async with app.router.lifespan_context(app):
            identifier = await start(api, config(max_requests=None).model_dump(mode="json"))
            detail = await finished(api, identifier)
            assert detail["state"] == "interrupted" and detail["recoverable"]
            feed = (await api.get(f"/api/runs/{identifier}/events")).json()
            assert feed["stop_kind"] is None and feed["recoverable"]
            cursor = feed["seq"]
            directory = tmp_path / identifier
            assert not (directory / "report.json").exists()

            def complete_recovery():
                meta = json.loads((directory / ".web.json").read_text())
                recovered = recover_evidence(directory, meta)
                assert recovered is not None
                write(recovered, directory, preserve_evidence=True)
                meta.update(runner.finished_fields(runner.cause_of(recovered), recovered.abort_reason))
                write_metadata(directory, meta)

            original_threadpool = web.run_in_threadpool
            recovered_once = False

            async def pause_across_recovery(func, *args, **kwargs):
                nonlocal recovered_once
                result = await original_threadpool(func, *args, **kwargs)
                if not recovered_once:
                    recovered_once = True
                    # Complete recovery immediately after the first threadpool read returns.
                    complete_recovery()
                return result

            monkeypatch.setattr(web, "run_in_threadpool", pause_across_recovery)
            poll = (await api.get(f"/api/runs/{identifier}/events?after={cursor}")).json()
            assert recovered_once
            assert poll["terminal"] is True
            if poll["recoverable"]:
                assert poll["events"] == [] and poll["stop_kind"] is None
                next_poll = (await api.get(f"/api/runs/{identifier}/events?after={cursor}")).json()
                assert not next_poll["recoverable"]
                assert next_poll["stop_kind"] == "user"
                assert next_poll["seq"] == cursor + 1
                assert len(next_poll["events"]) == 1
                assert next_poll["events"][0]["event"] == "run_finished"
                assert next_poll["events"][0]["stop_kind"] == "user"
            else:
                assert poll["stop_kind"] == "user"
                assert poll["seq"] == cursor + 1
                assert len(poll["events"]) == 1
                assert poll["events"][0]["event"] == "run_finished"
                assert poll["events"][0]["stop_kind"] == "user"


@pytest.mark.parametrize("kind,reason", [
    (None, None),
    ("user", "cancelled by user"),
])
async def test_cli_listing_uses_metadata_stop_fields_without_reading_journal(tmp_path, monkeypatch, kind, reason):
    directory = tmp_path / "cli"
    directory.mkdir()
    write_metadata(directory, {"id": directory.name, "state": "running",
        "stop_kind": kind, "abort_reason": reason,
        "heartbeat_at": datetime.now(timezone.utc).isoformat(),
        "owner_pid": os.getpid(), "owner_host": socket.gethostname(), "config": config().model_dump(mode="json")})
    journal = directory / "evidence.jsonl"
    journal.write_text("".join(
        json.dumps({"type": "record", "request_slot": idx, "budget_request_slot": idx,
                    "record": {"id": f"req-{idx}", "target": "service", "status": "completed"}}) + "\n"
        for idx in range(50)
    ))
    tracked = []
    original_track = web._track_live_request
    monkeypatch.setattr(web, "_track_live_request", lambda *a, **kw: (tracked.append(a), original_track(*a, **kw))[1])
    opened = []
    original_open = type(journal).open

    def watch_open(self, *args, **kwargs):
        if self == journal:
            opened.append(self)
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(type(journal), "open", watch_open)
    async with browser(tmp_path) as api:
        row = (await api.get("/api/runs")).json()["runs"][0]
        assert row["stop_kind"] == kind
        assert row["abort_reason"] == reason
        assert tracked == []
        assert opened == []


async def test_cli_listing_journal_fallback_reads_bounded_tail_without_parsing_records(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_JOURNAL_STOP_TAIL_BYTES", 4096)
    directory = tmp_path / "cli"
    directory.mkdir()
    write_metadata(directory, {"id": directory.name, "state": "running",
        "heartbeat_at": datetime.now(timezone.utc).isoformat(),
        "owner_pid": os.getpid(), "owner_host": socket.gethostname(), "config": config().model_dump(mode="json")})
    padding = "x" * 2048
    lines = [
        json.dumps({"type": "record", "request_slot": idx, "budget_request_slot": idx,
                    "record": {"id": f"req-{idx}", "target": "service", "status": "completed", "output": padding}}) + "\n"
        for idx in range(30)
    ]
    lines.append(json.dumps({"type": "stop_cause",
                             "stop_cause": {"kind": "user", "text": "cancelled by user", "scope": None}}) + "\n")
    (directory / "evidence.jsonl").write_text("".join(lines))
    tracked = []
    original_track = web._track_live_request
    monkeypatch.setattr(web, "_track_live_request", lambda *a, **kw: (tracked.append(a), original_track(*a, **kw))[1])
    parsed_records = []
    original_loads = web.json.loads

    probing = []

    def watch_loads(raw, *args, **kwargs):
        value = original_loads(raw, *args, **kwargs)
        if not probing and isinstance(value, dict) and value.get("type") == "record":
            parsed_records.append(value)
        return value

    monkeypatch.setattr(web.json, "loads", watch_loads)
    # The intactness probe (journal_intact) validates lines exactly as recovery would;
    # only the listing's own parsing is under test here.
    original_usable = evidence.journal_header_usable

    def probe(line):
        probing.append(1)
        try:
            return original_usable(line)
        finally:
            probing.pop()

    monkeypatch.setattr(evidence, "journal_header_usable", probe)
    async with browser(tmp_path) as api:
        row = (await api.get("/api/runs")).json()["runs"][0]
        assert row["stop_kind"] == "user"
        assert row["abort_reason"] == "cancelled by user"
        assert tracked == []
        # No record is parsed beyond the intactness probe (#8).
        assert parsed_records == []


async def test_events_poll_paused_after_report_lookup_across_journal_removal(tmp_path, client, monkeypatch):
    import httpx
    from pathlib import Path
    from giraffe import runner
    from giraffe.evidence import recover_evidence

    suite, write = runner.run_suite, web.write_report

    async def interrupted(cfg, *, progress, stop_event, **kwargs):
        def stop(event):
            if event["event"] not in {"run_stopping", "run_finished"}:
                progress(event)
            if event["event"] == "request_started":
                stop_event.set()
        await suite(cfg, progress=stop, stop_event=stop_event, **kwargs)
        raise asyncio.CancelledError

    monkeypatch.setattr(web, "run_suite", interrupted)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 60.0)
    app = web.create_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8787") as api:
        async with app.router.lifespan_context(app):
            identifier = await start(api, config(max_requests=None).model_dump(mode="json"))
            detail = await finished(api, identifier)
            assert detail["state"] == "interrupted" and detail["recoverable"]
            feed = (await api.get(f"/api/runs/{identifier}/events")).json()
            assert feed["stop_kind"] is None and feed["recoverable"]
            cursor = feed["seq"]
            directory = tmp_path / identifier
            report_path = directory / "report.json"
            journal_path = directory / "evidence.jsonl"
            assert not report_path.exists() and journal_path.is_file()

            def complete_standard_recovery():
                meta = json.loads((directory / ".web.json").read_text())
                recovered = recover_evidence(directory, meta)
                assert recovered is not None
                # Standard web recovery writes report.json and removes evidence.jsonl.
                write(recovered, directory)
                assert report_path.is_file() and not journal_path.exists()
                meta.update(runner.finished_fields(runner.cause_of(recovered), recovered.abort_reason))
                write_metadata(directory, meta)

            original_is_file = Path.is_file
            triggered = False

            def pause_after_report_lookup(self):
                nonlocal triggered
                result = original_is_file(self)
                if not triggered and self == report_path and not result:
                    triggered = True
                    complete_standard_recovery()
                return result

            monkeypatch.setattr(Path, "is_file", pause_after_report_lookup)
            poll = (await api.get(f"/api/runs/{identifier}/events?after={cursor}")).json()
            assert triggered
            assert poll["terminal"] is True
            if poll["recoverable"]:
                assert poll["events"] == [] and poll["stop_kind"] is None
                next_poll = (await api.get(f"/api/runs/{identifier}/events?after={cursor}")).json()
                assert not next_poll["recoverable"]
                assert next_poll["stop_kind"] == "user"
                assert next_poll["seq"] == cursor + 1
                assert len(next_poll["events"]) == 1
                assert next_poll["events"][0]["event"] == "run_finished"
                assert next_poll["events"][0]["stop_kind"] == "user"
            else:
                assert poll["stop_kind"] == "user"
                assert poll["seq"] == cursor + 1
                assert len(poll["events"]) == 1
                assert poll["events"][0]["event"] == "run_finished"
                assert poll["events"][0]["stop_kind"] == "user"


async def test_cli_listing_journal_fallback_finds_stop_cause_before_large_request_tail(tmp_path, monkeypatch):
    directory = tmp_path / "cli"
    directory.mkdir()
    write_metadata(directory, {"id": directory.name, "state": "running",
        "heartbeat_at": datetime.now(timezone.utc).isoformat(),
        "owner_pid": os.getpid(), "owner_host": socket.gethostname(), "config": config().model_dump(mode="json")})
    padding = "x" * (100 * 1024)
    lines = [
        json.dumps({"type": "stop_cause",
                    "stop_cause": {"kind": "user", "text": "cancelled by user", "scope": None}}) + "\n",
        *[
            json.dumps({"type": "record", "request_slot": idx, "budget_request_slot": idx,
                        "record": {"id": f"req-{idx}", "target": "service", "status": "completed",
                                   "output": padding}}) + "\n"
            for idx in range(3)
        ],
    ]
    journal = directory / "evidence.jsonl"
    journal.write_text("".join(lines))
    assert journal.stat().st_size > web._JOURNAL_STOP_TAIL_BYTES
    tracked = []
    original_track = web._track_live_request
    monkeypatch.setattr(web, "_track_live_request", lambda *a, **kw: (tracked.append(a), original_track(*a, **kw))[1])
    parsed_records = []
    original_loads = web.json.loads

    probing = []

    def watch_loads(raw, *args, **kwargs):
        value = original_loads(raw, *args, **kwargs)
        if not probing and isinstance(value, dict) and value.get("type") == "record":
            parsed_records.append(value)
        return value

    monkeypatch.setattr(web.json, "loads", watch_loads)
    # The intactness probe (journal_intact) validates lines exactly as recovery would;
    # only the listing's own parsing is under test here.
    original_usable = evidence.journal_header_usable

    def probe(line):
        probing.append(1)
        try:
            return original_usable(line)
        finally:
            probing.pop()

    monkeypatch.setattr(evidence, "journal_header_usable", probe)
    async with browser(tmp_path) as api:
        row = (await api.get("/api/runs")).json()["runs"][0]
        assert row["stop_kind"] == "user"
        assert row["abort_reason"] == "cancelled by user"
        assert tracked == []
        assert parsed_records == []
        # Detail and events agree with the list row.
        detail = (await api.get("/api/runs/cli")).json()
        feed = (await api.get("/api/runs/cli/events?after=0")).json()
        assert detail["stop_kind"] == feed["stop_kind"] == "user"
        assert detail["abort_reason"] == feed["abort_reason"] == "cancelled by user"
