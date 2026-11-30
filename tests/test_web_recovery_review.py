"""PR 239 review: recovery-sweep invariants across every web surface.

I1 detail, list, events and the sweep agree on a row; I2 every failed recovery counts
toward backoff and the cap; I3 feeds and their asyncio.Event change only on the loop
thread; I4 nothing recreates a deleted run directory.
"""

import asyncio
import contextlib
import errno
import json
import threading

import httpx
import pytest

from giraffe import states, storage, web
from giraffe.web import create_app
from tests.test_web import finished, start, successful_runner
from tests.test_web_metadata_reconcile import WEB_THREADS_REALTIME, journal, meta_of, views

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@contextlib.asynccontextmanager
async def served(tmp_path, **kwargs):
    app = create_app(tmp_path, **kwargs)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://localhost:8787") as client:
            yield app, client


def closure_value(app, name):
    """Find a create_app local (e.g. unsaved_metadata) through the route closures."""
    seen, todo = set(), [route.endpoint for route in app.routes if hasattr(route, "endpoint")]
    while todo:
        function = todo.pop()
        if id(function) in seen or not hasattr(function, "__code__"):
            continue
        seen.add(id(function))
        for var, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if var == name:
                return value
            if callable(value):
                todo.append(value)
    raise LookupError(name)


def full(*args, **kwargs):
    raise OSError(errno.ENOSPC, "No space left on device")


async def events(client, identifier):
    response = await client.get(f"/api/runs/{identifier}/events")
    assert response.status_code == 200, response.text
    return response.json()


# #2 (I2): an F14 row (error/report_unsaved, intact journal) whose recovery keeps
# failing counts every attempt, backs off and stops at the cap.
async def test_f14_recovery_failures_count_and_stop_at_cap(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    journal(directory, {"state": states.RUN_ERROR, "error_kind": states.ERROR_KIND_REPORT_UNSAVED,
                        "error": "The report could not be saved. [error abcd1234]", "error_id": "abcd1234"})
    (directory / "summary.json").write_text(json.dumps({"error": "The report could not be saved."}))
    calls = []
    monkeypatch.setattr(web, "write_report", lambda *a, **k: calls.append(1) or full())
    for attempt in range(1, 7):
        async with served(tmp_path):
            pass
        meta = meta_of(directory)
        if attempt < 5:
            assert meta["state"] == states.RUN_INTERRUPTED, meta
            assert meta["recovery_attempts"] == attempt and meta["recovery_retry_at"] > 0
            storage.update_metadata(directory, {"recovery_retry_at": 1.0})  # skip the backoff wait
        else:
            assert meta["state"] == states.RUN_ERROR and meta["recovery_attempts"] == 5, meta
            assert meta["error_kind"] == states.ERROR_KIND_RECOVERY_FAILED
    assert len(calls) == 5  # the sixth sweep no longer retries


# #3 (I1): a valid report.json outranks a stale summary.json on every surface, and
# the sweep's early return removes the stale summary.
async def test_valid_report_outranks_stale_summary(tmp_path):
    from giraffe.cli import main

    directory = tmp_path / "run"
    journal(directory, {"state": states.RUN_INTERRUPTED})
    assert main(["report", str(directory)]) == 0
    (directory / "summary.json").write_text(json.dumps({"error": "stale summary"}))
    app = create_app(tmp_path)  # no lifespan: GET must not depend on the sweep
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://localhost:8787") as client:
        detail, row = await views(client, directory.name)
    assert detail["state"] == row["state"] == states.RUN_INTERRUPTED
    assert detail["report"] is not None and detail["error"] is None
    async with served(tmp_path):
        pass
    assert not (directory / "summary.json").exists()


# #4 (I3): flushing a cached final status from the sweep's worker thread never
# touches a feed's asyncio.Event off the loop thread.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_flush_unsaved_sets_feed_event_on_loop_thread(tmp_path, monkeypatch):
    monkeypatch.setattr("giraffe.web.run_suite", successful_runner)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 0.05)
    original = storage._write_metadata
    broken = {"on": True}

    def failing(directory, values):
        if broken["on"] and values.get("state") == states.RUN_COMPLETED:
            raise OSError(errno.ENOSPC, "No space left on device")
        original(directory, values)

    monkeypatch.setattr(storage, "_write_metadata", failing)
    threads = []
    setter = asyncio.Event.set
    monkeypatch.setattr(asyncio.Event, "set", lambda self: threads.append(threading.get_ident()) or setter(self))
    async with served(tmp_path) as (app, client):
        identifier = await start(client)
        await finished(client, identifier)
        unsaved = closure_value(app, "unsaved_metadata")
        assert identifier in unsaved
        threads.clear()
        broken["on"] = False
        for _ in range(200):
            if identifier not in unsaved and threads:
                break
            await asyncio.sleep(0.02)
        assert identifier not in unsaved and threads
        assert set(threads) == {threading.get_ident()}
        body = await events(client, identifier)
        assert body["state"] == states.RUN_COMPLETED and not body.get("error")
    assert meta_of(tmp_path / identifier)["state"] == states.RUN_COMPLETED


# #5 (I1): an F14 web run's live feed shows the derived state and recoverability,
# and follows background recovery once the disk accepts the report.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_events_feed_follows_f14_derivation_and_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr("giraffe.web.run_suite", successful_runner)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 0.05)
    original = web.write_report
    broken = {"on": True}

    def flaky(*args, **kwargs):
        if broken["on"]:
            full()
        return original(*args, **kwargs)

    monkeypatch.setattr(web, "write_report", flaky)
    async with served(tmp_path) as (app, client):
        identifier = await start(client)
        await finished(client, identifier)
        detail, row = await views(client, identifier)
        body = await events(client, identifier)
        assert detail["state"] == row["state"] == body["state"] == states.RUN_INTERRUPTED
        assert detail["recoverable"] is row["recoverable"] is body["recoverable"] is True
        broken["on"] = False  # the idle sweep now recovers the journal
        for _ in range(300):
            if (tmp_path / identifier / "report.json").exists() and not (
                    tmp_path / identifier / "evidence.jsonl").exists():
                break
            await asyncio.sleep(0.02)
        assert (tmp_path / identifier / "report.json").exists()
        detail, row = await views(client, identifier)
        body = await events(client, identifier)
        assert detail["state"] == row["state"] == body["state"], (detail["state"], body["state"])
        assert detail["recoverable"] is row["recoverable"] is body["recoverable"] is False


# #8 (I1, I2): a journal recovery can never rebuild is not recoverable on any
# surface and the sweep stops re-parsing it.
@pytest.mark.parametrize("damage", ["garbage", "unrebuildable"])
async def test_unrecoverable_journal_stops_the_sweep(tmp_path, monkeypatch, damage):
    directory = tmp_path / "run"
    journal(directory, {"state": states.RUN_INTERRUPTED})
    (directory / "summary.json").write_text(json.dumps({"error": "Only check summaries were saved."}))
    calls = []
    original = web.recover_evidence
    if damage == "garbage":
        (directory / "evidence.jsonl").write_bytes(b"\x00not json")
    monkeypatch.setattr(web, "recover_evidence",
                        lambda *a, **k: calls.append(1) or (None if damage == "unrebuildable" else original(*a, **k)))
    for _ in range(2):
        async with served(tmp_path) as (_, client):
            detail, row = await views(client, directory.name)
    assert len(calls) == (0 if damage == "garbage" else 1)
    assert detail["recoverable"] is row["recoverable"] is False
    assert detail["state"] == row["state"] == meta_of(directory)["state"]
    if damage == "unrebuildable":
        assert detail["state"] == states.RUN_ERROR and "Only check summaries" in detail["error"]
    assert (directory / "evidence.jsonl").exists()  # evidence is never deleted


# R-b (test gap 3): an in-memory status change with an unchanged disk revision is
# served, not a revision-keyed cached response.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_unsaved_status_change_is_not_served_from_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("giraffe.web.run_suite", successful_runner)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    original = storage._write_metadata

    def failing(directory, values):
        if values.get("state") == states.RUN_COMPLETED:
            raise OSError(errno.ENOSPC, "No space left on device")
        original(directory, values)

    monkeypatch.setattr(storage, "_write_metadata", failing)
    async with served(tmp_path) as (app, client):
        identifier = await start(client)
        await finished(client, identifier)
        revision = (tmp_path / identifier / ".web.json").stat().st_mtime_ns
        first = (await client.get(f"/api/runs/{identifier}")).json()
        unsaved = closure_value(app, "unsaved_metadata")
        unsaved[identifier] = {**unsaved[identifier], "error": "changed in memory only"}
        second = (await client.get(f"/api/runs/{identifier}")).json()
        assert (tmp_path / identifier / ".web.json").stat().st_mtime_ns == revision
        assert first["error"] != second["error"] == "changed in memory only"


# Re-review #2 (I3): off the loop with a closed or missing server loop, reconcile_feed
# drops the update rather than mutating the feed from the worker thread.
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("loop_state", ["closed", "missing"])
async def test_reconcile_feed_off_loop_without_live_loop_drops_update(tmp_path, monkeypatch, loop_state):
    monkeypatch.setattr("giraffe.web.run_suite", successful_runner)
    async with served(tmp_path) as (app, client):
        identifier = await start(client)
        await finished(client, identifier)
        feeds = closure_value(app, "feeds")
        reconcile_feed = closure_value(app, "reconcile_feed")
        loop_ref = closure_value(app, "server_loop_ref")
        feed = feeds[identifier]
        before = (feed["seq"], feed["state"], dict(feed["meta"]))
        live = loop_ref["loop"]
        if loop_state == "closed":
            dead = asyncio.new_event_loop()
            dead.close()
            loop_ref["loop"] = dead
        else:
            loop_ref.clear()
        try:
            worker = threading.Thread(target=reconcile_feed, args=(identifier, {
                "state": states.RUN_ERROR, "error": "late", "error_id": "deadbeef"}))
            worker.start()
            worker.join()
        finally:
            loop_ref["loop"] = live
        assert (feed["seq"], feed["state"], dict(feed["meta"])) == before
