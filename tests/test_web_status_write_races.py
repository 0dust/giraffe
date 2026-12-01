"""PR 239 bug hunt: final-status writes merge, never stall other runs, and a feed never
steps back to an older read (items 4-6)."""

import asyncio
import json
import threading

import pytest

from giraffe import states, storage
from tests.test_web_recovery_review import served

pytestmark = pytest.mark.usefixtures("local_tokenizer")

ERROR = {"id": "run", "state": states.RUN_ERROR, "error": "Writer stopped [error abcd1234]",
         "error_id": "abcd1234", "error_kind": states.ERROR_KIND_WRITER_STOPPED,
         "started_at": "2026-10-04T10:00:00+00:00", "finished_at": "2026-10-04T10:00:01+00:00"}
STOPPING = {"id": "run", "state": states.RUN_STOPPING, "error": "old", "error_kind": "x",
            "started_at": "2026-10-04T10:00:00+00:00"}
RECOVERED = {"id": "run", "state": states.RUN_INTERRUPTED, "abort_reason": "recovered",
             "started_at": "2026-10-04T10:00:00+00:00", "finished_at": "2026-10-04T10:00:02+00:00"}
DONE = {"id": "run", "state": states.RUN_COMPLETED, "run_id": "r",
        "started_at": "2026-10-04T10:00:00+00:00", "finished_at": "2026-10-04T10:00:02+00:00"}


def closure_value(app, name):
    """A create_app local, found through route endpoints and the lifespan closures."""
    seen = set()
    todo = [route.endpoint for route in app.routes if hasattr(route, "endpoint")]
    todo.append(getattr(app.router.lifespan_context, "__wrapped__", app.router.lifespan_context))
    while todo:
        function = todo.pop()
        function = getattr(function, "__wrapped__", function)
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


def run_dir(tmp_path, meta):
    directory = tmp_path / "run"
    storage.write_metadata(directory, meta)
    return directory


async def test_flush_keeps_fields_another_writer_added(tmp_path):
    directory = run_dir(tmp_path, STOPPING)
    async with served(tmp_path) as (app, _client):
        storage.update_metadata(directory, {"released_evidence": 7, "kept_note": "cli"})  # e.g. giraffe report
        with closure_value(app, "metadata_lock"):
            closure_value(app, "unsaved_metadata")["run"] = dict(DONE)
        assert await asyncio.to_thread(closure_value(app, "flush_unsaved"), directory)
    saved = json.loads((directory / ".web.json").read_text())
    assert saved["state"] == states.RUN_COMPLETED
    assert saved["released_evidence"] == 7 and saved["kept_note"] == "cli"
    assert "error" not in saved and "error_kind" not in saved  # web-owned keys follow the job


async def test_status_write_does_not_hold_metadata_lock(tmp_path, monkeypatch):
    directory = run_dir(tmp_path, STOPPING)
    original = storage._write_metadata
    observed = []

    def writing(target, values):
        if target == directory:
            other = threading.Thread(target=lambda: observed.append(lock.acquire(timeout=1) and (lock.release() or True)))
            other.start()
            other.join()
        original(target, values)

    async with served(tmp_path) as (app, _client):
        lock = closure_value(app, "metadata_lock")
        monkeypatch.setattr(storage, "_write_metadata", writing)
        with lock:
            closure_value(app, "unsaved_metadata")["run"] = dict(DONE)
        assert await asyncio.to_thread(closure_value(app, "flush_unsaved"), directory)
    assert observed == [True]


def _cell(function, name):
    return dict(zip(function.__code__.co_freevars, function.__closure__))[name]


async def test_feed_never_steps_back_to_an_older_read(tmp_path):
    directory = run_dir(tmp_path, ERROR)
    async with served(tmp_path) as (app, client):
        loop = asyncio.get_running_loop()
        feeds = closure_value(app, "feeds")
        feeds["run"] = {"id": "run", "state": states.RUN_ERROR, "terminal": True, "meta": dict(ERROR),
                        "seq": 0, "deltas": [], "changed": asyncio.Event(), "request_counts": None,
                        "progress": {}, "live_request_count": 0, "live_request_summary": {},
                        "live_preparations": {}, "live_timeout_warnings": {}, "phases": [],
                        "events": [], "requests": {}, "checks": {}, "conditions": {}}
        endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", "") == "/api/runs/{identifier}/events")
        cell = _cell(endpoint, "run_detail")
        real = cell.cell_contents
        flush = closure_value(app, "flush_unsaved")

        def stale_then_newer(identifier, **kwargs):
            stale = real(identifier, **kwargs)  # reads state=error
            with closure_value(app, "metadata_lock"):
                closure_value(app, "unsaved_metadata")["run"] = dict(RECOVERED)
            assert flush(directory)  # writes interrupted and pushes it to the loop
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result()  # pushed update applied
            assert feeds["run"]["state"] == states.RUN_INTERRUPTED
            return stale

        cell.cell_contents = stale_then_newer
        try:
            try:
                await client.get("/api/runs/run/events")
            except Exception:
                pass  # only the feed matters here
        finally:
            cell.cell_contents = real
        assert feeds["run"]["state"] == states.RUN_INTERRUPTED
