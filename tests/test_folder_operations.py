"""I3: every UI write under a run folder's .report.lock is one operation the server owns.

One test per review finding of PR 242 round 3, plus one for shutdown awaiting a running worker. Every pause
is an event a test releases, never a sleep used to synchronise.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from giraffe import report_html, reporting, storage
from giraffe import web
from giraffe.report_export import display_path
from giraffe.report_html import is_current
from giraffe.web import create_app

GRACE = 0.3  # the shutdown grace period these tests use
BOUND = 3.0  # how long after the grace period shutdown may still take


# --- other processes ------------------------------------------------------------------------------------

_HOLDER = """\
import os, sys
from pathlib import Path
from giraffe.storage import run_folder_lock
directory = Path(sys.argv[1])
with run_folder_lock(directory):
    print("locked", flush=True)
    for line in sys.stdin:
        command, _, argument = line.strip().partition(" ")
        if command == "write":  # save a newer report.json while holding the lock
            temporary = directory / "report.json.newer"
            temporary.write_bytes(Path(argument).read_bytes())
            os.replace(temporary, directory / "report.json")
            print("written", flush=True)
"""

_WRITER = """\
import os, sys
from pathlib import Path
from giraffe.storage import run_folder_lock
directory = Path(sys.argv[1])
print("started", flush=True)
with run_folder_lock(directory):
    temporary = directory / "report.json.newer"
    temporary.write_bytes(Path(sys.argv[2]).read_bytes())
    os.replace(temporary, directory / "report.json")
print("written", flush=True)
"""

_PROBE = """\
import sys
from giraffe.storage import FolderBusy, run_folder_lock
try:
    with run_folder_lock(sys.argv[1], blocking=False):
        print("free")
except FolderBusy:
    print("busy")
"""


class Holder:
    """Another process holding a run folder's lock until `release`."""

    def __init__(self, directory: Path):
        self.process = subprocess.Popen([sys.executable, "-c", _HOLDER, str(directory)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True)
        assert self.process.stdout.readline().strip() == "locked"

    def write(self, newer: Path) -> None:
        self.process.stdin.write(f"write {newer}\n")
        self.process.stdin.flush()
        assert self.process.stdout.readline().strip() == "written"

    def holding(self) -> bool:
        return self.process.poll() is None

    def release(self) -> None:
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait(10)


def taken_elsewhere(directory: Path) -> bool:
    """Whether another process finds the folder's lock taken."""
    result = subprocess.run([sys.executable, "-c", _PROBE, str(directory)], capture_output=True, text=True,
                            timeout=30)
    return {"busy": True, "free": False}[result.stdout.strip()]


def newer_report(directory: Path, scratch: Path) -> Path:
    """A report.json another writer saves: the folder's report with another run id."""
    saved = json.loads((directory / "report.json").read_text())
    saved["run_id"] = "newer-by-another-writer"
    path = scratch / f"newer-{directory.name}.json"
    path.write_text(json.dumps(saved))
    return path


def saved_run_id(directory: Path) -> str:
    return json.loads((directory / "report.json").read_text())["run_id"]


def temporaries(directory: Path) -> list[Path]:
    return sorted(directory.glob("report.html.*.tmp"))


# --- pauses ---------------------------------------------------------------------------------------------

_PAUSES: list[Pause] = []


class Pause:
    """Stops a worker thread at one stage until the test releases it (a failing test releases them all)."""

    def __init__(self):
        self.entered, self.released, self.left = threading.Event(), threading.Event(), threading.Event()
        _PAUSES.append(self)

    def __call__(self):
        self.entered.set()
        assert self.released.wait(30), "the test never released this pause"

    async def reached(self):
        assert await asyncio.to_thread(self.entered.wait, 20), "the operation never reached this stage"

    async def finished(self):
        assert await asyncio.to_thread(self.left.wait, 20), "the paused worker never finished"


def pause_in(monkeypatch, owner, name: str, pause: Pause, *, after: bool = False, when=lambda *a, **k: True):
    """Pause `owner.name` (before it runs, or `after` it returned) when `when` holds for its arguments."""
    original = getattr(owner, name)

    def paused(*args, **kwargs):
        if not when(*args, **kwargs):
            return original(*args, **kwargs)
        try:
            if not after:
                pause()
                return original(*args, **kwargs)
            result = original(*args, **kwargs)
            pause()
            return result
        finally:
            pause.left.set()

    monkeypatch.setattr(owner, name, paused)


def fail_lock_open(monkeypatch, directory: Path, code: int = errno.ENOSPC):
    """Opening this folder's .report.lock fails with `code` (only that file)."""
    original = storage._open_lock_file

    def failing(where):
        if Path(where).resolve() == directory.resolve():
            raise OSError(code, "injected failure opening .report.lock")
        return original(where)

    monkeypatch.setattr(storage, "_open_lock_file", failing)


# --- the server -----------------------------------------------------------------------------------------

class Server:
    """A UI server whose shutdown a test starts and times."""

    def __init__(self, root: Path, **options):
        self.app = create_app(root, min_free_disk=0, **options)
        self.lifespan = self.app.router.lifespan_context(self.app)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1:8787")
        self.stopped = False

    async def __aenter__(self):
        await self.lifespan.__aenter__()
        return self

    async def stop(self, *, within: float = GRACE + BOUND) -> float:
        """Shut the server down; fails when that takes longer than `within` seconds."""
        started = time.monotonic()
        self.stopped = True
        await self.client.aclose()
        stopping = asyncio.ensure_future(self.lifespan.__aexit__(None, None, None))
        done, _ = await asyncio.wait({stopping}, timeout=within)
        assert done, f"shutdown took longer than {within} s"
        stopping.result()
        return time.monotonic() - started

    async def __aexit__(self, *error):
        if error[0] is not None:
            for pause in _PAUSES:
                pause.released.set()
        if not self.stopped:
            await self.stop(within=60)


@pytest.fixture(autouse=True)
def release_pauses():
    yield
    for pause in _PAUSES:
        pause.released.set()
    _PAUSES.clear()


@pytest.fixture
def quick_shutdown(monkeypatch):
    monkeypatch.setattr(web, "_SHUTDOWN_RENDER_SECONDS", GRACE)
    monkeypatch.setattr(web, "_SHUTDOWN_SECONDS", GRACE)


@pytest.fixture
def instant_runs(monkeypatch):
    from tests.test_web import report as web_report

    async def runner(configuration, **kwargs):
        return web_report(configuration)

    monkeypatch.setattr(web, "run_suite", runner)


def run_config():
    from tests.test_web import config

    return config()


async def wait_for(condition, seconds: float = 20):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


def metadata(directory: Path) -> dict:
    return json.loads((directory / ".web.json").read_text())


async def comparison_ready(server: Server, root: Path) -> tuple[Path, str]:
    from tests.test_web import saved_comparison_fixture

    saved_comparison_fixture(root, "before")
    saved_comparison_fixture(root, "after")
    for name in ("before", "after"):
        (root / name / ".web.json").write_text(json.dumps({"id": name, "state": "completed",
                                                           "started_at": "2026-01-01T00:00:00+00:00"}))
    baseline = (await server.client.post("/api/baselines", json={"run_id": "before", "name": "Before"})).json()
    return root / "after", baseline["id"]


def compare(server: Server, baseline: str) -> asyncio.Task:
    return asyncio.create_task(server.client.post("/api/runs/after/compare", json={"baseline_id": baseline}))


async def cancelled(request: asyncio.Task) -> None:
    request.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.wait_for(request, 30)


def _report_json_in(directory: Path):
    return lambda path, *args, **kwargs: Path(path) == directory / "report.json"


# ======================================== the four review findings ========================================

@pytest.mark.realtime(reason="another process holds the run folder's lock; worker threads write under it")
async def test_cancelled_comparison_keeps_the_lock_until_its_write_returned(tmp_path, monkeypatch):
    """4738051469: a comparison cancelled inside its report.json write keeps the folder's lock until the write
    returned; a second writer waits for it, and its newer report.json is not overwritten."""
    pause = Pause()
    async with Server(tmp_path) as server:
        directory, baseline = await comparison_ready(server, tmp_path)
        pause_in(monkeypatch, reporting, "_atomic_write_chunks", pause, when=_report_json_in(directory))
        request = compare(server, baseline)
        await pause.reached()
        request.cancel()
        await asyncio.sleep(0)  # deliver the cancellation
        assert taken_elsewhere(directory), "another process took the lock while the comparison wrote"
        writer = subprocess.Popen([sys.executable, "-c", _WRITER, str(directory), str(newer_report(directory, tmp_path))],
                                  stdout=subprocess.PIPE, text=True)
        assert writer.stdout.readline().strip() == "started"
        pause.released.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(request, 30)
        assert await asyncio.to_thread(writer.stdout.readline) == "written\n"
        writer.wait(10)
        assert saved_run_id(directory) == "newer-by-another-writer"
        assert not temporaries(directory)


@pytest.mark.realtime(reason="another process holds the run folder's lock; worker threads write under it")
async def test_cancelled_comparison_leaves_no_prepared_page(tmp_path, monkeypatch):
    """4738051473: a comparison cancelled after its page was rendered, before the render returned, leaves no
    temporary page: the operation that prepared it publishes it."""
    pause = Pause()
    async with Server(tmp_path) as server:
        directory, baseline = await comparison_ready(server, tmp_path)
        pause_in(monkeypatch, report_html, "prepare_report_html", pause, after=True)
        request = compare(server, baseline)
        await pause.reached()
        assert temporaries(directory)  # the rendered page waits in its temporary file
        request.cancel()
        await asyncio.sleep(0)
        pause.released.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(request, 30)
        await pause.finished()
        await wait_for(lambda: not temporaries(directory), 5)
        assert is_current(directory)


@pytest.mark.realtime(reason="another process holds the run folder's lock; worker threads write under it")
async def test_shutdown_is_bounded_while_a_prepared_page_waits_for_the_lock(tmp_path, monkeypatch, quick_shutdown,
                                                                         instant_runs):
    """4738051486: a run's page is rendered, then another process holds the folder's lock through shutdown.
    Shutdown ends within the grace period and a bound with the lock still held; the page is discarded and
    the run records it was not written."""
    pause = Pause()
    pause_in(monkeypatch, report_html, "prepare_report_html", pause, after=True)
    async with Server(tmp_path, auto_cleanup={"older_than_days": 3650}) as server:
        identifier = (await server.client.post("/api/runs", json={"config": run_config()})).json()["id"]
        directory = tmp_path / identifier
        await pause.reached()
        holder = Holder(directory)
        try:
            pause.released.set()
            await pause.finished()
            await server.stop()
            assert holder.holding()
        finally:
            holder.release()
    regenerate = f"Regenerate: giraffe report {display_path(directory)} --html"
    assert f"report.html not written (interrupted). {regenerate}" in metadata(directory)["error"]
    assert not (directory / "report.html").exists() and not temporaries(directory)


@pytest.mark.realtime(reason="another process holds the run folder's lock; worker threads write under it")
async def test_a_lock_file_that_cannot_open_keeps_the_fallback_summary(tmp_path, monkeypatch, instant_runs):
    """4738051497: ENOSPC opening .report.lock after a UI run's checks finished saves the fallback summary with
    the completed check and shows the disk-full reason, as a failed report.json write does."""
    async with Server(tmp_path) as server:
        original = storage._open_lock_file

        def failing(where):
            if Path(where).parent == tmp_path:
                raise OSError(errno.ENOSPC, "No space left on device")
            return original(where)

        monkeypatch.setattr(storage, "_open_lock_file", failing)
        identifier = (await server.client.post("/api/runs", json={"config": run_config()})).json()["id"]
        directory = tmp_path / identifier
        from tests.test_web import finished

        detail = await finished(server.client, identifier)
    # PR 239 (F14): the intact journal outranks summary.json, so the run is interrupted and recoverable,
    # not given up, while its error still explains the unsaved report.
    assert detail["state"] == "interrupted" and detail["recoverable"]
    assert "Report could not be saved (disk full)" in detail["error"] and "a summary was saved" in detail["error"]
    summary = json.loads((directory / "summary.json").read_text())
    assert [(check["id"], check["status"]) for check in summary["checks"]] == [("serving", "pass")]
    assert not (directory / "report.json").exists()



@pytest.mark.realtime(reason="another process holds the run folder's lock; worker threads write under it")
async def test_shutdown_waits_for_a_worker_writing_under_the_lock(tmp_path, monkeypatch, quick_shutdown):
    """Rule 4: shutdown awaits an operation whose worker writes report.json; the lock stays taken until that
    worker returned, and the comparison is saved."""
    pause = Pause()
    async with Server(tmp_path) as server:
        directory, baseline = await comparison_ready(server, tmp_path)
        pause_in(monkeypatch, reporting, "_atomic_write_chunks", pause, when=_report_json_in(directory))
        request = compare(server, baseline)
        await pause.reached()
        stopping = asyncio.create_task(server.stop())
        done, _ = await asyncio.wait({stopping}, timeout=GRACE + 0.2)
        assert not done, "shutdown did not wait for the worker writing in the folder"
        assert taken_elsewhere(directory), "another process took the lock while a worker wrote"
        pause.released.set()
        await stopping
        with contextlib.suppress(asyncio.CancelledError, httpx.HTTPError):
            await asyncio.wait_for(request, 30)
    assert json.loads((directory / "report.json").read_text())["baseline"]["saved_baseline_id"] == baseline
    assert not temporaries(directory)


def interrupted_journal(root: Path) -> Path:
    """A run folder whose writer stopped before report.json: its evidence journal is what recovery saves."""
    from giraffe.evidence import EvidenceWriter
    from giraffe.models import RunConfig
    from giraffe.runner import _Run, record_sink
    from giraffe.storage import write_metadata
    from tests.test_web import config, report

    directory = root / "crashed"
    directory.mkdir()
    configuration = RunConfig.model_validate(config(checks=["serving"], retention="all"))
    meta = {"id": directory.name, "state": "running", "owner_host": "old-host",
            "heartbeat_at": "2000-01-01T00:00:00Z", "started_at": "2026-10-01T00:00:00Z",
            "config": configuration.model_dump(mode="json")}
    write_metadata(directory, meta)
    writer = EvidenceWriter(directory, manifest={"config": meta["config"]}, started_at=meta["started_at"])
    token = record_sink.set(writer.record_finished)
    try:
        runner = _Run(configuration, None, None)
        runner.record_finished(report(configuration).requests[0].model_copy(update={"id": "request-0"}))
        del runner
    finally:
        record_sink.reset(token)
        writer.close()
    assert not (directory / "report.json").exists()
    return directory


@pytest.mark.usefixtures("local_tokenizer")
async def test_startup_recovery_completes_with_one_worker_thread(tmp_path):
    """Recovery's work returns to the event loop before its folder-operation write: with one AnyIO worker,
    startup still completes and report.json is written (no worker waits on another worker)."""
    import anyio.to_thread

    directory = interrupted_journal(tmp_path)
    anyio.to_thread.current_default_thread_limiter().total_tokens = 1
    server = Server(tmp_path)
    starting = asyncio.ensure_future(server.__aenter__())
    done, _ = await asyncio.wait({starting}, timeout=30)
    assert done, "startup recovery deadlocked with one worker thread"
    starting.result()
    try:
        assert json.loads((directory / "report.json").read_text())["requests"][0]["id"] == "request-0"
        assert metadata(directory)["state"] == "interrupted"
    finally:
        await server.stop(within=60)
