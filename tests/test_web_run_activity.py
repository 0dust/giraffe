"""External run activity is current even when the journal and its cursor are unchanged."""

import asyncio
import json
import os
import signal
import socket
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest

from giraffe import storage, web
from tests.test_web import browser
from tests.test_web_metadata_reconcile import WEB_THREADS_REALTIME, views


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="requires local POSIX process state")
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
async def test_external_owner_activity_follows_stop_resume_and_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_EVENT_WAIT_SECONDS", 0)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = tmp_path / "cli"
    url = "/api/runs/cli/events"
    async with browser(tmp_path) as client, _owner_process() as owner:
        storage.write_metadata(directory, {"id": "cli", "state": "running", "owner_pid": owner.pid,
            "owner_host": socket.gethostname(), "owner_process_identity": storage.process_identity(owner.pid),
            "heartbeat_at": datetime.now(timezone.utc).isoformat()})
        evidence = directory / "evidence.jsonl"
        evidence.write_text(json.dumps({"type": "record", "request_slot": 0, "budget_request_slot": 0,
            "record": {"id": "recorded-request", "status": "completed", "target": "service"}}) + "\n")
        os.kill(owner.pid, signal.SIGSTOP)
        _, status = os.waitpid(owner.pid, os.WUNTRACED)
        assert os.WIFSTOPPED(status)

        async def assert_activity(activity, after):
            detail, row = await views(client, "cli")
            events = (await client.get(url, params={"after": after})).json()
            for surface in (detail, row, events):
                assert surface["state"] == "running" and surface["terminal"] is False
                assert surface["activity"] == activity
            assert detail["stoppable"] is False
            assert [record["id"] for record in detail["live_requests"]] == ["recorded-request"]
            return events

        stopped = await assert_activity("suspended", 0)
        assert [record["id"] for record in stopped["records"]] == ["recorded-request"]
        assert (await client.get("/api/runs")).json()["disk_active_id"] == "cli"
        cursor = stopped["seq"]
        storage.update_metadata(directory, {"heartbeat_at": "2000-01-01T00:00:00Z"})
        assert (await assert_activity("suspended", cursor))["idle"] is True
        with monkeypatch.context() as patch:
            patch.setattr(storage, "_process_observation", lambda pid: (None, None))
            assert (await assert_activity("no_recent_activity", cursor))["seq"] == cursor
        os.kill(owner.pid, signal.SIGCONT)
        owner.stdin.write(b"resumed\n")
        await owner.stdin.drain()
        assert await owner.stdout.readline() == b"resumed\n"
        assert (await assert_activity(None, cursor))["seq"] == cursor

        owner.stdin.close()
        assert await owner.wait() == 0
        detail, row = await views(client, "cli")
        events = (await client.get(url, params={"after": cursor})).json()
        for surface in (detail, row, events):
            assert surface["state"] == "interrupted" and surface["activity"] is None
        assert evidence.is_file()


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="requires local POSIX process state")
@pytest.mark.realtime(reason=WEB_THREADS_REALTIME)
@pytest.mark.parametrize("identity", [None, "previous-owner"])
@pytest.mark.parametrize("fresh", [True, False])
async def test_unrelated_stopped_pid_never_shows_suspended(tmp_path, monkeypatch, identity, fresh):
    monkeypatch.setattr(web, "_EVENT_WAIT_SECONDS", 0)
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    directory = tmp_path / "old-run"
    async with browser(tmp_path) as client, _owner_process() as unrelated:
        meta = {"id": "old-run", "state": "running", "owner_pid": unrelated.pid,
                "owner_host": socket.gethostname(),
                "heartbeat_at": datetime.now(timezone.utc).isoformat() if fresh else "2000-01-01T00:00:00Z"}
        if identity is not None:
            # The saved creation identity belongs to an older process, even though
            # the recorded PID now names this unrelated child.
            meta["owner_process_identity"] = storage.process_identity(os.getpid())
            assert meta["owner_process_identity"] is not None
            assert meta["owner_process_identity"] != storage.process_identity(unrelated.pid)
        storage.write_metadata(directory, meta)
        os.kill(unrelated.pid, signal.SIGSTOP)
        _, status = os.waitpid(unrelated.pid, os.WUNTRACED)
        assert os.WIFSTOPPED(status)
        detail, row = await views(client, "old-run")
        events = (await client.get("/api/runs/old-run/events", params={"after": 0})).json()
        for surface in (detail, row, events):
            assert surface["state"] == "running" and surface["terminal"] is False
            assert surface["activity"] == (None if fresh else "no_recent_activity")
        assert storage.read_run_metadata(directory / ".web.json") == meta


@asynccontextmanager
async def _owner_process():
    owner = await asyncio.create_subprocess_exec(
        sys.executable, "-u", "-c", "import sys\nfor line in sys.stdin: print(line, end='')",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        yield owner
    finally:
        if owner.returncode is None:
            owner.kill()
            await owner.wait()
