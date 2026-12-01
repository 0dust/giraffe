import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

import pytest

from giraffe import storage


@pytest.mark.parametrize(("kernel", "fresh", "activity"), [
    ("stopped", True, "suspended"), ("stopped", False, "suspended"),
    ("live", True, None), ("live", False, None),
    (None, True, None), (None, False, "no_recent_activity"),
    ("exited", True, None),
])
def test_display_activity_is_independent_of_writer_ownership(tmp_path, monkeypatch, kernel, fresh, activity):
    meta = {"state": "running", "owner_pid": 123456, "owner_host": socket.gethostname(),
            "heartbeat_at": datetime.now(timezone.utc).isoformat() if fresh else "2000-01-01T00:00:00Z"}
    monkeypatch.setattr(storage, "_process_state", lambda pid: kernel)
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    assert storage.run_activity(tmp_path, meta) == activity
    assert storage.run_alive(tmp_path, meta) is (fresh or kernel != "exited")


@pytest.mark.parametrize("meta", [{"owner_host": "other-host"}, {"owner_pid": True}, {"owner_pid": 0},
                                 {"owner_pid": -1}, {"owner_pid": 2**64}, {"owner_pid": os.getpid()}])
def test_activity_never_probes_unrelated_pids(tmp_path, monkeypatch, meta):
    owner = {"state": "running", "owner_pid": 123456, "owner_host": socket.gethostname(),
             "heartbeat_at": "2000-01-01T00:00:00Z", **meta}
    monkeypatch.setattr(storage, "_process_state", lambda pid: pytest.fail("unexpected process probe"))
    assert storage.run_activity(tmp_path, owner) == "no_recent_activity"


def test_zombie_cannot_hold_a_stale_run_forever(tmp_path, monkeypatch):
    meta = {"state": "running", "owner_pid": 123456, "owner_host": socket.gethostname(),
            "heartbeat_at": "2000-01-01T00:00:00Z"}
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)  # zombies retain their PID
    monkeypatch.setattr(storage, "_process_state", lambda pid: "exited")
    assert not storage.run_alive(tmp_path, meta)


@pytest.mark.parametrize(("fields", "expected"), [
    (b"T", "stopped"), (b"t", "stopped"), (b"Z", "exited"), (b"X", "exited"),
    (b"R", "live"), (b"S", "live"), (b"D", "live"), (b"?", None),
])
def test_linux_state_uses_the_field_after_the_complete_command(monkeypatch, fields, expected):
    monkeypatch.setattr(storage.sys, "platform", "linux")

    def stat_entry(path):
        assert str(path) == "/proc/42/stat"
        return b"42 (exe) T with spaces\nand more)) " + fields + b" 1 42 42\n"

    monkeypatch.setattr(storage.Path, "read_bytes", stat_entry)
    assert storage._process_state(42) == expected


def test_process_state_unavailable_on_linux_or_darwin(monkeypatch):
    def denied(path):
        raise PermissionError("process is unreadable")

    monkeypatch.setattr(storage.sys, "platform", "linux")
    monkeypatch.setattr(storage.Path, "read_bytes", denied)
    assert storage._process_state(42) is None
    monkeypatch.setattr(storage.sys, "platform", "darwin")
    monkeypatch.setattr(storage, "_darwin_pidinfo", lambda: None)
    assert storage._process_state(42) is None


@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="requires local POSIX process state")
@pytest.mark.realtime(reason="waits for the kernel to expose an unreaped child as a zombie")
def test_os_detects_an_unreaped_writer_exit():
    with subprocess.Popen([sys.executable, "-c", "pass"]) as owner:
        deadline = time.monotonic() + 5
        while storage._process_state(owner.pid) != "exited":
            assert time.monotonic() < deadline, "kernel never reported the exited child"
            time.sleep(0.01)
        assert not storage.pid_alive(owner.pid, uncertain=True)
