import ctypes
import os
import struct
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
            "owner_process_identity": "owner-created",
            "heartbeat_at": datetime.now(timezone.utc).isoformat() if fresh else "2000-01-01T00:00:00Z"}
    monkeypatch.setattr(storage, "_process_observation", lambda pid: (kernel, "owner-created"))
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    assert storage.run_activity(tmp_path, meta) == activity
    assert storage.run_alive(tmp_path, meta) is (fresh or kernel != "exited")


@pytest.mark.parametrize("meta", [{"owner_host": "other-host"}, {"owner_pid": True}, {"owner_pid": 0},
                                 {"owner_pid": -1}, {"owner_pid": 2**64}, {"owner_pid": os.getpid()}])
def test_activity_never_probes_unrelated_pids(tmp_path, monkeypatch, meta):
    owner = {"state": "running", "owner_pid": 123456, "owner_host": socket.gethostname(),
             "heartbeat_at": "2000-01-01T00:00:00Z", "owner_process_identity": "owner-created", **meta}
    monkeypatch.setattr(storage, "_process_observation", lambda pid: pytest.fail("unexpected process probe"))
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

    reads = []

    def stat_entry(path):
        reads.append(str(path))
        assert str(path) == "/proc/42/stat"
        return b"42 (exe) T with spaces\nand more)) " + fields + b" 1 42 42" + b" 0" * 15 + b" 987654\n"

    monkeypatch.setattr(storage.Path, "read_bytes", stat_entry)
    monkeypatch.setattr(storage.Path, "read_text", lambda path, **kwargs: "boot-id\n")
    assert storage._process_observation(42) == (expected, "linux:boot-id:987654")
    assert reads == ["/proc/42/stat"]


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


@pytest.mark.parametrize("identity", [None, "", False, 42, {}, [], "previous-owner"])
@pytest.mark.parametrize("state", ["stopped", "live"])
def test_unverified_identity_uses_heartbeat_fallback(tmp_path, monkeypatch, identity, state):
    meta = {"state": "running", "owner_pid": 42, "owner_host": socket.gethostname(),
            "owner_process_identity": identity, "heartbeat_at": "2000-01-01T00:00:00Z"}
    monkeypatch.setattr(storage, "_process_observation", lambda pid: (state, "current-owner"))
    assert storage.run_activity(tmp_path, meta) == "no_recent_activity"


@pytest.mark.parametrize("start", [b"", b"invalid", b"-1"])
def test_linux_missing_creation_identity_does_not_hide_state(monkeypatch, start):
    monkeypatch.setattr(storage.sys, "platform", "linux")
    monkeypatch.setattr(storage.Path, "read_bytes", lambda path: b"42 (test) T" + b" 0" * 18 + b" " + start)
    assert storage._process_observation(42) == ("stopped", None)


def test_linux_boot_identity_distinguishes_restarts_and_fails_closed(monkeypatch):
    monkeypatch.setattr(storage.sys, "platform", "linux")
    monkeypatch.setattr(storage.Path, "read_bytes", lambda path: b"42 (test) T" + b" 0" * 18 + b" 1234")
    monkeypatch.setattr(storage.Path, "read_text", lambda path, **kwargs: "first-boot")
    first = storage.process_identity(42)
    monkeypatch.setattr(storage.Path, "read_text", lambda path, **kwargs: "second-boot")
    assert storage.process_identity(42) != first

    def denied(path, **kwargs):
        raise PermissionError("boot identity is unreadable")

    monkeypatch.setattr(storage.Path, "read_text", denied)
    assert storage._process_observation(42) == ("stopped", None)


@pytest.mark.parametrize(("status", "expected"), [(1, "live"), (2, "live"), (3, "live"),
                                                  (4, "stopped"), (5, "exited"), (0, None)])
def test_darwin_reads_state_and_creation_from_one_bsd_snapshot(monkeypatch, status, expected):
    monkeypatch.setattr(storage.sys, "platform", "darwin")
    calls = []

    def probe(pid, flavor, include_zombies, destination, size):
        calls.append(pid)
        assert (pid, flavor, include_zombies, size) == (42, 3, 1, 136)
        # Native BSD ABI: flags/status/xstatus/pid at 0/4/8/12, start timeval at 120.
        snapshot = bytearray(136)
        struct.pack_into("=4I", snapshot, 0, 0, status, 0, pid)
        struct.pack_into("=2Q", snapshot, 120, 1700000000, 123456)
        ctypes.memmove(destination, bytes(snapshot), size)
        return size

    monkeypatch.setattr(storage, "_darwin_pidinfo", lambda: probe)
    assert storage._process_observation(42) == (expected, "darwin:1700000000:123456")
    assert calls == [42]


@pytest.mark.parametrize("failure", ["short", "wrong-pid", "missing-start", "invalid-usec"])
def test_darwin_incomplete_snapshot_cannot_supply_identity(monkeypatch, failure):
    monkeypatch.setattr(storage.sys, "platform", "darwin")

    def probe(pid, flavor, include_zombies, destination, size):
        snapshot = bytearray(136)
        struct.pack_into("=4I", snapshot, 0, 0, 4, 0, 43 if failure == "wrong-pid" else pid)
        struct.pack_into("=2Q", snapshot, 120, 0 if failure == "missing-start" else 1700000000,
                         1000000 if failure == "invalid-usec" else 123456)
        ctypes.memmove(destination, bytes(snapshot), size)
        return size - 1 if failure == "short" else size

    monkeypatch.setattr(storage, "_darwin_pidinfo", lambda: probe)
    state, identity = storage._process_observation(42)
    assert state == (None if failure in {"short", "wrong-pid"} else "stopped")
    assert identity is None
