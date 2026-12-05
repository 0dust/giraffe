"""Run-file guarantees needed by the native Windows CLI and UI."""

import errno
import os
import subprocess
import sys
import threading
import time
import types

import pytest

from giraffe import storage
from giraffe import run_files
from giraffe.run_files import is_name_surrogate, open_regular, replace_run_file


def test_report_can_be_replaced_while_a_reader_holds_old_contents(tmp_path):
    report = tmp_path / "report.json"
    report.write_bytes(b"first")
    replacement = tmp_path / "next.tmp"
    replacement.write_bytes(b"second")
    with os.fdopen(storage.open_run_file(report), "rb") as reader:
        storage.replace_run_file(replacement, report)
        assert reader.read() == b"first"
    assert report.read_bytes() == b"second"


@pytest.mark.realtime(reason="separate processes contend for a run folder's OS lock")
def test_report_lock_excludes_other_processes_until_released(tmp_path):
    script = """
import sys
from giraffe import storage
try:
    with storage.run_folder_lock(sys.argv[1], blocking=False):
        print("acquired")
except storage.FolderBusy:
    print("busy")
"""
    command = [sys.executable, "-c", script, str(tmp_path)]
    with storage.run_folder_lock(tmp_path):
        assert subprocess.check_output(command, text=True, timeout=30).strip() == "busy"
    assert subprocess.check_output(command, text=True, timeout=30).strip() == "acquired"


def test_journal_append_preserves_existing_utf8_bytes(tmp_path):
    journal = tmp_path / "évidence.jsonl"
    original = "first 🦒\n".encode()
    journal.write_bytes(original)
    with os.fdopen(open_regular(journal, os.O_WRONLY | os.O_APPEND), "wb") as writer:
        writer.write(b"second\n")
        writer.flush()
        os.fsync(writer.fileno())
    assert journal.read_bytes() == original + b"second\n"


@pytest.mark.skipif(os.name != "nt", reason="Windows directory junction")
def test_junction_is_excluded_from_storage_and_its_target_is_untouched(tmp_path):
    import _winapi

    runs = tmp_path / "runs"
    runs.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / ".web.json").write_text('{"id":"alias"}', encoding="utf-8")
    link = runs / "alias"
    _winapi.CreateJunction(str(outside), str(link))
    assert storage.is_link(link)
    assert storage.run_size(link) == 0
    assert not storage._runs(runs, None)
    with pytest.raises(storage.NotRegularFileError):
        storage.open_run_file(link)
    with pytest.raises(ValueError):
        storage.set_kept(link, True)
    assert not (outside / ".keep").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows file reparse points")
def test_journal_and_lock_reject_symbolic_links(tmp_path):
    target = tmp_path / "target"
    target.write_bytes(b"unchanged")
    link = tmp_path / storage.RUN_LOCK_FILE
    try:
        link.symlink_to(target)
    except OSError as error:
        if error.winerror == 1314:  # Creating symbolic links requires Developer Mode or privilege.
            pytest.skip("Windows symlink privilege unavailable")
        raise
    with pytest.raises(storage.NotRegularFileError):
        storage.open_run_file(link)
    with pytest.raises(OSError):
        open_regular(link, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    with pytest.raises(OSError):
        with storage.run_folder_lock(tmp_path):
            pytest.fail("acquired a lock through a symlink")
    assert target.read_bytes() == b"unchanged"


@pytest.mark.skipif(os.name != "nt", reason="Windows reserved filenames")
@pytest.mark.parametrize("name", ["NUL", "con.json", "COM1", "folder.", "report.json:alternate"])
def test_reserved_run_identifiers(name):
    assert storage.is_reserved_run_name(name)
    assert not storage.is_reserved_run_name("run-2026.01")


@pytest.mark.parametrize("tag, expected", [
    (0xA000000C, True),   # IO_REPARSE_TAG_SYMLINK
    (0xA0000003, True),   # IO_REPARSE_TAG_MOUNT_POINT
    (0xA000001D, True),   # IO_REPARSE_TAG_LX_SYMLINK
    (0x9000001A, False),  # IO_REPARSE_TAG_CLOUD
    (0x9000601A, False),  # IO_REPARSE_TAG_CLOUD_6
    (0x80000013, False),  # IO_REPARSE_TAG_DEDUP
    (0x8000001B, False),  # IO_REPARSE_TAG_APPEXECLINK
    (0, False),
])
def test_only_name_surrogate_reparse_tags_are_links(tag, expected):
    assert is_name_surrogate(tag) is expected


def _set_third_party_reparse_point(path):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                   wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.DeviceIoControl.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                       wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                       wintypes.LPVOID)
    kernel.DeviceIoControl.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.CreateFileW(str(path), 0x40000000, 0, None, 3, 0x02000000 | 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        payload = b"giraffe"
        # REPARSE_GUID_DATA_BUFFER: tag, data length, reserved, 16-byte GUID, data.
        tag = 0x00000123  # third-party: Microsoft bit 31 and name-surrogate bit 29 clear
        header = tag.to_bytes(4, "little") + len(payload).to_bytes(2, "little") + bytes(2)
        buffer = header + bytes(range(1, 17)) + payload
        returned = wintypes.DWORD()
        if not kernel.DeviceIoControl(handle, 0x000900A4, buffer, len(buffer), None, 0,
                                      ctypes.byref(returned), None):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)


@pytest.mark.skipif(os.name != "nt", reason="Windows reparse points")
def test_data_reparse_point_is_not_a_link_but_junction_is(tmp_path):
    import _winapi

    data = tmp_path / "report.json"
    data.write_bytes(b"{}")
    try:
        _set_third_party_reparse_point(data)
    except OSError as error:
        if error.winerror in (5, 1314):
            pytest.skip(f"cannot set a reparse point here: {error}")
        raise
    assert not run_files.is_link(data)
    try:
        os.close(open_regular(data, os.O_RDONLY))
    except OSError as error:
        # No filter driver services the made-up tag; only the link refusal is wrong.
        assert error.errno != errno.ELOOP
    target = tmp_path / "outside"
    target.mkdir()
    junction = tmp_path / "alias"
    _winapi.CreateJunction(str(target), str(junction))
    assert run_files.is_link(junction)


def _hold_open(path, seconds):
    ready = threading.Event()

    def hold():
        with open(path, "rb"):  # Python's open does not share delete access.
            ready.set()
            time.sleep(seconds)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert ready.wait(10)
    return thread


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing violations")
@pytest.mark.realtime(reason="another handle blocks the destination for a wall-clock interval")
def test_publish_retries_until_a_non_sharing_reader_closes(tmp_path):
    destination = tmp_path / "report.json"
    destination.write_bytes(b"old")
    source = tmp_path / "report.tmp"
    source.write_bytes(b"new")
    thread = _hold_open(destination, 0.2)
    replace_run_file(source, destination)
    thread.join(10)
    assert destination.read_bytes() == b"new"
    assert not source.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing violations")
@pytest.mark.realtime(reason="publish retries for a wall-clock budget")
def test_publish_gives_up_after_retry_budget(tmp_path, monkeypatch):
    from giraffe import _windows_files

    monkeypatch.setattr(_windows_files, "PUBLISH_RETRY_SECONDS", 0.2)
    destination = tmp_path / "report.json"
    destination.write_bytes(b"old")
    source = tmp_path / "report.tmp"
    source.write_bytes(b"new")
    with open(destination, "rb"):
        with pytest.raises(PermissionError):
            replace_run_file(source, destination)
    assert source.read_bytes() == b"new"
    assert destination.read_bytes() == b"old"


def _scripted_kernel(monkeypatch, *, move_errors, create_error=None, rename_error=None):
    """Fake kernel32: each falsy result sets the next scripted last-error code."""
    from giraffe import _windows_files

    calls = {"move": 0}
    last = []
    sleeps = []
    moves = list(move_errors)

    def move(source, destination, flags):
        calls["move"] += 1
        code = moves.pop(0) if len(moves) > 1 else moves[0]
        last.append(code)
        return code is None

    def create(*args):
        if create_error is None:
            return 42
        last.append(create_error)
        return _windows_files._INVALID_HANDLE

    def rename(*args):
        last.append(rename_error)
        return rename_error is None

    kernel = types.SimpleNamespace(MoveFileExW=move, CreateFileW=create,
                                   SetFileInformationByHandle=rename, CloseHandle=lambda handle: True)
    monkeypatch.setattr(_windows_files, "_kernel", kernel)
    monkeypatch.setattr(_windows_files.ctypes, "get_last_error", lambda: last[-1])
    monkeypatch.setattr(_windows_files.clock, "thread_sleep", sleeps.append)
    return _windows_files, calls, sleeps


@pytest.mark.skipif(os.name != "nt", reason="_windows_files loads kernel32")
def test_unsupported_rename_fallback_keeps_retrying(monkeypatch):
    windows, calls, sleeps = _scripted_kernel(monkeypatch, move_errors=[32, None], rename_error=87)
    monkeypatch.setattr(windows, "PUBLISH_RETRY_SECONDS", 60.0)
    windows.move_file("a.tmp", "a.json", replace=True)
    assert calls["move"] == 2
    assert len(sleeps) == 1


@pytest.mark.skipif(os.name != "nt", reason="_windows_files loads kernel32")
def test_unsupported_rename_fallback_reports_sharing_error_after_budget(monkeypatch):
    windows, calls, sleeps = _scripted_kernel(monkeypatch, move_errors=[32], rename_error=50)
    now = [0.0]
    monkeypatch.setattr(windows.clock, "monotonic", lambda: now[0])
    monkeypatch.setattr(windows.clock, "thread_sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    monkeypatch.setattr(windows, "PUBLISH_RETRY_SECONDS", 0.5)
    with pytest.raises(PermissionError) as raised:
        windows.move_file("a.tmp", "a.json", replace=True)
    assert raised.value.winerror == 32
    assert calls["move"] > 1


@pytest.mark.skipif(os.name != "nt", reason="_windows_files loads kernel32")
def test_real_rename_fallback_error_is_raised_immediately(monkeypatch):
    windows, calls, sleeps = _scripted_kernel(monkeypatch, move_errors=[32], create_error=2)
    with pytest.raises(FileNotFoundError):
        windows.move_file("a.tmp", "a.json", replace=True)
    assert not sleeps
