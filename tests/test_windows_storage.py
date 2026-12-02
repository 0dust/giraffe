"""Run-file guarantees needed by the native Windows CLI and UI."""

import os
import subprocess
import sys

import pytest

from giraffe import storage
from giraffe.run_files import open_regular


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
