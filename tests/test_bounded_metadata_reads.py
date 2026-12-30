"""PR 239 re-review (class C): on-disk files read on request paths and by the sweep
are bounded, so a corrupt or hostile file is never loaded whole into memory."""

import json
import os
import threading
import tracemalloc

import pytest

from giraffe import journal, storage, web
from tests import journal_lines

BIG = 16 * 1024 * 1024


def peak_bytes(function):
    tracemalloc.start()
    try:
        result = function()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_journal_intact_holds_only_a_bounded_prefix(tmp_path):
    (tmp_path / "evidence.jsonl").write_bytes(b"x" * BIG)  # corrupt, newline-less
    intact, peak = peak_bytes(lambda: storage.journal_intact(tmp_path))
    assert not intact
    assert peak < 4 * journal.MAX_HEADER_PROBE_BYTES


@pytest.mark.parametrize("terminated", [True, False])
def test_journal_intact_accepts_an_oversized_complete_header_only(tmp_path, terminated):
    header = '{"type":"header","schema_version":"8","run_id":"r","manifest":{"pad":"' + "p" * BIG + '"}}'
    (tmp_path / "evidence.jsonl").write_text(header + ("\n" if terminated else ""))
    intact, peak = peak_bytes(lambda: storage.journal_intact(tmp_path))
    assert intact is terminated
    assert peak < 4 * journal.MAX_HEADER_PROBE_BYTES


def test_stop_lookup_holds_only_a_bounded_part_of_a_corrupt_line(tmp_path):
    corrupt = '{"type":"stop_cause","stop_cause":"' + "x" * BIG + '\n'
    path = tmp_path / "evidence.jsonl"
    path.write_text(journal_lines.header() + journal_lines.stop_cause() + corrupt)
    with open(path, "rb") as stream:
        (line, end), peak = peak_bytes(lambda: journal.last_stop_cause(stream, 0, path.stat().st_size))
    assert line.stop_cause["kind"] == "user" and end == path.stat().st_size
    assert peak < 4 * journal.MAX_STOP_CAUSE_LOOKUP_BYTES


def oversized(path):
    # .web.json has its own, larger cap (MAX_RUN_METADATA_BYTES; legitimate runs near 1 MiB).
    limit = storage.MAX_RUN_METADATA_BYTES if path.name == ".web.json" else storage.MAX_METADATA_BYTES
    path.write_text(json.dumps({"id": path.parent.name, "pad": "p" * (limit + 1)}))


def test_storage_metadata_read_is_bounded(tmp_path):
    oversized(tmp_path / ".web.json")
    assert storage._read(tmp_path / ".web.json") == {}
    (tmp_path / "summary.json").write_text(json.dumps({"error": "ok"}))
    assert storage._read(tmp_path / "summary.json") == {"error": "ok"}


def test_web_metadata_read_is_bounded(tmp_path):
    oversized(tmp_path / ".web.json")
    with pytest.raises(ValueError):
        web._read(tmp_path / ".web.json")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
@pytest.mark.parametrize("reader", [storage._read, web._read], ids=["storage", "web"])
def test_metadata_read_never_blocks_on_a_fifo(tmp_path, reader):
    path = tmp_path / ".web.json"
    os.mkfifo(path)
    outcome = []

    def read():
        try:
            outcome.append(reader(path))
        except (OSError, ValueError) as error:
            outcome.append(error)

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    worker.join(2)
    if worker.is_alive():  # unblock the reader before failing
        with open(path, "w"):
            pass
        worker.join(2)
        pytest.fail("metadata read blocked on a FIFO")
    assert outcome and outcome[0] in ({},) or isinstance(outcome[0], (OSError, ValueError))
