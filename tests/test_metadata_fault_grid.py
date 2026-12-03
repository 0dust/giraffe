"""Issue 223 test matrix: fault every durable step of each sequence, retry, then demand consistency.

A clean run of each sequence records the ordered durable calls. The grid then injects
a fault at every call index k: OSError ENOSPC/EIO before the call, KeyboardInterrupt
and asyncio.CancelledError before it and (for atomic writes) right after the rename,
plus process death (``os._exit(137)``) for S2. OSError is never injected after an
atomic write returns: the only real post-rename failure is the directory fsync, which
is its own grid point. After the fault the sequence is retried without faults and the
run directory must be consistent (``consistent``).

Sequences: S1 ``giraffe run`` (report.html by default, or --no-html) with a real EvidenceWriter journal; S2
``giraffe report <dir> --html`` from a dead running row with a journal; S4 one server
lifespan recovery pass over the same row. ci_output writers are not on these paths.
"""

import asyncio
import errno
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading

import pytest

from giraffe import evidence, report_html, reporting, states, storage, web
from giraffe.cli import main
from giraffe.evidence import EvidenceWriter
from tests.test_cli_metadata_reconcile import DEAD_PID, RUN, STALE, write_journal
from tests.test_cli_metadata_reconcile import assert_consistent as disk_consistent
from tests.test_web import browser, report
from tests.test_web_metadata_reconcile import assert_consistent as api_consistent

pytestmark = pytest.mark.usefixtures("local_tokenizer")
ROOT = Path(__file__).resolve().parents[1]
FAULTS = {
    "enospc": lambda: OSError(errno.ENOSPC, "No space left on device"),
    "eio": lambda: OSError(errno.EIO, "I/O error"),
    "sigint": KeyboardInterrupt,
    "cancel": asyncio.CancelledError,
}
SIGNALS = {"sigint", "cancel"}


class Spy:
    """Count durable calls on the sequence's own threads; fault or die at index ``at``."""

    def __init__(self, at=None, fault=None, die=False):
        self.calls, self.at, self.fault, self.die = [], at, fault, die
        self.published = False  # report.json was renamed into place
    def hit(self, label, *, after=False):
        if threading.current_thread().name == "giraffe-heartbeat":
            return  # timer writes are not part of the ordered sequence
        index = len(self.calls)
        self.calls.append(label)
        if index != self.at:
            return
        if self.die:
            os._exit(137)
        if after and self.fault not in SIGNALS:
            return  # see module docstring
        raise FAULTS[self.fault]()

    def install(self, patch):
        hit = self.hit
        write_metadata, chunks = storage._write_metadata, reporting._atomic_write_chunks
        fsync_r, fsync_s, render = reporting.fsync_directory, storage.fsync_directory, report_html.render_file
        fsync_page = report_html.fsync_directory
        recover, unlink, replace = evidence.recover_evidence, Path.unlink, Path.replace
        spy = self

        def spied_replace(path, target):
            if Path(target).name == "report.html":
                hit("write:report.html")  # main's exporter publishes its page by this rename
            result = replace(path, target)
            if Path(target).name == "report.json":
                spy.published = True
            return result

        def spied_metadata(directory, values):
            hit("write_metadata")
            write_metadata(directory, values)

        def spied_chunks(path, parts):
            hit(f"write:{path.name}")
            chunks(path, parts)
            hit(f"renamed:{path.name}", after=True)

        def spied_fsync(original, label):
            def fsync(directory):
                hit(label)
                original(directory)
            return fsync

        def spied_render(*args, **kwargs):
            hit("render")
            return render(*args, **kwargs)

        def spied_recover(*args, **kwargs):
            hit("recover_evidence")
            return recover(*args, **kwargs)

        def spied_unlink(path, *args, **kwargs):
            if path.name == "evidence.jsonl":
                hit("unlink:journal")
            return unlink(path, *args, **kwargs)

        patch.setattr(storage, "_write_metadata", spied_metadata)
        patch.setattr(reporting, "_atomic_write_chunks", spied_chunks)
        patch.setattr(reporting, "fsync_directory", spied_fsync(fsync_r, "fsync:reporting"))
        patch.setattr(storage, "fsync_directory", spied_fsync(fsync_s, "fsync:storage"))
        patch.setattr(report_html, "fsync_directory", spied_fsync(fsync_page, "fsync:report_html"))
        patch.setattr(report_html, "render_file", spied_render)
        patch.setattr(evidence, "recover_evidence", spied_recover)
        patch.setattr(web, "recover_evidence", spied_recover)
        patch.setattr(Path, "unlink", spied_unlink)
        patch.setattr(Path, "replace", spied_replace)


def make_dead(directory):
    meta = json.loads((directory / ".web.json").read_text())
    if meta.get("state") in states.RUN_OWNED_STATES:
        storage.write_metadata(directory, {**meta, "heartbeat_at": STALE, "owner_pid": DEAD_PID,
                                           "owner_host": socket.gethostname()})


def dead_row(directory):
    write_journal(directory, {"state": states.RUN_RUNNING, "heartbeat_at": STALE, "owner_pid": DEAD_PID,
                              "owner_host": socket.gethostname()})


def journaling_run(patch, directory):
    async def run(configuration, **kwargs):
        value = report(configuration)
        writer = EvidenceWriter(directory, manifest={"config": configuration.model_dump(mode="json")})
        writer.record_finished(value.requests[0])
        writer.close()
        value.journal_coverage = writer.coverage
        return value
    patch.setattr("giraffe.cli._run", run)


def invoke(arguments):
    try:
        return main(arguments)
    except KeyboardInterrupt:
        return "raised:KeyboardInterrupt"
    except asyncio.CancelledError:
        return "raised:CancelledError"


async def server_pass(root):
    try:
        async with browser(root):
            pass
    except (KeyboardInterrupt, asyncio.CancelledError) as error:
        return f"raised:{type(error).__name__}"
    return 0


def serve(root):
    # A KeyboardInterrupt in a server-owned folder-operation task (main's _FolderOperations)
    # is re-raised by the event loop itself, out of asyncio.run.
    try:
        return asyncio.run(server_pass(root))
    except KeyboardInterrupt:
        return "raised:KeyboardInterrupt"


SEQUENCES = {
    # name: (setup, first action, allowed first outcomes)
    "s1_run": (None, lambda d: invoke([*RUN, "--no-html", "--output", str(d)]),
               {0, states.EXIT_CODE_USAGE, states.EXIT_CODE_CANCELLED}),
    "s1_run_html": (None, lambda d: invoke([*RUN, "--output", str(d)]),
                    {0, states.EXIT_CODE_USAGE, states.EXIT_CODE_CANCELLED}),
    "s2_report": (dead_row, lambda d: invoke(["report", str(d), "--html"]),
                  {0, states.EXIT_CODE_USAGE, states.EXIT_CODE_CANCELLED}),
    "s4_server": (dead_row, lambda d: serve(d.parent),
                  {0, "raised:KeyboardInterrupt", "raised:CancelledError"}),
}


def run_sequence(name, directory, spy):
    setup, action, _ = SEQUENCES[name]
    patch = pytest.MonkeyPatch()
    try:
        if setup is not None:
            setup(directory)
        journaling_run(patch, directory)
        spy.install(patch)
        return action(directory)
    finally:
        patch.undo()


def clean_calls(name, tmp_path):
    spy = Spy()
    assert run_sequence(name, tmp_path / "probe" / "run", spy) == 0
    return spy.calls


_GRIDS = {}


def grid(name, tmp_path_factory):
    if name not in _GRIDS:
        _GRIDS[name] = clean_calls(name, tmp_path_factory.mktemp(name))
    return _GRIDS[name]


def retry(name, directory):
    """Retry with no fault through the faulted surface itself: the same CLI command for
    S1/S2, a fresh server lifespan (startup recovery pass) for S4. ``consistent`` then
    checks disk and API."""
    published = storage._valid_report(directory / "report.json") is not None
    if (directory / ".web.json").exists():
        make_dead(directory)
    recoverable = (directory / "report.json").exists() or storage.journal_intact(directory)
    if name == "s4_server":
        meta = json.loads((directory / ".web.json").read_text())
        if "recovery_retry_at" in meta:  # the faulted attempt's backoff has elapsed
            storage.write_metadata(directory, {**meta, "recovery_retry_at": 0})
        assert asyncio.run(server_pass(directory.parent)) == 0
        if recoverable:
            assert storage._valid_report(directory / "report.json") is not None, "server did not recover"
            before = (directory / ".web.json").read_bytes()
            assert asyncio.run(server_pass(directory.parent)) == 0
            assert (directory / ".web.json").read_bytes() == before  # idempotent
    else:
        arguments = ["report", str(directory), "--html"]
        code = main(arguments)
        if recoverable:
            assert code == 0, code
            assert main(arguments) == 0  # idempotent
        else:
            assert code == states.EXIT_CODE_USAGE  # nothing was ever recorded
    if published:
        assert storage._valid_report(directory / "report.json") is not None, "published report deleted"
    return recoverable


async def consistent(directory):
    """Disk metadata equals the derivation; the API detail and list agree with it."""
    if not (directory / ".web.json").exists():
        return
    disk_consistent(directory)
    async with browser(directory.parent) as client:
        await api_consistent(client, directory)


@pytest.fixture
def no_undeclared(caplog):
    caplog.set_level(logging.WARNING)
    yield
    assert "Undeclared" not in caplog.text


# Durable calls in a clean run of each sequence (asserted below, so a new durable step
# fails loudly instead of silently escaping the grid).
WIDTHS = {"s1_run": 11, "s1_run_html": 14, "s2_report": 11, "s4_server": 12}


def cases():
    for name, width in WIDTHS.items():
        for k in range(width):
            for fault in FAULTS:
                yield pytest.param(name, k, fault, id=f"{name}-{k}-{fault}")


@pytest.mark.parametrize("name,k,fault", list(cases()))
def test_fault_grid(tmp_path, tmp_path_factory, no_undeclared, name, k, fault):
    calls = grid(name, tmp_path_factory)
    directory = tmp_path / "run"
    spy = Spy(at=k, fault=fault)
    outcome = run_sequence(name, directory, spy)
    assert len(spy.calls) > k, "fault point never reached"
    assert outcome in SEQUENCES[name][2], (calls[k], outcome)
    if spy.published:  # F13: a published report.json is never deleted
        assert storage._valid_report(directory / "report.json") is not None, calls[k]
    if name.startswith("s1") and not directory.exists():
        return  # faulted before the run directory held anything
    retry(name, directory)
    asyncio.run(consistent(directory))


def test_grids_cover_every_durable_kind(tmp_path_factory):
    seen = {label.split(":")[0] for name in SEQUENCES for label in grid(name, tmp_path_factory)}
    assert {"write_metadata", "write", "renamed", "fsync", "unlink", "render", "recover_evidence"} <= seen
    for name, width in WIDTHS.items():
        assert len(grid(name, tmp_path_factory)) == width, (name, grid(name, tmp_path_factory))


_CHILD = """
import sys
from pathlib import Path
from giraffe import states
states.STRICT_TRANSITIONS = True
from tests.test_metadata_fault_grid import Spy, run_sequence
run_sequence("s2_report", Path(sys.argv[1]), Spy(at=int(sys.argv[2]), die=True))
"""


@pytest.mark.realtime(reason="each case kills a real child process mid-sequence (exit 137)")
@pytest.mark.parametrize("k", range(WIDTHS["s2_report"]))
def test_process_death_grid(tmp_path, no_undeclared, k):
    directory = tmp_path / "run"
    child = subprocess.run([sys.executable, "-c", _CHILD, str(directory), str(k)], cwd=ROOT,
                           env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                           capture_output=True, text=True, timeout=120)
    assert child.returncode == 137, child.stderr[-2000:]
    retry("s2_report", directory)
    asyncio.run(consistent(directory))
