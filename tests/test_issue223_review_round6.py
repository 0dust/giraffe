"""PR 239 review round on 4910f461, one test per failure class.

Every read of a run-folder file opens without blocking, checks the type on the
descriptor, and treats an I/O error as transient: never cached as "absent/invalid",
never a counted or terminal recovery failure, never a reason to change state.

P2-a one EIO opening an intact evidence.jsonl (journal probe, or recover_evidence with a
     warmed probe) is retried; the run is recovered, also after an app restart.
P2-b a FIFO at any run-folder file never blocks startup, GET /api/runs or the run detail.
"""

import asyncio
import errno
import os
import threading

import pytest

from giraffe import states, storage
from tests.test_web_metadata_reconcile import journal, meta_of
from tests.test_web_recovery_review import served

pytestmark = pytest.mark.usefixtures("local_tokenizer")

# Generous bound for "returns promptly": a blocked open never returns at all.
PROMPT_SECONDS = 20


@pytest.fixture(autouse=True)
def fresh_caches():
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()
    yield
    storage.report_facts.cache_clear()
    storage._journal_probes.clear()


def eio_once(monkeypatch, name):
    """The next open of any `name` fails once with EIO."""
    armed = {"left": 1}
    real = os.open

    def flaky(path, *args, **kwargs):
        if str(path).endswith(name) and armed["left"]:
            armed["left"] -= 1
            raise OSError(errno.EIO, "Input/output error")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", flaky)
    return armed


def interrupted_run(directory):
    journal(directory, {"state": states.RUN_INTERRUPTED, "owner_host": "other-host"})


def sweep_of(app):
    from inspect import getclosurevars
    return getclosurevars(app.router.lifespan_context.__wrapped__).nonlocals["recover_interrupted"]


# P2-a probe: the EIO is not cached as "no intact journal".
def test_journal_probe_eio_is_never_cached(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    interrupted_run(directory)
    eio_once(monkeypatch, "evidence.jsonl")
    with pytest.raises(OSError):
        storage.journal_intact(directory)
    assert storage.journal_intact(directory) is True


async def test_sweep_recovers_after_a_journal_probe_eio(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    interrupted_run(directory)
    before = meta_of(directory)
    armed = eio_once(monkeypatch, "evidence.jsonl")
    async with served(tmp_path) as (app, client):
        assert armed["left"] == 0  # the startup sweep hit it
        if not (directory / "report.json").exists():
            meta = meta_of(directory)
            # Not downgraded, not a counted attempt, not given up.
            assert meta["state"] == states.RUN_INTERRUPTED, meta
            assert meta.get("error_kind") != states.ERROR_KIND_RECOVERY_FAILED, meta
            assert meta == before
            await sweep_of(app)()
        assert storage.report_facts(directory / "report.json") is not None
        assert meta_of(directory)["state"] == states.RUN_INTERRUPTED
        assert not set(states.RUN_RECOVERY_KEYS) & meta_of(directory).keys()


# P2-a recover_evidence: one EIO opening the journal to rebuild it (the probe, which
# opens the journal on every call, read it fine).
async def test_recover_evidence_eio_is_retried_not_terminal_even_after_restart(tmp_path, monkeypatch):
    from giraffe import web

    directory = tmp_path / "run"
    interrupted_run(directory)
    real_recover = web.recover_evidence
    armed = {"left": 1}

    def recover(*args, **kwargs):
        if armed["left"]:
            armed["left"] = 0
            raise OSError(errno.EIO, "Input/output error")  # opening the journal to rebuild it
        return real_recover(*args, **kwargs)

    monkeypatch.setattr(web, "recover_evidence", recover)
    async with served(tmp_path):
        assert armed["left"] == 0
        meta = meta_of(directory)
        assert not (directory / "report.json").exists()
        assert meta["state"] == states.RUN_INTERRUPTED, meta  # never error on the first attempt
        assert meta["recovery_attempts"] == 1 and meta["recovery_retry_at"] > 0, meta
    # App restart before the retry deadline: still pending, nothing given up.
    async with served(tmp_path):
        assert meta_of(directory)["state"] == states.RUN_INTERRUPTED
        assert not (directory / "report.json").exists()
    # Virtual time: the retry deadline has passed; the next app recovers it.
    storage.write_metadata(directory, {**meta_of(directory), "recovery_retry_at": 0})
    async with served(tmp_path):
        assert storage.report_facts(directory / "report.json") is not None
        meta = meta_of(directory)
        assert meta["state"] == states.RUN_INTERRUPTED, meta
        assert not set(states.RUN_RECOVERY_KEYS) & meta.keys(), meta


def test_cli_recovery_eio_is_an_error_not_a_given_up_run(tmp_path, monkeypatch):
    from giraffe import cli

    directory = tmp_path / "run"
    interrupted_run(directory)
    assert storage.journal_intact(directory) is True
    eio_once(monkeypatch, "evidence.jsonl")
    with pytest.raises(OSError) as raised:
        cli._report_for_render(directory, [])
    assert raised.value.errno == errno.EIO  # the I/O error itself, not "no report"
    assert meta_of(directory)["state"] == states.RUN_INTERRUPTED
    assert cli._report_for_render(directory, []).run_id  # the journal is still recovered


# P2-b: a FIFO at each run-folder file. The check runs in its own thread so a blocked
# open fails the test (after unblocking the FIFO) instead of hanging it.
FIFO_FILES = ["report.json", "summary.json", ".web.json", "evidence.jsonl", "report.html"]


def completed_folder(directory):
    from giraffe.models import RunConfig
    from giraffe.reporting import write_report
    from tests.test_web import config, report

    directory.mkdir(parents=True)
    write_report(report(RunConfig.model_validate(config())), directory)
    storage.write_metadata(directory, {"id": directory.name, "config": config(), "state": states.RUN_COMPLETED,
                                       "owner_host": "other-host"})


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
@pytest.mark.parametrize("name", FIFO_FILES)
def test_a_fifo_in_a_run_folder_never_blocks_startup_or_reads(tmp_path, name):
    directory = tmp_path / "run"
    completed_folder(directory)
    (directory / name).unlink(missing_ok=True)
    os.mkfifo(directory / name)
    outcome = []

    async def check():
        async with served(tmp_path) as (app, client):
            listing = await client.get("/api/runs")
            detail = await client.get("/api/runs/run")
            events = await client.get("/api/runs/run/events?after=0")
            outcome.append((listing.status_code, detail.status_code, events.status_code))

    def run():
        try:
            asyncio.run(check())
        except BaseException as error:  # reported below
            outcome.append(error)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(PROMPT_SECONDS)
    if worker.is_alive():
        # Unblock every reader before failing (each open for reading waits for a writer).
        for _ in range(8):
            try:
                descriptor = os.open(directory / name, os.O_WRONLY | os.O_NONBLOCK)
            except OSError:
                break
            os.close(descriptor)
        worker.join(PROMPT_SECONDS)
        pytest.fail(f"a FIFO at {name} blocked the UI")
    assert outcome and not isinstance(outcome[0], BaseException), outcome
    listing, detail, events = outcome[0]
    assert listing == 200, outcome
    assert detail in (200, 404, 410) and events in (200, 404, 410), outcome


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
@pytest.mark.parametrize("name", FIFO_FILES)
def test_storage_readers_never_block_on_a_fifo(tmp_path, name):
    directory = tmp_path / "run"
    completed_folder(directory)
    (directory / name).unlink(missing_ok=True)
    os.mkfifo(directory / name)
    outcome = []

    def run():
        try:
            outcome.append((storage.journal_intact(directory), storage.report_facts(directory / "report.json")
                            if name == "report.json" else None,
                            storage.derived_run_metadata(directory)[1], storage.read_metadata(directory)))
        except (OSError, ValueError) as error:
            outcome.append(error)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(PROMPT_SECONDS)
    if worker.is_alive():
        for _ in range(8):
            try:
                descriptor = os.open(directory / name, os.O_WRONLY | os.O_NONBLOCK)
            except OSError:
                break
            os.close(descriptor)
        worker.join(PROMPT_SECONDS)
        pytest.fail(f"a storage read blocked on a FIFO at {name}")
    assert outcome and not isinstance(outcome[0], OSError), outcome  # a definite answer, not an I/O error
