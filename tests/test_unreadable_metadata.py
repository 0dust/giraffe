"""An unreadable .web.json is never rewritten (issue 223, PR 239).

Oversize, invalid, truncated, non-object or symlinked metadata used to read as ``{}``;
every read-modify-write then merged its change into ``{}`` and replaced the file,
erasing id, config, phases, latency_summary and the rest. Writers now leave the file
byte-identical and report an error; display paths treat it as unknown.
"""

import asyncio
import json
import logging
import os

import pytest

from giraffe import states, storage
from tests.test_web import browser, config, report
from tests.test_web_recovery_review import closure_value, served
from giraffe.models import RunConfig

pytestmark = pytest.mark.usefixtures("local_tokenizer")

VALID = {"id": "run", "state": states.RUN_RUNNING, "config": {"model": "tiny"}, "phases": [{"name": "warm"}],
         "latency_summary": {"version": 3, "targets": []}, "owner_pid": 1, "owner_host": "elsewhere",
         "heartbeat_at": "2000-01-01T00:00:00+00:00", "started_at": "2026-10-04T10:00:00+00:00"}
# Above both the old 1 MiB cap and the cap these tests patch in, but valid JSON.
OVERSIZE = json.dumps(VALID | {"padding": "x" * (1024 * 1024 + 10)}).encode()
KINDS = {
    "oversize": OVERSIZE,
    "invalid": b"{not json",
    "truncated": json.dumps(VALID).encode()[:40],
    "non_dict": b"[1, 2, 3]",
    "symlink": None,
}


@pytest.fixture(params=sorted(KINDS))
def bad_run(request, tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "MAX_RUN_METADATA_BYTES", 1024 * 1024, raising=False)
    directory = tmp_path / "run"
    directory.mkdir()
    path = directory / ".web.json"
    if request.param == "symlink":
        target = tmp_path / "elsewhere.json"
        target.write_text(json.dumps(VALID))
        path.symlink_to(target)
    else:
        path.write_bytes(KINDS[request.param])
    return directory


def snapshot(directory):
    path = directory / ".web.json"
    if path.is_symlink():
        return ("link", os.readlink(path), path.resolve().read_bytes())
    return ("file", path.read_bytes())


def test_update_metadata_refuses(bad_run):
    before = snapshot(bad_run)
    with pytest.raises(OSError):
        storage.update_metadata(bad_run, {"state": states.RUN_COMPLETED})
    assert snapshot(bad_run) == before


def test_update_metadata_if_refuses(bad_run):
    before = snapshot(bad_run)
    with pytest.raises(OSError):
        storage.update_metadata_if(bad_run, {}, {"state": states.RUN_COMPLETED})
    assert snapshot(bad_run) == before


def test_write_metadata_unless_refuses(bad_run):
    before = snapshot(bad_run)
    with pytest.raises(OSError):
        storage.write_metadata_unless(bad_run, {"id": "run", "state": states.RUN_RUNNING}, lambda current: False)
    assert snapshot(bad_run) == before


def run_heartbeat(directory, ticks=3):
    """Run Heartbeat's loop on this thread for at most ``ticks`` intervals; returns the waits.

    The interval wait is replaced by a counter, so the loop body runs exactly as on its
    thread with no real sleeping; the loop ends early when the product stops it.
    """
    heartbeat = storage.Heartbeat(directory, interval=0.01)
    waits = []

    def wait(timeout):
        waits.append(timeout)
        if len(waits) >= ticks:
            heartbeat._stop.set()
        return heartbeat._stop.is_set()

    heartbeat._stop.wait = wait
    heartbeat._run()
    return waits


def test_heartbeat_tick_leaves_file(bad_run, caplog):
    before = snapshot(bad_run)
    waits = run_heartbeat(bad_run)
    assert snapshot(bad_run) == before
    assert not waits  # stops on the first unreadable read: no retry storm
    assert len([r for r in caplog.records if r.levelno >= logging.ERROR]) <= 1


def test_reconcile_is_no_change(bad_run):
    before = snapshot(bad_run)
    assert storage.reconcile_run_metadata(bad_run, alive=False) is None
    assert snapshot(bad_run) == before


def test_set_kept_leaves_metadata(bad_run):
    before = snapshot(bad_run)
    storage.set_kept(bad_run, True)
    try:
        storage.set_kept(bad_run, False)
    except OSError:
        pass
    assert snapshot(bad_run) == before


def test_write_report_latency_write_refuses(bad_run):
    from giraffe.reporting import write_report
    before = snapshot(bad_run)
    result = report(RunConfig.model_validate(config()))
    write_report(result, bad_run, create_directory=False)
    assert snapshot(bad_run) == before
    assert any("Latency summary could not be saved" in warning for warning in result.warnings)


async def test_web_save_metadata_and_resources_refuse(bad_run, tmp_path):
    before = snapshot(bad_run)
    async with served(tmp_path) as (app, _client):
        save_metadata = closure_value(app, "save_metadata")
        with pytest.raises(OSError):
            await asyncio.to_thread(save_metadata, bad_run, {"id": "run", "state": states.RUN_COMPLETED})

        class Sampler:
            peaks = {"download": 1}
        await asyncio.to_thread(closure_value(app, "record_download_resources"), bad_run, Sampler())
    assert snapshot(bad_run) == before


async def test_display_paths_do_not_crash(bad_run, tmp_path):
    before = snapshot(bad_run)
    async with browser(tmp_path) as client:
        listing = await client.get("/api/runs")
        detail = await client.get("/api/runs/run")
    assert listing.status_code == 200, listing.text
    assert detail.status_code in (200, 404), detail.text
    assert snapshot(bad_run) == before


def test_cli_save_state_refuses(tmp_path, monkeypatch, capsys):
    from giraffe.cli import main
    from giraffe.models import RunReport
    directory = tmp_path / "run"

    async def run(cfg, **kwargs):
        with storage.run_lock(directory):  # not under a heartbeat write in flight
            (directory / ".web.json").write_bytes(b"{not json")  # corrupted mid-run
        return RunReport(run_id="finished-run", started_at="now", finished_at="now", overall="pass",
                         manifest={"config": cfg.model_dump(mode="json")})
    monkeypatch.setattr("giraffe.cli._run", run)
    code = main(["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness",
                 "--skip-preflight", "--output", str(directory)])
    assert (directory / ".web.json").read_bytes() == b"{not json"
    assert code == 0  # the run itself completed; only its status write was refused (as R7)
    assert "run metadata could not be saved" in capsys.readouterr().err


def test_large_legitimate_metadata_stays_readable(tmp_path):
    # Real web runs reach ~0.94 MiB (100 events + conditions); 1.5 MiB must still merge.
    directory = tmp_path / "run"
    events = [{"type": "progress", "detail": "x" * 15_000} for _ in range(100)]
    storage.write_metadata(directory, VALID | {"events": events})
    assert (directory / ".web.json").stat().st_size > 1024 * 1024
    values = storage.update_metadata(directory, {"latency_summary": {"version": 3, "targets": [1]}})
    assert values["config"] == VALID["config"] and len(values["events"]) == 100
    assert json.loads((directory / ".web.json").read_text())["phases"] == VALID["phases"]
