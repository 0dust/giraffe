"""PR 239 review round on 26788709, one test per failure class.

C1 at most one recovery publisher wins: every publisher re-checks report.json under the
   run's cross-process lock (storage.publish_recovered_report) and backs off.
C2 list/sweep never fully re-parse an unchanged report.json for derivation.
C3 list/detail/events/sweep tolerate the run vanishing at any stat.
"""

import asyncio
from inspect import getclosurevars
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from giraffe import models, states, storage, web
from giraffe.models import RunConfig
from giraffe.reporting import write_report
from tests.test_web import config, report
from tests.test_web_metadata_reconcile import journal, meta_of
from tests.test_web_recovery_review import served

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def completed_run(directory: Path) -> None:
    saved = report(RunConfig.model_validate(config()))
    saved.run_id = directory.name
    write_report(saved, directory)
    storage.update_metadata(directory, {"id": directory.name, "state": states.RUN_COMPLETED,
                                        "config": config(), "run_id": saved.run_id,
                                        "finished_at": saved.finished_at})


# C1: the idle sweep has read the journal; `giraffe report` (another process) recovers
# and publishes the same run; the resumed sweep must not overwrite that report.json
# (its lower storage limit would drop the CLI's response bodies) or delete the journal.
@pytest.mark.realtime(reason="cross-process race: a `giraffe report` subprocess publishes while the "
                             "web sweep thread is paused after its journal read")
async def test_sweep_backs_off_when_cli_published_the_recovered_report(tmp_path, monkeypatch):
    directory = tmp_path / "raced"
    journal(directory, {"state": states.RUN_INTERRUPTED, "owner_host": "other-host"})
    read, release = threading.Event(), threading.Event()
    real = web.recover_evidence

    def paused(*args, **kwargs):
        value = real(*args, **kwargs)
        read.set()
        assert release.wait(120)
        return value

    monkeypatch.setattr(web, "recover_evidence", paused)
    app = web.create_app(tmp_path, max_run_storage=1)

    async def startup():
        async with app.router.lifespan_context(app):
            pass

    sweep = asyncio.create_task(startup())  # the startup sweep pauses after its journal read
    try:
        assert await asyncio.to_thread(read.wait, 120)
        result = await asyncio.to_thread(
            subprocess.run, [sys.executable, "-m", "giraffe.cli", "report", str(directory)],
            capture_output=True, text=True, timeout=300, env=os.environ.copy())
        assert result.returncode == 0, result.stderr
        cli_bytes = (directory / "report.json").read_bytes()
        assert (directory / "evidence.jsonl").exists()  # `giraffe report` preserves it
    finally:
        release.set()
        await sweep
    assert (directory / "report.json").read_bytes() == cli_bytes
    assert (directory / "evidence.jsonl").exists()
    meta = meta_of(directory)
    assert meta["state"] == states.RUN_INTERRUPTED
    assert meta["run_id"] == json.loads(cli_bytes)["run_id"]
    assert not set(states.RUN_RECOVERY_KEYS) & meta.keys()


def test_publish_recovered_report_backs_off_for_a_valid_report(tmp_path):
    directory = tmp_path / "run"
    journal(directory, {"state": states.RUN_INTERRUPTED})
    saved = report(RunConfig.model_validate(config()))
    write_report(saved, directory, preserve_evidence=True)
    before = (directory / "report.json").read_bytes()
    other = saved.model_copy(update={"run_id": "other"})
    assert storage.publish_recovered_report(directory, other) is False
    assert (directory / "report.json").read_bytes() == before
    assert (directory / "evidence.jsonl").exists()


# C2: an unchanged report.json is parsed at most once per revision by startup, the idle
# sweep, listing and events, even when the parsed-report cache cannot hold it (>16 MiB reports).
async def test_sweep_and_listing_parse_an_unchanged_report_once(tmp_path, monkeypatch):
    directory = tmp_path / "large"
    completed_run(directory)
    monkeypatch.setattr(web, "_REPORT_CACHE_BYTES", 0)  # the cache cannot hold it
    web._report_cache.clear()
    getattr(storage, "report_facts", None) and storage.report_facts.cache_clear()
    calls = []
    original = models.RunReport.model_validate_json

    def counted(data, *args, **kwargs):
        calls.append(1)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(models.RunReport, "model_validate_json", counted)
    async with served(tmp_path) as (app, client):
        sweep = getclosurevars(app.router.lifespan_context.__wrapped__).nonlocals["recover_interrupted"]
        for _ in range(3):
            assert not sweep()
            response = await client.get("/api/runs")
            assert response.status_code == 200 and response.json()["runs"][0]["state"] == "completed"
            response = await client.get("/api/runs/large/events?after=0")
            assert response.status_code == 200 and response.json()["state"] == "completed"
    assert len(calls) <= 1, len(calls)


# C3: cleanup removes the run between an existence check and any later stat/open.
async def test_listing_detail_events_and_sweep_tolerate_the_run_vanishing(tmp_path, monkeypatch):
    real_stat, real_lstat = Path.stat, Path.lstat
    state = {"armed": None, "seen": 0, "fired": False}

    def stat_hook(real):
        def hooked(self, *args, **kwargs):
            target = state["armed"]
            if target is not None and not state["fired"] and str(self).startswith(str(target)):
                if state["seen"] == state["at"]:
                    state["fired"] = True
                    shutil.rmtree(target)
                state["seen"] += 1
            return real(self, *args, **kwargs)
        return hooked

    monkeypatch.setattr(Path, "stat", stat_hook(real_stat))
    monkeypatch.setattr(Path, "lstat", stat_hook(real_lstat))

    def setup(kind):
        directory = tmp_path / kind
        shutil.rmtree(directory, ignore_errors=True)
        if kind == "completed":
            completed_run(directory)
            (directory / "summary.json").write_text(json.dumps({"error": "stale"}))
        else:
            journal(directory, {"state": states.RUN_INTERRUPTED, "owner_host": "other-host",
                                "recovery_retry_at": 1e12})
        return directory

    # Only this test's explicit sweeps run: a background sweep writing into the run
    # while it is removed would race the simulated cleanup itself.
    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 3600)
    async with served(tmp_path) as (app, client):
        sweep = getclosurevars(app.router.lifespan_context.__wrapped__).nonlocals["recover_interrupted"]
        for kind in ("completed", "interrupted"):
            for surface in ("list", "detail", "events", "sweep"):
                at = 0
                while True:
                    directory = setup(kind)
                    state.update(armed=directory, seen=0, fired=False, at=at)
                    if surface == "list":
                        response = await client.get("/api/runs")
                        assert response.status_code == 200, (kind, surface, at, response.text)
                    elif surface == "detail":
                        response = await client.get(f"/api/runs/{kind}")
                        assert response.status_code in (200, 404), (kind, surface, at, response.text)
                    elif surface == "events":
                        response = await client.get(f"/api/runs/{kind}/events?after=0")
                        assert response.status_code in (200, 404), (kind, surface, at, response.text)
                    else:
                        await asyncio.to_thread(sweep)
                    fired = state["fired"]
                    state["armed"] = None
                    assert not fired or not directory.exists(), (kind, surface, at)  # never recreated
                    if not fired:
                        break  # every stat point of this surface has been interleaved
                    at += 1
                    assert at < 200
