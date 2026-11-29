"""Issue 223: the adversarial fault-injection repros R1-R13, kept as regression tests."""
import errno
import json

import pytest

from giraffe import states
from giraffe.models import RunConfig
from tests.test_web import browser, config, report

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.fixture
def mp():
    """Fault patches the test lifts mid-test with ``mp.undo()`` (fixture patches stay)."""
    patcher = pytest.MonkeyPatch()
    yield patcher
    patcher.undo()


def journal(directory, meta):
    from giraffe.evidence import EvidenceWriter
    from giraffe.storage import write_metadata
    directory.mkdir(parents=True, exist_ok=True)
    write_metadata(directory, meta)
    writer = EvidenceWriter(directory, manifest={"config": config()})
    writer.record_finished(report(RunConfig.model_validate(config())).requests[0])
    writer.close()


def meta_of(directory):
    return json.loads((directory / ".web.json").read_text())


GIVEN_UP = {"state": "error", "recovery_attempts": 5, "recovery_retry_at": 1.0, "error_id": "deadbeef",
            "error": "Recovery failed: disk full (attempt 5/5). [error deadbeef]", "error_kind": "recovery_failed"}


async def api(tmp_path, identifier):
    async with browser(tmp_path) as client:
        detail = (await client.get(f"/api/runs/{identifier}")).json()
        response = await client.get("/api/runs")
        listing = response.json()
    if "runs" not in listing:
        return detail, {"state": None, "error": None, "recoverable": None}
    row = next(r for r in listing["runs"] if r["id"] == identifier)
    return detail, row


# R1/R2/R3: giraffe report on a given-up run; fault after report.json is published.
@pytest.mark.parametrize("fault", ["metadata_enospc", "fsync_dir_after_report", "sigint_after_write_report"])
async def test_r1_report_retry_after_publish(tmp_path, mp, capsys, fault):
    from giraffe import storage, reporting
    from giraffe.cli import main
    directory = tmp_path / "run"
    journal(directory, {"id": directory.name, "config": config(), "heartbeat_at": "2000-01-01T00:00:00Z", **GIVEN_UP})
    fired = []
    if fault == "metadata_enospc":
        original = storage._write_metadata
        def failing(d, values):
            if values.get("state") == "interrupted" and not fired:
                fired.append(1); raise OSError(errno.ENOSPC, "No space left on device")
            original(d, values)
        mp.setattr(storage, "_write_metadata", failing)
    elif fault == "fsync_dir_after_report":
        original = reporting.fsync_directory
        def failing(d):
            if (d / "report.json").exists() and not fired:
                fired.append(1); raise OSError(errno.EIO, "I/O error")
            original(d)
        mp.setattr(reporting, "fsync_directory", failing)
    else:
        original = reporting.write_report
        def interrupting(*a, **k):
            result = original(*a, **k)
            if not fired:
                fired.append(1); raise KeyboardInterrupt
            return result
        mp.setattr(reporting, "write_report", interrupting)
    first = main(["report", str(directory), "--html"])
    mp.undo()
    second = main(["report", str(directory), "--html"])
    detail, row = await api(tmp_path, directory.name)
    assert detail["state"] == "interrupted" and detail["error"] is None, detail


# R4: server recovery 5th attempt; fsync after journal unlink fails.
async def test_r4_server_attempt_fails_after_publish(tmp_path, mp):
    from giraffe import reporting
    from giraffe.cli import main
    directory = tmp_path / "run"
    journal(directory, {"id": directory.name, "state": "interrupted", "config": config(),
                        "heartbeat_at": "2000-01-01T00:00:00Z", "recovery_attempts": 4})
    original = reporting.fsync_directory
    fired = []
    def failing(d):
        if (d / "report.json").exists() and not (d / "evidence.jsonl").exists() and not fired:
            fired.append(1); raise OSError(errno.ENOSPC, "No space left on device")
        original(d)
    mp.setattr(reporting, "fsync_directory", failing)
    async with browser(tmp_path):
        pass
    mp.undo()
    detail, row = await api(tmp_path, directory.name)
    code = main(["report", str(directory), "--html"])
    detail, row = await api(tmp_path, directory.name)
    assert detail["state"] != "error", detail


# R4b: same at attempt 1 (stays interrupted with stale recovery failure)
async def test_r4b_server_attempt1_fails_after_publish(tmp_path, mp):
    from giraffe import reporting
    directory = tmp_path / "run"
    journal(directory, {"id": directory.name, "state": "running", "config": config(),
                        "heartbeat_at": "2000-01-01T00:00:00Z"})
    original = reporting.fsync_directory
    fired = []
    def failing(d):
        if (d / "report.json").exists() and not (d / "evidence.jsonl").exists() and not fired:
            fired.append(1); raise OSError(errno.ENOSPC, "No space left on device")
        original(d)
    mp.setattr(reporting, "fsync_directory", failing)
    async with browser(tmp_path):
        pass
    mp.undo()
    import time
    m = meta_of(directory); m["recovery_retry_at"] = time.time() - 1
    from giraffe.storage import write_metadata; write_metadata(directory, m)
    detail, row = await api(tmp_path, directory.name)
    assert detail["error"] is None or "Recovery failed" not in detail["error"], detail


# R5: server attempt N writes report + deletes journal, then save_metadata fails; restart.
async def test_r5_server_metadata_fails_after_publish(tmp_path, mp):
    from giraffe import storage
    directory = tmp_path / "run"
    journal(directory, {"id": directory.name, "state": "interrupted", "config": config(),
                        "heartbeat_at": "2000-01-01T00:00:00Z", "recovery_attempts": 1, "error_id": "aaaa1111",
                        "error": "Recovery failed: disk full (attempt 1/5). [error aaaa1111]", "error_kind": "recovery_failed",
                        "recovery_retry_at": 1.0})
    original = storage._write_metadata
    def failing(d, values):
        if values.get("run_id") and str(values.get("error", "")).startswith("Giraffe stopped"):
            raise OSError(errno.ENOSPC, "No space left on device")
        original(d, values)
    mp.setattr(storage, "_write_metadata", failing)
    async with browser(tmp_path) as client:
        live = (await client.get(f"/api/runs/{directory.name}")).json()
    mp.undo()
    detail, row = await api(tmp_path, directory.name)
    assert "Recovery failed" not in (detail["error"] or ""), detail
    assert "Recovery failed" not in (row["error"] or ""), row


# R6: CLI: KeyboardInterrupt (second Ctrl-C) after write_report, before save_state(completed).
def test_r6_cli_sigint_after_report_before_completed(tmp_path, mp):
    from giraffe import reporting
    from giraffe.models import RunReport
    from giraffe.cli import main
    async def run(cfg, **kwargs):
        return RunReport(run_id="finished-run", started_at="now", finished_at="now", overall="pass",
                         manifest={"config": cfg.model_dump(mode="json")})
    original = reporting.write_report
    def interrupting(*a, **k):
        original(*a, **k); raise KeyboardInterrupt
    mp.setattr("giraffe.cli._run", run)
    mp.setattr(reporting, "write_report", interrupting)
    code = main(["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness",
                 "--skip-preflight", "--output", str(tmp_path / "run")])
    mp.undo()
    directory = tmp_path / "run"
    import asyncio
    detail, row = asyncio.run(api(tmp_path, "run"))
    saved = json.loads((directory / "report.json").read_text())
    assert meta_of(directory)["state"] == "completed"


# R7: CLI save_state(completed) fails; server already running sees stale 'running'.
async def test_r7_cli_completed_metadata_fails_server_running(tmp_path, mp, capsys):
    from giraffe import storage
    from giraffe.models import RunReport
    from giraffe.cli import main
    async def run(cfg, **kwargs):
        return RunReport(run_id="finished-run", started_at="now", finished_at="now", overall="pass",
                         manifest={"config": cfg.model_dump(mode="json")})
    original = storage._write_metadata
    def failing(d, values):
        if values.get("state") == "completed":
            raise OSError(errno.ENOSPC, "No space left on device")
        original(d, values)
    mp.setattr("giraffe.cli._run", run)
    async with browser(tmp_path) as client:
        mp.setattr(storage, "_write_metadata", failing)
        import asyncio
        code = await asyncio.to_thread(main, ["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness",
                     "--skip-preflight", "--output", str(tmp_path / "run")])
        mp.setattr(storage, "_write_metadata", original)
        directory = tmp_path / "run"
        m = meta_of(directory); m["heartbeat_at"] = "2000-01-01T00:00:00Z"; m["owner_pid"] = 999999
        original(directory, m)
        detail = (await client.get("/api/runs/run")).json()
    assert detail["state"] == "completed", detail


# R8: CLI --html where HTML write fails; then giraffe report --html regenerates HTML.
async def test_r8_html_warning_stale_after_regenerate(tmp_path, mp):
    from giraffe import reporting
    from giraffe.models import RunReport
    from giraffe.cli import main
    async def run(cfg, **kwargs):
        return RunReport(run_id="finished-run", started_at="now", finished_at="now", overall="pass",
                         manifest={"config": cfg.model_dump(mode="json")})
    original = reporting._atomic_write
    fired = []
    def failing(path, contents):
        if path.name == "report.html" and not fired:
            fired.append(1); raise OSError(errno.ENOSPC, "No space left on device")
        original(path, contents)
    mp.setattr("giraffe.cli._run", run)
    mp.setattr(reporting, "_atomic_write", failing)
    import asyncio
    code = await asyncio.to_thread(main, ["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness",
                 "--skip-preflight", "--html", "--output", str(tmp_path / "run")])
    mp.undo()
    directory = tmp_path / "run"
    code = main(["report", str(directory), "--html"])
    detail, row = await api(tmp_path, "run")
    assert detail["error"] is None, detail


# R9: server reconcile branch keeps error_id / recovery_attempts / retry_at.
async def test_r9_reconcile_leaves_recovery_keys(tmp_path, mp):
    from giraffe.evidence import recover_evidence
    from giraffe.reporting import write_report
    directory = tmp_path / "run"
    journal(directory, {"id": directory.name, "state": "interrupted", "config": config(),
                        "heartbeat_at": "2000-01-01T00:00:00Z", "recovery_attempts": 2, "error_id": "bbbb2222",
                        "error": "Recovery failed: disk full (attempt 2/5). [error bbbb2222]", "error_kind": "recovery_failed", "recovery_retry_at": 1.0})
    # Simulates `giraffe report` publishing report.json but failing its metadata update.
    write_report(recover_evidence(directory, meta_of(directory)), directory, preserve_evidence=True)
    detail, row = await api(tmp_path, directory.name)
    m = meta_of(directory)
    assert not {"error_id", "recovery_attempts", "recovery_retry_at"} & m.keys(), m


# R10: web finalize metadata fails twice -> cached; disk freed; never persisted while server lives.
async def test_r10_web_final_status_unsaved(tmp_path, mp):
    from giraffe import storage
    import asyncio
    from tests.test_web import start, finished, successful_runner
    mp.setattr("giraffe.web.run_suite", successful_runner)
    mp.setattr("giraffe.web._RECOVERY_SECONDS", 0.05)  # sweep flushes inside the sleep window
    original = storage._write_metadata
    broken = {"on": False}
    def failing(d, values):
        if broken["on"] and values.get("state") == "completed":
            raise OSError(errno.ENOSPC, "No space left on device")
        original(d, values)
    mp.setattr(storage, "_write_metadata", failing)
    async with browser(tmp_path) as client:
        broken["on"] = True
        identifier = await start(client)
        detail = await finished(client, identifier)
        await asyncio.sleep(0.2)
        broken["on"] = False
        await asyncio.sleep(0.2)
        detail = (await client.get(f"/api/runs/{identifier}")).json()
    assert meta_of(tmp_path / identifier)["state"] == "completed"
    detail, row = await api(tmp_path, identifier)


# R11: server already idle; a CLI run dies (SIGKILL) afterwards -> never recovered while server lives.
async def test_r11_dead_cli_run_after_server_start(tmp_path, mp):
    import asyncio
    from giraffe import web
    mp.setattr(web, "_RECOVERY_SECONDS", 0.02)
    async with browser(tmp_path) as client:
        directory = tmp_path / "cli-run"
        journal(directory, {"id": directory.name, "state": "running", "config": config(),
                            "heartbeat_at": "2000-01-01T00:00:00Z", "owner_pid": 999999,
                            "owner_host": __import__("socket").gethostname(), "started_at": "2026-01-01T00:00:00Z"})
        await asyncio.sleep(0.5)
        detail = (await client.get(f"/api/runs/{directory.name}")).json()
    assert detail["state"] != "running", detail


# R12: report.json rename succeeds, directory fsync fails -> classified json_complete=False.
async def test_r12_fsync_after_report_rename(tmp_path, mp):
    import asyncio
    from giraffe import reporting
    from tests.test_web import start, finished, successful_runner
    mp.setattr("giraffe.web.run_suite", successful_runner)
    original = reporting.fsync_directory
    fired = []
    def failing(d):
        if (d / "report.json").exists() and (d / "evidence.jsonl").exists() and not fired:
            fired.append(1); raise OSError(errno.EIO, "I/O error")
        original(d)
    mp.setattr(reporting, "fsync_directory", failing)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        detail = await finished(client, identifier)
    assert fired
    assert (tmp_path / identifier / "report.json").exists()


# R13: plain ENOSPC on report.json in a web run: journal survives, summary claims lost, recovery blocked.
async def test_r13_summary_blocks_intact_journal(tmp_path, mp):
    from giraffe import reporting, storage
    from giraffe.cli import main
    from tests.test_web import start, finished, successful_runner
    mp.setattr("giraffe.web.run_suite", successful_runner)
    original = reporting._atomic_write_chunks
    broken = {"on": True}
    def failing(path, chunks):
        if path.name == "report.json" and broken["on"]:
            raise OSError(errno.ENOSPC, "No space left on device")
        original(path, chunks)
    mp.setattr(reporting, "_atomic_write_chunks", failing)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        detail = await finished(client, identifier)
    broken["on"] = False
    directory = tmp_path / identifier
    detail, row = await api(tmp_path, identifier)
    code = main(["report", str(directory), "--html"])
    plan = storage.cleanup_plan(tmp_path, older_than_days=0)
    assert code == 0 and (directory / "report.json").exists(), code
    assert detail["recoverable"] or detail["state"] == "interrupted", detail
