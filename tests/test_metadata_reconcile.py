"""Issue 223 phase 1: derive run metadata from on-disk artifacts and commit it idempotently."""

import errno
import json
from pathlib import Path

import pytest

from giraffe import reporting, states, storage
from giraffe.models import RunReport
from giraffe.storage import derive_run_metadata, reconcile_run_metadata

NAME = "run-1"
JOURNAL = '{"type":"header","schema_version":"8","run_id":"rid","started_at":"2020-01-01T00:00:00Z","manifest":{}}\n'


def make_report(*, interrupted=False, run_id="rid", finished_at="2020-01-01T00:00:01Z"):
    observations = {"interrupted": True} if interrupted else {}
    return RunReport(run_id=run_id, started_at="2020-01-01T00:00:00Z", finished_at=finished_at,
                     overall="pass", manifest={}, observations=observations)


def meta(state, **extra):
    return {"id": NAME, "state": state, **extra}


def derive(m, *, report=None, summary=None, journal=False, html=False, alive=False, now=None):
    return derive_run_metadata(m, name=NAME, report=report, summary=summary, journal=journal,
                               html=html, alive=alive, now=now)


STALE = {"recovery_attempts": 5, "recovery_retry_at": 1.0}


@pytest.mark.parametrize("current,interrupted,expected", [
    (states.RUN_ERROR, True, states.RUN_INTERRUPTED),          # F1/F4 given-up recovery, report published
    (states.RUN_INTERRUPTED, True, states.RUN_INTERRUPTED),
    (states.RUN_INTERRUPTED, False, states.RUN_COMPLETED),     # F7 complete report after second Ctrl-C
    (states.RUN_RUNNING, False, states.RUN_COMPLETED),         # F8 save_state(completed) failed
    (states.RUN_STOPPING, True, states.RUN_INTERRUPTED),
    (states.RUN_COMPLETED, True, states.RUN_COMPLETED),        # completed stays completed
    (states.RUN_COMPLETED, False, states.RUN_COMPLETED),
])
def test_valid_report_derives_state_and_drops_recovery_keys(current, interrupted, expected):
    m = meta(current, error="Recovery failed: disk full (attempt 5/5). [error ab]", error_id="ab",
             error_kind=states.ERROR_KIND_RECOVERY_FAILED, **STALE)
    changes, remove = derive(m, report=make_report(interrupted=interrupted))
    assert {**m, **changes}["state"] == expected
    assert changes["run_id"] == "rid" and changes["finished_at"] == "2020-01-01T00:00:01Z"
    assert set(remove) == {"error", "error_id", "error_kind", *STALE}


def test_report_keeps_existing_identity_fields():
    m = meta(states.RUN_INTERRUPTED, run_id="old", finished_at="t0")
    changes, _ = derive(m, report=make_report(interrupted=True))
    assert changes == {}


def test_failed_finalization_keeps_error_state_and_message():
    # error -> completed is undeclared: a failed finalization stays visible.
    m = meta(states.RUN_ERROR, run_id="rid", finished_at="t", error="Run finalization failed (X).",
             error_kind=states.ERROR_KIND_FINALIZATION_FAILED, **STALE)
    changes, remove = derive(m, report=make_report())
    assert changes == {} and set(remove) == set(STALE)


@pytest.mark.parametrize("kind", sorted(states.ERROR_KINDS_RESOLVED_BY_REPORT))
def test_resolved_kinds_are_dropped(kind):
    m = meta(states.RUN_COMPLETED, run_id="rid", finished_at="t", error="x", error_kind=kind)
    assert derive(m, report=make_report())[1] == ("error", "error_kind")


@pytest.mark.parametrize("kind", [states.ERROR_KIND_REPORT_CLEANUP, states.ERROR_KIND_RUN_FAILED, None])
def test_unresolved_kinds_are_kept(kind):
    m = meta(states.RUN_COMPLETED, run_id="rid", finished_at="t", error="x", error_kind=kind)
    assert derive(m, report=make_report()) == ({}, ())


@pytest.mark.parametrize("html,dropped", [(True, True), (False, False)])
def test_html_export_resolved_only_once_html_exists(html, dropped):
    m = meta(states.RUN_COMPLETED, run_id="rid", finished_at="t", error="HTML report could not be saved",
             error_kind=states.ERROR_KIND_HTML_EXPORT)
    _, remove = derive(m, report=make_report(), html=html)
    assert ("error" in remove) is dropped


def test_summary_without_journal_is_error():
    m = meta(states.RUN_RUNNING, **STALE)
    summary = {"error": "Report could not be saved (disk full).", "run_id": "rid", "finished_at": "t"}
    changes, remove = derive(m, summary=summary)
    assert changes == {"state": states.RUN_ERROR, "error": summary["error"], "run_id": "rid",
                       "finished_at": "t", "error_kind": states.ERROR_KIND_REPORT_UNSAVED}
    assert set(remove) == set(STALE)


@pytest.mark.parametrize("summary", [None, {"error": "Report could not be saved"}])
@pytest.mark.parametrize("current", [states.RUN_RUNNING, states.RUN_STOPPING, states.RUN_ERROR,
                                     states.RUN_INTERRUPTED])
def test_journal_with_dead_writer_is_interrupted_and_keeps_attempts(current, summary):
    m = meta(current, recovery_attempts=2, error="e", error_kind=states.ERROR_KIND_REPORT_UNSAVED)
    changes, remove = derive(m, summary=summary, journal=True, now="t")
    assert {**m, **changes}["state"] == states.RUN_INTERRUPTED
    assert remove == () and "recovery_attempts" not in changes


@pytest.mark.parametrize("kind", [k for k in (*states.ERROR_KINDS, None) if k != states.ERROR_KIND_REPORT_UNSAVED])
def test_error_with_journal_stays_error_unless_report_unsaved(kind):
    # Given-up recoveries, failed runs and finalizations wait for an explicit retry.
    m = meta(states.RUN_ERROR, recovery_attempts=5, error="e", error_kind=kind)
    assert derive(m, journal=True) == ({}, ())
    assert derive(m, journal=True, summary={"error": "s"}) == ({}, ())


def test_valid_report_clears_stale_summary_error():
    m = meta(states.RUN_ERROR, run_id="rid", finished_at="t", error="Report could not be saved",
             error_kind=states.ERROR_KIND_REPORT_UNSAVED)
    changes, remove = derive(m, report=make_report(interrupted=True), journal=True)
    assert changes == {"state": states.RUN_INTERRUPTED} and remove == ("error", "error_kind")


@pytest.mark.parametrize("current", [states.RUN_RUNNING, states.RUN_STOPPING])
def test_nothing_on_disk_with_dead_writer_is_writer_stopped(current):
    changes, remove = derive(meta(current, error_id="x"), now="t")
    assert changes == {"state": states.RUN_INTERRUPTED, "error": states.ERROR_WRITER_STOPPED,
                       "error_kind": states.ERROR_KIND_WRITER_STOPPED, "finished_at": "t"}
    assert remove == ("error_id",)


@pytest.mark.parametrize("m,kwargs", [
    ({}, {"report": make_report()}),                                       # metadata missing
    ({"id": "other", "state": states.RUN_RUNNING}, {"report": make_report()}),  # legacy / baseline row
    (meta(states.RUN_RUNNING), {"report": make_report(), "alive": True}),   # live writer
    (meta(states.RUN_STOPPING), {"journal": True, "alive": True}),
    (meta(states.RUN_RUNNING), {"alive": True}),
    (meta(states.RUN_COMPLETED, run_id="rid", finished_at="t"), {"report": make_report()}),
    (meta(states.RUN_COMPLETED), {}),                                       # nothing to derive
])
def test_no_op_guards(m, kwargs):
    assert derive(m, **kwargs) == ({}, ())


def test_derived_transitions_are_always_declared():
    reports = [None, make_report(), make_report(interrupted=True)]
    for current in (*states.RUN_STATES, None):
        for report in reports:
            for summary in (None, {"error": "s"}):
                for journal in (False, True):
                    for kind in (*states.ERROR_KINDS, None):
                        changes, _ = derive({"id": NAME, "state": current, "error_kind": kind},
                                            report=report, summary=summary, journal=journal)
                        if "state" in changes:
                            states.check_run_transition(current, changes["state"])


# reconcile_run_metadata


def run_dir(tmp_path, values, *, report=None):
    directory = tmp_path / NAME
    directory.mkdir()
    (directory / ".web.json").write_text(json.dumps(values))
    if report is not None:
        (directory / "report.json").write_text(report.model_dump_json())
    return directory


def test_reconcile_writes_derived_metadata_and_never_touches_report(tmp_path):
    directory = run_dir(tmp_path, meta(states.RUN_ERROR, error="Recovery failed", error_id="a",
                                       error_kind=states.ERROR_KIND_RECOVERY_FAILED, **STALE),
                        report=make_report(interrupted=True))
    before = (directory / "report.json").read_bytes()
    result = reconcile_run_metadata(directory, alive=False)
    on_disk = json.loads((directory / ".web.json").read_text())
    assert result == on_disk
    assert on_disk == {"id": NAME, "state": states.RUN_INTERRUPTED, "run_id": "rid",
                       "finished_at": "2020-01-01T00:00:01Z",
                       "report_identity": storage.report_identity(directory / "report.json")}
    assert (directory / "report.json").read_bytes() == before
    # Idempotent: a second pass writes nothing.
    mtime = (directory / ".web.json").stat().st_mtime_ns
    assert reconcile_run_metadata(directory, alive=False) == on_disk
    assert (directory / ".web.json").stat().st_mtime_ns == mtime


def test_reconcile_skips_when_metadata_changed_since_read(tmp_path, monkeypatch):
    directory = run_dir(tmp_path, meta(states.RUN_RUNNING), report=make_report())
    original = storage._write_metadata
    concurrent = meta(states.RUN_COMPLETED, run_id="other", finished_at="x", released_evidence=[1])
    calls = []

    def racing_derive(*args, **kwargs):
        result = original_derive(*args, **kwargs)
        if not calls:
            calls.append(1)
            original(directory, concurrent)  # another process writes between read and commit
        return result

    original_derive = storage.derived_run_metadata
    monkeypatch.setattr(storage, "derived_run_metadata", racing_derive)
    result = reconcile_run_metadata(directory, alive=False)
    # The concurrent write survives; the retry derives from it and finds nothing to change.
    assert result == concurrent
    assert json.loads((directory / ".web.json").read_text()) == concurrent


def test_reconcile_gives_up_after_bounded_retries(tmp_path, monkeypatch):
    directory = run_dir(tmp_path, meta(states.RUN_RUNNING), report=make_report())
    monkeypatch.setattr(storage, "update_metadata_if", lambda *a, **k: False)
    assert reconcile_run_metadata(directory, alive=False) is None


def test_reconcile_never_recreates_deleted_directory(tmp_path, monkeypatch):
    directory = run_dir(tmp_path, meta(states.RUN_RUNNING), report=make_report())
    original = storage.derived_run_metadata

    def deleting(*args, **kwargs):
        result = original(*args, **kwargs)
        if directory.exists():
            for child in directory.iterdir():
                child.unlink()
            directory.rmdir()  # cleanup wins the race
        return result

    monkeypatch.setattr(storage, "derived_run_metadata", deleting)
    assert reconcile_run_metadata(directory, alive=False) is None
    assert not directory.exists()


def test_reconcile_missing_directory_is_noop(tmp_path):
    assert reconcile_run_metadata(tmp_path / "gone", alive=False) is None
    assert not (tmp_path / "gone").exists()


def test_reconcile_leaves_baselines_untouched(tmp_path):
    directory = tmp_path / ".baselines" / NAME
    directory.mkdir(parents=True)
    values = meta(states.RUN_RUNNING)
    (directory / ".web.json").write_text(json.dumps(values))
    (directory / "report.json").write_text(make_report().model_dump_json())
    before = (directory / ".web.json").read_bytes()
    assert reconcile_run_metadata(directory, alive=False) is None
    assert (directory / ".web.json").read_bytes() == before


def test_reconcile_ignores_foreign_metadata(tmp_path):
    directory = run_dir(tmp_path, {"id": "legacy", "state": states.RUN_RUNNING}, report=make_report())
    before = (directory / ".web.json").read_bytes()
    assert reconcile_run_metadata(directory, alive=False) is None
    assert (directory / ".web.json").read_bytes() == before


def test_reconcile_raises_on_write_failure(tmp_path, monkeypatch):
    directory = run_dir(tmp_path, meta(states.RUN_RUNNING), report=make_report())

    def failing(*args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(storage, "_write_metadata", failing)
    with pytest.raises(OSError):
        reconcile_run_metadata(directory, alive=False)


def test_reconcile_reads_summary_and_journal(tmp_path):
    directory = run_dir(tmp_path, meta(states.RUN_RUNNING))
    (directory / "summary.json").write_text(json.dumps({"error": "Report could not be saved"}))
    (directory / "evidence.jsonl").write_text(JOURNAL)
    assert reconcile_run_metadata(directory, alive=False)["state"] == states.RUN_INTERRUPTED
    (directory / "evidence.jsonl").unlink()
    result = reconcile_run_metadata(directory, alive=False)
    assert result["state"] == states.RUN_ERROR and result["error_kind"] == states.ERROR_KIND_REPORT_UNSAVED


def test_derived_view_is_read_only(tmp_path):
    directory = run_dir(tmp_path, meta(states.RUN_RUNNING), report=make_report())
    before = (directory / ".web.json").read_bytes()
    _, changes, _ = storage.derived_run_metadata(directory, alive=False)
    assert changes["state"] == states.RUN_COMPLETED
    assert (directory / ".web.json").read_bytes() == before


# F13: failure after the report.json rename


def test_fsync_after_report_rename_is_json_complete(tmp_path, monkeypatch):
    directory = tmp_path / NAME
    directory.mkdir()
    (directory / "evidence.jsonl").write_text(JOURNAL)
    original = reporting.fsync_directory
    fired = []

    def failing(path):
        if (Path(path) / "report.json").exists() and not fired:
            fired.append(1)
            raise OSError(errno.EIO, "I/O error")
        original(path)

    monkeypatch.setattr(reporting, "fsync_directory", failing)
    report = make_report()
    with pytest.raises(reporting.ReportWriteError) as caught:
        reporting.write_report(report, directory)
    assert fired and caught.value.json_complete
    message = reporting.save_failure_summary(report, directory, caught.value)
    assert message == "Report cleanup could not finish: disk write error; report.json is complete"
    assert RunReport.model_validate_json((directory / "report.json").read_text()).run_id == "rid"
    assert not (directory / "summary.json").exists()


def test_failure_before_rename_is_not_json_complete(tmp_path, monkeypatch):
    def failing(path, chunks):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(reporting, "_atomic_write_chunks", failing)
    with pytest.raises(reporting.ReportWriteError) as caught:
        reporting.write_report(make_report(), tmp_path / NAME)
    assert not caught.value.json_complete


# F14: an intact journal still holds the evidence


@pytest.mark.parametrize("journal,phrase", [(True, "was kept for recovery"), (False, "was lost")])
def test_failure_summary_is_truthful_about_journal(tmp_path, journal, phrase):
    directory = tmp_path / NAME
    directory.mkdir()
    if journal:
        (directory / "evidence.jsonl").write_text(JOURNAL)
    error = reporting.ReportWriteError(OSError(errno.ENOSPC, "full"), "report.json", json_complete=False)
    message = reporting.save_failure_summary(make_report(), directory, error)
    assert phrase in message
    assert json.loads((directory / "summary.json").read_text())["error"] == message
    assert (directory / "evidence.jsonl").exists() is journal


def test_cleanup_protects_summary_run_while_journal_is_intact(tmp_path):
    directory = run_dir(tmp_path, meta(states.RUN_ERROR, started_at="2020-01-01T00:00:00Z", run_id="rid"))
    (directory / "summary.json").write_text(json.dumps({"error": "x"}))
    (directory / "evidence.jsonl").write_text(JOURNAL)
    row = storage._run(directory, None, set(), False)
    assert row["protected_reason"] == "unrecovered request evidence"
    (directory / "evidence.jsonl").unlink()
    assert storage._run(directory, None, set(), False)["protected"] is False


# R-a: cross-process compare-and-set; R-f: never recreate a deleted run directory

_RACER = """
import json, sys, time
from pathlib import Path
from giraffe import storage
directory, tag, go = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
expected = json.loads((directory / ".web.json").read_text())
print("ready", flush=True)
while not go.exists():
    time.sleep(0.001)
print(storage.update_metadata_if(directory, expected, {"winner": tag}))
"""


@pytest.mark.realtime(reason="three racer subprocesses contend on one run's flock")
def test_cross_process_compare_and_set_has_one_winner(tmp_path):
    import subprocess
    import sys

    directory = run_dir(tmp_path, meta(states.RUN_INTERRUPTED))
    go = tmp_path / "go"
    racers = [subprocess.Popen([sys.executable, "-c", _RACER, str(directory), tag, str(go)],
                               stdout=subprocess.PIPE, text=True) for tag in ("a", "b", "c")]
    for racer in racers:  # every racer has read the same expected metadata
        assert racer.stdout.readline().strip() == "ready"
    go.touch()
    results = [racer.communicate(timeout=60)[0].strip() for racer in racers]
    assert sorted(results) == ["False", "False", "True"]
    winner = json.loads((directory / ".web.json").read_text())["winner"]
    assert results[("a", "b", "c").index(winner)] == "True"


@pytest.mark.realtime(reason="a child process must stay blocked on our flock for a real timeout")
def test_cross_process_lock_blocks_other_process(tmp_path):
    import subprocess
    import sys

    directory = run_dir(tmp_path, meta(states.RUN_INTERRUPTED))
    script = ("import sys; from pathlib import Path; from giraffe import storage;"
              "storage.update_metadata(Path(sys.argv[1]), {'other': 1})")
    with storage._run_lock(directory):
        child = subprocess.Popen([sys.executable, "-c", script, str(directory)])
        with pytest.raises(subprocess.TimeoutExpired):
            child.wait(timeout=1.0)  # blocked on our flock
        assert "other" not in json.loads((directory / ".web.json").read_text())
    assert child.wait(timeout=60) == 0
    assert json.loads((directory / ".web.json").read_text())["other"] == 1


def test_update_metadata_if_skips_changed_metadata(tmp_path):
    directory = run_dir(tmp_path, meta(states.RUN_INTERRUPTED, released_evidence=[1]))
    assert not storage.update_metadata_if(directory, meta(states.RUN_INTERRUPTED), {"state": states.RUN_COMPLETED})
    assert storage.update_metadata_if(directory, meta(states.RUN_INTERRUPTED, released_evidence=[1]),
                                      {"state": states.RUN_COMPLETED})
    assert json.loads((directory / ".web.json").read_text())["released_evidence"] == [1]


def test_lock_file_keeps_run_recognized(tmp_path):
    directory = run_dir(tmp_path, meta(states.RUN_COMPLETED, started_at="2020-01-01T00:00:00Z", run_id="rid"),
                        report=make_report())
    storage.update_metadata(directory, {"x": 1})
    assert (directory / ".web.json.lock").exists()
    assert storage._run(directory, None, set(), False)["protected"] is False


@pytest.mark.parametrize("write", [
    lambda d: storage.update_metadata(d, {"x": 1}),
    lambda d: reporting.write_report(make_report(), d, create_directory=False),
    lambda d: storage.write_metadata_unless(d, {"id": NAME}, lambda current: False),
    lambda d: reporting.write_report(make_report(), d, preserve_evidence=True),
])
def test_writers_never_recreate_deleted_run(tmp_path, write):
    directory = tmp_path / NAME
    with pytest.raises(OSError) as caught:
        write(directory)
    assert caught.value.errno == errno.ENOENT
    assert not directory.exists()


def test_compare_and_set_and_reconcile_on_deleted_run_write_nothing(tmp_path):
    directory = tmp_path / NAME
    assert storage.update_metadata_if(directory, {}, {"x": 1}) is False
    assert reconcile_run_metadata(directory, alive=False) is None
    assert not directory.exists()


def test_failure_summary_never_recreates_deleted_run(tmp_path):
    directory = tmp_path / NAME
    error = reporting.ReportWriteError(OSError(errno.ENOSPC, "full"), "report.json", json_complete=False)
    assert reporting.save_failure_summary(make_report(), directory, error).endswith("no summary could be saved.")
    assert not directory.exists()


@pytest.mark.parametrize("where,values,written", [
    (Path(".baselines") / NAME, {"id": NAME}, False),
    (Path(NAME), None, True),                 # CLI run: history readers need it
    (Path(NAME), {"id": "legacy"}, True),
    (Path(NAME), {"id": NAME, "state": states.RUN_COMPLETED}, True),
])
def test_latency_summary_in_every_run_directory_but_baselines(tmp_path, where, values, written):
    directory = tmp_path / where
    directory.mkdir(parents=True)
    if values is not None:
        (directory / ".web.json").write_text(json.dumps(values))
    report = make_report()
    reporting.write_report(report, directory)
    path = directory / ".web.json"
    assert ("latency_summary" in json.loads(path.read_text())) is written if path.exists() else not written
    assert path.exists() is (written or values is not None)
    if values:
        assert {key: value for key, value in json.loads(path.read_text()).items()
                if key != "latency_summary"} == values
    assert not any("Latency summary" in warning for warning in report.warnings)


def test_first_write_metadata_creates_run_directory(tmp_path):
    storage.write_metadata(tmp_path / NAME, {"id": NAME})
    assert json.loads((tmp_path / NAME / ".web.json").read_text()) == {"id": NAME}


@pytest.mark.realtime(reason="a subprocess holds run A's flock while an OS thread parks on it")
def test_stalled_run_lock_never_blocks_other_runs(tmp_path):
    import subprocess
    import sys
    import threading
    import time

    a, b = tmp_path / "a", tmp_path / "b"
    for directory in (a, b):
        directory.mkdir()
        (directory / ".web.json").write_text(json.dumps({"id": directory.name}))
    holder = subprocess.Popen([sys.executable, "-c", (
        "import sys, time\nfrom pathlib import Path\nfrom giraffe import storage\n"
        "with storage.run_lock(Path(sys.argv[1])):\n print('held', flush=True)\n time.sleep(30)"),
        str(a)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        blocked = threading.Thread(target=storage.update_metadata, args=(a, {"x": 1}), daemon=True)
        blocked.start()  # parks on run A's flock
        time.sleep(0.2)
        assert blocked.is_alive()
        begin = time.monotonic()
        storage.update_metadata(b, {"x": 1})
        storage.write_metadata(b, {"id": "b", "y": 2})
        assert time.monotonic() - begin < 2
        assert "x" not in json.loads((a / ".web.json").read_text())
    finally:
        holder.kill()
        holder.wait()
    blocked.join(timeout=10)
    assert not blocked.is_alive()
    assert json.loads((a / ".web.json").read_text())["x"] == 1


# Review of PR 239: invariants across the whole failure class


def test_latency_only_metadata_is_never_adopted(tmp_path):
    # write_report gives a metadata-less run directory {"latency_summary": ...} for history
    # readers; reconciliation must never adopt it or give it a state.
    directory = tmp_path / NAME
    reporting.write_report(make_report(), directory)
    values = json.loads((directory / ".web.json").read_text())
    assert set(values) == {"latency_summary"}
    (directory / "summary.json").write_text(json.dumps({"error": "x"}))
    assert storage.derived_run_metadata(directory, alive=False)[1:] == ({}, ())
    assert reconcile_run_metadata(directory, alive=False) is None
    assert json.loads((directory / ".web.json").read_text()) == values


def test_write_report_never_writes_metadata_into_baselines(tmp_path):
    directory = tmp_path / ".baselines" / NAME
    reporting.write_report(make_report(), directory)
    assert not (directory / ".web.json").exists()


@pytest.mark.parametrize("contents,intact", [
    (JOURNAL, True),
    ('{"type":"record","record":{}}\n', False),  # recovery cannot rebuild an empty record
    ("", False),                                   # empty
    ('{"type":"header","run_id"', False),          # truncated first line
    ("not json\n", False),
    ("{}\n", False),                               # neither header nor record
    ("[1]\n", False),
])
def test_journal_intact_predicate(tmp_path, contents, intact):
    (tmp_path / "evidence.jsonl").write_text(contents)
    assert storage.journal_intact(tmp_path) is intact


def test_journal_intact_rejects_missing_and_symlinked(tmp_path):
    assert storage.journal_intact(tmp_path) is False
    (tmp_path / "real.jsonl").write_text(JOURNAL)
    (tmp_path / "evidence.jsonl").symlink_to(tmp_path / "real.jsonl")
    assert storage.journal_intact(tmp_path) is False


@pytest.mark.parametrize("contents", ["", '{"type":"hea'])
def test_unrecoverable_journal_does_not_hide_summary(tmp_path, contents):
    directory = run_dir(tmp_path, meta(states.RUN_RUNNING, started_at="2020-01-01T00:00:00Z", run_id="rid"))
    (directory / "summary.json").write_text(json.dumps({"error": "Report could not be saved"}))
    (directory / "evidence.jsonl").write_text(contents)
    result = reconcile_run_metadata(directory, alive=False)
    assert result["state"] == states.RUN_ERROR and result["error_kind"] == states.ERROR_KIND_REPORT_UNSAVED
    # Cleanup still protects any journal bytes until explicitly released (runs keep --off).
    assert storage._run(directory, None, set(), False)["protected_reason"] == "unrecovered request evidence"
    error = reporting.ReportWriteError(OSError(errno.ENOSPC, "full"), "report.json", json_complete=False)
    assert "was lost" in reporting.save_failure_summary(make_report(), directory, error)


def test_terminal_row_with_live_owner_is_still_derived(tmp_path):
    # F14 just written: error/report_unsaved with this process as owner and a fresh
    # heartbeat. Liveness only matters for in-progress rows.
    import os
    import socket
    import time

    directory = run_dir(tmp_path, meta(states.RUN_ERROR, error="e", error_kind=states.ERROR_KIND_REPORT_UNSAVED,
                                       owner_pid=os.getpid(), owner_host=socket.gethostname(),
                                       heartbeat_at=time.time()))
    (directory / "summary.json").write_text(json.dumps({"error": "e"}))
    (directory / "evidence.jsonl").write_text(JOURNAL)
    assert storage.derived_run_metadata(directory)[1]["state"] == states.RUN_INTERRUPTED
    assert reconcile_run_metadata(directory)["state"] == states.RUN_INTERRUPTED
    # An explicit alive=True for a terminal row is ignored too.
    assert derive(meta(states.RUN_ERROR, error_kind=states.ERROR_KIND_REPORT_UNSAVED), journal=True,
                  alive=True)[0]["state"] == states.RUN_INTERRUPTED
    # A live in-progress writer is still left alone.
    assert derive(meta(states.RUN_RUNNING), journal=True, alive=True) == ({}, ())


def test_report_supplies_stop_fields():
    report = make_report(interrupted=True)
    report.abort_reason = "maximum run duration reached"
    report.observations["stop_cause"] = {"kind": states.STOP_KIND_DURATION, "text": "maximum run duration reached"}
    changes, _ = derive(meta(states.RUN_INTERRUPTED, run_id="rid", finished_at="t", stop_kind=None), report=report)
    assert changes == {"stop_kind": states.STOP_KIND_DURATION, "abort_reason": "maximum run duration reached"}
    # Absent null fields are not invented; a report with no cause clears a stale one.
    assert derive(meta(states.RUN_COMPLETED, run_id="rid", finished_at="t"), report=make_report()) == ({}, ())
    stale = meta(states.RUN_COMPLETED, run_id="rid", finished_at="t", stop_kind=states.STOP_KIND_DURATION, abort_reason="x")
    assert derive(stale, report=make_report())[0] == {"stop_kind": None, "abort_reason": None}


@pytest.mark.parametrize("kind", sorted(states.ERROR_KINDS_RESOLVED_BY_REPORT | {states.ERROR_KIND_HTML_EXPORT}))
def test_error_row_never_loses_its_explanation(kind):
    # error -> completed is undeclared, so the row stays error and keeps error/error_kind.
    m = meta(states.RUN_ERROR, run_id="rid", finished_at="t", error="e", error_id="i", error_kind=kind)
    changes, remove = derive(m, report=make_report(), html=True)
    assert {**m, **changes}["state"] == states.RUN_ERROR
    assert not set(remove) & set(states.RUN_ERROR_KEYS)


@pytest.mark.parametrize("values", [meta(states.RUN_RUNNING), {"latency_summary": {}}])
def test_reconcile_removes_superseded_summary(tmp_path, values):
    directory = run_dir(tmp_path, values, report=make_report())
    (directory / "summary.json").write_text(json.dumps({"error": "x"}))
    # Derivation alone already ranks the valid report above the summary.
    _, changes, _ = storage.derived_run_metadata(directory, alive=False)
    assert "error" not in changes
    result = reconcile_run_metadata(directory, alive=False)
    assert not (directory / "summary.json").exists()
    if values.get("id"):
        assert result["state"] == states.RUN_COMPLETED and "error" not in result


def test_reconcile_keeps_summary_without_valid_report(tmp_path):
    directory = run_dir(tmp_path, meta(states.RUN_RUNNING))
    (directory / "report.json").write_text("{broken")
    (directory / "summary.json").write_text(json.dumps({"error": "x"}))
    assert reconcile_run_metadata(directory, alive=False)["state"] == states.RUN_ERROR
    assert (directory / "summary.json").exists()


def test_failure_summary_published_despite_fsync_failure(tmp_path, monkeypatch):
    directory = tmp_path / NAME
    directory.mkdir()
    original = reporting.fsync_directory

    def failing(path):
        if (Path(path) / "summary.json").exists():
            raise OSError(errno.EIO, "I/O error")
        original(path)

    monkeypatch.setattr(reporting, "fsync_directory", failing)
    error = reporting.ReportWriteError(OSError(errno.ENOSPC, "full"), "report.json", json_complete=False)
    message = reporting.save_failure_summary(make_report(), directory, error)
    assert message.endswith("a summary was saved.")
    assert json.loads((directory / "summary.json").read_text())["error"] == message


def test_compare_and_set_returns_false_when_run_vanishes_mid_lock(tmp_path, monkeypatch):
    import shutil

    directory = run_dir(tmp_path, meta(states.RUN_RUNNING))
    original = storage.read_run_metadata

    def read_then_delete(path):
        value = original(path)
        shutil.rmtree(directory)
        return value

    monkeypatch.setattr(storage, "read_run_metadata", read_then_delete)
    assert storage.update_metadata_if(directory, meta(states.RUN_RUNNING), {"x": 1}) is False
    assert not directory.exists()


def test_run_lock_refuses_symlinked_lock_file(tmp_path):
    directory = run_dir(tmp_path, meta(states.RUN_RUNNING))
    target = tmp_path / "elsewhere"
    (directory / ".web.json.lock").symlink_to(target)
    with pytest.raises(OSError):
        storage.update_metadata(directory, {"x": 1})
    assert not target.exists()


@pytest.mark.realtime(reason="another OS thread holds run_lock while this thread inspects the lock tables")
def test_run_lock_tables_are_bounded(tmp_path):
    import threading

    for index in range(20):
        directory = tmp_path / f"r{index}"
        directory.mkdir()
        storage.update_metadata(directory, {"x": index})
    assert not storage._run_locks and not storage._run_lock_users and not storage._file_locks
    directory = tmp_path / "r0"
    entered, release = threading.Event(), threading.Event()

    def hold():
        with storage.run_lock(directory):
            entered.set()
            release.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    assert entered.wait(5)
    key = str(Path(directory).resolve())
    assert storage._run_locks[key]._is_owned() is False  # owned by the other thread
    release.set()
    thread.join(5)
    assert key not in storage._run_locks
