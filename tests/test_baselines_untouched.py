"""PR 239 re-review (class B): nothing reachable from reconciliation, recovery, report
or failure-summary writing, latency or keep/cleanup writes into a ``.baselines`` tree.

Every writer is exercised against a run-shaped directory inside ``.baselines`` and
must leave its files byte-identical, create no lock file, and create no directory.
"""

import errno
import json
import time

import pytest

from giraffe import reporting, states, storage
from giraffe.models import RunReport
from tests.test_web_metadata_reconcile import journal

NAME = "run-1"


def make_report():
    return RunReport(run_id="rid", started_at="2020-01-01T00:00:00Z", finished_at="2020-01-01T00:00:01Z",
                     overall="pass", manifest={}, observations={})


@pytest.fixture
def baseline(tmp_path):
    directory = tmp_path / ".baselines" / NAME
    directory.mkdir(parents=True)
    (directory / ".web.json").write_text(json.dumps({"id": NAME, "state": states.RUN_RUNNING}))
    (directory / "report.json").write_text(make_report().model_dump_json())
    (directory / "summary.json").write_text(json.dumps({"error": "stale"}))
    return directory


def snapshot(directory):
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def test_predicate_covers_given_absolute_and_resolved_forms(tmp_path, monkeypatch, baseline):
    assert storage.is_baseline_path(baseline)
    monkeypatch.chdir(baseline.parent)
    assert storage.is_baseline_path(NAME)  # relative: only the absolute form shows it
    link = tmp_path / "alias"
    link.symlink_to(baseline)
    assert storage.is_baseline_path(link)  # resolved form
    assert not storage.is_baseline_path(tmp_path / "run")


def test_reconcile_leaves_baseline_untouched(baseline):
    before = snapshot(baseline)
    assert storage.reconcile_run_metadata(baseline, alive=False) is None
    assert snapshot(baseline) == before  # summary.json kept, no .web.json.lock


@pytest.mark.parametrize("write", [
    lambda d: storage.write_metadata(d, {"id": NAME}),
    lambda d: storage.update_metadata(d, {"x": 1}),
    lambda d: storage.update_metadata_if(d, {"id": NAME, "state": states.RUN_RUNNING}, {"x": 1}),
    lambda d: storage.write_metadata_unless(d, {"id": NAME}, lambda current: False),
    lambda d: storage._write_metadata(d, {"id": NAME}),
], ids=["write_metadata", "update_metadata", "update_metadata_if", "write_metadata_unless", "_write_metadata"])
def test_metadata_writers_refuse_baselines(baseline, write):
    before = snapshot(baseline)
    with pytest.raises(PermissionError):
        write(baseline)
    assert snapshot(baseline) == before


def test_write_metadata_does_not_create_directory_in_baselines(tmp_path):
    target = tmp_path / ".baselines" / "new"
    with pytest.raises(PermissionError):
        storage.write_metadata(target, {"id": "new"})
    assert not target.exists()


def test_set_kept_refuses_baselines(baseline):
    before = snapshot(baseline)
    for kept in (True, False):
        with pytest.raises(ValueError):
            storage.set_kept(baseline, kept)
    assert snapshot(baseline) == before


def test_heartbeat_never_writes_baselines(baseline):
    before = snapshot(baseline)
    heartbeat = storage.Heartbeat(baseline, interval=0.01).start()
    time.sleep(0.05)
    heartbeat.close()
    assert snapshot(baseline) == before


def test_write_report_adds_no_latency_metadata_to_baselines(baseline):
    (baseline / "summary.json").unlink()
    meta = (baseline / ".web.json").read_bytes()
    reporting.write_report(make_report(), baseline)
    assert (baseline / ".web.json").read_bytes() == meta
    assert not (baseline / ".web.json.lock").exists()


@pytest.mark.parametrize("json_complete", [False, True])
def test_save_failure_summary_refuses_baselines(baseline, json_complete):
    (baseline / "report.html").write_text("<html></html>")
    before = snapshot(baseline)
    error = OSError(errno.ENOSPC, "No space left on device")
    error.json_complete = json_complete
    reporting.save_failure_summary(make_report(), baseline, error)
    assert snapshot(baseline) == before


def test_cli_report_never_recovers_into_baselines(tmp_path):
    from giraffe.cli import main

    source = tmp_path / NAME
    journal(source, {"state": states.RUN_INTERRUPTED})
    directory = tmp_path / ".baselines" / NAME
    directory.parent.mkdir()
    source.rename(directory)
    before = snapshot(directory)
    assert main(["report", str(directory)]) != 0
    assert snapshot(directory) == before
