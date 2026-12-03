import errno
import json
from pathlib import Path

import pytest

from giraffe.models import CheckResult, RequestRecord, RunReport
from giraffe.report_html import FAILED, write_report_html
from giraffe.reporting import ReportWriteError, report_write_warning, save_failure_summary, write_report
from giraffe.storage import RUN_LOCK_FILE


def tiny_report():
    return RunReport(run_id="complete", started_at="2026-10-20T00:00:00Z",
        finished_at="2026-10-20T00:00:01Z", overall="pass",
        manifest={"config": {"retention": "all"}},
        checks=[CheckResult(id="correctness", title="Correctness", target="local",
                            status="pass", summary="Answer correct", evidence_ids=["answer"])],
        requests=[RequestRecord(id="answer", target="local", fixture_id="tiny", scenario="warm",
            check_ids=["correctness"], started_at="2026-10-20T00:00:00Z", status="completed",
            valid=True, score=True, output="Complete evidence", elapsed_ms=10)])


def stale_page(root: Path) -> bytes:
    """A Giraffe page of another report.json."""
    other = root / "older"
    write_report(tiny_report(), other)
    assert write_report_html(other).path is not None
    return (other / "report.html").read_bytes()


@pytest.mark.parametrize("code,reason", [(errno.ENOSPC, "disk full"), (errno.EACCES, "permission denied")])
def test_html_write_failure_preserves_complete_json_and_reports_phase(tmp_path, monkeypatch, code, reason):
    report = tiny_report()
    before = report.model_dump_json()
    page = stale_page(tmp_path / "elsewhere")
    (tmp_path / "report.html").write_bytes(page)
    replace = Path.replace

    def fail_html_replace(self, target):
        if Path(target).name == "report.html":
            raise OSError(code, "write failed")
        return replace(self, target)

    write_report(report, tmp_path)
    assert not (tmp_path / "report.html").exists()  # A stale page never outlives a new report.json.
    (tmp_path / "report.html").write_bytes(page)
    monkeypatch.setattr(Path, "replace", fail_html_replace)
    result = write_report_html(tmp_path)
    expected = f"HTML report could not be saved: {reason}; report.json is complete"
    assert result.status == FAILED and result.path is None and result.warning == expected
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["overall"] == "pass"
    assert saved["requests"][0]["output"] == "Complete evidence"
    assert saved["checks"][0]["status"] == "pass"
    assert not (tmp_path / "report.html").exists()  # The stale page describes another report.
    assert not list(tmp_path.glob("*.tmp"))
    assert not (tmp_path / "summary.json").exists()
    assert report.model_dump_json() == before


def test_cleanup_failure_after_complete_json_keeps_the_report(tmp_path, monkeypatch):
    (tmp_path / "evidence.jsonl").write_text('{"type":"header"}\n')
    unlink = Path.unlink

    def fail_journal_unlink(self, missing_ok=False):
        if self.name == "evidence.jsonl":
            raise OSError(errno.EACCES, "denied")
        return unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail_journal_unlink)
    with pytest.raises(ReportWriteError) as raised:
        write_report(tiny_report(), tmp_path)
    error = raised.value
    assert error.failed_file == "evidence.jsonl" and error.json_complete is True
    expected = "Report cleanup could not finish: permission denied; report.json is complete"
    assert report_write_warning(error) == expected
    assert save_failure_summary(tiny_report(), tmp_path, error) == expected
    assert json.loads((tmp_path / "report.json").read_text())["overall"] == "pass"
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("existing", ["none", "previous report", "stale page", "unrelated page", "symlinks"])
def test_json_write_failure_still_saves_summary_with_error_state(tmp_path, monkeypatch, existing):
    report = tiny_report()
    replace = Path.replace

    json_path = tmp_path / "report.json"
    page = tmp_path / "report.html"
    previous = tiny_report()
    previous.run_id = "previous"
    if existing == "previous report":
        write_report(previous, tmp_path)
        assert write_report_html(tmp_path).path == page
    elif existing == "stale page":
        page.write_bytes(stale_page(tmp_path / "elsewhere"))
    elif existing == "unrelated page":
        page.write_bytes(b"<!doctype html><title>My own page</title>")
    elif existing == "symlinks":
        source = write_report(previous, tmp_path / "elsewhere")
        json_path.symlink_to(source)
        page.symlink_to(write_report_html(source.parent).path)
    before_json = json_path.read_bytes() if json_path.exists() else None
    before_html = page.read_bytes() if page.exists() else None

    def fail_json_replace(self, target):
        if Path(target).name == "report.json":
            raise OSError(errno.ENOSPC, "disk full")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_json_replace)
    with pytest.raises(ReportWriteError) as raised:
        write_report(report, tmp_path)
    error = raised.value
    assert error.failed_file == "report.json" and error.json_complete is False
    assert error.errno == errno.ENOSPC
    message = save_failure_summary(report, tmp_path, error)
    assert "1 requests was lost; a summary was saved" in message
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["state"] == "error"
    assert (json_path.read_bytes() if json_path.exists() else None) == before_json
    if existing in ("previous report", "unrelated page", "symlinks"):
        assert page.read_bytes() == before_html
    else:
        assert not page.exists()
    if existing == "symlinks":
        assert json_path.is_symlink() and page.is_symlink()
    assert not list(tmp_path.glob("*.tmp"))


def test_unavailable_folder_lock_leaves_page_intact_and_still_saves_failure_summary(tmp_path):
    report = tiny_report()
    page = tmp_path / "report.html"
    before = stale_page(tmp_path / "elsewhere")
    page.write_bytes(before)
    (tmp_path / RUN_LOCK_FILE).mkdir()  # Neither the writer nor its cleanup can take the lock.

    with pytest.raises(ReportWriteError) as raised:
        write_report(report, tmp_path)
    message = save_failure_summary(report, tmp_path, raised.value)

    assert json.loads((tmp_path / "summary.json").read_text())["error"] == message
    assert page.read_bytes() == before
