"""giraffe report: a failed .web.json update after rendering still exits 4 with one
clear line naming .web.json, and --html still names the HTML it wrote (PR 239)."""

import errno

import pytest

from giraffe import states, storage
from giraffe.models import RunConfig
from giraffe.reporting import write_report
from tests.test_web import config, report

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.mark.parametrize("html", [True, False])
def test_report_reconcile_failure_is_clear(tmp_path, monkeypatch, capsys, html):
    from giraffe.cli import main
    directory = tmp_path / "run"
    write_report(report(RunConfig.model_validate(config())), directory)
    capsys.readouterr()

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(storage, "reconcile_run_metadata", full)
    code = main(["report", str(directory), *(["--html"] if html else [])])
    out, err = capsys.readouterr()
    assert code == states.EXIT_CODE_USAGE
    assert ("HTML: " in out) is html
    if html:
        assert (directory / "report.html").is_file()
    lines = [line for line in err.splitlines() if ".web.json" in line]
    assert len(lines) == 1 and "No space left on device" in lines[0], err
