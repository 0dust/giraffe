import json
import re
import sys

import pytest

from giraffe import cli
from giraffe.live_progress import LiveProgress
from giraffe.models import RunConfig
from tests.summary_fixtures import Stream, check, report


def config():
    return RunConfig(targets=[{"name": name, "url": "http://local/v1", "model": "tiny"}
                              for name in ("alpha", "beta")])


def rendered(view):
    console = view.live.console
    with console.capture() as capture:
        console.print(view.frame())
    return re.sub(r"\x1b\[[0-9;]*m", "", capture.get())


def condition(name, status, **fields):
    return {"event": "condition_finished", "target": "alpha", "scenario": "warm",
            "condition_summary": {"condition_id": name, "name": name, "aggregate_status": status, **fields}}


def test_first_failure_and_its_reason_survive_new_stages_and_verdicts():
    view = LiveProgress(Stream(tty=True), config())
    view(condition("First", "inconclusive"))
    view({"event": "request_completed", "target": "alpha", "condition_id": "Serving", "completed": 1,
          "condition_summary": {"failed": 1}, "request": {"status": "failed", "http_status": 503}})
    assert "First failure" not in rendered(view)
    view(condition("Serving", "failed", failed=1))
    view({"event": "condition_started", "target": "beta", "scenario": "warm", "completed": 7})
    view(condition("Later", "failed", reason="a later error"))
    frame = rendered(view)
    assert "beta" in frame and "7 requests finished" in frame
    assert "First failure  FAIL  alpha · Serving — HTTP 503" in frame
    assert "Last condition  FAIL  alpha · Later — a later error" in frame
    view(condition("Final", "passed"))
    view.finish(report([check("json", "fail")]))
    assert "First failure  FAIL  alpha · Serving — HTTP 503" in rendered(view)
    assert "Last condition  PASS  alpha · Final" in rendered(view)


@pytest.mark.parametrize("kind,planned,show_bar", [
    ("exact", 4, True), ("upper_bound", 4, False), ("duration", None, False),
])
def test_bar_only_uses_the_active_conditions_exact_plan(kind, planned, show_bar):
    view = LiveProgress(Stream(tty=True), config())
    row = {"planned_kind": kind, "planned": planned, "completed": 2}
    event = {"target": "alpha", "scenario": "warm", "condition_id": "warm", "condition_summary": row}
    view({**event, "event": "request_started"})
    view({**event, "event": "request_completed", "target": "beta",
          "condition_summary": {**row, "completed": 3}})
    frame = rendered(view)
    assert ("2/4 in this condition" in frame) == show_bar
    assert "3/4" not in frame


def test_failure_only_known_after_scoring_and_safe_terminal_text():
    view = LiveProgress(Stream(tty=True), config())
    view.finish(report([check("first_output", "fail", "Slow\x1b[2J\nresponse")]))
    assert "First failure  FAIL  local · First_Output — Slow\\x1b[2J response" in rendered(view)


@pytest.mark.parametrize("mode,live,colour", [
    ("default", True, True), ("no-colour", True, False), ("quiet", False, False),
    ("verbose", False, False), ("json", False, False), ("pipe", False, False),
    ("dumb", False, False), ("ci", False, False),
])
def test_run_selects_display_and_restores_streams(monkeypatch, tmp_path, mode, live, colour):
    monkeypatch.setenv("TERM", "dumb" if mode == "dumb" else "xterm-256color")
    monkeypatch.setenv("NO_COLOR", "1" if mode == "no-colour" else "")
    monkeypatch.setenv("CI", "1" if mode == "ci" else "")
    out, err = Stream(tty=mode != "pipe"), Stream(tty=True)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    flags = {"quiet": ["--quiet"], "verbose": ["--verbose"], "json": ["--output-format", "json"]}.get(mode, [])
    async def run(config, *, progress, **kwargs):
        progress({"event": "condition_started", "target": "alpha", "scenario": "warm"})
        progress(condition("Serving", "failed", failed=1))
        progress({"event": "run_finished", "completed": 2})
        return report([check("correctness", "fail")], overall="fail")

    monkeypatch.setattr("giraffe.runner.run_suite", run)
    code = cli.main(["run", "--url", "http://localhost:9/v1", "--model", "tiny",
                     "--checks", "correctness", "--skip-preflight",
                     "--output", str(tmp_path / "run"), *flags])
    assert code == 1
    assert sys.stderr is err and sys.stdout is out
    text = err.getvalue()
    assert ("requests finished" in text) == live
    assert ("\x1b[?25l" in text) == live
    if live:
        assert text.count("\x1b[?25l") == text.count("\x1b[?25h")
        assert "First failure" in text and "First failure" not in out.getvalue()
        assert bool(re.search(r"\x1b\[31mFAIL", text)) == colour
    if mode == "json":
        assert json.loads(out.getvalue())["outcome"] == "fail"


async def test_runner_exception_restores_cursor_and_stderr(monkeypatch):
    stream = Stream(tty=True)
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setenv("TERM", "xterm")

    async def broken(*args, **kwargs):
        print("diagnostic during run", file=sys.stderr)
        raise RuntimeError("runner error")

    monkeypatch.setattr("giraffe.runner.run_suite", broken)
    with pytest.raises(RuntimeError, match="runner error"):
        await cli._run(config(), live_progress=True)
    assert sys.stderr is stream
    assert "diagnostic during run" in stream.getvalue()
    assert "\x1b[?25h" in stream.getvalue()
