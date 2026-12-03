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
    assert ("Rerun this check: giraffe run --from " in text) == live
    assert ("requests finished" in text) == live
    assert ("\x1b[?25l" in text) == live
    if live:
        assert text.count("\x1b[?25l") == text.count("\x1b[?25h")
        assert "First failure" in text and "First failure" not in out.getvalue()
        assert bool(re.search(r"\x1b\[31mFAIL", text)) == colour
        assert ("\x1b[1;36mServing\x1b[0m" in text) == colour
        assert ("\x1b[1;36mAnswer correctness\x1b[0m" in text) == colour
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
        await cli._run(config(), live_progress=LiveProgress(stream, config()))
    assert sys.stderr is stream
    assert "diagnostic during run" in stream.getvalue()
    assert "\x1b[?25h" in stream.getvalue()


def test_waiting_updates_without_new_events_and_failure_keeps_second_row(monkeypatch):
    now = 10
    monkeypatch.setattr("giraffe.live_progress.clock.monotonic", lambda: now)
    view = LiveProgress(Stream(tty=True), config())
    view(condition("Serving", "failed", reason="HTTP 503"))
    start = {"event": "request_started", "target": "alpha", "scenario": "warm", "condition_id": "warm",
             "condition_summary": {"planned": 4, "planned_kind": "exact", "completed": 0}}
    view({**start, "request_slot": 0})
    now = 13
    view({**start, "request_slot": 1})
    now = 15
    assert "2 in flight · oldest 5s" in rendered(view)
    view({"event": "request_completed", "target": "alpha", "request_slot": 0, "completed": 1})
    now = 20
    frame = rendered(view)
    assert "1 in flight · oldest 7s · last completion 5s ago" in frame
    assert frame.splitlines()[1].startswith("First failure  FAIL")
    view({"event": "run_finished"})
    frame = rendered(view)
    assert "in flight" not in frame and "in this condition" not in frame
    assert frame.splitlines()[1].startswith("First failure  FAIL")


@pytest.mark.parametrize("source,retention,show", [
    ("builtin", "failures", True), ("request_pack", "all", False),
    ("custom_fixtures", "failures", False), ("builtin", "none", False),
])
def test_only_matching_retained_builtin_answers_enrich_failure(source, retention, show):
    from tests.test_check_intent_round2_core import record

    settings = config()
    settings.retention = retention
    view = LiveProgress(Stream(tty=True), settings)
    view({"event": "request_completed", "target": "alpha", "condition_id": "warm",
          "condition_summary": {"failed": 1}, "request": {"status": "completed", "score": False, "id": "r"}})
    r = record(target="alpha", condition_id="warm", score=False, workload={"request_source": source},
               evaluation={"messages": [], "scorer": "exact"}, score_message='Expected: "42"; received: "24".')
    view.observe_record(r)
    view.observe_record(r.model_copy(update={"id": "different", "score_message": "unrelated answer"}))
    view(condition("warm", "failed", failed=1))
    frame = rendered(view)
    assert "unrelated answer" not in frame
    assert ('Expected: "42"; received: "24".' in frame) == show


def test_timeout_uses_configured_limit_when_termination_limit_unavailable():
    view = LiveProgress(Stream(tty=True), config())
    view({"event": "request_completed", "target": "alpha", "condition_id": "warm",
          "condition_summary": {"failed": 1}, "request": {"status": "timeout", "request_timeout_seconds": 5}})
    view(condition("warm", "failed", failed=1))
    assert "request timeout 5 s" in rendered(view)


def test_first_answer_p95_uses_effective_check_limit():
    settings = RunConfig(targets=config().targets, limits={"first_output_ms": 100},
                         test_options={"first_output": {"limits": {"first_output_ms": 20}}})
    view = LiveProgress(Stream(tty=True), settings)
    view.finish(report([check("first_output", "fail", metrics={"violations": ["r"], "first_output_p95_ms": 50})]))
    assert "First answer p95 50 ms · limit 20 ms" in rendered(view)



def test_final_scoring_respects_suppressed_live_excerpts():
    settings = config()
    settings.retention = "none"
    view = LiveProgress(Stream(tty=True), settings)
    view.finish(report([check("correctness", "fail", "Expected example; received private answer.",
                              finding_summary="Answer accuracy below threshold.")]))
    assert "Answer accuracy below threshold." in rendered(view)
    assert "private answer" not in rendered(view)


def test_inspector_keeps_first_matching_request_and_quotes_rerun_path(tmp_path):
    import shlex
    from tests.test_check_intent_round2_core import record

    settings = RunConfig(targets=config().targets, checks=["json", "correctness"])
    view = LiveProgress(Stream(tty=True), settings)
    event = {"event": "request_completed", "target": "alpha", "condition_id": "json_1",
             "condition_summary": {"failed": 1},
             "request": {"id": "one", "score": False, "status": "completed", "check_ids": ["json"]}}
    view(event)
    r = record("one", target="alpha", condition_id="json_1", score=False,
               fixture_id="case.v1", output="<think>private reasoning</think>24",
               evaluation={"messages": [{"role": "user", "content": "Answer the question."}],
                           "scorer": "exact", "expected": "42", "expected_provided": True})
    view.observe_record(r)
    view(condition("json_1", "failed", check_id="json"))
    view(condition("later", "failed", check_id="correctness"))
    details = "\n".join(view.inspection.lines(settings))
    assert all(s in details for s in ("Request  one", "Check  json", "Fixture  case.v1",
                                      "Prompt  Answer the question.", "Expected  42", "Received  24"))
    assert "private reasoning" not in details
    settings.retention = "none"
    hidden = "\n".join(view.inspection.lines(settings))
    assert "Request  one" in hidden and "Received" not in hidden and "Prompt  Answer" not in hidden
    directory = tmp_path / "one run's $result"
    command = view.rerun_hint(directory, skip_preflight=True).split(": ", 1)[1]
    assert shlex.split(command) == ["giraffe", "run", "--from", str(directory.resolve()),
                                     "--checks", "json", "--skip-preflight"]


def test_shared_condition_without_a_selected_owner_reruns_original_selection(tmp_path):
    settings = RunConfig(targets=config().targets, checks=["correctness", "json"])
    view = LiveProgress(Stream(tty=True), settings)
    view(condition("shared-probe", "failed", check_id="gpu"))
    hint = view.rerun_hint(tmp_path, skip_preflight=False)
    assert "original selection" in hint and "--checks" not in hint
    assert "condition as a whole" in "\n".join(view.inspection.lines(settings))


@pytest.mark.realtime(reason="Verify real PTY input readiness and terminal mode restoration on the asyncio selector.")
async def test_keyboard_toggles_without_enter_and_restores_terminal(monkeypatch):
    import asyncio
    import os
    import pty
    import termios

    view = LiveProgress(Stream(tty=True), config())
    view(condition("warm", "failed", reason="HTTP 503"))
    assert "Press [i]" not in rendered(view)
    master, slave = pty.openpty()
    try:
        with os.fdopen(slave, "r") as keyboard:
            original = termios.tcgetattr(slave)
            monkeypatch.setattr(os, "tcgetpgrp", lambda fd: os.getpgrp())
            with pytest.raises(RuntimeError, match="interrupted"):
                with view.keyboard(keyboard):
                    assert view.keyboard_enabled
                    assert "Press [i] to inspect failure" in rendered(view)
                    assert termios.tcgetattr(slave)[3] & termios.ISIG
                    for expected in (True, False):
                        os.write(master, b"i")
                        async with asyncio.timeout(2):
                            while view.details_open != expected:
                                await asyncio.sleep(0)
                        frame = rendered(view)
                        assert ("Target  alpha" in frame) == expected
                        action = "close details" if expected else "inspect failure"
                        assert f"Press [i] to {action}" in frame
                    raise RuntimeError("interrupted")
            assert termios.tcgetattr(slave) == original
            assert not view.keyboard_enabled and not view.details_open
    finally:
        os.close(master)
