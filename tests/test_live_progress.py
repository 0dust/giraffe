import json
import re
import shlex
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
    assert "First issue  ERROR  alpha · Serving — HTTP 503" in frame
    assert "Last condition  ERROR  alpha · Later — a later error" in frame
    view(condition("Final", "passed"))
    view.finish(report([check("serving", "fail").model_copy(update={"target": "alpha"})]))
    assert "First failure  FAIL  alpha · Serving — Recorded fail reason." in rendered(view)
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
        progress({**condition("Serving", "failed", failed=1, check_id="correctness"), "target": "local"})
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


def test_completed_run_saves_report_when_live_finish_raises(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("CI", raising=False)
    out, err = Stream(tty=True), Stream(tty=True)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    async def run(config, **kwargs):
        return report([check("correctness", "pass")])

    def broken_finish(self, report):
        raise RuntimeError("display error")

    monkeypatch.setattr("giraffe.runner.run_suite", run)
    monkeypatch.setattr(LiveProgress, "finish", broken_finish)
    output = tmp_path / "run"
    assert cli.main(["run", "--url", "http://localhost:9/v1", "--model", "tiny",
                     "--checks", "correctness", "--skip-preflight", "--output", str(output)]) == 0
    saved = json.loads((output / "report.json").read_text())
    assert saved["overall"] == "pass"
    assert "Live display could not finish" in caplog.text
    assert "Rerun this check" not in err.getvalue()
    assert "\x1b[?25h" in err.getvalue()


def test_background_read_pauses_keyboard_until_foreground_sync(monkeypatch):
    from unittest.mock import Mock

    view = LiveProgress(Stream(tty=True), config())
    loop = Mock()
    read = Mock()
    pgrp = {"tty": 100}
    monkeypatch.setattr("giraffe.live_progress.os.read", read)
    monkeypatch.setattr("giraffe.live_progress.os.tcgetpgrp", lambda fd: pgrp["tty"])
    monkeypatch.setattr("giraffe.live_progress.os.getpgrp", lambda: 200)
    monkeypatch.setattr("tty.setcbreak", Mock())
    view._fd, view._loop, view._reading, view.keyboard_enabled = 5, loop, True, True
    view._job_control = True

    view._read_key(5, loop)

    read.assert_not_called()
    loop.remove_reader.assert_called_once_with(5)
    assert not view.keyboard_enabled
    pgrp["tty"] = 200
    view._sync_terminal()
    loop.add_reader.assert_called_once_with(5, view._read_key, 5, loop)
    assert view.keyboard_enabled


def test_sigcont_in_background_pauses_and_foreground_resumes_with_fresh_live(monkeypatch):
    import termios
    from unittest.mock import Mock

    pgrp = {"tty": 100}
    monkeypatch.setattr("giraffe.live_progress.os.tcgetpgrp", lambda fd: pgrp["tty"])
    monkeypatch.setattr("giraffe.live_progress.os.getpgrp", lambda: 200)
    setcbreak = Mock()
    monkeypatch.setattr("tty.setcbreak", setcbreak)
    view = LiveProgress(Stream(tty=True), config())
    view._fd, view._loop, view._job_control = 5, Mock(), True
    with view.display():
        first = view.live
        assert first.is_started
        view._sync_terminal()  # SIGCONT after `bg`
        view._loop.remove_reader.assert_not_called()
        view._loop.add_reader.assert_not_called()
        setcbreak.assert_not_called()
        assert not view.keyboard_enabled and not view.live.is_started
        pgrp["tty"] = 200
        view._sync_terminal()  # SIGCONT after `fg`
        view._loop.add_reader.assert_called_once_with(5, view._read_key, 5, view._loop)
        setcbreak.assert_called_once_with(5, termios.TCSANOW)
        assert view.keyboard_enabled and view.live.is_started and view.live is not first
        view._sync_terminal()
        view._loop.add_reader.assert_called_once()
    assert not view.live.is_started


JOB_CONTROL_CHILD = """
import asyncio, os, signal, sys
child = os.fork()
if child:
    # Stand in for the shell: report the job's pid and when it stops.
    print("CHILD", child, flush=True)
    while True:
        _, status = os.waitpid(child, os.WUNTRACED)
        if os.WIFSTOPPED(status):
            print("STOPPED", flush=True)
        else:
            os._exit(os.waitstatus_to_exitcode(status))
os.setpgid(0, 0)
signal.signal(signal.SIGTTOU, signal.SIG_IGN)
os.tcsetpgrp(0, os.getpgrp())
signal.signal(signal.SIGTTOU, signal.SIG_DFL)
from giraffe.live_progress import LiveProgress
from tests.test_live_progress import condition, config
view = LiveProgress(sys.stderr, config())
view(condition("warm", "failed", reason="HTTP 503"))

async def main():
    with view.display(sys.stdin), view.keyboard(sys.stdin):
        print("READY", flush=True)
        while not view.details_open:
            await asyncio.sleep(0.01)
        print("INSPECTOR-OPEN", flush=True)

asyncio.run(main())
"""


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
@pytest.mark.realtime(reason="Stop and continue a real job on a PTY to verify terminal mode and key input recover.")
def test_ctrl_z_then_continue_restores_cbreak_and_inspector():
    import os
    import pty
    import select
    import signal
    import termios
    import time
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pid, master = pty.fork()
    if pid == 0:
        os.chdir(root)
        os.execv(sys.executable, [sys.executable, "-c", JOB_CONTROL_CHILD])
    output = b""

    def wait_for(predicate, timeout=10):
        nonlocal output
        deadline = time.monotonic() + timeout
        while not predicate():
            assert time.monotonic() < deadline, output.decode(errors="replace")[-2000:]
            if select.select([master], [], [], 0.05)[0]:
                try:
                    output += os.read(master, 4096)
                except OSError:
                    pass

    def canonical():
        return bool(termios.tcgetattr(master)[3] & termios.ICANON)

    try:
        wait_for(lambda: b"READY" in output)
        job = int(re.search(rb"CHILD (\d+)", output).group(1))
        assert not canonical()
        os.write(master, b"\x1a")
        wait_for(lambda: b"STOPPED" in output)
        restored = termios.tcgetattr(master)
        assert restored[3] & termios.ICANON and restored[3] & termios.ECHO
        os.kill(job, signal.SIGCONT)
        wait_for(lambda: not canonical())
        os.write(master, b"i")
        wait_for(lambda: b"INSPECTOR-OPEN" in output)
        status = None

        def exited():
            nonlocal status
            done, raw = os.waitpid(pid, os.WNOHANG)
            if done:
                status = raw
            return status is not None
        wait_for(exited)
        assert os.waitstatus_to_exitcode(status) == 0
        assert termios.tcgetattr(master) == restored
    finally:
        try:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        except (ProcessLookupError, ChildProcessError):
            pass
        os.close(master)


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
    assert frame.splitlines()[1].startswith("First issue  ERROR")
    view({"event": "run_finished"})
    frame = rendered(view)
    assert "in flight" not in frame and "in this condition" not in frame
    assert frame.splitlines()[1].startswith("First issue  ERROR")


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


def scored_first_output(violation):
    settings = RunConfig(targets=config().targets, checks=["first_output"], limits={"first_output_ms": 10})
    view = LiveProgress(Stream(tty=True), settings)
    view({"event": "request_completed", "target": "alpha", "condition_id": "initial",
          "condition_summary": {"failed": 1},
          "request": {"id": "initial-error", "status": "failed", "http_status": 503}})
    view({**condition("First request", "failed", condition_id="initial"), "scenario": "initial"})
    assert "First issue  ERROR  alpha · First request — HTTP 503" in rendered(view)
    view.keyboard_enabled = view.details_open = True
    view.details = tuple(view.inspection.lines(settings))

    from giraffe.models import RequestRecord

    slow = RequestRecord(id="slow-warm", target="alpha", fixture_id="warm-case", scenario="warm", check_ids=["first_output"],
                         started_at="now", status="completed", valid=True, elapsed_ms=71.3)
    failed = check("first_output", "fail", "First answer limit exceeded.",
                   metrics={"violations": [violation], "first_output_p95_ms": 72})
    view.finish(report([failed.model_copy(update={"target": "alpha", "title": "First answer"})], requests=[slow]))
    view.keyboard_enabled = False
    return view, settings


def test_final_failure_uses_saved_check_reason_after_pinned_request_error():
    view, settings = scored_first_output("slow-warm")
    frame = rendered(view)
    assert "First failure  FAIL  alpha · First answer — First answer p95 72 ms · limit 10 ms" in frame
    assert "Request  slow-warm" in view.inspection.lines(settings)
    assert "Request  slow-warm" in frame
    assert "HTTP 503" not in frame and "initial-error" not in frame


def test_final_failure_keeps_pinned_request_that_is_a_scored_violation():
    view, settings = scored_first_output("initial-error")
    lines = view.inspection.lines(settings)
    assert "Request  initial-error" in lines and "HTTP 503" in lines
    assert "initial-error" in rendered(view)


def test_final_scoring_respects_suppressed_live_excerpts():
    settings = config()
    settings.retention = "none"
    view = LiveProgress(Stream(tty=True), settings)
    view.finish(report([check("correctness", "fail", "Expected example; received private answer.",
                              finding_summary="Answer accuracy below threshold.")]))
    assert "Answer accuracy below threshold." in rendered(view)
    assert "private answer" not in rendered(view)


def test_inspector_keeps_first_matching_request_and_quotes_rerun_path(tmp_path):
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
    view.finish(report([check("json", "fail").model_copy(update={"target": "alpha"})]))
    directory = tmp_path / "one run's $result"
    command = view.rerun_hint(directory, skip_preflight=True).split(": ", 1)[1]
    assert shlex.split(command) == ["giraffe", "run", "--from", str(directory.resolve()),
                                     "--checks", "json", "--skip-preflight"]


def test_tolerated_error_clears_pin_and_does_not_offer_rerun(tmp_path):
    settings = RunConfig(targets=config().targets, checks=["serving"], limits={"max_error_rate": .5})
    view = LiveProgress(Stream(tty=True), settings)
    view(condition("Warm-up", "failed", failed=1, reason="HTTP 503"))
    assert "First issue  ERROR  alpha · Warm-up — HTTP 503" in rendered(view)
    assert view.rerun_hint(tmp_path, skip_preflight=False) is None

    passed = check("serving", "pass", metrics={"error_rate": 1 / 3}).model_copy(update={"target": "alpha"})
    view.finish(report([passed]))
    assert "HTTP 503" not in rendered(view)
    assert view.rerun_hint(tmp_path, skip_preflight=False) is None


def test_report_failure_replaces_tolerated_error_on_another_target(tmp_path):
    settings = RunConfig(targets=config().targets, checks=["serving", "json"])
    view = LiveProgress(Stream(tty=True), settings)
    view(condition("Warm-up", "failed", reason="HTTP 503"))
    passed = check("serving", "pass").model_copy(update={"target": "alpha"})
    failed = check("json", "fail").model_copy(update={"target": "beta"})
    view.finish(report([passed, failed]))
    assert "First failure  FAIL  beta · Json" in rendered(view)
    assert "HTTP 503" not in rendered(view)
    assert "--checks json" in view.rerun_hint(tmp_path, skip_preflight=False)


def test_open_inspector_keeps_progress_in_short_terminal(monkeypatch):
    from rich.live_render import LiveRender

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "16")
    view = LiveProgress(Stream(tty=True), config())
    view(condition("Warm-up", "failed", reason="HTTP 503"))
    view({"event": "request_started", "target": "alpha", "scenario": "json", "condition_id": "json",
          "request_slot": 0, "completed": 11,
          "condition_summary": {"planned": 6, "planned_kind": "exact", "completed": 4}})
    view.keyboard_enabled = view.details_open = True
    view.details = ("Target  alpha", "Condition  warm", "Check  serving", "Request  one", "Fixture  case",
                    "HTTP  503", "Elapsed  120 ms", "Request timeout  3 s",
                    "Prompt  " + "A long prompt " * 14, "Expected  42", "Received  24")
    console = view.live.console
    with console.capture() as capture:
        console.print(LiveRender(view.frame()))
    output = capture.get()
    assert "Press " in output and "close details" in output and "Request  one" in output
    assert "11 requests finished" in output and "1 in flight" in output and "4/6 in this condition" in output
    assert "..." in output


@pytest.mark.realtime(reason="Verify the printed command preserves effective request deadlines on replay.")
def test_rerun_keeps_settings_owned_by_another_check(monkeypatch, tmp_path):
    from tests.fake_endpoint import FakeEndpoint

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("CI", raising=False)
    out, err = Stream(tty=True), Stream(tty=True)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    with FakeEndpoint(response_delay=lambda p: .35 if "Copy exactly" in p["messages"][-1]["content"] else 0) as endpoint:
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps({
            "targets": [{"name": "local", "url": endpoint.url, "model": "fake-model"}],
            "checks": ["access", "serving", "first_output"],
            "samples": 2, "stream": False, "request_timeout_seconds": 3,
            "test_options": {"first_output": {"request_timeout_seconds": .08}},
        }))
        assert cli.main(["run", "--config", str(config_path), "--output", "first", "--skip-preflight"]) == 1
        hint = next(line for line in err.getvalue().splitlines() if line.startswith("Rerun the original selection: "))
        command = shlex.split(hint.split(": ", 1)[1])
        assert command[0] == "giraffe" and "--checks" not in command
        assert cli.main(command[1:]) == 1

    for report_path in (tmp_path / "first" / "report.json", next((tmp_path / "runs").glob("*/report.json"))):
        saved = json.loads(report_path.read_text())
        assert any(c["id"] == "serving" and c["status"] == "fail" for c in saved["checks"])
        assert {r["request_timeout_seconds"] for r in saved["requests"] if r["scenario"] == "warm"} == {.08}


@pytest.mark.realtime(reason="Execute both saved CLI runs with the scheduled Load request pack.")
def test_request_pack_rerun_keeps_the_load_that_produced_wrong_answers(monkeypatch, tmp_path, local_tokenizer):
    from tests.test_runner import FakeClient, pack_config

    class LoadWrongClient(FakeClient):
        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            if spec.load_point:
                record.output = "wrong under load"
            return record

    config_path = tmp_path / "config.json"
    config_path.write_text(pack_config(criteria={"min_correct_percent": 0}, max_memory_mb=0).model_dump_json())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(sys, "stdout", Stream(tty=True))
    err = Stream(tty=True)
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr("giraffe.runner.LLMClient", LoadWrongClient)

    assert cli.main(["run", "--config", str(config_path), "--output", "first", "--skip-preflight"]) == 1
    hint = next(line for line in err.getvalue().splitlines() if line.startswith("Rerun "))
    command = shlex.split(hint.split(": ", 1)[1])
    assert command[0] == "giraffe"
    assert cli.main(command[1:]) == 1

    for report_path in (tmp_path / "first" / "report.json", next((tmp_path / "runs").glob("*/report.json"))):
        saved = json.loads(report_path.read_text())
        assert saved["manifest"]["config"]["checks"] == ["load", "correctness"]
        statuses = {check["id"]: check["status"] for check in saved["checks"]}
        assert statuses["load"] == "pass" and statuses["correctness"] == "fail"
        assert any(request["load_point"] and request["score"] is False for request in saved["requests"])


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
                    for keys, expected in ((b"iii", True), (b"i", False), (b"i", True)):
                        os.write(master, keys)
                        async with asyncio.timeout(2):
                            while view.details_open != expected:
                                await asyncio.sleep(0)
                        frame = rendered(view)
                        assert ("Target  alpha" in frame) == expected
                        action = "close details" if expected else "inspect failure"
                        assert f"Press [i] to {action}" in frame
                    failed = check("serving", "fail").model_copy(update={"target": "alpha"})
                    view.finish(report([failed]))
                    raise RuntimeError("interrupted")
            assert "Target  alpha" in rendered(view)
            assert "Press [i]" not in rendered(view)
            assert termios.tcgetattr(slave) == original
            assert not view.keyboard_enabled and not view.details_open
    finally:
        os.close(master)


@pytest.mark.realtime(reason="Verify queued job-control signals after keyboard exit leave a real PTY alone.")
async def test_job_control_callbacks_after_keyboard_exit_do_nothing(monkeypatch):
    import asyncio
    import os
    import pty
    import signal
    import termios
    from unittest.mock import Mock

    view = LiveProgress(Stream(tty=True), config())
    loop = asyncio.get_running_loop()
    previous = signal.getsignal(signal.SIGTSTP)
    master, slave = pty.openpty()
    try:
        with os.fdopen(slave, "r") as keyboard:
            original = termios.tcgetattr(slave)
            monkeypatch.setattr(os, "tcgetpgrp", lambda fd: os.getpgrp())
            with view.keyboard(keyboard):
                assert view._reading
            kill = Mock()
            monkeypatch.setattr(os, "kill", kill)
            add_reader = Mock()
            monkeypatch.setattr(loop, "add_reader", add_reader)
            view._suspend()
            view._sync_terminal()
            kill.assert_not_called()
            add_reader.assert_not_called()
            assert not loop.remove_signal_handler(signal.SIGTSTP)
            assert signal.getsignal(signal.SIGTSTP) == previous
            assert termios.tcgetattr(slave) == original
            assert not view.keyboard_enabled
    finally:
        os.close(master)


@pytest.mark.realtime(reason="Wait for the real foreground poll timer that re-arms a backgrounded run.")
async def test_background_run_rearms_when_fg_sends_no_signal(monkeypatch):
    import asyncio
    import time
    from unittest.mock import Mock

    pgrp = {"tty": 100}
    monkeypatch.setattr("giraffe.live_progress.os.isatty", lambda fd: True)
    monkeypatch.setattr("giraffe.live_progress.os.tcgetpgrp", lambda fd: pgrp["tty"])
    monkeypatch.setattr("giraffe.live_progress.os.getpgrp", lambda: 200)
    monkeypatch.setattr("termios.tcgetattr", lambda fd: [0] * 7)
    monkeypatch.setattr("termios.tcsetattr", Mock())
    monkeypatch.setattr("tty.setcbreak", Mock())
    loop = asyncio.get_running_loop()
    added = []
    monkeypatch.setattr(loop, "add_reader", lambda fd, *args: added.append(fd))
    monkeypatch.setattr(loop, "remove_reader", lambda fd: True)
    stdin = Mock()
    stdin.fileno.return_value = 5
    view = LiveProgress(Stream(tty=True), config())
    with view.display(stdin), view.keyboard(stdin):
        assert not view.keyboard_enabled and not view.live.is_started and view._poll
        pgrp["tty"] = 200  # `fg` on a running job: no SIGCONT.
        deadline = time.monotonic() + 2
        while not (view.keyboard_enabled and added and view.live.is_started):
            assert time.monotonic() < deadline
            await asyncio.sleep(0.05)
        assert view._poll is None
        pgrp["tty"] = 100
        view._sync_terminal()
        assert view._poll is not None
        handle = view._poll
    assert view._poll is None and handle.cancelled()


def _hide_posix_terminal(monkeypatch):
    monkeypatch.setitem(sys.modules, "termios", None)
    monkeypatch.setitem(sys.modules, "tty", None)


async def test_keyboard_without_termios_runs_without_inspector(monkeypatch):
    import asyncio
    from unittest.mock import Mock

    _hide_posix_terminal(monkeypatch)
    monkeypatch.setattr("giraffe.live_progress.os.isatty", lambda fd: True)
    loop = asyncio.get_running_loop()
    registered = []
    monkeypatch.setattr(loop, "add_reader", lambda *args: registered.append(args))
    monkeypatch.setattr(loop, "add_signal_handler", lambda *args: registered.append(args))
    stdin = Mock()
    stdin.fileno.return_value = 5
    view = LiveProgress(Stream(tty=True), config())
    with view.keyboard(stdin):
        assert not view.keyboard_enabled
    assert not registered and not view._job_control


def test_interactive_run_without_termios_saves_report(monkeypatch, tmp_path):
    from unittest.mock import Mock

    _hide_posix_terminal(monkeypatch)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("NO_COLOR", "")
    monkeypatch.setenv("CI", "")
    out, err = Stream(tty=True), Stream(tty=True)
    stdin = Mock()
    stdin.fileno.return_value = 5
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(sys, "stdin", stdin)

    async def run(config, *, progress, **kwargs):
        progress({**condition("Serving", "failed", failed=1, check_id="correctness"), "target": "local"})
        progress({"event": "run_finished", "completed": 1})
        return report([check("correctness", "fail")], overall="fail")

    monkeypatch.setattr("giraffe.runner.run_suite", run)
    output = tmp_path / "run"
    assert cli.main(["run", "--url", "http://localhost:9/v1", "--model", "tiny", "--checks", "correctness",
                     "--skip-preflight", "--output", str(output)]) == 1
    assert json.loads((output / "report.json").read_text())["overall"] == "fail"
    text = err.getvalue()
    assert "requests finished" in text and "\x1b[?25l" in text
    assert "Rerun this check: giraffe run --from " in text
