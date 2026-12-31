"""In-place progress for an interactive `giraffe run`."""

import asyncio
import json
import os
import signal
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from . import clock, states
from .conditions import condition_for, request_result_text, request_status
from .display_format import elapsed, number
from .message_content import content_text, image_count, images_label
from .models import RequestRecord, RunConfig, RunReport
from .summary_text import progress_stage_title
from .terminal_summary import ProgressLines, Terminal, knee_progress_line


@dataclass
class FailedRequest:
    id: str | None
    reason: str
    checks: tuple[str, ...]
    record: RequestRecord | None = None


@dataclass
class FailureInspection:
    target: str
    condition: str
    check: str | None
    request: FailedRequest | None

    def lines(self, config, *, format_check=str):
        lines = [f"Target  {self.target}", f"Condition  {self.condition}"]
        if self.check:
            lines.append(f"Check  {format_check(self.check)}")
        evidence = self.request
        if evidence is None:
            return [*lines, "This verdict applies to the condition as a whole."]
        lines.append(f"Request  {evidence.id or 'ID unavailable'}")
        record = evidence.record
        if record is None:
            return [*lines, evidence.reason]
        lines.append(f"Fixture  {record.fixture_id}")
        if record.http_status is not None:
            lines.append(f"HTTP  {record.http_status}")
        lines.append(f"Elapsed  {number(record.elapsed_ms, 1)} ms")
        if record.request_timeout_seconds is not None:
            lines.append(f"Request timeout  {record.request_timeout_seconds:g} s")
        if config.retention == "none":
            return [*lines, "Prompt and answer excerpts hidden by --retention none."]
        evaluation = record.evaluation
        if evaluation:
            content = next((m.get("content") for m in reversed(evaluation.messages) if m.get("role") == "user"), None)
            images = image_count(content)
            prompt = (f"[{images_label(images)}] " if images else "") + content_text(content)
            if prompt:
                lines.append("Prompt  " + _excerpt(prompt))
            if evaluation.expected_provided:
                lines.append("Expected  " + _excerpt(evaluation.expected))
        if record.output:
            from .fixtures import final_answer

            answer, _, _ = final_answer(record.output)
            if answer:
                lines.append("Received  " + _excerpt(answer))
        return lines


def _excerpt(value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 200 else text[:199] + "…"


class LiveProgress:
    def __init__(self, stream, config: RunConfig):
        self.config = config
        self.term = Terminal(stream)
        self.started = clock.monotonic()
        self.stage = "Starting"
        self.stage_key = None
        self.completed = 0
        self.in_flight = OrderedDict()
        # The Rich refresh thread reads one snapshot while the event loop owns the requests.
        self.activity = (0, None, None)
        self.active_condition = None
        self.condition_progress = None
        self.knee_progress = None
        self.request_reasons: dict[tuple[str, str], FailedRequest] = {}
        self.inspection: FailureInspection | None = None
        self.keyboard_enabled = False
        self.details_open = False
        self.details = ()
        self.latest = None
        self.first_failure = None
        self.scored = False
        self.console = Console(file=stream, color_system="auto" if self.term.color else None,
                               force_terminal=True, highlight=False)
        self.live = self._new_live()
        self._showing = False  # Inside display(); the Live itself pauses while the job is in the background.
        self._fd = self._loop = self._original = None
        self._reading = self._cbreak = self._job_control = False
        self._poll = None

    def _new_live(self):
        return Live(console=self.console, get_renderable=self.frame, refresh_per_second=2,
                    redirect_stdout=False)

    def _refresh(self):
        if self.live.is_started:
            self.live.refresh()

    @staticmethod
    def _foreground(fd):
        try:
            return os.tcgetpgrp(fd) == os.getpgrp()
        except OSError:
            return False

    @contextmanager
    def display(self, stream=None):
        """Show the live frame; a run started in the background waits for `fg` to draw it."""
        try:
            fd = stream.fileno() if stream is not None else None
            background = fd is not None and os.isatty(fd) and not self._foreground(fd)
        except (AttributeError, OSError, ValueError):
            background = False
        self._showing = True
        if not background:
            self.live.start()
        try:
            yield
        finally:
            self._showing = False
            if self.live.is_started:
                self.live.stop()
            else:
                self.console.print(self.frame())

    def _pause_display(self):
        self.live.stop()  # The final frame stays in scrollback.

    def _resume_display(self):
        if self._showing and not self.live.is_started:
            # A restarted Live would move the cursor up over the shell's "Stopped" line.
            self.live = self._new_live()
            self.live.start()

    def _pause_input(self):
        if self._reading:
            self._loop.remove_reader(self._fd)
            self._reading = False
        self.keyboard_enabled = False

    def _sync_terminal(self):
        """Match input, terminal mode and display to whether this job owns the terminal."""
        import termios
        import tty

        if not self._job_control:
            return  # A signal queued before keyboard() exited.
        if not self._foreground(self._fd):
            # The shell owns the terminal mode while this job runs in the background.
            self._pause_input()
            self._cbreak = False
            self._pause_display()
            if self._poll is None:
                self._poll = self._loop.call_later(0.5, self._poll_foreground)
            return
        self._cancel_poll()
        try:
            tty.setcbreak(self._fd, termios.TCSANOW)
        except termios.error:
            self._pause_input()
            return
        self._cbreak = True
        if not self._reading:
            self._loop.add_reader(self._fd, self._read_key, self._fd, self._loop)
            self._reading = True
        self.keyboard_enabled = True
        self._resume_display()

    def _cancel_poll(self):
        if self._poll is not None:
            self._poll.cancel()
            self._poll = None

    def _poll_foreground(self):
        # Shells send no SIGCONT when `fg` takes back a running background job.
        self._poll = None
        if self._job_control:
            self._sync_terminal()

    def _suspend(self):
        import termios

        if not self._job_control:
            return
        self._pause_display()
        if self._cbreak and self._foreground(self._fd):
            termios.tcsetattr(self._fd, termios.TCSANOW, self._original)
        self._cbreak = False
        self._pause_input()
        self._loop.remove_signal_handler(signal.SIGTSTP)
        os.kill(os.getpid(), signal.SIGTSTP)
        # Continued by fg, bg or SIGCONT.
        if not self._job_control:
            return
        self._loop.add_signal_handler(signal.SIGTSTP, self._suspend)
        self._sync_terminal()

    def _name(self, target, title):
        title = self.term.condition_title(title)
        return f"{target} · {title}" if len(self.config.targets) > 1 and target else title

    def __call__(self, event: dict) -> None:
        kind = event.get("event")
        target, scenario = event.get("target"), event.get("scenario")
        if kind in {"request_started", "request_completed", "run_finished"}:
            self._track_activity(kind, target, event.get("request_slot"))
        self.completed = event.get("completed", self.completed)
        self.knee_progress = event.get("knee")
        row = event.get("condition_summary") or {}
        condition_id = event.get("condition_id") or row.get("condition_id")
        condition = (target, condition_id) if condition_id else None
        if kind in ProgressLines.STAGE_EVENTS and scenario:
            key = target, scenario, kind == "preparation_started"
            if key != self.stage_key:
                title = progress_stage_title(scenario, self.config, preparing=key[2])
                if title:
                    self.stage = self._name(target, title)
                self.stage_key = key
            if condition != self.active_condition:
                self.condition_progress = None
                self.active_condition = condition
        elif event.get("phase") == "judging":
            self.stage = "Judging responses"
            self.condition_progress = None
        elif kind == "run_stopping":
            self.stage = "Stopping"
            self.condition_progress = None
        elif kind == "run_finished":
            self.stage = "Scoring complete"
            self.condition_progress = None
        elif kind == "request_completed" and self.first_failure is None:
            request = event.get("request") or {}
            # Save evidence for the condition's result without marking the check failed.
            if (condition and row.get("failed") == 1 and condition not in self.request_reasons
                    and not event.get("intentional") and request_status(request) in {"failed", "timed_out"}):
                message = request_result_text(request)
                if request_status(request) == "timed_out" and request.get("termination_limit_seconds") is None:
                    limit = request.get("request_timeout_seconds")
                    if limit is not None:
                        message += f" (request timeout {limit:g} s)"
                self.request_reasons[condition] = FailedRequest(request.get("id"), message, tuple(request.get("check_ids", ())))
        elif kind == "condition_finished":
            evidence = self.request_reasons.pop(condition, None)
            self._condition_finished(target, scenario, row, evidence)
        if condition and condition == self.active_condition and kind in {
                "condition_started", "request_started", "request_completed", "condition_finished"}:
            planned = row.get("planned")
            self.condition_progress = ((row["completed"], planned)
                                       if row.get("planned_kind") == "exact" and planned else None)

    def _track_activity(self, kind, target, slot):
        now = clock.monotonic()
        last_completion = self.activity[2]
        if kind == "run_finished":
            self.in_flight.clear()
        elif kind == "request_started" and slot is not None:
            self.in_flight.setdefault((target, slot), now)
        elif kind == "request_completed" and slot is not None:
            self.in_flight.pop((target, slot), None)
            last_completion = now
        self.activity = (len(self.in_flight), next(iter(self.in_flight.values()), None), last_completion)

    def observe_record(self, record: RequestRecord) -> None:
        """Enrich the matching live failure without adding answer text to shared progress events."""
        key = (record.target, record.condition_id)
        evidence = self.request_reasons.get(key)
        if not evidence or evidence.id != record.id:
            return
        evidence.record = record
        if (record.score is not False
                or self.config.retention == "none" or record.workload.get("request_source") in {
                    "custom_fixtures", "request_pack"}):
            return
        if record.evaluation and record.evaluation.scorer in {"exact", "json"} and record.score_message:
            # The scorer already strips reasoning and bounds expected/received excerpts.
            detail = record.score_message.removeprefix("Answer differs from the fixture. ")
            evidence.reason = detail[:350]

    def _condition_finished(self, target, scenario, row, evidence):
        explicit = row.get("condition_verdict")
        status = explicit if explicit in states.CHECK_STATUSES else row.get("aggregate_status")
        status = {"passed": "pass", "failed": "fail"}.get(status, status)
        title = row.get("name") or scenario
        if not title or status not in states.CHECK_STATUSES:
            return
        reason = (row.get("load_point_result") or {}).get("reason") or row.get("reason")
        if status == "fail" and not reason:
            reason = evidence.reason if evidence else None
        if not reason and status == "fail" and row.get("failed"):
            count = row["failed"]
            reason = f"{number(count)} {'request' if count == 1 else 'requests'} failed"
        # A failed aggregate can be a request error within the check's allowance.
        display_status = "error" if status == "fail" and explicit != "fail" else status
        self.latest = (display_status, self._name(target, title), reason)
        if status == "fail" and self.first_failure is None:
            owner = row.get("check_id") or condition_for(scenario or title, config=self.config)["check"]
            if owner not in self.config.checks:
                candidates = [c for c in (evidence.checks if evidence else ()) if c in self.config.checks]
                if scenario in {"initial", "warm"}:
                    candidates = [c for c in ("serving", "first_output", "generation") if c in self.config.checks]
                owner = candidates[0] if len(candidates) == 1 else None
                if owner is None and len(self.config.checks) == 1:
                    owner = self.config.checks[0]
            self.inspection = FailureInspection(target, row.get("condition_id") or title, owner, evidence)
            self.first_failure = self.latest
            self.request_reasons.clear()
            self._refresh()

    def finish(self, report: RunReport) -> None:
        self.scored = True
        failed = {(check.target, check.id): check for check in report.checks
                  if check.status == "fail" and check.id in self.config.checks}
        if self.latest and self.latest[0] in {"fail", "error"}:
            self.latest = None

        # Reconcile the provisional condition with the report before the last frame.
        pinned = self.inspection
        check = failed.get((pinned.target, pinned.check)) if pinned else None
        ids = set(check.metrics.get("violations") or check.evidence_ids) if check else set()
        if check and ids and (pinned.request is None or pinned.request.id not in ids):
            # The pinned request is not part of the scored verdict.
            self.inspection = None
        elif check is None:
            self.first_failure = self.inspection = None
            self.details_open = False
            self.details = ()
            check = next(iter(failed.values()), None)
        if check is None:
            return
        detail = check.summary
        if (self.config.retention == "none" or self.config.custom_fixtures
                or self.config.request_source == "request_pack"):
            detail = check.finding_summary or check.title
        if (check.id == "first_output" and check.metrics.get("violations")
                and check.metrics.get("timing_quality", {}).get("status") != "client_delayed"):
            measured = check.metrics.get("first_output_p95_ms")
            limit = self.config.effective_check(check.id)["limits"]["first_output_ms"]
            if measured is not None and limit is not None and measured > limit:
                detail = f"First answer p95 {measured:g} ms · limit {limit:g} ms"
        if self.inspection is None:
            ids = set(check.metrics.get("violations") or check.evidence_ids)
            record = next((r for r in report.requests if r.target == check.target and r.id in ids), None)
            evidence = FailedRequest(record.id, detail, (check.id,), record) if record else None
            self.inspection = FailureInspection(check.target, check.title, check.id, evidence)
            if self.details:
                self.details = tuple(self.inspection.lines(self.config, format_check=self.term.check_name))
        self.first_failure = ("fail", self._name(check.target, check.title), detail)

    @contextmanager
    def keyboard(self, stream):
        """Read inspection keys on the event loop; leave terminal signals and piped stdin alone."""
        try:
            import termios
        except ImportError:  # Native Windows has no POSIX terminal modes; run without the inspector key.
            termios = None

        loop = asyncio.get_running_loop()
        job_signals = [sig for sig in ("SIGTSTP", "SIGCONT") if hasattr(signal, sig)]
        with ExitStack() as cleanup:
            if termios is not None:
                try:
                    fd = stream.fileno()
                    if os.isatty(fd):
                        self._fd, self._loop = fd, loop
                        self._original = termios.tcgetattr(fd)
                        cleanup.callback(self._release)
                        for name in job_signals:
                            sig = getattr(signal, name)
                            previous = signal.getsignal(sig)
                            loop.add_signal_handler(sig, self._suspend if name == "SIGTSTP" else self._sync_terminal)
                            cleanup.callback(signal.signal, sig, previous if previous is not None else signal.SIG_DFL)
                            cleanup.callback(loop.remove_signal_handler, sig)
                        # Cleared first on exit so queued signal callbacks become no-ops.
                        self._job_control = True
                        cleanup.callback(self._end_job_control)
                        self._sync_terminal()
                except (AttributeError, OSError, ValueError, NotImplementedError, RuntimeError, termios.error):
                    pass
            try:
                yield
            finally:
                self.keyboard_enabled = self.details_open = False
                if not self.scored:
                    self.details = ()

    def _end_job_control(self):
        self._job_control = False
        self._cancel_poll()

    def _release(self):
        import termios

        if self._cbreak and self._foreground(self._fd):
            termios.tcsetattr(self._fd, termios.TCSANOW, self._original)
        self._cbreak = False
        # Unregister after restoring: on macOS this clears the PENDIN flag that the restore sets.
        self._pause_input()

    def _read_key(self, fd, loop):
        try:
            # A suspended run can resume in the background while stdin is still registered.
            keys = os.read(fd, 64) if self._foreground(fd) else b""
        except OSError:
            keys = b""
        if not keys:
            # Pause only: SIGCONT re-arms input when the job returns to the foreground.
            if self._loop is None:
                self._fd, self._loop, self._reading = fd, loop, True
            self._pause_input()
            return
        # Pairs of toggles cancel out when several keypresses arrive in one read.
        if self.inspection and len(keys) % 2 and not keys.lower().strip(b"i"):
            self.details_open = not self.details_open
            self.details = (tuple(self.inspection.lines(self.config, format_check=self.term.check_name))
                            if self.details_open else ())
            self._refresh()

    def rerun_hint(self, source: Path, *, skip_preflight: bool) -> str | None:
        if not self.scored or not self.inspection:
            return None
        from .report_export import ORIGINAL_QUESTIONS_FLAG, display_path

        check = self.inspection.check
        cmd = "giraffe run --from " + display_path(source)
        label = "Rerun the original selection"
        if check and self._can_rerun_check(check):
            cmd += " --checks " + check
            label = "Rerun this check"
        if self.config.request_source == "request_pack" and self.config.request_pack.has_images:
            cmd += " " + ORIGINAL_QUESTIONS_FLAG
        if skip_preflight:
            cmd += " --skip-preflight"
        return f"{label}: {cmd}"

    def _can_rerun_check(self, check: str) -> bool:
        if check == "correctness" and self.config.request_source == "request_pack" and "load" in self.config.checks:
            # The correctness verdict includes Load's scheduled requests.
            return False
        if check not in {"access", "serving", "first_output", "generation"}:
            return True
        narrowed = self.config.model_copy(update={"checks": [check]})
        initial = self.config.effective_initial()
        narrowed_initial = narrowed.effective_initial()
        if any(initial[field] != narrowed_initial[field] for field in
               ("request_timeout_seconds", "max_output_tokens")):
            return False
        return (check not in {"serving", "first_output"}
                or self.config.effective_response() == narrowed.effective_response())

    def _verdict(self, label, result):
        status, name, reason = result
        line = Text(label + "  ")
        style = {"pass": "green", "fail": "red"}.get(status, "yellow")
        line.append(status.upper(), style=style if self.term.color else None)
        description = name + (f" — {reason}" if reason else "")
        line.append(Text.from_ansi("  " + self.term.render([description])))
        return line

    def frame(self):
        now = clock.monotonic()
        seconds = max(0, now - self.started)
        noun = "request" if self.completed == 1 else "requests"
        lines = [Text.from_ansi(self.term.render([self.stage]), no_wrap=True, overflow="ellipsis",
                                style="bold" if self.term.color else "")]
        latest, first_failure = self.latest, self.first_failure
        details = self.details if self.keyboard_enabled or self.scored else ()
        if first_failure:
            label = "First issue" if first_failure[0] == "error" else "First failure"
            lines.append(self._verdict(label, first_failure))
            if self.keyboard_enabled:
                shortcut = Text("Press ")
                shortcut.append("[i]", style="bold reverse" if self.term.color else None)
                shortcut.append(" to ")
                action = "close details" if self.details_open else "inspect failure"
                shortcut.append(action, style="bold" if self.term.color else None)
                lines.append(shortcut)
        lines.append(Text(self.term.render([f"{number(self.completed)} {noun} finished · {elapsed(seconds)} elapsed"])))
        count, oldest, last = self.activity
        if count:
            activity = f"{number(count)} in flight · oldest {elapsed(max(0, now - oldest))}"
            if last is not None:
                activity += f" · last completion {elapsed(max(0, now - last))} ago"
            lines.append(Text(self.term.render([activity])))
        progress = self.condition_progress
        if knee := self.knee_progress:
            lines.append(Text(self.term.render([knee_progress_line(knee)])))
        elif progress:
            done, total = progress
            bar = Table.grid(padding=(0, 1))
            bar.add_row(ProgressBar(total=total, completed=done, width=20, complete_style="cyan",
                                    finished_style="cyan"), Text(f"{number(done)}/{number(total)} in this condition"))
            lines.append(bar)
        if latest and latest != first_failure:
            lines.append(self._verdict("Last condition", latest))
        # Put expandable evidence below the counters so terminal overflow clips details first.
        lines.extend(Text.from_ansi(self.term.render(["  " + detail])) for detail in details)
        return Group(*lines)
