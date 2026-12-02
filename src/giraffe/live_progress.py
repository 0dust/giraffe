"""In-place progress for an interactive `giraffe run`."""

from collections import OrderedDict

from rich.console import Console, Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from . import clock, states
from .conditions import request_result_text, request_status
from .display_format import elapsed, number
from .models import RequestRecord, RunConfig, RunReport
from .summary_text import progress_stage_title
from .terminal_summary import ProgressLines, Terminal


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
        self.request_reasons: dict[tuple[str, str], tuple[str | None, str]] = {}
        self.latest = None
        self.first_failure = None
        console = Console(file=stream, color_system="auto" if self.term.color else None,
                          force_terminal=True, highlight=False)
        self.live = Live(console=console, get_renderable=self.frame, refresh_per_second=2,
                         redirect_stdout=False)

    def _name(self, target, title):
        return f"{target} · {title}" if len(self.config.targets) > 1 and target else title

    def __call__(self, event: dict) -> None:
        kind = event.get("event")
        target, scenario = event.get("target"), event.get("scenario")
        if kind in {"request_started", "request_completed", "run_finished"}:
            self._track_activity(kind, target, event.get("request_slot"))
        self.completed = event.get("completed", self.completed)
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
            # Only use a request detail once its condition has actually received a failing verdict.
            if (condition and row.get("failed") == 1 and condition not in self.request_reasons
                    and not event.get("intentional") and request_status(request) in {"failed", "timed_out"}):
                message = request_result_text(request)
                if request_status(request) == "timed_out" and request.get("termination_limit_seconds") is None:
                    limit = request.get("request_timeout_seconds")
                    if limit is not None:
                        message += f" (request timeout {limit:g} s)"
                self.request_reasons[condition] = (request.get("id"), message)
        elif kind == "condition_finished":
            evidence = self.request_reasons.pop(condition, None)
            self._condition_finished(target, scenario, row, evidence[1] if evidence else None)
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
        if (not evidence or evidence[0] != record.id or record.score is not False
                or self.config.retention == "none" or record.workload.get("request_source") in {
                    "custom_fixtures", "request_pack"}):
            return
        if record.evaluation and record.evaluation.scorer in {"exact", "json"} and record.score_message:
            # The scorer already strips reasoning and bounds expected/received excerpts.
            detail = record.score_message.removeprefix("Answer differs from the fixture. ")
            self.request_reasons[key] = (record.id, detail[:350])

    def _condition_finished(self, target, scenario, row, detail):
        explicit = row.get("condition_verdict")
        status = explicit if explicit in states.CHECK_STATUSES else row.get("aggregate_status")
        status = {"passed": "pass", "failed": "fail"}.get(status, status)
        title = row.get("name") or scenario
        if not title or status not in states.CHECK_STATUSES:
            return
        reason = (row.get("load_point_result") or {}).get("reason") or row.get("reason")
        if status == "fail" and not reason:
            reason = detail
        if not reason and status == "fail" and row.get("failed"):
            count = row["failed"]
            reason = f"{number(count)} {'request' if count == 1 else 'requests'} failed"
        self.latest = (status, self._name(target, title), reason)
        if status == "fail" and self.first_failure is None:
            self.first_failure = self.latest
            self.request_reasons.clear()
            self.live.refresh()

    def finish(self, report: RunReport) -> None:
        # Some thresholds can only be evaluated after all the traffic and judging have finished.
        if self.first_failure is None:
            for check in report.checks:
                if check.status == "fail":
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
                    self.first_failure = ("fail", self._name(check.target, check.title), detail)
                    break

    def _verdict(self, label, result):
        status, name, reason = result
        line = Text(label + "  ")
        style = {"pass": "green", "fail": "red"}.get(status, "yellow")
        line.append(status.upper(), style=style if self.term.color else None)
        description = name + (f" — {reason}" if reason else "")
        line.append("  " + self.term.render([description]))
        return line

    def frame(self):
        now = clock.monotonic()
        seconds = max(0, now - self.started)
        noun = "request" if self.completed == 1 else "requests"
        lines = [Text(self.term.render([self.stage]), no_wrap=True, overflow="ellipsis",
                      style="bold" if self.term.color else None)]
        latest, first_failure = self.latest, self.first_failure
        if first_failure:
            lines.append(self._verdict("First failure", first_failure))
        lines.append(Text(self.term.render([f"{number(self.completed)} {noun} finished · {elapsed(seconds)} elapsed"])))
        count, oldest, last = self.activity
        if count:
            activity = f"{number(count)} in flight · oldest {elapsed(max(0, now - oldest))}"
            if last is not None:
                activity += f" · last completion {elapsed(max(0, now - last))} ago"
            lines.append(Text(self.term.render([activity])))
        progress = self.condition_progress
        if progress:
            done, total = progress
            bar = Table.grid(padding=(0, 1))
            bar.add_row(ProgressBar(total=total, completed=done, width=20, complete_style="cyan",
                                    finished_style="cyan"), Text(f"{number(done)}/{number(total)} in this condition"))
            lines.append(bar)
        if latest and latest != first_failure:
            lines.append(self._verdict("Last condition", latest))
        return Group(*lines)
