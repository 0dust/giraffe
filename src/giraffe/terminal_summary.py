"""Terminal rendering of a run: header, progress lines, warnings and the final summary.

The summary is laid out like the run-detail page from a ``RunSummary``: headline, checks, optional
measurements, performance, then the rest. Every line reaches a stream through ``Terminal.render``, which
neutralises control characters in text that came from servers or models before our own styling is added.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from giraffe import clock as _clock
from . import states
from .conditions import condition_for
from .deployment import redact_url
from .display_format import display_width, elapsed, number, pad
from .models import CHECK_NAMES, RunReport, known_request_counts
from .reporting import request_count_lines
from .server_errors import server_error_text
from .summary_model import PerformanceBlock, RunSummary, TaskResult, build_run_summary, detail_lines
from .summary_text import (OPTIONAL_NOTE, checks_title, extra_section, identity, optional_title, performance_title,
                           TASK_RESULTS_NOTE, TASK_RESULTS_TITLE, task_result_label,
                           Hint, check_status_label, load_workload_lines, load_workloads_title, progress_stage_title, report_files, telemetry_sentences, telemetry_title,
                           placement_memory, placement_text, placement_title, unavailable_rows,
                           unselected_hint)

# Composed with these glyphs; Terminal.render maps them for streams whose encoding cannot represent them.
_ASCII_GLYPHS = str.maketrans({"✓": "+", "✗": "x", "–": "-", "—": "-", "·": ".", "→": "->", "×": "x", "…": "..."})
_NEEDS_ENCODING = "✓✗–·→×…"
_STATUS_GLYPH = {states.CHECK_PASS: "✓", states.CHECK_FAIL: "✗", states.CHECK_BLOCKED: "!",
                 states.CHECK_INCONCLUSIVE: "!", states.CHECK_SKIPPED: "–"}
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
HEARTBEAT_SECONDS = 30


def visible_text(text: str) -> str:
    """Text with control characters made visible, so it cannot move the cursor, retitle the window or hide output."""
    return _CONTROL.sub(lambda match: " " if match[0] in "\t\r\n" else f"\\x{ord(match[0]):02x}", text)


class Terminal:
    """Width, colour and glyph decisions for one output stream, and the only way text reaches it."""

    def __init__(self, stream: TextIO, environ: Mapping[str, str] | None = None):
        environ = os.environ if environ is None else environ
        self.width = min(120, max(60, shutil.get_terminal_size((100, 24)).columns))
        isatty = getattr(stream, "isatty", None)
        self.color = bool(isatty and isatty()) and not environ.get("NO_COLOR") and environ.get("TERM") != "dumb"
        self.encoding = getattr(stream, "encoding", None) or "ascii"
        try:
            _NEEDS_ENCODING.encode(self.encoding)
            self.unicode = True
        except (UnicodeEncodeError, LookupError):
            self.unicode = False
        # Our escape sequences are written with this marker instead of ESC, so text from outside cannot forge one.
        self._escape = f"{os.urandom(4).hex()}"

    def _sequence(self, body: str) -> str:
        return f"{self._escape}{body}"

    def paint(self, text: str, code: str) -> str:
        return f"{self._sequence(f'[{code}m')}{text}{self._sequence('[0m')}" if self.color else text

    def bold(self, text: str) -> str:
        return self.paint(text, "1")

    def check_name(self, text: str) -> str:
        return self.paint(text, "1;36")

    def condition_title(self, title: str) -> str:
        name, separator, detail = title.partition(" · ")
        return self.check_name(name) + separator + detail

    def status(self, text: str, status: str) -> str:
        return self.paint(text, {states.CHECK_PASS: "32", states.CHECK_FAIL: "31"}.get(status, "33"))

    def link(self, text: str, uri: str) -> str:
        """An OSC 8 hyperlink around already visible ``text``."""
        if not self.color:
            return text
        return f"{self._sequence(f']8;;{uri}')}{self._escape}\\{text}{self._sequence(']8;;')}{self._escape}\\"

    def render(self, lines: Sequence[str]) -> str:
        """Final text for the stream: controls neutralised, our styling restored, ASCII stand-ins if needed."""
        text = "\n".join("\x1b".join(visible_text(part) for part in line.split(self._escape)) for line in lines)
        if self.unicode:
            return text
        return text.translate(_ASCII_GLYPHS).encode(self.encoding, "replace").decode(self.encoding)


def wrap(text: str, width: int, indent: str = "", hanging: str | None = None,
         keep: Sequence[str] = ()) -> list[str]:
    """Wrap prose at word boundaries. A word (a path or URL) is never split; it overflows only when it alone is
    wider than the line. Each ``keep`` substring (a command) is one unbreakable unit, moved whole to the next line."""
    hanging = indent if hanging is None else hanging
    words: list[str] = []
    rest = text
    for unit in keep:
        before, found, after = rest.partition(unit)
        if not found:
            continue
        # Text touching the command on either side, such as "(" or ").", stays attached to it.
        head = before.split()
        lead = head.pop() if head and not before[-1].isspace() else ""
        words += head
        tail, _, after = after.partition(" ") if after and not after[0].isspace() else ("", "", after)
        words.append(lead + unit + tail)
        rest = after
    words += rest.split()
    lines: list[str] = []
    line = ""
    for word in words:
        if not line:
            line = indent + word
        elif display_width(line) + 1 + display_width(word) <= width:
            line += " " + word
        else:
            lines.append(line)
            line = hanging + word
    return [*lines, line] if line else [indent.rstrip()]


@dataclass(frozen=True)
class Packed:
    """Items that wrap between, never inside, one another."""
    items: Sequence[str]
    separator: str = " · "


def pack(packed: Packed, width: int, indent: str) -> list[str]:
    """Lay items out line by line; an item longer than a line wraps at its own word boundaries."""
    room = width - display_width(indent)
    trailing = packed.separator.rstrip() if packed.separator.strip() == "," else ""
    lines: list[str] = []
    current = ""
    for item in packed.items:
        if current and display_width(current) + display_width(packed.separator) + display_width(item) <= room:
            current += packed.separator + item
            continue
        if current:
            lines.append(current + trailing)
        current = item
        if display_width(item) > room:
            *whole, current = wrap(item, room)
            lines.extend(whole)
    if current:
        lines.append(current)
    return [indent + line for line in lines]


def aligned_rows(term: Terminal, pairs: Sequence[tuple[str, str | Packed]], *, indent: int = 2, gap: int = 3,
                 whole: bool = False, notes: Sequence[Sequence[Hint]] = (),
                 value_styles: Mapping[str, Callable[[str], str]] | None = None) -> list[str]:
    """Label/value rows. With ``whole`` a value (a path or command) is never wrapped or moved below its label.

    ``notes[i]`` are hint texts wrapped under row ``i``'s value, indented two further columns."""
    column = indent + max(display_width(label) for label, _ in pairs) + gap
    lines: list[str] = []
    for index, (label, value) in enumerate(pairs):
        # With no room beside the label, the value gets its own lines below it.
        crowded = not whole and column > term.width // 2
        value_indent = " " * (indent + 2 if crowded else column)
        if isinstance(value, Packed):
            body = pack(value, term.width, value_indent)
        else:
            body = [value_indent + value] if whole else wrap(value, term.width, value_indent)
        if value_styles and label in value_styles:
            body = [value_indent + value_styles[label](line[len(value_indent):]) for line in body]
        if crowded:
            lines += [" " * indent + label, *body]
        else:
            lines += [pad(" " * indent + label, column) + body[0][column:], *body[1:]]
        for note in notes[index] if index < len(notes) else ():
            lines += wrap(note.text, term.width, value_indent + "  ", keep=note.commands)
    return lines


def section(term: Terminal, title: str, body: list[str]) -> list[str]:
    return [term.bold(title), *body]


def _depth_indent(depth: int) -> str:
    return "  " * (depth + 1)


def _headline_block(term: Terminal, summary: RunSummary, *, verbose: bool) -> list[str]:
    token = summary.status.upper()
    indent = " " * (len(token) + 2)
    lines = wrap(summary.headline, term.width, indent)
    lines[0] = term.status(token, summary.status) + "  " + lines[0][len(indent):]
    # The line under the headline is the run page's; what the page keeps behind Details is --verbose here.
    details = [summary.headline_detail, *(summary.headline_more if verbose else []), identity(summary),
               summary.request_line]
    breakdown = summary.request_breakdown if verbose else []
    for line in filter(None, details):
        lines.extend(wrap(line, term.width, indent))
        if line == summary.request_line:
            for part in breakdown:
                lines.extend(wrap(part, term.width, indent + "  ", indent + "    "))
    return lines


DETAIL_HINT = "Evidence behind these verdicts: --verbose, or the HTML report."


def _checks_block(term: Terminal, summary: RunSummary, target: str, *, verbose: bool = False) -> list[str]:
    selected = [check for check in summary.checks if check.target == target]
    if not selected:
        return []
    name_width = max(display_width(check.name) for check in selected)
    column = 2 + 2 + name_width + 3
    lines = []
    for check in selected:
        glyph = term.status(_STATUS_GLYPH.get(check.status, "!"), check.status)
        # The glyph alone cannot tell blocked from inconclusive; the word survives pipes and NO_COLOR.
        finding = (check.finding if check.status in {states.CHECK_PASS, states.CHECK_FAIL}
                   else f"{check_status_label(check.status)} · {check.finding}")
        if column > term.width // 2:
            lines.append(f"  {glyph} {term.check_name(check.name)}")
            lines.extend(wrap(finding, term.width, "    "))
        else:
            body = wrap(finding, term.width, " " * column)
            lines.append(f"  {glyph} {term.check_name(pad(check.name, name_width))}   " + body[0][column:])
            lines.extend(body[1:])
        indent = "    " if column > term.width // 2 else " " * column
        if check.overlap:
            lines.extend(wrap(check.overlap, term.width, indent))
        if check.detail and verbose:
            for item, text in detail_lines(check.detail):  # one fact per line; list items hang under their lead
                lines.extend(wrap(text, term.width, indent + "  • ", hanging=indent + "    ") if item
                             else wrap(text, term.width, indent))
        if check.caveat:
            lines.extend(wrap(check.caveat, term.width, indent))
    if group := summary.server_errors.get(target):
        for text in server_error_text(group):
            lines.extend(wrap(text, term.width, "  ", "    "))
    # One hint for the whole detail layer: check evidence and what the headline keeps behind Details.
    if not verbose and (any(check.detail for check in selected)
                        or (summary.headline_more and target == summary.targets[0])):
        lines.extend(wrap(DETAIL_HINT, term.width, "  "))
    return section(term, checks_title(summary, target), lines)


def _optional_block(term: Terminal, summary: RunSummary, target: str) -> list[str]:
    found = [item for item in summary.optional if item.target == target]
    if not found:
        return []
    lines = [line for item in found
             for line in wrap(f"{item.name}: {item.reason}" if item.reason else item.name, term.width, "  ", "    ")]
    lines.extend(wrap(OPTIONAL_NOTE, term.width, "  "))
    return section(term, optional_title(summary, target), lines)


def _performance_block(term: Terminal, summary: RunSummary, block: PerformanceBlock, *, verbose: bool) -> list[str]:
    pairs: list[tuple[str, str | Packed]] = list(block.rows)
    notes: list[list[Hint]] = [[] for _ in pairs]
    for state, metrics, hints in unavailable_rows(block):
        pairs.append((state, Packed(metrics, ", ")))
        notes.append(hints)
    return section(term, performance_title(summary, block, verbose=verbose), aligned_rows(term, pairs, notes=notes))


def _telemetry_block(term: Terminal, summary: RunSummary, target: str) -> list[str]:
    if target not in summary.telemetry:
        return []
    lines = wrap(" ".join(telemetry_sentences(summary.telemetry[target])), term.width, "  ")
    if text := summary.speculation.get(target):
        lines += wrap(text, term.width, "  ")
    return section(term, telemetry_title(summary, target), lines)


def _placement_block(term: Terminal, summary: RunSummary, target: str) -> list[str]:
    if target not in summary.placement:
        return []
    record = summary.placement[target]
    lines = wrap(placement_text(record), term.width, "  ", "    ")
    if memory := placement_memory(record):
        lines += wrap(memory, term.width, "  ", "    ")
    return section(term, placement_title(summary, target), lines)


def _depth_lines(term: Terminal, title: str, lines) -> list[str]:
    body = []
    for depth, text in lines:
        indent = _depth_indent(depth)
        body.extend(wrap(text, term.width, indent, indent + "  "))
    return section(term, title, body)


def _load_workloads_block(term: Terminal, summary: RunSummary, target: str) -> list[str]:
    if target not in summary.load_workloads:
        return []
    body = []
    # A line wraps between its units, never inside one, so a value stays with its unit and its name.
    for depth, text, units in load_workload_lines(summary.load_workloads[target]):
        indent = _depth_indent(depth)
        body.extend(wrap(text, term.width, indent, indent + "  ", keep=units))
    return section(term, load_workloads_title(summary, target), body)


def _extra_block(term: Terminal, summary: RunSummary, extra) -> list[str]:
    return _depth_lines(term, *extra_section(summary, extra))


def _unselected_block(term: Terminal, summary: RunSummary) -> list[str]:
    if not summary.unselected:
        return []
    lines = pack(Packed([f"{name} ({check_id})" for check_id, name in summary.unselected], ", "), term.width, "  ")
    hint = unselected_hint(summary)
    lines.extend(wrap(hint.text, term.width, "  ", keep=hint.commands))
    return section(term, "Not selected", lines)


def _report_block(term: Terminal, summary: RunSummary) -> list[str]:
    files = report_files(summary)
    if not files:
        return []
    lines = aligned_rows(term, [(label, visible_text(value)) for label, value in files], whole=True)
    if term.color and summary.html_path:
        path = visible_text(str(summary.html_path.resolve()))
        lines = [line.replace(path, term.link(path, summary.html_path.resolve().as_uri()), 1) for line in lines]
    return section(term, "Report", lines)


def summary_lines(summary: RunSummary, term: Terminal, *, verbose: bool = False) -> list[str]:
    """The complete summary, sections separated by one blank line."""
    blocks = [_headline_block(term, summary, verbose=verbose)]
    for name in summary.targets:
        blocks += [_checks_block(term, summary, name, verbose=verbose), _load_workloads_block(term, summary, name)]
    if summary.task_results:
        quote = repr if term.unicode else ascii
        rows = [(f"{quote(task.target)} · {quote(task.task_id)}", task_result_label(task))
                for task in summary.task_results]
        note = TASK_RESULTS_NOTE + " Use --summary-md PATH to save a combined report."
        blocks.append(section(term, TASK_RESULTS_TITLE, [*aligned_rows(term, rows), *wrap(note, term.width, "  ")]))
    blocks += [_optional_block(term, summary, name) for name in summary.targets]
    blocks += [_performance_block(term, summary, block, verbose=verbose) for block in summary.performance]
    blocks += [_extra_block(term, summary, extra) for extra in summary.sections]
    blocks += [_telemetry_block(term, summary, name) for name in summary.targets]
    blocks += [_placement_block(term, summary, name) for name in summary.targets]
    blocks.append(_unselected_block(term, summary))
    blocks.append(_report_block(term, summary))
    lines: list[str] = []
    for block in blocks:
        # Exactly one blank line between sections, whatever a block's own edges hold.
        while block and not block[-1].strip():
            block = block[:-1]
        while block and not block[0].strip():
            block = block[1:]
        if block:
            lines += ([""] if lines else []) + block
    return lines


def print_run_summary(report: RunReport, json_path: Path, html_path: Path | None, *, directory: Path | None = None,
                      verbose: bool = False, quiet: bool = False, stream: TextIO | None = None,
                      task_results: tuple[TaskResult, ...] = ()) -> None:
    """Print the summary; its first line is always the verdict line scripts read.

    ``json_path`` is the report file actually written or read and ``html_path`` the HTML actually written;
    ``directory`` is the run directory, by default the one holding ``json_path``."""
    stream = sys.stdout if stream is None else stream
    term = Terminal(stream)
    if quiet:
        # Scripts read these lines; they keep the report path, check count and plain, ungrouped numbers.
        passed = sum(check.status == states.CHECK_PASS for check in report.checks)
        counts = known_request_counts(report.observations.get("request_counts"))
        sent = ""
        if counts is not None:
            sent = f" · {counts['sent']} {'request' if counts['sent'] == 1 else 'requests'} sent"
        lines = [f"{report.overall.upper()}  {passed} checks passed{sent} · report: {html_path or json_path}",
                 *request_count_lines(report, grouped=False)]
    else:
        summary = build_run_summary(report, json_path=json_path, html_path=html_path, task_results=task_results,
                                    directory=Path(json_path).parent if directory is None else directory)
        lines = summary_lines(summary, term, verbose=verbose)
    print(term.render(lines), file=stream)


class Console:
    """The error stream as a sequence of blocks: warnings, the run header, progress lines."""

    def __init__(self, term: Terminal, emit: Callable[[str], None], stream: TextIO):
        self.term, self.emit, self.stream = term, emit, stream
        self.printed = False

    def write(self, lines: Sequence[str], *, separate: bool = False) -> None:
        """Print lines, preceded by one blank line when ``separate`` and something was printed before."""
        self.emit(self.term.render([*([""] if separate and self.printed else []), *lines]))
        self.printed = True

    def warn(self, message: str) -> None:
        """A warning wrapped to the terminal, continuation lines indented under the text."""
        self.write(wrap("Warning: " + message, self.term.width, "", " " * len("Warning: ")))

    def note(self, lines: Sequence[str]) -> None:
        """Lines that belong to the warning just printed, indented under its text."""
        indent = " " * len("Warning: ")
        self.write([part for line in lines for part in wrap(line, self.term.width, indent, indent + "  ")])


def _elapsed_column(seconds: float) -> str:
    """Time since the run started, with sub-second detail while it is still short."""
    return f"{seconds:.2f}s" if seconds < 10 else elapsed(seconds)


def progress_line(seconds: float, text: str) -> str:
    """One stage line: the time since the run started, then the stage."""
    return f"{_elapsed_column(seconds):>{ProgressLines.TIME_WIDTH}}  {text}"


def knee_progress_line(knee: dict) -> str:
    count = knee["measurements"]
    noun = "measurement" if count == 1 else "measurements"
    line = f"{knee['concurrency']} concurrent · {count} {noun}"
    if knee["throughput_rps"] is not None and knee.get("throughput_concurrency") is not None:
        line += f" · last {knee['throughput_rps']:.4g} req/s at {knee['throughput_concurrency']} concurrent"
    return line


class ProgressLines:
    """Elapsed time, then the stage, once per condition a target starts; a heartbeat while it keeps going.

    Only events that begin work name a stage; planning and completion events of other
    conditions arrive around them and would otherwise make the stage flicker. A condition is
    announced once, by its first start or request event, however its requests interleave with
    those of other active conditions (session turns, concurrent load points). A check-level
    start (``scenario_started``) is held back until the next event shows whether it is only the
    container of a more specific stage, which then replaces it; planning and other events in
    between do not decide that.
    """

    STAGE_EVENTS = frozenset({"scenario_started", "condition_started", "request_started", "preparation_started"})
    END_EVENTS = frozenset({"scenario_finished", "run_stopping", "run_finished"})
    TIME_WIDTH = 10

    def __init__(self, console: Console, config, *, verbose: bool = False, clock: Callable[[], float] | None = None):
        self.console, self.config, self.verbose = console, config, verbose
        self.clock = clock or _clock.monotonic
        self.stage: dict[str, str] = {}  # last title printed per target
        self.announced: dict[str, set[tuple[str, str]]] = {}  # stage instances already printed per target
        self.last: dict[str, float] = {}
        self.held: tuple[str, str, float] | None = None
        self.started = False

    def _line(self, seconds: float, text: str) -> None:
        self.console.write([progress_line(seconds, text)], separate=not self.started)
        self.started = True

    def _where(self, target: str) -> str:
        return f"{target} · " if len(self.config.targets) > 1 and target else ""

    def _instance(self, kind: str, scenario: str, event: dict) -> tuple[str, str]:
        """What one stage line stands for: a preparation, a check-level start, or a condition."""
        if kind in {"preparation_started", "scenario_started"}:
            return kind, scenario
        if self.verbose:
            return "scenario", scenario
        condition = event.get("condition") if isinstance(event.get("condition"), dict) else {}
        summary = event.get("condition_summary") if isinstance(event.get("condition_summary"), dict) else {}
        found = event.get("condition_id") or condition.get("id") or summary.get("condition_id")
        return "condition", found or condition_for(scenario, config=self.config)["id"]

    def _release_held(self) -> None:
        if self.held:
            target, title, seconds = self.held
            self.held = None
            self._line(seconds, self._where(target) + self.console.term.condition_title(title))

    def close(self) -> None:
        """Print a held-back stage line; call when the run is over, however it ended."""
        self._release_held()

    def __call__(self, event: dict) -> None:
        target, scenario, kind = event.get("target") or "", event.get("scenario"), event.get("event")
        now, seconds = self.clock(), event.get("elapsed_seconds", 0)
        if kind == "knee_measured":
            self._line(seconds, self._where(target) + knee_progress_line(event["knee"]))
            self.last[target] = now
            return
        title = instance = None
        if kind in self.STAGE_EVENTS and scenario:
            title = scenario if self.verbose else progress_stage_title(scenario, self.config, preparing=kind == "preparation_started")
            instance = self._instance(kind, scenario, event)
        if self.held and (title or kind in self.END_EVENTS):
            held_target, held_title, _ = self.held
            if not (title and held_target == target and (title == held_title or title.startswith(held_title + " · "))):
                self._release_held()
            else:
                self.held = None
        announced = self.announced.setdefault(target, set())
        if title and instance not in announced:  # keyed by condition id only: two conditions never share a line
            announced.add(instance)
            self.stage[target], self.last[target] = title, now
            if kind == "scenario_started":
                self.held = (target, title, seconds)
            else:
                self._line(seconds, self._where(target) + self.console.term.condition_title(title))
            return
        if target in self.stage and now - self.last[target] >= HEARTBEAT_SECONDS:
            parts = [f"{self._where(target)}still running"]
            if (counts := event.get("request_counts")) is not None:
                limit = f" of {number(self.config.max_requests)}" if self.config.max_requests is not None else ""
                parts.append(f"{number(counts['budget_counted'])}{limit} counted requests")
            self._line(seconds, "  " + " · ".join(parts))
            self.last[target] = now


def run_header_lines(config, term: Terminal) -> list[str]:
    """What the run is about to do, before the first request."""
    if len(config.targets) > 1:
        title = f"Giraffe · {len(config.targets)} targets"
    else:
        title = f"Giraffe · {config.targets[0].model} at {redact_url(config.targets[0].url)}"
    overrides = []
    for check_id in config.checks:
        if check_id == "load":
            timeouts = [("load", config.load_test.request_timeout_seconds)]
        else:
            timeouts = [(check_id, config.effective_check(check_id).get("request_timeout_seconds"))]
        overrides += [f"{name} {timeout:g}s" for name, timeout in timeouts
                      if timeout is not None and timeout != config.request_timeout_seconds]
    requests = number(config.max_requests) if config.max_requests is not None else "not set"
    simultaneous = number(config.concurrency) if config.concurrency is not None else "not set"
    if "knee" in config.checks and config.concurrency is None:
        simultaneous = f"{number(config.effective_check('knee')['concurrency'])} for Knee discovery"
    duration = f"{config.max_duration_seconds:,g}s" if config.max_duration_seconds is not None else "not set"
    pairs: list[tuple[str, str | Packed]] = [
        ("Checks", ", ".join(CHECK_NAMES.get(check_id, check_id) for check_id in config.checks)),
        ("Limits", f"Requests {requests} · Simultaneous {simultaneous} · Duration {duration}"),
        ("Requests", f"{config.request_timeout_seconds:g}s timeout · {config.max_output_tokens} output tokens max"
         + (" (checks override some values)" if overrides else ""))]
    if overrides:
        pairs.append(("Timeouts", " · ".join(overrides) + " (saved requests may override these)"))
    return [title, *aligned_rows(term, pairs, value_styles={"Checks": term.check_name}), "  Ctrl-C stops the run and saves a partial report."]
