"""What a finished run says, as data, independent of how it is shown.

``RunSummary`` is built once from a report and rendered by the terminal printer and by the CI Markdown and
JUnit exports, so they cannot disagree. It holds facts and the one-line finding; the words around them live in
``summary_text``. ``run_headline`` mirrors ``mainFinding`` in ``static/app.js``; tests keep the two in step.
"""
from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import states
from .conditions import condition_labels
from .deployment import redact_url
from .models import CHECK_NAMES, LEGACY_LOAD_CHECK_TITLES, CheckResult, RunReport, check_title
from .performance import UnavailableKpis, default_window_summaries
from .reporting import HTML_RUN_ID_META, comparison_summary, request_count_lines

ATTENTION_ORDER = {status: rank for rank, status in enumerate((
    states.CHECK_FAIL, states.CHECK_BLOCKED, states.CHECK_INCONCLUSIVE, states.CHECK_SKIPPED, states.CHECK_PASS))}
OPTIONAL_SCENARIOS = frozenset({states.PREPARATION_RUNTIME_METRICS_DISCOVERY, states.SETUP_PROBE_PERFORMANCE_EVIDENCE})


@dataclass(frozen=True)
class CheckLine:
    target: str
    id: str
    name: str
    status: str
    finding: str
    position: int  # order in the report, for exports that keep it
    baseline_note: str = ""  # a baseline regression touching this check; never changes its status


@dataclass(frozen=True)
class OptionalItem:
    target: str
    name: str
    reason: str


@dataclass(frozen=True)
class PerformanceBlock:
    target: str
    window: str  # full window id
    workload_label: str | None
    rows: list[tuple[str, str]]  # label, "value unit"
    unavailable: list[UnavailableKpis]  # state, metric labels, explanation and what to try next


@dataclass(frozen=True)
class ExtraSection:
    kind: str  # gateway_policy, gateway_attribution, gateway_access, multi_user or baseline
    target: str
    data: Any


@dataclass(frozen=True)
class RunSummary:
    status: str
    headline: str
    targets: list[str]
    model: str | None  # of a single target
    endpoint: str | None  # redacted
    duration_seconds: float | None
    request_lines: list[str]
    abort_reason: str | None
    note: str
    checks: list[CheckLine] = field(default_factory=list)  # attention first within each target
    optional: list[OptionalItem] = field(default_factory=list)
    performance: list[PerformanceBlock] = field(default_factory=list)
    sections: list[ExtraSection] = field(default_factory=list)
    telemetry: dict[str, list[str]] = field(default_factory=dict)  # target -> snapshot statuses
    unselected: list[tuple[str, str]] = field(default_factory=list)  # (id, name)
    selected_ids: list[str] = field(default_factory=list)
    # Where the report was actually saved or opened from, as the caller knows it; never derived from a name.
    json_path: Path | None = None
    html_path: Path | None = None  # only when written
    directory: Path | None = None

    @property
    def multi(self) -> bool:
        return len(self.targets) > 1


def _config(report: RunReport) -> dict[str, Any]:
    config = (report.manifest or {}).get("config")
    return config if isinstance(config, dict) else {}


def check_name(check: CheckResult) -> str:
    return check_title(check.id) if check.id in CHECK_NAMES or check.id in LEGACY_LOAD_CHECK_TITLES else check.title


def unselected_check(check: CheckResult, report: RunReport) -> bool:
    """Skipped because the run did not select it; the one definition (``unselectedCheck`` in app.js).

    The configured check list decides when the report has one, so an explicitly selected skip stays a result.
    Otherwise the runner's wording does: "Not selected." for checks it lists without running them, and
    "Not selected for this run." in older reports."""
    if check.status != states.CHECK_SKIPPED:
        return False
    configured = _config(report).get("checks")
    if isinstance(configured, list):
        return check.id not in configured
    return re.fullmatch(r"Not selected(?: for this run)?\.?", check.summary or "", re.I) is not None


def user_stopped(report: RunReport) -> bool:
    # Parity with userStopped in app.js, which matches this text case-insensitively; the runner writes
    # states.STOP_CANCELLED_BY_USER.
    return re.fullmatch(r"cancel(?:l)?ed by user", report.abort_reason or "", re.I) is not None


def short_reason(reason: str) -> tuple[str, str]:
    """First two sentences and the rest (``shortReason`` in app.js)."""
    text = re.sub(r"To conclude,\s*", "", reason or "", flags=re.I).strip()
    sentences = [re.sub(r"^(\s*[\"'“‘(\[{]*)([^\W\d_])", lambda match: match[1] + match[2].upper(), sentence, count=1)
                 for sentence in re.findall(r"[\s\S]+?(?:[.!?]+(?=\s|\Z)|\Z)", text) or [text]]
    return "".join(sentences[:2]).strip(), "".join(sentences[2:]).strip()


def _summary_text(report: RunReport) -> str:
    summary = report.observations.get("summary")
    return summary.strip() if isinstance(summary, str) else ""


def _count(value: Any) -> str:
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def run_headline(report: RunReport) -> str:
    """The one-line finding the run-detail page leads with (``mainFinding`` in app.js)."""
    if user_stopped(report):
        return "Stopped by you"
    if report.abort_reason == states.STOP_RUN_CANCELLED:
        return "Stopped"
    summary = _summary_text(report)
    if re.search(r"could not connect|no checks could run", summary, re.I):
        return short_reason(summary)[0]
    checks = [check for check in report.checks if check.id != states.CHECK_ID_BASELINE]
    if not checks:
        return "No checks ran"
    failed = next((check for check in checks if check.status == states.CHECK_FAIL), None)
    if failed:
        scored, correct = failed.metrics.get("scored"), failed.metrics.get("correct")
        if scored and isinstance(correct, (int, float)) and correct < scored:
            return f"{check_name(failed)}: {_count(correct)} of {_count(scored)} correct"
        return f"{check_name(failed)} failed"
    if report.abort_reason:
        return "Run stopped with partial results"
    uncertain = next((check for check in checks if check.required is not False
                      and check.status in {states.CHECK_BLOCKED, states.CHECK_INCONCLUSIVE}), None)
    if uncertain:
        return f"{check_name(uncertain)} is {uncertain.status}"
    baseline = (report.baseline or {}).get("status")
    if baseline == states.CHECK_FAIL:
        return "A material regression was detected"
    if baseline == states.CHECK_INCONCLUSIVE:
        return "The baseline comparison is inconclusive"
    if any(check.required is not False and check.status == states.CHECK_SKIPPED and not unselected_check(check, report)
           for check in checks):
        return "Some selected checks did not run"
    if all(check.status == states.CHECK_SKIPPED for check in checks):
        return "No checks ran"
    if report.overall == states.CHECK_PASS:
        return "Selected acceptance checks passed"
    return "Review the recorded acceptance results"


def target_names(report: RunReport) -> list[str]:
    configured = [target.get("name") for target in _config(report).get("targets") or [] if isinstance(target, dict)]
    return [name for name in configured if name] or list(dict.fromkeys(check.target for check in report.checks))


def _duration_seconds(report: RunReport) -> float | None:
    try:
        seconds = (datetime.fromisoformat(report.finished_at) - datetime.fromisoformat(report.started_at)).total_seconds()
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _optional_measurements(report: RunReport, target: str) -> list[tuple[str, str]]:
    """Unavailable optional measurements, under the condition the run-detail page shows its card."""
    observation = report.observations.get("targets", {}).get(target, {})
    history = list(observation.get("preparations", {}).values())
    current = observation.get("preparation") or (history[-1] if history else None)
    found: dict[str, tuple[str, str]] = {}
    for item in [current, *(item for item in history if current is None or item["scenario"] != current["scenario"])]:
        if item and item.get("scenario") in OPTIONAL_SCENARIOS and item.get("status") == "unavailable" and (
                item is current or item["scenario"] == states.SETUP_PROBE_PERFORMANCE_EVIDENCE):
            found[item["scenario"]] = (item.get("step") or item["scenario"], item.get("reason") or "")
    probe = next((row for row in report.conditions if row.get("target") == target
                  and row.get("condition_id") == states.SETUP_PROBE_PERFORMANCE_EVIDENCE), None)
    if probe and probe.get("status") != states.CONDITION_AGGREGATE_PASSED:
        found.setdefault(states.SETUP_PROBE_PERFORMANCE_EVIDENCE, (
            condition_labels()[states.SETUP_PROBE_PERFORMANCE_EVIDENCE],
            probe.get("reason") or observation.get("token_evidence", {}).get("reason", "")))
    return list(found.values())


def checks_with_baseline_notes(report: RunReport) -> list[tuple[CheckResult, str]]:
    """Each selected check with its own result, and a note when a baseline regression touches it."""
    config = _config(report)
    checks = [check for check in report.checks
              if check.id != states.CHECK_ID_BASELINE and not unselected_check(check, report)]
    selected = config.get("checks")
    if report.overall == states.CHECK_BLOCKED and isinstance(selected, list):
        present = {(check.target, check.id) for check in checks}
        for target in config.get("targets", []):
            for check_id in (check_id for check_id in selected if isinstance(check_id, str)):
                if (target["name"], check_id) not in present:
                    checks.append(CheckResult(id=check_id, target=target["name"],
                        title=check_title(check_id), status=states.CHECK_BLOCKED,
                        summary=report.abort_reason or "Run blocked before this check could execute."))
    notes: dict[tuple[str, str], str] = {}
    baseline = report.baseline or {}
    for comparison in report.checks:
        if comparison.id != states.CHECK_ID_BASELINE or comparison.status not in states.PROBLEM_STATUSES:
            continue
        target_checks = [check for check in checks if check.target == comparison.target]
        if not target_checks:
            continue
        target = next((target for target in baseline.get("targets", [])
                       if target.get("target") == comparison.target), {})
        regressed = {row.get("check") for row in target.get("comparisons", []) if row.get("status") == states.CHECK_FAIL}
        for key, check_id, points in (("traffic_capacity", "capacity", "stages"), ("load_test", "load", "points")):
            if any(row.get("status") == states.CHECK_FAIL for row in (target.get(key) or {}).get(points, [])):
                regressed.add(check_id)
        affected = [check for check in target_checks if check.id in regressed]
        # Legacy comparison records may not identify a check; annotate a real check rather than invent one.
        for check in affected or target_checks[:1]:
            notes[check.target, check.id] = f"Baseline comparison: {comparison.summary}"
    return [(check, notes.get((check.target, check.id), "")) for check in checks]


def _check_lines(report: RunReport, targets: list[str]) -> list[CheckLine]:
    rows = [CheckLine(check.target, check.id, check_name(check), check.status, " ".join(check.summary.split()), position,
                      " ".join(note.split()))
            for position, (check, note) in enumerate(checks_with_baseline_notes(report))]
    return [row for target in targets for row in sorted(
        (row for row in rows if row.target == target), key=lambda row: ATTENTION_ORDER.get(row.status, 3))]


def _performance(report: RunReport) -> list[PerformanceBlock]:
    blocks = []
    for entry in default_window_summaries(report):
        blocks.append(PerformanceBlock(entry.target, entry.window, entry.workload_label, entry.rows, entry.unavailable))
    return blocks


def _telemetry(report: RunReport, targets: list[str]) -> dict[str, list[str]]:
    found = {}
    for target in targets:
        snapshots = report.observations.get("targets", {}).get(target, {}).get("serving_telemetry", {}).get("snapshots", [])
        if statuses := list(dict.fromkeys(snapshot.get("status", "unknown") for snapshot in snapshots)):
            found[target] = statuses
    return found


def _sections(report: RunReport) -> list[ExtraSection]:
    sections = []
    for check in report.checks:
        if check.id == "gateway_policy" and (policy := check.metrics.get("gateway_policy")):
            sections.append(ExtraSection("gateway_policy", check.target, policy))
        if check.id == "gateway_attribution" and check.metrics.get("state") != states.GATEWAY_ATTRIBUTION_NOT_SELECTED:
            sections.append(ExtraSection("gateway_attribution", check.target, check.metrics))
        if check.id == "gateway_access" and (policy := check.metrics.get("gateway_access")):
            sections.append(ExtraSection("gateway_access", check.target, policy))
        if check.id == "multi_user" and (users := check.metrics.get("multi_user")):
            sections.append(ExtraSection("multi_user", check.target, users))
    if report.baseline:
        sections.append(ExtraSection("baseline", "", {"summary": comparison_summary(report),
                                                      "targets": report.baseline.get("targets", [])}))
    return sections


HTML_MARKER_BYTES = 64 * 1024


def default_html_path(source: Path) -> Path:
    """Where ``giraffe report SOURCE --html`` writes without --output: ``report.html`` for a run directory or its
    ``report.json``; the full file name plus ``.report.html`` beside any other report file (``a.json`` ->
    ``a.json.report.html``), so no two inputs share a default, none defaults to itself and ``report.html`` stays
    reserved for the run directory."""
    if source.is_dir():
        return source / "report.html"
    return source.parent / ("report.html" if source.name == "report.json" else f"{source.name}.report.html")


def html_run_id(path: Path) -> str | None:
    """The run id a Giraffe HTML report was rendered from; ``None`` when ``path`` is not one."""
    try:
        with path.open("rb") as handle:
            head = handle.read(HTML_MARKER_BYTES).decode("utf-8", "replace")
    except OSError:
        return None
    if not re.match(r"\ufeff?\s*<!doctype html", head, re.IGNORECASE):
        return None  # JSON or any other file quoting Giraffe's markers is never Giraffe HTML
    match = re.search(r'<meta name="' + HTML_RUN_ID_META + r'" content="([^"]*)">', head)
    # HTML from the renderer before the marker existed is recognised by its title.
    match = match or re.search(r"<title>Giraffe — ([^<]*)</title>", head)
    return html.unescape(match.group(1)) if match else None


def html_write_refusal(destination: Path, source: Path, run_id: str, *, default: bool) -> str | None:
    """Why writing HTML to ``destination`` must be refused, before anything is rendered; ``None`` when it is safe."""
    inputs = [source / "report.json", source] if source.is_dir() else [source]
    if any(destination.resolve() == item.resolve() or
           (destination.exists() and item.exists() and os.path.samefile(destination, item)) for item in inputs):
        return f"{destination} is the report being read; pass a different --output."
    own_json = source / "report.json" if source.is_dir() else source
    canonical = own_json.name == "report.json" and destination.resolve() == (own_json.parent / "report.html").resolve()
    if destination.exists():
        found = html_run_id(destination) if destination.is_file() else None
        if found is None:
            return f"{destination} exists and is not a Giraffe HTML report; pass a different --output."
        # The run's own companion may replace Giraffe HTML of any run; other defaults only their own run's.
        if default and not canonical and found != run_id:
            return f"{destination} is the HTML report of run {found}; pass a different --output."
    return None


def output_collision(outputs: dict[str, Path], inputs: list[Path]) -> str | None:
    """Why these output paths cannot all be written: one is an input report, or two are the same file."""
    def same(a: Path, b: Path) -> bool:
        return a.resolve() == b.resolve() or (a.exists() and b.exists() and os.path.samefile(a, b))

    items = [(label, path) for label, path in outputs.items() if path is not None]
    for label, path in items:
        if any(same(path, item) for item in inputs if item is not None):
            return f"{label} {path} is the report being read; pass a different {'--output' if label == 'HTML' else 'path'}."
    for index, (label, path) in enumerate(items):
        for other, other_path in items[index + 1:]:
            if same(path, other_path):
                return f"{label} and {other} are the same file ({path}); pass different paths."
    return None


def companion_html(json_path: Path, run_id: str) -> Path | None:
    """The run directory's ``report.html`` only when it was rendered from this run and is not older than its JSON."""
    path = json_path.parent / "report.html"
    try:
        if not path.is_file() or path.stat().st_mtime < json_path.stat().st_mtime:
            return None
    except OSError:
        return None
    return path if html_run_id(path) == run_id else None


def build_run_summary(report: RunReport, *, json_path: Path | None = None, html_path: Path | None = None,
                      directory: Path | None = None) -> RunSummary:
    targets = target_names(report)
    target = next((item for item in _config(report).get("targets") or [] if isinstance(item, dict)), {})
    unselected = {check.id: check_name(check) for check in report.checks if unselected_check(check, report)}
    selected = _config(report).get("checks")
    if isinstance(selected, list):
        selected = [check for check in selected if isinstance(check, str)]
    else:
        selected = list(dict.fromkeys(check.id for check in report.checks if check.id not in unselected))
    return RunSummary(
        status=report.overall, headline=run_headline(report), targets=targets, model=target.get("model") or None,
        endpoint=redact_url(target["url"]) if target.get("url") else None, duration_seconds=_duration_seconds(report),
        request_lines=request_count_lines(report), abort_reason=report.abort_reason,
        note=" ".join(_summary_text(report).split()), checks=_check_lines(report, targets),
        optional=[OptionalItem(target_name, name, reason) for target_name in targets
                  for name, reason in _optional_measurements(report, target_name)],
        performance=_performance(report), sections=_sections(report), telemetry=_telemetry(report, targets),
        unselected=list(unselected.items()), selected_ids=selected, json_path=json_path, html_path=html_path,
        directory=directory)
