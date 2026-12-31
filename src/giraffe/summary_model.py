"""What a finished run says, as data, independent of how it is shown.

``RunSummary`` is built once from a report and rendered by the terminal printer and by the CI Markdown and
JUnit exports, so they cannot disagree. It holds facts and the one-line finding; the words around them live in
``summary_text``. ``run_headline`` mirrors ``mainFinding`` in ``static/app.js``; tests keep the two in step.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import reason_codes as rc, states
from .conditions import condition_labels
from .deployment import placement_visible, redact_url
from .check_verdicts import caveat_text
from .models import CHECK_NAMES, PREFILL_SOURCES, CheckResult, RequestRecord, ResponseWarning, RunReport, known_request_counts
from .performance import UnavailableKpis, default_window_summaries
from .prefill import (CACHE_HIT, COLD, CONDITION_LABELS, DEFINITION_ID, PLANNED_CACHE, PLANNED_LABELS,
                      PREFILL_SCOPE, THRESHOLDS, saved_settings,
                      server_wide_row, summary_text as prefill_summary_text, validated_condition_summary)
from .reporting import comparison_summary, ollama_version, request_count_breakdown, request_count_summary
from .server_errors import server_error_lines
from .speculation import observe_speculation

ATTENTION_ORDER = {status: rank for rank, status in enumerate((
    states.CHECK_FAIL, states.CHECK_BLOCKED, states.CHECK_INCONCLUSIVE, states.CHECK_SKIPPED, states.CHECK_PASS))}
OPTIONAL_SCENARIOS = frozenset({states.PREPARATION_RUNTIME_METRICS_DISCOVERY, states.SETUP_PROBE_PERFORMANCE_EVIDENCE})


_PREFILL_MISSING = "Saved prompt processing evidence is missing or incomplete. Rerun the check."
_PREFILL_INCONSISTENT = "Saved prompt processing evidence is inconsistent. Rerun the check."


def _prefill_measurement(candidate: Any, condition: str, length: int, planned: int, known_definition: bool,
                         records: list[RequestRecord]) -> dict:
    row = candidate if isinstance(candidate, dict) else {}

    validated = validated_condition_summary(
        row, records, condition=condition, length=length, planned=planned,
        window_exceeded=row.get("excluded") == {"window_exceeded": planned},
    )
    expected = validated.expected if validated else {}
    count = row.get("n")
    rate_fields_match = validated is not None and validated.rate_matches
    first_fields_match = validated is not None and validated.first_output_matches
    measured = row.get("state") == states.PREFILL_MEASURED
    reason = None
    if measured:
        if not known_definition:
            reason = "The saved prefill measurement definition is missing or incompatible. Rerun the check."
        elif row.get("source") not in tuple(PREFILL_SOURCES) or row.get("scope") != PREFILL_SCOPE:
            reason = "The saved prefill measurement source is missing or incompatible. Rerun the check."
        elif not rate_fields_match:
            reason = _PREFILL_INCONSISTENT
    elif row.get("state") != states.PREFILL_UNAVAILABLE:
        reason = _PREFILL_MISSING

    rate_available = measured and reason is None
    first_n = expected["first_output_n"] if first_fields_match else 0
    verified_n = expected["first_output_verified_n"] if first_fields_match else 0
    label = CONDITION_LABELS[condition] if rate_available or (not measured and verified_n) else PLANNED_LABELS[condition]
    if first_n and not verified_n and not rate_available:
        label += " · cache unverified"
    result = dict(
        planned=planned,
        label=label,
        reason=reason or (row.get("reason") if isinstance(row.get("reason"), str) else None),
        state=states.PREFILL_MEASURED if rate_available else states.PREFILL_UNAVAILABLE,
        notes=expected["notes"] if rate_available else [],
        first_output_text="",
    )
    if type(count) is int and count == expected.get("n"):
        result["n"] = count
    if first_fields_match:
        result.update(
            first_output_n=first_n,
            first_output_median_ms=expected["first_output_median_ms"],
            first_output_text=expected["first_output_text"] if first_n else "",
        )
    if rate_available:
        for key in ("source", "scope", "median_tokens_per_second", "input_tokens_median",
                    "processed_tokens_median", "cached_tokens_median", "prompt_ms_median"):
            result[key] = expected[key]
    return result


def _prefill_server_wide(saved: Any, reading: Any, cold: Any, length: int, planned: int, known_definition: bool,
                         records: list[RequestRecord]) -> dict:
    """Recompute the server-wide row from the saved counters so an altered or outdated row cannot show a rate."""
    row = saved if isinstance(saved, dict) else {}
    if row.get("state") == states.PREFILL_UNAVAILABLE and isinstance(row.get("reason"), str) and row["reason"]:
        return server_wide_row({"reason": row["reason"]}, records, planned)
    expected = server_wide_row(reading if isinstance(reading, dict) else {}, records, planned)
    # The unique prompts' own row lists the requests this rate must cover.
    same_requests = validated_condition_summary(cold, records, condition=COLD, length=length, planned=planned) is not None
    return expected if known_definition and same_requests and row == expected else server_wide_row(
        {"reason": _PREFILL_INCONSISTENT}, records, planned)


def prefill_for_display(report: RunReport) -> dict[str, tuple[dict, str]]:
    """Project each saved Prefill check once, covering every configured length."""
    checks = [check for check in report.checks if check.id == "prefill"
              and ("prefill" in check.metrics or check.status not in {states.CHECK_SKIPPED, states.CHECK_BLOCKED})]
    if not checks:
        return {}
    settings = saved_settings(_config(report))

    records_by_condition: dict[tuple[str, int, str], list[RequestRecord]] = defaultdict(list)
    if settings is not None:
        for record in report.requests:
            length = record.workload.get("prefill_length")
            condition = record.workload.get("planned_cache")
            if ("prefill" in record.check_ids and type(length) is int and isinstance(condition, str)):
                records_by_condition[record.target, length, condition].append(record)

    projections = {}
    for check in checks:
        preserved_summary = check.summary if check.status in {states.CHECK_SKIPPED, states.CHECK_BLOCKED} else None
        if settings is None:
            projections[check.target] = {"lengths": [], "notice": _PREFILL_MISSING}, preserved_summary or _PREFILL_MISSING
            continue
        prefill = check.metrics.get("prefill")
        prefill = prefill if isinstance(prefill, dict) else {}
        known_definition = prefill.get("definition") == {"id": DEFINITION_ID, "thresholds": THRESHOLDS}
        entries: dict[int, list] = defaultdict(list)
        if isinstance(raw_entries := prefill.get("lengths"), list):
            for entry in raw_entries:
                if isinstance(entry, dict) and type(length := entry.get("requested_input_tokens")) is int:
                    entries[length].append(entry)
        version = ollama_version(report, check.target)
        counters = (report.observations.get("targets", {}).get(check.target) or {}).get("prefill_server_wide")
        counters = counters if isinstance(counters, dict) else {}
        lengths = []
        for length in settings.input_tokens:
            candidates = entries[length]
            conditions = candidates[0].get("conditions") if len(candidates) == 1 else None
            conditions = conditions if isinstance(conditions, dict) else {}
            measurements = {
                condition: _prefill_measurement(conditions.get(condition), condition, length, planned,
                    known_definition, records_by_condition[check.target, length, PLANNED_CACHE[condition]])
                for condition, planned in ((COLD, settings.cold_repeats), (CACHE_HIT, 1))
            }
            for row in measurements.values():
                if version and row["state"] == states.PREFILL_MEASURED and row["source"] == "ollama.timings":
                    row["engine_version"] = version
            entry = {"requested_input_tokens": length, "conditions": measurements}
            if len(candidates) == 1 and "server_wide" in candidates[0]:
                entry["server_wide"] = _prefill_server_wide(
                    candidates[0]["server_wide"], counters.get(str(length)), conditions.get(COLD), length,
                    settings.cold_repeats, known_definition,
                    records_by_condition[check.target, length, PLANNED_CACHE[COLD]])
            lengths.append(entry)
        summary = prefill_summary_text(lengths)
        if isinstance(note := prefill.get("note"), str) and note:
            summary += f" · {note}"
        projections[check.target] = {"lengths": lengths}, preserved_summary or summary
    return projections


def detail_lines(text: str | None) -> list[tuple[bool, str]]:
    """A check's detail layer as ``(is_list_item, text)`` lines: one fact per line, ``- `` marks a list item.

    Every surface (terminal --verbose, CI Markdown, UI Details, exported HTML) renders this structure."""
    rows = []
    for line in (text or "").splitlines():
        line = " ".join(line.split())
        if line:
            item = line.startswith("- ")
            rows.append((item, line[2:] if item else line))
    return rows


@dataclass(frozen=True)
class CheckLine:
    target: str
    id: str
    name: str
    status: str
    finding: str
    position: int  # order in the report, for exports that keep it
    baseline_note: str = ""  # a baseline regression touching this check; never changes its status
    caveat: str = ""  # a labelled limitation shown under the finding, never inside it
    detail: str = ""  # evidence behind a short finding; terminal --verbose and the HTML Details only
    overlap: str = ""  # how many scored answers overlapped, against the request limit; never changes the status


@dataclass(frozen=True)
class TaskResult:
    target: str
    task_id: str
    status: str
    cause: str = ""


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
    kind: str
    target: str
    data: Any


@dataclass(frozen=True)
class RunSummary:
    status: str
    headline: str
    headline_detail: str  # the line under the headline, as the run page shows it
    headline_more: list[str]  # what the run page keeps behind Details under it; terminal --verbose
    targets: list[str]
    model: str | None  # of a single target
    endpoint: str | None  # redacted
    duration_seconds: float | None
    request_line: str  # the primary count
    request_breakdown: list[str]  # the other counts, each explained
    abort_reason: str | None
    note: str
    checks: list[CheckLine] = field(default_factory=list)  # attention first within each target
    task_results: tuple[TaskResult, ...] = ()
    optional: list[OptionalItem] = field(default_factory=list)
    performance: list[PerformanceBlock] = field(default_factory=list)
    sections: list[ExtraSection] = field(default_factory=list)
    load_workloads: dict[str, list[dict]] = field(default_factory=dict)  # target -> Load test workload summaries
    telemetry: dict[str, list[str]] = field(default_factory=dict)  # target -> snapshot statuses
    speculation: dict[str, str] = field(default_factory=dict)  # target -> requested against observed, when requested
    placement: dict[str, dict] = field(default_factory=dict)  # target -> model_placement record, when shown
    # target -> server_errors.server_error_lines group; terminal only, never CI output (not check text).
    server_errors: dict[str, dict] = field(default_factory=dict)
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
    return CHECK_NAMES.get(check.id) or check.title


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


ISSUE_ORDER = (states.CHECK_FAIL, states.CHECK_BLOCKED, states.CHECK_INCONCLUSIVE)
# Reason codes of an inconclusive check that a run stop cut short (the runner's interrupted checks).
STOPPED_REASON_CODES = frozenset({"unfinished", "cancelled", "run_stopped", "budget_limited", "time_limited"})
NOT_FINISHED = "not finished"
# Why the run stopped, in a few words for "Not finished (…)" (``stopLabels`` in run-view.mjs).
STOP_LABELS = {states.STOP_KIND_USER: "stopped by you", states.STOP_KIND_SHUTDOWN: "shut down",
               states.STOP_KIND_CANCELLED: "run cancelled",
               states.STOP_KIND_DURATION: "time limit reached", states.STOP_KIND_REQUEST_BUDGET: "request limit reached",
               states.STOP_KIND_ERROR_THRESHOLD: "error limit reached", states.STOP_KIND_RATE_LIMIT: "rate limit reached",
               states.STOP_KIND_ENDPOINTS_UNRESPONSIVE: "endpoint stopped responding",
               states.STOP_KIND_MEMORY: "memory limit reached"}


def stop_label(report: RunReport) -> str:
    """The stop in a few words; the full reason stays in the details."""
    cause = report.observations.get("stop_cause")
    kind = cause.get("kind") if isinstance(cause, dict) else None
    if not isinstance(kind, str) or not kind:
        kind = states.STOP_REASON_KIND.get(report.abort_reason or "")
    return STOP_LABELS.get(kind, "run stopped")


def unfinished_by_stop(check: CheckResult, report: RunReport) -> bool:
    """Inconclusive only because the run stopped before it finished (``unfinishedByStop`` in run-view.mjs)."""
    code = check.metrics.get("reason_code")
    return (bool(report.abort_reason) and check.status == states.CHECK_INCONCLUSIVE
            and isinstance(code, str) and code in STOPPED_REASON_CODES)


def _attention(report: RunReport) -> list[tuple[str, CheckResult]]:
    """(group, check) for every check that keeps the run from passing, failed first; a check the stop left
    unfinished is grouped apart from one that ran and could not conclude (``attention`` in run-view.mjs)."""
    rows = []
    for check in report.checks:
        if check.id == states.CHECK_ID_BASELINE:
            continue
        if check.status == states.CHECK_FAIL:
            rows.append((states.CHECK_FAIL, check))
        elif check.required is not False and check.status in ISSUE_ORDER:
            rows.append((NOT_FINISHED if unfinished_by_stop(check, report) else check.status, check))
    order = (*ISSUE_ORDER, NOT_FINISHED)
    return sorted(rows, key=lambda row: order.index(row[0]))


def run_issues(report: RunReport) -> list[CheckResult]:
    """Checks that ran and need attention, failed first; checks the stop left unfinished are not among them."""
    return [check for group, check in _attention(report) if group != NOT_FINISHED]


def _issue_counts(rows: list[tuple[str, CheckResult]]) -> str:
    """"3 checks failed, 1 inconclusive, 1 not finished": every group that needs attention, worst first."""
    parts = []
    for group in (*ISSUE_ORDER, NOT_FINISHED):
        count = sum(row[0] == group for row in rows)
        if count:
            word = "failed" if group == states.CHECK_FAIL else group
            parts.append(f"{count} {'check' if count == 1 else 'checks'} {word}" if not parts else f"{count} {word}")
    return ", ".join(parts)


def _correct_count(check: CheckResult) -> str:
    scored, correct = check.metrics.get("scored"), check.metrics.get("correct")
    if type(scored) in (int, float) and type(correct) in (int, float) and 0 <= correct < scored < math.inf:
        return f"{_count(correct)} of {_count(scored)} correct"
    return ""


def _multi_target(report: RunReport) -> bool:
    return len(target_names(report)) > 1


def _named(check: CheckResult, report: RunReport) -> str:
    return (f"{check.target} · " if _multi_target(report) else "") + check_name(check)


def _counted(report: RunReport) -> list[tuple[str, CheckResult]] | None:
    """The rows a counted headline counts, or None when the headline names one check or says something else."""
    rows = _attention(report)
    if not any(row[0] != NOT_FINISHED for row in rows):
        return None
    if report.abort_reason and not any(row[0] == states.CHECK_FAIL for row in rows):
        return None  # a stopped run without failures leads with the stop; the line under names what is left
    return rows if len(rows) > 1 else None


def run_headline(report: RunReport) -> str:
    """The one-line finding the run-detail page leads with (``mainFinding`` in run-view.mjs).

    It speaks for the whole run: one check needing attention is named, several are counted and
    ``headline_detail`` names them. Checks the run's stop left unfinished are counted apart."""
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
    if (rows := _counted(report)) is not None:
        return _issue_counts(rows)
    issues = run_issues(report)
    if issues and (issues[0].status == states.CHECK_FAIL or not report.abort_reason):
        only = issues[0]
        if only.status == states.CHECK_FAIL:
            correct = _correct_count(only)
            return f"{_named(only, report)}: {correct}" if correct else f"{_named(only, report)} failed"
        return f"{_named(only, report)} is {only.status}"
    if report.abort_reason:
        return "Run stopped with partial results"
    baseline = (report.baseline or {}).get("status")
    if baseline == states.CHECK_FAIL:
        return "A material regression was detected"
    if any(check.required is not False and check.status == states.CHECK_SKIPPED and not unselected_check(check, report)
           for check in checks):
        return "Some selected checks did not run"
    if all(check.status == states.CHECK_SKIPPED for check in checks):
        return "No checks ran"
    acceptance = ((report.baseline or {}).get("acceptance") or {}).get("current") or report.overall
    if acceptance == states.CHECK_PASS:
        return "Selected acceptance checks passed"
    return "Review the recorded acceptance results"


def headline_detail(report: RunReport) -> str:
    """Names the checks a counted or stopped-run headline is about (``headlineDetail`` in run-view.mjs); else empty.

    The terminal, CI summary, run page and export all put this line directly under the headline."""
    if user_stopped(report) or report.abort_reason == states.STOP_RUN_CANCELLED:
        return ""
    if re.search(r"could not connect|no checks could run", _summary_text(report), re.I):
        return ""
    rows = _counted(report)
    if rows is None:
        failed = any(check.status == states.CHECK_FAIL for check in run_issues(report))
        rows = _attention(report) if report.abort_reason and not failed else []
    groups = []
    for group in (*ISSUE_ORDER, NOT_FINISHED):
        names = [_named(check, report) + (f" ({correct})" if (correct := _correct_count(check)) else "")
                 for row_group, check in rows if row_group == group]
        if names:
            label = ("Failed" if group == states.CHECK_FAIL else
                     f"Not finished ({stop_label(report)})" if group == NOT_FINISHED else group.capitalize())
            groups.append(f"{label}: {', '.join(names)}")
    return " · ".join(groups)


def result_guidance(report: RunReport) -> str:
    """The next step after a clean pass (``resultGuidance`` in run-view.mjs)."""
    checks = [check for check in report.checks if check.id != states.CHECK_ID_BASELINE]
    if (not report.baseline and report.overall == states.CHECK_PASS and any(c.status == states.CHECK_PASS for c in checks)
            and all(c.status == states.CHECK_PASS or unselected_check(c, report) for c in checks)):
        return ("The recorded checks met their configured limits. Save a baseline to compare your next change. "
                "This result applies to the endpoint and traffic tested here.")
    return ""


def under_headline(report: RunReport) -> tuple[str, list[str]]:
    """The line under the headline and what stays behind Details (``renderGuidance`` in run-view.mjs).

    The terminal and CI summary print the line under the headline and keep the details for --verbose."""
    abort = report.abort_reason or ""
    if user_stopped(report):
        counts = known_request_counts(report.observations.get("request_counts"))
        return ((f"{counts['budget_counted']:,} requests counted. " if counts else "") + "Partial results below."), []
    named, summary = headline_detail(report), _summary_text(report)
    issues = run_issues(report)
    raw = named or summary or abort or (issues[0].summary if issues else "") or result_guidance(report)
    line, rest = (named, "") if named else short_reason(raw)
    if line == run_headline(report):
        line = ""  # the headline already says it (a connection failure)
    saved = summary if named else ""
    cancelled = abort == states.STOP_RUN_CANCELLED  # the bare "Stopped" headline: the line under it says why
    if cancelled and line.rstrip(".").lower() == abort:
        line = ""  # only the reason itself (capitalized as a fallback); say it once below
    if cancelled and abort not in line.lower():
        line = f"Stopped: {abort}." + (f" {line}" if line else "")
    details = [rest, saved, f"Run stopped: {abort}" if abort and not cancelled and abort not in raw and abort not in saved
               else ""]
    stops = report.observations.get("target_abort_reasons") or {}
    details += [f"Target stopped: {target} — {item}" for target, item in stops.items()
                if isinstance(item, str) and item and item != abort]
    return line, [part for part in details if part]


def target_names(report: RunReport) -> list[str]:
    configured = [target.get("name") for target in _config(report).get("targets") or [] if isinstance(target, dict)]
    return [name for name in configured if name] or list(dict.fromkeys(check.target for check in report.checks))


def user_task_results(entries: list[list[str]]) -> tuple[TaskResult, ...]:
    """Validate supplied outcomes before opening or recovering a run."""
    results = {}
    for index, (target, task_id, outcome) in enumerate(entries, 1):
        entry = f"--task-result #{index}"
        if not 1 <= len(task_id) <= 256 or not task_id.isprintable() or task_id != task_id.strip():
            raise ValueError(f"{entry} TASK_ID must contain 1–256 printable characters "
                             "without leading or trailing spaces.")
        if (target, task_id) in results:
            raise ValueError(f"{entry} repeats a TASK_ID for the same target.")
        if outcome in (states.CHECK_PASS, states.CHECK_FAIL):
            result = TaskResult(target, task_id, outcome)
        elif outcome in ("error", "timeout"):
            result = TaskResult(target, task_id, states.CHECK_INCONCLUSIVE, outcome)
        else:
            raise ValueError(f"{entry} OUTCOME must be pass, fail, error or timeout.")
        results[target, task_id] = result
    return tuple(results.values())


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
            for check_id in selected:
                if (target["name"], check_id) not in present:
                    checks.append(CheckResult(id=check_id, target=target["name"],
                        title=CHECK_NAMES.get(check_id, check_id), status=states.CHECK_BLOCKED,
                        summary=report.abort_reason or "Run blocked before this check could execute.",
                        reasons=[rc.reason("run_blocked_before_check")]))
                    rc.check_reasons(checks[-1], labelled=True)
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
        if any(row.get("status") == states.CHECK_FAIL for row in (target.get("load_test") or {}).get("points", [])):
            regressed.add("load")
        affected = [check for check in target_checks if check.id in regressed]
        # Legacy comparison records may not identify a check; annotate a real check rather than invent one.
        for check in affected or target_checks[:1]:
            notes[check.target, check.id] = f"Baseline comparison: {comparison.summary}"
    return [(check, notes.get((check.target, check.id), "")) for check in checks]


def _check_lines(report: RunReport, targets: list[str], prefill: dict[str, tuple[dict, str]]) -> list[CheckLine]:
    rows = []
    for position, (check, note) in enumerate(checks_with_baseline_notes(report)):
        summary = check.summary
        if check.id == "prefill" and check.target in prefill:
            _, summary = prefill[check.target]
        rows.append(CheckLine(check.target, check.id, check_name(check), check.status, " ".join(summary.split()),
                              position, " ".join(note.split()), caveat_text(check.caveat),
                              "\n".join(("- " if item else "") + line for item, line in detail_lines(check.detail)),
                              (check.metrics.get("reply_overlap") or {}).get("text", "")))
    return [row for target in targets for row in sorted(
        (row for row in rows if row.target == target), key=lambda row: ATTENTION_ORDER.get(row.status, 3))]


def _performance(report: RunReport) -> list[PerformanceBlock]:
    blocks = []
    for entry in default_window_summaries(report):
        # Pooling the adaptive levels hides the throughput/latency tradeoff.
        # The point-by-point section below also works in mixed-check runs.
        if entry.window == "full:knee":
            continue
        blocks.append(PerformanceBlock(entry.target, entry.window, entry.workload_label, entry.rows, entry.unavailable))
    return blocks


def _telemetry(report: RunReport, targets: list[str]) -> dict[str, list[str]]:
    found = {}
    for target in targets:
        snapshots = report.observations.get("targets", {}).get(target, {}).get("serving_telemetry", {}).get("snapshots", [])
        if statuses := list(dict.fromkeys(snapshot.get("status", "unknown") for snapshot in snapshots)):
            found[target] = statuses
    return found


def _speculation(report: RunReport, targets: list[str]) -> dict[str, str]:
    rows = {target: observe_speculation(report.observations.get("targets", {}).get(target, {})) for target in targets}
    return {target: row["summary"] for target, row in rows.items() if row["summary"]}


def _placement(report: RunReport, targets: list[str]) -> dict[str, dict]:
    found = {}
    for target in targets:
        record = (report.observations.get("targets", {}).get(target, {}).get("deployment") or {}).get("model_placement")
        if placement_visible(record):
            found[target] = record
    return found


def response_warning_summary(report: RunReport) -> dict[str, int | list[ResponseWarning]] | None:
    """Count saved requests with warnings and collect the warning codes they carry."""
    count = 0
    observed: set[ResponseWarning] = set()
    for record in report.requests:
        if record.response_warnings:
            count += 1
            observed.update(record.response_warnings)
    return {"count": count, "observed": sorted(observed)} if count else None


def _sections(report: RunReport, prefill: dict[str, tuple[dict, str]]) -> list[ExtraSection]:
    sections = []
    if warnings := response_warning_summary(report):
        sections.append(ExtraSection("response_warnings", "", warnings))
    for check in report.checks:
        if check.id == "gateway_policy" and (policy := check.metrics.get("gateway_policy")):
            sections.append(ExtraSection("gateway_policy", check.target, policy))
        if check.id == "gateway_attribution" and check.metrics.get("state") != states.GATEWAY_ATTRIBUTION_NOT_SELECTED:
            sections.append(ExtraSection("gateway_attribution", check.target, check.metrics))
        if check.id == "gateway_access" and (policy := check.metrics.get("gateway_access")):
            sections.append(ExtraSection("gateway_access", check.target, policy))
        if check.id == "multi_user" and (users := check.metrics.get("multi_user")):
            sections.append(ExtraSection("multi_user", check.target, users))
        if check.id == "knee" and "points" in check.metrics:
            data = check.metrics if check.status == states.CHECK_PASS else {**check.metrics, "knee": None}
            sections.append(ExtraSection("knee", check.target, data))
        if check.id == "tools" and (attempts := check.metrics.get("attempts")):
            sections.append(ExtraSection("tool_attempts", check.target, attempts))
        if check.id == "prefill" and check.target in prefill:
            projected, _ = prefill[check.target]
            sections.append(ExtraSection("prefill", check.target, projected))
    if report.baseline:
        sections.append(ExtraSection("baseline", "", {"summary": comparison_summary(report),
                                                      "targets": report.baseline.get("targets", [])}))
    return sections


def _load_workloads(report: RunReport) -> dict[str, list[dict]]:
    """The workload summaries recorded in each target's Load test metrics, each with its own tested levels."""
    return {check.target: [{**workload, "points": [point for point in check.metrics["points"]
                                                   if point["type"] == workload["id"]]}
                           for workload in check.metrics["workloads"]]
            for check in report.checks if check.id == "load" and check.metrics.get("workloads")}


def build_run_summary(report: RunReport, *, json_path: Path | None = None, html_path: Path | None = None,
                      directory: Path | None = None, task_results: tuple[TaskResult, ...] = ()) -> RunSummary:
    targets = target_names(report)
    target = next((item for item in _config(report).get("targets") or [] if isinstance(item, dict)), {})
    unselected = {check.id: check_name(check) for check in report.checks if unselected_check(check, report)}
    selected = _config(report).get("checks")
    if not isinstance(selected, list):
        selected = list(dict.fromkeys(check.id for check in report.checks if check.id not in unselected))
    prefill = prefill_for_display(report)
    return RunSummary(
        status=report.overall, headline=run_headline(report), headline_detail=under_headline(report)[0], headline_more=under_headline(report)[1], targets=targets, model=target.get("model") or None,
        endpoint=redact_url(target["url"]) if target.get("url") else None, duration_seconds=_duration_seconds(report),
        request_line=request_count_summary(report), request_breakdown=request_count_breakdown(report), abort_reason=report.abort_reason,
        note=" ".join(_summary_text(report).split()), checks=_check_lines(report, targets, prefill),
        optional=[OptionalItem(target_name, name, reason) for target_name in targets
                  for name, reason in _optional_measurements(report, target_name)],
        performance=_performance(report), sections=_sections(report, prefill), load_workloads=_load_workloads(report), telemetry=_telemetry(report, targets),
        speculation=_speculation(report, targets),
        placement=_placement(report, targets), server_errors=server_error_lines(report),
        unselected=list(unselected.items()), selected_ids=selected, json_path=json_path, html_path=html_path,
        directory=directory, task_results=task_results)
