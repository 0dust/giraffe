"""Words for a run: every title, sentence and line of text the terminal and CI summaries share.

``summary_model`` holds the facts; this module turns them into text, so the renderers differ only in layout.
Section lines carry a depth (0 is the section's own level) and each renderer indents them its own way.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from . import states
from .conditions import condition_display_name, condition_for
from .display_format import elapsed, memory_size, number, plain_number, quantity
from .handoff import shell_word
from .launch_settings import comparison_warnings, setting_change_text
from .models import CHECK_NAMES, PREFILL_SOURCES, load_shape_label
from .reporting import _CACHE_SPLIT_METRICS, PREFILL_RATE_EXCLUSION_LABELS, comparison_target_for_display
from .traffic import load_rate_text

if TYPE_CHECKING:  # annotations only
    from .summary_model import ExtraSection, PerformanceBlock, RunSummary, TaskResult

SectionLine = tuple[int, str]
LoadLine = tuple[int, str, Sequence[str]]  # depth, text and the parts of it that must not break when wrapped
OPTIONAL_NOTE = "Unsupported measurements stay unknown; this does not establish a workload failure."
TELEMETRY_QUALIFIER = "Freshness and other traffic are qualified in report.json."
TELEMETRY_SENTENCES = {
    states.TELEMETRY_AVAILABLE: "Metrics endpoint read.",
    states.TELEMETRY_STALE_SAMPLES: "Metrics endpoint returned only stale samples.",
    states.TELEMETRY_ABSENT_FAMILIES: "Metrics endpoint read, but the expected metric families were absent.",
    states.TELEMETRY_UNSUPPORTED_FORMAT: "Metrics format or runtime profile not recognized.",
    states.TELEMETRY_EMPTY_RESPONSE: "Metrics endpoint returned no usable statistics.",
    states.TELEMETRY_CONNECTION_FAILURE: "Metrics endpoint could not be reached.",
    states.TELEMETRY_RUN_STOPPED: "Metrics collection stopped with the run.",
    states.TELEMETRY_AUTHENTICATION_DENIED: "Metrics endpoint denied access.",
    states.TELEMETRY_ENDPOINT_ABSENT: "No metrics endpoint found at the server.",
    states.TELEMETRY_RESPONSE_LIMIT: "Metrics response was too large to read.",
}


def titled(*parts: str) -> str:
    return " · ".join(part for part in parts if part)


def identity(summary: RunSummary) -> str:
    """Model and endpoint (or the target count), then how long the run took."""
    where = [f"{len(summary.targets)} targets"] if summary.multi else [*filter(None, [summary.model, summary.endpoint])]
    return titled(*where, elapsed(summary.duration_seconds) if summary.duration_seconds is not None else "")


def checks_title(summary: RunSummary, target: str) -> str:
    attention = sum(check.status != states.CHECK_PASS for check in summary.checks if check.target == target)
    return titled("Checks", target if summary.multi else "", f"{attention} need attention" if attention else "")


def optional_title(summary: RunSummary, target: str) -> str:
    return titled("Optional measurements unavailable", target if summary.multi else "")


def telemetry_title(summary: RunSummary, target: str) -> str:
    return titled("Serving telemetry", target if summary.multi else "")


def placement_title(summary: RunSummary, target: str) -> str:
    return titled("Model placement", target if summary.multi else "")


def load_workloads_title(summary: RunSummary, target: str) -> str:
    return titled("Load test workloads", target if summary.multi else "")


def key_result_items(line: dict) -> list[str]:
    """Each ``name value`` part of a ``load_test`` key result."""
    return [" ".join(filter(None, (item["name"], item["value_text"]))) for item in line["items"]]


def key_result_text(line: dict) -> str:
    """``Label: name value · name value``, the words of ``load_test`` key results (the UI emphasises each value)."""
    return f"{line['label']}: " + " · ".join(key_result_items(line))


def _load_level_label(point: dict) -> str:
    if point["level"]:
        return f"{point['level']} concurrent"
    pattern = _load_pattern_label(point["pattern"], point["bursts"])
    return f"{load_rate_text(point['rate'])} req/s · {pattern}" if point["rate"] else pattern


def _valid_count(measured: dict) -> str:
    valid, dispatched = measured["valid"], measured["dispatched"]
    return f"{number(valid)} valid" if valid == dispatched else f"{number(valid)} of {number(dispatched)} valid"


def _load_figures(group: dict) -> list[str]:
    """The saved figures of one result group, in the order the ``Rows:`` legend names them."""
    if not group["dispatched"]:
        return ["no requests sent"]
    if not group["completed"]:
        return ["no completed responses", _valid_count(group)]
    times = [group["first_answer_p95_ms"], group["completion_p95_ms"]]
    requests, tokens = group["completed_requests_per_second"], group["aggregate_output_tokens_per_second"]
    return [
        "response time unknown (no valid responses)" if times == [None, None]
        else " / ".join("unknown" if value is None else number(value) for value in times) + " ms",
        "req/s unknown" if requests is None else f"{_rate(requests)} req/s",
        "tok/s unknown (answer token counts incomplete)" if tokens is None else f"{_rate(tokens)} tok/s",
        _valid_count(group),
    ]


def _load_level_reason(point: dict) -> str:
    if point["status"] == states.CHECK_INCONCLUSIVE and (point["cut_short"] or not point["dispatched"]):
        # A cut-short interference level blames missing evidence; only its groups say that the test was truncated.
        return next((group["reason"] for group in point["groups"] if group["status"] == states.CHECK_INCONCLUSIVE),
                    point["reason"])
    return point["reason"]


def _load_level_lines(points: list[dict]) -> list[LoadLine]:
    """One row per tested level of a workload, copied from its saved measurements."""
    lines: list[LoadLine] = []

    def add(depth: int, label: str, *parts: str, units: Sequence[str] = ()) -> None:
        lines.append((depth, f"{label}: " + " · ".join(parts), units))

    if any(point["dispatched"] and point["type"] != "interference" for point in points):
        legend = ["p95 first answer / completion", "completed req/s", "output tok/s", "valid"]
        add(1, "Rows", *legend, units=legend)
    shape = None
    for point in points:
        sent, groups = point["dispatched"], point["groups"]
        separate = point["type"] == "mixed" and sent and len({(g["status"], g["reason"]) for g in groups}) > 1
        depth, units = 1, []
        if point["type"] == "interference":
            # Its groups pool the baseline and probe windows, so their figures describe neither.
            figures = [f"{_valid_count(point)} · no single response time or throughput: this level compares two windows"
                       if sent else "no requests sent"]
        elif point["type"] == "mixed":
            figures = units = [_valid_count(point) if sent else "no requests sent"]
        else:
            depth, figures = 2, _load_figures(groups[0])
            units = figures
            if point["shape"] != shape:
                shape = point["shape"]
                lines.append((1, load_shape_label(shape), ()))
        notes = []
        if point["cut_short"] and sent:
            notes.append("stopped early")
        if point["status"] != states.CHECK_PASS and not separate:
            notes.append(_load_level_reason(point))
        add(depth, _load_level_label(point), check_status_label(point["status"]), *figures, *notes, units=units)
        if point["type"] == "mixed" and sent:
            for group in groups:
                figures = _load_figures(group)
                verdict = [check_status_label(group["status"])] if separate else []
                reason = [group["reason"]] if separate and group["status"] != states.CHECK_PASS else []
                add(2, load_shape_label(group["shape"]), *verdict, *figures, *reason, units=figures)
    return lines


def load_workload_lines(workloads: list[dict]) -> list[LoadLine]:
    """Each workload's setup name and verdict, then its key results and tested levels one level in.

    With one workload its finding is the check's own, already on the check row, so only the verdict is repeated."""
    lines: list[LoadLine] = []
    for workload in workloads:
        head = f"{workload['title']}: {check_status_label(workload['status'])}"
        if len(workloads) > 1:
            head += f" · {workload['reason']}"
        lines.append((0, head, ()))
        lines.extend((1, key_result_text(line), key_result_items(line)) for line in workload["key_results"])
        lines.extend(_load_level_lines(workload["points"]))
    return lines


MEMORY_MEASURES = {"total_allocation": "Total allocation", "gpu_allocation": "GPU memory (VRAM)", "weights": "Weights",
                   "context_cache": "Context cache", "compute_buffers": "Compute buffers",
                   "weight_load_delta": "Weight load memory", "kv_cache_pool": "KV cache pool"}


def _placement_time(value: Any) -> str:
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (TypeError, ValueError):
        return ""


def placement_text(record: dict | None) -> str:
    """Label and provenance, worded as ``placementText`` in run-view.mjs."""
    if not isinstance(record, dict):
        return "Unavailable · Not recorded."
    placement, share = record.get("placement"), record.get("gpu_share")
    if record.get("state") == "partial":
        label = f"Memory only · {record.get('reason') or 'Not recorded.'}"
    elif record.get("state") != "observed" or placement not in {"cpu", "gpu", "mixed"}:
        label = f"Unavailable · {record.get('reason') or 'Not recorded.'}"
    elif placement == "mixed" and isinstance(share, (int, float)):
        cpu = int((1 - share) * 100 + 0.5)
        label = f"Mixed · {cpu}% CPU / {100 - cpu}% GPU" + (" of weights" if record.get("share_basis") == "weights" else "")
    else:
        label = placement.upper() if placement != "mixed" else "Mixed"
    return titled(label, record.get("source") or "", _placement_time(record.get("collected_at")))


def memory_label(row: dict) -> str:
    label = MEMORY_MEASURES.get(row.get("measure"), str(row.get("measure")))
    return f"{label} ({row['device']})" if row.get("device") else label


def placement_memory(record: dict | None) -> str:
    rows = record.get("memory") if isinstance(record, dict) else None
    return " · ".join(f"{memory_label(row)} {memory_size(row['bytes'])}" for row in rows or []
                      if isinstance(row, dict) and isinstance(row.get("bytes"), int))


def _signed_size(value: int) -> str:
    return ("+" if value >= 0 else "-") + memory_size(abs(value))


def placement_comparison_lines(placement: dict | None) -> list[str]:
    """Both sides and comparable memory differences, worded as ``renderPlacementComparison``."""
    if not placement:
        return []
    lines = [f"Baseline model placement: {placement_text(placement.get('baseline'))}",
             f"Current model placement: {placement_text(placement.get('current'))}"]
    lines.extend(f"{memory_label(row)}: {memory_size(row['baseline'])} → {memory_size(row['current'])} "
                 f"({_signed_size(row['difference'])})" for row in placement.get("memory") or [])
    if placement.get("memory_note"):
        lines.append(placement["memory_note"])
    return lines


HOST_MEMORY_LABELS = {"ram": "Host RAM used", "swap": "Host swap used"}
HOST_MEMORY_SOURCES = {"giraffe-local-sampler": "Giraffe's local sampler", "node_exporter": "node_exporter"}


def _host_memory_side(row: dict | None, recorded: dict | None) -> str:
    if row:
        start, peak = row["start_used_bytes"], row["peak_used_bytes"]
        value = f"{memory_size(start)} → {memory_size(peak)} of {memory_size(row['peak_total_bytes'])} ({_signed_size(peak - start)})"
    else:
        value = "not measured"
    counts = row or recorded or {}
    samples, attempted = counts.get("samples"), counts.get("attempted")
    if type(samples) is not int:
        return value
    incomplete = type(attempted) is int and samples != attempted
    count = f"{number(samples)} of {number(attempted)}" if incomplete else number(samples)
    plural = "" if (attempted if incomplete else samples) == 1 else "s"
    return f"{value}, {count} reading{plural}"


def _host_memory_source(record: dict | None) -> str | None:
    if not isinstance(record, dict) or not any(isinstance(record.get(metric), dict) and "peak_used_bytes" in record[metric]
                                               for metric in HOST_MEMORY_LABELS):
        return None
    host, window = record.get("host") or {}, record.get("window") or {}
    label = host.get("label") or "unknown host"
    if host.get("os"):
        label += f" ({host['os']})"
    interval = window.get("interval_seconds")
    every = f", every {number(interval, 1)} s" if isinstance(interval, (int, float)) else ""
    overlapped = "; targets overlapped" if window.get("overlapping_targets") else ""
    return (f"measured on {label} by {HOST_MEMORY_SOURCES.get(record.get('source'), record.get('source'))}; "
            f"window: {window.get('definition') or 'not recorded'}{every}{overlapped}.")


def host_memory_comparison_lines(comparison: dict | None) -> list[str]:
    """Host RAM and swap, start → peak on each side, worded as ``renderHostMemoryComparison``."""
    if not comparison:
        return []
    rows = comparison.get("metrics") or {}
    reasons = {(rows.get(metric) or {}).get("reason") for metric in HOST_MEMORY_LABELS}
    lines = []
    has_readings = False
    for metric, label in HOST_MEMORY_LABELS.items():
        row = rows.get(metric) or {}
        recorded = [(comparison.get(side) or {}).get(metric) for side in ("baseline", "current")]
        old, new = row.get("baseline"), row.get("current")
        has_readings |= bool(old or new or any((side or {}).get("attempted") for side in recorded))
        reason = row.get("reason") or "not recorded"
        result = (f"peak difference {_signed_size(row['difference_bytes'])}" if row.get("difference_bytes") is not None
                  else f"comparison unavailable: {reason[:1].lower()}{reason[1:]}")
        lines.append(f"{label} (host-wide, start → peak): baseline {_host_memory_side(old, recorded[0])}, "
                     f"current {_host_memory_side(new, recorded[1])}; {result}")
        if row.get("note"):
            lines.append(row["note"])
    if not has_readings and len(reasons) == 1 and (reason := reasons.pop()):
        return [f"Host memory comparison unavailable: {reason[:1].lower()}{reason[1:].rstrip('.')}."]

    sources = [_host_memory_source(comparison.get(side)) for side in ("baseline", "current")]
    if sources[0] and sources[0] == sources[1]:
        lines.append(sources[0][:1].upper() + sources[0][1:])
    else:
        lines.extend(f"{side}: {source}" for side, source in zip(("Baseline", "Current"), sources) if source)
    return lines


def performance_title(summary: RunSummary, block: PerformanceBlock, *, verbose: bool = False) -> str:
    return titled("Performance", block.target if summary.multi else "", performance_label(block, verbose=verbose))


def performance_label(block: PerformanceBlock, *, verbose: bool) -> str:
    """The window's workload name; verbose shows the raw window id."""
    if verbose:
        return block.window
    return block.workload_label or stage_name(block.window.removeprefix("full:")) or block.window


@dataclass(frozen=True)
class Hint:
    """One hint line: prose, and the commands inside it that must never be split."""
    text: str
    commands: tuple[str, ...] = ()

    def parts(self) -> list[tuple[str, bool]]:
        """(text, is_command) segments in reading order."""
        parts, rest = [], self.text
        for command in self.commands:
            before, found, rest = rest.partition(command)
            if not found:
                rest = before
                continue
            parts += [(before, False), (command, True)]
        return [part for part in (*parts, (rest, False)) if part[0]]


def unavailable_rows(block: PerformanceBlock) -> list[tuple[str, list[str], list[Hint]]]:
    """Metrics without a value, one row per state and explanation: (``Not measured``, [metrics], [hints]).

    Hints are the explanation and, when there is one, ``Next: <what to try>``."""
    rows = []
    for group in block.unavailable:
        hints = [Hint(group.reason)] if group.reason else []
        if group.action:
            hints.append(Hint(f"Next: {group.action}", group.commands))
        rows.append((group.state[:1].upper() + group.state[1:], group.metrics, hints))
    return rows


def telemetry_sentences(statuses: list[str]) -> list[str]:
    """One sentence per snapshot status; the freshness caveat only where telemetry was actually read."""
    sentences = [TELEMETRY_SENTENCES.get(status) or status.replace("_", " ").capitalize() + "." for status in statuses]
    if any(status in states.TELEMETRY_USABLE_STATUSES for status in statuses):
        sentences.append(TELEMETRY_QUALIFIER)
    return sentences


# The run page's check status labels (statusLabels in static/app.js).
CHECK_STATUS_LABELS = {states.CHECK_PASS: "Passed", states.CHECK_FAIL: "Failed", states.CHECK_BLOCKED: "Blocked",
                       states.CHECK_INCONCLUSIVE: "Inconclusive", states.CHECK_SKIPPED: "Not run"}


def check_status_label(status: str) -> str:
    return CHECK_STATUS_LABELS.get(status) or status.replace("_", " ").capitalize()


TASK_RESULTS_TITLE = "User-supplied task results"
TASK_RESULTS_NOTE = ("These results do not affect the endpoint verdict or change report.json. "
                     "Repeat --task-result on later reports.")


def task_result_label(result: TaskResult) -> str:
    label = check_status_label(result.status)
    return f"{label} (verifier {result.cause})" if result.cause else label


def unselected_hint(summary: RunSummary) -> Hint:
    """The rerun hint; its ``--checks`` command, placeholder included, is one unit like every action command."""
    command = "--checks " + ",".join([*summary.selected_ids, "<check id>"])
    return Hint(f"To add checks, rerun with {command}.", (command,))


def report_files(summary: RunSummary) -> list[tuple[str, str]]:
    """Where the saved report is; the HTML row is the command that writes it when it was not written.

    The command reopens the run directory only when its report.json is the report; otherwise the JSON file itself."""
    files = []
    if summary.json_path:
        files.append(("JSON", str(summary.json_path.resolve())))
    if summary.html_path:
        files.append(("HTML", str(summary.html_path.resolve())))
    elif summary.json_path or summary.directory:
        reopen = (summary.directory if summary.directory and summary.json_path in {None, summary.directory / "report.json"}
                  else summary.json_path)
        files.append(("HTML", f"giraffe report {shell_word(str(reopen.resolve()))} --html"))
    return files


def stage_name(scenario: str, config=None) -> str | None:
    """Plain name of the stage a scenario belongs to; ``None`` for setup probes."""
    if scenario == states.SCENARIO_INITIAL:
        return "Connection check"
    if scenario == states.SCENARIO_WARM:
        return "Warm-up"
    for check, title in CHECK_NAMES.items():
        if scenario == check or scenario.startswith(check + "_"):
            return title
    if scenario in {states.PREPARATION_RUNTIME_METRICS_DISCOVERY, states.SETUP_PROBE_PERFORMANCE_EVIDENCE}:
        return None
    label = condition_for(scenario, config=config)["label"]
    if label != scenario and not label.startswith(("load_", "traffic_", "pack_", "client_")):
        return label
    return "Running checks"


# Same identity and wording as loadPointIdentity / loadPointLabel in static/app.js.
_LOAD_POINT = re.compile(r"^load_primary_(?:combinations|mixed|stress)_[a-z_]+?_"
                         r"(?P<pattern>concurrent|constant|poisson|bursts)(?P<bursts>_bursts)?_(?:c[0-9]+|r[0-9.e+-]+|only)(?:\.|$)")
LOAD_PATTERN_LABELS = {"constant": "Constant", "poisson": "Poisson", "bursts": "Bursts only"}


def _load_pattern_label(pattern: str, bursts: Any) -> str:
    return LOAD_PATTERN_LABELS[pattern] + (" + bursts" if bursts and pattern != "bursts" else "")


def progress_stage_title(scenario: str, config=None, *, preparing: bool = False) -> str | None:
    """Stage name plus what distinguishes this condition within its check."""
    title = stage_name(scenario, config)
    if title is None or scenario in {states.SCENARIO_INITIAL, states.SCENARIO_WARM}:
        return title
    if preparing:
        return f"{title} · Preparing test traffic"
    condition = condition_for(scenario, config=config)
    # A condition spanning several scenarios (session turns, prompts, short/heavy roles) is named as a whole.
    detail = condition_display_name(scenario, condition=condition if condition["id"] != scenario else None)
    parts = [title]
    if detail not in {title, scenario}:
        parts.append(detail)
    traffic = _LOAD_POINT.match(condition["id"])
    if (concurrency := condition["parameters"].get("concurrency")) is not None:
        parts.append(f"{concurrency} concurrent")
    elif (rate := condition.get("rate_rps")) is not None:
        parts.append(f"{rate:g} req/s")
    if traffic and traffic["pattern"] != "concurrent":
        # The run page's traffic label (loadPointLabel in app.js): equal rates of two patterns stay distinct.
        parts.append(_load_pattern_label(traffic["pattern"], traffic["bursts"]))
    return " · ".join(parts)


def extra_section(summary: RunSummary, section: ExtraSection, *, detail: bool = True) -> tuple[str, list[SectionLine]]:
    """Title and depth-tagged lines of an additional report section.

    ``detail=False`` leaves out multi-user per-conversation, per-turn and per-request listings (Markdown)."""
    if section.kind == "baseline":
        return _baseline_section(summary, section.data)
    if section.kind == "multi_user":
        return _multi_user(section.data, section.target if summary.multi else "", detail=detail)
    return _SECTIONS[section.kind](section.data, section.target if summary.multi else "")


def _response_warnings(data: dict, _target: str) -> tuple[str, list[SectionLine]]:
    count = data["count"]
    endings = [label for code, label in (("repeated_tail", "repeated text"),
                                         ("excessive_whitespace", "excessive whitespace"))
               if code in data["observed"]]
    title = titled("Response warnings", f"{count} request{'s' if count != 1 else ''}")
    subject = "The reply" if count == 1 else "Replies"
    ending = ", ".join(endings) + " or both" if count > 1 and len(endings) > 1 else " and ".join(endings)
    score_note = ("A reply that repeated text until the output cap can count as a wrong answer."
                  if "repeated_tail" in data["observed"] else "These warnings do not affect scores.")
    return title, [
        (0, f"{subject} ended with {ending}. Reported tokens still count toward throughput. "
            + score_note),
        (0, "Select “Show flagged requests” in the report or look for response_warnings in report.json."),
    ]


def _gateway_policy(policy: dict, target: str) -> tuple[str, list[SectionLine]]:
    title = titled("Gateway policy", target, policy["settings"].get("capability", "not configured"), policy["qualification"])
    lines = [(0, f"{user['identity']}: {user['admitted']} admitted, {user['rejected']} rejected, "
                 f"{user['completed']} completed / {user['planned']} offered cap; declared {user['declared_rpm']} RPM")
             for user in policy["users"]]
    return title, [*lines, (0, policy["interpretation"])]


def _gateway_attribution(data: dict, target: str) -> tuple[str, list[SectionLine]]:
    title = titled("Gateway attribution", target, data.get("state", states.GATEWAY_ATTRIBUTION_UNVERIFIED),
                   f"{data.get('matched_requests', 0)} matched / {data.get('observed_requests', 0)} observed requests")
    return title, [(0, f"{row['identity']} · {row['matched_requests']} matched · "
                       f"{row['mismatched_requests']} mismatched · {row['unverified_requests']} unverified")
                   for row in data.get("identities", [])]


def _gateway_access(policy: dict, target: str) -> tuple[str, list[SectionLine]]:
    lines = [(0, f"{case['name']} / {case['identity']}: expected {case['expected']}, observed {case['observed']}"
                 f" · {case['status']} · HTTP {case['http_status'] or 'not observed'} · {case['reason']}")
             for case in policy.get("cases", [])]
    return titled("Gateway access policy", target), [*lines, (0, policy["qualification"])]


def _knee(data: dict, target: str) -> tuple[str, list[SectionLine]]:
    tested = "–".join(map(str, dict.fromkeys(data.get("tested_range", [])))) or "none"
    seconds = data.get("max_duration_seconds")
    duration = f"{seconds:g} s" if seconds is not None else "not set"
    lines = [
        (0, f"Tested concurrency {tested} · Maximum per endpoint {number(data.get('cap'))}"),
        (0, f"Total time limit {duration} · Total request limit {data.get('max_requests') or 'not set'}"),
    ]
    for point in data["points"]:
        level = point["concurrency"]
        label = (" · superseded" if point.get("superseded") else " · partial" if not point["complete"]
                 else " · estimated knee" if level == data.get("knee") else "")
        rate = point["throughput_rps"]
        throughput = f"{rate:.4g} req/s" if rate is not None else "throughput unavailable"
        latency = f"{point['p95_ms']:.4g} ms p95" if point["p95_ms"] is not None else "p95 unavailable"
        lines.append((0, f"{level} concurrent{label} · {throughput} · {latency} · "
                         f"{point['completed']}/{point['sent']} valid/sent · {point['errors']} errors · "
                         f"{number(point['average_concurrency'], 2)}/{number(point['peak_concurrency'])} mean/peak in flight"))
    lines.append((0, f"Discovery ended · {data['stop_reason']}"))
    return titled("Knee discovery measurements", target), lines


def _tool_attempts(rows: list[dict], target: str) -> tuple[str, list[SectionLine]]:
    lines = []
    for row in rows:
        parts = [f"{row['passed']} of {row['planned']} passed", f"{row['wrong']} wrong" if row["wrong"] else "",
                 f"{row['errored']} request error{'' if row['errored'] == 1 else 's'}" if row["errored"] else "",
                 f"{row['unverified']} not verified" if row["unverified"] else "",
                 f"{row['unfinished']} not finished" if row["unfinished"] else "",
                 "not repeated after a request error" if row["not_repeated"] else ""]
        lines.append((0, f"{row['name']}: {titled(*parts)}"))
    return titled("Tool-call attempts", target), lines


def _rate(value: float) -> str:
    """Two decimals, or three significant digits where those would show a measured rate as zero."""
    return f"{value:.3g}" if 0 < abs(value) < .01 or abs(value) >= 1e20 else number(value, 2)


def _prefill_rate(value: float) -> str:
    return f"{_rate(value)} tok/s"


def _prefill(data: dict, target: str) -> tuple[str, list[SectionLine]]:
    title = titled("Prompt processing speed", target)
    if notice := data.get("notice"):
        return title, [(0, notice)]
    lines: list[SectionLine] = []
    for entry in data["lengths"]:
        length = entry["requested_input_tokens"]
        for condition, row in entry["conditions"].items():
            scope = f"{row['label']} · {length:,} tokens"
            first = f" · first answer {number(row['first_output_median_ms'], 1)} ms" if (
                row.get("first_output_n") and row.get("first_output_median_ms") is not None) else ""
            samples = (f"{row['n']} of {row['planned']} samples" if "n" in row and "planned" in row
                       else "sample counts unavailable")
            if row["state"] == states.PREFILL_UNAVAILABLE:
                lines.append((0, f"{scope}: Unavailable · {row['reason'] or 'no qualified sample'}"
                                 f" · {samples}{first}"))
            else:
                rate = f"{_prefill_rate(row['median_tokens_per_second'])} median"
                counts = (f"input {number(row.get('input_tokens_median'))} tokens "
                          f"(new {number(row.get('processed_tokens_median'))}"
                          f" / cached {number(row.get('cached_tokens_median'))})")
                measurement = f"{rate} · " if condition == "cold" else ""
                engine = " ".join(filter(None, (PREFILL_SOURCES[row["source"]], row.get("engine_version"))))
                lines.append((0, f"{scope}: {measurement}{samples} · {counts}{first} · {engine} timings · per request"))
                if condition == "cache_hit":
                    prompt_ms = row.get("prompt_ms_median")
                    time = f" · prompt time {number(prompt_ms, 1)} ms" if prompt_ms is not None else ""
                    lines.append((1, f"Engine rate on the repeat: {rate}{time}."))
            if first and row["first_output_text"]:
                lines.append((1, row["first_output_text"]))
            lines.extend((1, note) for note in row["notes"])
        if row := entry.get("server_wide"):
            scope = f"Server-wide · {length:,} tokens"
            lines.append((0, f"{scope}: Unavailable · {row['reason']}" if row["state"] == states.PREFILL_UNAVAILABLE else
                          f"{scope}: {_prefill_rate(row['tokens_per_second'])} pooled · {number(row['computed_tokens'])} new tokens in "
                          f"{number(row['prefill_seconds'], 2)} s over {number(row['requests'])} unique prompts · vLLM metrics"))
    lines.append((0, "Median rates require request-attributed engine timing. Server-wide metrics may include other traffic. "
                     "Latest-request readings need a verified request match."))
    return title, lines


def _multi_user(users: dict, target: str, *, detail: bool = True) -> tuple[str, list[SectionLine]]:
    out: list[SectionLine] = []

    def requests(ids) -> str:
        return f" · requests: {', '.join(ids) or 'none'}" if detail else ""

    def add(depth: int, text: str) -> None:
        out.append((depth, text))

    worst = users.get("worst_user")
    if worst:
        add(0, f"Worst served user: {worst['user_id']} at {worst['population']} users · {worst['status']}")
    for window in users.get("windows", []):
        if window.get("phase") != "measurement":
            continue
        add(0, f"{window['population']} users · {plain_number(window.get('duration_seconds', 0))} / "
               f"{window['planned_duration_seconds']:,g} planned seconds")
        if window.get("role"):
            add(1, " · ".join(str(window[key]) for key in ("scenario", "role", "trigger", "heavy_profile") if window.get(key)))
        if counts := window.get("offer_accounting"):
            add(1, "Scheduled and achieved traffic: " + " · ".join(f"{key}: {value}" for key, value in counts.items()))
            if bursts := window.get("burst_offer_accounting"):
                add(1, "Burst offers: " + " · ".join(f"{key}: {value}" for key, value in bursts.items()))
            for user in window["users"]:
                add(2, f"{user['user_id']} / {user.get('cohort')} · scheduled/observed activation "
                       f"{user.get('scheduled_activation_ms')} / {user.get('activated_ms')} ms · "
                       + " · ".join(f"{key}: {value}" for key, value in user.get("offer_accounting", {}).items()))
        if evidence := window.get("recovery"):
            add(1, f"Matched per-user recovery: {evidence['status']}")
            for user in evidence["users"]:
                add(2, f"{user['user_id']}: {user['status']} · {user['matched_samples']} matched samples · "
                       f"slowdown {user['slowdown']} · {' '.join(user['reasons'])}")
                for label, values in user["phases"].items():
                    add(3, f"{label}: {values}" + (f" · requests: {', '.join(user.get(label+'_request_ids', []))}" if detail else ""))
        if evidence := window.get("interference"):
            add(1, f"Matched noisy-neighbor comparison: {evidence['status']}")
            for reason in evidence.get("reasons", []):
                add(2, f"{reason}")
            for user in evidence.get("users", []):
                add(2, f"{user['user_id']}: {user['status']} · {user.get('matched_samples', 0)} matched samples · "
                       f"slowdown {user.get('slowdown')} · first/completion/gap change "
                       f"{user.get('first_answer_change_ms')} / {user.get('completion_change_ms')} / "
                       f"{user.get('stream_gap_change_ms')} ms · output change {user.get('output_tokens_change')} tokens")
                add(3, f"Actual input medians {user.get('control_input_median_tokens')} → {user.get('probe_input_median_tokens')}; "
                       f"output medians {user.get('control_output_median_tokens')} → {user.get('probe_output_median_tokens')}")
                add(3, f"Heavy input / output medians: {user.get('heavy_input_median_tokens')} / "
                       f"{user.get('heavy_output_median_tokens')} tokens")
                for reason in user.get("reasons", []):
                    add(3, f"{reason}")
                for name in ("control_request_ids", "probe_request_ids", "heavy_request_ids") if detail else ():
                    add(3, f"{name}: {', '.join(user.get(name, [])) or 'none'}")
        if evidence := window.get("cancellation"):
            add(1, f"Selected user: {evidence.get('selected_user_id')} · {evidence['status']}")
            for key, label in (("cancellation", "Selected request cancellation"),
                                ("peer_continuation", "Peer continuation"), ("followup", "Same-user follow-up")):
                item = evidence.get(key, {})
                add(2, f"{label}: {item.get('status', 'inconclusive')} · "
                       f"{' '.join(item.get('reasons', []))}" + requests(item.get('request_ids', [])))
            add(2, "Backend compute and memory release: unverified")
        fairness = window.get("fairness")
        if fairness:
            ratio = fairness.get("ratio")
            status = "not applicable" if fairness["status"] == "not_applicable" else fairness["status"]
            add(1, f"Observed delivery fairness: {status} · "
                   f"median / worst ratio {ratio if ratio is not None else 'undefined'} · "
                   f"limit {fairness.get('threshold')} · "
                   f"eligible users {', '.join(fairness.get('eligible_user_ids', [])) or 'none'} / "
                   f"{len(fairness.get('compared_user_ids', []))} compared")
            for reason in fairness.get("reasons", []):
                add(2, f"{reason}")
        for user in window.get("users", []):
            rate = user.get("output_tokens_per_second")
            delivery = quantity(rate, "tok/s") if rate is not None else "unknown tok/s"
            outcome = user.get("outcomes", {})
            latency = user.get("latency", {})
            first = latency.get("ready_first_answer_ms", {}).get("p95")
            completion = latency.get("ready_completion_ms", {}).get("p95")
            timing = " / ".join(quantity(value, "ms") if value is not None else "unknown" for value in (first, completion))
            add(1, f"{user['user_id']} · {user['profile']} · {user['status']} · {delivery} · "
                   f"{outcome.get('completed', 0)}/{outcome.get('attempted', 0)} completed · "
                   f"{outcome.get('errors', 0)} errors · ready first/completion p95 {timing} · "
                   f"{user.get('coverage', {}).get('status', 'unknown')}")
            for item in user.get("conversations", []) if detail else ():
                add(2, f"Conversation {item['id']} · {item['mode']} · "
                       f"{len(item['turns'])}/{item['planned_turns']} turns · "
                       f"{item.get('stop_reason') or 'completed'}")
                for turn, request_id in enumerate(item["turns"]):
                    add(3, f"Turn {turn + 1}: {request_id}")
    return titled("Multi-user", target, "shared-window delivered output"), out


def comparison_scope(row: dict) -> str:
    """The row's scope as the run page shows it (``comparison-summary-scope`` in run-view.mjs).

    ``row["scope"]`` is the wire's scope (``reporting.comparison_summary``, served by ``run_wire``), which
    already names each part once and the target only on multi-target runs; only the other-scopes suffix is added."""
    scope = row["scope"]
    if count := row.get("other_scopes"):
        scope += f" · same result in {count} other scope{'' if count == 1 else 's'}"
    return scope


def comparison_verdict_label(status: str) -> str:
    return {"pass": "No material regression", "fail": "Regression detected"}.get(status, "Inconclusive")


ANSWER_CHANGE_LIST_LIMIT = 10
ANSWER_CHANGE_LABELS = {"correct_to_incorrect": "correct → incorrect", "incorrect_to_correct": "incorrect → correct",
                        "mixed": "mixed"}


def answer_change_lines(targets: list[dict]) -> list[SectionLine]:
    """Which questions changed, for ``giraffe compare``."""
    lines: list[SectionLine] = []
    for target in targets:
        changes, baseline_only = target["answer_changes"], target["baseline_only"]
        name = target["target"] if len(targets) > 1 or baseline_only else ""
        lines.append((0, titled(name, "Baseline only" if baseline_only else "", changes["headline"])))
        lines.extend((1, text) for text in (changes["chance_text"], changes["coverage_text"], changes["candidate_text"],
                                            changes["coverage_rerun"], *changes["unmatched_reasons"]) if text)
        for direction, label in ANSWER_CHANGE_LABELS.items():
            questions = changes["changes"][direction]
            for question in questions[:ANSWER_CHANGE_LIST_LIMIT]:
                attempt = question["attempts"][0]
                scope = " · ".join(dict.fromkeys((CHECK_NAMES.get(attempt["check"], attempt["check"]), attempt["label"])))
                before, after = (f"{question[side]['correct']}/{question[side]['total']}" for side in ("baseline", "current"))
                lines.append((1,
                    f"{label} · {question['fixture_id']} · {before} → {after} correct · {scope}"
                    f"{' · representative requests' if attempt.get('representative') else ''}"
                    f" · baseline {attempt['baseline_id']} → current {attempt['current_id']}"))
            if (more := len(questions) - ANSWER_CHANGE_LIST_LIMIT) > 0:
                lines.append((1, f"{more} more in the --output-format json result."))
    return lines


def prefill_comparison_lines(rates: list[dict], target: str | None = None) -> list[SectionLine]:
    """Render the public Prefill rate comparison rows shared by run and compare."""
    lines: list[SectionLine] = [(0, titled("Matched prompt processing rates", target or ""))]
    for row in rates:
        scope = f"{number(row['input_tokens'])} tokens · {number(row['matched'])} of {number(row['planned'])} matched"
        values = row["tokens_per_second"]
        if values is None:
            change = "Comparison unavailable"
        else:
            delta = values["delta"]
            sign = "+" if delta > 0 else ""
            change = (f"{_prefill_rate(values['baseline'])} → {_prefill_rate(values['current'])} "
                      f"({sign}{_prefill_rate(delta)})")
        lines.append((1, f"{scope}: {change}"))
        for code, count in row["exclusions"].items():
            lines.append((2, f"{PREFILL_RATE_EXCLUSION_LABELS[code]} ({number(count)})"))
    return lines


MAX_TOKEN_ROWS = 10


def token_comparison_lines(comparison: dict, target: str | None = None) -> list[SectionLine]:
    """Render the described token comparison shared by run and compare."""
    lines: list[SectionLine] = [(0, titled(comparison["title"], target or "", comparison["headline"]))]
    lines.extend((1, f"{row['prompt']} ({row['scope']}; replies {row['replies']}): {row['result']}")
                 for row in comparison["rows"][:MAX_TOKEN_ROWS])
    if (more := len(comparison["rows"]) - MAX_TOKEN_ROWS) > 0:
        lines.append((1, f"{number(more)} more in the JSON output."))
    lines.extend((1, note) for note in comparison["notes"])
    return lines


def _baseline_section(summary: RunSummary, data: dict) -> tuple[str, list[SectionLine]]:
    """The comparison the way the run-detail page words it (``renderDeploymentChange`` in app.js)."""
    comparison = data["summary"]
    verdict = comparison_verdict_label(comparison["comparison_status"])
    reference_verdict = comparison["reference"].get("acceptance") or "not recorded"
    lines: list[SectionLine] = [(0, f"{verdict} · current acceptance: {comparison['current_acceptance']} "
                                   f"· reference acceptance: {reference_verdict}")]
    lines.extend((1, sentence) for sentence in comparison.get("load_levels", []))
    if comparison["comparison_status"] == "inconclusive":
        lines.append((0, comparison["reason"]))
    if improvement := comparison.get("improvement"):
        lines.append((0, improvement))
    for row in comparison["rows"]:
        lines.append((0, f"{row['label']} ({comparison_scope(row)}): {row['baseline']} -> {row['current']} "
                         f"({row['change']}); {row['verdict']}"
                         + (f"; {row['samples']}" if row["metric"] in _CACHE_SPLIT_METRICS else "")))
    if comparison["omitted_rows"]:
        lines.append((0, f"{comparison['omitted_rows']} more comparisons in the full report."))
    if changes := comparison.get("answer_changes"):
        lines.append((0, changes["headline"]))
        lines.extend((1, changes[key]) for key in ("coverage_text", "candidate_text", "coverage_rerun") if changes[key])
        path = summary.html_path or summary.json_path
        lines.append((1, f"Answer change details: {path.resolve() if path else 'the saved report'}"))
    for target in data["targets"]:
        if "prefill_rates" in target and (rates := comparison_target_for_display(target).get("prefill_rates")):
            lines.extend(prefill_comparison_lines(rates, target.get("target") if summary.multi else None))
        if "token_comparison" in target:
            lines.extend(token_comparison_lines(target["token_comparison"], target.get("target") if summary.multi else None))
        diff, placement, host_memory = (target.get(key) for key in ("configuration_diff", "placement", "host_memory"))
        if not (diff or placement or host_memory):
            continue
        lines.append((0, titled(target.get("target") or "" if summary.multi else "", "Deployment")))
        if diff:
            changed = [row["field"] for row in diff.get("fields", []) if row["change"] != "no_observed_change"]
            intended, launch = diff.get("intended_change"), diff.get("launch_comparison") or {}
            text = f"Deployment change: {', '.join(changed)}" if changed else "No observed deployment changes."
            if changed and intended and not diff.get("confounded") and launch.get("status") != "unverified":
                text += " (one intended change)"
            lines.append((1, text))
            if launch.get("status") == "unverified":
                lines.append((1, "Launch setting comparison unverified."))
            lines.extend((1, warning) for warning in comparison_warnings(diff))
            lines.extend((1, setting_change_text(setting)) for setting in launch.get("settings", []))
            if diff.get("confounded"):
                lines.append((1, "Confounded: multiple unrelated changes."))
                if intended:
                    fields = intended if isinstance(intended, list) else [intended]
                    lines.append((1, f"Intended change: {', '.join(fields)}"))
            if diff.get("unknown_baseline"):
                lines.append((1, "Baseline deployment configuration was not recorded."))
            if diff.get("interpretation"):
                lines.append((1, diff["interpretation"]))
        lines.extend((1, line) for line in placement_comparison_lines(placement))
        lines.extend((1, line) for line in host_memory_comparison_lines(host_memory))
    return f"Baseline comparison vs {comparison['reference']['name']}", lines


_SECTIONS: dict[str, Callable[[Any, str], tuple[str, list[SectionLine]]]] = {
    "response_warnings": _response_warnings,
    "gateway_policy": _gateway_policy, "gateway_attribution": _gateway_attribution,
    "gateway_access": _gateway_access, "multi_user": _multi_user, "prefill": _prefill,
    "tool_attempts": _tool_attempts, "knee": _knee}
