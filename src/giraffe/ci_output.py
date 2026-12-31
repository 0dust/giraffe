"""Small CI exports for current and saved reports."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from . import states
from .check_verdicts import with_advice
from .deployment import redact_url
from .models import RunReport, known_request_counts, unavailable_request_counts
from .reporting import load_level_sentences
from .summary_model import CheckLine, RunSummary, TaskResult, build_run_summary, check_name, detail_lines
from .summary_text import (OPTIONAL_NOTE, Hint, checks_title, extra_section, identity, optional_title, performance_title,
                           TASK_RESULTS_NOTE, TASK_RESULTS_TITLE, task_result_label,
                           check_status_label, load_workload_lines, load_workloads_title, report_files,
                           telemetry_sentences, telemetry_title,
                           placement_memory, placement_text, placement_title, unavailable_rows, unselected_hint)


_XML_CONTROL = re.compile(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _text(value: object) -> str:
    return _XML_CONTROL.sub("", str(value))


def write_junit(report: RunReport, path: Path) -> None:
    """Write one testcase per selected target/check, and one per target for its baseline comparison.

    A baseline regression never changes a check's own testcase; its verdict is the ``baseline`` testcase, so a
    run whose only problem is a regression still has a failing suite."""
    rows = sorted(build_run_summary(report).checks, key=lambda row: row.position)
    load_levels = {target.get("target"): "\n".join(load_level_sentences(target))
                   for target in (report.baseline or {}).get("targets", [])}
    rows += [CheckLine(check.target, states.CHECK_ID_BASELINE, check_name(check), check.status,
                       " ".join(with_advice(check.summary, check.advice).split()), len(rows) + index, detail=load_levels.get(check.target, ""))
             for index, check in enumerate(check for check in report.checks if check.id == states.CHECK_ID_BASELINE)]

    def counts(selected):
        return {"tests": str(len(selected)), "failures": str(sum(row.status == states.CHECK_FAIL for row in selected)),
                "errors": str(sum(row.status == states.CHECK_BLOCKED for row in selected)),
                "skipped": str(sum(row.status in {states.CHECK_SKIPPED, states.CHECK_INCONCLUSIVE} for row in selected))}

    totals = counts(rows)
    # The common Jenkins JUnit XSD does not allow skipped on testsuites.
    root = ET.Element("testsuites", {key: value for key, value in totals.items() if key != "skipped"})
    targets = {target.get("name"): target for target in report.manifest.get("config", {}).get("targets", [])}
    for target_name in dict.fromkeys(row.target for row in rows):
        selected = [row for row in rows if row.target == target_name]
        suite = ET.SubElement(root, "testsuite", {"name": _text(target_name), **counts(selected)})
        properties = ET.SubElement(suite, "properties")
        target = targets.get(target_name, {})
        for name, value in (("model", target.get("model") or ""),
                            ("url", redact_url(target.get("url") or "")), ("run_id", report.run_id)):
            ET.SubElement(properties, "property", name=name, value=_text(value))
        request_counts = known_request_counts(report.observations.get("request_counts"))
        target_counts = request_counts["targets"].get(target_name) if request_counts is not None else None
        ET.SubElement(properties, "property", name="requests.available",
                      value=str(target_counts is not None).lower())
        if request_counts is not None:
            ET.SubElement(properties, "property", name="requests.complete",
                          value=str(request_counts["complete"]).lower())
        elif unavailable_request_counts(report.observations.get("request_counts")) is not None:
            ET.SubElement(properties, "property", name="requests.complete", value="false")
        if target_counts is not None:
            for name in ("sent", "budget_counted", "budget_exempt", "saved_observations"):
                ET.SubElement(properties, "property", name=f"requests.{name}",
                              value=_text(target_counts[name]))
        for row in selected:
            # Id and target are the stable identity CI history keys on; the display name goes in system-out,
            # since the Jenkins JUnit XSD allows no properties inside a testcase.
            case = ET.SubElement(suite, "testcase", name=_text(row.id), classname=_text(row.target))
            if row.status in {states.CHECK_FAIL, states.CHECK_BLOCKED}:
                failed = row.status == states.CHECK_FAIL
                element = ET.SubElement(case, "failure" if failed else "error", message=_text(row.finding),
                                        type="GiraffeCheckFailure" if failed else "GiraffeBlocked")
                element.text = _text(row.finding)
            elif row.status in {states.CHECK_SKIPPED, states.CHECK_INCONCLUSIVE}:
                ET.SubElement(case, "skipped").text = _text(row.finding)
            # The XSD allows one system-out per testcase: the title first, then any baseline verdict.
            ET.SubElement(case, "system-out").text = "\n".join(
                _text(text) for text in ("Title: " + row.name, row.overlap, row.detail, row.baseline_note, row.caveat) if text)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _md(value: object, *, table_cell: bool = False) -> str:
    """Markdown-safe text: no raw HTML, no line breaks, no accidental block syntax."""
    text = _text(value).replace("\r", " ").replace("\n", " ").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = text.replace("`", r"\`")
    text = re.sub(r"^(\s*)([#*_~+\-\[!])", r"\1\\\2", text)
    text = re.sub(r"^(\s*\d{1,9})([.)])(?=\s)", r"\1\\\2", text)
    return text.replace("|", r"\|") if table_cell else text


def _md_task_name(name: str) -> str:
    """Keep the terminal's escapes for controls and backslashes inside a literal table cell."""
    text = repr(name)[1:-1].replace("|", r"\|")
    fence = "`" * (1 + max((len(run) for run in re.findall(r"`+", text)), default=0))
    return f"{fence} {text} {fence}"


def _md_detail(detail: str) -> list[str]:
    """A check's detail layer as Markdown: one paragraph per fact, list items as a list under their lead."""
    lines: list[str] = []
    for item, text in detail_lines(detail):
        if item:
            lines.append("- " + _md(text))
        else:
            if lines and lines[-1].startswith("- "):
                lines.append("")
            lines.extend([_md(text), ""])
    return lines + ([""] if lines and lines[-1] else [])


def _md_hint(hint: Hint) -> str:
    """A hint for a table cell, each command in backticks so it reads, and copies, as one unit."""
    return "".join(f"`{_text(text)}`" if command else _md(text, table_cell=True)
                   for text, command in hint.parts())


STEP_SUMMARY_LIMIT_BYTES = 1_000_000  # GitHub rejects step summaries over 1 MiB
MD_LIST_LIMIT = 10  # sibling items per list before "N more in <report>"


def _report_location(summary: RunSummary) -> str:
    path = summary.html_path or summary.json_path
    return str(path.resolve()) if path else "the saved report"


def _capped(lines: list[tuple[int, str]], where: str) -> list[tuple[int, str]]:
    """At most MD_LIST_LIMIT siblings under each parent; the rest, with their children, become one "N more" line."""
    out: list[tuple[int, str]] = []
    counts: list[int] = []  # siblings seen at each open depth
    omitted: list[int] = []
    skipping: int | None = None  # depth of an omitted item whose children are skipped too

    def close(depth: int) -> None:
        while len(counts) > depth + 1:
            level = len(counts) - 1
            if omitted[level]:
                out.append((level, f"{omitted[level]} more in {where}"))
            counts.pop(), omitted.pop()

    for depth, text in lines:
        if skipping is not None and depth > skipping:
            continue
        skipping = None
        close(depth)
        while len(counts) <= depth:
            counts.append(0), omitted.append(0)
        counts[depth] += 1
        if counts[depth] > MD_LIST_LIMIT:
            omitted[depth] += 1
            skipping = depth
        else:
            out.append((depth, text))
    close(-1)
    return out


def _bounded(lines: list[str], where: str) -> list[str]:
    """Drop whole detail sections from the end until the Markdown fits STEP_SUMMARY_LIMIT_BYTES.

    Keep the verdict, report paths and any task results (which exist only in this summary)."""
    def size(parts: list[str]) -> int:
        return len("\n".join(parts).encode("utf-8"))

    if size(lines) <= STEP_SUMMARY_LIMIT_BYTES:
        return lines
    starts = [index for index, line in enumerate(lines) if line.startswith("### ")]
    head, sections = lines[:starts[0]] if starts else lines, [lines[a:b] for a, b in zip(starts, [*starts[1:], len(lines)])]
    required = {"### Report", f"### {TASK_RESULTS_TITLE}"}
    keep = [section for section in sections if section[0] in required]
    details = [section for section in sections if section[0] not in required]
    note = [_md(f"Some sections were left out to fit the GitHub step summary limit; see {where}."), ""]
    while details and size([*head, *(line for part in details for line in part), *note, *(line for part in keep for line in part)]) > STEP_SUMMARY_LIMIT_BYTES:
        details.pop()
    return [*head, *(line for part in details for line in part), *note, *(line for part in keep for line in part)]


def _md_lines(summary: RunSummary) -> list[str]:
    """Markdown for exactly the sections the terminal shows by default, in the same order."""
    lines = [f"## {_md(summary.status.upper())} · {_md(summary.headline)}", ""]
    if summary.headline_detail:
        lines.extend([_md(summary.headline_detail), ""])
    if summary.headline_more:
        # What the run page keeps behind Details under the headline, collapsed like each check's evidence.
        lines.extend(["<details><summary>Details</summary>", "",
                      *(part for more in summary.headline_more for part in (_md(more), "")), "</details>", ""])
    for line in filter(None, [identity(summary), summary.request_line]):
        lines.extend([_md(line), ""])
    for target in summary.targets:
        selected = [check for check in summary.checks if check.target == target]
        if selected:
            lines.extend([f"### {_md(checks_title(summary, target))}", "", "| Check | Result | Finding |", "| --- | --- | --- |"])
            lines.extend(f"| {_md(check.name, table_cell=True)} | {_md(check_status_label(check.status), table_cell=True)} | "
                         f"{_md(check.finding, table_cell=True)}"
                         f"{' ' + _md(check.overlap, table_cell=True) if check.overlap else ''}"
                         f"{' ' + _md(check.caveat, table_cell=True) if check.caveat else ''} |" for check in selected)
            lines.append("")
            # The evidence behind a short finding, collapsed as in the HTML report's Details.
            for check in selected:
                if check.detail:
                    lines.extend([f"<details><summary>Evidence · {_md(check.name)}</summary>", "",
                                  *_md_detail(check.detail), "</details>", ""])
        if target in summary.load_workloads:
            lines.extend([f"### {_md(load_workloads_title(summary, target))}", ""])
            lines.extend(f"{'  ' * depth}- {_md(text)}" for depth, text, _ in load_workload_lines(summary.load_workloads[target]))
            lines.append("")
    if summary.task_results:
        lines.extend([f"### {TASK_RESULTS_TITLE}", "", "| Target | Task | Result |", "| --- | --- | --- |"])
        lines.extend(f"| {_md_task_name(task.target)} | {_md_task_name(task.task_id)} | {task_result_label(task)} |"
                     for task in summary.task_results)
        lines.extend(["", TASK_RESULTS_NOTE, ""])
    for target in summary.targets:
        found = [item for item in summary.optional if item.target == target]
        if found:
            lines.extend([f"### {_md(optional_title(summary, target))}", ""])
            lines.extend(f"- {_md(item.name + ': ' + item.reason if item.reason else item.name)}" for item in found)
            lines.extend(["", _md(OPTIONAL_NOTE), ""])
    for block in summary.performance:
        lines.extend([f"### {_md(performance_title(summary, block))}", "", "| Metric | Value |", "| --- | --- |"])
        lines.extend(f"| {_md(label, table_cell=True)} | {_md(value, table_cell=True)} |" for label, value in block.rows)
        if block.unavailable:
            lines.extend(["", "| State | Metrics | Why, and what to try next |", "| --- | --- | --- |"])
            lines.extend(f"| {_md(state, table_cell=True)} | {_md(', '.join(metrics), table_cell=True)} | "
                         f"{'<br>'.join(_md_hint(hint) for hint in hints)} |"
                         for state, metrics, hints in unavailable_rows(block))
        lines.append("")
    where = _report_location(summary)
    for extra in summary.sections:
        title, section_lines = extra_section(summary, extra, detail=False)
        lines.extend([f"### {_md(title)}", ""])
        lines.extend(f"{'  ' * depth}- {_md(text)}" for depth, text in _capped(section_lines, where))
        if extra.kind == "multi_user":
            lines.append(f"- {_md(f'Turn-by-turn evidence: {where}')}")
        lines.append("")
    for target in summary.targets:
        if target in summary.telemetry:
            lines.extend([f"### {_md(telemetry_title(summary, target))}", ""])
            lines.extend(f"- {_md(sentence)}" for sentence in telemetry_sentences(summary.telemetry[target]))
            if text := summary.speculation.get(target):
                lines.append(f"- {_md(text)}")
            lines.append("")
    for target in summary.targets:
        if target in summary.placement:
            record = summary.placement[target]
            lines.extend([f"### {_md(placement_title(summary, target))}", "", f"- {_md(placement_text(record))}"])
            if memory := placement_memory(record):
                lines.append(f"- {_md(memory)}")
            lines.append("")
    if summary.unselected:
        names = ", ".join(f"{name} ({check_id})" for check_id, name in summary.unselected)
        lines.extend(["### Not selected", "", _md(names), "", _md_hint(unselected_hint(summary)), ""])
    if files := report_files(summary):
        lines.extend(["### Report", ""])
        lines.extend(f"- {label}: {_md(value)}" for label, value in files)
        lines.append("")
    return lines


def write_summary_md(report: RunReport, path: Path, json_path: Path | None = None, *, html_path: Path | None = None,
                     directory: Path | None = None, task_results: tuple[TaskResult, ...] = ()) -> None:
    """Write a concise summary suitable for GitHub step summaries and comments.

    ``json_path`` and ``html_path`` are the report files actually written or read (HTML only when written);
    ``directory`` is the run directory, by default the one holding ``json_path``."""
    if directory is None and json_path is not None:
        directory = Path(json_path).parent
    summary = build_run_summary(report, json_path=json_path, html_path=html_path, directory=directory,
                                task_results=task_results)
    lines = _bounded(_md_lines(summary), _report_location(summary))
    text = "\n".join(lines)
    if task_results and len(text.encode("utf-8")) > STEP_SUMMARY_LIMIT_BYTES:
        raise ValueError("Markdown summary too large. Supply fewer --task-result entries.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
