"""Self-contained exported run report: the UI run view plus an embedded payload.

The page is the same run-view module the local UI uses (no second renderer).
Python only gathers data: the run detail wire, the performance selections the
view can request, the request records the view opens without paging, the check
catalog, and the commands for the next run. Nothing on the page loads from the
network; a strict CSP allows inline styles and `data:` modules only.

Rendering only: report_html.py owns writing report.html for a run folder.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import hashlib
import html
import io
import json
import re
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from giraffe import __version__, run_wire, states
from giraffe.caps import DEFAULT_HTML_REQUEST_DETAILS
from giraffe.conditions import REQUEST_STATUS_ALIASES, REQUEST_STATUS_FILTERS, ConditionRequestIndex
from giraffe import handoff
from giraffe.models import CATALOGUE_NAMES, RunConfig, RunReport, SavedConfig
from giraffe.report_html import HTML_RUN_ID_META
from giraffe.reporting import check_timing_violation_ids, reproduction_export
from giraffe.summary_model import headline_detail, run_headline
from giraffe.summary_text import check_status_label, comparison_verdict_label

STATIC = Path(__file__).with_name("static")
CSP = ("default-src 'none'; style-src 'unsafe-inline'; font-src data:; img-src data:; "
       "script-src 'unsafe-inline' data:")
# Marks a report.html written by this exporter, with the report.json it was rendered from.
EXPORT_FORMAT = "3"
# Inline answers show at most three requests per check; embed a margin above it.
FINDING_RECORDS_PER_CHECK = 10
# Window selections embedded per target; the old report's window catalog showed the same 50.
EMBEDDED_WINDOWS_PER_TARGET = 50
WINDOW_NOT_EMBEDDED = "This window is not embedded in the exported report. Open the run in giraffe ui to see it."
_ESCAPES = {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026", " ": "\\u2028", " ": "\\u2029"}
_SOURCE_META = re.compile(r'<meta name="giraffe-export" content="([^"]*)" data-report-sha256="([0-9a-f]{64})" '
                          r'data-run-dir="([^"]*)">')


def script_json(value: Any) -> str:
    """JSON that cannot close or comment out its `<script>` element."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return re.sub("[<>&  ]", lambda match: _ESCAPES[match.group()], text)


def display_path(path: Path | str) -> str:
    """A shell word for a path: `~/` for the user's home (so no username is embedded), quoted otherwise."""
    path = Path(path).resolve()
    try:
        relative = path.relative_to(Path.home().resolve())
    except ValueError:
        return handoff.shell_word(str(path))
    if handoff.POWERSHELL:
        return "$HOME" if not relative.parts else f"(Join-Path -Path $HOME -ChildPath {handoff.powershell_literal(str(relative))})"
    return "~" if not relative.parts else "~/" + handoff.shell_word(relative.as_posix())


@lru_cache(maxsize=1)
def _assets() -> tuple[str, str, str]:
    """Inline stylesheet (fonts as data URLs) and the two modules as data URLs."""
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    def font(match: re.Match) -> str:
        path = STATIC / match.group(2).lstrip("/").removeprefix("static/")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"url(data:font/woff2;base64,{data})"

    css = re.sub(r"""url\((['"]?)([^'")]+\.woff2)\1\)""", font, css)
    modules = tuple("data:text/javascript;base64," + base64.b64encode(
        (STATIC / name).read_bytes()).decode("ascii") for name in ("run-view.mjs", "report-view.mjs"))
    return css, *modules


@lru_cache(maxsize=1)
def _renderer_version() -> str:
    """Identify the UI assets and derived measurements embedded in a cached report."""
    from giraffe.performance import PERFORMANCE_SCHEMA

    digest = hashlib.sha256(f"performance:{PERFORMANCE_SCHEMA}\0".encode("ascii"))
    for asset in _assets():
        digest.update(asset.encode("utf-8"))
        digest.update(b"\0")
    return f"{EXPORT_FORMAT}-{digest.hexdigest()}"


def performance_selections(report: RunReport) -> dict:
    """The Performance tab's selections, each the `/api/runs/{id}/performance` value.

    Every target's default selection is embedded, with its default window and its
    first EMBEDDED_WINDOWS_PER_TARGET windows and every window their advice names; other
    windows are listed as not embedded.
    The dispatch-ordered request series is shared by every selection of a target,
    as on the wire, so it is stored once per target; identical selections are
    stored once.
    """
    values: list[dict] = []
    seen: dict[str, int] = {}
    keys: dict[str, int] = {}
    series: dict[str, Any] = {}
    errors: dict[str, str] = {}
    measured: dict = {}

    def add(key: str, target: str | None, window: str | None) -> dict | None:
        try:
            value = run_wire.saved_performance(report, target=target, window=window, measured=measured)
        except ValueError as error:
            errors[key] = str(error)
            return None
        for entry in value.get("targets", []):
            series.setdefault(entry["target"], entry.get("request_series"))
            entry.pop("request_series", None)
        text = json.dumps(value, sort_keys=True, allow_nan=False)
        if text not in seen:
            seen[text] = len(values)
            values.append(value)
        keys[key] = seen[text]
        return value

    default = add("|", None, None)
    for available in (default or {}).get("available_targets", []):
        name = available["target"]
        selected = add(f"{name}|", name, None)
        for entry in (selected or {}).get("targets", []):
            windows = [item["id"] for item in entry.get("windows", [])]
            wanted = [wid for index, wid in enumerate(windows)
                      if index < EMBEDDED_WINDOWS_PER_TARGET or wid == entry.get("default_window")]
            for wid in wanted:  # Grows: advice in an embedded window must lead to an embedded window.
                value = add(f"{name}|{wid}", name, wid)
                for shown in (value or {}).get("targets", []):
                    for row in shown["summaries"][wid]["metrics"].values():
                        if row.get("action_window") and row["action_window"] not in wanted:
                            wanted.append(row["action_window"])
            for wid in windows:
                if wid not in wanted:
                    errors[f"{name}|{wid}"] = WINDOW_NOT_EMBEDDED
    return {"values": values, "keys": keys, "series": series, "errors": errors}


def _evidence_order(report: RunReport) -> list:
    evidence = {rid for check in report.checks if check.status in states.PROBLEM_STATUSES
                for rid in check.evidence_ids}
    timing = {rid for check in report.checks if check.status == "fail"
              for rid in check_timing_violation_ids(check)}
    evidence |= timing
    # The same "failures first" order the request-detail list always used.
    return sorted(report.requests, key=lambda r: (
        r.id not in evidence,
        not (r.score is False or r.status in {"failed", "timeout"} or r.evaluation_error or r.id in timing)))


def embedded_request_ids(report: RunReport) -> list[str]:
    """Full records the view opens without paging: inline answers and first failures.

    Embed each check's chosen example when present, then its evidence in
    failing-first order. Inline answers show at most three requests per check.
    The total is bounded by the checks in the run, never by its request count.
    """
    by_id = {record.id: record for record in report.requests}
    chosen: dict[str, None] = {}
    for check in report.checks:
        if check.status == "pass" or check.id == "baseline":
            continue
        ids = list(dict.fromkeys([*check.evidence_ids, *sorted(check_timing_violation_ids(check))]))
        records = [by_id[rid] for rid in ids if rid in by_id]
        example_id = (check.metrics.get("near_limit_miss_example") or {}).get("request_id")
        records.sort(key=lambda r: (
            r.id != example_id,
            -2 if r.score is False else -1 if (
                r.evaluation_error or r.valid is False or r.status in {"failed", "timeout"}) else 0))
        for record in records[:FINDING_RECORDS_PER_CHECK]:
            chosen[record.id] = None
    for record in _evidence_order(report)[:DEFAULT_HTML_REQUEST_DETAILS]:
        chosen[record.id] = None
    return list(chosen)


def condition_pages(report: RunReport, detail: dict) -> dict:
    """Every condition's complete request list, with the status rules the page applies.

    Summaries are the run detail's merged condition rows, exactly as the view shows them.
    """
    index = ConditionRequestIndex.from_report(report)
    for summary in (detail.get("report") or {}).get("conditions", []):
        index.summary({**summary, "status": summary["lifecycle_status"]})
    pages = []
    for target, condition_id in sorted(index.summaries.keys() | index.slots.keys(), key=lambda key: (str(key[0]), key[1])):
        whole = index.all_rows(condition_id, target=target)
        pages.append({key: whole[key] for key in ("condition_id", "target", "rows", "totals", "number_width",
                                                   "placeholder_rows", "aggregate")})
    return {"status_aliases": REQUEST_STATUS_ALIASES, "status_filters": list(REQUEST_STATUS_FILTERS), "pages": pages}


def _run_command(mode: str) -> argparse.ArgumentParser:
    from giraffe.cli_parser import parser

    return parser()._subparsers._group_actions[0].choices["cold-start" if mode == "cold-start" else "run"]


def _parse(arguments: list[str], mode: str, restart_target: str | None) -> argparse.Namespace:
    from giraffe.cli_parser import parser

    command = ["cold-start", "--restart", restart_target] if mode == "cold-start" else ["run"]
    return parser().parse_args(command + arguments)


# A saved run keeps no image data, so its command needs the file the images came from.
ORIGINAL_QUESTIONS_FLAG = "--request-pack <questions-file>"


def _configured(arguments: list[str], mode: str, restart_target: str | None, *, saved: dict | None = None,
                config_type: type[RunConfig] = RunConfig) -> RunConfig:
    from giraffe.cli_parser import configuration

    # Messages are for an interactive run, not for building a command.
    with contextlib.redirect_stderr(io.StringIO()):
        return configuration(_parse(arguments, mode, restart_target), saved=saved, config_type=config_type)


def _flag(value: Any) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def flags_command(config: RunConfig, *, mode: str = "normal", restart_target: str | None = None) -> list[str] | None:
    """Flags that rebuild exactly this configuration, or None when only a config file can.

    Each differing setting maps to the run command's own flag for it (by argparse
    destination), and the result is verified by parsing the flags again.
    """
    from giraffe.cli_parser import FIELD_DESTINATIONS, UNSET_FLAGS

    if len(config.targets) != 1:
        return None
    target = config.targets[0]
    base = ["--url", target.url, "--model", target.model]
    if target.api_key_env:
        base += ["--api-key-env", target.api_key_env]
    checks = ["--checks", ",".join(config.checks)]
    try:
        plain = _configured(base + checks, mode, restart_target)
    except (ValueError, ValidationError, SystemExit):
        return None
    actions = {action.dest: action for action in _run_command(mode)._actions if action.option_strings}
    unset = {field: dest for dest, field in UNSET_FLAGS.items()}
    wanted, current = config.model_dump(mode="json"), plain.model_dump(mode="json")
    differing = [(field, wanted.get(field)) for field in wanted if field not in {"checks", "targets", "limits"}
                 and wanted.get(field) != current.get(field)]
    differing += [(field, value) for field, value in (wanted.get("limits") or {}).items()
                  if value != (current.get("limits") or {}).get(field)]
    flags = list(base)
    for field, value in differing:
        action = actions.get(FIELD_DESTINATIONS.get(field, field))
        if value is None:
            if field not in unset:
                return None
            flags.append(actions[unset[field]].option_strings[0])
        elif action is None or isinstance(value, (list, dict)):
            return None
        elif isinstance(action, argparse._StoreFalseAction) and value is False:
            flags.append(action.option_strings[0])
        elif isinstance(action, argparse._StoreTrueAction) and value is True:
            flags.append(action.option_strings[0])
        elif isinstance(action, argparse._StoreAction):
            flags += [action.option_strings[0], _flag(value)]
        else:
            return None
    try:
        rebuilt = _configured(flags + checks, mode, restart_target)
    except (ValueError, ValidationError, SystemExit):
        return None
    return flags if rebuilt.model_dump(mode="json") == wanted else None


def _first_sentence(text: str) -> str:
    text = " ".join(str(text).split())
    match = re.match(r"(.+?[.!?])(\s|$)", text)
    return match.group(1) if match else text + "."


def _with_check_titles(text: str) -> str:
    """A validator message with each check id it names replaced by the check's catalogue title.

    Ids are matched where they cannot be ordinary words: snake_case ids anywhere,
    and any id as the message's first word (the validators' subject).
    """
    def title(match: re.Match) -> str:
        word = match.group(0)
        named = "_" in word or match.start() == 0
        return CATALOGUE_NAMES[word] if named and word in CATALOGUE_NAMES else word
    return re.sub(r"\b[a-z][a-z0-9_]*\b", title, text)


def _check_blockers(saved: dict, checks: list[str], catalog: list[str], mode: str, restart_target: str | None,
                    source: Path) -> dict[str, str | None]:
    """For each catalog check: None when `--from` with it added validates, else the validator's reason."""
    from giraffe.configuration_errors import configuration_errors

    result: dict[str, str | None] = {}
    for check in catalog:
        if check in checks:
            result[check] = None
            continue
        try:
            _configured(["--from", str(source), "--checks", ",".join([*checks, check])], mode, restart_target,
                        saved=saved, config_type=SavedConfig)
        except ValidationError as error:
            items = error.errors(include_input=False, include_url=False)
            result[check] = _with_check_titles(_first_sentence(configuration_errors(items, saved)[0]["msg"]))
        except (ValueError, SystemExit) as error:
            result[check] = _with_check_titles(_first_sentence(error))
        else:
            result[check] = None
    return result


def next_run(report: RunReport, directory: Path, catalog: list[str], *, report_file: Path | None = None) -> dict:
    """Commands for Run again / Choose checks for next run; the page only adds checks.

    `from` reruns the saved folder (`giraffe run --from DIR`), or for a named
    report file that file (`--from FILE`, `source_kind` "file"). `portable` is a
    self-contained command: flags when they rebuild the exact configuration,
    otherwise the configuration embedded in a native shell command.
    `needs_questions` is set when the run sent images: `from` then takes the original request pack.
    `needs_settings` names, per catalog check, why `--from` cannot add it.
    """
    saved = report.manifest.get("config") or {}
    restart_target = saved.get("restart_target")
    mode = "cold-start" if restart_target else "normal"
    program = handoff.run_program(restart_target)
    source = report_file or directory
    result: dict[str, Any] = {"mode": mode, "checks": list(saved.get("checks") or []),
                              "run_dir_shell": display_path(directory), "run_dir_name": source.name,
                              "source_shell": display_path(source), "source_kind": "file" if report_file else "folder",
                              "from": f"{program} --from {display_path(source)}",
                              "portable": None, "needs_settings": {}}
    try:
        values = deepcopy(saved)  # Validation must not change the report being exported.
        values.pop("restart_target", None)
        config = SavedConfig.model_validate(values)
    except (ValueError, TypeError):
        return result
    result["checks"] = list(config.checks)
    result["needs_settings"] = _check_blockers(saved, list(config.checks), catalog, mode, restart_target, source)
    if config.request_source == "request_pack" and config.request_pack and config.request_pack.has_images:
        # The saved configuration has no image data, so only the original questions can run again.
        result.update({"from": f"{result['from']} {ORIGINAL_QUESTIONS_FLAG}", "needs_questions": True})
        return result
    flags = flags_command(config, mode=mode, restart_target=restart_target)
    if flags is not None:
        result["portable"] = {"kind": "flags", "command": program + " " + " ".join(map(handoff.shell_word, flags))}
        return result
    values = config.model_dump(mode="json")
    if restart_target:
        values["restart_target"] = restart_target
    if handoff.POWERSHELL:
        before, after = handoff.powershell_config_script(json.dumps(values, ensure_ascii=False, indent=2))
        result["portable"] = {"kind": "powershell-config", "before": before, "after": after,
                              "command": f"{program} --config $giraffeConfig --output-format json"}
        return result
    text = json.dumps(values, indent=2)
    result["portable"] = {"kind": "config", "command": f"{program} --config - --output-format json",
                          "delimiter": handoff.heredoc_delimiter("CONFIG", text), "config": values}
    return result


def check_catalog(report: RunReport) -> dict:
    """What the run view reads from /api/bootstrap (the check catalog) and the referenced baseline."""
    from giraffe.capabilities import capabilities

    values = capabilities()
    checks = [{key: check.get(key) for key in ("id", "title", "description", "optional")}
              for check in values["checks"]]
    baseline = report.baseline or {}
    baselines = []
    if baseline.get("saved_baseline_id"):
        baselines.append({"id": baseline["saved_baseline_id"], "name": baseline.get("saved_baseline_name"),
                          "run_id": (baseline.get("reference") or {}).get("run_id")})
    return {"checks": checks, "suite_version": values.get("suite_version"), "baselines": baselines}


def named_report_file(directory: Path, report_path: Path | None) -> Path | None:
    """The report file a page is exported from when it is not `directory`'s report.json, else None.

    A named file is the only authority for its page: nothing beside it in its folder is read."""
    if report_path is None or Path(report_path).resolve() == (Path(directory) / "report.json").resolve():
        return None
    return Path(report_path)


def export_payload(report: RunReport, directory: Path, *, source_sha256: str, generated_at: str | None = None,
                   report_path: Path | None = None) -> dict:
    """Everything the exported page shows, for the report.json of `directory` or the named report file
    `report_path` (hash `source_sha256`)."""
    directory = Path(directory)
    named = named_report_file(directory, report_path)
    detail = run_wire.saved_run_detail(None if named else directory, report, stable=True, report_path=named)
    by_id = {record.id: record for record in report.requests}
    catalog = check_catalog(report)
    return {"schema": 2, "detail": detail, "performance": performance_selections(report),
            "requests": {rid: run_wire.public_request_record(by_id[rid]) for rid in embedded_request_ids(report)},
            "conditions": condition_pages(report, detail), "catalog": catalog,
            "next_run": next_run(report, directory, [check["id"] for check in catalog["checks"]], report_file=named),
            "reproduction": reproduction_export(report),
            "meta": {"suite_version": __version__,
                     "generated_at": generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "run_dir_name": directory.name, "report_file": (named or directory / "report.json").name,
                     "source": {"report_sha256": source_sha256, "run_dir": display_path(directory)}}}


def packed_payload(payload: dict) -> dict:
    """The payload as gzip + base64 inside a small JSON wrapper (report-view readPayload).

    Performance summaries repeat their metric definitions per window, so a run with
    many windows compresses 7-10x; base64 text can never close its script element.
    """
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"encoding": "gzip+base64", "data": base64.b64encode(gzip.compress(data, 6, mtime=0)).decode("ascii")}


def unpacked_payload(value: dict) -> dict:
    if value.get("encoding") != "gzip+base64":
        return value
    return json.loads(gzip.decompress(base64.b64decode(value["data"])))


def page_source(head: str) -> dict | None:
    """The report.json a saved page was rendered from, read from the start of the page."""
    match = _SOURCE_META.search(head)
    if match is None or match.group(1) != _renderer_version():
        return None
    return {"report_sha256": match.group(2), "run_dir": html.unescape(match.group(3))}


def _noscript(report: RunReport, report_file: str, comparison: dict) -> str:
    """Without JavaScript: the run page's headline (``mainFinding``, as the CLI summary words it), models and run."""
    models = ", ".join(str(t.get("model", "")) for t in (report.manifest.get("config") or {}).get("targets", []))
    evidence = ""
    status = comparison["comparison_status"]
    if status != "absent":
        current = check_status_label(comparison["current_acceptance"])
        previous = comparison["reference"].get("acceptance")
        reference = check_status_label(previous) if previous else "Not recorded"
        evidence = (f'<h2>Baseline comparison: {comparison_verdict_label(status)}</h2>'
                    f'<p>Current acceptance: {html.escape(current)} · Reference acceptance: {html.escape(reference)}</p>')
        if status == "inconclusive":
            evidence += f'<p>{html.escape(comparison["reason"])}</p>'
        evidence += "".join(f'<p>{html.escape(sentence)}</p>' for sentence in comparison.get("load_levels", []))
        if improvement := comparison.get("improvement"):
            evidence += f'<p>{html.escape(improvement)}</p>'
    detail = headline_detail(report)  # check names only: the payload, not this fallback, carries report text
    return (f'<noscript><main class="export-noscript"><h1>{html.escape(run_headline(report))}</h1>'
            + (f'<p>{html.escape(detail)}</p>' if detail else '') +
            f'<p>{html.escape(models)} · run {html.escape(report.run_id)}</p>{evidence}'
            f'<p>Enable JavaScript to read this report. The complete record is in {html.escape(report_file)} '
            'next to this file.</p></main></noscript>')


def _page_title(report: RunReport) -> str:
    """The tab title before the page script runs; the script sets the same from the page headline."""
    models = ", ".join(dict.fromkeys(str(t.get("model")) for t in (report.manifest.get("config") or {}).get("targets", [])
                                     if isinstance(t, dict) and t.get("model")))
    return " · ".join(filter(None, [run_headline(report), models, "Giraffe"]))


def render_report_html(report: RunReport, directory: Path, *, source_sha256: str, generated_at: str | None = None,
                       report_path: Path | None = None) -> str:
    """The standalone page for the report.json of `directory` (or `report_path`), whose bytes hash to `source_sha256`."""
    css, run_view, report_view = _assets()
    payload = export_payload(report, directory, source_sha256=source_sha256, generated_at=generated_at,
                             report_path=report_path)
    imports = script_json({"imports": {"giraffe:run-view": run_view, "giraffe:report-view": report_view}})
    source = payload["meta"]["source"]
    fallback = _noscript(report, payload["meta"]["report_file"], payload["detail"]["report"]["comparison_summary"])
    return ("<!doctype html>\n<html lang=\"en\" data-theme=\"dark\" class=\"exported-report\"><head><meta charset=\"utf-8\">"
            f'<meta name="giraffe-export" content="{_renderer_version()}" data-report-sha256="{source["report_sha256"]}" '
            f'data-run-dir="{html.escape(source["run_dir"], quote=True)}">'
            f'<meta name="{HTML_RUN_ID_META}" content="{html.escape(report.run_id, quote=True)}">'
            f'<meta http-equiv="Content-Security-Policy" content="{html.escape(CSP, quote=True)}">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta name="color-scheme" content="dark">'
            f"<title>{html.escape(_page_title(report))}</title>"
            f"<style>{css}</style>"
            f'<script type="importmap">{imports}</script>'
            f'<script type="application/json" id="giraffe-report">{script_json(packed_payload(payload))}</script>'
            "<script type=\"module\">import {mountReport, readPayload} from 'giraffe:report-view';"
            "mountReport(await readPayload(document.getElementById('giraffe-report').textContent));</script>"
            f"</head><body>{fallback}</body></html>\n")
