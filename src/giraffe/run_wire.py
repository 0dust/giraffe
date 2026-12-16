"""The run report wire: the JSON the UI's run endpoints return.

`GET /api/runs/{id}` and `GET /api/runs/{id}/performance` are built here, from
saved files and (for an owned run) the live job snapshot. The exported
report.html embeds the same values, so the UI and the export cannot drift.
Callers read and cache files; these functions only shape values.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Callable

from fastapi import HTTPException

from giraffe import states, storage
from giraffe.answer_changes import CHANGED, METHOD, REASONS
from giraffe.baselines import RUN_IDENTIFIER
from giraffe.conditions import condition_aggregate
from giraffe.models import PrefillEvidence, RequestRecord, RunReport, known_request_counts, report_schema_error, unavailable_request_counts
from giraffe.reporting import (answer_change_totals_for_display, comparison_summary, comparison_target_for_display,
                               safe_answer_change_counts, scenario_measurements)
from giraffe.resources import public_host_memory
from giraffe.scale_down_control import read_status
from giraffe.server_errors import server_error_lines, server_error_text
from giraffe.stop_cause import stop_kind_of, stopping_fields
from giraffe.summary_model import headline_detail, prefill_for_display, response_warning_summary, run_headline
from giraffe.storage import (NO_RECOVERY, ForeignReport, ReportFacts, ReportUnreadableError, is_link,
                             journal_intact, open_run_file, read_metadata, report_facts,
                             run_recovery as storage_run_recovery, run_size)

# Request fields the compact report list keeps; full records are fetched on demand.
COMPACT_REQUEST_FIELDS = frozenset({
    "id", "target", "fixture_id", "scenario", "condition_id", "check_ids", "status",
    "valid", "score", "elapsed_ms", "first_output_ms", "max_stream_gap_ms", "dispatch_ms", "completed_ms",
    "started_at", "completed_at", "intentional", "http_status", "error", "error_code", "score_message",
    "output_chars", "stream", "finish_reason", "response_warnings", "input_tokens", "output_tokens", "evaluation_error",
    "requested_input_tokens", "requested_output_tokens", "input_chars", "requested_max_tokens",
    "traffic_rate_rps", "traffic_class", "arrival_elapsed_ms", "arrival_first_output_ms",
    "load_point", "workload"})
# Run metadata written after report.json is final (cleanup, keep, size, memory of
# the export itself, warnings about later files). A stable detail leaves it out.
VOLATILE_METADATA = ("error", "error_id", "resources", "auto_cleanup", "activity")


def _read_object(path: Path) -> dict:
    with os.fdopen(open_run_file(path), encoding="utf-8") as stream:
        value = json.loads(stream.read())
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def public_progress(event: dict) -> dict:
    """Expose accounting only through one validated request_counts object."""
    event = {key: value for key, value in event.items() if key not in {
        "performance", "budget_used", "sent", "budget_exempt", "attempted", "dropped_offers"}}
    if "request_counts" in event:
        counts = known_request_counts(event["request_counts"]) or unavailable_request_counts(event["request_counts"])
        if counts is None:
            event.pop("request_counts")
        else:
            event["request_counts"] = counts
    return event


def incomplete_counts(counts: dict | None) -> dict | None:
    """An interrupted run's live counts stay the best known numbers but are never complete (copy, never mutate)."""
    return {**counts, "complete": False} if counts is not None and counts.get("complete") is True else counts


def counts_for_state(state: str | None, counts: dict | None) -> dict | None:
    """The only rule tying counts to a run state: an interrupted run's counts are never complete."""
    return incomplete_counts(counts) if state == states.RUN_INTERRUPTED else counts


def with_state_counts(record: dict, state: str | None) -> dict:
    """Copy of a job/metadata record whose every stored count copy matches ``state``.

    Callers pass the state the record is about to be stored or published with,
    never a state the record held before a transition.
    """
    record = dict(record)
    if record.get("request_counts") is not None:
        record["request_counts"] = counts_for_state(state, record["request_counts"])
    if isinstance(record.get("progress"), dict) and record["progress"].get("request_counts") is not None:
        record["progress"] = {**record["progress"],
                              "request_counts": counts_for_state(state, record["progress"]["request_counts"])}
    return record


def remember_request_counts(job: dict, counts: dict | None) -> None:
    """Keep the latest known snapshot independently of replaceable progress."""
    if counts is not None and counts["available"] is True:
        job["request_counts"] = counts_for_state(job.get("state"), counts)


def progress_snapshot(job: dict) -> dict:
    progress = dict(job.get("progress", {}))
    if job.get("request_counts") is not None:
        progress["request_counts"] = job["request_counts"]
    if progress.get("request_counts") is not None:
        progress["request_counts"] = counts_for_state(job.get("state"), progress["request_counts"])
    return progress


def job_stop(job: dict) -> dict:
    """Initialize announced fields for new and reconstructed jobs alike."""
    return job.setdefault("stop", {key: job.get("meta", {}).get(key) for key in stopping_fields(None)})


def public_metadata(value: dict) -> dict:
    """Saved `.web.json` as the wire shows it."""
    if isinstance(value.get("progress"), dict):
        value["progress"] = public_progress(value["progress"])
        remember_request_counts(value, value["progress"].get("request_counts"))
    if isinstance(value.get("events"), list):
        value["events"] = [{key: child for key, child in public_progress(event).items()
                            if key != "request_counts"} for event in value["events"]]
    return value


def public_summary(value: dict) -> dict:
    """A saved summary.json (report could not be saved) as the wire shows it."""
    value["request_counts"] = (known_request_counts(value.get("request_counts"))
                               or unavailable_request_counts(value.get("request_counts")))
    return value


def merged_condition_rows(planned: list[dict], observed: list[dict], *, terminal=False, reason=None) -> list[dict]:
    """Keep configured cell order through completion; evidence owns verdicts."""
    rows = {(row.get("target"), (row.get("condition") or {}).get("id")): row for row in planned}
    for observed_row in observed:
        key = (observed_row.get("target"), (observed_row.get("condition") or {}).get("id"))
        prior = rows.get(key, {})
        row = {**prior, **observed_row}
        if (key[1] != "gateway_access" and prior.get("planned") is not None
                and (row.get("planned") is None or row["planned"] < prior["planned"])):
            row.update(planned=prior["planned"], planned_kind=prior["planned_kind"])
        rows[key] = row
    result = []
    for row in rows.values():
        lifecycle = row.get("status") if row.get("status") in states.CONDITION_LIFECYCLE else row.get("lifecycle_status", row.get("status"))
        row = {**row, "status": lifecycle}
        if terminal and lifecycle in states.CONDITION_UNFINISHED:
            row.update(status="finished", running=0,
                       reason=reason or "Work was not completed before the run ended.")
            # A stale running aggregate is never a terminal passing verdict.
            row.pop("aggregate_status", None)
        verdict = {states.CONDITION_AGGREGATE_PASSED: "pass", states.CONDITION_AGGREGATE_FAILED: "fail"}.get(
            row.get("aggregate_status"), row.get("aggregate_status"))
        result.append(condition_aggregate(row, verdict=verdict))
    return result


def public_request_record(record: RequestRecord) -> dict:
    """Full request evidence for the browser and the portable report."""
    return record.model_dump(mode="json", exclude={"prefill_prompt_counts", "prefill_build", "prefill_build_sha256"})


def _public_answer_changes(value, current_ids: set[str], seen: set[str]) -> dict | None:
    totals = answer_change_totals_for_display(value)
    if totals is None:
        return None
    sides = ("baseline", "current")
    max_repeats = max(totals["scorable"].values())
    reasons = value["unmatched"].get("reasons")
    totals["unmatched"]["reasons"] = ({
        reason: counts for reason in REASONS
        if (counts := safe_answer_change_counts(reasons.get(reason), sides)) is not None
    } if isinstance(reasons, dict) else {})
    changes = {direction: [] for direction in CHANGED}
    entries = value.get("changes")
    if isinstance(entries, dict):
        for direction, projected in changes.items():
            candidates = entries.get(direction)
            if not isinstance(candidates, list):
                continue
            for candidate in candidates:
                if len(projected) >= totals["counts"][direction]:
                    break
                if not isinstance(candidate, dict):
                    continue
                before, after, repeats = (candidate.get(key) for key in ("baseline", "current", "repeats"))
                if not isinstance(before, dict) or not isinstance(after, dict):
                    continue
                baseline_id, current_id = before.get("request_id"), after.get("request_id")
                if (not isinstance(baseline_id, str) or not RUN_IDENTIFIER.fullmatch(baseline_id)
                        or not isinstance(current_id, str) or not RUN_IDENTIFIER.fullmatch(current_id)
                        or current_id not in current_ids or current_id in seen
                        or type(repeats) is not int or not 0 < repeats <= max_repeats):
                    continue
                seen.add(current_id)
                projected.append({"baseline_id": baseline_id, "current_id": current_id, "repeats": repeats})
    result = {**totals, "changes": changes}
    if value.get("method") == METHOD:
        result["method"] = METHOD
    return result


def api_report(report: RunReport) -> dict:
    """The saved report as the wire shows it: dispatch/condition metadata, compact requests."""
    result = report.model_dump(mode="json", exclude={
        "requests": True, "baseline": {"targets": {"__all__": {"answer_changes"}}},
    })
    if (baseline := result.get("baseline")) and baseline.get("targets"):
        saved_targets = report.baseline["targets"]
        current_ids = defaultdict(set)
        seen = set()
        if any("answer_changes" in target for target in saved_targets):
            for request in report.requests:
                current_ids[request.target].add(request.id)
        for index, target in enumerate(baseline["targets"]):
            target = comparison_target_for_display(target)
            if changes := _public_answer_changes(saved_targets[index].get("answer_changes"),
                                                current_ids.get(target.get("target"), set()), seen):
                target["answer_changes"] = changes
            baseline["targets"][index] = target
    prefill = prefill_for_display(report)
    for check in result["checks"]:
        if check["id"] == "prefill" and check["target"] in prefill:
            check["metrics"]["prefill"], check["summary"] = prefill[check["target"]]
    targets = result["observations"].get("targets")
    if isinstance(targets, dict):
        for observation in targets.values():
            if isinstance(observation, dict) and "host_memory" in observation:
                observation["host_memory"] = public_host_memory(observation["host_memory"])
    result["finding"] = {"headline": run_headline(report), "detail": headline_detail(report)}
    if warnings := response_warning_summary(report):
        result["response_warning_summary"] = warnings
    result["comparison_summary"] = comparison_summary(report)
    result["scenario_measurements"] = scenario_measurements(report)
    counts = (known_request_counts(report.observations.get("request_counts"))
              or unavailable_request_counts(report.observations.get("request_counts")))
    if counts is None:
        result["observations"].pop("request_counts", None)
    else:
        result["observations"]["request_counts"] = counts
    # The same derivation and lines as the terminal summary (server_errors.py); absent when there are none.
    if groups := server_error_lines(report):
        result["server_errors"] = {target: {**group, "lines": server_error_text(group)} for target, group in groups.items()}
    result.update(request_counts=counts, requests_compact=True,
                  requests=[{**row.model_dump(mode="json", include=COMPACT_REQUEST_FIELDS, exclude_defaults=True),
                             # Standalone exports retain timing for requests outside the full-record cap.
                             **({"prefill": row.prefill.measurements()} if row.prefill and PrefillEvidence.request_is_eligible(
                                 status=row.status, http_status=row.http_status,
                                 identity=row.identity, scenario=row.scenario) else {}),
                             "valid": row.valid, **({"sent": False} if row.sent is False else {}),
                             "elapsed_ms": row.elapsed_ms, "output_chars": row.output_chars,
                             "generation_tokens_per_second": row.generation_tokens_per_second}
                            for row in report.requests])
    return result


def _journal_present(directory: Path) -> bool:
    try:
        return journal_intact(directory)
    except OSError:
        return True  # unreadable now: never shown as given up, and the summary does not take over


def run_recovery(directory: Path, meta: dict, *, report_available: bool | None,
                 active_id: str | None = None) -> dict:
    """The recovery object of ``meta``, the one metadata snapshot a response was built from.

    ``report_available`` True when the caller already validated a complete report, else None
    (``storage.run_recovery`` checks report.json itself)."""
    return storage_run_recovery(directory, meta, active_id=active_id,
                                **({"report": True} if report_available else {}))


def _scale_down_control(directory: Path, state: str, persisted: dict | None, summary: dict | None,
                        meta: dict) -> dict | None:
    try:
        candidate = read_status(directory)
    except (OSError, ValueError, UnicodeError):
        return None  # A missing, partial or unsafe standalone status is unavailable.
    expected_run = (persisted or summary or {}).get("run_id") or meta.get("run_id")
    config = meta.get("config") or (persisted or {}).get("manifest", {}).get("config", {})
    expected_target = (config.get("scale_down") or {}).get("target")
    if (all(isinstance(candidate.get(key), str) and 0 < len(candidate[key]) <= 256
            for key in ("run_id", "target", "nonce", "phase"))
            and (expected_run is None or candidate["run_id"] == expected_run)
            and (expected_target is None or candidate["target"] == expected_target)
            and (state in states.RUN_IN_PROGRESS_STATES or candidate["phase"] == "finished")):
        return {key: candidate.get(key) for key in ("run_id", "target", "nonce", "phase", "acknowledgment")}
    return None


def run_detail(directory: Path | None, identifier: str, *, metadata: Callable[[], dict], listing: bool,
               snapshot: dict | None, journal_after: int | None,
               read_api_report: Callable[[Path], dict], read_listing_report: Callable[[Path], dict | None],
               read_summary: Callable[[Path], dict], journal_live_state: Callable[[Path, int | None], dict],
               journal_stop_fields: Callable[[Path], dict], recovery: Callable[..., dict],
               stable: bool = False, report_path: Path | None = None, report_content: bool = True) -> dict:
    """`GET /api/runs/{id}`. `stable` omits state that can change after report.json is final.

    ``report_content=False``: the detail without the report body (events), so an
    unchanged report.json is only read through the per-revision summaries (C2).

    Without a `directory` the run is the report file `report_path` alone: no run folder file is read.
    """
    # Check journal existence before report/summary reads so concurrent
    # recovery (which writes report.json then removes evidence.jsonl) cannot
    # produce a snapshot with neither report nor journal.
    journal_present = directory is not None and _journal_present(directory)
    meta = metadata()
    recovery_meta = meta
    if stable:
        meta = {key: value for key, value in meta.items() if key not in VOLATILE_METADATA}
    report_path = report_path or directory / "report.json"
    summary_path = directory / "summary.json" if directory is not None else None
    summary = None
    summary_present = summary_path is not None and summary_path.is_file()
    report_valid = False
    if summary_present and report_path.is_file() and not is_link(report_path):
        # A valid report.json outranks a stale summary.json, as in derivation (F14).
        with contextlib.suppress(ReportUnreadableError):
            report_valid = isinstance(report_facts(report_path), ReportFacts)
    if summary_present and not is_link(summary_path) and not report_valid:
        try:
            summary = deepcopy(read_summary(summary_path))
            # An intact journal of a run with its own metadata is still recoverable (F14).
            if not journal_present or not meta:
                meta = {**meta, "state": states.RUN_ERROR, "error": summary.get("error") or meta.get("error")
                        or "The report could not be saved. Only check summaries are available."}
        except (OSError, ValueError):
            pass
    if not meta and not report_path.is_file():
        raise HTTPException(404, "Unknown run")
    persisted, unsupported = None, False
    if report_path.is_file() and summary is None:
        try:
            if listing or not report_content:
                if not listing:
                    # Events need detail's schema verdict before the compact reader can
                    # interpret fields that may be malformed or belong to a foreign schema.
                    facts = report_facts(report_path)
                    if isinstance(facts, ForeignReport):
                        raise HTTPException(410, facts.message)
                    if facts is None:
                        raise HTTPException(404, "Saved report is unreadable")
                persisted = read_listing_report(report_path)
                if persisted is None:
                    raise HTTPException(404, "Saved report is unreadable")
                if "schema_version" in persisted and (schema := report_schema_error(persisted["schema_version"])):
                    raise HTTPException(410, schema)
                if not listing:
                    persisted = dict(persisted)  # detail adds conditions to this cached summary
            else:
                persisted = dict(read_api_report(report_path))
        except (HTTPException, OSError) as exc:
            # Missing, or unreadable for this request only (a transient error is never cached).
            persisted = None
            unsupported = isinstance(exc, HTTPException) and exc.status_code == 410
            error = exc.detail if unsupported else "Saved report is unreadable."
            meta = {**meta, "state": states.RUN_ERROR, "error": error}
    snapshot = snapshot or {}
    live = snapshot if snapshot.get("id") == identifier else {}
    state = live.get("state", meta.get("state", states.RUN_COMPLETED))
    control = live.get("scale_down_control", meta.get("scale_down_control"))
    if control is None and not live and not listing and directory is not None:
        control = _scale_down_control(directory, state, persisted, summary, meta)
    condition_rows = list(live["conditions"].values()) if live.get("conditions") else meta.get("conditions", [])
    if not listing:
        condition_rows = merged_condition_rows(condition_rows, (persisted or {}).get("conditions", []),
            terminal=state not in states.RUN_IN_PROGRESS_STATES,
            reason=(persisted or {}).get("abort_reason") or meta.get("error"))
        if persisted is not None:
            persisted["conditions"] = condition_rows
    if summary and meta.get("error_id") and meta.get("error") and meta["error_id"] not in meta["error"]:
        meta = {**meta, "error": meta["error"] + f' [error {meta["error_id"]}]'}
    timeout_warnings = list(live["live_timeout_warnings"].values()) if "live_timeout_warnings" in live else meta.get("live_timeout_warnings", [])
    journal = {}
    if not live and state in states.RUN_IN_PROGRESS_STATES:
        if not listing:
            journal = journal_live_state(directory, journal_after)
            timeout_warnings = journal.get("timeout_warnings") or timeout_warnings
        elif persisted is None and summary is None and ("stop_kind" not in meta or "abort_reason" not in meta):
            journal = journal_stop_fields(directory)
    request_feed = live or journal
    if persisted is not None:
        stop_kind = persisted.get("stop_kind") if listing or not report_content else stop_kind_of(persisted)
        abort_reason = persisted.get("abort_reason")
    elif summary is not None:
        stop_kind = summary.get("stop_kind")
        abort_reason = summary.get("abort_reason")
    elif live:
        stop_kind = job_stop(live)["stop_kind"]
        abort_reason = job_stop(live)["abort_reason"]
    else:
        stop_kind = meta.get("stop_kind", journal.get("stop_kind"))
        abort_reason = meta.get("abort_reason", journal.get("abort_reason"))
    progress = progress_snapshot({**meta, "state": state})
    progress.update(progress_snapshot({**journal, "state": state}))
    if live:
        progress = progress_snapshot(live)
    if persisted is not None:
        # A report saved just before an interrupted export holds complete counts;
        # every copy in this response belongs to the state it is published with.
        persisted = with_state_counts(persisted, state)
        if isinstance(persisted.get("observations"), dict):
            persisted["observations"] = with_state_counts(persisted["observations"], state)
    # One derivation for every surface: the finalized report's validated counts
    # when present, else the summary, else the metadata/journal/live snapshot.
    sources = ((persisted or {}).get("observations", {}).get("request_counts"),
               (persisted or {}).get("request_counts"),
               (summary or {}).get("request_counts"),
               progress.get("request_counts"))
    counts = next((value for value in sources if value is not None and value["available"] is True),
                  next((value for value in sources if value is not None), None))
    if counts is not None:
        progress = {**progress, "request_counts": counts_for_state(state, counts)}
    # Recovery comes from the same metadata snapshot as the run state (never a second read).
    recovery_object = (dict(NO_RECOVERY) if directory is None or not journal_present else
                       recovery(directory, recovery_meta,
                                report_available=True if report_content and not listing
                                and (persisted is not None or unsupported) else None))
    activity = (storage.run_activity(directory, meta)
                if directory is not None and not stable and not live and state in states.RUN_OWNED_STATES else None)
    detail = {"id": identifier, "state": state, "activity": activity,
            **({"journal_reset": journal.get("reset", False), "journal_idle": journal.get("idle", True)}
               if journal_after is not None else {}),
            "timeout_warnings": timeout_warnings,
            "abort_reason": abort_reason,
            "stop_kind": stop_kind,
            "error": meta.get("error"), "error_id": meta.get("error_id"),
            "seq": request_feed.get("seq", meta.get("seq", 0)),
            "progress": progress,
            "scale_down_control": control,
            "events": live.get("events", meta.get("events", [])),
            "live_preparations": list(live["live_preparations"].values()) if "live_preparations" in live else meta.get("live_preparations", []),
            "live_requests": list(request_feed.get("requests", {}).values()),
            "live_request_summary": request_feed.get("live_request_summary", meta.get("live_request_summary", {})),
            "live_request_count": request_feed.get("live_request_count", meta.get("live_request_count", 0)),
            "live_conditions": condition_rows,
            "live_checks": list(live.get("checks", {}).values()),
            "stoppable": bool(live) and state in states.RUN_OWNED_STATES,
            "terminal": state in states.RUN_TERMINAL_STATES,
            "recovery": recovery_object,
            "recoverable": recovery_object["state"] in states.RECOVERY_ACTIVE_STATES,
            "phases": live.get("phases", meta.get("phases", [])),
            "config": meta.get("config") or (persisted or {}).get("manifest", {}).get("config") or journal.get("config", {}),
            "baseline_id": ((persisted or {}).get("baseline") or {}).get("saved_baseline_id", meta.get("baseline_id")),
            "report": persisted, "summary": summary,
            "resources": meta.get("resources", {}), "auto_cleanup": meta.get("auto_cleanup"),
            **({} if stable or directory is None else
               {"bytes": run_size(directory), "kept": (directory / ".keep").is_file()}),
            "started_at": (persisted or summary or {}).get("started_at", meta.get("started_at")),
            "finished_at": (persisted or summary or {}).get("finished_at", meta.get("finished_at"))}
    if stable:
        for key in VOLATILE_METADATA:
            detail.pop(key, None)
    return detail


def saved_run_detail(directory: Path | None, report: RunReport, *, stable: bool = False,
                     report_path: Path | None = None) -> dict:
    """`GET /api/runs/{id}` for a saved run that no server owns, from its files.

    `report` is the parsed report.json of `directory`. With `stable`, the value
    leaves out what can change after report.json is final (see VOLATILE_METADATA).
    Without a `directory`, `report_path` is a report file on its own: the detail
    comes from that file alone, nothing beside it is read, and what it lacks is absent.
    """
    if directory is None:
        return run_detail(None, report.run_id, metadata=dict, listing=False, snapshot=None, journal_after=None,
                          read_api_report=lambda path: api_report(report), read_listing_report=_unused,
                          read_summary=_unused, journal_live_state=_unused, journal_stop_fields=_unused,
                          recovery=_unused, stable=stable, report_path=Path(report_path))
    directory = Path(directory)
    meta = public_metadata(read_metadata(directory))

    def unavailable(*args, **kwargs):
        raise AssertionError("listing, summary and journal reads are not used for a saved report")


    return run_detail(directory, directory.name, metadata=lambda: meta, listing=False, snapshot=None,
                      journal_after=None, read_api_report=lambda path: api_report(report),
                      read_listing_report=unavailable, read_summary=lambda path: public_summary(_read_object(path)),
                      journal_live_state=lambda *args: {}, journal_stop_fields=unavailable,
                      recovery=run_recovery, stable=stable, report_path=report_path)


def _unused(*args, **kwargs):
    raise AssertionError("a report file on its own has no run folder to read")


def saved_performance(report: RunReport, target: str | None = None, window: str | None = None) -> dict:
    """`GET /api/runs/{id}/performance` for a saved report (raises ValueError for unknown selections)."""
    from giraffe.performance import build_performance

    return build_performance(report, target=target, window=window)
