"""Follow the evidence journal of a run another process owns, for the web's live views."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import count
import math
import os
from pathlib import Path
import threading

from giraffe import clock

from . import run_wire
from .evidence import open_journal
from .journal import (HeaderLine, InvalidJournalHeader, ProgressLine, RecordLine, RequestCountsLine, StopCauseLine, last_stop_cause,
                      read_lines)
from .stop_cause import cause_of, stopping_fields

MAX_FOLLOWED_JOURNALS = 16
MAX_TIMEOUT_WARNINGS = 16
# Explicit measurement allowlist: journal records can contain full responses.
_REQUEST_FIELDS = frozenset({
    "id", "target", "fixture_id", "scenario", "condition_id", "intentional",
    "status", "valid", "score", "elapsed_ms", "first_output_ms", "check_ids",
    "http_status", "request_timeout_seconds", "termination_reason",
    "termination_limit_seconds", "started_at", "dispatch_ms", "completed_ms",
    "timing_start_ms", "request_body_sent_ms", "timing_schema", "first_token_ms",
    "first_reasoning_ms", "last_output_ms", "stream", "stream_end_ms",
    "answer_reads", "answer_chunks", "answer_chars", "first_read_answer_chars",
    "first_read_output_tokens", "last_read_output_tokens", "read_output_tokens_source",
    "max_stream_gap_ms", "input_tokens", "output_tokens", "completion_tokens",
    "reasoning_tokens", "cached_prompt_tokens", "finish_reason", "tool_call_reply",
    "tool_calls_stripped",
    "input_chars", "requested_max_tokens", "requested_input_tokens", "sent", "service_timing"})


@dataclass
class _Followed:
    """One journal's saved position. Its own lock keeps a long read from delaying other runs."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    position: dict | None = None

    def current(self, info: os.stat_result) -> dict | None:
        """The saved position, unless the file was replaced or truncated."""
        position = self.position
        if position is None or position["identity"] != _identity(info) or info.st_size < position["offset"]:
            return None
        return position


class LiveJournals:
    """Incremental readers of the most recently viewed journals.

    ``metadata`` reads a run's saved metadata. ``track_request`` is the web's bounded
    request window, which runs the server owns also use.
    """

    def __init__(self, metadata: Callable[[Path], dict], track_request: Callable[..., None],
                 slot_invariant_log: tuple):
        self._metadata = metadata
        self._track_request = track_request
        self._slot_invariant_log = slot_invariant_log
        self._runs: OrderedDict[str, _Followed] = OrderedDict()
        self._stops: OrderedDict[str, _Followed] = OrderedDict()
        self._lock = threading.Lock()  # Guards the two maps, never held while reading a journal.
        # Microsecond epoch remains exact in JavaScript numbers. Allocate cursors
        # across journal generations so replacement/reopened files invalidate clients.
        self._cursors = count(clock.time_ns() // 1000 + 1)

    def state(self, directory: Path, after: int | None = None) -> dict:
        """Tail CLI warnings and bounded request measurements without retaining bodies."""
        followed = self._follow(self._runs, directory)
        with followed.lock:
            try:
                with open_journal(directory / "evidence.jsonl") as stream:
                    info = os.fstat(stream.fileno())
                    run = followed.current(info) or self._new_run(directory, info)
                    try:
                        for line, offset in () if run.get("unusable") else read_lines(stream, run["offset"]):
                            run["offset"] = offset
                            run["seq"] = next(self._cursors)
                            self._apply(run, line)
                    except InvalidJournalHeader:
                        # The view stays empty, with a cursor that clears rows clients kept from an earlier file.
                        _reject(run, info)
            except (OSError, ValueError):
                return {}
            followed.position = run
            reset = after is not None and (after < run["reset_after"] or after > run["seq"])
            requests = {slot: row for slot, row in run["requests"].items()
                        if after is None or reset or run["request_versions"][slot] > after}
            return {"seq": run["seq"], "reset": reset, "config": deepcopy(run["config"]),
                    **{key: run[key] for key in stopping_fields(None)},
                    "idle": after == run["seq"] and not reset,
                    "timeout_warnings": deepcopy(list(run["warnings"].values())),
                    "requests": deepcopy(requests), "progress": deepcopy(run_wire.progress_snapshot(run)),
                    "live_request_count": run["live_request_count"],
                    "live_request_summary": deepcopy(run["live_request_summary"])}

    def stop_fields(self, directory: Path) -> dict:
        """Find the latest journaled stop cause incrementally without parsing request rows."""
        followed = self._follow(self._stops, directory)
        with followed.lock:
            try:
                with open_journal(directory / "evidence.jsonl") as stream:
                    info = os.fstat(stream.fileno())
                    stop = followed.current(info) or {
                        "identity": _identity(info), "offset": 0, "fields": stopping_fields(None)}
                    try:
                        if not stop.get("unusable"):
                            line, stop["offset"] = last_stop_cause(stream, stop["offset"], info.st_size)
                            if line is not None:
                                stop["fields"] = _announced(line)
                    except InvalidJournalHeader:
                        _reject(stop, info)
            except (OSError, ValueError):
                return {}
            followed.position = stop
            return dict(stop["fields"])

    def _follow(self, journals: OrderedDict[str, _Followed], directory: Path) -> _Followed:
        with self._lock:
            followed = journals.setdefault(directory.name, _Followed())
            journals.move_to_end(directory.name)
            while len(journals) > MAX_FOLLOWED_JOURNALS:
                journals.popitem(last=False)
            return followed

    def _new_run(self, directory: Path, info: os.stat_result) -> dict:
        cursor = next(self._cursors)
        return {"id": directory.name, "slot_invariant_log": self._slot_invariant_log,
                "identity": _identity(info), "offset": 0, "warnings": OrderedDict(),
                "seq": cursor, "reset_after": cursor,
                "config": self._metadata(directory).get("config", {}),
                **stopping_fields(None),
                "request_versions": OrderedDict(), "progress": {},
                "requests": OrderedDict(), "live_request_count": 0,
                "live_request_summary": {"evicted": 0, "through_slot": None, "statuses": {}},
                "evicted_running": set()}

    def _apply(self, run: dict, line) -> None:
        match line:
            case HeaderLine():
                if "config" in line.manifest:
                    run["config"] = line.manifest["config"]
            case StopCauseLine():
                run.update(_announced(line))
            case RecordLine():
                self._apply_record(run, line)
            case RequestCountsLine():
                run_wire.remember_request_counts(run, line.counts)
            case ProgressLine():
                _apply_progress(run, line.progress)

    def _apply_record(self, run: dict, line: RecordLine) -> None:
        slot = line.budget_request_slot
        if line.budget_exempt or slot is None:
            return
        record = line.record
        # Only what the row recorded: a default is not a measurement.
        request = record.model_dump(mode="json", include=_REQUEST_FIELDS, exclude_unset=True)
        if record.tool_calls:
            request["tool_calls_stripped"] = True
        if record.prefill is not None:
            request["prefill"] = record.prefill.measurements()
        if line.sent is not None:
            request["sent"] = line.sent
        through = run["live_request_summary"]["through_slot"]
        # The runner writes one terminal record per slot; the append cursor
        # consumes it once, including late outcomes.
        self._track_request(run, {"event": "request_completed",
            "uncounted_evicted_completion": through is not None and slot <= through,
            "budget_request_slot": slot, "request": request, "intentional": record.intentional,
            **{key: request.get(key) for key in (
                "input_chars", "requested_max_tokens", "requested_input_tokens")}},
            run["config"].get("max_requests"), source="replay")
        versions = run["request_versions"]
        if slot in run["requests"]:
            versions[slot] = run["seq"]
        for evicted_slot in list(versions):
            if evicted_slot not in run["requests"]:
                run["reset_after"] = max(run["reset_after"], versions.pop(evicted_slot))


def _apply_progress(run: dict, event: dict) -> None:
    # Journal progress carries request bodies and condition state in
    # other fields; replay only explicit accounting and timing.
    run["progress"].update({key: event[key] for key in (
        "completed", "max_requests", "planned_total", "elapsed_seconds")
        if key in event and (event[key] is None or type(event[key]) in (int, float))})
    knee = event.get("knee")
    if (isinstance(knee, dict) and isinstance(knee.get("target"), str)
            and all(type(knee.get(key)) is int for key in ("concurrency", "measurements"))):
        rate = knee.get("throughput_rps")
        level = knee.get("throughput_concurrency")
        run["progress"]["knee"] = {
            "target": knee["target"], "concurrency": knee["concurrency"], "measurements": knee["measurements"],
            "throughput_concurrency": level if type(level) is int else None,
            "throughput_rps": rate if type(rate) in (float, int) and math.isfinite(rate) else None,
        }
    else:
        run["progress"].pop("knee", None)
    if event.get("event") == "timeout_warning":
        warnings, warning = run["warnings"], event["timeout_warning"]
        warnings[warning["key"]] = warning
        warnings.move_to_end(warning["key"])
        while len(warnings) > MAX_TIMEOUT_WARNINGS:
            warnings.popitem(last=False)


def _announced(line: StopCauseLine) -> dict:
    return stopping_fields(cause_of({"stop_cause": line.stop_cause}))


def _reject(position: dict, info: os.stat_result) -> None:
    """Appending cannot repair an unusable first line, so later polls do not read the file."""
    position.update(offset=info.st_size, unusable=True)


def _identity(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino
