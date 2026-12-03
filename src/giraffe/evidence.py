"""Append-only, bounded-durability evidence independent of request event loops."""

from __future__ import annotations

from collections import Counter, OrderedDict
from copy import deepcopy
import contextlib
import contextvars
from datetime import datetime, timezone
import json
import logging
import math
import os
import re
import uuid
from pathlib import Path
import queue
import threading
import time

from pydantic import ValidationError

from . import states
from .caps import MAX_SANITIZE_ITEMS
from .models import MAX_SCALE_DOWN_SNAPSHOTS, CHECK_NAMES, CheckResult, RequestRecord, RunReport, known_request_counts
from .storage import NotRegularFileError, evidence_lock, evidence_origin_offset, failed_export_destination, fsync_directory, open_run_file, record_evidence_origin
from .timeout_warning import format_timeout_warning

logger = logging.getLogger(__name__)
FSYNC_RECORDS = 50
FSYNC_SECONDS = 1.0
QUEUE_SIZE = 1024
CLOSE_SECONDS = 5.0
QUEUE_WAIT_SECONDS = 0.1


# Written at offset zero only by the writer that exclusively creates the journal.
# A later writer can append a header to an old journal without claiming its inode.
_LOCKED_HEADER = {"type": "header", "journal_lock": 1}
_LOCKED_PREFIX = json.dumps(_LOCKED_HEADER, separators=(",", ":"))[:-1].encode() + b","


_GENERATION_PREFIX = _LOCKED_PREFIX + b'"journal_id":'
_APPEND_PREFIX = b'{"type":"header","journal_id":'


def _coverage_of(fd: int, directory: Path) -> dict | None:
    """Read a portable generation and byte count from one descriptor, without scanning the journal."""
    def read_at(offset: int, count: int) -> bytes:
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, count)

    try:
        prefix = read_at(0, len(_GENERATION_PREFIX) + 35)
        if prefix.startswith(_GENERATION_PREFIX):
            token = prefix[len(_GENERATION_PREFIX):]
        elif prefix.startswith(_APPEND_PREFIX):
            token = prefix[len(_APPEND_PREFIX):len(_APPEND_PREFIX) + 35]
        else:
            offset = evidence_origin_offset(directory)
            if offset is None:
                return None  # A journal written before portable publication identities.
            prefix = read_at(offset, len(_APPEND_PREFIX) + 35)
            if not prefix.startswith(_APPEND_PREFIX):
                raise OSError("The indexed evidence header is unavailable")
            token = prefix[len(_APPEND_PREFIX):]
        match = re.fullmatch(rb'"([0-9a-f]{32})",', token)
        if not match:
            raise OSError("Malformed evidence journal identity")
        return {"id": match[1].decode("ascii"), "bytes": os.fstat(fd).st_size}
    finally:
        os.lseek(fd, 0, os.SEEK_SET)


def journal_coverage(directory: Path) -> dict | None:
    try:
        descriptor = open_run_file(directory / "evidence.jsonl")
    except (FileNotFoundError, NotADirectoryError, NotRegularFileError):
        return None
    try:
        return _coverage_of(descriptor, directory)
    finally:
        os.close(descriptor)


def _utf8_size(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-8"))


def created_with_evidence_lock(directory: Path) -> bool:
    """Recognize our own bounded header prefix. Other journals are kept after recovery."""
    try:
        with os.fdopen(open_run_file(directory / "evidence.jsonl"), "rb") as stream:
            return stream.read(len(_LOCKED_PREFIX)) == _LOCKED_PREFIX
    except (OSError, NotRegularFileError):
        return False


def _has_non_finite(value) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_has_non_finite(child) for child in value.values())
    if isinstance(value, (tuple, list)):
        return any(_has_non_finite(child) for child in value)
    return False


def _json_line(value: dict, *, non_finite: bool = False) -> str:
    """Keep invalid endpoint numbers explicit without writing non-JSON literals."""
    def finite(item):
        nonlocal non_finite
        if isinstance(item, float) and not math.isfinite(item):
            non_finite = True
            return None
        if isinstance(item, dict):
            return {key: finite(child) for key, child in item.items()}
        if isinstance(item, (tuple, list)):
            return [finite(child) for child in item]
        return item

    value = finite(value)
    if non_finite:
        value["non_finite_values"] = True
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


class EvidenceWriter:
    def __init__(self, directory: Path | str, manifest: dict | None = None,
                 run_id: str | None = None, started_at: str | None = None, *,
                 fsync_records: int = FSYNC_RECORDS, fsync_seconds: float = FSYNC_SECONDS,
                 queue_size: int = QUEUE_SIZE, close_seconds: float = CLOSE_SECONDS):
        self.directory = Path(directory)
        self.coverage: dict | None = None  # Bytes from this producer; publication checks the actual journal size.
        self.manifest = deepcopy(manifest or {})
        self.run_id = run_id or self.directory.name
        self.started_at = started_at or datetime.now(timezone.utc).isoformat()
        self.fsync_records = max(1, fsync_records)
        self.fsync_seconds = max(0.001, fsync_seconds)
        self._queue = queue.Queue(maxsize=max(1, queue_size))
        self._snapshots_lock = threading.Lock()
        self._latest_snapshots = {}
        self._dirty_snapshots = set()
        self._error = None
        self._closed = False
        self._stop = threading.Event()
        self.close_seconds = max(0.001, close_seconds)
        self.dropped_count = 0
        context = contextvars.copy_context()
        self._thread = threading.Thread(target=context.run, args=(self._write,),
                                        name="giraffe-evidence", daemon=True)
        self._thread.start()

    def record_finished(self, record: RequestRecord) -> None:
        # Judging happens later and mutates the original record. Snapshot now,
        # then serialize and apply retention entirely on the writer thread.
        if self._closed or self._error is not None:
            self.dropped_count += 1
            return
        # Completed transport payloads are no longer mutated. Judging replaces
        # scalar/model fields, so copy their bindings without traversing retained
        # output/events on the measurement loop. Retention runs on the writer.
        self._enqueue(("record", record.model_copy()))

    def _enqueue(self, item) -> None:
        if self._closed or self._error is not None:
            self.dropped_count += 1
            return
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped_count += 1

    def record_stop_cause(self, cause: dict | None) -> None:
        self._record_snapshot("stop_cause", dict(cause) if cause is not None else None,
                              count_drop=True)

    def _record_snapshot(self, kind: str, value, *, count_drop: bool = False) -> None:
        with self._snapshots_lock:
            if self._closed or self._error is not None:
                if count_drop:
                    self.dropped_count += 1
                return
            self._latest_snapshots[kind] = value
            self._dirty_snapshots.add(kind)

    def request_counts_start(self, preflight: dict[str, int]) -> None:
        self._enqueue(("request_counts_start", {"preflight": dict(preflight)}))

    def request_counts_snapshot(self, counts: dict) -> None:
        """Coalesce immutable counter snapshots outside the bounded evidence queue."""
        self._record_snapshot("request_counts", counts)

    def _snapshot_lines(self, *, force: bool = False, closing: bool = False) -> tuple[list[str], dict]:
        with self._snapshots_lock:
            snapshots = {kind: self._latest_snapshots[kind]
                         for kind in ("request_counts", "stop_cause")
                         if kind in self._latest_snapshots and (kind in self._dirty_snapshots
                             or (force if kind == "request_counts" else closing))}
        lines = [_json_line({"type": kind, **(value if kind == "request_counts" else {kind: value})})
                 for kind, value in snapshots.items()]
        return lines, snapshots

    def _snapshots_written(self, snapshots: dict) -> None:
        with self._snapshots_lock:
            for kind, value in snapshots.items():
                if self._latest_snapshots[kind] is value:
                    self._dirty_snapshots.discard(kind)

    def progress(self, event: dict) -> None:
        if (event.get("event", "").startswith(("check_", "condition_"))
                                 or event.get("check") or event.get("condition_summary")
                                 or event.get("event") in {"scale_down_updated", "timeout_warning"}):
            if self._closed or self._error is not None:
                self.dropped_count += 1
                return
            # Request bodies have their own record line; do not traverse or duplicate
            # them when persisting a condition transition alongside a completion.
            value = {key: child for key, child in event.items() if key not in {"request", "request_counts", "budget_used", "sent", "budget_exempt", "attempted", "dropped_offers"}}
            for key in ("condition", "condition_summary", "scale_down",
                        "scale_down_snapshots", "scale_down_control", "timeout_warning"):
                if key in value:
                    value[key] = deepcopy(value[key])
            self._enqueue(("progress", value))

    def _retained(self, record: RequestRecord | None = None, *, checks=()) -> RunReport:
        from .reporting import _retained

        report = RunReport.model_construct(run_id=self.run_id, started_at=self.started_at,
            finished_at=self.started_at, overall="inconclusive", manifest=self.manifest,
            requests=[] if record is None else [record], checks=list(checks))
        return _retained(report)

    @contextlib.contextmanager
    def _append_stream(self, *, create=False):
        flags = os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW
        path = self.directory / "evidence.jsonl"
        with evidence_lock(self.directory, appending=True):
            created = False
            if create:
                try:
                    descriptor = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
                    created = True
                except FileExistsError:
                    descriptor = os.open(path, flags)
            else:
                descriptor = os.open(path, flags)
            with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
                yield stream, created

    def _write(self):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with self._append_stream(create=True) as (stream, created):
                initial_bytes = os.fstat(stream.fileno()).st_size
                new_generation = initial_bytes == 0 or journal_coverage(self.directory) is None
                generation = uuid.uuid4().hex if new_generation else None
                # A new header in a nonempty legacy file is indexed before any record is accepted.
                record_evidence_origin(self.directory, stream.fileno(),
                                       append_offset=(initial_bytes if generation else evidence_origin_offset(self.directory))
                                       if initial_bytes else None)
                header = dict(_LOCKED_HEADER if created else {"type": "header"})
                if generation:
                    header["journal_id"] = generation
                header.update(run_id=self.run_id, started_at=self.started_at, manifest=self._retained().manifest)
                encoded = _json_line(header, non_finite=_has_non_finite(self.manifest))
                stream.write(encoded)
                written_bytes = _utf8_size(encoded)
                # Only a writer starting from an empty file can cover all original bytes.
                if generation and not initial_bytes:
                    self.coverage = {"id": generation, "bytes": written_bytes}
                stream.flush()
                os.fsync(stream.fileno())
                fsync_directory(self.directory)
                pending = 0
                last_dropped = 0
                last_sync = time.monotonic()  # clock: real-time (evidence writer thread fsync cadence)
                while True:
                    timeout = min(QUEUE_WAIT_SECONDS, max(0, self.fsync_seconds - (
                        time.monotonic() - last_sync))) if pending else QUEUE_WAIT_SECONDS  # clock: real-time (evidence writer thread fsync cadence)
                    try:
                        item = self._queue.get(timeout=timeout)
                    except queue.Empty:
                        item = None
                    batch = [] if item is None else [item]
                    while batch and len(batch) < min(self.fsync_records, FSYNC_RECORDS):
                        try:
                            batch.append(self._queue.get_nowait())
                        except queue.Empty:
                            break
                    lines = []
                    if self.dropped_count != last_dropped:
                        last_dropped = self.dropped_count
                        lines.append(_json_line({"type": "dropped", "count": last_dropped}))
                        pending += 1
                    closing = not batch and self._stop.is_set() and self._queue.empty()
                    has_records = any(kind == "record" for kind, _ in batch)
                    for kind, value in batch:
                        non_finite = _has_non_finite(value) if kind != "record" else False
                        slot = value._request_slot if kind == "record" else None
                        exempt = value._budget_exempt if kind == "record" else False
                        budget_slot = value._budget_request_slot if kind == "record" else None
                        exemption = value._budget_exemption if kind == "record" else None
                        sent = value.sent if kind == "record" else None
                        if kind == "record":
                            non_finite = _has_non_finite(value.model_dump(mode="python"))
                            value = self._retained(value).requests[0].model_dump(mode="json")
                        elif kind == "progress" and self.manifest.get("config", {}).get("retention", "failures") == "none":
                            # Apply the same summary scrubbing as final reports.
                            from .reporting import _without_answer_excerpts
                            value = deepcopy(value)
                            if isinstance(value.get("check"), dict):
                                try:
                                    check = CheckResult.model_validate(value["check"])
                                except ValidationError:
                                    if isinstance(value["check"].get("summary"), str):
                                        value["check"]["summary"] = _without_answer_excerpts(value["check"]["summary"])
                                else:
                                    value["check"] = self._retained(checks=[check]).checks[0].model_dump(mode="json")
                            for key in ("summary", "reason"):
                                if isinstance(value.get(key), str):
                                    value[key] = _without_answer_excerpts(value[key])
                        lines.append(_json_line({"type": kind, **(value if kind == "request_counts_start" else {kind: value}), **({"request_slot": slot} if slot is not None else {}),
                                                **({"budget_exempt": exempt, "budget_exemption": exemption, **({"sent": sent} if type(sent) is bool else {}), "budget_request_slot": budget_slot} if kind == "record" else {})}, non_finite=non_finite))
                        pending += 1
                    with self._snapshots_lock:
                        snapshots_pending = bool(self._dirty_snapshots)
                    sync = (pending or snapshots_pending) and (pending >= self.fsync_records
                            or time.monotonic() - last_sync >= self.fsync_seconds)  # clock: real-time (evidence writer thread fsync cadence)
                    snapshots = {}
                    if has_records or sync or closing:
                        snapshot_lines, snapshots = self._snapshot_lines(
                            force=has_records or sync or closing, closing=closing)
                        lines.extend(snapshot_lines)
                    if lines:
                        encoded = "".join(lines)
                        stream.write(encoded)
                        written_bytes += _utf8_size(encoded)
                        if self.coverage:
                            self.coverage = {"id": generation, "bytes": written_bytes}
                        self._snapshots_written(snapshots)
                    if sync or closing:
                        stream.flush()
                        os.fsync(stream.fileno())
                        pending = 0
                        last_sync = time.monotonic()  # clock: real-time (evidence writer thread fsync cadence)
                    if closing:
                        break
        except Exception as error:
            self._error = error
            with self._snapshots_lock:
                if "stop_cause" in self._dirty_snapshots:
                    self.dropped_count += 1
                self._dirty_snapshots.clear()
            while True:
                try:
                    self._queue.get_nowait()
                    self.dropped_count += 1
                except queue.Empty:
                    break
            logger.exception("Evidence writer failed for %s", self.run_id)

    @property
    def stopped(self) -> bool:
        return not self._thread.is_alive()

    def append_final_stop_cause(self, cause: dict | None) -> None:
        """Journal a cancellation received while closing, after the writer stops."""
        try:
            with self._snapshots_lock:
                if not self.stopped:
                    raise TimeoutError("Evidence writer is still running")
                self._latest_snapshots["stop_cause"] = dict(cause) if cause is not None else None
                with self._append_stream() as (stream, _):
                    preceding = journal_coverage(self.directory)
                    encoded = _json_line({"type": "stop_cause", "stop_cause": self._latest_snapshots["stop_cause"]})
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
                    size = os.fstat(stream.fileno()).st_size
                    if self.coverage and self.coverage == preceding and size == preceding["bytes"] + _utf8_size(encoded):
                        self.coverage = {**preceding, "bytes": size}
        except (OSError, TimeoutError):
            self.dropped_count += 1
            raise

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stop.set()
        self._thread.join(timeout=self.close_seconds)
        if not self.stopped:
            raise TimeoutError(f"Evidence writer did not stop within {self.close_seconds:g}s")
        if self._error is not None:
            raise self._error


def _valid_header(value: dict) -> bool:
    """A header recovery can build a report from (the fields recover_evidence reads)."""
    manifest = value.get("manifest", {})
    if not isinstance(manifest, dict):
        return False
    config = manifest.get("config", {})
    if not isinstance(config, dict):
        return False
    targets, checks = config.get("targets", []), config.get("checks", [])
    if not (isinstance(targets, list) and isinstance(checks, list)
            and all(isinstance(target, dict) and isinstance(target.get("name"), str) for target in targets)
            and all(isinstance(check, str) for check in checks)):
        return False
    return all(isinstance(value.get(key, ""), str) for key in ("run_id", "started_at"))


def journal_line_usable(line: str) -> bool:
    """Whether one complete journal line is a header or record recover_evidence keeps.

    The single source of truth shared with ``storage.journal_intact``: a journal is
    intact exactly when some complete line is usable, so the probe and recovery agree.
    """
    try:
        value = json.loads(line)
    except ValueError:
        return False
    if not isinstance(value, dict):
        return False
    if value.get("type") == "header":
        return _valid_header(value)
    if value.get("type") == "record":
        try:
            RequestRecord.model_validate(value["record"])
        except (KeyError, ValueError, TypeError, ValidationError):
            return False
        return True
    return False


def open_journal(path: Path | str):
    """Open evidence.jsonl exactly as recovery decodes it (text, UTF-8, errors replaced);
    see storage.open_run_file: never blocks or follows a symlink, and only a regular file."""
    from .storage import open_run_file

    return open(open_run_file(path), encoding="utf-8", errors="replace")


def recover_evidence(directory: Path | str, meta: dict, *, pause=None) -> RunReport | None:
    """Recover complete lines; an interrupted final append is safely ignored.

    None only after a successful read found no usable evidence (or no journal, or a link or
    non-regular file there). An I/O error opening or reading it (EIO, EACCES, EMFILE, ...)
    propagates as OSError: transient, so recovery retries it instead of giving the run up.
    """
    from .storage import NotRegularFileError

    directory = Path(directory)
    path = directory / "evidence.jsonl"
    try:
        stream = open_journal(path)
    except (FileNotFoundError, NotADirectoryError, NotRegularFileError):
        return None
    header, records, checks, conditions = {}, {}, {}, {}
    stop_cause = None
    scale_down = {}
    timeout_warnings = {}
    dropped = meta.get("evidence_dropped_count", 0)
    preflight, snapshot = {}, None
    with stream:
        coverage = _coverage_of(stream.fileno(), directory)
        initial = os.fstat(stream.fileno())
        for line in stream:
            if pause is not None and pause.is_set():
                return None
            if not line.endswith("\n"):
                # A stable interrupted tail has no complete record. A later append changes coverage.
                break
            try:
                value = json.loads(line)
                if value.get("type") == "header":
                    if not _valid_header(value):
                        raise ValueError("Invalid journal header")
                    header = value
                elif value.get("type") == "request_counts_start":
                    preflight = value["preflight"]
                elif value.get("type") == "request_counts":
                    counts = known_request_counts({key: child for key, child in value.items() if key != "type"})
                    if counts is None:
                        raise ValueError("Invalid request counts")
                    snapshot = counts
                elif value.get("type") == "dropped":
                    dropped = max(dropped, int(value["count"]))
                elif value.get("type") == "record":
                    record = RequestRecord.model_validate(value["record"])
                    if type(value.get("sent")) is bool:
                        record.sent = value["sent"]
                    record._budget_exempt = value.get("budget_exempt", False)
                    record._budget_exemption = value.get("budget_exemption")
                    # The journal precedes judging; never infer a judge outcome.
                    if record.judgement is not None or (record.evaluation and record.evaluation.scorer == "judge"):
                        record.score, record.score_message, record.judgement = None, None, None
                    records[record.id] = record
                elif value.get("type") == "stop_cause":
                    cause = value["stop_cause"]
                    if cause is not None and (not isinstance(cause, dict)
                            or cause.get("kind") not in states.STOP_KINDS
                            or not isinstance(cause.get("text"), str)
                            or cause.get("scope") not in (None, "gateway")):
                        raise ValueError("Invalid stop cause")
                    stop_cause = cause
                elif value.get("type") == "progress":
                    event = value["progress"]
                    if event.get("event") == "timeout_warning":
                        warning = event["timeout_warning"]
                        # Validate the fields the shared formatter needs before retaining.
                        format_timeout_warning(warning)
                        warnings = timeout_warnings.setdefault(warning["target"], OrderedDict())
                        warnings[warning["key"]] = warning
                        warnings.move_to_end(warning["key"])
                        while len(warnings) > 16:
                            warnings.popitem(last=False)
                    if event.get("event") == "scale_down_updated":
                        _recover_scale_down_event(scale_down, event)
                    if isinstance(event.get("check"), dict):
                        check = CheckResult.model_validate(event["check"])
                        checks[(check.target, check.id)] = check
                    if isinstance(event.get("condition_summary"), dict):
                        condition = event["condition_summary"]
                        condition_id = condition.get("condition_id") or (condition.get("condition") or {}).get("id")
                        conditions[(condition.get("target"), condition_id)] = condition
            except (ValueError, TypeError, KeyError, AttributeError, ValidationError):
                logger.warning("Ignoring incomplete evidence line in %s", directory.name)
        final = os.fstat(stream.fileno())
        if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
            coverage = None
    if not header and not records:
        return None
    try:
        report = _recovered_report(directory, meta, header, records, checks, conditions, stop_cause,
                                   scale_down, timeout_warnings, dropped, preflight, snapshot)
        report.journal_coverage = coverage
        return report
    except (ValueError, TypeError, KeyError, AttributeError, ValidationError):
        logger.warning("Evidence journal in %s cannot be rebuilt into a report", directory.name)
        return None


def _recovered_report(directory, meta, header, records, checks, conditions, stop_cause,
                      scale_down, timeout_warnings, dropped, preflight, snapshot) -> RunReport:
    fallback = meta.get("manifest", {})
    manifest = header.get("manifest", fallback if isinstance(fallback, dict) else {})
    config = manifest.get("config", {})
    for target in config.get("targets", []):
        for check_id in config.get("checks", []):
            if check_id == "scale_down" and target["name"] != (config.get("scale_down") or {}).get("target"):
                continue
            checks.setdefault((target["name"], check_id), CheckResult(id=check_id, target=target["name"],
                title=CHECK_NAMES.get(check_id, check_id), status="inconclusive", summary=""))
    for record in records.values():
        for check_id in record.check_ids:
            checks.setdefault((record.target, check_id), CheckResult(id=check_id, target=record.target,
                title=CHECK_NAMES.get(check_id, check_id), status="inconclusive", summary=""))
    reason = f"Giraffe stopped before this run finished; {len(records)} requests recorded."
    for check in checks.values():
        check.status, check.summary = "inconclusive", reason
    targets = {}
    for (target, condition_id), condition in conditions.items():
        # Journal rows describe executor lifecycle, not persisted verdicts.
        # Let RunReport rebuild aggregates from the finished request evidence.
        condition = {**condition, "condition": condition.get("condition") or {"id": condition_id},
                     "status": states.CONDITION_RECOVERED, "reason": reason}
        targets.setdefault(target, {"conditions": []})["conditions"].append(condition)
    settings = config.get("scale_down")
    if "scale_down" in config.get("checks", []) and isinstance(settings, dict) and isinstance(settings.get("target"), str):
        scale_down.setdefault(settings["target"], {"snapshots": [], "limitations": []})
    for target, recovered in scale_down.items():
        evidence, check = _recovered_scale_down(config, target, recovered, list(records.values()), dropped)
        targets.setdefault(target, {})["scale_down"] = evidence
        if check is not None:
            checks[(target, "scale_down")] = check
    warning_messages = []
    for target, warnings in timeout_warnings.items():
        targets.setdefault(target, {})["timeout_warnings"] = list(warnings.values())
        warning_messages.extend(format_timeout_warning(warning) for warning in warnings.values())
    from .models import overall_status
    request_counts = _recovered_request_counts(records.values(), preflight, snapshot)
    # Final export knew the report ID; the live evidence writer may have used the folder name.
    _, failed_id = failed_export_destination(directory, meta)
    run_id = failed_id or header.get("run_id", meta.get("run_id", directory.name))
    return RunReport(run_id=run_id,
        started_at=header.get("started_at", meta.get("started_at", datetime.now(timezone.utc).isoformat())),
        finished_at=datetime.now(timezone.utc).isoformat(), overall=overall_status(list(checks.values()), reason), manifest=manifest,
        requests=list(records.values()), checks=list(checks.values()),
        abort_reason=reason, warnings=["Judge scores are missing for recovered request evidence."] +
            ([f"{dropped} evidence records not written to evidence.jsonl"] if dropped else []) +
            list(dict.fromkeys(warning_messages)),
        observations={"request_counts": request_counts, "interrupted": True, "judge_scores_missing": True, "evidence_dropped_count": dropped,
                      "stop_cause": stop_cause, "targets": targets})


def _recovered_request_counts(records, preflight, snapshot):
    """Use one internally consistent snapshot, never infer missing traffic."""
    saved = Counter(record.target for record in records
                    if record.scenario not in states.SETUP_PROBE_SCENARIOS)
    snapshot = known_request_counts(snapshot)
    if snapshot is None:
        return {"complete": False, "available": False, "saved_observations": sum(saved.values())}
    result = deepcopy(snapshot)
    result.update(complete=False, available=True, saved_observations=sum(saved.values()))
    targets = result["targets"]
    reason = states.REQUEST_BUDGET_EXEMPTION_PREFLIGHT
    for target, count in preflight.items():
        if target not in targets:
            continue  # A journal cannot establish missing per-target counters.
        value = targets[target]
        missing = max(0, count - value["budget_exempt_by_reason"].get(reason, 0))
        if missing:
            value["sent"] += missing
            value["budget_exempt"] += missing
            value["budget_exempt_by_reason"][reason] = value["budget_exempt_by_reason"].get(reason, 0) + missing
    missing = max(0, sum(preflight.values()) - result["budget_exempt_by_reason"].get(reason, 0))
    if missing:
        result["sent"] += missing
        result["budget_exempt"] += missing
        result["budget_exempt_by_reason"][reason] = result["budget_exempt_by_reason"].get(reason, 0) + missing
    for target, value in targets.items():
        value["saved_observations"] = saved[target]
    return result


def _recover_scale_down_event(targets: dict, event: dict) -> None:
    """Merge validated metadata and bounded deltas; acknowledgments can arrive first."""
    from .models import ScaleDownEvidence, ScaleDownSnapshot
    target = event.get("target")
    if not isinstance(target, str):
        return
    value = targets.setdefault(target, {"snapshots": [], "limitations": []})

    def limitation(message):
        if message not in value["limitations"]:
            value["limitations"] = value["limitations"][:MAX_SANITIZE_ITEMS - 2] + [message]

    metadata = event.get("scale_down")
    try:
        validated = ScaleDownEvidence.model_validate(metadata)
        parsed = validated.model_dump(mode="json", exclude_unset=True, exclude={"snapshots"})
        if validated.marker is not None:
            parsed["marker"] = validated.marker.model_dump(mode="json")
    except (ValueError, TypeError):
        limitation("Invalid recovered scale-down metadata.")
    else:
        previous_limitations = value["limitations"]
        accepted = {key: value.get(key) for key in ("marker", "marker_received_ms", "marker_accepted_ms")}
        if accepted["marker_accepted_ms"] is not None and any(
                key in parsed and parsed[key] != child for key, child in accepted.items()):
            parsed.update(accepted)
            limitation("Conflicting recovered removal marker; preserved the accepted marker.")
            previous_limitations = value["limitations"]
        value.update(parsed)
        value["limitations"] = list(dict.fromkeys(previous_limitations + value.get("limitations", [])))[:MAX_SANITIZE_ITEMS - 1]
    snapshots = event.get("scale_down_snapshots", [])
    if not isinstance(snapshots, list):
        limitation("Invalid recovered lifecycle snapshot delta.")
        snapshots = []
    for snapshot in snapshots:
        try:
            parsed = ScaleDownSnapshot.model_validate(snapshot).model_dump(mode="json")
        except (ValueError, TypeError):
            limitation("Invalid recovered lifecycle snapshot.")
            continue
        if len(value["snapshots"]) < MAX_SCALE_DOWN_SNAPSHOTS:
            value["snapshots"].append(parsed)
        else:
            limitation("Recovered lifecycle snapshots exceeded the evidence limit.")
    control = event.get("scale_down_control")
    ack = control.get("acknowledgment") if isinstance(control, dict) else None
    if isinstance(ack, dict) and ack.get("accepted") is True:
        try:
            parsed = ScaleDownEvidence(marker=ack["marker"], marker_received_ms=ack["received_ms"],
                                       marker_accepted_ms=ack["accepted_ms"])
            if parsed.marker is None or parsed.marker.target != target or parsed.marker_accepted_ms is None:
                raise ValueError("Marker must identify the target and an acceptance time")
        except (ValueError, TypeError, KeyError):
            limitation("Invalid recovered marker acknowledgment.")
        else:
            if value.get("marker_accepted_ms") is not None and value.get("marker") != parsed.marker.model_dump(mode="json"):
                limitation("Conflicting recovered removal marker; preserved the accepted marker.")
            else:
                value.update(parsed.model_dump(mode="json", include={"marker", "marker_received_ms", "marker_accepted_ms"}))


def _recovered_scale_down(config, target, value, records, dropped):
    from .models import Limits, ScaleDownConfig, ScaleDownEvidence
    from .scale_down import evaluate_scale_down
    limitation = "Recovered run has incomplete lifecycle and request coverage."
    if dropped:
        limitation += f" {dropped} journal records were not written."
    value["limitations"] = value.get("limitations", [])[:MAX_SANITIZE_ITEMS - 1] + [limitation]
    try:
        evidence = ScaleDownEvidence.model_validate(value)
        settings = ScaleDownConfig.model_validate(config.get("scale_down"))
        if settings.target != target:
            return value, None
        check = evaluate_scale_down(settings, evidence, records, Limits.model_validate(config.get("limits") or {}))
    except (ValueError, TypeError):
        return value, None
    # The evaluator retains positive violations even with missing coverage.
    # Interrupted recovery cannot certify a complete event history.
    for result in check.metrics["results"].values():
        if result["status"] == "pass":
            result.update(status="inconclusive", summary=limitation)
        if limitation not in result["limitations"]:
            result["limitations"].append(limitation)
    check.status = "fail" if any(r["status"] == "fail" for r in check.metrics["results"].values()) else "inconclusive"
    check.summary = "; ".join(f"{key}: {result['status']}" for key, result in check.metrics["results"].items())
    return evidence.model_dump(mode="json"), check
