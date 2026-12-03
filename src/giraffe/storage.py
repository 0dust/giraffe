"""Inspect saved-run disk use and explicitly clean up eligible reports."""

from __future__ import annotations

from collections import Counter
import contextlib
import contextvars
import ctypes
import errno
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Final

from pydantic import ValidationError

from . import states
from . import models
from .stop_cause import cause_of, finished_fields

try:
    import fcntl
except ImportError:  # Native Windows: the CLI and UI do not run there; reports are read and exported only.
    fcntl = None


DEFAULT_LIMITS = {"max_total_storage": 5 * 1024 ** 3, "min_free_disk": 1024 ** 3,
                  "max_run_storage": 256 * 1024 ** 2}
# The empty file `run_folder_lock` locks; it is not storage and goes with its run.
RUN_LOCK_FILE = ".report.lock"
EVIDENCE_LOCK_FILE = ".evidence.lock"
# A report.html temporary file older than this was left by a writer that stopped.
ABANDONED_PAGE_SECONDS = 3600
EVIDENCE_ORIGIN = ".evidence-origin.json"
_FILES = {EVIDENCE_ORIGIN, "report.json", "report.html", ".web.json", ".web.json.lock", ".keep", "summary.json", "evidence.jsonl", "giraffe.log",
          ".scale-down-event.json", ".scale-down-status.json", RUN_LOCK_FILE, EVIDENCE_LOCK_FILE}
_PAGE_TEMPORARY = re.compile(r"report\.html\.[A-Za-z0-9_-]+\.tmp")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
logger = logging.getLogger(__name__)
_metadata_lock = threading.RLock()
# Readers that must merge several metadata fields can share the publication
# transaction with report writers and the heartbeat timer.
metadata_lock = _metadata_lock
HEARTBEAT_SECONDS = 5.0
HEARTBEAT_STALE_SECONDS = 30.0
LEGACY_HEARTBEAT_STALE_SECONDS = 120.0
HEARTBEAT_CLOSE_SECONDS = 5.0


def fsync_directory(directory: Path | str) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class NotRegularFileError(ValueError):
    """A run-folder path that is a symbolic link, FIFO, directory or other non-regular file."""


def open_run_file(path: Path | str, *, follow_symlinks: bool = False) -> int:
    """Open a run folder's file for reading; the one opener every reader of report.json,
    summary.json, .web.json, evidence.jsonl, report.html, status and baseline files uses.

    Never blocks (``O_NONBLOCK``: a FIFO there opens at once) and never follows a symbolic
    link unless ``follow_symlinks``; the type is checked on the descriptor, not the path.
    Returns the descriptor. Two definite answers raise: FileNotFoundError/NotADirectoryError
    (nothing there) and NotRegularFileError (a link or non-regular file). Every other
    OSError (EIO, EACCES, EMFILE, ...) is transient: callers never cache it or change a run's
    state because of it. The one exception is the recovery sweep's journal read: a journal
    that cannot be read counts as a failed attempt, so it settles (``JournalUnreadableError``).
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    if not follow_symlinks:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise NotRegularFileError(f"{path} is a symbolic link") from None
        raise
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise NotRegularFileError(f"{path} is not a regular file")
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _open_lock(path: Path, mode: int) -> int:
    """A lock file opened (created if missing) for flock: never through a link, never blocking on a
    FIFO, and only a regular file."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_NONBLOCK", 0), mode)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(errno.EINVAL, "Lock file is not a regular file", str(path))
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


# All three tables are guarded by _run_locks_guard. An entry lives only while some
# thread holds or waits for that run's lock, so a long-lived server never accumulates
# one lock per run it has ever touched.
_run_locks_guard = threading.Lock()
_run_locks: dict[str, threading.RLock] = {}
_run_lock_users: dict[str, int] = {}
_file_locks: dict[str, list] = {}


BASELINES_DIRECTORY = ".baselines"


def is_baseline_path(path: Path | str) -> bool:
    """Whether ``path`` lies in a ``.baselines`` tree (as given, absolute or resolved).

    The one guard for "baselines are untouched": every run-metadata writer, lock-file
    creation, reconciliation, recovery and failure-summary write refuses such paths.
    Managed baselines have their own writers (``save_baseline_report``).
    """
    # By identity, not spelling: on a case-insensitive volume (macOS default)
    # ``.BASELINES`` is the real ``.baselines`` directory.
    return any(_is_baselines_directory(ancestor)
               for form in (path, os.path.abspath(path), os.path.realpath(path))
               for ancestor in (Path(form), *Path(form).parents))


def _is_baselines_directory(path: Path) -> bool:
    if path.name == BASELINES_DIRECTORY:
        return True
    if path.name.casefold() != BASELINES_DIRECTORY.casefold():
        return False
    try:
        return os.path.samefile(path, path.parent / BASELINES_DIRECTORY)
    except OSError:
        return False


def _refuse_baseline(path: Path | str) -> None:
    if is_baseline_path(path):
        raise PermissionError(errno.EPERM, "Run metadata is never written into .baselines", str(path))


@contextlib.contextmanager
def _run_lock(directory: Path):
    """Hold one run's metadata transaction across threads and processes.

    A per-run RLock serializes this process's threads; an flock on
    ``<dir>/.web.json.lock`` serializes processes. Neither touches the global
    ``metadata_lock``, so a stalled lock on one run never blocks another run's
    writers or heartbeat. Reentrant per thread. Opening the lock file never creates
    a missing run directory (a deleted run raises FileNotFoundError), never follows a
    symlink and is refused (PermissionError) inside ``.baselines``. Lock order:
    run_lock before metadata_lock, never the reverse.
    """
    _refuse_baseline(directory)  # before the lock file could be created
    key = os.path.realpath(directory)
    with _run_locks_guard:
        thread_lock = _run_locks.setdefault(key, threading.RLock())
        _run_lock_users[key] = _run_lock_users.get(key, 0) + 1
    try:
        with thread_lock:
            if fcntl is None:
                yield
                return
            with _run_locks_guard:
                held = _file_locks.get(key)
                if held is not None:
                    held[1] += 1
            if held is not None:
                try:
                    yield
                finally:
                    with _run_locks_guard:
                        held[1] -= 1
                return
            descriptor = _open_lock(Path(directory) / ".web.json.lock", 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                with _run_locks_guard:
                    _file_locks[key] = [descriptor, 1]
                try:
                    yield
                finally:
                    with _run_locks_guard:
                        del _file_locks[key]
            finally:
                os.close(descriptor)  # closing releases the flock
    finally:
        with _run_locks_guard:
            users = _run_lock_users[key] - 1
            if users:
                _run_lock_users[key] = users
            else:
                del _run_lock_users[key]
                del _run_locks[key]


# Public: hold this around any read-modify-write of an existing run's .web.json.
run_lock = _run_lock


def _write_metadata(directory: Path, values: dict) -> None:
    """Publish .web.json into an existing run directory; never creates it."""
    _refuse_baseline(directory)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".web.json.",
                                         suffix=".tmp", dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(values, stream, ensure_ascii=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(directory / ".web.json")
        fsync_directory(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_metadata(directory: Path | str, values: dict) -> None:
    """The single publisher for web metadata, shared with report and timer writers.

    The only metadata writer that may create the run directory (a run's first write).
    Every update of an existing run (update_metadata, write_metadata_unless,
    update_metadata_if, reconcile_run_metadata) never creates it.
    """
    directory = Path(directory)
    _refuse_baseline(directory)  # before mkdir
    directory.mkdir(parents=True, exist_ok=True)
    with _run_lock(directory):
        _write_metadata(directory, values)


def write_metadata_unless(directory: Path | str, values: dict,
                          predicate: Callable[[dict], bool]) -> bool:
    """Replace metadata unless its current contents match, in one cross-process transaction."""
    directory = Path(directory)
    with _run_lock(directory):
        if predicate(read_run_metadata(directory / ".web.json")):
            return False
        _write_metadata(directory, values)
        return True


def update_metadata_if(directory: Path | str, expected: dict, changes: dict,
                       remove: tuple[str, ...] = ()) -> bool:
    """Compare-and-set: apply ``changes``/``remove`` only if .web.json still equals ``expected``.

    Returns False, writing nothing, when another thread or process changed it (or the run
    directory is gone). Replaces whole-dict overwrites that could drop concurrent fields.
    """
    directory = Path(directory)
    try:
        lock = _run_lock(directory)
        lock.__enter__()
    except FileNotFoundError:
        return False
    try:
        current = read_run_metadata(directory / ".web.json")
        if current != expected:
            return False
        if "state" in changes:
            states.check_run_transition(current.get("state"), changes["state"])
        values = {key: value for key, value in (current | changes).items() if key not in remove}
        try:
            _write_metadata(directory, values)
        except FileNotFoundError:
            if directory.is_dir():
                raise
            return False  # cleanup deleted the run while it was locked
        return True
    finally:
        lock.__exit__(None, None, None)


def update_metadata(directory: Path | str, changes: dict, *, remove: tuple[str, ...] = (),
                    append_error: str | None = None) -> dict:
    """Merge `changes` into an existing run's `.web.json`; `append_error` adds a sentence to the saved error.

    Never creates the run folder: a missing one raises FileNotFoundError.
    """
    directory = Path(directory)
    with _run_lock(directory):
        values = read_run_metadata(directory / ".web.json")
        if "state" in changes:
            states.check_run_transition(values.get("state"), changes["state"])
        values |= changes
        for key in remove:
            values.pop(key, None)
        if append_error and append_error not in (values.get("error") or ""):
            values["error"] = " ".join(filter(None, (values.get("error"), append_error)))
        _write_metadata(directory, values)
        return values


def journal_intact(directory: Path | str) -> bool:
    """Whether ``<directory>/evidence.jsonl`` can still be rebuilt into a report.

    The one predicate for "an intact journal": derivation (it outranks summary.json),
    failure-summary wording and recovery eligibility use it. Cleanup protection does
    not: it keeps any unreleased ``evidence.jsonl`` bytes until ``set_kept(False)``.
    It accepts exactly what ``evidence.recover_evidence`` can rebuild: some complete
    line is a usable header or record (``evidence.journal_line_usable``), decoded and
    split the same way, blank or unusable lines skipped. Bounded: at most
    ``MAX_JOURNAL_PROBE_BYTES`` of any line is held; a longer line is judged by its
    header/record prefix (the one approximation). A missing, symlinked, non-regular,
    empty or truncated journal is not intact. Readability is checked by opening the
    file on every call, never answered from the cache: one that cannot be read now
    raises ``JournalUnreadableError`` whether or not its probe is cached.
    """
    path = Path(directory) / "evidence.jsonl"
    try:
        info = os.stat(path, follow_symlinks=False)
    except (FileNotFoundError, NotADirectoryError):
        _journal_probes.discard(str(path))
        return False
    except OSError as error:
        raise JournalUnreadableError(error.errno, f"evidence.jsonl is unreadable: {error.strerror or error}",
                                     str(path)) from error
    if not stat.S_ISREG(info.st_mode):
        return False
    try:
        os.close(open_run_file(path))
    except (FileNotFoundError, NotADirectoryError, NotRegularFileError):
        return False
    except OSError as error:
        raise JournalUnreadableError(error.errno, f"evidence.jsonl is unreadable: {error.strerror or error}",
                                     str(path)) from error
    # Memoized per file revision: a journal with no usable line is scanned to EOF once,
    # not on every listing, detail and sweep; any append changes size/mtime and re-probes.
    revision = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    result = _journal_probes.get(str(path), revision)
    if result is _MISSING:
        try:
            result = _probe_journal(path)
        except OSError as error:  # transient: never cached as "not intact"
            raise JournalUnreadableError(error.errno, f"evidence.jsonl is unreadable: {error.strerror or error}",
                                         str(path)) from error
        _journal_probes.put(str(path), revision, result)
    return result


class JournalUnreadableError(OSError):
    """evidence.jsonl exists but could not be read now (EIO, EACCES, EMFILE, ...).

    Never cached. Readers (derivation, listings) change nothing because of it. Recovery
    reads such a journal as possibly intact: the projection reports it pending or retrying,
    and the sweep's rebuild of it fails, which counts as a failed attempt (backoff, then
    given_up at the cap), so it always settles.
    """


_MISSING = object()


class _RevisionCache:
    """One entry per file path, replaced when that file's revision changes.

    Bounded by the files still on disk, not by a constant smaller than the run history
    (an LRU smaller than the history evicts every entry before a sweep reaches it): an
    entry goes when its file is found missing, and entries whose file vanished are
    pruned each time the cache doubles past its last pruned size.
    """

    def __init__(self):
        self._entries: dict[str, tuple[tuple, Any]] = {}
        self._lock = threading.Lock()
        self._prune_at = 256

    def get(self, path: str, revision: tuple):
        with self._lock:
            entry = self._entries.get(path)
        return entry[1] if entry is not None and entry[0] == revision else _MISSING

    def put(self, path: str, revision: tuple, value) -> None:
        with self._lock:
            self._entries[path] = (revision, value)
            if len(self._entries) <= self._prune_at:
                return
            paths = list(self._entries)
        gone = [item for item in paths if not os.path.lexists(item)]
        with self._lock:
            for item in gone:
                self._entries.pop(item, None)
            self._prune_at = max(256, 2 * len(self._entries))

    def discard(self, path: str) -> None:
        with self._lock:
            self._entries.pop(path, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._prune_at = 256

    def __len__(self) -> int:
        return len(self._entries)


_journal_probes = _RevisionCache()


def _probe_journal(path: Path) -> bool:
    """Whether some complete journal line is usable; OSError (transient) propagates."""
    from .evidence import journal_line_usable, open_journal

    try:
        stream = open_journal(path)
    except (FileNotFoundError, NotADirectoryError, NotRegularFileError):
        return False
    with stream:
        # Decoded and split exactly as recover_evidence reads it; blank and
        # unusable lines are skipped like recovery skips them.
        while line := stream.readline(MAX_JOURNAL_PROBE_BYTES):
            if not line.endswith("\n"):
                if len(line) < MAX_JOURNAL_PROBE_BYTES:
                    return False  # an interrupted final append
                # A line longer than the probe: EvidenceWriter writes "type" first, so
                # judge it by its prefix and skip (in bounded chunks) to its newline.
                if line.startswith(('{"type":"header",', '{"type":"record",')):
                    while chunk := stream.read(_JOURNAL_SCAN_CHUNK):
                        if "\n" in chunk:
                            return True
                    return False
                while (chunk := stream.readline(_JOURNAL_SCAN_CHUNK)) and not chunk.endswith("\n"):
                    pass
                continue
            if journal_line_usable(line):
                return True
    return False


def derive_run_metadata(meta: dict, *, name: str, report: "models.RunReport | None", summary: dict | None,
                        journal: bool, html: bool, alive: bool,
                        now: str | None = None) -> tuple[dict, tuple[str, ...]]:
    """Derive the metadata the files on disk imply; pure, so callers can use it read-only.

    ``name`` is the run directory's name, ``report`` the parsed valid report.json (or None),
    ``summary`` the parsed summary.json (or None), ``journal`` whether ``journal_intact``
    holds, ``html`` whether report.html exists and ``alive`` whether an in-progress
    writer may still own the run (ignored for any other state). ``now`` fills a missing ``finished_at`` when a dead
    writer left nothing. Returns ``(changes, remove)`` to apply to ``meta``; both are
    empty when nothing differs, when ``meta`` is missing or not this directory's
    (legacy and ``.baselines`` rows are never adopted), or while a live writer owns it.
    State changes are limited to transitions ``states.RUN_TRANSITIONS`` declares.
    Precedence: valid report.json > intact journal > summary.json > a dead owner.
    """
    if not meta or meta.get("id") != name:
        return {}, ()
    state = meta.get("state")
    if state in states.RUN_IN_PROGRESS_STATES and alive:
        return {}, ()
    kind = meta.get("error_kind")
    target: dict = {}
    drop: set[str] = set()

    def move(new: str) -> bool:
        if states.run_transition_allowed(state, new) and new in states.RUN_TRANSITIONS:
            target["state"] = new
            return True
        return False

    if report is not None:
        new = (states.RUN_COMPLETED if state == states.RUN_COMPLETED
               else states.RUN_INTERRUPTED if report.observations.get("interrupted") else states.RUN_COMPLETED)
        # error -> completed is undeclared: a failed finalization keeps its error state.
        move(new)
        for key, value in (("run_id", report.run_id), ("finished_at", report.finished_at)):
            if not meta.get(key) and value:
                target[key] = value
        # A stored report identity ties the run ID to that revision. A later
        # authoritative export supersedes it; legacy, unstamped rows retain their IDs.
        if meta.get("report_identity"):
            target["run_id"] = report.run_id
        # The saved report owns the stop fields (stop_kind, abort_reason).
        for key, value in finished_fields(cause_of(report), report.abort_reason).items():
            if value is not None or key in meta:
                target[key] = value
        drop.update(states.RUN_RECOVERY_KEYS)
        resolved = (kind in states.ERROR_KINDS_RESOLVED_BY_REPORT
                    or (kind == states.ERROR_KIND_HTML_EXPORT and html))
        # Error keys go only when the row leaves the error state: an error row always
        # keeps its explanation.
        if resolved and target.get("state", state) != states.RUN_ERROR:
            drop.update(states.RUN_ERROR_KEYS)
    elif journal:
        # The journal stays authoritative over summary.json (F14); a live in-progress
        # writer already returned above. A given-up recovery waits for an explicit retry.
        # Only an error whose report could not be saved (summary.json) returns to recovery;
        # given-up recoveries, failed runs and finalizations keep their error state.
        if state == states.RUN_ERROR and kind != states.ERROR_KIND_REPORT_UNSAVED:
            return {}, ()
        if move(states.RUN_INTERRUPTED) and not meta.get("finished_at") and now:
            target["finished_at"] = now
    elif summary is not None:
        if move(states.RUN_ERROR):
            target["error"] = summary.get("error") or meta.get("error")
            target["error_kind"] = states.ERROR_KIND_REPORT_UNSAVED
            for key in ("run_id", "finished_at"):
                if not meta.get(key) and summary.get(key):
                    target[key] = summary[key]
            drop.update(states.RUN_RECOVERY_KEYS)
    elif state in states.RUN_OWNED_STATES:
        move(states.RUN_INTERRUPTED)
        target.update(error=states.ERROR_WRITER_STOPPED, error_kind=states.ERROR_KIND_WRITER_STOPPED)
        drop.add("error_id")
        if not meta.get("finished_at") and now:
            target["finished_at"] = now
    changes = {key: value for key, value in target.items() if key not in meta or meta[key] != value}
    remove = tuple(sorted(key for key in drop if key in meta and key not in target))
    return changes, remove


def _valid_report(path: Path) -> "models.RunReport | None":
    try:
        with os.fdopen(open_run_file(path), encoding="utf-8") as stream:
            return models.RunReport.model_validate_json(stream.read())
    except (OSError, ValueError):
        return None


_report_facts_cache = _RevisionCache()
_report_facts_inflight: dict[tuple, threading.Event] = {}
_report_facts_guard = threading.Lock()


class ReportUnreadableError(OSError):
    """report.json exists but could not be read now (EIO, EACCES, EMFILE, ...).

    Transient: never cached, never a reason to replace the report or downgrade the
    run's state. Callers leave everything as it is and retry on the next sweep or request.
    """


class ReportFacts:
    """The small validated fields derivation and recovery need from a valid report.json.

    Duck-types the ``RunReport`` attributes ``derive_run_metadata`` reads (``run_id``,
    ``finished_at``, ``abort_reason``, ``observations``), so a 25 MiB report is
    parsed once per file revision instead of on every sweep, listing and detail.
    """

    __slots__ = ("run_id", "finished_at", "abort_reason", "journal_coverage", "_interrupted", "_stop_cause")

    def __init__(self, report: "models.RunReport"):
        self.run_id = report.run_id
        self.journal_coverage = report.journal_coverage
        self.finished_at = report.finished_at
        self.abort_reason = report.abort_reason
        self._interrupted = bool(report.observations.get("interrupted"))
        cause = report.observations.get("stop_cause")
        self._stop_cause = json.dumps(cause) if cause is not None else None

    @property
    def observations(self) -> dict:
        # A fresh dict per access: callers may not mutate the shared cached entry.
        observations = {"interrupted": self._interrupted}
        if self._stop_cause is not None:
            observations["stop_cause"] = json.loads(self._stop_cause)
        return observations


class ForeignReport:
    """A complete report.json saved under another schema (``models.report_schema_error``).

    Never migrated, rewritten, recovered over or derived from: like the web's HTTP 410,
    it is complete and not recoverable, and the run's metadata is left as it is.
    """

    __slots__ = ("message",)

    def __init__(self, message: str):
        self.message = message


def _report_facts_clear() -> None:
    _report_facts_cache.clear()


def _parse_report_facts(descriptor: int) -> "ReportFacts | ForeignReport | None":
    try:
        with os.fdopen(os.dup(descriptor), encoding="utf-8") as stream:
            text = stream.read()
    except UnicodeDecodeError:
        return None
    except OSError as error:
        raise ReportUnreadableError(error.errno, f"report.json is unreadable: {error.strerror or error}") from error
    try:
        return ReportFacts(models.RunReport.model_validate_json(text))
    except ValidationError as error:
        schema = next((item["msg"] for item in error.errors(include_url=False) if item["type"] == "report_schema"), None)
        return ForeignReport(schema) if schema is not None else None
    except ValueError:
        return None


def _report_revision(info: os.stat_result) -> tuple[int, int, int, int, int]:
    # Identical bytes are not implied by identical size and mtime: a writer can
    # restore mtime after an in-place edit. ctime also changes on POSIX.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def report_facts(path: Path | str) -> "ReportFacts | ForeignReport | None":
    """What ``path`` (a report.json) holds, for deciding whether a report is published.

    - ``ReportFacts``: a valid report (published, complete).
    - ``ForeignReport``: a report from another schema (published, complete, never
      replaced or derived from).
    - None: no report, or a corrupt/partial/invalid one (recovery may replace it).
    - raises ``ReportUnreadableError``: it exists but could not be read now; nothing
      is cached, so the next call retries.

    So ``is not None`` means "a complete report is published". Cached per path and
    file revision (dev, ino, size, mtime_ns, ctime_ns) taken from the open descriptor, one entry
    per path; concurrent callers of one revision share a single parse.
    """
    path = Path(path)
    try:
        descriptor = open_run_file(path)
    except (FileNotFoundError, NotADirectoryError):
        _report_facts_cache.discard(str(path))
        return None
    except NotRegularFileError:
        return None  # a symlink, FIFO or directory is never a published report
    except OSError as error:
        raise ReportUnreadableError(error.errno, f"report.json is unreadable: {error.strerror or error}") from error
    try:
        try:
            info = os.fstat(descriptor)
        except OSError as error:
            raise ReportUnreadableError(error.errno, f"report.json is unreadable: {error.strerror or error}") from error
        revision = _report_revision(info)
        key = (str(path), revision)
        while True:
            facts = _report_facts_cache.get(str(path), revision)
            if facts is not _MISSING:
                return facts
            with _report_facts_guard:
                pending = _report_facts_inflight.get(key)
                if pending is None:
                    pending = _report_facts_inflight[key] = threading.Event()
                    break
            pending.wait()
        try:
            facts = _parse_report_facts(descriptor)
            _report_facts_cache.put(str(path), revision, facts)
        finally:
            with _report_facts_guard:
                _report_facts_inflight.pop(key, None)
            pending.set()
        return facts
    finally:
        os.close(descriptor)


report_facts.cache_clear = _report_facts_clear


def publish_recovered_report(directory: Path | str, report: "models.RunReport", *,
                             preserve_evidence: bool = False, writer=None,
                             selection: "RecoverySelection | None" = None, **options) -> bool:
    """The single publisher of a report rebuilt from evidence.jsonl (web sweep, ``giraffe report``).

    Under the run's cross-process lock it re-checks, immediately before writing, that no
    complete report.json (valid, or from another schema) is published; if one is (another process recovered the same run
    after this caller read the journal), it backs off without touching report.json or
    the journal and returns False. Otherwise it writes report.json and returns True.
    Only a selected revision created by a cooperating writer may be removed.
    Unversioned calls and ``preserve_evidence`` always keep the journal. Never recreates a deleted directory.
    ``writer`` defaults to ``reporting.write_report``. Raises ``ReportUnreadableError``
    (touching nothing) when report.json exists but cannot be read now.

    ``selection`` (the automatic sweep) is the ``RecoverySelection`` the report was
    rebuilt for: under the same locks it also backs off, writing nothing, unless the
    selection still holds (``committing``: journal version and projection unchanged).
    """
    if writer is None:
        from .reporting import write_report as writer

    directory = Path(directory)
    _refuse_baseline(directory)  # before run_folder_lock could create its lock file
    # Lock order: the folder's report lock before the run's metadata lock (write_report
    # takes both again, re-entrantly).
    with run_folder_lock(directory), run_lock(directory):
        if (report_facts(directory / "report.json") is not None
                or recovery_destination_occupied(directory, read_metadata(directory))):
            return False
        if selection is not None:
            with committing(selection) as holds:
                if not holds:
                    return False
            options["expected_evidence_version"] = selection.journal_version
        try:
            writer(report, directory, preserve_evidence=preserve_evidence or selection is None,
                   create_directory=False, **options)
        except JournalInUseOrChanged:
            return False  # Leave the journal for a new selection and rebuild.
        return True


def derived_run_metadata(directory: Path | str, *, meta: dict | None = None,
                         report: "models.RunReport | None" = None, alive: bool | None = None,
                         now: str | None = None) -> tuple[dict, dict, tuple[str, ...]]:
    """Read-only: return ``(meta, changes, remove)`` for a run directory (GET paths).

    ``report`` skips re-reading report.json when the caller already holds it;
    ``alive`` defaults to ``run_alive``. Nothing is written.
    """
    directory = Path(directory)
    meta = _read(directory / ".web.json") if meta is None else meta
    if (not meta or meta.get("id") != directory.name or is_baseline_path(directory)
            or directory.is_symlink() or not directory.is_dir()):
        return meta, {}, ()
    if report is None:
        try:
            report = report_facts(directory / "report.json")
        except ReportUnreadableError:
            return meta, {}, ()  # no change until it can be read
    try:
        if recovery_destination_occupied(directory, meta, report):
            return meta, {}, ()  # The saved report belongs to a different publication.
    except OSError:
        return meta, {}, ()  # Ownership is unknown until the files can be read.
    if isinstance(report, ForeignReport):
        return meta, {}, ()  # a complete report from another schema is never derived from
    # Lazy, in precedence order (F14): a lower-precedence file is read only when every
    # higher one is absent or invalid, so its transient error never blocks their decision.
    journal = False
    summary = None
    if report is None:
        try:
            journal = journal_intact(directory)
            if not journal:
                try:
                    summary = read_json_object(directory / "summary.json") or None
                except (FileNotFoundError, NotADirectoryError, ValueError):
                    pass  # absent, or not a usable summary
        except OSError:
            return meta, {}, ()  # unreadable now (transient): no change until it can be read
    # An html_export warning is resolved only by the run's own Giraffe page: any other file at
    # report.html (kept, never replaced) leaves the warning true.
    html = False
    if meta.get("error_kind") == states.ERROR_KIND_HTML_EXPORT and report is not None:
        from .report_html import html_run_id
        html = html_run_id(directory / "report.html") == report.run_id
    if alive is None:
        # Only an in-progress row has a writer that may still own it.
        alive = meta.get("state") in states.RUN_IN_PROGRESS_STATES and run_alive(directory, meta)
    changes, remove = derive_run_metadata(meta, name=directory.name, report=report, summary=summary,
                                          journal=journal, html=html, alive=alive, now=now)
    return meta, changes, remove


RECONCILE_ATTEMPTS = 3


def reconcile_run_metadata(directory: Path | str, report: "models.RunReport | None" = None, *,
                           alive: bool | None = None, now: str | None = None, published: bool = False) -> dict | None:
    """Commit the metadata implied by the current files, retrying a changed snapshot.

    The report lock covers removal of a superseded summary and the metadata CAS.
    Recheck the report revision under that lock so a CLI read before a concurrent
    replacement can never write the old report's fields. A settled run needs no lock.
    The optional in-memory ``report`` remains accepted for existing callers; only the
    current revision on disk can authorize a write. ``published`` records the revision
    this caller just recovered together with its run ID.
    """
    directory = Path(directory)
    if is_baseline_path(directory) or directory.is_symlink() or not directory.is_dir():
        return None
    path = directory / "report.json"
    for _ in range(RECONCILE_ATTEMPTS):
        try:
            report = report_facts(path)
            if isinstance(report, ForeignReport):
                return None
            meta = read_run_metadata(directory / ".web.json")
        except (UnreadableMetadataError, ReportUnreadableError) as error:
            logger.warning("Not reconciling %s: %s", directory.name, error)
            return None
        try:
            if recovery_destination_occupied(directory, meta, report):
                return None  # This report does not supersede the failed run's summary or status.
        except OSError:
            return None
        _, changes, remove = derived_run_metadata(directory, meta=meta, report=report, alive=alive, now=now)
        owned = meta.get("id") == directory.name
        if owned and isinstance(report, ReportFacts) and (published or meta.get("report_identity")):
            identity = validated_report_identity(path, report)
            if identity and meta.get("report_identity") != identity:
                changes["report_identity"] = identity
                if meta.get("run_id") != report.run_id:
                    changes["run_id"] = report.run_id
        summary = directory / "summary.json"
        needs_write = owned and bool(changes or remove)
        needs_repair = owned and bool(remove or changes.keys() - {"report_identity"})
        settled = meta if owned else None
        try:
            if not needs_write:
                if report is None:
                    return settled
                summary.lstat()  # Inspect the optional cleanup entry without following symlinks.
            # Identity refresh and summary cleanup can wait if the folder is busy
            # or read-only. Lifecycle, run ID, and stop-field repairs must succeed.
            with run_folder_lock(directory, blocking=needs_repair):
                if report_facts(path) is not report or read_run_metadata(directory / ".web.json") != meta:
                    continue
                try:
                    if recovery_destination_occupied(directory, meta, report):
                        return None
                except OSError:
                    return None  # Ownership is uncertain. Preserve both the summary and status.
                if report is not None:
                    with contextlib.suppress(OSError):
                        summary.unlink(missing_ok=True)
                if not needs_write:
                    return settled
                if update_metadata_if(directory, meta, changes, remove):
                    return {key: value for key, value in (meta | changes).items() if key not in remove}
        except ReportUnreadableError:
            return None
        except OSError as error:
            if isinstance(error, (FileNotFoundError, NotADirectoryError)) and not directory.is_dir():
                return None
            if needs_repair:
                raise
            return settled
    return None


def read_metadata(directory: Path | str) -> dict:
    """A run folder's `.web.json`, or {} when it is missing, unreadable or not an object."""
    return _read(Path(directory) / ".web.json")


_process_locks: dict[Path, threading.Lock] = {}
_process_locks_guard = threading.Lock()


class FolderBusy(BlockingIOError):
    """Another holder has the run folder's lock and the caller asked not to wait for it."""


class _Hold:
    """One acquisition of a folder lock; `active` ends when it is released (a copied context may outlive it).
    `error`: the lock could not be taken (see `FolderLock`)."""

    def __init__(self, error: OSError | None = None):
        self.active = True
        self.error = error


# The folder locks the current context holds. The UI server takes a lock on its event loop
# (take_run_folder_lock, never waiting) and then runs the writer in a worker thread, which inherits this
# context: the writer's own run_folder_lock sees the lock is already held and takes no second one, so no
# worker thread ever waits for a folder lock in the UI server.
_held_folder_locks: contextvars.ContextVar[dict] = contextvars.ContextVar("held_folder_locks", default={})


def _lock_key(directory: Path | str) -> str:
    return os.path.realpath(directory)


def _open_lock_file(directory: Path | str) -> int:
    return _open_lock(Path(directory) / RUN_LOCK_FILE, 0o644)


def _try_lock(descriptor: int, directory: Path | str, *, blocking: bool) -> bool:
    """Take the lock on an open lock file; False when `blocking` is off and another holder has it."""
    if fcntl is not None:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            return False
        return True
    with _process_locks_guard:
        lock = _process_locks.setdefault(Path(_lock_key(directory)), threading.Lock())
    return lock.acquire(blocking=blocking)


def _unlock(descriptor: int, directory: Path | str) -> None:
    if fcntl is None:
        _process_locks[Path(_lock_key(directory))].release()
    os.close(descriptor)  # Closing the descriptor releases the flock.


class JournalInUseOrChanged(Exception):
    """The rebuilt revision can no longer be consumed. Retry without counting a failure."""


@contextlib.contextmanager
def evidence_lock(directory: Path, *, appending: bool):
    """Exclude recovery from open append streams, including their final flush.

    The lock has a stable name independent of the journal inode. A writer starting
    during cleanup opens evidence.jsonl only after the previous revision is unlinked.
    The kernel releases the lock if the writer or recovery process exits.
    """
    path = directory / EVIDENCE_LOCK_FILE
    descriptor = _open_lock(path, 0o600)
    try:
        # Concurrent appenders may coexist, but recovery needs exclusive access.
        if fcntl is not None and appending:
            fcntl.flock(descriptor, fcntl.LOCK_SH)
        elif not _try_lock(descriptor, path, blocking=appending):
            raise JournalInUseOrChanged
    except BaseException:
        os.close(descriptor)
        raise
    try:
        yield
    finally:
        _unlock(descriptor, path)


def _locked_descriptor(directory: Path | str, *, blocking: bool) -> int:
    """An open lock file holding the folder's lock; FolderBusy when `blocking` is off and it is taken."""
    descriptor = _open_lock_file(directory)
    try:
        locked = _try_lock(descriptor, directory, blocking=blocking)
    except BaseException:
        os.close(descriptor)
        raise
    if not locked:
        os.close(descriptor)
        raise FolderBusy(f"{directory} is locked by another writer")
    return descriptor


@contextlib.contextmanager
def _holding(key: str, error: OSError | None = None):
    hold = _Hold(error)
    token = _held_folder_locks.set({**_held_folder_locks.get(), key: hold})
    try:
        yield
    finally:
        hold.active = False
        _held_folder_locks.reset(token)


@contextlib.contextmanager
def run_folder_lock(directory: Path | str, *, blocking: bool = True):
    """Hold a run folder's report lock, shared by every Giraffe process and thread.

    Every writer of report.json and report.html replaces its file while holding
    it, so a page is published only for the report.json it was rendered from.
    The lock is an `flock` on RUN_LOCK_FILE inside the folder; the folder itself
    is never created, so a deleted run raises FileNotFoundError. Hold it only
    briefly: never while rendering. Reading a page never takes it (pages are only
    ever replaced by rename). Re-entrant within a context that already holds it
    (see `FolderLock`); `blocking=False` raises FolderBusy instead of waiting for
    another holder. In a context whose `FolderLock` could not be taken, it tries
    once more without waiting and raises that failure: the writer's own failure.
    """
    key = _lock_key(directory)
    hold = _held_folder_locks.get().get(key)
    if hold is not None and hold.active:
        if hold.error is None:
            yield
            return
        blocking = False  # Never wait in a worker thread of the UI server.
    descriptor = _locked_descriptor(directory, blocking=blocking)
    try:
        with _holding(key):
            yield
    finally:
        _unlock(descriptor, directory)


class FolderLock:
    """A run folder's lock taken without waiting (`take_run_folder_lock`), or the OSError that kept it from
    being taken. Entering it makes the current context hold it: a writer's `run_folder_lock` in that context
    (or in a worker thread started from it, which inherits the context) takes no second lock. When the lock
    could not be taken, that `run_folder_lock` raises the failure instead (after one more attempt that does
    not wait), so the writer handles it exactly as a failed write. Leaving it releases the lock."""

    def __init__(self, directory: Path | str, descriptor: int | None, error: OSError | None):
        self.directory, self.descriptor, self.error = directory, descriptor, error
        self._held = None

    def __enter__(self):
        self._held = _holding(_lock_key(self.directory), self.error)
        self._held.__enter__()
        return self

    def __exit__(self, *exc_info):
        try:
            self._held.__exit__(*exc_info)
        finally:
            if self.descriptor is not None:
                descriptor, self.descriptor = self.descriptor, None
                _unlock(descriptor, self.directory)


def take_run_folder_lock(directory: Path | str) -> FolderLock | None:
    """The folder's lock now, never waiting: None when another holder has it; a FolderLock carrying the error
    when the lock file cannot be opened or locked (an OSError such as ENOSPC, EACCES or a deleted folder)."""
    try:
        return FolderLock(directory, _locked_descriptor(directory, blocking=False), None)
    except FolderBusy:
        return None
    except OSError as error:
        return FolderLock(directory, None, error)


def remove_abandoned_page_temporaries(directory: Path | str, *, now: float | None = None) -> None:
    """Delete report.html temporary files a stopped writer left behind (older than ABANDONED_PAGE_SECONDS)."""
    cutoff = (time.time() if now is None else now) - ABANDONED_PAGE_SECONDS
    try:
        children = list(Path(directory).iterdir())
    except OSError:
        return
    for child in children:
        if not _PAGE_TEMPORARY.fullmatch(child.name):
            continue
        try:
            info = child.lstat()
            if stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff:
                child.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Could not remove the abandoned %s", child, exc_info=True)


class Heartbeat:
    """Keep ownership fresh even while the request or server event loop is busy."""

    def __init__(self, directory: Path | str, *, interval: float = HEARTBEAT_SECONDS):
        self.directory = Path(directory)
        self.interval = min(max(interval, 0.01), HEARTBEAT_SECONDS)
        self._stop = threading.Event()
        context = contextvars.copy_context()
        self._thread = threading.Thread(target=context.run, args=(self._run,),
                                        name="giraffe-heartbeat", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            try:
                with _run_lock(self.directory):
                    values = read_run_metadata(self.directory / ".web.json")
                    if values.get("state") not in states.RUN_OWNED_STATES:
                        return
                    values["heartbeat_at"] = datetime.now(timezone.utc).isoformat()
                    _write_metadata(self.directory, values)
            except UnreadableMetadataError as error:
                # Logged once: retrying every interval cannot fix the file.
                logger.error("Stopped heartbeat for %s: %s", self.directory.name, error)
                return
            except Exception:
                logger.exception("Could not save heartbeat for %s", self.directory.name)
            self._stop.wait(self.interval)

    def close(self):
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=HEARTBEAT_CLOSE_SECONDS)
            if self._thread.is_alive():
                logger.warning("Heartbeat did not stop within %gs for %s",
                               HEARTBEAT_CLOSE_SECONDS, self.directory.name)


def parse_size(value: str | int) -> int:
    if isinstance(value, int):
        if value >= 0:
            return value
        raise ValueError("Disk size must be non-negative")
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(B|[KMGT]I?B)?\s*", value, re.I)
    if not match:
        raise ValueError("Use a non-negative disk size such as 500MiB, 2GiB, or 0")
    suffix = (match.group(2) or "B").upper()
    power = "KMGT".find(suffix[0]) + 1 if suffix != "B" else 0
    result = float(match.group(1)) * (1024 if "I" in suffix else 1000) ** power
    if not result.is_integer():
        raise ValueError("Disk size must resolve to a whole number of bytes")
    return int(result)


def format_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f}".rstrip("0").rstrip(".") + f" {unit}"
        value /= 1024


def _file_sizes(directory: Path) -> dict[tuple[int, int], int]:
    if directory.is_symlink() or not directory.is_dir():
        return {}
    sizes = {}
    try:
        children = list(directory.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return sizes
    for child in children:
        try:
            info = child.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        if stat.S_ISREG(info.st_mode):
            if child.name not in (RUN_LOCK_FILE, EVIDENCE_LOCK_FILE):
                sizes[(info.st_dev, info.st_ino)] = info.st_size
        elif stat.S_ISDIR(info.st_mode):
            sizes.update(_file_sizes(child))
    return sizes


def run_size(directory: Path | str, *, seen: set[tuple[int, int]] | None = None) -> int:
    seen = set() if seen is None else seen
    sizes = _file_sizes(Path(directory))
    total = sum(size for identity, size in sizes.items() if identity not in seen)
    seen.update(sizes)
    return total


# Bounded metadata reads keep a corrupt or hostile file from being loaded whole on
# GET /api/runs, run detail, events or the sweep. summary.json and baseline.json are
# small JSON objects: 1 MiB.
MAX_METADATA_BYTES = 1024 * 1024
# .web.json is not small: a web run keeps MAX_LIVE_EVENTS (100) progress events,
# up to MAX_LIVE_CONDITIONS (2048) live conditions, phases, config and the latency
# summary. Real runs measured 0.94 MiB (events 0.78 MiB, conditions 0.17 MiB at ~800
# of 2048 conditions), so 1 MiB would make legitimate runs unreadable. 64 MiB is far
# above any file the writers produce yet still bounds a runaway or hostile file.
MAX_RUN_METADATA_BYTES = 64 * 1024 * 1024
# Bound on the journal prefix journal_intact holds in memory.
MAX_JOURNAL_PROBE_BYTES = 1024 * 1024
_JOURNAL_SCAN_CHUNK = 64 * 1024


def read_json_object(path: Path | str, limit: int | None = None) -> dict:
    """Read a bounded regular JSON-object file; never follows a symlink or blocks on a FIFO.

    ``limit`` defaults to ``MAX_RUN_METADATA_BYTES`` for .web.json and
    ``MAX_METADATA_BYTES`` otherwise. Raises OSError, or ValueError when the file is
    not regular, exceeds ``limit`` bytes or is not a JSON object.
    """
    if limit is None:
        limit = MAX_RUN_METADATA_BYTES if Path(path).name == ".web.json" else MAX_METADATA_BYTES
    with os.fdopen(open_run_file(path), "rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("JSON file exceeds its byte limit")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


class UnreadableMetadataError(OSError):
    """.web.json exists but cannot be read as a JSON object (oversize, corrupt,
    truncated, not an object, a symlink, FIFO or other non-regular file, or an I/O
    error). Read-modify-write paths raise it instead of merging into ``{}`` and
    erasing every other field; the file is left byte-identical. An OSError so
    existing writer error handling reports it."""


def read_run_metadata(path: Path | str) -> dict:
    """Strict read for read-modify-write paths: ``{}`` only when the file is absent.

    Raises UnreadableMetadataError for any file that exists but is unreadable.
    """
    try:
        return read_json_object(path)
    except (FileNotFoundError, NotADirectoryError):
        return {}
    except (OSError, ValueError) as error:
        raise UnreadableMetadataError(errno.EIO, f"Run metadata is unreadable ({error}); not rewriting it",
                                      str(path)) from error


def _read(path: Path) -> dict:
    """Lenient read for display and derivation only: unreadable reads as ``{}``
    ("unknown"). Never use its result as the base of a write."""
    try:
        return read_json_object(path)
    except (OSError, ValueError):
        return {}


def is_giraffe_run(directory: Path, meta: dict | None = None, report: dict | None = None) -> bool:
    meta = _read(directory / ".web.json") if meta is None else meta
    if meta.get("id") == directory.name:
        return True
    report = _fields(directory / "report.json") if report is None else report
    return (all(isinstance(report.get(key), str) and report[key]
                for key in ("run_id", "started_at", "suite_version", "finished_at"))
            # Reports from older schemas are still Giraffe runs; they can be cleaned up.
            and not str(models.report_schema_error(report.get("schema_version"))).startswith("Unsupported")
            and isinstance(report.get("overall"), str)
            and report["overall"] in states.CHECK_STATUSES
            and isinstance(report.get("manifest"), dict))


def _recognized(directory: Path) -> bool:
    if directory.is_symlink() or not directory.is_dir() or not is_giraffe_run(directory):
        return False
    try:
        children = list(directory.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return False
    for child in children:
        try:
            mode = child.lstat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            return False
        if not stat.S_ISREG(mode):
            return False
        if child.name == EVIDENCE_ORIGIN:
            try:
                if _evidence_origin(directory) is None:
                    return False
            except (OSError, ValueError):
                return False
        if child.name not in _FILES and not re.fullmatch(r"tmp[A-Za-z0-9_]{8}", child.name) and not any(
            re.fullmatch(re.escape(name) + r"(?:\.[A-Za-z0-9_-]+)?\.tmp", child.name)
            for name in _FILES
        ):
            return False
    return True


@lru_cache(maxsize=256)
def _report_fields(path: str, mtime_ns: int, size: int, ino: int, changed_ns: int) -> dict:
    # Giraffe writes identity fields before requests; avoid decoding retained bodies.
    decoder = json.JSONDecoder()
    fields = {}
    try:
        # An OSError other than "not a regular file" propagates: lru_cache never keeps it (transient).
        with os.fdopen(open_run_file(path), encoding="utf-8") as stream:
            prefix = stream.read(65536)
        if not prefix.lstrip().startswith("{"):
            return fields
        index = prefix.index("{") + 1
        while index < len(prefix):
            while index < len(prefix) and prefix[index] in " \t\r\n,":
                index += 1
            if prefix[index] == "}":
                return fields
            key, index = decoder.raw_decode(prefix, index)
            if not isinstance(key, str):
                return fields
            while prefix[index] in " \t\r\n:":
                index += 1
            if key == "requests":
                return fields
            if key == "manifest" and prefix[index] == "{":
                # Its presence/type completes the canonical header. Never decode
                # a potentially large manifest just to establish ownership.
                fields["manifest"] = {}
                return fields
            value, index = decoder.raw_decode(prefix, index)
            if key in {"run_id", "source_run_id", "started_at", "schema_version", "suite_version",
                       "finished_at", "overall", "journal_coverage"}:
                fields[key] = value
        return fields
    except (FileNotFoundError, NotADirectoryError, ValueError, IndexError):
        # Unknown/reordered/oversized headers are protected, never decoded in full.
        return fields


def _fields(path: Path) -> dict:
    try:
        if path.is_symlink():
            return {}
        info = path.stat()
        return _report_fields(str(path), info.st_mtime_ns, info.st_size, info.st_ino, info.st_ctime_ns)
    except OSError:
        return {}  # not cached: the next read retries


# A named snapshot is a normal report JSON object. Its first field is on a bounded
# line so History can read its metadata without decoding the report's request evidence.
NAMED_REFERENCE_PREFIX = b'{"saved_reference":'


def named_reference_summary(path: Path) -> dict | None:
    with os.fdopen(open_run_file(path), "rb") as stream:
        if stream.read(len(NAMED_REFERENCE_PREFIX)) != NAMED_REFERENCE_PREFIX:
            return None
        line = stream.readline(MAX_METADATA_BYTES + 1)
    if len(line) > MAX_METADATA_BYTES or not line.endswith(b",\n"):
        raise ValueError("Invalid saved reference metadata")
    value = json.loads(line[:-2])
    if not isinstance(value, dict):
        raise ValueError("Invalid saved reference metadata")
    return value


def _baseline_sources(root: Path) -> tuple[set[str], bool]:
    directory = root / ".baselines"
    if directory.is_symlink():
        return set(), True
    try:
        baselines = list(directory.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return set(), False
    sources = set()
    unknown = False
    for baseline in baselines:
        if baseline.is_symlink():
            unknown = True
            continue
        if baseline.name.startswith("."):
            continue
        if baseline.is_dir():
            try:
                reference = named_reference_summary(baseline / "report.json")
            except FileNotFoundError:
                reference = None
            except (ValueError, OSError):
                unknown = True
                continue
            if reference is not None:
                source = reference.get("run_id")
                if isinstance(source, str) and source:
                    sources.add(source)
                else:
                    unknown = True
                continue
            paths = [baseline / name for name in ("baseline.json", "report.json")
                     if (baseline / name).exists() or (baseline / name).is_symlink()]
            if not paths:
                continue
        elif baseline.is_file() and baseline.suffix == ".json":
            paths = [baseline]
        else:
            continue
        values = [_fields(path) if path.name == "report.json" else _read(path) for path in paths]
        ids = {value[key] for value in values for key in ("run_id", "source_run_id")
               if isinstance(value.get(key), str) and value[key]}
        sources.update(ids)
        unknown |= any(not value for value in values) or not bool(ids)
    return sources, unknown


def _timestamp(value: Any, fallback: float) -> float:
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)
        return result.timestamp()
    except (AttributeError, TypeError, ValueError, OverflowError):
        return fallback


def _heartbeat_recent(directory: Path, meta: dict) -> bool:
    # Legacy rows fall back to the marker mtime. Modern rows need no stat.
    value = meta.get("heartbeat_at")
    heartbeat = _timestamp(value, float("-inf"))
    if heartbeat == float("-inf"):
        try:
            heartbeat = (directory / ".web.json").stat().st_mtime
        except (FileNotFoundError, NotADirectoryError):
            heartbeat = 0
    grace = HEARTBEAT_STALE_SECONDS if value else LEGACY_HEARTBEAT_STALE_SECONDS
    return heartbeat >= time.time() - grace


def _local_owner_pid(meta: dict) -> int | None:
    pid = meta.get("owner_pid")
    if (meta.get("owner_host") == socket.gethostname() and type(pid) is int
            and 0 < pid <= 2**31 - 1 and pid != os.getpid()):
        return pid
    return None


@lru_cache(maxsize=1)
def _darwin_pidinfo():
    # libproc.h: int proc_pidinfo(int pid, int flavor, uint64_t arg, void *buffer, int size).
    try:
        probe = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    except (AttributeError, OSError):
        return None
    probe.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
    probe.restype = ctypes.c_int
    return probe


class _DarwinBsdInfo(ctypes.Structure):
    # <sys/proc_info.h>: PROC_PIDTBSDINFO returns state and creation time together.
    _fields_ = [
        ("pbi_flags", ctypes.c_uint32), ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32), ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32), ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32), ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32), ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32), ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16), ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32), ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32), ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32), ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64), ("pbi_start_tvusec", ctypes.c_uint64),
    ]


def _process_observation(pid: int) -> tuple[str | None, str | None]:
    """Read state and creation identity from one kernel snapshot; never spawn ps."""
    if sys.platform.startswith("linux"):
        try:
            entry = Path(f"/proc/{pid}/stat").read_bytes()
        except OSError:
            return None, None
        # The parenthesized comm can contain spaces, newlines, and closing parentheses.
        _, delimiter, remainder = entry.rpartition(b") ")
        fields = remainder.split()
        if delimiter and fields:
            state = {b"T": "stopped", b"t": "stopped", b"Z": "exited", b"X": "exited",
                     b"x": "exited", b"R": "live", b"S": "live", b"D": "live",
                     b"I": "live", b"W": "live", b"P": "live"}.get(fields[0])
            # stat field 22 is starttime in clock ticks since boot. Include boot_id
            # so a run saved before a reboot cannot match a newly reused PID.
            if len(fields) >= 20 and fields[19].isdigit():
                try:
                    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
                except (OSError, UnicodeError):
                    boot_id = ""
                if boot_id:
                    return state, f"linux:{boot_id}:{fields[19].decode('ascii')}"
            return state, None
    elif sys.platform == "darwin":
        probe = _darwin_pidinfo()
        if probe is not None:
            info = _DarwinBsdInfo()
            size = ctypes.sizeof(info)
            # A nonzero argument includes exited processes waiting to be reaped.
            if probe(pid, 3, 1, ctypes.byref(info), size) == size and info.pbi_pid == pid:
                # <sys/proc.h>: SIDL, SRUN, SSLEEP, SSTOP, SZOMB.
                state = {1: "live", 2: "live", 3: "live", 4: "stopped", 5: "exited"}.get(info.pbi_status)
                if info.pbi_start_tvsec and info.pbi_start_tvusec < 1_000_000:
                    return state, f"darwin:{info.pbi_start_tvsec}:{info.pbi_start_tvusec}"
                return state, None
    return None, None


def process_identity(pid: int) -> str | None:
    """Creation identity to persist with owner_pid before publishing a new run."""
    return _process_observation(pid)[1]


def _process_state(pid: int) -> str | None:
    return _process_observation(pid)[0]


def run_activity(directory: Path | str, meta: dict) -> str | None:
    """Display detail for an external running owner, independent of recovery and admission."""
    if meta.get("state") != states.RUN_RUNNING:
        return None
    pid = _local_owner_pid(meta)
    identity = meta.get("owner_process_identity")
    observed = None
    if pid is not None and isinstance(identity, str) and identity:
        state, current_identity = _process_observation(pid)
        if identity == current_identity:
            observed = state
    if observed == "stopped":
        return "suspended"
    if observed == "live" or _heartbeat_recent(Path(directory), meta):
        return None
    return "no_recent_activity"


def run_alive(directory: Path | str, meta: dict | None = None, *, active_id: str | None = None) -> bool:
    directory = Path(directory)
    if directory.name == active_id:
        return True
    meta = _read(directory / ".web.json") if meta is None else meta
    if _heartbeat_recent(directory, meta):
        return True
    pid = _local_owner_pid(meta)
    return pid is not None and pid_alive(pid, uncertain=False)


def pid_alive(pid: int, *, uncertain: bool) -> bool:
    """Probe a same-host PID. ``uncertain`` is the answer when the probe cannot
    tell (our own PID or an unexpected OSError); permission-denied means the
    process exists. Lifecycle cleanup passes False to avoid pinning dead runs;
    evidence recovery passes True so it never reads a journal a live writer may still extend.
    """
    if pid == os.getpid():
        return uncertain
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except ProcessLookupError:
        return False
    except (OSError, OverflowError):
        return uncertain
    # kill(pid, 0) succeeds while the parent has yet to reap an exited writer.
    return _process_state(pid) != "exited"


def evidence_version(directory: Path) -> list[int] | None:
    """The current evidence.jsonl version (device, inode, mtime, size); None without a regular journal."""
    try:
        info = (directory / "evidence.jsonl").lstat()
    except OSError:
        return None
    if stat.S_ISREG(info.st_mode):
        return [info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size]
    return None


def recovery_attempts(meta: dict) -> int:
    """Stored failed recovery attempts; anything but a non-negative integer reads as 0."""
    attempts = meta.get("recovery_attempts", 0)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
        return 0
    return attempts


def recovery_retry_at(meta: dict) -> float | None:
    """The stored retry deadline (epoch seconds), or None when absent, malformed or out of range."""
    timestamp = meta.get("recovery_retry_at")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        return None
    try:
        datetime.fromtimestamp(timestamp, timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None
    return float(timestamp)


def journal_released(directory: Path, meta: dict) -> bool:
    """Whether the current evidence.jsonl version was released with ``set_kept(False)``.

    Appending or replacing the journal changes its version, which protects it again."""
    released = meta.get("released_evidence")
    return released is not None and released == evidence_version(directory)


REPORT_OWNS: Final = "owns"
REPORT_NOT_OWNS: Final = "not_owns"
REPORT_UNKNOWN: Final = "unknown"
REPORT_CONFLICT: Final = "conflict"

RECOVERY_DESTINATION_GUIDANCE = ("Move the existing report.json and any companion report.html to a safe "
                                 "location, then run giraffe report on the run directory to recover the journal.")


def report_destination_identity(path: Path) -> list[int]:
    """Identity of the directory entry itself, including a symlink that a failed write preserved."""
    info = path.lstat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


_origin_digests = _RevisionCache()


def _origin_digest(path: Path, revision: list[int]) -> str | None:
    """Hash only the observed regular file; never pair one entry's identity with a replacement's bytes."""
    key = tuple(revision)
    with os.fdopen(open_run_file(path), "rb") as stream:
        def current():
            info = os.fstat(stream.fileno())
            return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

        if current() != key:
            return None
        cached = _origin_digests.get(str(path), key)
        if cached is not _MISSING:
            return cached
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if current() != key:
            return None
    _origin_digests.put(str(path), key, digest)
    return digest


def _evidence_origin(directory: Path) -> dict | None:
    try:
        origin = read_json_object(directory / EVIDENCE_ORIGIN)
    except (FileNotFoundError, NotADirectoryError):
        return None
    offset = origin.get("append_offset")
    previous = origin.get("report")
    def integers(value, length):
        return isinstance(value, list) and len(value) == length and all(type(item) is int for item in value)

    if (origin.get("format") != "giraffe-evidence-origin-1" or not integers(origin.get("journal"), 2)
            or not (offset is None or type(offset) is int and 0 < offset < 2**63)
            or not (integers(previous, 4) or previous is None and offset is not None)
            or not (origin.get("sha256") is None or isinstance(origin["sha256"], str)
                    and re.fullmatch(r"[0-9a-f]{64}", origin["sha256"]))):
        raise ValueError("Unrecognized evidence origin file")
    return origin


def evidence_origin_offset(directory: Path) -> int | None:
    try:
        return (_evidence_origin(directory) or {}).get("append_offset")
    except ValueError:
        return None  # An unrelated sidecar is never a publication claim.


def record_evidence_origin(directory: Path, journal_fd: int, *, append_offset: int | None = None) -> None:
    """Remember a pre-existing report before acknowledging any evidence alongside it."""
    path = directory / "report.json"
    try:
        previous = report_destination_identity(path)
    except FileNotFoundError:
        if append_offset is None:
            return  # The ordinary new run needs no additional file.
        previous = None
    from .reporting import _atomic_write

    journal = os.fstat(journal_fd)
    digest = None
    if previous is not None:
        with contextlib.suppress(OSError, NotRegularFileError):
            digest = _origin_digest(path, previous)
    origin = {"format": "giraffe-evidence-origin-1", "journal": [journal.st_dev, journal.st_ino],
              "report": previous, "sha256": digest}
    existing = _evidence_origin(directory)  # Refuse to replace an unrelated file at this name.
    if append_offset is None and existing and existing["journal"] == origin["journal"]:
        append_offset = existing.get("append_offset")
    if append_offset is not None:
        origin["append_offset"] = append_offset
    if existing != origin:
        _atomic_write(directory / EVIDENCE_ORIGIN, json.dumps(origin, separators=(",", ":")))


def _report_predates_evidence(directory: Path) -> bool:
    try:
        origin = _evidence_origin(directory)
    except ValueError:
        return False  # An unrelated file is neither an ownership claim nor eligible for cleanup.
    if origin is None or origin["report"] is None:
        return False
    path = directory / "report.json"
    try:
        journal = (directory / "evidence.jsonl").lstat()
        current = report_destination_identity(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    same_journal = origin["journal"] == [journal.st_dev, journal.st_ino]
    previous = origin["report"]
    # Giraffe publishes by replacing the entry. Touching or editing the old inode cannot publish this journal.
    if same_journal and current[:2] == previous[:2]:
        return True
    if origin["sha256"] is None or current[2] != previous[2]:
        return False
    try:
        digest = _origin_digest(path, current)
    except NotRegularFileError:
        return False
    if digest is None:  # Another writer replaced the report during the check.
        raise ReportUnreadableError(errno.EAGAIN, "Report changed while checking evidence ownership", str(path))
    return digest == origin["sha256"]


def failed_export_destination(directory: Path, meta: dict) -> tuple[list | None, str | None]:
    """The preserved entry and intended final run ID recorded by an unsuccessful export."""
    marked = meta.get("error_kind") == states.ERROR_KIND_REPORT_UNSAVED
    try:
        summary = read_json_object(directory / "summary.json")
    except (FileNotFoundError, NotADirectoryError, ValueError):
        summary = {}
    except OSError:
        # With the report_unsaved marker (or no metadata to rule a failed export out),
        # an unreadable summary may hold the only evidence that the report belongs to a
        # different run: propagate. Otherwise there is no failed-export evidence, and a
        # valid report.json alone decides (#223). A readable summary is still honoured
        # when the final status write failed after it was saved.
        if marked or not meta:
            raise
        summary = {}
    previous = summary.get("preserved_report_identity")
    failed_id = meta.get("run_id") if marked else None
    if isinstance(previous, list) and len(previous) == 4:
        failed_id = failed_id or summary.get("run_id")
    else:
        previous = None
    return previous, failed_id if isinstance(failed_id, str) and failed_id else None


def recovery_destination_occupied(directory: Path, meta: dict, report: Any = _MISSING) -> bool:
    """A failed export left its journal alongside a pre-existing report destination.

    Journal headers may use a folder name while final reports use a generated run ID.
    The failed export records the destination it actually observed; a new publication
    no longer matches. A failed summary write can still identify a different valid
    report by the final run ID recorded with the report_unsaved marker.
    """
    if not (directory / "evidence.jsonl").is_file():
        return False
    path = directory / "report.json"
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    from .evidence import journal_coverage

    try:
        coverage = journal_coverage(directory) if report is not None else None
    except OSError:
        # An unreadable journal cannot verify a valid report. A proven corrupt
        # report still permits bounded recovery attempts under the existing policy.
        if report is not _MISSING or report_facts(path) is not None:
            raise
        coverage, report = None, None
    if coverage is not None:
        # A copied report and journal retain the same publication proof. A restored
        # report, or one followed by more evidence, cannot settle this journal.
        if report is _MISSING or report is True:
            fields = _fields(path)
            if "journal_coverage" in fields and (report is True or (
                    meta.get("report_identity") is not None and meta["report_identity"] == report_identity(path))):
                return fields["journal_coverage"] != coverage
            report = report_facts(path)
        if isinstance(report, (ReportFacts, models.RunReport)):
            return report.journal_coverage != coverage
        if isinstance(report, ForeignReport):
            return _fields(path).get("journal_coverage") != coverage
        # Corrupt or incomplete JSON may be rebuilt unless a failure record or
        # the pre-existing entry proves this is a different destination.
    previous, failed_id = failed_export_destination(directory, meta)
    if previous is None and not failed_id:
        return _report_predates_evidence(directory)
    try:
        current = report_destination_identity(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    if current == previous:
        return True
    if report is _MISSING or report is True:
        report = report_facts(path)
    if isinstance(report, (ReportFacts, models.RunReport)):
        return report.run_id != failed_id
    # Another schema or an unrecognized file cannot be the successful publication of this run.
    return True


def report_identity(path: Path | str) -> list[int] | None:
    """The identity (dev, ino, size, mtime_ns, ctime_ns) of the regular file at ``path`` (a report.json
    Giraffe just wrote or validated), as stored in ``.web.json`` ``report_identity``; None
    when it cannot be opened now."""
    try:
        descriptor = open_run_file(path)
    except OSError:
        return None
    try:
        info = os.fstat(descriptor)
    except OSError:
        return None
    finally:
        os.close(descriptor)
    return list(_report_revision(info))


def validated_report_identity(path: Path | str, facts: Any) -> list[int] | None:
    """``report_identity`` of ``path`` when it still holds ``facts``, a valid report this
    process parsed (``report_facts``); else None."""
    if not isinstance(facts, ReportFacts):
        return None
    identity = report_identity(path)
    if identity is None or _report_facts_cache.get(str(path), tuple(identity)) is not facts:
        return None
    return identity


def report_ownership(directory: Path | str, report: Any = _MISSING, meta: dict | None = None) -> str:
    """Whether report.json owns the run's evidence: the one report-validity decision.

    - ``REPORT_OWNS``: a valid report, or a complete one from another schema.
    - ``REPORT_NOT_OWNS``: missing, corrupt, truncated or invalid (recovery may replace it).
    - ``REPORT_CONFLICT``: a failed export retained an earlier file. It occupies the
      destination but does not own the journal; manual recovery requires moving it aside.
    - ``REPORT_UNKNOWN``: it exists but cannot be read now. Never "owns" for cleanup
      protection, never replaced or counted against the retry budget, and a release
      records the journal version.

    ``report`` is the caller's ``report_facts`` result when it already holds one. ``meta``
    (the run's metadata): a report.json whose identity equals the ``report_identity``
    recorded when Giraffe wrote or validated it owns the evidence without being parsed
    again (listing, storage and cleanup across processes); it is still opened, so one that
    cannot be read now is unknown.
    """
    try:
        if recovery_destination_occupied(Path(directory), meta or {}, report):
            return REPORT_CONFLICT
    except OSError:
        return REPORT_UNKNOWN
    if report is _MISSING:
        recorded = (meta or {}).get("report_identity")
        if isinstance(recorded, list) and recorded == report_identity(Path(directory) / "report.json"):
            return REPORT_OWNS
        try:
            report = report_facts(Path(directory) / "report.json")
        except ReportUnreadableError:
            return REPORT_UNKNOWN
    return REPORT_NOT_OWNS if report is None else REPORT_OWNS


NO_RECOVERY: dict = {"state": states.RECOVERY_NONE, "attempts": 0,
                     "max_attempts": states.RECOVERY_MAX_ATTEMPTS, "retry_at": None}


def run_recovery(directory: Path | str, meta: dict, *, report: Any = _MISSING,
                 active_id: str | None = None) -> dict:
    """The run's evidence recovery object, {state, attempts, max_attempts, retry_at}.

    The one projection the recovery sweep and every reader (run detail, history,
    events, storage rows, ``giraffe runs list``) decide recovery from. ``meta`` is the
    run's metadata snapshot; every field is read from it, never re-read. An in-progress
    state whose writer is no longer alive (``run_alive``; ``active_id`` is the server's
    own run) reads as interrupted, as derivation and the sweep treat it. ``report`` is
    the caller's ``report_facts`` result when it already holds one. A report.json that
    cannot be read right now (``REPORT_UNKNOWN``) reads ``none``, as on main: it is
    never offered for replacement, while cleanup still protects the journal. A journal
    that cannot be read now reads as intact (``JournalUnreadableError``). A folder the
    server never adopts (``is_giraffe_run`` fails, for example a renamed copy) with an
    intact unreleased journal reads ``given_up``.
    """
    directory = Path(directory)
    if (directory / "evidence.jsonl").is_symlink() or not (directory / "evidence.jsonl").exists():
        return dict(NO_RECOVERY)  # no journal: nothing to recover (and nothing more to read)
    try:
        journal = journal_intact(directory)
    except OSError:
        journal = True  # unreadable now: the sweep's rebuild of it counts as a failed attempt
    ownership = report_ownership(directory, report, meta) if journal else REPORT_NOT_OWNS
    complete = ownership in (REPORT_OWNS, REPORT_UNKNOWN)
    attempts = recovery_attempts(meta)
    state = meta.get("state")
    if ownership == REPORT_CONFLICT and state is None:
        state = states.RUN_ERROR  # The failure summary alone can prove that manual recovery is needed.
    if state in states.RUN_IN_PROGRESS_STATES and not run_alive(directory, meta, active_id=active_id):
        state = states.RUN_INTERRUPTED  # a dead writer: the sweep recovers it like an interrupted run
    settled = not journal or complete or state is None or state in states.RUN_IN_PROGRESS_STATES
    state = states.recovery_state(
        state, error_kind=meta.get("error_kind"), journal_intact=journal,
        report_complete=complete, released=journal and journal_released(directory, meta), attempts=attempts,
        adoptable=ownership != REPORT_CONFLICT and (settled or is_giraffe_run(directory, meta)))
    retry_at = recovery_retry_at(meta) if state == states.RECOVERY_RETRYING else None
    return {"state": state, "attempts": 0 if state == states.RECOVERY_NONE else attempts,
            "max_attempts": states.RECOVERY_MAX_ATTEMPTS,
            "retry_at": None if retry_at is None else datetime.fromtimestamp(retry_at, timezone.utc).isoformat()}


@dataclass(frozen=True)
class RecoverySelection:
    """The recovery sweep's token for one run: every sweep commit takes one.

    ``select_recovery`` makes it before the rebuild reads the journal: the journal version
    and the projection (``run_recovery``: state, attempts, retry_at) eligibility was decided
    from. Every sweep write (publish, failed attempt and backoff, unrecoverable) goes
    through ``committing``/``selection_holds`` under the run lock, so a release, an append,
    another sweeper's attempt, a report another process published or one that turned
    unreadable since selection makes the write a no-op that counts nothing.

    A report token (``for_report``, or ``after_publish`` once this sweep published) is
    tied to the ``report_facts`` result a derived-metadata commit was computed from
    (``report``; None for a missing or corrupt report.json): it holds only while
    report.json still reads as that same result, so no derived commit or summary.json
    removal acts on a report that changed since it was read.
    """

    directory: Path
    meta: dict
    journal_version: tuple | None = None
    recovery: dict | None = None
    report: Any = None
    report_token: bool = False

    @classmethod
    def for_report(cls, directory: Path, meta: dict, facts: "ReportFacts | None") -> "RecoverySelection":
        return cls(Path(directory), dict(meta), report=facts, report_token=True)

    def after_publish(self, facts: "ReportFacts") -> "RecoverySelection":
        return replace(self, report=facts, report_token=True)


def select_recovery(directory: Path | str, meta: dict) -> RecoverySelection | None:
    """The sweep's whole decision: a token when ``run_recovery`` over ``meta`` (the snapshot
    every surface reads) is pending or retrying, else None.

    The journal version is taken first, so evidence appended while the rebuild reads it
    changes the version and the commit backs off. A journal that cannot be read now is
    selected like any other (the projection reads it as intact); its rebuild fails and
    counts as a failed attempt."""
    directory = Path(directory)
    version = evidence_version(directory)
    if version is None:
        return None
    recovery = run_recovery(directory, meta)
    if recovery["state"] not in states.RECOVERY_ACTIVE_STATES:
        return None
    return RecoverySelection(directory, dict(meta), tuple(version), recovery)


def selection_holds(selection: RecoverySelection) -> bool:
    """Whether ``selection`` still holds now; the one act-time check. Hold ``run_lock``.

    A report token: report.json is still the validated revision it names. A sweep token:
    the journal version is unchanged and ``run_recovery`` over the current metadata
    equals the selected projection (same state, attempts and retry_at: not released, not
    given up, not counted by another sweeper, report.json neither complete nor
    unreadable). Callers go through ``committing``."""
    directory = selection.directory
    if selection.report_token:
        return report_facts(directory / "report.json") is selection.report
    version = evidence_version(directory)
    if version is None or tuple(version) != selection.journal_version:
        return False
    return run_recovery(directory, read_run_metadata(directory / ".web.json")) == selection.recovery


@contextlib.contextmanager
def committing(selection: RecoverySelection):
    """Hold the run lock and yield whether ``selection`` still holds (``selection_holds``).

    Every sweep write that depends on eligibility or on a report read (publish included)
    happens inside this block, and only when it yields True. A check that cannot read
    (OSError) does not hold: nothing is written and nothing is counted."""
    with run_lock(selection.directory):
        try:
            holds = selection_holds(selection)
        except (OSError, ValueError):
            holds = False
        yield holds


def _run(directory: Path, active_id: str | None, sources: set[str], unknown_source: bool) -> dict | None:
    if directory.name.startswith(".") or directory.is_symlink() or not directory.is_dir():
        return None
    if not any((directory / name).exists() or (directory / name).is_symlink()
               for name in ("report.json", ".web.json")):
        return None
    try:
        modified = directory.stat().st_mtime
    except (FileNotFoundError, NotADirectoryError):
        return None
    try:
        meta = read_run_metadata(directory / ".web.json")
        unreadable_journal_owner = False
    except UnreadableMetadataError:
        meta = {}
        # The failed run's only ownership record may be in this unreadable file.
        unreadable_journal_owner = (directory / "evidence.jsonl").exists()
    meta_run_id = meta.get("run_id") if isinstance(meta.get("run_id"), str) else None
    report = {}
    if (not (meta.get("id") == directory.name and meta.get("started_at") and meta_run_id)
            or (sources and meta_run_id not in sources and directory.name not in sources)):
        report = _fields(directory / "report.json")
    started = _timestamp(meta.get("started_at"), _timestamp(report.get("started_at"), modified))
    kept = (directory / ".keep").exists() or (directory / ".keep").is_symlink()
    reason = None
    if unreadable_journal_owner:
        reason = UNREADABLE_RUN_REASON
    elif not is_giraffe_run(directory, meta, report):
        reason = "not a Giraffe run"
    elif directory.name == active_id:
        reason = "active run"
    elif not _recognized(directory):
        reason = "contains files Giraffe did not write"
    elif kept:
        reason = "kept run"
    elif any(isinstance(identifier, str) and identifier in sources for identifier in
             (directory.name, meta_run_id, report.get("run_id"))):
        reason = "source run of a saved baseline"
    elif unknown_source:
        reason = "saved baseline source could not be read"
    elif meta.get("state") in states.RUN_OWNED_STATES and run_alive(directory, meta, active_id=active_id):
        reason = "run is " + meta["state"]
    elif ((directory / "evidence.jsonl").exists() and not journal_released(directory, meta)
          and report_ownership(directory, meta=meta) != REPORT_OWNS):
        reason = "unrecovered request evidence"
    if not directory.is_dir():
        return None
    return _storage_row(directory, size=run_size(directory), started=started, reason=reason, kept=kept,
                        recovery=run_recovery(directory, meta, active_id=active_id))


UNREADABLE_RUN_REASON = "run files are unreadable"


def _unreadable_run(directory: Path) -> dict | None:
    try:
        if directory.is_symlink() or not directory.is_dir():
            return None
        started = directory.stat().st_mtime
        kept = (directory / ".keep").exists()
        size = run_size(directory)
    except OSError:
        return None
    # Unreadable files: nothing can be decided about recovery, so it reads `none` exactly
    # as History's row for the same run does; protection keeps any evidence.
    return _storage_row(directory, size=size, started=started, reason=UNREADABLE_RUN_REASON, kept=kept,
                        recovery=dict(NO_RECOVERY))


def _storage_row(directory: Path, *, size: int, started: float, reason: str | None, kept: bool,
                 recovery: dict) -> dict:
    """The one storage row shape (`/api/storage`, `giraffe runs list`/`storage`, cleanup),
    for readable and unreadable runs alike, so every reader can rely on every key."""
    return {"id": directory.name, "bytes": size, "recovery": recovery,
            "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
            "protected": reason is not None, "protected_reason": reason, "kept": kept}


def _runs(root: Path, active_id: str | None) -> list[dict]:
    try:
        directories = list(root.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return []
    sources, unknown_source = _baseline_sources(root)
    rows = []
    for directory in directories:
        try:
            rows.append(_run(directory, active_id, sources, unknown_source))
        except (OSError, ValueError, TypeError, RecursionError):
            # One unreadable run is protected from cleanup; the rest still list.
            rows.append(_unreadable_run(directory))
    return sorted((row for row in rows if row is not None),
                  key=lambda row: (row["started_at"], row["id"]), reverse=True)


def _disk_usage(root: Path):
    while not root.exists():
        if root.parent == root:
            break
        root = root.parent
    return shutil.disk_usage(root)


def remove_abandoned_pages(root: Path | str) -> None:
    """remove_abandoned_page_temporaries for every run folder listed under `root`."""
    try:
        directories = list(Path(root).iterdir())
    except OSError:
        return
    for directory in directories:
        # The folders `_run` lists: visible, real directories with a report or run status.
        if (not directory.name.startswith(".") and not directory.is_symlink() and directory.is_dir()
                and any((directory / name).exists() for name in ("report.json", ".web.json"))):
            remove_abandoned_page_temporaries(directory)


def storage_summary(root: Path | str, *, active_id: str | None = None, limits: dict,
                    auto_cleanup: dict | None = None) -> dict:
    root = Path(root).resolve()
    runs = _runs(root, active_id)
    seen = set()
    runs_bytes = sum(run_size(root / run["id"], seen=seen) for run in runs)
    baseline_logical = run_size(root / ".baselines")
    baseline_bytes = run_size(root / ".baselines", seen=seen)
    return {"runs": runs, "runs_bytes": runs_bytes,
            "baselines_bytes": baseline_bytes,
            "baselines_shared_bytes": baseline_logical - baseline_bytes,
            "free_bytes": _disk_usage(root).free,
            "limits": DEFAULT_LIMITS | limits, "auto_cleanup": auto_cleanup or {}}


def automatic_cleanup(root: Path | str, policy: dict, *, active_id: str,
                      stop_requested: Callable[[], bool] | None = None) -> dict:
    """Apply only explicitly configured criteria, protecting the triggering run."""
    if not policy:
        return {"deleted": [], "skipped": [], "bytes_freed": 0}
    plan = cleanup_plan(root, active_id=active_id, **policy)
    return apply_cleanup(root, [row["id"] for row in plan["candidates"]],
                         active_id=active_id, stop_requested=stop_requested, **policy)


def check_start(root: Path | str, limits: dict) -> None:
    configured = DEFAULT_LIMITS | limits
    maximum, minimum = configured["max_total_storage"], configured["min_free_disk"]
    if not maximum and not minimum:
        return
    root = Path(root).resolve()
    summary = storage_summary(root, limits=configured)
    if maximum and summary["runs_bytes"] > maximum:
        raise ValueError(f"Saved runs use {summary['runs_bytes']} bytes on disk, exceeding the "
                         f"{maximum}-byte limit. Use giraffe cleanup or Clean up in Runs before starting.")
    if minimum and summary["free_bytes"] < minimum:
        raise ValueError(f"Free disk is {summary['free_bytes']} bytes, below the {minimum}-byte minimum. "
                         "Use giraffe cleanup or Clean up in Runs before starting.")


def cleanup_plan(root: Path | str, *, older_than_days: int | None = None, keep_latest: int | None = None,
                 max_total_bytes: int | None = None, active_id: str | None = None) -> dict:
    if isinstance(max_total_bytes, int) and max_total_bytes <= 0:
        raise ValueError("Cleanup max total must be greater than 0; use --older-than 0 to remove all unprotected runs")
    for value in (older_than_days, keep_latest, max_total_bytes):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError("Cleanup criteria must be non-negative integers")
    root = Path(root).resolve()
    runs = _runs(root, active_id)
    cutoff = datetime.now(timezone.utc).timestamp() - (older_than_days or 0) * 86400
    candidates = {}
    for index, run in enumerate(runs):
        if run["protected"]:
            continue
        reasons = []
        if older_than_days is not None and _timestamp(run["started_at"], 0) < cutoff:
            reasons.append("older_than_days")
        if keep_latest is not None and index >= keep_latest:
            reasons.append("keep_latest")
        if reasons:
            candidates[run["id"]] = run | {"criterion": ", ".join(reasons)}

    inventories = {run["id"]: _file_sizes(root / run["id"]) for run in runs}
    sizes = {}
    references = Counter()
    for inventory in inventories.values():
        sizes.update(inventory)
        references.update(inventory.keys())
    total = remaining = sum(sizes.values())

    def remove(identifier):
        nonlocal remaining
        for identity in inventories[identifier]:
            references[identity] -= 1
            if references[identity] == 0:
                remaining -= sizes[identity]

    for identifier in candidates:
        remove(identifier)
    if max_total_bytes is not None:
        for run in reversed(runs):
            if remaining <= max_total_bytes:
                break
            if run["protected"] or run["id"] in candidates:
                continue
            candidates[run["id"]] = run | {"criterion": "max_total_bytes"}
            remove(run["id"])
    ordered = [candidates[run["id"]] for run in reversed(runs) if run["id"] in candidates]
    return {"candidates": ordered,
            "protected": [run | {"reason": run["protected_reason"]} for run in runs if run["protected"]],
            "bytes_freed": total - remaining, "runs_bytes_after": remaining}


def apply_cleanup(root: Path | str, ids: list[str], *,
                  stop_requested: Callable[[], bool] | None = None, **criteria) -> dict:
    root = Path(root).resolve()
    plan = cleanup_plan(root, **criteria)
    candidates = {run["id"]: run for run in plan["candidates"]}
    protected = {run["id"]: run for run in plan["protected"]}
    remove_abandoned_pages(root)
    deleted, skipped = [], []

    def stored_bytes():
        seen = set()
        total = sum(run_size(root / row["id"], seen=seen)
                    for row in _runs(root, criteria.get("active_id")))
        return total, total + run_size(root / ".baselines", seen=seen)

    _, before = stored_bytes()
    for identifier in dict.fromkeys(ids):
        if stop_requested is not None and stop_requested():
            skipped.append({"id": identifier, "reason": "cleanup cancelled"})
            continue
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            skipped.append({"id": identifier, "reason": "invalid run id"})
            continue
        candidate = candidates.get(identifier)
        if candidate is None:
            skipped.append({"id": identifier, "reason": protected.get(identifier, {}).get(
                "reason", "no longer a cleanup candidate")})
            continue
        directory = root / identifier
        sources, unknown_source = _baseline_sources(root)
        current = _run(directory, criteria.get("active_id"), sources, unknown_source)
        reason = current["protected_reason"] if current else "run directory unavailable"
        if not reason and current["started_at"] != candidate["started_at"]:
            reason = "run changed since cleanup plan"
        if not reason and (directory.resolve().parent != root or not _recognized(directory)):
            reason = "contains files Giraffe did not write"
        if reason:
            skipped.append({"id": identifier, "reason": reason})
            continue
        try:
            shutil.rmtree(directory)
        except OSError as error:
            skipped.append({"id": identifier, "reason": str(error)})
        else:
            deleted.append(identifier)
    remaining, after = stored_bytes()
    return {"deleted": deleted, "skipped": skipped, "bytes_freed": max(0, before - after),
            "runs_bytes_after": remaining}


def set_kept(directory: Path | str, kept: bool) -> None:
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir() or is_baseline_path(directory):
        raise ValueError("Run directory unavailable")
    marker = directory / ".keep"
    if marker.is_symlink():
        raise ValueError("Keep marker must not be a symlink")
    if kept:
        marker.touch()
    else:
        version = evidence_version(directory)
        meta = _read(directory / ".web.json")
        if version is not None and report_ownership(directory, meta=meta) != REPORT_OWNS:
            if not is_giraffe_run(directory, meta):
                raise ValueError("Cannot release the evidence journal: the run's .web.json does not name this "
                                 "folder, so no release can be recorded. Rebuild its report with "
                                 "`giraffe report RUN_DIR`, or delete the folder by hand.")
            # Release only this journal version; later evidence is protected again.
            update_metadata(directory, {"released_evidence": version})
        marker.unlink(missing_ok=True)
