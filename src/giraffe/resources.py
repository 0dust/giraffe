"""Best-effort process RAM measurements without optional dependencies."""

from __future__ import annotations

import asyncio
import ctypes
import os
import sys
import threading
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timedelta, timezone
from operator import itemgetter
from pathlib import Path
from typing import Callable

from . import clock
from .caps import MAX_SANITIZE_STRING_CHARS


SAMPLING = "about once per second; short spikes between samples can be missed"


def memory_measurement(measured: bool) -> str:
    return "sampled process RSS" if measured else "not measured on this platform"


def with_export_peaks(resources: dict, peaks: dict) -> dict:
    """A run's saved ``resources`` plus the memory peaks of writing its report."""
    return {**resources,
            "sampled_peak_rss_bytes": {**resources.get("sampled_peak_rss_bytes", {}), **peaks},
            "memory_measurement": (resources.get("memory_measurement")
                                   or memory_measurement(peaks.get("export") is not None)),
            "sampling": SAMPLING}


class _ProcessMemoryCounters(ctypes.Structure):
    """Windows PROCESS_MEMORY_COUNTERS from psapi.h. Working sets are in bytes."""
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _windows_memory_counters() -> _ProcessMemoryCounters | None:
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    query = kernel.K32GetProcessMemoryInfo
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_uint32]
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return counters
    return None


def current_rss_bytes() -> int | None:
    try:
        if sys.platform.startswith("linux"):
            resident = int(Path("/proc/self/statm").read_text().split()[1])
            value = resident * os.sysconf("SC_PAGE_SIZE")
        elif sys.platform == "darwin":
            class TaskBasicInfo(ctypes.Structure):
                _fields_ = [("virtual_size", ctypes.c_uint64), ("resident_size", ctypes.c_uint64),
                            ("resident_size_max", ctypes.c_uint64), ("user_time", ctypes.c_int * 2),
                            ("system_time", ctypes.c_int * 2), ("policy", ctypes.c_int),
                            ("suspend_count", ctypes.c_int)]

            library = ctypes.CDLL(None)
            library.mach_task_self.restype = ctypes.c_uint
            library.task_info.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_uint)]
            library.task_info.restype = ctypes.c_int
            info = TaskBasicInfo()
            count = ctypes.c_uint(ctypes.sizeof(info) // ctypes.sizeof(ctypes.c_int))
            if library.task_info(library.mach_task_self(), 20, ctypes.byref(info), ctypes.byref(count)):
                return None
            value = info.resident_size
        elif sys.platform == "win32":
            counters = _windows_memory_counters()
            value = counters.WorkingSetSize if counters else 0
        else:
            return None
        return int(value) if value > 0 else None
    except Exception:
        return None


def peak_rss_bytes() -> int | None:
    try:
        if sys.platform == "win32":
            counters = _windows_memory_counters()
            if counters and counters.PeakWorkingSetSize:
                return counters.PeakWorkingSetSize
            return None
        if sys.platform not in {"linux", "darwin"}:
            return None
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        value *= 1 if sys.platform == "darwin" else 1024
        return int(value) if value > 0 else None
    except Exception:
        return None


class PhaseSampler:
    def __init__(self, phase: str, *, interval: float = 1.0,
                 on_sample: Callable[[int | None], None] | None = None):
        self.phase = phase
        self.peaks: dict[str, int | None] = {phase: None}
        self.last_rss_bytes: int | None = None
        self.interval = interval
        self.on_sample = on_sample
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    def sample(self):
        with self._lock:
            value = current_rss_bytes()
            self.last_rss_bytes = value
            if value is not None:
                self.peaks[self.phase] = max(self.peaks.get(self.phase) or 0, value)
            callback = self.on_sample
            if callback:
                callback(value)
        return value

    def detach(self):
        with self._lock:
            self.on_sample = None

    def set_phase(self, phase: str):
        with self._lock:
            self.sample()
            self.phase = phase
            self.peaks.setdefault(phase, None)
            self.sample()

    def _poll(self):
        while not self._stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.initial_rss_bytes = self.sample()
        self._thread = threading.Thread(target=self._poll, name="giraffe-ram", daemon=True)
        self._thread.start()
        return self

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.sample()

    def __exit__(self, *_):
        self.close()


# Host-wide RAM and swap on the machine running Giraffe. Readings describe the
# inference host only for loopback targets; they are context, never a verdict.
LOCAL_HOST_LABEL = "Machine running Giraffe"
LOCAL_SOURCE = "giraffe-local-sampler"
LOCAL_WINDOW = "this target's requests"
HOST_METRICS = ("ram", "swap")


def _host_reading(total, used, definition):
    if (isinstance(total, int) and isinstance(used, int) and not isinstance(total, bool)
            and not isinstance(used, bool) and 0 <= used <= total):
        return {"total_bytes": total, "used_bytes": used, "definition": definition}
    return None


def parse_meminfo(text: str) -> dict:
    """RAM (MemTotal − MemAvailable) and swap (SwapTotal − SwapFree) from ``/proc/meminfo``."""
    values = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[name.strip()] = int(parts[0]) * (1024 if parts[1:2] == ["kB"] else 1)

    def reading(total, free, definition):
        if total not in values or free not in values:
            return None
        return _host_reading(values[total], values[total] - values[free], definition)
    return {"ram": reading("MemTotal", "MemAvailable", "linux-memtotal-minus-memavailable"),
            "swap": reading("SwapTotal", "SwapFree", "linux-swaptotal-minus-swapfree")}


class _VMStatistics64(ctypes.Structure):
    """``struct vm_statistics64`` from mach/vm_statistics.h; counts are pages."""
    _fields_ = [("free_count", ctypes.c_uint32), ("active_count", ctypes.c_uint32),
                ("inactive_count", ctypes.c_uint32), ("wire_count", ctypes.c_uint32),
                ("zero_fill_count", ctypes.c_uint64), ("reactivations", ctypes.c_uint64),
                ("pageins", ctypes.c_uint64), ("pageouts", ctypes.c_uint64),
                ("faults", ctypes.c_uint64), ("cow_faults", ctypes.c_uint64),
                ("lookups", ctypes.c_uint64), ("hits", ctypes.c_uint64), ("purges", ctypes.c_uint64),
                ("purgeable_count", ctypes.c_uint32), ("speculative_count", ctypes.c_uint32),
                ("decompressions", ctypes.c_uint64), ("compressions", ctypes.c_uint64),
                ("swapins", ctypes.c_uint64), ("swapouts", ctypes.c_uint64),
                ("compressor_page_count", ctypes.c_uint32), ("throttled_count", ctypes.c_uint32),
                ("external_page_count", ctypes.c_uint32), ("internal_page_count", ctypes.c_uint32),
                ("total_uncompressed_pages_in_compressor", ctypes.c_uint64)]


class _SwapUsage(ctypes.Structure):
    """``struct xsw_usage`` from sys/sysctl.h, returned by ``vm.swapusage``."""
    _fields_ = [("total", ctypes.c_uint64), ("avail", ctypes.c_uint64), ("used", ctypes.c_uint64),
                ("pagesize", ctypes.c_uint32), ("encrypted", ctypes.c_int32)]


_mach = None


def _macos_library():
    """libSystem with one cached host port: each ``mach_host_self()`` call adds a send right."""
    global _mach
    if _mach is None:
        library = ctypes.CDLL(None)
        library.mach_host_self.restype = ctypes.c_uint
        library.host_statistics64.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p,
                                              ctypes.POINTER(ctypes.c_uint)]
        library.host_statistics64.restype = ctypes.c_int
        library.host_page_size.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_size_t)]
        library.host_page_size.restype = ctypes.c_int
        library.sysctlbyname.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                         ctypes.c_void_p, ctypes.c_size_t]
        library.sysctlbyname.restype = ctypes.c_int
        _mach = library, library.mach_host_self()
    return _mach


def _sysctl(library, name, value):
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if library.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0) or size.value != ctypes.sizeof(value):
        raise OSError(f"sysctl {name.decode()} failed")
    return value


def _macos_ram(library, host):
    total = _sysctl(library, b"hw.memsize", ctypes.c_uint64()).value
    page = ctypes.c_size_t()
    stats = _VMStatistics64()
    count = ctypes.c_uint(ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_int))
    if library.host_page_size(host, ctypes.byref(page)) or library.host_statistics64(host, 4, ctypes.byref(stats), ctypes.byref(count)):
        return None  # 4 is HOST_VM_INFO64
    # Activity Monitor's "Memory Used": app memory + wired + compressed.
    pages = stats.internal_page_count - stats.purgeable_count + stats.wire_count + stats.compressor_page_count
    return _host_reading(int(total), int(pages * page.value), "macos-app-wired-compressed")


def _macos_swap(library):
    swap = _sysctl(library, b"vm.swapusage", _SwapUsage())
    return _host_reading(int(swap.total), int(swap.used), "macos-vm-swapusage")


def host_memory() -> dict:
    """Host-wide RAM and swap readings; each is independent and ``None`` when unmeasured. Never raises."""
    result = {"ram": None, "swap": None}
    try:
        if sys.platform.startswith("linux"):
            result.update(parse_meminfo(Path("/proc/meminfo").read_text()))
        elif sys.platform == "darwin":
            library, host = _macos_library()
            for metric, read in (("ram", lambda: _macos_ram(library, host)), ("swap", lambda: _macos_swap(library))):
                try:
                    result[metric] = read()
                except Exception:
                    result[metric] = None
    except Exception:
        pass
    return result


def host_os() -> str:
    import platform
    return {"Darwin": "macOS"}.get(platform.system(), platform.system() or "unknown")


def is_loopback_url(url: str) -> bool:
    """Whether a target URL names this machine: ``localhost``, ``*.localhost`` or a loopback IP literal."""
    import ipaddress
    from urllib.parse import urlsplit
    try:
        host = (urlsplit(url).hostname or "").rstrip(".").lower()
        if host == "localhost" or host.endswith(".localhost"):
            return True
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _span_at(offset, spans):
    """Find the half-open span containing an offset in the sorted, disjoint request spans."""
    index = bisect_right(spans, offset, key=itemgetter(0)) - 1
    if index >= 0:
        start, end = spans[index]
        if end is None or offset < end:
            return start, end
    return None


def in_spans(offset, spans) -> bool:
    return _span_at(offset, spans) is not None


def spans_intersect(left, right) -> bool:
    """Scan two ordered span lists once, advancing past the earlier end each time."""
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        b = float("inf") if b is None else b
        d = float("inf") if d is None else d
        if max(a, c) < min(b, d):
            return True
        if b <= d:
            i += 1
        else:
            j += 1
    return False


class _HostWindow:
    """Readings credited to one target: start, peak (with the capacity at that reading) and end per metric."""

    def __init__(self):
        self.metrics = {metric: None for metric in HOST_METRICS}
        self.attempted = 0
        self.first = self.last = None

    def add(self, reading, offset):
        self.attempted += 1
        self.first = self.first if self.first is not None else offset
        self.last = offset
        for metric in HOST_METRICS:
            value = (reading or {}).get(metric)
            row = self.metrics[metric]
            if not value or (row and row["definition"] != value["definition"]):
                continue
            used = value["used_bytes"]
            if row is None:
                row = self.metrics[metric] = {"definition": value["definition"], "unit": "bytes",
                                              "start_used_bytes": used, "peak_used_bytes": used,
                                              "peak_total_bytes": value["total_bytes"], "end_used_bytes": used,
                                              "samples": 0}
            elif used > row["peak_used_bytes"]:
                row["peak_used_bytes"], row["peak_total_bytes"] = used, value["total_bytes"]
            row["end_used_bytes"] = used
            row["samples"] += 1

    def metric(self, metric, reason, coverage_reason=None):
        """Complete coverage: every attempt due in the window succeeded for this metric."""
        row = self.metrics[metric]
        if row is None:
            return {"state": "not_measured", "reason": reason}
        result = {**row, "attempted": self.attempted,
                  "coverage_complete": row["samples"] == self.attempted and coverage_reason is None}
        if coverage_reason is not None:
            result["coverage_reason"] = coverage_reason
        return result


class HostMemoryTracker:
    """Request spans for every target, and host RAM and swap read on a dedicated thread for local targets.

    Request hooks record merged in-flight intervals as offsets from the run origin and wake the
    reader. An attempt is due if it starts in a target's span. Its value is usable only if it also
    finishes in that span. Stopping freezes the log without waiting for an outstanding OS read.
    """

    def __init__(self, local, origin: float, *, interval: float = 1.0):
        self.local = frozenset(local)
        self.origin, self.interval = origin, interval
        self.spans: dict[str, list[list]] = {}
        self.readings: list[tuple[float, float | None, dict | None]] = []
        self._start_failed = False
        self._reading_lock = threading.Lock()  # publication and stop only, never held during a host read
        self._open = Counter()
        self._local_open = 0
        self._wake, self._stop = threading.Event(), threading.Event()
        self._thread: threading.Thread | None = None

    def request_started(self, name: str):
        if not self._open[name]:
            self.spans.setdefault(name, []).append([clock.monotonic() - self.origin, None])
            if name in self.local:
                self._local_open += 1
                self._wake.set()
        self._open[name] += 1

    def request_finished(self, name: str):
        self._open[name] -= 1
        if not self._open[name]:
            self.spans[name][-1][1] = clock.monotonic() - self.origin
            if name in self.local:
                self._local_open -= 1

    def start(self):
        if self.local:
            if sys.platform == "darwin":
                try:
                    _macos_library()  # load libSystem now, not during the first request
                except Exception:
                    pass
            self._thread = threading.Thread(target=self._poll, name="giraffe-host-memory", daemon=True)
            try:
                self._thread.start()
            except (RuntimeError, OSError):
                self._thread = None
                self._start_failed = True
        return self

    def stop(self):
        """Freeze pending attempts as failed. A late read must never change an emitted report."""
        with self._reading_lock:
            self._stop.set()
        self._wake.set()

    async def close(self, timeout: float = 1.0):
        """Bound both the join and any wait for the executor to start it."""
        self.stop()
        if self._thread is not None and self._thread.is_alive():
            try:
                async with asyncio.timeout(timeout):
                    await asyncio.to_thread(self._thread.join, timeout)
            except TimeoutError:
                pass  # the daemon can finish later without changing the frozen log

    def _poll(self):
        while not self._stop.is_set():
            self._wake.wait(self.interval)
            self._wake.clear()
            with self._reading_lock:
                if self._stop.is_set():
                    return
                if not self._local_open:
                    continue
                t0 = clock.monotonic() - self.origin
                self.readings.append((t0, None, None))
            reading = host_memory()
            t1 = clock.monotonic() - self.origin
            with self._reading_lock:
                if self._stop.is_set():
                    return
                self.readings[-1] = (t0, t1, reading)

    def record(self, name: str) -> dict:
        spans = self.spans.get(name, [])
        window = _HostWindow()
        incomplete = None
        for t0, t1, reading in self.readings:
            span = _span_at(t0, spans)
            if span is None:
                continue
            if t1 is None or (span[1] is not None and t1 > span[1]):
                incomplete = "A host reading did not finish within the same request window."
                reading = None
            window.add(reading, t0)
        now, offset_now = datetime.now(timezone.utc), clock.monotonic() - self.origin

        def wall(offset):
            return (now - timedelta(seconds=offset_now - offset)).isoformat()
        result = {"scope": "host-wide", "source": LOCAL_SOURCE,
                  "host": {"label": LOCAL_HOST_LABEL, "os": host_os()},
                  "window": {"definition": LOCAL_WINDOW, "interval_seconds": self.interval,
                             "elapsed_seconds": (window.last - window.first) if window.attempted else None,
                             "started_at": wall(window.first) if window.attempted else None,
                             "finished_at": wall(window.last) if window.attempted else None}}
        reason = ("No host reading started while this target's requests were in flight." if not window.attempted
                  else "Not measured on this platform or the measurement failed.")
        if self._start_failed:
            reason = "The local host memory reader could not start."
        for metric in HOST_METRICS:
            result[metric] = window.metric(metric, incomplete or reason, incomplete)
        return result


def not_measured_host_memory(reason: str) -> dict:
    return {"scope": "host-wide", "source": None, "state": "not_measured", "reason": reason,
            **{metric: {"state": "not_measured", "reason": reason} for metric in HOST_METRICS}}


HOST_MEMORY_INTERPRETATION = ("Host-wide memory includes every process on that host, including Giraffe when the "
                              "target is local. It is context and does not change the comparison outcome.")
SAVED_BEFORE_HOST_MEMORY = "{} run was saved before host memory was recorded; rerun it."
HOST_MEMORY_OVERLAP_NOTE = "Host-wide peaks include other targets that ran at the same time."
HOST_MEMORY_CAPACITY_NOTE = "Different hosts or capacity: compare the totals before reading the difference."
HOST_SWAP_CAPACITY_NOTE = "Reported swap capacity changed."


def _public_fields(record, *, text=(), integers=(), seconds=(), flags=()):
    if not isinstance(record, dict):
        return None
    from .deployment import sanitize

    value = {key: child for key in text if key in record and
             ((child := record[key]) is None or isinstance(child, str) and len(child) <= MAX_SANITIZE_STRING_CHARS)}
    for key in integers + seconds:
        if key in record and ((child := record[key]) is None or
                              (type(child) is int or key in seconds and type(child) is float) and abs(child) < 2**63):
            value[key] = child
    value.update({key: record[key] for key in flags if key in record and type(record[key]) in (bool, type(None))})
    return sanitize(value)


def _public_metric(record):
    return _public_fields(record, text=("definition", "unit", "coverage_reason", "state", "reason"),
                          integers=("start_used_bytes", "peak_used_bytes", "peak_total_bytes", "end_used_bytes",
                                    "samples", "attempted"), flags=("coverage_complete",))


def public_host_memory(record) -> dict | None:
    """Displayable evidence, excluding private host identity and internal workload matching data."""
    value = _public_fields(record, text=("scope", "source", "state", "reason"))
    if value is None:
        return None
    if "host" in record:
        value["host"] = _public_fields(record["host"], text=("label", "os"))
    if "window" in record:
        value["window"] = _public_fields(record["window"], text=("definition", "started_at", "finished_at"),
                                         integers=("requests", "cut_requests"),
                                         seconds=("interval_seconds", "elapsed_seconds"),
                                         flags=("overlapping_targets", "stopped_early"))
    for metric in HOST_METRICS:
        if metric in record:
            value[metric] = _public_metric(record[metric])
    return value


def public_host_memory_comparison(comparison) -> dict | None:
    """The public comparison for new and saved reports, with the original recorded delta."""
    if not isinstance(comparison, dict):
        return None
    metrics = comparison.get("metrics")
    rows = {}
    for metric in HOST_METRICS:
        row = metrics.get(metric) if isinstance(metrics, dict) else None
        if not isinstance(row, dict):
            continue
        rows[metric] = {**_public_fields(row, integers=("difference_bytes",), text=("reason", "note")),
                        **{side: _public_metric(_measured(row.get(side))) for side in ("baseline", "current")}}
    return {"baseline": public_host_memory(comparison.get("baseline")),
            "current": public_host_memory(comparison.get("current")),
            "metrics": rows, "interpretation": HOST_MEMORY_INTERPRETATION}


def _measured(value):
    # Early saved reports only carried the last capacity, which may differ from capacity at peak.
    if not isinstance(value, dict) or not all(isinstance(value.get(key), str) and value[key]
                                              for key in ("definition", "unit")):
        return None
    required = ("start_used_bytes", "peak_used_bytes", "peak_total_bytes")
    return value if all(type(value.get(key)) is int and 0 <= value[key] < 2**63 for key in required) else None


def _sampling(record):
    if record is None:
        return None
    window = _window(record)
    source, definition, interval = record.get("source"), window.get("definition"), window.get("interval_seconds")
    if (all(isinstance(value, str) and 0 < len(value) <= MAX_SANITIZE_STRING_CHARS for value in (source, definition))
            and type(interval) in (int, float) and 0 < interval < 2**63):
        return source, definition, interval
    return None


def _overlapped(record):
    return _window(record).get("overlapping_targets") is True


def _coverage_reason(old, new):
    for side, row in (("baseline", old), ("current", new)):
        if isinstance(reason := row.get("coverage_reason"), str) and reason:
            return f"Incomplete coverage in the {side} run: {reason[:1].lower()}{reason[1:]}"
    if any(type(row.get(key)) is not int or not 0 < row[key] < 2**63
           for row in (old, new) for key in ("samples", "attempted")):
        return "Host-reading counts are missing or invalid. Rerun the affected run to compare host memory."
    return (f"Incomplete coverage (baseline {old.get('samples')} of {old.get('attempted')}, "
            f"current {new.get('samples')} of {new.get('attempted')} readings)")


def _unmeasured_reason(record, metric):
    """A side's own not-measured reason, without its final period, starting lowercase."""
    row = record.get(metric) if isinstance(record.get(metric), dict) else {}
    if "peak_used_bytes" in row and "peak_total_bytes" not in row:
        return "capacity at the peak was not recorded"
    reason = row.get("reason") or record.get("reason")
    if not isinstance(reason, str):
        return ""
    reason = reason.rstrip(".")
    return reason[:1].lower() + reason[1:]


def _not_measured(baseline, current, metric, old, new):
    reasons = {side: _unmeasured_reason(record, metric)
               for side, record, value in (("baseline", baseline, old), ("current", current, new)) if not value}
    if len(reasons) == 2:
        if reasons["baseline"] == reasons["current"]:
            return "Not measured in either run" + (f": {reasons['current']}" if reasons["current"] else "")
        return f"Not measured in either run (baseline: {reasons['baseline'] or 'not recorded'}; current: {reasons['current'] or 'not recorded'})"
    (side, reason), = reasons.items()
    return f"Not measured in the {side} run" + (f": {reason}" if reason else "")


def _window(record):
    window = record.get("window")
    return window if isinstance(window, dict) else {}


def _workload_reason(baseline, current):
    """Why the two runs did not cover the same portion of this target's workload, if they did not."""
    for side, record in (("baseline", baseline), ("current", current)):
        window = _window(record)
        if window.get("stopped_early") is True:
            return f"The {side} run stopped before this target's requests finished."
        if type(window.get("cut_requests")) is int and window["cut_requests"] > 0:
            return f"The {side} run stopped while this target's requests were in flight."
    if any(not isinstance(window.get("workload"), dict) or not window["workload"]
           or type(window.get("requests")) is not int
           or window["requests"] <= 0 or type(window.get("cut_requests")) is not int or window["cut_requests"] < 0
           for window in (_window(baseline), _window(current))):
        return "One run lacks request coverage information. Rerun it to compare host memory."
    if _window(baseline).get("workload") != _window(current).get("workload"):
        return (f"The runs covered different portions of this target's workload (baseline "
                f"{_window(baseline).get('requests')} requests, current {_window(current).get('requests')}).")
    return None


def host_memory_comparison(current, baseline, *, current_target=True, baseline_target=True) -> dict:
    """Baseline and current host RAM and swap, compared independently. A peak difference needs the
    same source, definition, unit, window and interval, no request cut by a stop on either side, the
    same portion of the workload, complete coverage and the same overlap state. Descriptive only.

    ``*_target`` is False when that report has no observations for this target at all."""
    current = current if isinstance(current, dict) else None
    baseline = baseline if isinstance(baseline, dict) else None
    old_sampling, new_sampling = _sampling(baseline), _sampling(current)
    metrics = {}
    for metric in HOST_METRICS:
        old, new = (_measured((record or {}).get(metric)) for record in (baseline, current))
        row = {"baseline": old, "current": new, "difference_bytes": None, "reason": None, "note": None}
        if not (baseline_target and current_target):
            row["reason"] = f"Target is absent from the {'baseline' if not baseline_target else 'current'} run"
        elif baseline is None or current is None:
            row["reason"] = SAVED_BEFORE_HOST_MEMORY.format("Baseline" if baseline is None else "Current")
        elif not (old and new):
            row["reason"] = _not_measured(baseline, current, metric, old, new)
        elif (old["definition"], old.get("unit")) != (new["definition"], new.get("unit")):
            row["reason"] = f"Different measurement definitions ({old['definition']} vs {new['definition']})"
        elif old_sampling is None or new_sampling is None:
            row["reason"] = "Sampling source, window, or interval is missing. Rerun the affected run to compare host memory."
        elif old_sampling != new_sampling:
            row["reason"] = "Different sampling sources or windows"
        elif reason := _workload_reason(baseline, current):
            row["reason"] = reason
        elif not all(value.get("coverage_complete") is True and type(value.get("samples")) is int
                     and type(value.get("attempted")) is int and 0 < value["samples"] == value["attempted"] < 2**63
                     for value in (old, new)):
            row["reason"] = _coverage_reason(old, new)
        elif _overlapped(baseline) != _overlapped(current):
            side = "current" if _overlapped(current) else "baseline"
            row["reason"] = f"Other targets ran during this target's requests in the {side} run"
        else:
            row["difference_bytes"] = new["peak_used_bytes"] - old["peak_used_bytes"]
            hosts = [(record["host"].get("label") if isinstance(record.get("host"), dict) else None)
                     for record in (baseline, current)]
            notes = [HOST_MEMORY_OVERLAP_NOTE] if _overlapped(current) else []
            capacity_changed = old.get("peak_total_bytes") != new.get("peak_total_bytes")
            if hosts[0] != hosts[1] or (capacity_changed and metric != "swap"):
                notes.append(HOST_MEMORY_CAPACITY_NOTE)
            if capacity_changed and metric == "swap":
                notes.append(HOST_SWAP_CAPACITY_NOTE)
            row["note"] = " ".join(notes) or None
        metrics[metric] = row
    return public_host_memory_comparison({"baseline": baseline, "current": current, "metrics": metrics})
