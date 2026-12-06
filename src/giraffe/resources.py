"""Best-effort process RAM measurements without optional dependencies."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Callable


SAMPLING = "about once per second; short spikes between samples can be missed"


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


class _HostWindow:
    def __init__(self):
        self.metrics = {metric: None for metric in HOST_METRICS}
        self.first = self.last = None
        self.overlapped = False

    def add(self, reading, at, elapsed, active):
        self.first = self.first or (at, elapsed)
        self.last = (at, elapsed)
        self.overlapped = self.overlapped or len(active) > 1
        for metric in HOST_METRICS:
            value = reading.get(metric)
            row = self.metrics[metric]
            if not value or (row and row["definition"] != value["definition"]):
                continue
            if row is None:
                row = self.metrics[metric] = {"definition": value["definition"], "unit": "bytes",
                                              "total_bytes": value["total_bytes"], "total_changed": False,
                                              "start_used_bytes": value["used_bytes"], "peak_used_bytes": value["used_bytes"],
                                              "end_used_bytes": value["used_bytes"], "samples": 0}
            row["total_changed"] = row["total_changed"] or row["total_bytes"] != value["total_bytes"]
            row["total_bytes"] = value["total_bytes"]
            row["peak_used_bytes"] = max(row["peak_used_bytes"], value["used_bytes"])
            row["end_used_bytes"] = value["used_bytes"]
            row["samples"] += 1


class HostMemoryTracker:
    """Credits host readings, tagged at sample time, to the loopback targets whose requests were running."""

    def __init__(self, names, interval: float):
        self.names = tuple(names)
        self.interval = interval
        self.stopped = False
        self.windows = {name: _HostWindow() for name in self.names}

    def tag(self, running: Callable[[str], bool], at: str, elapsed: float):
        """Called on the sampler thread: one reading with the targets running now, or ``None``."""
        if self.stopped or not self.names:
            return None
        active = tuple(name for name in self.names if running(name))
        return (host_memory(), active, at, elapsed) if active else None

    def add(self, tagged):
        reading, active, at, elapsed = tagged
        for name in active:
            self.windows[name].add(reading, at, elapsed, active)

    def record(self, name: str) -> dict:
        window = self.windows[name]
        result = {"scope": "host-wide", "source": LOCAL_SOURCE,
                  "host": {"label": LOCAL_HOST_LABEL, "os": host_os()},
                  "window": {"definition": LOCAL_WINDOW, "interval_seconds": self.interval,
                             "elapsed_seconds": (window.last[1] - window.first[1]) if window.first else None,
                             "started_at": window.first[0] if window.first else None,
                             "finished_at": window.last[0] if window.last else None,
                             **({"overlapping_targets": True} if window.overlapped else {})}}
        reason = ("No sample fell inside this target's requests." if window.first is None
                  else "Not measured on this platform or the measurement failed.")
        for metric in HOST_METRICS:
            result[metric] = window.metrics[metric] or {"state": "not_measured", "reason": reason}
        return result


def not_measured_host_memory(reason: str) -> dict:
    return {"scope": "host-wide", "source": None, "state": "not_measured", "reason": reason,
            **{metric: {"state": "not_measured", "reason": reason} for metric in HOST_METRICS}}


HOST_MEMORY_INTERPRETATION = ("Host-wide memory includes every process on that host, including Giraffe when the "
                              "target is local. It is context and does not change the comparison outcome.")


def _measured(record, metric):
    value = record.get(metric) if isinstance(record, dict) else None
    return value if isinstance(value, dict) and isinstance(value.get("peak_used_bytes"), int) else None


def _sampling(record):
    window = record.get("window") or {}
    return record.get("source"), window.get("definition"), window.get("interval_seconds")


def host_memory_comparison(current, baseline) -> dict:
    """Baseline and current host RAM and swap, compared independently; a difference needs the same
    source, definition, unit, window and interval. Descriptive only."""
    current = current if isinstance(current, dict) else None
    baseline = baseline if isinstance(baseline, dict) else None
    metrics = {}
    for metric in HOST_METRICS:
        old, new = _measured(baseline, metric), _measured(current, metric)
        row = {"baseline": old, "current": new, "difference_bytes": None, "reason": None, "note": None}
        if not (old or new):
            row["reason"] = "Not measured in either run"
        elif not old:
            row["reason"] = "Not measured in the baseline run"
        elif not new:
            row["reason"] = "Not measured in the current run"
        elif (old["definition"], old.get("unit")) != (new["definition"], new.get("unit")):
            row["reason"] = f"Different measurement definitions ({old['definition']} vs {new['definition']})"
        elif _sampling(baseline) != _sampling(current):
            row["reason"] = "Different sampling sources or windows"
        else:
            row["difference_bytes"] = new["peak_used_bytes"] - old["peak_used_bytes"]
            hosts = [(record.get("host") or {}).get("label") for record in (baseline, current)]
            if hosts[0] != hosts[1] or old["total_bytes"] != new["total_bytes"] or old.get("total_changed") or new.get("total_changed"):
                row["note"] = "Different hosts or capacity: compare the totals before reading the difference."
        metrics[metric] = row
    return {"baseline": baseline, "current": current, "metrics": metrics,
            "interpretation": HOST_MEMORY_INTERPRETATION}
