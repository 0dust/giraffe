"""pytest plugin for scripts/timing_mutants.py (enabled with ``-p tests.mutants._plugin``).

- ``GIRAFFE_MUTANT_LINES="<abs file>:<line>,..."`` + ``GIRAFFE_MUTANT_HITS=<path>``: record
  which of those lines executed (``sys.monitoring`` LINE events, every thread; ``sys.settrace`` on 3.11; each
  other location is disabled after its first event, so the cost stays small). Each
  hit is appended to the file as it happens, so a watchdog exit keeps it.
- ``GIRAFFE_MUTANT_REPORT=<path>``: JSON lines, written as they happen:
  ``{"kind": "start", "nodeid"}`` at ``pytest_runtest_logstart``;
  ``{"kind": "phase", "nodeid", "when", "type", "message", "frames"}`` per phase
  (``type`` None when it passed; ``frames`` are the real paths of the traceback
  entries, outermost first); ``{"kind": "collect", "nodeid", "type", "message"}``
  for a collection error.
"""
import json
import os
import sys
import threading

_TOOL = 4  # sys.monitoring tool id reserved for this plugin
_wanted: dict[str, set[int]] = {}
_hits: set[str] = set()
_real: dict[str, str] = {}


def _append(env: str, row) -> None:
    path = os.environ.get(env)
    if path:
        with open(path, "a") as out:
            out.write(json.dumps(row) + "\n")


def pytest_configure(config):
    spec = os.environ.get("GIRAFFE_MUTANT_LINES")
    if not spec:
        return
    for item in spec.split(","):
        path, _, line = item.rpartition(":")
        _wanted.setdefault(os.path.realpath(path), set()).add(int(line))
    if hasattr(sys, "monitoring"):
        _start_monitoring()
    else:
        _start_tracing()


def _record(filename: str, line: int) -> bool:
    """Record a wanted line; return whether ``filename`` holds any wanted line."""
    name = _real.get(filename)
    if name is None:
        name = _real[filename] = os.path.realpath(filename)
    lines = _wanted.get(name)
    if not lines:
        return False
    if line in lines:
        hit = f"{name}:{line}"
        if hit not in _hits:
            _hits.add(hit)
            _append("GIRAFFE_MUTANT_HITS", hit)
    return True


def _start_monitoring() -> None:  # Python >= 3.12
    monitoring = sys.monitoring
    monitoring.use_tool_id(_TOOL, "giraffe-mutants")

    def on_line(code, line):
        _record(code.co_filename, line)
        return None if line in _wanted.get(_real[code.co_filename], ()) else monitoring.DISABLE
    monitoring.register_callback(_TOOL, monitoring.events.LINE, on_line)
    monitoring.set_events(_TOOL, monitoring.events.LINE)


def _start_tracing() -> None:  # Python 3.11: settrace, local tracing only in files with wanted lines
    def local(frame, event, arg):
        if event == "line":
            _record(frame.f_code.co_filename, frame.f_lineno)
        return local

    def global_trace(frame, event, arg):
        return local if _record(frame.f_code.co_filename, -1) else None
    threading.settrace(global_trace)
    sys.settrace(global_trace)


def pytest_runtest_logstart(nodeid, location):
    _append("GIRAFFE_MUTANT_REPORT", {"kind": "start", "nodeid": nodeid})


def pytest_collectreport(report):
    if report.failed:
        _append("GIRAFFE_MUTANT_REPORT", {"kind": "collect", "nodeid": report.nodeid, "type": "CollectError",
                                          "message": str(report.longrepr)[-500:]})


def pytest_runtest_makereport(item, call):
    row = {"kind": "phase", "nodeid": item.nodeid, "when": call.when, "type": None, "message": "", "frames": []}
    if call.excinfo is not None:
        row["type"] = call.excinfo.typename
        row["message"] = str(call.excinfo.value)[:500]
        row["frames"] = [os.path.realpath(str(entry.path)) for entry in call.excinfo.traceback]
    _append("GIRAFFE_MUTANT_REPORT", row)


def pytest_unconfigure(config):
    if not _wanted:
        return
    if hasattr(sys, "monitoring"):
        sys.monitoring.set_events(_TOOL, 0)
        sys.monitoring.free_tool_id(_TOOL)
    else:
        sys.settrace(None)
        threading.settrace(None)
