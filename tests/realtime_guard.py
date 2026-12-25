"""Real-time guard (design section 4 and amendment A6).

Every test that is not marked ``@pytest.mark.realtime(reason=...)`` must not
really wait. The guard *counts* real waits (it never times anything) and fails
the test at teardown when the count is above zero.

Counted waits
- A real event-loop timer of more than 5 ms, counted when it is *created*: a
  ``call_at``/``call_later`` (so ``asyncio.sleep``, ``wait_for``, ``timeout``...)
  on a loop that is not a ``VirtualLoop``, from an attributed thread. Counting at
  creation makes the verdict independent of runner speed. Counting only timers
  that *fired* flagged product code with a periodic timer (the run monitor's
  ``asyncio.sleep(.05)``) only when a slow runner made the run outlast one period,
  so the same test passed locally and failed on CI. A hang guard (request
  timeout, ``wait_for``) on a real loop is counted too: it is real time the test
  is exposed to, whether or not the loop is idle when work arrives (F95).
  ``VirtualLoop`` timers are virtual and never counted.
  Excluded asyncio-internal timers (``ASYNCIO_INTERNAL_TIMERS``), which every
  ``asyncio.run``/``asyncio.Runner`` creates whatever the test does:
  * ``BaseEventLoop.shutdown_default_executor``: from Python 3.12.4 runner close
    wraps the executor join in a 300 s ``timeouts.timeout`` cap (3.11 has no cap
    and creates no timer). Counting it would flag every ``asyncio.run`` with an
    executor job on 3.12.4+ only, so the lists would differ by Python version.
  No other timer is created by ``asyncio.run``/``Runner`` themselves on 3.11-3.13
  (``shutdown_asyncgens`` and task cancellation create none); the planted tests in
  ``tests/test_realtime_baseline.py`` pin both cases.
- ``select`` on the concrete selector classes (Kqueue/Epoll/Poll/Select/Devpoll)
  with a finite ``timeout > 0`` from *no* running loop, when a frame under
  ``tests/`` is on the stack (``subprocess`` timeouts, raw ``selectors`` use).
- Entering a socket ``FakeEndpoint`` (a real ``ThreadingHTTPServer``).
  ``SimEndpoint`` overrides ``__enter__`` and is not counted. Starlette's
  ``TestClient`` uses an in-memory ASGI transport, and every suite that touches
  ``uvicorn`` monkeypatches ``uvicorn.Server.run``; neither opens a socket, so
  neither entry is counted. Any real waits they perform are still counted by
  the selector and sleep checks.
- ``time.sleep`` and ``threading.Event.wait`` / ``Condition.wait`` /
  ``Condition.wait_for`` with a timeout over 5 ms (``None`` = unbounded counts),
  when the first caller frame outside ``threading.py`` is under ``tests/``.

Attribution
- Counting is active from this fixture's setup to its teardown. The test's own
  thread is attributed. Every thread *started while a test is active* is tagged
  with that test's node id (``Thread.start`` wrapper), so handler threads of a
  FakeEndpoint, TestClient portals and run threads started by the test count.
  Threads started by an earlier test (leaked or persistent, e.g. a reused
  ``giraffe-run``) are not attributed to later tests.
- Excluded: the documented real-time threads (A3) ``giraffe-evidence``,
  ``giraffe-heartbeat`` and ``giraffe-ram``; anything outside the active
  window (pytest itself, collection, session fixtures).
- Excluded frames (``EXEMPT_FRAMES``): a wait whose innermost ``giraffe`` frame is
  one of these product functions is not counted.
  * ``giraffe/open_files.py::_macos_cap``: macOS-only ``sysctl -n
    kern.maxfilesperproc`` subprocess with a 1 s hang guard. It reads a kernel
    constant; no verdict or timing depends on it, it never runs on Linux CI, and
    ``_preview_macos_cap`` caches it, so counting it would flag only the first
    caller in a process (an order-dependent guard result; findings F33).

Lazily cached real waits (audit, F33): ``open_files._macos_cap`` is the only
product wait behind a cache or first-use init (the other ``lru_cache`` users in
web/storage/planning cache file reads or arithmetic). It is exempted rather than
warmed, because ``raise_limit`` callers also run it uncached.

Modes
- default: enforce. ``GIRAFFE_REALTIME_RECORD=<path>``: record mode, append
  ``{"nodeid", "hits"}`` JSON lines instead of failing, and ignore the baseline
  lists so offenders can be regenerated.
"""
from __future__ import annotations

import asyncio
import json
import os
import selectors
import sys
import threading
import time
from pathlib import Path

import pytest

TESTS_DIR = str(Path(__file__).resolve().parent) + os.sep
BASELINE_DIR = Path(__file__).resolve().parent / "realtime_baseline"
THRESHOLD_SECONDS = 0.005
EXCLUDED_THREADS = frozenset({"giraffe-evidence", "giraffe-heartbeat", "giraffe-ram"})
RECORD_ENV = "GIRAFFE_REALTIME_RECORD"
EXEMPT_FRAMES = {
    ("giraffe/open_files.py", "_macos_cap"): "macOS sysctl kernel-constant probe; cached; not timing (F33)",
}
# asyncio functions whose own timers every asyncio.run/Runner creates (module docstring).
ASYNCIO_INTERNAL_TIMERS = frozenset({("base_events.py", "shutdown_default_executor")})
_ASYNCIO_DIR = os.path.dirname(os.path.abspath(asyncio.__file__)) + os.sep
import giraffe as _giraffe  # noqa: E402
_GIRAFFE_DIR = os.path.dirname(os.path.abspath(_giraffe.__file__)) + os.sep
_THREADING_FILE = threading.__file__

# Areas from design section 6. A file belongs to the first area whose rule matches.
_GATEWAY = {"test_gateway_attribution_review", "test_gateway_access_review", "test_gateway_policy_review",
            "test_gateway_policy_optional", "test_gateway_policy_cleanup"}
_LOAD = {"test_session_performance", "test_arrival_end_to_end", "test_traffic", "test_load_reliability",
         "test_load_test_phase_a", "test_concurrent_load", "test_cancelled_load_evidence"}
_CLIENT_CORE = {"test_check_intent_round2_core", "test_check_intent_core", "test_check_intent_load",
                "test_runner_timeout_warning", "test_client", "test_core_round2", "test_logprobs",
                "test_automatic_performance_evidence", "test_out_of_box", "test_runner", "test_evidence",
                "test_cli_defaults"}
AREAS = ("gateway", "load", "client_core", "other")


def area_of(nodeid: str) -> str:
    stem = Path(nodeid.split("::", 1)[0]).stem
    if stem in _GATEWAY:
        return "gateway"
    if stem in _LOAD or stem.startswith("test_multi_user"):
        return "load"
    if stem in _CLIENT_CORE:
        return "client_core"
    return "other"


# ---------------------------------------------------------------- baseline files
def read_baseline(path: Path) -> tuple[int | None, str | None, list[str]]:
    """Returns (header count, header sha, ids).

    Header: ``# count=<n> sha256=<hex> recorded-on=<sys.platform>``. ``recorded-on`` is
    informational: ids are the same on every platform, so the checks ignore it.
    """
    count = sha = None
    ids = []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            for part in line[1:].split():
                key, _, value = part.partition("=")
                if key == "count":
                    count = int(value)
                elif key == "sha256":
                    sha = value
        elif line.strip():
            ids.append(line.strip())
    return count, sha, ids


def body_sha(ids: list[str]) -> str:
    import hashlib
    return hashlib.sha256("".join(i + "\n" for i in sorted(ids)).encode()).hexdigest()


def write_baseline(path: Path, ids: list[str]) -> None:
    ids = sorted(set(ids))
    path.write_text(f"# count={len(ids)} sha256={body_sha(ids)} recorded-on={sys.platform}\n" + "".join(i + "\n" for i in ids))


def baseline_ids() -> dict[str, str]:
    found = {}
    for area in AREAS:
        path = BASELINE_DIR / f"{area}.txt"
        if path.exists():
            for nodeid in read_baseline(path)[2]:
                found[nodeid] = area
    return found


# ---------------------------------------------------------------- counting state
class _State:
    nodeid: str | None = None
    owner_thread: int | None = None
    hits: list[tuple[str, object, str]] = []
    lock = threading.Lock()
    local = threading.local()


def _attributed() -> bool:
    if _State.nodeid is None:
        return False
    if threading.get_ident() == _State.owner_thread:
        return True
    thread = threading.current_thread()
    return (getattr(thread, "_realtime_guard_owner", None) == _State.nodeid
            and thread.name not in EXCLUDED_THREADS)


def _test_location(frame) -> str:
    """Innermost frame under tests/ (excluding this guard and the endpoints' plumbing)."""
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(TESTS_DIR) and name != __file__:
            return f"{name[len(TESTS_DIR):]}:{frame.f_lineno} in {frame.f_code.co_name}"
        frame = frame.f_back
    return f"<no test frame; thread {threading.current_thread().name}>"


def _has_test_frame(frame) -> bool:
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(TESTS_DIR) and name != __file__:
            return True
        frame = frame.f_back
    return False


def _exempt(frame) -> bool:
    """Whether the innermost product (``giraffe`` package) frame is an ``EXEMPT_FRAMES`` entry."""
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(_GIRAFFE_DIR):
            relative = "giraffe/" + name[len(_GIRAFFE_DIR):].replace(os.sep, "/")
            return (relative, frame.f_code.co_name) in EXEMPT_FRAMES
        frame = frame.f_back
    return False


def _asyncio_internal(frame) -> bool:
    """Whether an ``ASYNCIO_INTERNAL_TIMERS`` function is on the stack below any non-asyncio frame."""
    while frame is not None:
        name = frame.f_code.co_filename
        if not name.startswith(_ASYNCIO_DIR):
            return False
        if (name[len(_ASYNCIO_DIR):], frame.f_code.co_name) in ASYNCIO_INTERNAL_TIMERS:
            return True
        frame = frame.f_back
    return False


def _hit(kind: str, timeout, frame) -> None:
    if _exempt(frame):
        return
    with _State.lock:
        if _State.nodeid is not None:
            _State.hits.append((kind, timeout, _test_location(frame)))


def _caller_outside_threading(frame):
    while frame is not None and frame.f_code.co_filename == _THREADING_FILE:
        frame = frame.f_back
    return frame


def _over(timeout) -> bool:
    return timeout is None or timeout > THRESHOLD_SECONDS


# ---------------------------------------------------------------- patches
_installed = False


def install() -> None:
    """Patch once per process; the wrappers are inert while no test is active."""
    global _installed
    if _installed:
        return
    _installed = True
    from tests.fake_endpoint import FakeEndpoint
    from tests.virtual_clock import VirtualLoop

    def wrap_select(cls):
        original = cls.select

        def select(self, timeout=None):
            if (_State.nodeid is not None and timeout is not None and timeout > 0
                    and asyncio.events._get_running_loop() is None):
                frame = sys._getframe(1)
                if _attributed() and _has_test_frame(frame):
                    _hit(f"{cls.__name__}.select (no loop)", timeout, frame)
            return original(self, timeout)
        select.__wrapped__ = original
        cls.select = select

    for name in ("KqueueSelector", "EpollSelector", "DevpollSelector", "PollSelector", "SelectSelector"):
        cls = getattr(selectors, name, None)
        if cls is not None:
            wrap_select(cls)

    real_call_at = asyncio.BaseEventLoop.call_at

    def call_at(self, when, callback, *args, context=None):
        delay = when - self.time()
        if (_State.nodeid is not None and delay > THRESHOLD_SECONDS
                and not isinstance(self, VirtualLoop) and _attributed()):
            frame = sys._getframe(1)
            if not _asyncio_internal(frame):
                _hit(f"{type(self).__name__} timer created", round(delay, 3), frame)
        return real_call_at(self, when, callback, *args, context=context)
    call_at.__wrapped__ = real_call_at
    asyncio.BaseEventLoop.call_at = call_at

    real_sleep = time.sleep

    def sleep(seconds):
        if _State.nodeid is not None and seconds > THRESHOLD_SECONDS:
            frame = sys._getframe(1)
            if frame.f_code.co_filename.startswith(TESTS_DIR) and _attributed():
                _hit("time.sleep", seconds, frame)
        return real_sleep(seconds)
    sleep.__wrapped__ = real_sleep
    time.sleep = sleep

    def wrap_wait(cls, attr, timeout_index):
        original = getattr(cls, attr)

        def wait(self, *args, **kwargs):
            if _State.nodeid is not None and not getattr(_State.local, "inside", False):
                timeout = kwargs.get("timeout", args[timeout_index] if len(args) > timeout_index else None)
                if _over(timeout):
                    frame = _caller_outside_threading(sys._getframe(1))
                    if (frame is not None and frame.f_code.co_filename.startswith(TESTS_DIR)
                            and frame.f_code.co_filename != __file__ and _attributed()):
                        _hit(f"{cls.__name__}.{attr}", timeout, frame)
                _State.local.inside = True
                try:
                    return original(self, *args, **kwargs)
                finally:
                    _State.local.inside = False
            return original(self, *args, **kwargs)
        wait.__wrapped__ = original
        setattr(cls, attr, wait)

    wrap_wait(threading.Event, "wait", 0)
    wrap_wait(threading.Condition, "wait", 0)
    wrap_wait(threading.Condition, "wait_for", 1)

    start = threading.Thread.start

    def tagged_start(thread, *args, **kwargs):
        if _State.nodeid is not None:
            thread._realtime_guard_owner = _State.nodeid
        return start(thread, *args, **kwargs)
    threading.Thread.start = tagged_start

    enter = FakeEndpoint.__enter__

    def fake_enter(self):
        if _attributed():
            _hit("FakeEndpoint.__enter__ (real socket server)", None, sys._getframe(1))
        return enter(self)
    FakeEndpoint.__enter__ = fake_enter


# ---------------------------------------------------------------- pytest hooks
def pytest_configure(config):
    install()


def pytest_collection_modifyitems(config, items):
    for item in items:
        for mark in item.iter_markers("realtime"):
            reason = mark.kwargs.get("reason")
            if not isinstance(reason, str) or not reason.strip() or mark.args:
                raise pytest.UsageError(
                    f"{item.nodeid}: @pytest.mark.realtime needs a non-empty reason= keyword "
                    f"(got args={mark.args!r} kwargs={mark.kwargs!r})")
    if os.environ.get(RECORD_ENV):
        return
    listed = baseline_ids()
    for item in items:
        area = listed.get(item.nodeid)
        if area is not None and item.get_closest_marker("realtime") is None:
            item.add_marker(pytest.mark.realtime(reason=f"baseline: {area}"))


@pytest.fixture(autouse=True)
def realtime_guard(request):
    """Fail a non-``realtime`` test that really waited (counted, never timed)."""
    if request.node.get_closest_marker("realtime") is not None:
        yield
        return
    with _State.lock:
        _State.hits = []
        _State.owner_thread = threading.get_ident()
        _State.nodeid = request.node.nodeid
    try:
        yield
    finally:
        with _State.lock:
            hits, _State.hits = _State.hits, []
            _State.nodeid = _State.owner_thread = None
    if not hits:
        return
    record = os.environ.get(RECORD_ENV)
    if record:
        with open(record, "a") as out:
            out.write(json.dumps({"nodeid": request.node.nodeid,
                                  "hits": [[k, t, loc] for k, t, loc in hits[:20]],
                                  "count": len(hits)}) + "\n")
        return
    lines = [f"  {kind} timeout={timeout!r} at {location}" for kind, timeout, location in hits[:30]]
    more = f"\n  ... and {len(hits) - 30} more" if len(hits) > 30 else ""
    pytest.fail(
        f"{request.node.nodeid} really waited {len(hits)} time(s) without "
        f"@pytest.mark.realtime(reason=...):\n" + "\n".join(lines) + more +
        "\nUse run_virtual/SimEndpoint, or mark it realtime with a specific reason.", pytrace=False)


def main(argv: list[str]) -> None:
    """``python -m tests.realtime_guard <record.jsonl>... [--static]``: rewrite the baseline lists.

    Ids come from record-mode output; ``--static`` also adds tests the AST backstop
    flags that the runtime guard did not record (its documented false positives).
    """
    ids = set()
    for path in [a for a in argv if not a.startswith("--")]:
        ids |= {json.loads(line)["nodeid"] for line in open(path) if line.strip()}
    if "--static" in argv:
        from tests.realtime_static import scan_tree
        import subprocess
        flagged = {problem.split(" line ", 1)[0] for problem in scan_tree(BASELINE_DIR.parent, ids)}
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--collect-only", "tests"],
                             cwd=BASELINE_DIR.parents[1], capture_output=True, text=True).stdout
        collected = [line.strip() for line in out.splitlines() if "::" in line]
        ids |= {i for i in collected for f in flagged if i == f or i.startswith(f + "[")}
    BASELINE_DIR.mkdir(exist_ok=True)
    for area in AREAS:
        write_baseline(BASELINE_DIR / f"{area}.txt", [i for i in ids if area_of(i) == area])
        print(area, sum(area_of(i) == area for i in ids))
    print("total", len(ids))


if __name__ == "__main__":
    main(sys.argv[1:])
