"""Product time seam: every monotonic, latency and nanosecond read goes through here.

Why a seam and not a patched ``time`` module: patching ``time`` globally would also
move pytest, anyio, httpcore and background threads onto virtual time, and a
per-module ``sys.modules`` swap silently misses later imports and from-imports.
This module isolates product time; ``tests/test_clock_seam.py`` keeps it complete.

``install(source)`` is process-global: executor jobs and threads see the same source.
A source provides ``monotonic``, ``perf_counter``, ``monotonic_ns``,
``perf_counter_ns`` and ``time_ns``; it may provide ``thread_sleep``. With the
default source every read is the real ``time`` function behind one attribute lookup.

Deliberately left on real time (outside the seam):
- ``datetime.now`` and ``time.time()``: wall-clock time. Mostly report text
  (timestamps, run ids), but some wall-clock reads do decide behaviour:
  - ``client.py`` ``Retry-After`` HTTP-date parsing (seconds until a wall date);
  - ``web.py`` context-window/telemetry cache TTL (``collected_at`` within 600 s)
    and interrupted-run recovery backoff (``recovery_retry_at``);
  - ``storage.py`` heartbeat liveness (``heartbeat >= time.time() - grace``);
  - ``telemetry.py`` telemetry staleness (sample age from ``collected``/timestamps).
  These run on real wall time under every test clock; tests of them control the
  stored timestamps instead (HTTP-date ``Retry-After`` tests run on real wall time).
- Evidence writer thread (``evidence.py`` fsync cadence, ``# clock: real-time``):
  durability pacing, independent of measured time.
- Storage heartbeat (``storage.py``), RAM sampler (``resources.py`` ``_stop.wait``) and
  host memory reader (``resources.py`` ``HostMemoryTracker``, ``Event.wait`` pacing; its
  reading stamps use ``clock.monotonic``): real-time background threads that do not feed verdicts.
"""

from contextlib import contextmanager
import time

_source = time


def monotonic(): return _source.monotonic()
def perf_counter(): return _source.perf_counter()
def monotonic_ns(): return _source.monotonic_ns()
def perf_counter_ns(): return _source.perf_counter_ns()
def time_ns(): return _source.time_ns()


def thread_sleep(seconds):
    """Blocking sleep for thread-polling loops; a virtual source decides what it means."""
    return getattr(_source, "thread_sleep", time.sleep)(seconds)


@contextmanager
def install(source):
    global _source
    previous, _source = _source, source
    try:
        yield source
    finally:
        # Interleaved (non-nested) installs would restore the wrong source silently.
        if _source is not source:
            raise AssertionError(f"clock.install exited out of order: installed {source!r}, "
                                 f"current {_source!r}")
        _source = previous
