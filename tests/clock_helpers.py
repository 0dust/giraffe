"""Small giraffe.clock sources for tests; product modules no longer read `time` directly."""

from types import SimpleNamespace
import time

from giraffe import clock

NAMES = ("monotonic", "perf_counter", "monotonic_ns", "perf_counter_ns", "time_ns")


class _Patched(SimpleNamespace):
    """A patch_clock source; a later patch_clock may re-point it (same real timeline)."""


def install(monkeypatch, source):
    """Install a clock source for the rest of the test; monkeypatch restores it at teardown."""
    assert clock._source is time or (type(source) is type(clock._source) is _Patched), (
        f"a test clock is already installed ({clock._source!r}); use one product timeline")
    monkeypatch.setattr(clock, "_source", source)
    return source


def patch_clock(monkeypatch, **reads):
    """Replace only the named product clock reads (e.g. perf_counter=...); the rest stay real."""
    assert set(reads) <= set(NAMES), reads
    return install(monkeypatch, _Patched(**{name: getattr(time, name) for name in NAMES} | reads))


def seam_time():
    """A `time` stand-in for test modules whose own reads must share the product clock."""
    return SimpleNamespace(**{name: getattr(time, name) for name in dir(time) if not name.startswith("_")}
                           | {name: getattr(clock, name) for name in NAMES})
