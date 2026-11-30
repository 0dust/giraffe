"""Explicit measurement time for integration tests whose contract is not host speed."""

import time

from tests import clock_helpers


class MeasurementClock:
    def __init__(self, monkeypatch):
        from giraffe import runner

        self.now = time.monotonic()
        self.monitors = []
        monitors = self.monitors
        original = runner.TimingHealth

        class ClockedHealth(original):
            def __init__(self, start):
                super().__init__(start)
                monitors.append(self)

        # Product time only (giraffe.clock). Asyncio, HTTPX and the test
        # watchdog retain their real clocks and cancellation behavior.
        monkeypatch.setattr(runner, "TimingHealth", ClockedHealth)
        clock_helpers.install(monkeypatch, self)

    def monotonic(self):
        return self.now

    perf_counter_ns, monotonic_ns, time_ns = (staticmethod(time.perf_counter_ns),
                                              staticmethod(time.monotonic_ns), staticmethod(time.time_ns))

    def perf_counter(self):
        return self.read()

    def read(self):
        self.advance(.001)
        return self.now

    def advance(self, seconds, *, responsive=True):
        end = self.now + seconds
        if responsive:
            # Model a responsive client during elapsed endpoint time. Exercise
            # the real health sampler; an explicit stall skips these heartbeats.
            while self.now < end:
                self.now = min(end, self.now + .025)
                for monitor in self.monitors:
                    monitor.sample(self.now)
        else:
            self.now = end
