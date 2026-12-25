"""Deterministic asyncio time for mocked transports; never use with real sockets."""

import asyncio
import collections
import concurrent.futures
import math
import os
import random
import threading
import time

from giraffe import clock, runner

STALL_SECONDS, STALL_POLL_SECONDS = 5, .25
SCHEDULE_SEED_ENV = "GIRAFFE_SCHEDULE_SEED"


TIE_ULPS = 64  # seeded: due times this close (<1e-9 s below ~1e5 s) are treated as ties


class _PerturbedReady(collections.deque):
    """``_ready`` for seeded mode: permutes only orders real asyncio leaves open.

    asyncio guarantees FIFO for ``call_soon`` from the loop thread (task creation,
    ``add_done_callback``, Event/Lock wake order), so those keep their order. What
    is genuinely unordered is permuted at the moment ``_run_once`` sizes the batch:
    - timers that fell due in the same iteration (moved here as ``TimerHandle``s);
    - callbacks posted from other threads (executor and thread completions).
    Both groups are appended, shuffled, after the FIFO part of the batch.
    """

    def __init__(self, rng, loop_thread):
        super().__init__()
        self.rng, self.loop_thread, self.timers, self.foreign = rng, loop_thread, [], []

    def append(self, handle):
        if isinstance(handle, asyncio.TimerHandle):
            self.timers.append(handle)
        elif threading.get_ident() != self.loop_thread:
            self.foreign.append(handle)
        else:
            super().append(handle)

    def _flush(self):
        for group in (self.timers, self.foreign):
            if group:
                batch = group[:]
                del group[:len(batch)]
                self.rng.shuffle(batch)
                self.extend(batch)

    def __len__(self):
        self._flush()
        return super().__len__()

    def __bool__(self):
        return bool(super().__len__() or self.timers or self.foreign)


class VirtualLoop(asyncio.SelectorEventLoop):
    """Run the real scheduling/batching code without spending seconds asleep.

    The clock is frozen while the loop waits on real work it cannot see the end of
    (design A3): executor jobs (tracked by their ``concurrent.futures.Future``, so a
    cancelled job whose thread still runs keeps it frozen), ``asyncio.wrap_future``
    handoffs from other threads (V4), live subprocesses (V5), and default executor
    shutdown. Frozen longer than ``STALL_SECONDS`` of real time is a loud failure,
    never a virtual timeout.
    Not tracked: callbacks posted with ``call_soon_threadsafe`` with no future, and
    real fds/sockets (use SimEndpoint; F22/F26).
    """

    now = 0
    _stalled_since = None

    def __init__(self, *args, seed=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._foreign = {}  # token -> label of real work the loop is waiting on
        self._foreign_lock = threading.Lock()
        # Schedule perturbation (design A4): off unless a seed is given or set in
        # GIRAFFE_SCHEDULE_SEED; off leaves asyncio's deque, timers and selector untouched.
        if seed is None and os.environ.get(SCHEDULE_SEED_ENV, "") != "":
            seed = int(os.environ[SCHEDULE_SEED_ENV])
        self.schedule_seed = seed
        self._rng = None
        if seed is not None:
            self._rng = random.Random(seed)
            self._ready = _PerturbedReady(self._rng, threading.get_ident())
        select = self._selector.select

        def bounded(timeout=None):
            # Wake periodically while foreign work is pending, so a stuck job
            # trips the stall check instead of blocking on a frozen-timer timeout.
            if self._foreign and (timeout is None or timeout > STALL_POLL_SECONDS):
                timeout = STALL_POLL_SECONDS
            events = select(timeout)
            if self._rng is not None and len(events) > 1:
                self._rng.shuffle(events)  # readiness order within one select result
            return events
        self._selector.select = bounded

    @property
    def _executor_pending(self):
        return len(self._foreign)

    def time(self):
        return self.now

    def track_foreign(self, token, label):
        """Freeze the clock until ``release_foreign(token)``; callable from any thread."""
        with self._foreign_lock:
            self._foreign[token] = label

    def release_foreign(self, token):
        with self._foreign_lock:
            self._foreign.pop(token, None)

    def track_handoff(self, future, label, delivered):
        """Freeze the clock until ``future`` is done *and* ``delivered`` (its asyncio
        wrapper) is done on this loop.

        Releasing when the concurrent future completes would leave a gap before
        asyncio's cross-thread post of the result reaches the loop, in which the
        clock could jump past a deadline. Waiting for the concurrent future too keeps
        a cancelled wrapper's still-running job frozen until its thread ends.
        """
        token, pending = object(), [2]
        lock = threading.Lock()
        self.track_foreign(token, label)

        def one_done(_):
            with lock:
                pending[0] -= 1
                last = pending[0] == 0
            if last:
                self.release_foreign(token)
        future.add_done_callback(one_done)
        delivered.add_done_callback(one_done)

    def run_in_executor(self, executor, func, *args):
        # Same as BaseEventLoop.run_in_executor, but keeps the concurrent future (V3).
        self._check_closed()
        if self._debug:
            self._check_callback(func, "run_in_executor")
        if executor is None:
            executor = self._default_executor
            self._check_default_executor()
            if executor is None:
                executor = concurrent.futures.ThreadPoolExecutor(thread_name_prefix="asyncio")
                self._default_executor = executor
        job = executor.submit(func, *args)
        delivered = asyncio.futures.wrap_future(job, loop=self)
        self.track_handoff(job, getattr(func, "__qualname__", repr(func)), delivered)
        return delivered

    async def shutdown_default_executor(self, *args, **kwargs):
        # asyncio joins the pool on a separate thread, outside run_in_executor.
        # Keep Runner's shutdown deadline from firing while that join is pending.
        token = object()
        self.track_foreign(token, "default executor shutdown")
        try:
            await super().shutdown_default_executor(*args, **kwargs)
        finally:
            self.release_foreign(token)

    async def _make_subprocess_transport(self, *args, **kwargs):
        transport = await super()._make_subprocess_transport(*args, **kwargs)
        # V5: a real child runs on real time; freeze until its exit is delivered, so
        # wait_for(process.wait(), t) is decided by the process, not by a race.
        if transport.get_returncode() is None:
            token = object()
            self.track_foreign(token, f"subprocess pid {transport.get_pid()} {list(args[1:2])}")
            exited = transport._process_exited

            def process_exited(returncode):
                self.release_foreign(token)
                exited(returncode)
            transport._process_exited = process_exited
        return transport

    def _stall(self):
        jobs = ", ".join(sorted(set(self._foreign.values())))
        # V1: fail fast; never let Runner teardown join a stuck executor thread.
        ex, self._default_executor = self._default_executor, None
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)
        with self._foreign_lock:
            self._foreign.clear()
        raise AssertionError(f"Virtual clock frozen >{STALL_SECONDS}s real time by pending foreign work: {jobs}")

    def _run_once(self):
        if not self._ready and self._scheduled and not self._foreign:
            due = min((handle._when for handle in self._scheduled if not handle.cancelled()), default=self.now)
            if self._rng is not None and math.isfinite(due):
                # Seeded: timers within TIE_ULPS of the earliest are nominal ties (0.1+0.2
                # vs 0.3). Advance to the latest of them, so they fall due together and are
                # shuffled as a group; none fires early, and other timers keep exact times.
                horizon = due + TIE_ULPS * math.ulp(due)
                due = max(handle._when for handle in self._scheduled
                          if not handle.cancelled() and handle._when <= horizon)
            self.now = max(self.now, due)
        if self._ready or not self._foreign:
            self._stalled_since = None
        elif self._stalled_since is None:
            self._stalled_since = time.monotonic()
        elif time.monotonic() - self._stalled_since > STALL_SECONDS:
            self._stall()
        # asyncio runs timers strictly before now + resolution. On the
        # virtual clock, even the next representable time is still future.
        self._clock_resolution = math.ulp(self.now)
        super()._run_once()


_wrap_future = asyncio.wrap_future


def _tracked_wrap_future(future, *, loop=None):
    """asyncio.wrap_future that freezes a VirtualLoop while the foreign future is pending (V4)."""
    target = loop
    if target is None:
        try:
            target = asyncio.get_running_loop()
        except RuntimeError:
            target = None
    pending = isinstance(future, concurrent.futures.Future) and not future.done()
    delivered = _wrap_future(future, loop=loop)
    if isinstance(target, VirtualLoop) and pending:
        target.track_handoff(future, f"wrap_future {future!r}", delivered)
    return delivered


class VirtualSource:
    """giraffe.clock source on the loop's timeline; time_ns shares it from the install epoch."""

    def __init__(self, loop):
        self.loop, self.epoch_ns = loop, time.time_ns()

    def monotonic(self): return self.loop.time()
    perf_counter = monotonic
    def monotonic_ns(self): return int(self.loop.time() * 1e9)
    perf_counter_ns = monotonic_ns
    def time_ns(self): return self.epoch_ns + int(self.loop.time() * 1e9)

    def thread_sleep(self, seconds):
        raise AssertionError(f"clock.thread_sleep({seconds}) under virtual time would spin against "
                             "the frozen clock; run this thread on real time")


def run_virtual(monkeypatch, coroutine, *, exporter=False):
    """Keep elapsed records and runner deadlines on the same deterministic clock.

    ``exporter=True`` keeps the real ``runner._metrics`` (e.g. to scrape a SimEndpoint
    ``/metrics`` virtually); by default exporter discovery is stubbed out.
    """
    async def no_exporter_network(run, target, phase):
        """Synthetic-clock runs measure mocked inference, with no real exporter I/O."""
        run.observations[target.name]["runtime_metrics_discovery"] = {
            "status": "unavailable", "reason": "No runtime exporter in this deterministic fixture."}

    if not exporter:
        monkeypatch.setattr(runner, "_metrics", no_exporter_network)
    monkeypatch.setattr(asyncio, "wrap_future", _tracked_wrap_future)
    # Stacking would silently replace a test's MeasurementClock/patch_clock source.
    assert clock._source is time, f"run_virtual over an installed test clock ({clock._source!r}); use one product timeline"
    execution = asyncio.Runner(loop_factory=VirtualLoop)
    try:
        source = VirtualSource(execution.get_loop())
    except BaseException:
        execution.close()
        raise
    # V2: the runner closes inside the install, so finalizers and async-generator
    # cleanup in loop teardown still read virtual time.
    with clock.install(source), execution:
        return execution.run(coroutine)
