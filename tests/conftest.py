"""Shared tokenizer fixture, watchdog and test lifecycle isolation guards."""
import asyncio
import faulthandler
import gc
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
import json
import inspect
import os
from pathlib import Path
import signal
import sys
import threading
import time
import weakref
from contextlib import nullcontext

import pytest
import pytest_asyncio
from anyio._backends._asyncio import WorkerThread

from giraffe import states
try:
    from tests import realtime_guard as _realtime_guard
    from tests.realtime_guard import pytest_collection_modifyitems, realtime_guard  # noqa: F401  (hook + autouse guard)
except ImportError:  # a copy of this conftest outside the repository (test_resource_guard probes)
    _realtime_guard = None

# An undeclared run-state write fails the test instead of logging a warning.
states.STRICT_TRANSITIONS = True


# A separately installed ``scripts`` package can shadow the repository's
# namespace directory, even when the checkout is first on sys.path. Storage
# tests deliberately exercise these repository measurement helpers.
_scripts_spec = PathFinder.find_spec("scripts", [str(Path(__file__).resolve().parents[1])])
if _scripts_spec is not None:
    sys.modules["scripts"] = module_from_spec(_scripts_spec)


@pytest.fixture(scope="module", autouse=True)
def quiet_heap():
    """Keep the collected tests and earlier leftovers out of later garbage collections.

    A full collection walks every object the suite holds. That froze CI for up to 0.9 s,
    inside whichever test it landed on.
    """
    gc.collect()
    gc.freeze()


@pytest.fixture(autouse=True)
def giraffe_resource_guard():
    """Attribute leaked work/state to its test, before it contaminates the next one."""
    tasks, threads, errors = weakref.WeakSet(), weakref.WeakSet(), []
    runner = sys.modules.get("giraffe.runner")
    client = getattr(runner, "LLMClient", None)
    create_task = asyncio.BaseEventLoop.create_task
    start_thread = threading.Thread.start
    stop_worker = WorkerThread.stop
    idle_at_stop = weakref.WeakSet()

    def tracked_task(loop, coroutine, *args, **kwargs):
        task = create_task(loop, coroutine, *args, **kwargs)
        tasks.add(task)
        return task

    def tracked_thread(thread, *args, **kwargs):
        target = getattr(thread, "_target", None)
        owned = ((getattr(target, "__module__", "") or "").startswith("giraffe.")
                 or thread.name.startswith("giraffe-"))
        frame = sys._getframe(1)
        try:
            while not owned and frame is not None:
                owned = frame.f_globals.get("__name__", "").startswith("giraffe.")
                frame = frame.f_back
        finally:
            del frame
        if owned:
            threads.add(thread)
        return start_thread(thread, *args, **kwargs)

    def tracked_worker_stop(thread, *args, **kwargs):
        if not thread.stopping:
            # stop() removes idle membership. Capture it first: stopping alone
            # also describes abandoned calls that are still executing. A drained
            # queue covers expired idle workers already popped by AnyIO's pruner.
            with thread.queue.mutex:
                drained = thread.queue.unfinished_tasks == 0
            if thread in thread.idle_workers or drained:
                idle_at_stop.add(thread)
        return stop_worker(thread, *args, **kwargs)

    # This context outlives function-scoped monkeypatch fixtures and pytest's
    # loop runner. Ordinary executor threads are joined by that runner first.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(asyncio.BaseEventLoop, "create_task", tracked_task)
        patch.setattr(threading.Thread, "start", tracked_thread)
        patch.setattr(WorkerThread, "stop", tracked_worker_stop)
        yield tasks, errors
        # The application-owned measurement loop stays idle between runs. Only
        # this persistent thread is exempt; per-run heartbeat/evidence/RAM
        # threads must be closed and joined before their owning test ends.
        persistent_threads = {"giraffe-run"}
        alive = {thread for thread in threads
                 if thread.is_alive() and thread.name not in persistent_threads}
        shutting_down = {thread for thread in alive
                         if isinstance(thread, WorkerThread) and thread.stopping
                         and thread.loop.is_closed() and thread in idle_at_stop}
        # Record all other leaks at the boundary, even if they happen to finish
        # during another worker's shutdown. Client state is checked here too.
        leaked_threads = alive - shutting_down
        if runner is not None and runner.LLMClient is not client:
            leaked = runner.LLMClient
            runner.LLMClient = client
            errors.append("Unrestored runner.LLMClient: " +
                          f"{getattr(leaked, '__module__', type(leaked).__module__)}."
                          f"{getattr(leaked, '__qualname__', type(leaked).__qualname__)}")
        # AnyIO queues a sentinel but does not join workers before closing its
        # loop. Allow only idle workers to finish, with one shared wait budget.
        deadline = time.monotonic() + 1
        for thread in shutting_down:
            thread.join(max(0, deadline - time.monotonic()))
        leaked_threads.update(thread for thread in shutting_down if thread.is_alive())
        if leaked_threads:
            errors.append("Giraffe threads left running: " + ", ".join(sorted(
                thread.name for thread in leaked_threads)))
        if errors:
            pytest.fail("\n".join(errors), pytrace=False)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """Fail on undeclared state writes after every finalizer this item's teardown ran.

    Offer, gateway policy/access and multi-user guards record instead of raising inside
    workload tasks. Module and session finalizers run in the last item's teardown, so a
    violation they record is reported there, never on a test in the next module.
    """
    try:
        result = yield
    except BaseException:
        if message := _undeclared_state_writes():
            # Keep the original teardown failure; pytest prints this section beside it.
            item.add_report_section("teardown", "undeclared state writes", message)
        raise
    if message := _undeclared_state_writes():
        pytest.fail(message, pytrace=False)
    return result


def _undeclared_state_writes():
    violations, states.STRICT_VIOLATIONS[:] = list(states.STRICT_VIOLATIONS), []
    return violations and "Undeclared state writes:\n" + "\n".join(dict.fromkeys(violations))


@pytest_asyncio.fixture(autouse=True)
async def giraffe_task_guard(giraffe_resource_guard):
    """Inspect before pytest closes its loop and would silently cancel orphans."""
    tasks, errors = giraffe_resource_guard
    baseline = asyncio.all_tasks()
    yield
    await asyncio.sleep(0)
    current = asyncio.current_task()
    pending = [task for task in set(tasks) | asyncio.all_tasks()
               if task not in baseline and task is not current and not task.done()]
    if pending:
        errors.append("Asyncio tasks left running: " + ", ".join(sorted(
            getattr(task.get_coro(), "__qualname__", type(task.get_coro()).__name__)
            for task in pending)))
        loop = asyncio.get_running_loop()
        local = []
        for task in pending:
            owner = task.get_loop()
            if owner.is_closed():
                continue
            if owner is loop:
                task.cancel()
                local.append(task)
            elif owner.is_running():
                owner.call_soon_threadsafe(task.cancel)
        if local:
            # Cleanup follows detection; a cooperative orphan still fails its
            # owning test. Bounded joining prevents a cascade in later tests.
            await asyncio.wait(local, timeout=.1)


# Both ASGI/test loops and the dedicated engine loop must reject cross-thread APIs.
os.environ["PYTHONASYNCIODEBUG"] = "1"


_watchdog_output = None


def pytest_configure(config):
    global _watchdog_output
    if _realtime_guard is not None:
        _realtime_guard.install()
    # A shell starts background jobs with SIGINT ignored, and children inherit
    # SIG_IGN through exec. Restore Python's normal handler so Ctrl-C tests see
    # an interactive process however the suite was launched.
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    capture = config.pluginmanager.getplugin("capturemanager")
    with capture.global_and_fixture_disabled() if capture else nullcontext():
        _watchdog_output = os.fdopen(os.dup(sys.stderr.fileno()), "w")


def pytest_unconfigure(config):
    global _watchdog_output
    if _watchdog_output is not None:
        _watchdog_output.close()
        _watchdog_output = None


@pytest.fixture(autouse=True)
def test_watchdog():
    """A wedged test must terminate CI, not merely print a traceback forever."""
    seconds = float(os.environ.get("GIRAFFE_TEST_TIMEOUT_SECONDS", "120"))
    faulthandler.dump_traceback_later(seconds, file=_watchdog_output, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture
def local_tokenizer(monkeypatch, tmp_path):
    from giraffe import local_tokenizer as sizing
    monkeypatch.setenv("HF_HOME", str(tmp_path / "fake-tokenizer-cache"))

    async def start_worker(_name, **_kwargs):
        # Match the fake clients' count through the worker protocol. In-memory
        # I/O also works with tests' virtual clocks; dedicated tokenizer tests
        # separately exercise process launch, offline loading and termination.
        class Worker:
            returncode = None
            def __init__(self):
                self.stdin = self.stdout = self
                self.rows = [{"ready": True, "chat_template": True, "token_count_scope": "chat_template"}]
            def write(self, line):
                messages = json.loads(line)["messages"]
                self.rows.append({"input_tokens": round(sum(len(m.get("content", "")) for m in messages) / 4)})
            async def drain(self):
                pass
            async def readline(self):
                return (json.dumps(self.rows.pop(0)) + "\n").encode()
            def kill(self):
                self.returncode = -9
            async def wait(self):
                return self.returncode
        return Worker()

    monkeypatch.setattr(sizing, "_start_worker", start_worker)


@pytest.fixture
def web_auto_auth():
    """Security tests override this to exercise anonymous test clients."""
    return True


@pytest.fixture(autouse=True)
def giraffe_web_client_auth(monkeypatch, web_auto_auth):
    """Give ASGI clients real per-app credentials; production auth stays enabled."""
    if not web_auto_auth:
        return
    import httpx
    from starlette.testclient import TestClient

    test_client_init = TestClient.__init__
    test_client_signature = inspect.signature(test_client_init)

    def authenticated_test_client(client, *args, **kwargs):
        # TestClient may use a different HTTP backend or a transport without
        # .app. Authenticate from its public constructor argument instead.
        bound = test_client_signature.bind(client, *args, **kwargs)
        app = bound.arguments["app"]
        token = getattr(getattr(app, "state", None), "giraffe_token", None)
        if token:
            headers = httpx.Headers(bound.arguments.get("headers"))
            headers.setdefault("X-Giraffe-Token", token)
            bound.arguments["headers"] = dict(headers)
        return test_client_init(*bound.args, **bound.kwargs)

    def authenticated_init(original):
        def initialize(client, *args, **kwargs):
            app = getattr(kwargs.get("transport"), "app", None)
            token = getattr(getattr(app, "state", None), "giraffe_token", None)
            if token:
                headers = httpx.Headers(kwargs.get("headers"))
                headers.setdefault("X-Giraffe-Token", token)
                kwargs["headers"] = headers
            original(client, *args, **kwargs)
        return initialize

    monkeypatch.setattr(httpx.Client, "__init__", authenticated_init(httpx.Client.__init__))
    monkeypatch.setattr(httpx.AsyncClient, "__init__", authenticated_init(httpx.AsyncClient.__init__))

    monkeypatch.setattr(TestClient, "__init__", authenticated_test_client)


# Node-vm UI tests load app.js and its imported modules through one shared loader.
os.environ.setdefault("GIRAFFE_TEST_APP_VM", (Path(__file__).with_name("app_vm.mjs")).as_uri())
# The loader links app.js as a real ES module inside a vm context (vm.SourceTextModule).
os.environ["NODE_OPTIONS"] = " ".join(dict.fromkeys(
    [*os.environ.get("NODE_OPTIONS", "").split(), "--experimental-vm-modules", "--disable-warning=ExperimentalWarning"]))


@pytest.fixture(autouse=True)
def outbound_hook_leak_guard():
    """A SimEndpoint (or any test) must not leave the outbound network hook behind."""
    from giraffe import outbound
    yield
    leaked = outbound.network_backend
    registry = {}
    if "tests.sim_endpoint" in sys.modules:
        registry = dict(sys.modules["tests.sim_endpoint"].NETWORK.endpoints)
    outbound.network_backend = None
    if "tests.sim_endpoint" in sys.modules:
        sys.modules["tests.sim_endpoint"].NETWORK.endpoints.clear()
    assert leaked is None and not registry, (
        f"test leaked giraffe.outbound.network_backend={leaked!r} and/or SimEndpoint "
        f"registrations {sorted(registry)}; enter SimEndpoint as a context manager")
