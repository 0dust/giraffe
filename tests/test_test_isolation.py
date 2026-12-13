"""Run the autouse guards in fresh pytest processes, including deliberate leaks."""
import os
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


def guarded_run(pytester, *sources, cleanup="", **modules):
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text() + cleanup)
    pytester.makeini("[pytest]\nasyncio_mode = auto\n")
    pytester.makepyfile(*sources, **modules)
    return pytester.runpytest_subprocess("-q", "-p", "no:cacheprovider", timeout=15)


def test_guard_reports_an_unjoined_task_even_when_it_can_cancel_it(pytester):
    result = guarded_run(pytester, """
        import asyncio
        async def test_orphan():
            asyncio.create_task(asyncio.sleep(600))
    """)
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*Asyncio tasks left running: sleep*"])


def test_guard_checks_pending_tasks_on_a_closed_custom_loop(pytester):
    result = guarded_run(pytester, """
        import asyncio
        orphan = None
        def test_orphan():
            global orphan
            loop = asyncio.new_event_loop()
            orphan = loop.create_task(asyncio.sleep(600))
            loop.close()
    """)
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*Asyncio tasks left running: sleep*"])


@pytest.mark.parametrize("daemon", [False, True])
@pytest.mark.parametrize("name", ["giraffe-guard-probe", "giraffe-heartbeat", "giraffe-evidence", "giraffe-ram"])
def test_guard_reports_a_surviving_giraffe_thread(pytester, daemon, name):
    result = guarded_run(pytester, f"""
        import threading
        stop = threading.Event()
        thread = None
        def test_orphan():
            global thread
            thread = threading.Thread(target=stop.wait,
                                      name={name!r}, daemon={daemon!r})
            thread.start()
    """, cleanup="""

def pytest_sessionfinish(session):
    # Stop only after the autouse guard has diagnosed the deliberate leak.
    module = session.items[0].module
    module.stop.set()
    module.thread.join(timeout=1)
""")
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines([f"*Giraffe threads left running: {name}*"])


def test_guard_names_and_restores_unmanaged_client_replacement(pytester):
    result = guarded_run(pytester, """
        from giraffe import runner
        original = runner.LLMClient
        class FakeClient:
            pass
        def test_a_leak():
            runner.LLMClient = FakeClient
        def test_b_next_test_is_not_contaminated():
            assert runner.LLMClient is original
    """)
    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(["*Unrestored runner.LLMClient: *FakeClient*"])


def test_guard_accepts_managed_tasks_threads_and_client_patch(pytester):
    result = guarded_run(pytester, """
        import asyncio
        import threading
        from giraffe import runner
        async def test_clean(monkeypatch):
            monkeypatch.setattr(runner, 'LLMClient', object())
            task = asyncio.create_task(asyncio.sleep(0))
            await task
            thread = threading.Thread(target=lambda: None, name='giraffe-guard-probe')
            thread.start()
            thread.join()
            await asyncio.to_thread(lambda: None)
    """)
    result.assert_outcomes(passed=1)


@pytest.mark.parametrize("source", [
    # A workload task that contains its exceptions.
    """
        import asyncio
        from giraffe import states
        async def test_violation():
            async def swallowing():
                try:
                    states.check_offer_transition("dropped_local", "started")
                except Exception:
                    pass
            await asyncio.create_task(swallowing())
    """,
    # Fixture teardown, after the test body passed.
    """
        import pytest
        from giraffe import states
        @pytest.fixture
        def late():
            yield
            states.check_multi_user_offer_outcome("new")
        def test_violation(late):
            pass
    """,
    # A leaked task's cancellation handler, run by loop cleanup after the body.
    """
        import asyncio
        from giraffe import states
        async def test_violation():
            async def handler():
                try:
                    await asyncio.sleep(600)
                except asyncio.CancelledError:
                    states.check_gateway_policy_outcome("new", "pass")
                    raise
            asyncio.create_task(handler())
            await asyncio.sleep(0)
    """,
])
def test_guard_fails_on_unconsumed_strict_violation(pytester, source):
    result = guarded_run(pytester, source)
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*Undeclared state writes*", "*Undeclared *"])


def test_guard_reports_a_contained_backend_reason_violation(pytester, monkeypatch):
    checkout = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(checkout), prepend=os.pathsep)
    result = guarded_run(pytester, """
        from giraffe import backend_cancellation, states
        from giraffe.sglang_traces import TraceUnusable
        from tests.test_backend_cancellation import _cancellation
        from tests.test_runner import client

        def evaluate_open_failure(monkeypatch, client, trace_file, error):
            attempts = []
            def cannot_open(path):
                attempts.append(path)
                raise error
            monkeypatch.setattr(backend_cancellation, "TraceTail", cannot_open)
            check = _cancellation(monkeypatch, client, {"metrics_profile": "sglang"},
                                  {"trace_file": trace_file})
            assert attempts == [trace_file]
            assert "service" in client.closed
            return check

        def test_untyped(monkeypatch, client, tmp_path):
            evaluate_open_failure(monkeypatch, client, str(tmp_path / "traces.jsonl"), ValueError("no cause"))

        def test_typed(monkeypatch, client, tmp_path):
            assert states.STRICT_VIOLATIONS == []
            check = evaluate_open_failure(monkeypatch, client, str(tmp_path / "traces.jsonl"),
                                          TraceUnusable("trace_unreadable", "no trace"))
            assert check.reasons[0].code == "backend_unverified"
            assert check.reasons[0].params == {"backend_cause": "trace_unreadable"}
    """)
    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines([
        "*ERROR at teardown of test_untyped*",
        "*Undeclared state writes*",
        "*Backend evidence open failure has no backend_cause: ValueError('no cause')*",
    ])


def test_guard_accepts_consumed_strict_violation(pytester):
    result = guarded_run(pytester, """
        from giraffe import states
        def test_consumed():
            states.check_offer_transition("dropped_local", "started")
            assert states.STRICT_VIOLATIONS
            states.STRICT_VIOLATIONS.clear()
        def test_next_starts_clean():
            assert states.STRICT_VIOLATIONS == []
    """)
    result.assert_outcomes(passed=2)


@pytest.mark.parametrize("scope", ["class", "module", "session"])
def test_guard_reports_wider_fixture_violation_on_the_item_that_ran_it(pytester, scope):
    # A module's finalizer must not be reported on the next module's clean test. A session
    # finalizer runs in the last test's teardown, so that case has a single module.
    later = {} if scope == "session" else {"test_b": "def test_b():\n    pass\n"}
    result = guarded_run(pytester, test_a=f"""
        import pytest
        from giraffe import states
        @pytest.fixture(scope={scope!r})
        def late():
            yield
            states.check_gateway_access_observation("allow", "new_reason")
        class TestA:
            def test_a(self, late):
                pass
    """, **later)
    result.assert_outcomes(passed=1 + len(later), errors=1)
    result.stdout.fnmatch_lines(["*ERROR at teardown of TestA.test_a*", "*Undeclared state writes*"])


def test_guard_keeps_a_teardown_failure_and_its_violations(pytester):
    result = guarded_run(pytester, """
        from giraffe import runner, states
        class FakeClient:
            pass
        def test_both():
            runner.LLMClient = FakeClient
            states.check_gateway_access_observation("allow", "new_reason")
    """)
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*Unrestored runner.LLMClient*", "*Undeclared state writes*", "*new_reason*"])
