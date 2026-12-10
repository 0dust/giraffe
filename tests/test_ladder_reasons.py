"""Verdict reasons of the runner ladder (``runner._checks``): each branch through the production ladder."""
from __future__ import annotations

import pytest

from giraffe import runner
from giraffe.models import RequestRecord, Target
from tests.reasons import assert_reasons
from tests.test_runner import config


def record(index, check="serving", scenario="warm", **fields):
    values = dict(id=f"r{index}", target="service", fixture_id="f", scenario=scenario, check_ids=[check],
                  started_at="now", status="completed", valid=True, elapsed_ms=10.0)
    return RequestRecord(**(values | fields))


def failed(index, check="serving", **fields):
    return record(index, check, status="failed", valid=False, error="request failed",
                  error_code="request_failed", **fields)


def budget_spent(index, check="serving", scenario="warm", **fields):
    return record(index, check, scenario, valid=False, finish_reason="length", output="",
                  error_code="reasoning_budget_exhausted", **fields)


def ladder(check_id, records=(), *, run_setup=None, **settings):
    """The check ``_checks`` returns for ``records`` (the overlays after the ladder included)."""
    run = runner._Run(config(checks=[check_id], **settings), None, None)
    run.records = list(records)
    if run_setup:
        run_setup(run)
    return next(check for check in runner._checks(run, run.config.targets[0]) if check.id == check_id)


# --- Ladder head --------------------------------------------------------------------------------

def test_unselected_checks_are_labelled():
    check = ladder("serving")
    run = runner._Run(config(checks=["serving"]), None, None)
    results = {item.id: item for item in runner._checks(run, run.config.targets[0])}
    assert_reasons(results["access"], "not_selected", sentence="Not selected for this run.")
    assert_reasons(results["load"], "not_selected", sentence="Not selected.")
    assert check.status == "inconclusive"


def _restart_blocked(monkeypatch, *, status=0, spend=False, start_error=None):
    """``_restart`` with its hook on the test's clock, then the access check ``_checks`` returns."""
    from tests.test_gateway_attribution_review import restart_hook
    from tests.virtual_clock import run_virtual
    command = restart_hook(monkeypatch, status=status)
    if start_error:
        async def cannot_start(*command, **kwargs):
            raise start_error
        monkeypatch.setattr("asyncio.create_subprocess_exec", cannot_start)
    target = Target(name="service", model="local", url="http://localhost:1234",
                    restart_command=None if status is None else command)
    run = runner._Run(config(targets=[target], checks=["access"], restart_target="service"), None, None)
    if spend:
        run.budget_used = run.config.max_requests
    assert not run_virtual(monkeypatch, runner._restart(run, target))
    return next(check for check in runner._checks(run, target) if check.id == "access")


def test_restart_without_a_command_blocks_with_its_code(monkeypatch):
    assert_reasons(_restart_blocked(monkeypatch, status=None), "restart_command_missing",
                   sentence="Explicit restart requires a configured restart_command")


def test_restart_without_budget_blocks_with_the_budget_code(monkeypatch):
    check = _restart_blocked(monkeypatch, spend=True)
    assert check.status == "blocked"
    assert_reasons(check, "budget_limited", sentence="No remaining run budget for restart and readiness")


def test_restart_hook_exit_status_is_its_param(monkeypatch):
    assert_reasons(_restart_blocked(monkeypatch, status=3), "restart_hook_failed",
                   sentence="Restart hook exited with status 3", exit_status=3)


def test_restart_hook_that_cannot_start_is_a_hook_failure_without_status(monkeypatch):
    check = _restart_blocked(monkeypatch, start_error=FileNotFoundError("missing-hook"))
    assert_reasons(check, "restart_hook_failed", sentence="Restart hook did not complete (FileNotFoundError)")
    assert check.reasons[0].params == {}


def test_blocked_restart_without_a_recorded_cause_is_not_ready():
    def setup(run):
        run.observations["service"]["restart"] = {"status": "blocked"}
    check = ladder("serving", run_setup=setup)
    assert_reasons(check, "restart_not_ready", sentence="Restart readiness unavailable")


# --- No records, access -------------------------------------------------------------------------

def test_no_records_outside_and_inside_the_unfinished_set():
    assert_reasons(ladder("serving"), "no_applicable_requests_completed",
                   sentence="No applicable requests completed within the run budget.")
    check = ladder("serving", run_setup=lambda run: run.unfinished["service"].add("serving"),
                   max_requests=None, max_duration_seconds=5)
    assert check.status == "inconclusive"
    # The stop overlays need a stop kind; with none latched the ladder's own code stays.
    assert check.metrics["reason_code"] == "unfinished"
    assert_reasons(check, "unfinished", sentence="No applicable requests completed within the run budget.")


@pytest.mark.parametrize(("records", "status", "failed_causes", "denied", "disconnected"), [
    ([failed(1, "access", http_status=401), failed(2, "access", http_status=403)], "blocked", ["auth_denied"], 2, 0),
    ([record(1, "access"), failed(2, "access", exception_class="httpx.ConnectError")], "fail",
     ["transport_failed"], 0, 1),
])
def test_access_auth_or_transport_failure_names_what_failed(records, status, failed_causes, denied, disconnected):
    check = ladder("access", records)
    assert check.status == status
    assert_reasons(check, "auth_or_transport_failed",
                   sentence="Authentication or transport continuity failed on the configured route.",
                   failed=failed_causes, denied=denied, disconnected=disconnected)


def test_access_without_a_valid_response():
    check = ladder("access", [record(1, "access", status="timeout", valid=False)])
    assert_reasons(check, "no_valid_access_response",
                   sentence="No valid access response; timeout or inference failure observed.")


# --- Serving ------------------------------------------------------------------------------------

def test_serving_error_rate_with_and_without_rate_limits():
    check = ladder("serving", [failed(1, http_status=500), failed(2, http_status=500)])
    assert_reasons(check, "error_rate_exceeded",
                   sentence="Invalid completions, errors or timeouts exceeded the configured allowance.",
                   error_rate=1.0, rate_limited=0)
    check = ladder("serving", [failed(1, http_status=500), failed(2, http_status=429)])
    assert_reasons(check, "error_rate_exceeded", sentence="1 requests were also rate limited (HTTP 429).",
                   error_rate=1.0, rate_limited=1)


def test_serving_rate_limited():
    check = ladder("serving", [record(1), failed(2, http_status=429), failed(3, http_status=429)])
    assert check.metrics["reason_code"] == "rate_limited"
    assert_reasons(check, "rate_limited", sentence="2 requests were rate limited (HTTP 429).", rate_limited=2)


def test_serving_reasoning_budget():
    check = ladder("serving", [record(1), budget_spent(2)])
    assert_reasons(check, "reasoning_budget_exhausted",
                   sentence="Reasoning exhausted the output budget before an answer.", count=1)


def test_serving_nothing_evaluated():
    check = ladder("serving", [record(1, status="cancelled", valid=False)])
    assert_reasons(check, "no_evaluated_requests",
                   sentence="No request reached an evaluated outcome; every request was stopped or not sent.")


def test_a_passing_check_left_unfinished_is_labelled():
    check = ladder("serving", [record(1), record(2)], run_setup=lambda run: run.unfinished["service"].add("serving"))
    assert_reasons(check, "unfinished",
                   sentence="This check was unfinished when a run budget or stop condition was reached.")
