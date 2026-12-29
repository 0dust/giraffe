"""Verdict reasons from the integrated check evaluators and run finalization."""
from __future__ import annotations

import pytest

from giraffe import reason_codes as rc, runner
from giraffe.models import Limits, RequestRecord, Target
from tests.reasons import assert_reasons
from tests.test_runner import client as client, config, stop_verified, stopped_evidence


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
    """Evaluate the selected check through the same runner entry point used for live runs."""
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


def _restart_blocked(monkeypatch, *, status=0, spend=False, start_error=None, seconds=0):
    """``_restart`` with its hook on the test's clock, then the access check ``_checks`` returns."""
    from tests.test_gateway_attribution_review import restart_hook
    from tests.virtual_clock import run_virtual
    command = restart_hook(monkeypatch, seconds=seconds, status=status)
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


def test_restart_hook_that_outlives_its_timeout_is_a_hook_failure(monkeypatch):
    check = _restart_blocked(monkeypatch, seconds=60)
    assert_reasons(check, "restart_hook_failed", sentence="Restart hook did not complete (TimeoutError)")
    assert check.reasons[0].params == {}


def test_blocked_restart_with_a_cause_but_no_label_is_reported(monkeypatch):
    """A restart sentence without its label surfaces as a labelling gap, not a default code."""
    from giraffe import states
    def setup(run):
        run.observations["service"]["restart"] = {"status": "blocked", "reason": "Some new restart cause"}
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", True)
    with pytest.raises(AssertionError, match="reason missing"):
        ladder("serving", run_setup=setup)


def test_blocked_restart_without_a_recorded_cause_is_not_ready():
    def setup(run):
        run.observations["service"]["restart"] = {"status": "blocked"}
    check = ladder("serving", run_setup=setup)
    assert_reasons(check, "restart_not_ready", sentence="Restart readiness unavailable")


# --- Restart refusals and cuts carry the run's own cause (_Run.halt_reason / refusal_reason) ------

async def _latch_user(run):
    run.stop.set()


async def _latch_duration(run):
    import asyncio
    from giraffe import clock
    await asyncio.sleep(run.deadline - clock.monotonic() + 1)


async def _latch_memory(run):
    run.rss_at_start_bytes = 0
    run.memory_sample(2 * run.config.max_memory_mb * 1024**2, unfinished={("service", "access")})


async def _latch_errors(run):
    run.errors = run.config.stop_after_errors


async def _latch_rate_limit(run):
    for _ in range(run.config.stop_after_errors):
        run.observe_http_status("service", 429, 0.0, count_toward_stop=True)


async def _latch_cancelled(run):
    from giraffe import states
    run._latch_stop(states.STOP_KIND_CANCELLED)


async def _latch_endpoint(run):
    import asyncio
    run.endpoint_attempt("service")
    await asyncio.sleep(run.config.unresponsive_for_seconds + 1)
    for _ in range(run.config.unresponsive_after_failures):
        run.endpoint_failure("service")


async def _latch_endpoint_then_user(run):
    await _latch_endpoint(run)
    run.stop.set()


async def _latch_budget(run):
    run.budget_used = run.config.max_requests


async def _latch_budget_then_user(run):
    while run.reserve_offer("service"):
        pass
    run.stop.set()


async def _latch_quota(run):
    run.budget_used = run.budget_counts["service"] = run.quotas["service"]


async def _latch_nothing(run):
    pass


ENDPOINT = {"unresponsive_after_failures": 2, "unresponsive_for_seconds": 1}
OTHER = Target(name="other", model="local", url="http://localhost:1235")
# (latch, settings, extra targets, expected reason; None = this target's recorded endpoint abort reason)
REFUSALS = {
    "user": (_latch_user, {"max_requests": None}, [], rc.reason("run_stopped_by_user")),
    "time_limit": (_latch_duration, {"max_requests": None}, [], rc.reason("time_limited")),
    "memory": (_latch_memory, {"max_requests": None, "max_memory_mb": 1}, [],
               rc.reason("memory_limit_reached", growth_mib=2, limit_mib=1)),
    "error_threshold": (_latch_errors, {"max_requests": None}, [], rc.reason("error_threshold_reached", max_errors=20)),
    "rate_limit": (_latch_rate_limit, {"max_requests": None}, [], rc.reason("run_stopped", stop_kind="rate_limit")),
    "cancelled": (_latch_cancelled, {"max_requests": None}, [], rc.reason("run_stopped", stop_kind="cancelled")),
    "endpoint": (_latch_endpoint, {"max_requests": None, **ENDPOINT}, [], None),
    # With a second target the abort is this target's own, and the user stop is latched after it.
    "endpoint_then_user": (_latch_endpoint_then_user, {"max_requests": None, **ENDPOINT}, [OTHER], None),
    "request_budget": (_latch_budget, {}, [], rc.reason("budget_limited")),
    "target_quota": (_latch_quota, {"max_requests": 10}, [OTHER], rc.reason("budget_limited")),
    # The budget is spent through reserve_offer, then the user stops: the stop cause wins over budget_limited.
    "budget_then_user": (_latch_budget_then_user, {"max_requests": 2}, [], rc.reason("run_stopped_by_user")),
}


def _restart_run(monkeypatch, latch, *, settings=None, targets=(), seconds=0, before=None):
    """A run (created on the test's clock) latched by ``latch``, then ``_restart``; returns (run, access check)."""
    from tests.test_gateway_attribution_review import restart_hook
    from tests.virtual_clock import run_virtual
    command = restart_hook(monkeypatch, seconds=seconds)
    service = Target(name="service", model="local", url="http://localhost:1234", restart_command=command)

    async def scenario():
        run = runner._Run(config(targets=[service, *targets], checks=["access"], restart_target="service",
                                 **(settings or {})), None, None)
        if before:
            before(run)
        await latch(run)
        assert not await runner._restart(run, service)
        return run
    run = run_virtual(monkeypatch, scenario())
    return run, next(check for check in runner._checks(run, service) if check.id == "access")


@pytest.mark.parametrize("name", list(REFUSALS))
def test_refused_restart_carries_the_refusal_cause(monkeypatch, name):
    latch, settings, targets, expected = REFUSALS[name]
    run, check = _restart_run(monkeypatch, latch, settings=settings, targets=targets)
    expected = expected or run.endpoint_abort_reasons["service"]
    assert check.status == "blocked"
    assert run.observations["service"]["restart"]["reason"] == "No remaining run budget for restart and readiness"
    assert_reasons(check, expected.code, sentence="No remaining run budget for restart and readiness",
                   **expected.params)
    assert check.reasons == [expected, rc.reason("restart_refused")]
    assert all(item.code != "restart_refused" for item in run.failed_restart_reasons("service"))
    if name.startswith("endpoint"):
        assert expected.code == "endpoint_unresponsive" and expected.params["consecutive_failures"] == 2


HALT_KINDS = {
    "user": "user",
    "time_limit": "duration",
    "memory": "memory",
    "error_threshold": "error_threshold",
    "rate_limit": "rate_limit",
    "cancelled": "cancelled",
    "endpoint": "endpoints_unresponsive",
    "endpoint_then_user": "endpoints_unresponsive",
    "request_budget": "request_budget",
    "target_quota": "none",
    "budget_then_user": "user",
    "nothing": "none",
}


@pytest.mark.parametrize("name", [*REFUSALS, "nothing"])
def test_refusal_and_halt_reasons_match_allowed_and_stop_reason(monkeypatch, name):
    """allowed(t) is false iff refusal_reason(t) is not None (read after allowed(), which latches the budget stop);
    stop_reason(t) is truthy iff halt_reason(t) is not None. Every stop is latched through its own path."""
    from tests.virtual_clock import run_virtual
    latch, settings, targets, _ = REFUSALS.get(name, (_latch_nothing, {}, [], None))

    async def scenario():
        run = runner._Run(config(targets=[Target(name="service", model="local", url="http://localhost:1234"),
                                          *targets], checks=["access"], **settings), None, None)
        await latch(run)
        allowed = run.allowed("service")
        refusal = run.refusal_reason("service")
        halted = run.stop_reason("service")
        halt = run.halt_reason("service")
        return allowed, refusal, halted, halt, run.halt_kind("service")
    allowed, refusal, halted, halt, kind = run_virtual(monkeypatch, scenario())
    assert (not allowed) == (refusal is not None), (name, allowed, refusal)
    assert bool(halted) == (halt is not None), (name, halted, halt)
    assert (name == "nothing") == allowed
    assert (name in {"nothing", "target_quota"}) == (halt is None)
    assert kind == HALT_KINDS[name]
    assert (kind == "none") == (halt is None)


def test_restart_hook_wait_cut_by_the_run_deadline_is_the_time_limit(monkeypatch):
    run, check = _restart_run(monkeypatch, _latch_nothing, settings={"max_duration_seconds": 1}, seconds=60)
    assert_reasons(check, "time_limited", sentence="Restart hook did not complete (TimeoutError)")
    assert check.reasons == [rc.reason("time_limited")]


@pytest.mark.parametrize("check_id", ["access", "first_output"])
def test_only_a_refused_restart_advises_more_run_budget(monkeypatch, check_id):
    """Both checks are blocked by the run's time limit; only the refusal means the restart had no allowance left."""
    def advice(run):
        run.config.checks = [check_id]
        blocked = next(check for check in runner._checks(run, run.config.targets[0]) if check.id == check_id)
        assert blocked.status == "blocked" and blocked.reasons[0] == rc.reason("time_limited")
        return blocked.advice
    refused, _ = _restart_run(monkeypatch, _latch_duration, settings={"max_requests": None})
    timed_out, _ = _restart_run(monkeypatch, _latch_nothing, settings={"max_duration_seconds": 1}, seconds=60)
    assert advice(refused).startswith("Allow more max_duration_seconds")
    assert advice(timed_out).startswith("Verify server availability" if check_id == "access" else "Inspect slow requests")


def test_restart_hook_wait_cut_at_the_tie_is_the_time_limit(monkeypatch):
    """The run deadline and the request timeout are the same bound: the run's time limit bounded the wait."""
    from giraffe import clock

    def tie(run):
        run.deadline = clock.monotonic() + run.config.request_timeout_seconds
        assert run.deadline - clock.monotonic() == run.config.request_timeout_seconds
    run, check = _restart_run(monkeypatch, _latch_nothing, seconds=60, before=tie)
    assert_reasons(check, "time_limited", sentence="Restart hook did not complete (TimeoutError)")


def test_restart_hook_wait_cut_by_the_request_timeout_stays_a_hook_failure(monkeypatch):
    run, check = _restart_run(monkeypatch, _latch_nothing, settings={"max_duration_seconds": 5}, seconds=60)
    assert_reasons(check, "restart_hook_failed", sentence="Restart hook did not complete (TimeoutError)")
    assert check.reasons[0].params == {}


def _readiness(monkeypatch, client, ready, execute=None, *, targets=(), **settings):
    """``_target`` from a completed restart hook through the readiness loop, with this client's ready/execute."""
    from giraffe.fixtures import builtin_fixtures
    from giraffe import clock
    from tests.virtual_clock import run_virtual
    service = Target(name="service", model="local", url="http://localhost:1234")
    cfg = config(targets=[service, *targets], checks=["access"], restart_target="service", **settings)
    holder = {}

    class Cold(client):
        async def ready(self, deadline):
            return await ready(holder["run"])

        async def execute(self, spec, **kwargs):
            if execute is None:
                return await super().execute(spec, **kwargs)
            return await execute(holder["run"], super().execute, spec, **kwargs)

    async def restart(run, target):
        run.observations[target.name]["restart"] = {
            "requested": True, "status": "hook_completed", "readiness_ms": None, "started_monotonic": clock.monotonic()}
        return True
    monkeypatch.setattr(runner, "LLMClient", Cold)
    monkeypatch.setattr(runner, "_restart", restart)

    async def scenario():
        run = holder["run"] = runner._Run(cfg, None, None)
        await runner._target(run, service, builtin_fixtures(cfg))
        return run
    run = run_virtual(monkeypatch, scenario())
    assert run.observations["service"]["restart"]["status"] == "blocked"
    return run, next(check for check in runner._checks(run, service) if check.id == "access")


async def _ready(run):
    return True


async def _never_ready(run):
    return False


async def _failed_probe_tripping_errors(run, execute, spec, **kwargs):
    result = await execute(spec, **kwargs)
    run.errors = run.config.stop_after_errors  # another target's failures reach the threshold meanwhile
    result.status, result.valid, result.http_status, result.error = "failed", False, 500, "HTTP 500"
    return result


async def _slow_probe(run, execute, spec, **kwargs):
    import asyncio
    await asyncio.sleep(30)
    return await execute(spec, **kwargs)


async def _user_stop_then_ready(run):
    run.stop.set()
    return True


async def _user_stop_not_ready(run):
    run.stop.set()
    return False


async def _others_spend_the_budget(run):
    run.budget_used = run.config.max_requests
    run.allowed("other")  # the other target's next offer latches the shared request-budget stop
    return False


async def _slots_held(run):
    while not run.slots.empty():
        run.slots.get_nowait()
    return True


async def _slots_held_and_budget_spent(run):
    run.budget_used = run.config.max_requests
    run.allowed("other")  # the soft request-budget stop latches; the exempt probe is not refused by it
    return await _slots_held(run)


async def _errors_trip_while_readiness_runs_out(run):
    import asyncio
    run.errors = run.config.stop_after_errors  # latched by the stop_reason call after the loop, not seen by it
    await asyncio.sleep(run.config.readiness_timeout_seconds + 1)
    return False


@pytest.mark.parametrize("ready,execute,settings,targets,code,outcome", [
    # The probe ran and did not succeed (a stop latched meanwhile is not its cause).
    (_ready, _failed_probe_tripping_errors, {}, (), "restart_not_ready", "failed"),
    # The probe reached the readiness deadline in flight: an intentional stop, not a cut.
    (_ready, _slow_probe, {"readiness_timeout_seconds": 1}, (), "restart_not_ready", "intentional_stop"),
    # The probe was cut in flight by the run deadline.
    (_ready, _slow_probe, {"readiness_timeout_seconds": 10, "max_duration_seconds": 1}, (), "time_limited", "cancelled"),
    # The probe was not sent: admission ran out of readiness time while every slot was held.
    (_slots_held, None, {"readiness_timeout_seconds": 1}, (), "restart_not_ready", None),
    # The same with only the soft request budget latched: not a hard cause, so not this exit's cause.
    (_slots_held_and_budget_spent, None, {"readiness_timeout_seconds": 1, "max_requests": 10}, (OTHER,),
     "restart_not_ready", None),
    # The probe was not sent: the user stopped the run.
    (_user_stop_then_ready, None, {}, (), "run_stopped_by_user", None),
    # The loop test saw the stop.
    (_user_stop_not_ready, None, {}, (), "run_stopped_by_user", "no probe"),
    (_others_spend_the_budget, None, {"max_requests": 10}, (OTHER,), "budget_limited", "no probe"),
    # Time ran out: the readiness budget, or the run deadline, was the bound.
    (_never_ready, None, {"readiness_timeout_seconds": 1}, (), "restart_not_ready", "no probe"),
    # Readiness's own budget was the bound: a stop latched meanwhile is not what ended it.
    (_errors_trip_while_readiness_runs_out, None, {"readiness_timeout_seconds": 1}, (), "restart_not_ready",
     "no probe"),
    (_never_ready, None, {"readiness_timeout_seconds": 10, "max_duration_seconds": 1}, (), "time_limited", "no probe"),
])
def test_readiness_is_labelled_by_the_exit_that_ended_it(monkeypatch, client, ready, execute, settings, targets,
                                                          code, outcome):
    from giraffe.request_outcome import request_outcome
    run, check = _readiness(monkeypatch, client, ready, execute, targets=targets, **settings)
    probes = [r for r in run.records if r.scenario == "readiness"]
    if outcome == "no probe" or outcome is None:
        assert not probes
    else:
        assert [request_outcome(r) for r in probes] == [outcome]
    assert check.status == "blocked"
    assert_reasons(check, code, sentence="No successful inference within readiness budget")


def test_restart_cancelled_by_a_user_stop_carries_the_stop(monkeypatch, client):
    """The stop monitor cancels the restart hook: the blocked restart has no sentence of its own."""
    import asyncio
    from tests.test_gateway_attribution_review import restart_hook
    from tests.test_runner import check as check_of
    from tests.virtual_clock import run_virtual
    command = restart_hook(monkeypatch, seconds=60)
    service = Target(name="service", model="local", url="http://localhost:1234", restart_command=command)

    async def scenario():
        stop = asyncio.Event()
        asyncio.get_running_loop().call_later(1, stop.set)
        return await runner.run_suite(config(targets=[service], checks=["access"], restart_target="service",
                                             max_duration_seconds=30, request_timeout_seconds=120), stop_event=stop)
    check = check_of(run_virtual(monkeypatch, scenario()), "access")
    assert check.status == "blocked"
    assert_reasons(check, "run_stopped_by_user", sentence="Restart readiness unavailable")


def test_interrupted_restart_names_this_targets_endpoint_abort_before_a_later_stop(monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        run = runner._Run(config(targets=[Target(name="service", model="local", url="http://localhost:1234"), OTHER],
                                 checks=["access"], max_requests=None, **ENDPOINT), None, None)
        await _latch_endpoint_then_user(run)
        run.stop_reason("service")
        run.observations["service"]["restart"] = {"status": "blocked"}
        return run
    run = run_virtual(monkeypatch, scenario())
    check = next(c for c in runner._checks(run, run.config.targets[0]) if c.id == "access")
    assert run.stop_cause.kind == "user"
    assert_reasons(check, "endpoint_unresponsive", sentence="Restart readiness unavailable", consecutive_failures=2)


def test_interrupted_restart_with_only_the_soft_budget_latched_is_not_ready(monkeypatch):
    def setup(run):
        run.budget_used = run.config.max_requests
        run.allowed("service")
        run.observations["service"]["restart"] = {"status": "blocked"}
    check = ladder("access", run_setup=setup)
    assert check.status == "blocked"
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


# --- first_output, generation -------------------------------------------------------------------

@pytest.fixture
def timing(local_tokenizer):
    from tests.test_timing_evidence_classification import answer, assess
    return answer, assess


def test_first_output_qualified_violation_and_client_delay():
    from tests.test_first_output_p95 import assess
    for delayed_slow in (0, 1):
        check = assess(2, delayed_slow)
        assert check.status == "fail"
        assert check.metrics["violations"] == ["19", "20"]
        assert_reasons(check, "timing_limit_exceeded",
                       sentence="Observed request timing exceeded a configured limit without overlapping client scheduling delay.",
                       violations=2, qualified=True)
    assert_reasons(assess(1, 1), "client_delayed",
                   sentence="Client scheduling delay prevents attributing observed timing violations to the endpoint.",
                   violations=2)
    delayed = assess(0, 2)
    assert delayed.reasons[0].params == {"violations": len(delayed.metrics["unattributed_timing_violations"])} == {
        "violations": 2}


def test_timing_without_an_acceptance_limit(timing):
    answer, assess = timing
    check = assess("first_output", [answer(str(index), "first_output") for index in range(2)], first_output_ms=None)
    assert check.metrics["reason_code"] == "missing_acceptance_limit"
    assert_reasons(check, "missing_acceptance_limit", sentence="no acceptance limit configured.")


def test_timing_violations_without_valid_replies_are_unqualified():
    """Invalid replies still time out the first answer; the violations are not qualified by valid ones."""
    from giraffe.models import Limits, RunConfig
    from giraffe.timing import TimingHealth
    from tests.test_check_intent_round2_core import record as timed
    configured = RunConfig(targets=[dict(name="t", url="http://local", model="m")], checks=["first_output"],
                           limits=Limits(first_output_ms=1000))
    run = runner._Run(configured, None, None)
    run.timing_health = TimingHealth(0)
    run.records = [timed(str(index), check_ids=["first_output"], valid=False, timing_start_ms=index * 30000,
                         completed_ms=index * 30000 + 3000, elapsed_ms=3000, first_output_ms=2000,
                         last_output_ms=2001, stream_end_ms=3000) for index in range(3)]
    check = next(check for check in runner._checks(run, configured.targets[0]) if check.id == "first_output")
    assert check.status == "fail"
    assert_reasons(check, "timing_limit_exceeded", sentence="Observed request timing exceeded a configured limit.",
                   violations=3, qualified=False)


def test_timing_with_too_few_samples_or_client_delay(timing, monkeypatch):
    answer, assess = timing
    check = assess("first_output", [answer("1", "first_output")], first_output_ms=100)
    assert check.metrics["reason_code"] == "insufficient_timing_samples"
    assert_reasons(check, "too_few_samples",
                   sentence="Timing has too few successful samples or overlapping client scheduling delay.",
                   completed=1, required=2)
    monkeypatch.setattr(runner, "run_quality", lambda *args: {"status": "client_delayed", "affected_metrics": {}})
    check = assess("first_output", [answer(str(index), "first_output") for index in range(2)], first_output_ms=100)
    assert check.metrics["reason_code"] == "client_delayed"
    assert_reasons(check, "client_delayed",
                   sentence="Timing has too few successful samples or overlapping client scheduling delay.")
    assert check.reasons[0].params == {}


@pytest.mark.parametrize("check_id", ["first_output", "generation"])
def test_timing_reasoning_budget(timing, check_id):
    answer, assess = timing
    records = [answer(str(index), check_id) for index in range(2)] + [answer(
        "spent", check_id, valid=False, output="", output_chars=0, answer_chars=0, reasoning="reasoning only",
        finish_reason="length", error_code="reasoning_budget_exhausted")]
    assert_reasons(assess(check_id, records, first_output_ms=100, latency_ms=100), "reasoning_budget_exhausted",
                   sentence="Reasoning exhausted the output budget before an answer.", count=1)


def test_missing_first_output_and_generation_timing(timing):
    answer, assess = timing
    check = assess("first_output", [answer("1", "first_output"), answer("2", "first_output", first_output_ms=None)],
                   first_output_ms=100)
    assert_reasons(check, "missing_timing", sentence="Useful first-output timing unavailable for some responses.")
    check = assess("generation", [answer(str(index), "generation", max_stream_gap_ms=None, answer_reads=1)
                                  for index in range(2)], stream_gap_ms=500)
    assert_reasons(check, "missing_timing", missing_metrics=["stream_gap_ms"],
                   sentence="Configured generation limits cannot be checked with available stream or token measurements.")


def test_unseparated_reasoning_tokens_rewrites_the_sentence_and_its_reason(timing):
    answer, assess = timing
    records = [answer(str(index), "generation", reasoning="thinking", output_tokens=None, completion_tokens=11)
               for index in range(2)]
    check = assess("generation", records, min_output_tokens_per_second=1)
    assert_reasons(check, "unseparated_reasoning_tokens", missing_metrics=["generation_tokens_per_second"],
                   sentence="Reasoning output has no usable reasoning-token usage breakdown; "
                            "answer generation pace cannot be measured.")
    assert len(check.reasons) == 1


def test_too_few_streamed_samples_names_the_measure(timing):
    answer, assess = timing
    records = [answer("measured", "generation", first_read_output_tokens=1, last_read_output_tokens=4),
               answer("single", "generation", output="a", output_chars=1, answer_chars=1, output_tokens=1,
                      completion_tokens=1, answer_reads=1, answer_chunks=1, first_read_answer_chars=1)]
    assert_reasons(assess("generation", records, min_output_tokens_per_second=1), "too_few_streamed_samples",
                   sentence="Too few measurable streamed answers to assess generation pace.",
                   measure="generation_rate", samples=1, min_samples=2)
    records = [answer("streamed", "generation", max_stream_gap_ms=5),
               answer("one-read", "generation", answer_reads=1, output_tokens=1, completion_tokens=1)]
    assert_reasons(assess("generation", records, stream_gap_ms=500), "too_few_streamed_samples",
                   sentence="Too few answers streamed over separate network reads to assess pauses.",
                   measure="stream_gaps", samples=1, min_samples=2)


# --- context, correctness, json -----------------------------------------------------------------

def context(*, limit=1000, tokens=900, wrong=(), reject=(), fail=(), drop=(), **settings):
    """The context check for the built-in recall fixtures, answered as given."""
    from giraffe.fixtures import builtin_fixtures, score_response
    from tests.test_execution_reliability import config as run_config
    from tests.test_fixtures import record as answered
    configured = run_config(checks=["context"], context_limit=limit, **settings)
    run = runner._Run(configured, None, None)
    for index, spec in enumerate(builtin_fixtures(configured)["context"]):
        if index in drop:
            continue
        failure = (dict(status="failed", valid=False, http_status=400, error_code="context_length_rejected")
                   if index in reject else dict(status="failed", valid=False, http_status=500,
                                                error_code="http_error_status") if index in fail else {})
        result = answered(spec, "wrong" if index in wrong else spec.expected, target="t", input_tokens=tokens,
                          workload=spec.workload, **failure)
        run.records.append(result if failure else score_response(spec, result))
    return next(check for check in runner._checks(run, configured.targets[0]) if check.id == "context")


@pytest.mark.parametrize("preparations,params", [
    (None, {}),
    # The seed value local_tokenizer writes before any outcome is known: not established, so omitted.
    ([{"status": "unavailable", "reason_code": "tokenizer_unavailable"}], {}),
    ([{"status": "unavailable", "reason_code": "input_sizing_unavailable"}], {"calibration_code": "input_sizing_unavailable"}),
    ([{"status": "calibrated", "reason_code": None},
      {"status": "unavailable", "reason_code": "context_window_exceeded"}], {"calibration_code": "context_window_exceeded"}),
])
def test_context_preparation_unavailable(preparations, params):
    def setup(run):
        run.observations["service"]["context_calibration"] = {"status": "unavailable", "reason": "no tokenizer"} | (
            {"preparations": preparations} if preparations is not None else {})
    check = ladder("context", run_setup=setup)
    assert_reasons(check, "context_preparation_unavailable", sentence="Context preparation unavailable: no tokenizer",
                   **params)
    assert check.reasons[0].params == params
    if not params:
        assert "calibration_code" not in check.reasons[0].params


def test_context_request_failures():
    assert_reasons(context(fail=(0,)), "requests_failed", phase="context",
                   sentence="Context prompts encountered HTTP or protocol failures.")


def test_context_rejection_below_and_without_size_evidence():
    assert_reasons(context(reject=(0,), tokens=100), "context_rejected_below_limit",
                   sentence="Server rejected a prompt sized at 100 tokens", rejected_tokens=100, context_limit=1000)
    assert_reasons(context(reject=(0,)), "context_rejection_unverified", rejected=1,
                   sentence="server rejected a context prompt without calibrated size evidence below the safety margin")


@pytest.mark.parametrize("tokens,scope,proves_failure", [
    (700, "chat_template", True),
    (701, "chat_template", False),
    (700, "message_content", False),
    (700, "builtin_reference", False),
])
def test_context_rejection_uses_calibrated_scope_and_safety_margin(tokens, scope, proves_failure):
    rejection = record(1, "context", scenario="context", status="failed", valid=False, http_status=400,
                       error_code="context_length_rejected",
                       workload={"calibrated_input_tokens": tokens, "token_count_scope": scope})
    check = ladder("context", [rejection], context_limit=1000)
    if proves_failure:
        assert check.status == "fail"
        assert_reasons(check, "context_rejected_below_limit", rejected_tokens=tokens, context_limit=1000,
                       sentence="Server rejected a prompt sized at 700 tokens, below the safety margin")
    else:
        assert check.status == "inconclusive"
        assert_reasons(check, "context_rejection_unverified", rejected=1,
                       sentence="server rejected a context prompt without calibrated size evidence below the safety margin")


def test_context_correctness_and_near_limit_recall():
    from giraffe.models import Limits
    assert_reasons(context(wrong=(0,)), "correctness_below_limit", sentence="5 of 6 answers correct",
                   correct=5, scored=6, min_correctness=1.0)
    check = context(wrong=(5,), limits=Limits(min_correctness=.5, min_samples=2))
    assert_reasons(check, "near_limit_recall_missed", positions=["end"],
                   sentence="Near-limit exact answer failed at position(s): long/0 chars/end (wrong answer).")
    # Two sizes: the reason names each position once, in fixture order; the sentence keeps every label.
    check = context(wrong=(2, 5), limits=Limits(min_correctness=.5, min_samples=2))
    assert_reasons(check, "near_limit_recall_missed", positions=["end"],
                   sentence="Near-limit exact answer failed at position(s): "
                            "long/0 chars/end (wrong answer), short/0 chars/end (wrong answer).")
    check = context(wrong=(5, 0), limits=Limits(min_correctness=.5, min_samples=2))
    assert_reasons(check, "near_limit_recall_missed", positions=["beginning", "end"],
                   sentence="Near-limit exact answer failed at position(s): "
                            "long/0 chars/end (wrong answer), short/0 chars/beginning (wrong answer).")


def test_context_positions_are_the_fixture_positions():
    from giraffe.fixtures import builtin_fixtures
    from tests.test_execution_reliability import config as run_config
    specs = builtin_fixtures(run_config(checks=["context"], context_limit=100_000))["context"]
    assert {spec.workload["position_coverage"]["positions"] == list(rc.CONTEXT_POSITIONS) for spec in specs} == {True}
    assert [spec.context_position for spec in specs] == [*rc.CONTEXT_POSITIONS] * 2


def test_context_coverage_limits():
    assert_reasons(context(tokens=100, max_output_tokens=300), "context_output_reservation",
                   sentence="The configured output allowance (300 tokens) leaves 700 input tokens",
                   max_output_tokens=300, available_input_tokens=700, required_input_tokens=800)
    assert_reasons(context(limit=128, tokens=120), "reduced_position_coverage",
                   sentence="reduced fact-position coverage (context_limit too small)")
    assert_reasons(context(tokens=100), "near_limit_unverified", context_limit=1000, observed_max_input_tokens=100,
                   sentence="Recall fixtures passed at observed lengths; near-limit token context was not verified.")
    check = context(drop=(5,))
    assert_reasons(check, "near_limit_unverified", positions=["end"], context_limit=1000,
                   observed_max_input_tokens=900,
                   sentence="Near-limit recall was not verified at position(s): long/0 chars/end.")
    check = context(drop=(1, 2, 4))
    assert_reasons(check, "near_limit_unverified", positions=["middle", "end"], context_limit=1000,
                   observed_max_input_tokens=900, sentence="Near-limit recall was not verified at position(s): "
                   "long/0 chars/middle, short/0 chars/end, short/0 chars/middle.")


@pytest.mark.parametrize("check_id", ["correctness", "json"])
def test_wrong_answers_below_the_correctness_limit(check_id):
    records = [record(1, check_id, scenario=check_id, score=False), record(2, check_id, scenario=check_id, score=True)]
    assert_reasons(ladder(check_id, records), "correctness_below_limit", sentence="1 of 2 answers correct",
                   correct=1, scored=2, min_correctness=1.0)


def test_repeat_labels_are_the_request_pack_names():
    from giraffe.pack_results import repeat_pass_label
    assert rc.REPEAT_LABELS == {repeat_pass_label(concurrency) for concurrency in (None, 1, 2)}


@pytest.mark.parametrize("check_id", ["correctness", "json"])
def test_unscored_or_cancelled_answers(check_id):
    unscored = [record(1, check_id, scenario=check_id, score=None), record(2, check_id, scenario=check_id, score=True)]
    assert_reasons(ladder(check_id, unscored), "missing_judgments",
                   sentence="Some fixtures have no complete, locally scored answer.", scored=1, attempted=2, completed=2)
    cancelled = [record(1, check_id, scenario=check_id, status="cancelled", valid=False),
                 record(2, check_id, scenario=check_id, score=True)]
    check = ladder(check_id, cancelled)
    assert check.metrics["reason_code"] == "cancelled"
    assert_reasons(check, "cancelled", sentence="Some fixtures have no complete, locally scored answer.", cancelled=1)


# --- Request-pack overrides (correctness) -------------------------------------------------------

def _pack(monkeypatch, client=None, wrong_scenario=None, **settings):
    from tests.test_runner import _pack_config, check
    from tests.virtual_clock import run_virtual
    if wrong_scenario:
        execute = client.execute

        async def wrong(self, spec, **kwargs):
            result = await execute(self, spec, **kwargs)
            if spec.scenario == wrong_scenario:
                result.output = "wrong"
            return result
        monkeypatch.setattr(client, "execute", wrong)
    return check(run_virtual(monkeypatch, runner.run_suite(_pack_config(**settings))), "correctness")


def test_pack_serial_coverage_incomplete(monkeypatch, client):
    check = _pack(monkeypatch, client, checks=["correctness"], concurrency=1, max_requests=1)
    assert_reasons(check, "pack_coverage_incomplete", phase="serial",
                   sentence="One request at a time: request-pack coverage is incomplete or includes unscored cases.")


def test_pack_repeat_coverage_incomplete(monkeypatch, client):
    check = _pack(monkeypatch, client, checks=["correctness"], concurrency=1, max_requests=3)
    assert_reasons(check, "pack_coverage_incomplete", phase="repeat",
                   sentence="some cases lack complete scored evidence.")


def test_pack_repeat_answers_failed(monkeypatch, client):
    check = _pack(monkeypatch, client, "pack_loaded", checks=["correctness"], concurrency=1)
    assert_reasons(check, "correctness_below_limit", phase="pack_repeat",
                   sentence="answers failed the per-case correctness limit.")


HTTP_500 = dict(status="failed", valid=False, http_status=500, error_code="http_error_status", error="HTTP 500")
WRONG = dict(output="wrong")


def _pack_replies(monkeypatch, client, rules, **settings):
    """Every target's correctness check of a request-pack run, replies changed per (target, scenario, fixture)."""
    from tests.test_runner import _pack_config
    from tests.virtual_clock import run_virtual
    execute = client.execute

    async def changed(self, spec, **kwargs):
        result = await execute(self, spec, **kwargs)
        for (target, scenario, fixture), fields in rules.items():
            if self.target.name == target and spec.scenario == scenario and fixture in spec.fixture_id:
                for name, value in fields.items():
                    setattr(result, name, value)
        return result
    monkeypatch.setattr(client, "execute", changed)
    report = run_virtual(monkeypatch, runner.run_suite(_pack_config(**({"checks": ["correctness"], "concurrency": 1}
                                                                        | settings))))
    return {c.target: c for c in report.checks if c.id == "correctness"}


def test_pack_serial_request_error_alone_is_a_request_failure(monkeypatch, client):
    """A serial HTTP 500 fails the case although every scored answer is right: the request failure is the cause."""
    check = _pack_replies(monkeypatch, client, {("service", "pack_control", "alpha"): HTTP_500})["service"]
    assert check.status == "fail"
    assert_reasons(check, "requests_failed", phase="pack_serial", sentence="One request at a time: request-pack answers failed.")
    assert [r.code for r in check.reasons] == ["requests_failed"]


def test_pack_serial_scored_miss_alone_is_a_correctness_failure(monkeypatch, client):
    check = _pack_replies(monkeypatch, client, {("service", "pack_control", "beta"): WRONG})["service"]
    assert_reasons(check, "correctness_below_limit", phase="pack_serial", sentence="One request at a time: request-pack answers failed.")
    assert check.reasons == [rc.reason("correctness_below_limit", phase="pack_serial")]


def test_pack_serial_request_error_and_scored_miss_name_both_request_failure_first(monkeypatch, client):
    check = _pack_replies(monkeypatch, client, {("service", "pack_control", "alpha"): HTTP_500,
                                                ("service", "pack_control", "beta"): WRONG})["service"]
    assert_reasons(check, "requests_failed", phase="pack_serial", sentence="One request at a time: request-pack answers failed.")
    assert check.reasons == [rc.reason("requests_failed", phase="pack_serial"),
                             rc.reason("correctness_below_limit", phase="pack_serial")]


def test_pack_repeat_request_error_alone_leaves_the_repeat_pass_unscored(monkeypatch, client):
    """Sibling: a loaded request error never fails the repeat pass, so no request-failure reason is needed there."""
    check = _pack_replies(monkeypatch, client, {("service", "pack_loaded", "alpha"): HTTP_500})["service"]
    assert check.metrics["request_pack"]["loaded_status"] == "inconclusive"
    assert_reasons(check, "missing_judgments", sentence="Some fixtures have no complete, locally scored answer.")


def test_pack_serial_request_error_on_another_target_leaves_this_targets_miss_alone(monkeypatch, client):
    from giraffe.models import Target
    targets = [Target(name=name, model="local", url=f"http://localhost:{port}")
               for name, port in (("service", 1234), ("other", 1235))]
    checks = _pack_replies(monkeypatch, client, {("service", "pack_control", "beta"): WRONG,
                                                 ("other", "pack_control", "alpha"): HTTP_500}, targets=targets)
    assert checks["service"].reasons == [rc.reason("correctness_below_limit", phase="pack_serial")]
    assert checks["other"].reasons == [rc.reason("requests_failed", phase="pack_serial")]


# --- cancellation -------------------------------------------------------------------------------

def suite(monkeypatch, client, check_id, change=None, **settings):
    """``check_id`` from a full virtual-clock run against the fake client, each reply passed through ``change``."""
    from tests.test_runner import check
    from tests.virtual_clock import run_virtual
    execute = getattr(client, "unchanged_execute", None) or client.execute
    monkeypatch.setattr(client, "unchanged_execute", execute, raising=False)

    async def changed(self, spec, **kwargs):
        result = await execute(self, spec, **kwargs)
        if change:
            change(spec, result)
        return result
    monkeypatch.setattr(client, "execute", changed)
    return check(run_virtual(monkeypatch, runner.run_suite(config(checks=[check_id], **settings))), check_id)


def reply(match, **fields):
    """A ``change`` setting ``fields`` on replies whose scenario or fixture id is ``match``."""
    def change(spec, result):
        if match in {spec.scenario, spec.fixture_id}:
            for name, value in fields.items():
                setattr(result, name, value)
    return change


def unscored(monkeypatch, scenario):
    score = runner.score_response
    monkeypatch.setattr(runner, "score_response", lambda spec, result: (
        result.model_copy(update={"score": None}) if spec.scenario == scenario else score(spec, result)))


FAILED = dict(status="failed", valid=False)
SPENT = dict(valid=False, output="", finish_reason="length", error_code="reasoning_budget_exhausted",
             reasoning="reasoning only")


@pytest.mark.parametrize("change,code,params,sentence", [
    (reply("limits.output_cap.v1", output_tokens=9), "output_cap_exceeded", {},
     "Cancellation failed: the server exceeded the requested output cap."),
    (reply("limits.stop.v1", output="blue [END] green"), "stop_ignored", {},
     "Cancellation failed: the server did not stop at the configured stop sequence."),
    (reply("limits.output_cap.v1", **FAILED), "requests_failed", {"phase": "output_limit"},
     "Cancellation failed: output-limit requests failed."),
    (reply("cancellation_probe", **FAILED), "followup_failed", {},
     "Cancellation failed: follow-up requests failed after client cancellation."),
    (reply("client_cancel", status="completed", valid=True), "client_disconnect_not_exercised",
     {"unexercised": ["client_disconnect"]}, "Client disconnect or follow-up inference could not be exercised."),
    (reply("cancellation_probe", **SPENT), "reasoning_budget_exhausted", {"fixture": "followup"},
     "Reasoning exhausted the follow-up output budget before an answer; follow-up inference is unverified."),
    (reply("limits.stop.v1", **SPENT), "reasoning_budget_exhausted", {"fixture": "stop"},
     "Reasoning exhausted the stop fixture's output budget before an answer; stop enforcement is unverified."),
    (reply("limits.stop.v1", finish_reason="length"), "stop_unverified", {},
     "Server stop enforcement lacks a matching full-output control or stop finish reason."),
    (reply("cancellation_probe", first_output_ms=5000.), "followup_delayed",
     {"baseline_ms": 2., "followup_ms": 5000., "threshold_ms": 1002.},
     "follow-up delayed after cancellation; server may still be generating cancelled requests."),
    (reply("cancellation_baseline", first_output_ms=None), "no_baseline_compare", {},
     "Follow-up first output could not be compared with a pre-cancellation baseline."),
])
def test_cancellation_mechanism_reasons(monkeypatch, client, change, code, params, sentence):
    assert_reasons(suite(monkeypatch, client, "cancellation", change), code, sentence=sentence, **params)


@pytest.mark.parametrize("check_id", ["cancellation", "recovery"])
def test_clean_stress_check_passes_without_reasons(monkeypatch, client, check_id):
    if check_id == "cancellation":
        stop_verified(monkeypatch)
    check = suite(monkeypatch, client, check_id)
    assert check.status == "pass"
    assert check.reasons == []


def test_cancellation_reports_both_output_cap_and_ignored_stop(monkeypatch, client):
    def change(spec, result):
        reply("limits.output_cap.v1", output_tokens=9)(spec, result)
        reply("limits.stop.v1", output="blue [END] green")(spec, result)
    check = suite(monkeypatch, client, "cancellation", change)
    assert check.status == "fail"
    assert_reasons(check, "output_cap_exceeded",
                   sentence="Cancellation failed: the server exceeded the requested output cap; "
                            "the server did not stop at the configured stop sequence.")
    assert check.reasons == [rc.reason("output_cap_exceeded"), rc.reason("stop_ignored")]


def _without_cancellation_records(monkeypatch, excluded):
    checks = runner._checks

    def without(run, target, *args, **kwargs):
        run.records[:] = [r for r in run.records if not excluded(r)]
        return checks(run, target, *args, **kwargs)
    monkeypatch.setattr(runner, "_checks", without)


@pytest.mark.parametrize("disconnect,followup,unexercised", [
    (True, False, ["client_disconnect"]),
    (False, True, ["followup"]),
    (True, True, ["client_disconnect", "followup"]),
])
def test_unexercised_cancellation_names_each_condition_that_held(monkeypatch, client, disconnect, followup,
                                                                 unexercised):
    if followup:
        _without_cancellation_records(monkeypatch, lambda record: record.scenario == "cancellation_probe")
    change = reply("client_cancel", status="completed", valid=True) if disconnect else None
    check = suite(monkeypatch, client, "cancellation", change)
    assert check.status == "inconclusive"
    assert_reasons(check, "client_disconnect_not_exercised", unexercised=unexercised,
                   sentence="Client disconnect or follow-up inference could not be exercised.")
    assert check.reasons[0].params == {"unexercised": unexercised}
    if followup:
        answer = check.metrics["cancellation_results"]["answer"]
        assert answer["status"] == "inconclusive"
        assert (answer["replies_attempted"], answer["copy_scored"]) == (0, 0)
        assert answer["label"] == "No follow-up sent"


def test_cancellation_usage_missing_counts_the_requests(monkeypatch, client):
    check = suite(monkeypatch, client, "cancellation",
                  reply("limits.output_cap.v1", completion_tokens=None, output_tokens=None))
    assert [row["usage"] for row in check.metrics["output_cap_token_evidence"]] == [None]
    assert_reasons(check, "usage_missing", count=1,
                   sentence="Output token usage or a usable token bound is missing; output cap compliance is unverified.")
    assert check.reasons[0].params == {"count": 1}


def test_cancellation_cap_that_never_ran_is_unverified(monkeypatch, client):
    _without_cancellation_records(monkeypatch, lambda record: record.fixture_id == "limits.output_cap.v1")
    check = suite(monkeypatch, client, "cancellation")
    assert check.status == "inconclusive"
    assert check.metrics["cancellation_results"]["output_limits"]["output_cap"] == "inconclusive"
    assert_reasons(check, "cap_not_run", sentence="No output-cap request ran, so output cap compliance is unverified.")


def test_cancellation_without_streaming(monkeypatch, client):
    assert_reasons(suite(monkeypatch, client, "cancellation", stream=False), "no_stream",
                   sentence="client cancellation requires streaming")


@pytest.mark.parametrize("scenario,scored,attempted,copy_scored", [
    ("cancellation_probe", 0, 2, 0),
    ("cancellation_baseline", 2, 3, 2),
])
def test_cancellation_unscored_answers(monkeypatch, client, scenario, scored, attempted, copy_scored):
    stop_verified(monkeypatch)
    unscored(monkeypatch, scenario)
    check = suite(monkeypatch, client, "cancellation")
    assert check.status == "inconclusive"
    answer = check.metrics["cancellation_results"]["answer"]
    assert answer["status"] == "inconclusive"
    assert (answer["copy_scored"], answer["copy_attempted"]) == (copy_scored, 2)
    assert_reasons(check, "missing_judgments", scored=scored, attempted=attempted,
                   sentence="Some completed answer fixtures could not be scored.")


@pytest.mark.parametrize("target,options,section_reason,params,sentence", [
    ({"metrics_profile": "mlx-lm"}, {}, "runtime_unsupported",
     {"backend_cause": "runtime_unsupported", "runtime": "mlx-lm"},
     "server stop cannot be confirmed for mlx-lm"),
    ({}, {}, "runtime_undeclared", {"backend_cause": "runtime_unconfirmed"},
     "the serving engine is not declared"),
    ({"metrics_profile": "sglang", "url": "http://remote:1234"}, {}, "remote_target",
     {"backend_cause": "target_not_same_host", "runtime": "sglang"},
     "the target is not on this machine"),
    ({"metrics_profile": "sglang"}, {}, "no_trace_configured", {"backend_cause": "trace_not_configured"},
     "no SGLang trace_file is configured"),
    ({"metrics_profile": "sglang"}, {"trace_file": "/missing/traces"}, "trace_unavailable",
     {"backend_cause": "trace_unreadable"}, "the configured server trace or log could not be read"),
])
def test_backend_cancellation_unverified_causes(monkeypatch, client, target, options, section_reason, params, sentence):
    service = Target(**{"name": "service", "model": "local", "url": "http://localhost:1234"} | target)
    check = suite(monkeypatch, client, "cancellation", targets=[service], test_options={"cancellation": options})
    assert check.status == "inconclusive"
    server = check.metrics["cancellation_results"]["server_stopped"]
    assert (server["status"], server["reason"], server["attempted"]) == ("inconclusive", section_reason, 0)
    assert_reasons(check, "backend_unverified", sentence=sentence, **params)


@pytest.mark.parametrize("runtime,status,section_reason,code,params,sentence", [
    ("sglang", "fail", "kept_running", "server_stop_failed", {},
     "the server kept generating a cancelled request"),
    ("sglang", "inconclusive", "natural_completion_race", "backend_unverified",
     {"backend_cause": "termination_unconfirmed"}, "the server finished the reply naturally after Giraffe cancelled"),
    ("ollama", "inconclusive", "capacity_only", "backend_unverified", {"backend_cause": "capacity_release_only"},
     "ollama slot reuse is capacity-release evidence"),
])
def test_server_stop_reasons(monkeypatch, client, runtime, status, section_reason, code, params, sentence):
    import giraffe.backend_cancellation

    async def recorded(run, target, client, fixtures):
        evidence = stopped_evidence()
        evidence["runtime"] = runtime
        probe = evidence["probes"][0]
        summary = giraffe.backend_cancellation.SUMMARIES.get(section_reason, "Server kept generating.")
        probe["status"] = evidence["status"] = "pass" if runtime == "ollama" else status
        probe["server_stop"] = {"status": status, "reason": section_reason, "summary": summary}
        run.observations[target.name]["backend_cancellation"] = evidence

    monkeypatch.setattr(giraffe.backend_cancellation, "exercise", recorded)
    check = suite(monkeypatch, client, "cancellation")
    assert check.status == status
    assert check.metrics["cancellation_results"]["server_stopped"]["reason"] == section_reason
    assert_reasons(check, code, sentence=sentence, **params)


def test_backend_verification_interrupted_before_any_branch(monkeypatch, client):
    """The task cancelled while exercise() awaits: the initial evidence keeps its interrupted label."""
    import asyncio
    import giraffe.backend_cancellation
    exercise = giraffe.backend_cancellation.exercise

    def cancelled(url):
        raise asyncio.CancelledError

    async def interrupted(run, target, client, fixtures):
        with monkeypatch.context() as patch:
            patch.setattr(giraffe.backend_cancellation, "urlsplit", cancelled)
            with pytest.raises(asyncio.CancelledError):
                await exercise(run, target, client, fixtures)

    monkeypatch.setattr(giraffe.backend_cancellation, "exercise", interrupted)
    service = Target(name="service", model="local", url="http://localhost:1234", metrics_profile="sglang")
    check = suite(monkeypatch, client, "cancellation", targets=[service],
                  test_options={"cancellation": {"trace_file": "/tmp/x"}})
    assert check.metrics["cancellation_results"]["server_stopped"]["reason"] == "not_run"
    assert_reasons(check, "backend_unverified", backend_cause="verification_interrupted",
                   sentence="server stop verification did not run before the run stopped")


def test_backend_followup_failure_leaves_native_stop_verified(monkeypatch, client):
    import giraffe.backend_cancellation

    async def recorded(run, target, client, fixtures):
        evidence = stopped_evidence()
        evidence["probes"][0].update(followup_valid=False, failure="followup")
        run.observations[target.name]["backend_cancellation"] = evidence

    monkeypatch.setattr(giraffe.backend_cancellation, "exercise", recorded)
    check = suite(monkeypatch, client, "cancellation")
    assert check.status == "fail"
    assert check.metrics["cancellation_results"]["server_stopped"]["status"] == "pass"
    assert_reasons(check, "followup_failed", sentence="the server-stop probe's follow-up request failed.")


# --- recovery -----------------------------------------------------------------------------------

def test_recovery_fact_reasons(monkeypatch, client):
    assert_reasons(suite(monkeypatch, client, "recovery", reply("recovery_baseline", **FAILED)), "requests_failed",
                   phase="baseline",
                   sentence="Recovery after load failed: light-load baseline requests failed before sustained traffic.")
    assert_reasons(suite(monkeypatch, client, "recovery", reply("recovery", **FAILED)), "requests_failed",
                   phase="recovery", sentence="Recovery after load failed: recovery requests after sustained traffic failed.")
    check = suite(monkeypatch, client, "recovery", limits=Limits(latency_ms=.001, min_samples=2))
    assert_reasons(check, "timing_limit_exceeded", phase="recovery",
                   sentence="Recovery after load failed: recovery requests after sustained traffic exceeded a timing limit.")


def test_recovery_sustained_errors(monkeypatch, client):
    check = suite(monkeypatch, client, "recovery", reply("sustained", **FAILED))
    assert_reasons(check, "error_rate_exceeded", phase="sustained",
                   sentence="sustained traffic had more request errors than allowed")


def test_recovery_reports_both_baseline_and_sustained_errors(monkeypatch, client):
    def change(spec, result):
        reply("recovery_baseline", **FAILED)(spec, result)
        reply("sustained", **FAILED)(spec, result)
    check = suite(monkeypatch, client, "recovery", change)
    assert check.status == "fail"
    assert_reasons(check, "requests_failed", phase="baseline",
                   sentence="Recovery after load failed: light-load baseline requests failed before sustained traffic; "
                            "sustained traffic had more request errors than allowed.")
    assert check.reasons == [rc.reason("requests_failed", phase="baseline"),
                             rc.reason("error_rate_exceeded", phase="sustained")]


def test_recovery_unverified_reasons(monkeypatch, client):
    check = suite(monkeypatch, client, "recovery", reply("sustained", **SPENT))
    assert_reasons(check, "reasoning_budget_exhausted", count=8, phase="sustained",
                   sentence="Reasoning exhausted the output budget before an answer; recovery is unverified.")
    check = suite(monkeypatch, client, "recovery", reply("sustained", status="cancelled", valid=False))
    assert_reasons(check, "cancelled", cancelled=8, phase="sustained",
                   sentence="Sustained or recovery requests were cancelled by the run deadline or a stop")
    check = suite(monkeypatch, client, "recovery", reply("recovery", first_output_ms=None),
                  limits=Limits(first_output_ms=1000, min_samples=2))
    assert_reasons(check, "missing_timing", missing_metrics=["first_output_ms"], phase="recovery",
                   sentence="Configured recovery limits cannot be checked with available timing or token measurements.")
    check = suite(monkeypatch, client, "recovery", reply("recovery", first_output_ms=None),
                  limits=Limits(recovery_max_ratio=2, min_samples=2))
    assert_reasons(check, "recovery_ratio_evidence_missing",
                   sentence="Recovery ratio requires matching latency and first-output baseline evidence.")
    check = suite(monkeypatch, client, "recovery", limits=Limits(min_samples=50))
    assert_reasons(check, "sustained_not_fully_observed", sustained_completed=8, min_samples=50,
                   recovery_completed=2, baseline_completed=2,
                   sentence="Sustained duration or light-load recovery was not fully observed.")


def test_recovery_unscored_answers(monkeypatch, client):
    unscored(monkeypatch, "sustained")
    assert_reasons(suite(monkeypatch, client, "recovery"), "missing_judgments", scored=4, unscored=8,
                   sentence="Some baseline, sustained or recovery answers lack a local correctness score.")


def test_recovery_client_delay(monkeypatch, client):
    monkeypatch.setattr(runner, "run_quality", lambda *args: {"status": "client_delayed", "affected_metrics": {}})
    check = suite(monkeypatch, client, "recovery", limits=Limits(latency_ms=1000, min_samples=2))
    assert_reasons(check, "client_delayed",
                   sentence="Client scheduling delay prevents attributing sustained and recovery timing to the endpoint.")
    assert "phase" not in check.reasons[0].params


# --- Wrong answers after cancellation or under load (enum-verdict decision 3) -------------------

def wrong(match):
    return reply(match, output="Wrong answer")


def test_wrong_answers_name_their_cause(monkeypatch, client):
    check = suite(monkeypatch, client, "recovery", wrong("sustained.copy.v3"))
    assert_reasons(check, "correctness_below_limit", answer_kind="model",
                   sentence="Recovery worked; the model answered sustained.copy.v3 wrong")
    assert "phase" not in check.reasons[0].params  # wrong before, during and after sustained traffic
    check = suite(monkeypatch, client, "recovery", wrong("sustained"))
    assert_reasons(check, "correctness_below_limit", answer_kind="uncontrolled", phase="sustained",
                   sentence="so the cause (model or sustained traffic) is unknown")


def test_copy_miss_without_a_matching_control_stays_visible(monkeypatch, client):
    def change(spec, result):
        if spec.fixture_id == "short.copy.v2":
            wrong("cancellation_probe")(spec, result)

    stop_verified(monkeypatch)
    check = suite(monkeypatch, client, "cancellation", change)
    assert check.status == "pass" and check.reasons == []
    sections = check.metrics["cancellation_results"]
    assert sections["followup"]["status"] == "pass"
    answer = sections["answer"]
    assert answer["status"] == "pass" and answer["copy_cause"] == "uncontrolled"
    assert answer["label"] == "Reply received, copy score failed"
    assert (answer["copy_correct"], answer["copy_scored"]) == (1, 2)
    assert "short.copy.v2 wrong in 1 of 1" in answer["summary"]


@pytest.mark.parametrize("scenarios,phase", [
    (("cancellation_probe",), "after_cancellation"),
    (("cancellation_baseline",), "baseline"),
    (("cancellation_baseline", "cancellation_probe"), None),
])
def test_failed_mechanism_leads_wrong_answers(monkeypatch, client, scenarios, phase):
    def change(spec, result):
        wrong_in(*scenarios)(spec, result)
        reply("limits.output_cap.v1", **FAILED)(spec, result)
    check = suite(monkeypatch, client, "cancellation", change)
    assert check.status == "fail"
    assert_reasons(check, "requests_failed", phase="output_limit",
                   sentence="Cancellation failed: output-limit requests failed; answers were also wrong")
    params = {"phase": phase} if phase else {}
    assert check.reasons[1:] == [rc.reason("correctness_below_limit", answer_kind="mechanism", **params)]


def test_unverified_mechanism_follows_wrong_answers(monkeypatch, client):
    def change(spec, result):
        wrong_after_matching_baseline(spec, result)
        reply("cancellation_baseline", first_output_ms=None)(spec, result)
    check = suite(monkeypatch, client, "cancellation", change)
    assert_reasons(check, "correctness_below_limit", answer_kind="mechanism", phase="after_cancellation",
                   sentence="Cancellation inconclusive: follow-up first output could not be compared")
    assert check.reasons[1:] == [rc.reason("no_baseline_compare")]


def test_wrong_answer_fails_without_server_stop_evidence(monkeypatch, client):
    check = suite(monkeypatch, client, "cancellation", wrong_after_matching_baseline)
    assert check.status == "fail"
    sections = check.metrics["cancellation_results"]
    assert (sections["server_stopped"]["status"], sections["server_stopped"]["reason"]) == (
        "inconclusive", "runtime_undeclared",
    )
    assert sections["answer"]["status"] == "fail"
    assert_reasons(check, "correctness_below_limit", answer_kind="condition", phase="after_cancellation",
                   sentence="Cancellation not fully verified (server stop inconclusive)")
    assert check.reasons == [
        rc.reason("correctness_below_limit", answer_kind="condition", phase="after_cancellation"),
        rc.reason("backend_unverified", backend_cause="runtime_unconfirmed"),
    ]


def test_wrong_answers_after_a_passed_mechanism_name_other_faults_first(monkeypatch, client):
    seen = []

    def change(spec, result):
        if spec.scenario == "sustained":
            seen.append(spec)
            if len(seen) == 1:
                result.status, result.valid = "failed", False
            else:
                result.output = "Wrong answer"
    check = suite(monkeypatch, client, "recovery", change, limits=Limits(max_error_rate=.5, min_samples=2))
    assert_reasons(check, "requests_failed", phase="sustained",
                   sentence="Request or protocol failures were observed; answers were also wrong")
    assert check.reasons[1] == rc.reason("correctness_below_limit", answer_kind="mechanism", phase="sustained")
    client.bad_sustained = True
    check = suite(monkeypatch, client, "recovery", wrong("sustained.copy.v3"), limits=Limits(latency_ms=100, min_samples=2))
    assert_reasons(check, "timing_limit_exceeded", phase="sustained",
                   sentence="Configured timing limits were exceeded; answers were also wrong")


# --- Answer-overlay windows: a phase only when every record behind the reason is in one window ---

def wrong_in(*scenarios):
    def change(spec, result):
        if spec.scenario in scenarios:
            result.output = "Wrong answer"
    return change


@pytest.mark.parametrize("check_id,scenarios,phase,sentence", [
    ("recovery", ("recovery_baseline",), "baseline",
     "Recovery worked; sustained.copy.v3 wrong 2 of 2 only before any sustained traffic, right with it (2 of 2)."),
    ("recovery", ("sustained",), "sustained",
     "Recovery worked; traffic.long_input.v1 wrong in 4 of 4; traffic.long_output.v1 wrong in 4 of 4 during sustained"),
    ("recovery", ("recovery",), "recovery",
     "Recovery worked; answers went wrong only with sustained traffic: sustained.copy.v3 wrong in 2 of 2"),
    ("recovery", ("recovery_baseline", "recovery"), None,
     "Recovery worked; the model answered sustained.copy.v3 wrong in 2 of 2, and also before any sustained traffic"),
])
def test_answer_phase_is_the_window_of_the_wrong_answers(monkeypatch, client, check_id, scenarios, phase, sentence):
    check = suite(monkeypatch, client, check_id, wrong_in(*scenarios))
    if phase is None:
        assert_reasons(check, "correctness_below_limit", sentence=sentence)
        assert "phase" not in check.reasons[0].params
    else:
        assert_reasons(check, "correctness_below_limit", phase=phase, sentence=sentence)


def wrong_after_matching_baseline(spec, result):
    if spec.fixture_id == "short.code.v2":
        wrong("cancellation_probe")(spec, result)


def test_cancellation_mismatch_with_its_control_has_the_followup_phase(monkeypatch, client):
    stop_verified(monkeypatch)
    check = suite(monkeypatch, client, "cancellation", wrong_after_matching_baseline)
    assert check.status == "fail"
    assert_reasons(check, "correctness_below_limit", answer_kind="condition", phase="after_cancellation",
                   sentence="Cancellation worked; answers went wrong only with cancellation: "
                            "short.code.v2 wrong in 1 of 1")


def test_cancellation_retains_uncontrolled_miss_when_a_controlled_miss_fails(monkeypatch, client):
    stop_verified(monkeypatch)
    check = suite(monkeypatch, client, "cancellation", wrong("cancellation_probe"))
    assert check.status == "fail"
    answer = check.metrics["cancellation_results"]["answer"]
    assert answer["status"] == "fail" and answer["copy_cause"] == "mixed"
    assert (answer["copy_correct"], answer["copy_scored"]) == (0, 2)
    assert "short.code.v2 wrong in 1 of 1, but right before it (1 of 1)" in answer["summary"]
    assert "short.copy.v2 wrong in 1 of 1" in answer["summary"]
    assert_reasons(check, "correctness_below_limit", answer_kind="mixed", phase="after_cancellation",
                   sentence="Cancellation worked; answers went wrong with cancellation")


@pytest.mark.parametrize("scenarios,cause,sentence", [
    (("cancellation_baseline",), None,
     "short.code.v2 wrong 1 of 1 only before any cancellation, right with it (1 of 1)"),
    (("cancellation_baseline", "cancellation_probe"), "model",
     "the model answered short.code.v2 wrong in 1 of 1, and also before any cancellation (1 of 1)"),
])
def test_cancellation_misses_already_seen_at_baseline_remain_visible(monkeypatch, client, scenarios, cause, sentence):
    def change(spec, result):
        if spec.fixture_id == "short.code.v2":
            wrong_in(*scenarios)(spec, result)
    stop_verified(monkeypatch)
    check = suite(monkeypatch, client, "cancellation", change)
    assert check.status == "pass" and check.reasons == []
    sections = check.metrics["cancellation_results"]
    assert sections["followup"]["status"] == "pass"
    answer = sections["answer"]
    assert answer["status"] == "pass" and answer["copy_cause"] == cause
    assert sentence in answer["summary"]


def test_matching_warm_up_control_keeps_the_copy_miss_visible_without_a_verdict_reason(monkeypatch, client):
    from tests.test_runner import check as check_of
    from tests.virtual_clock import run_virtual
    execute = client.execute

    async def changed(self, spec, **kwargs):
        result = await execute(self, spec, **kwargs)
        if spec.fixture_id == "short.copy.v2":
            wrong_in("warm", "cancellation_probe")(spec, result)
        return result
    monkeypatch.setattr(client, "execute", changed)
    stop_verified(monkeypatch)
    report = run_virtual(monkeypatch, runner.run_suite(config(checks=["serving", "cancellation"])))
    check = check_of(report, "cancellation")
    assert check.status == "pass" and check.reasons == []
    sections = check.metrics["cancellation_results"]
    assert sections["followup"]["status"] == "pass"
    answer = sections["answer"]
    assert answer["status"] == "pass" and answer["copy_cause"] == "model"
    assert answer["label"] == "Reply received, copy score failed"
    assert "short.copy.v2 wrong in 1 of 1, and also before any cancellation (1 of 1)" in answer["summary"]
    probes = {r.id for r in report.requests if r.scenario == "cancellation_probe"}
    warm_control, = [r.id for r in report.requests if r.scenario == "warm" and r.fixture_id == "short.copy.v2"]
    assert set(answer["evidence_ids"]) == probes
    assert warm_control in check.evidence_ids


def slow_in(*scenarios):
    def change(spec, result):
        if spec.fixture_id == "sustained.copy.v3":
            result.output = "I cannot copy that sentence."
        if spec.scenario in scenarios:
            result.elapsed_ms = 5000.0
    return change


@pytest.mark.parametrize("scenarios,phase", [
    (("sustained",), "sustained"), (("recovery_baseline",), "baseline"), (("recovery_baseline", "sustained"), None)])
def test_answer_problem_timing_phase_is_the_window_of_the_slow_requests(monkeypatch, client, scenarios, phase):
    check = suite(monkeypatch, client, "recovery", slow_in(*scenarios), limits=Limits(latency_ms=1000, min_samples=2))
    assert check.metrics["answer_verdict"]["problems"] == ["timing_exceeded"]
    if phase is None:
        assert_reasons(check, "timing_limit_exceeded",
                       sentence="Configured timing limits were exceeded; answers were also wrong")
        assert "phase" not in check.reasons[0].params
    else:
        assert_reasons(check, "timing_limit_exceeded", phase=phase,
                       sentence="Configured timing limits were exceeded; answers were also wrong")


def test_recovery_probe_timing_fact_stays_in_the_recovery_window(monkeypatch, client):
    """RECOVERY_FACT_REASONS["probe_timing"] is fed by the recovery probes only."""
    check = suite(monkeypatch, client, "recovery", reply("recovery", elapsed_ms=5000.0),
                  limits=Limits(latency_ms=1000, min_samples=2))
    assert_reasons(check, "timing_limit_exceeded", phase="recovery",
                   sentence="Recovery after load failed: recovery requests after sustained traffic exceeded a timing limit.")


def test_answer_problem_request_errors_phase_is_the_window_of_the_errors(monkeypatch, client):
    seen = []

    def change(spec, result):
        if spec.scenario == "sustained":
            seen.append(spec)
            if len(seen) == 1:
                result.status, result.valid = "failed", False
            else:
                result.output = "Wrong answer"
    check = suite(monkeypatch, client, "recovery", change, limits=Limits(max_error_rate=.5, min_samples=2))
    assert_reasons(check, "requests_failed", phase="sustained",
                   sentence="Request or protocol failures were observed; answers were also wrong")


def test_answer_problem_request_errors_in_two_windows_name_no_window():
    """Errors in the sustained window and among extra recovery probes, with a passing mechanism (constructed records:
    a real run sends exactly ``samples`` probes, so an errored probe always leaves the mechanism incomplete)."""
    records = ([record(i, "recovery", "recovery_baseline", score=True) for i in range(2)]
               + [failed(10, "recovery", scenario="sustained")]
               + [record(11 + i, "recovery", "sustained", score=False) for i in range(7)]
               + [failed(30, "recovery", scenario="recovery")]
               + [record(31 + i, "recovery", "recovery", score=True) for i in range(2)])

    def observed(run):
        run.observations["service"]["sustained_complete"] = True
    check = ladder("recovery", records, run_setup=observed, limits=Limits(max_error_rate=.5, min_samples=2))
    assert_reasons(check, "requests_failed", sentence="Request or protocol failures were observed; answers were also wrong")
    assert "phase" not in check.reasons[0].params
    assert check.reasons[1] == rc.reason("correctness_below_limit", answer_kind="mechanism", phase="sustained")


@pytest.mark.parametrize("fields,code,count,sentence", [
    (SPENT, "reasoning_budget_exhausted", "count",
     "Reasoning exhausted the output budget before an answer; recovery is unverified."),
    (dict(status="cancelled", valid=False), "cancelled", "cancelled",
     "Sustained or recovery requests were cancelled by the run deadline or a stop"),
])
@pytest.mark.parametrize("scenarios,phase", [
    (("sustained",), "sustained"), (("recovery",), "recovery"), (("sustained", "recovery"), None)])
def test_recovery_unverified_phase_is_the_window_of_the_counted_requests(monkeypatch, client, fields, code, count,
                                                                         sentence, scenarios, phase):
    def change(spec, result):
        if spec.scenario in scenarios:
            for name, value in fields.items():
                setattr(result, name, value)
    check = suite(monkeypatch, client, "recovery", change)
    expected = {count: 8 * ("sustained" in scenarios) + 2 * ("recovery" in scenarios)}
    if phase is None:
        assert_reasons(check, code, sentence=sentence, **expected)
        assert "phase" not in check.reasons[0].params
    else:
        assert_reasons(check, code, phase=phase, sentence=sentence, **expected)


def test_answer_windows_cover_every_answered_scenario_and_each_fed_row_allows_them(monkeypatch, client):
    """Every scenario among the records the window helper reads (the recovery check's records, the cancellation
    check's answered records) is in rc.ANSWER_WINDOWS, and each helper-fed row's phase vocabulary holds the helper's
    range for the checks that feed it."""
    from giraffe.fixtures import builtin_fixtures
    from giraffe.models import DEFAULT_CHECKS, RunConfig
    from tests.virtual_clock import run_virtual
    checks = list(dict.fromkeys([*DEFAULT_CHECKS, "cancellation", "recovery"]))
    report = run_virtual(monkeypatch, runner.run_suite(config(checks=checks, max_requests=None, max_duration_seconds=30)))
    answered = {check_id: {r.scenario for r in report.requests if check_id in r.check_ids} for check_id in
                ("cancellation", "recovery")}
    # backend_cancellation.exercise sends its two fixtures and, for Ollama, a control copied from the probe
    # fixture as "backend_cancel_control"; the fake client above runs no backend verification.
    target = Target(name="local", url="http://127.0.0.1:1/v1", model="tiny", metrics_profile="sglang")
    configured = RunConfig(targets=[target], checks=["cancellation"],
                           test_options={"cancellation": {"trace_file": "trace.jsonl"}})
    answered["cancellation"] |= {"backend_cancel_control",
                                 *(spec.scenario for spec in builtin_fixtures(configured)["backend_cancellation"])}
    # The cancellation evaluator excludes these probes from answer scoring.
    answered["cancellation"] -= {"client_cancel", "client_deadline", "backend_cancel"}
    assert answered["cancellation"] == {"cancellation_baseline", "cancellation_probe", "limits", "stop_control",
                                        "backend_cancel_control", "backend_cancel_followup"}
    assert answered["recovery"] == {"recovery_baseline", "sustained", "recovery"}
    assert set(rc.ANSWER_WINDOWS) == answered["cancellation"] | answered["recovery"]
    every = set(rc.ANSWER_WINDOWS.values())
    recovery = {rc.ANSWER_WINDOWS[scenario] for scenario in answered["recovery"]}
    for code, fed in (("correctness_below_limit", every), ("requests_failed", every),
                      ("timing_limit_exceeded", recovery), ("reasoning_budget_exhausted", recovery),
                      ("cancelled", recovery)):
        assert fed <= rc._allowed(rc.VERDICT_REASONS[code].values["phase"]), code


def test_window_phase_reports_a_scenario_without_a_window_and_an_empty_list(monkeypatch):
    from giraffe import states
    from giraffe.stress_evaluation import _window_phase
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", True)
    assert _window_phase([record(1, "recovery", "sustained"), record(2, "recovery", "sustained")]) == "sustained"
    assert _window_phase([record(1, "recovery", "sustained"), record(2, "recovery", "recovery")]) is None
    with pytest.raises(AssertionError, match="no answer window"):
        _window_phase([record(1, "cancellation", "warm")])
    with pytest.raises(AssertionError, match="no records"):
        _window_phase([])
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    assert _window_phase([record(1, "cancellation", "warm"), record(2, "cancellation", "limits")]) is None
    assert _window_phase([]) is None


# --- gpu ----------------------------------------------------------------------------------------

def gpu(snapshots, *, window=None, gpu_count=None, **settings):
    """The runner's GPU check over these DCGM scrapes (tests.test_gpu_reliability.snapshot)."""
    import asyncio
    from giraffe.models import RunConfig
    target = Target(name="test", model="model", url="http://localhost:1234",
                    deployment={"hardware": {"gpu_count": gpu_count}} if gpu_count else {})
    configured = RunConfig(targets=[target], checks=["gpu"], gpu_min_observation_seconds=0, **settings)
    run = runner._Run(configured, None, asyncio.Event())
    run.observations[target.name]["metrics"] = [runner._gpu_snapshot(snap) for snap in snapshots]
    if window is not None:
        run.observations[target.name]["gpu_observation_window"] = window
    return next(check for check in runner._checks(run, target) if check.id == "gpu")


def fresh(devices=None, elapsed=0, age=0):
    import time
    from tests.test_gpu_reliability import snapshot
    return snapshot(devices, timestamp=(time.time() - age) * 1000, elapsed=elapsed)


HEALTHY = [100, 0.3, 45, 0, 0]


def test_gpu_failures():
    check = gpu([fresh({"0": HEALTHY, "1": HEALTHY}), fresh({"0": HEALTHY, "1": HEALTHY}, 1), fresh({"0": HEALTHY}, 2)])
    assert_reasons(check, "gpu_device_disappeared", sentence="GPU device disappeared during the run")
    check = gpu([fresh(), fresh({"0": [100, 0.3, 45, 0, 79]}, 1)])
    assert_reasons(check, "gpu_device_errors", alerts=["device_errors"],
                   sentence="GPU telemetry reports a new XID, repeated adverse clock events or configured temperature violation")
    hot = {"0": [100, 0.3, 95, 0, 0]}
    check = gpu([fresh(hot), fresh(hot, 1), fresh({"0": [100, 0.3, 95, 0, 79]}, 2)],
                limits={"gpu_max_temperature_c": 90})
    assert_reasons(check, "gpu_device_errors", alerts=["device_errors", "temperature"],
                   sentence="GPU telemetry reports a new XID, repeated adverse clock events or configured temperature violation")


def test_gpu_unverified_coverage():
    from tests.test_gpu_reliability import combined_snapshot, snapshot
    xid = {"0": [100, 0.3, 45, 0, 31]}
    assert_reasons(gpu([fresh(xid, age=600), fresh(xid, 1)]), "gpu_xid_history_unknown",
                   sentence="Initial XID history is unknown; cannot distinguish a historical XID from a new error")
    snap, _ = combined_snapshot(engines=1, devices=1, limit=1)
    assert_reasons(gpu([snap]), "gpu_telemetry_truncated",
                   sentence="GPU telemetry was truncated; retained devices cannot establish complete coverage")
    assert_reasons(gpu([fresh()], gpu_count=2), "gpu_coverage_short", observed=1, declared=2,
                   sentence="GPU telemetry covers 1 devices, fewer than the declared 2")
    assert_reasons(gpu([fresh(age=600)]), "gpu_samples_stale",
                   sentence="GPU device samples are stale or missing in the first or last successful scrape")
    assert_reasons(gpu([snapshot(), snapshot(elapsed=1)]), "gpu_coverage_unverified",
                   sentence="GPU observations lack per-device coverage or freshness evidence")


def test_gpu_clock_event_verdicts():
    from tests.test_gpu_reliability import snapshot

    before = snapshot()
    after = snapshot({"0": [101, 0.3, 45, (2, "hw_slowdown"), 0]}, elapsed=1)
    check = gpu([before, after])
    assert check.status == "fail"
    assert_reasons(check, "gpu_device_errors", alerts=["throttling"],
                   sentence="GPU telemetry reports a new XID, repeated adverse clock events or configured temperature violation")
    assert check.reasons[0].params == {"alerts": ["throttling"]}

    before = snapshot({"0": [100, 0.3, 45, (2, "hw_slowdown"), 0]})
    check = gpu([before, after])
    assert check.status == "inconclusive"
    assert_reasons(check, "gpu_clock_history_unknown",
                   sentence="Adverse clock events predate observation or a gap in clock-event telemetry")
    assert check.reasons[0].params == {}


def test_gpu_missing_scrape_and_measurement_reasons():
    from giraffe.models import RunConfig
    from giraffe.telemetry import parse

    target = Target(name="test", model="model", url="http://localhost:1234")
    configured = RunConfig(targets=[target], checks=["gpu"])

    check = gpu([])
    assert check.status == "inconclusive"
    assert_reasons(check, "gpu_no_successful_scrape", sentence="No GPU telemetry scrape succeeded")
    assert check.reasons[0].params == {}

    scrape = parse("vllm:num_requests_running 1", target, configured)
    check = gpu([scrape])
    assert check.status == "inconclusive"
    assert_reasons(check, "gpu_measurements_absent", sentence="No dcgm-exporter GPU series found")
    assert check.reasons[0].params == {}

    scrape = parse('DCGM_FI_DEV_GPU_TEMP_CELSIUS{gpu="0",broken} 42', target, configured)
    check = gpu([scrape])
    assert check.status == "inconclusive"
    assert_reasons(check, "gpu_telemetry_malformed",
                   sentence="Malformed GPU telemetry rows prevent establishing complete coverage")
    assert check.reasons[0].params == {}

    scrape = parse('DCGM_EXP_CLOCK_EVENTS_COUNT{gpu="0",window_size_in_ms="300000"} 0', target, configured)
    check = gpu([scrape])
    assert check.status == "inconclusive"
    assert_reasons(check, "gpu_clock_rows_only", device_count=1,
                   sentence="dcgm-exporter lists 1 GPU device(s) via DCGM_EXP_CLOCK_EVENTS_COUNT "
                            "but publishes no GPU measurements")
    assert check.reasons[0].params == {"device_count": 1}

    check = gpu([fresh(), scrape])
    assert check.status == "inconclusive"
    assert_reasons(check, "gpu_samples_stale",
                   sentence="GPU device samples are stale or missing in the first or last successful scrape")
    assert check.reasons[0].params == {}


def test_gpu_4_10_default_metrics_pass_without_verdict_reasons():
    from tests.test_gpu_reliability import snapshot

    before = snapshot({"0": [100, 0.3, 45, None, 0], "1": [120, 0.4, 50, None, 0]})
    after = snapshot({"0": [101, 0.3, 45, None, 0], "1": [121, 0.4, 50, None, 0]}, elapsed=1)
    check = gpu([before, after], gpu_count=2)
    assert check.status == "pass"
    assert check.reasons == []
    assert check.metrics["observed_gpu_count"] == 2
    assert check.metrics["clock_events_published"] is False


def test_gpu_observation_window_incomplete():
    check = gpu([fresh()], window={"complete": False, "end_scrape_fresh": False, "elapsed_seconds": 2})
    assert_reasons(check, "gpu_observation_window_incomplete", end_scrape_fresh=False, window_seconds=2.,
                   sentence="GPU end scrape did not return fresh device samples; the observation window is incomplete.")
    check = gpu([fresh()], window={"complete": False, "end_scrape_fresh": True, "elapsed_seconds": 4.5})
    assert_reasons(check, "gpu_observation_window_incomplete", window_seconds=4.5,
                   sentence="GPU observation window shorter than exporter refresh.")
    assert check.reasons[0].params == {"window_seconds": 4.5}
