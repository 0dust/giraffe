"""One derived request outcome and one error denominator across workloads."""

import json

import httpx
import pytest

from giraffe import runner, states
from giraffe.client import LLMClient
from giraffe.models import RequestRecord, RequestSpec, RunConfig, RunReport, Target
from giraffe.request_outcome import count_outcomes, request_outcome


def record(**updates):
    return RequestRecord(**{
        "id": "r", "target": "service", "fixture_id": "answer", "scenario": "initial",
        "check_ids": ["serving"], "started_at": "2026-11-27T00:00:00Z",
        "status": "completed", "valid": True, **updates,
    })


BUDGET = {"valid": False, "finish_reason": "length", "reasoning": "thinking",
          "error": "reasoning exhausted the output budget before an answer", "error_code": "reasoning_budget_exhausted"}


@pytest.mark.parametrize("updates,expected", [
    ({"not_dispatched": True, "status": "failed"}, "not_dispatched"),
    ({"not_dispatched": True, "intentional": True, "status": "cancelled"}, "not_dispatched"),
    ({"intentional": True, "status": "timeout"}, "intentional_stop"),
    ({"intentional": True, "status": "cancelled"}, "intentional_stop"),
    ({"status": "cancelled"}, "cancelled"),
    ({"status": "timeout"}, "timeout"),
    (BUDGET, "budget_exhausted"),
    ({**BUDGET, "status": "failed", "error": "response contained no useful answer output", "error_code": "no_answer_output"}, "budget_exhausted"),
    ({"status": "failed", "valid": False, "error": "request failed (ConnectError)", "error_code": "request_failed", "exception_class": "ConnectError"}, "failed"),
    ({"valid": False}, "invalid"),
    ({}, "ok"),
    ({"score": False}, "ok"),
])
def test_derivation_and_precedence(updates, expected):
    assert request_outcome(record(**updates)) == expected


@pytest.mark.parametrize("reason", [
    "user_stop", "run_duration_limit", "memory_limit", "error_threshold", "endpoint_unresponsive",
    "external_cancellation", "workload_cancelled", "generation_chunk_limit", "intentional_cancellation",
    "intentional_cancellation_deadline", "intentional_deadline", None,
])
def test_cancellation_outcome_uses_intentional_flag_not_reason(reason):
    cancelled = record(status="cancelled", termination_reason=reason)
    assert request_outcome(cancelled) == "cancelled"
    cancelled.intentional = True
    assert request_outcome(cancelled) == "intentional_stop"


def test_count_outcomes_partitions_records_and_error_denominator():
    records = [record(not_dispatched=True), record(intentional=True), record(status="cancelled"),
               record(status="timeout"), record(**BUDGET), record(status="failed"),
               record(valid=False), record()]
    counts = count_outcomes(iter(records))
    assert {name: counts[name] for name in states.REQUEST_OUTCOMES} == dict.fromkeys(states.REQUEST_OUTCOMES, 1)
    assert counts["errors"] == 3
    assert counts["evaluated"] == 4
    assert counts["error_rate"] == .75
    assert sum(counts[name] for name in states.REQUEST_OUTCOMES) == len(records)
    assert count_outcomes([])["error_rate"] is None
    assert count_outcomes(records[:3])["evaluated"] == 0


def test_computed_outcome_is_serialized_and_ignores_saved_input():
    value = record()
    assert "outcome" not in RequestRecord.model_fields
    assert "outcome" not in RequestRecord.model_json_schema()["properties"]
    assert value.model_dump()["outcome"] == "ok"
    assert RequestRecord.model_validate({**value.model_dump(), "outcome": "failed"}).outcome == "ok"
    old_record = value.model_dump(exclude={"outcome", "not_dispatched"})
    assert RequestRecord.model_validate(old_record).outcome == "ok"
    report = RunReport(run_id="run", started_at=value.started_at, finished_at=value.started_at,
                       overall="pass", manifest={}, requests=[value])
    from giraffe.reporting import _report_json_chunks

    saved = json.loads("".join(_report_json_chunks(report)))
    assert saved["requests"][0]["outcome"] == "ok"
    assert RunReport.model_validate(saved).requests[0].outcome == "ok"


@pytest.mark.parametrize("fault,expected", [("prepare", "not_dispatched"), ("connect", "failed")])
async def test_real_client_preparation_failure_vs_connect_error(monkeypatch, fault, expected):
    target = Target(name="service", url="http://service", model="test")
    config = RunConfig(targets=[target], checks=["serving"])
    original = httpx.AsyncClient

    def refuse(request):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(refuse), **kw))
    async with LLMClient(target, config) as client:
        if fault == "prepare":
            monkeypatch.setattr(client._client, "build_request", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad payload")))
        value = await client.execute(RequestSpec(fixture_id="answer", scenario="initial", check_ids=["serving"],
                                                messages=[{"role": "user", "content": "answer"}]))
    assert value.outcome == expected
    assert value.not_dispatched is (fault == "prepare")
    # A missing runner timestamp is also normal for standalone client errors.
    assert value.dispatch_ms is None


async def test_request_completed_carries_computed_outcome():
    target = Target(name="service", url="http://service", model="test")
    config = RunConfig(targets=[target], checks=["serving"])
    events = []
    run = runner._Run(config, events.append, None)

    class Client:
        async def execute(self, spec, **kwargs):
            return record(output="answer")

    value = await run.request(target, Client(), RequestSpec(
        fixture_id="answer", scenario="initial", check_ids=["serving"],
        messages=[{"role": "user", "content": "answer"}]))
    completed = next(event for event in events if event["event"] == "request_completed")
    assert completed["request"]["outcome"] == value.outcome == "ok"


@pytest.mark.parametrize("status,error", [
    ("completed", "reasoning exhausted the output budget before an answer"),
    ("failed", "response contained no useful answer output"),
])
async def test_live_request_reconstruction_preserves_budget_outcome_without_content(status, error):
    from collections import OrderedDict

    from giraffe.web import _track_live_request

    target = Target(name="service", url="http://service", model="test")
    events = []
    run = runner._Run(RunConfig(targets=[target], checks=["serving"]), events.append, None)

    class Client:
        async def execute(self, spec, **kwargs):
            error_code = "reasoning_budget_exhausted" if status == "completed" else "no_answer_output"
            return record(status=status, valid=False, finish_reason="length", error=error, error_code=error_code,
                          output="<think>private output reasoning</think>", reasoning="private reasoning")

    value = await run.request(target, Client(), RequestSpec(
        fixture_id="answer", scenario="initial", check_ids=["serving"],
        messages=[{"role": "user", "content": "answer"}]))
    completed = next(event for event in events if event["event"] == "request_completed")
    assert completed["request"]["outcome"] == value.outcome == "budget_exhausted"
    assert not {"output", "reasoning"} & completed["request"].keys()
    assert "private" not in json.dumps(completed["request"])
    job = {"requests": OrderedDict(), "live_request_count": 0, "evicted_running": set(),
           "live_request_summary": {"evicted": 0, "through_slot": None, "statuses": {}}}
    _track_live_request(job, completed, None)
    # Match the live performance report's field filter: computed outcomes are not inputs.
    rows = [{key: value for key, value in row.items()
             if key in RequestRecord.model_fields and value is not None}
            for row in job["requests"].values()]
    live = RunReport.model_validate({
        "run_id": "live", "started_at": value.started_at, "finished_at": value.started_at,
        "overall": "inconclusive", "manifest": {}, "requests": rows,
    }, context={"metadata_only": True})
    assert live.requests[0].outcome == "budget_exhausted"
    assert runner._stats(live.requests)["evaluated"] == 0
    assert runner._stats(live.requests)["error_rate"] is None


def test_runner_counting_and_deliberate_live_failure_rules():
    values = [record(), record(valid=False), record(status="cancelled"), record(**BUDGET),
              record(status="timeout", intentional=True), record(status="failed", not_dispatched=True)]
    stats = runner._stats(values)
    assert stats["error_rate"] == .5
    assert stats["failed"] == 1
    assert stats["completed"] == 1
    assert stats["intentional_stop"] == stats["not_dispatched"] == 1
    assert not runner._serving_failure(record(status="timeout"), "load_concurrent")
    assert not runner._serving_failure(record(status="failed", http_status=400, error="maximum context length", error_code="context_length_rejected"), "context")
    assert runner._request_failed(record(score=False))
    assert not runner._request_failed(record(score=False, scenario="deadline_probe"))
    assert not runner._request_failed(record(**BUDGET))


async def test_runner_preparation_failure_marks_non_dispatch():
    target = Target(name="service", url="http://service", model="test")
    events = []
    run = runner._Run(RunConfig(targets=[target], checks=["serving"]), events.append, None)

    class Client:
        _supports_dispatch_guard = True

        async def execute(self, spec, **kwargs):
            raise ValueError("request cannot be prepared")

    value = await run.request(target, Client(), RequestSpec(
        fixture_id="answer", scenario="warm", check_ids=["serving"],
        messages=[{"role": "user", "content": "answer"}]),
        prepared_admission=True, admission_deadline=run.deadline)
    assert value.outcome == "not_dispatched"
    assert value.not_dispatched and value.dispatch_ms is None
    assert runner._stats([value])["error_rate"] is None
    completed = next(event for event in events if event["event"] == "request_completed")
    assert completed["request"]["outcome"] == "not_dispatched"
    assert completed["request"]["not_dispatched"] is True


@pytest.mark.parametrize("override,early_timeout,expected", [
    ("long_timeout", True, "timeout"),
    ("long_deadline", True, "timeout"),
    ("long_timeout", False, "timeout"),
    ("long_deadline", False, "timeout"),
    ("short_timeout", True, "timeout"),
    ("short_timeout", False, "intentional_stop"),
    ("short_deadline", False, "intentional_stop"),
])
def test_override_timeout_is_intentional_only_when_applied_deadline_expires(monkeypatch, override, early_timeout, expected):
    import asyncio

    from giraffe import clock
    from tests.virtual_clock import run_virtual

    async def scenario():
        target = Target(name="service", url="http://service", model="test")
        events = []
        run = runner._Run(RunConfig(targets=[target], checks=["serving"], request_timeout_seconds=1),
                          events.append, None)

        class Client:
            async def execute(self, spec, **kwargs):
                if not early_timeout:
                    await asyncio.sleep(10)
                return record(status="timeout", valid=False, error="request timeout (ReadTimeout)",
                              error_code="transport_timeout", exception_class="ReadTimeout")

        seconds = .01 if override.startswith("short") else 2
        arguments = ({"timeout_override": seconds} if override.endswith("timeout")
                     else {"deadline_override": clock.monotonic() + seconds})
        value = await run.request(target, Client(), RequestSpec(
            fixture_id="answer", scenario="initial", check_ids=["serving"],
            messages=[{"role": "user", "content": "answer"}]), **arguments)
        assert value.outcome == expected
        assert value.termination_reason == ("intentional_deadline" if expected == "intentional_stop" else "request_timeout")
        assert runner._stats([value])["error_rate"] == (None if expected == "intentional_stop" else 1)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("limit", ["chunks", "deadline"])
def test_client_designed_stops_declare_intentional_outcome(monkeypatch, limit):
    from tests.test_client import event, setup_client, spec
    from tests.virtual_clock import run_virtual

    async def scenario():
        client, response, _ = setup_client(monkeypatch, [event("answer"), .2])
        options = {"cancel_after_chunks": 1} if limit == "chunks" else {"cancel_after_ms": 10}
        async with client:
            value = await client.execute(spec(**options))
        assert value.status == "cancelled" and response.closed
        assert value.intentional and not value.not_dispatched
        assert value.outcome == "intentional_stop"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("scenario", ["initial", "warm"])
async def test_surrogate_preparation_failures_prevent_any_check_pass(monkeypatch, scenario):
    from giraffe.request_outcome import preparation_failure_reason

    target = Target(name="service", url="http://service", model="test")
    run = runner._Run(RunConfig(targets=[target], checks=["serving", "first_output", "access"],
                               stop_after_errors=10), None, None)
    original = httpx.AsyncClient
    sent = []
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        transport=httpx.MockTransport(lambda request: sent.append(request) or httpx.Response(200)), **kw))
    async with LLMClient(target, run.config) as client:
        for _ in range(3):
            await run.request(target, client, RequestSpec(
                fixture_id="answer", scenario=scenario, check_ids=["serving", "first_output", "access"],
                messages=[{"role": "user", "content": "bad \ud800"}]))
    assert not sent
    assert run.errors == 3
    assert all(value.outcome == "not_dispatched" for value in run.records)
    checks = runner._checks(run, target)
    assert not any(check.status == "pass" for check in checks)
    for check in checks:
        if check.id in run.config.checks:
            assert check.status == "inconclusive"
            if check.id == "serving":
                assert check.summary == preparation_failure_reason(run.records)
    serving = next(check for check in checks if check.id == "serving")
    assert serving.metrics["error_rate"] is None


def test_real_server_failure_wins_over_preparation_inconclusive():
    target = Target(name="service", url="http://service", model="test")
    run = runner._Run(RunConfig(targets=[target], checks=["serving"]), None, None)
    run.records = [record(id="local", status="failed", valid=False, not_dispatched=True),
                   record(id="server", status="failed", valid=False, http_status=500)]
    serving = next(check for check in runner._checks(run, target) if check.id == "serving")
    assert serving.status == "fail"
    assert serving.metrics["error_rate"] == 1


@pytest.mark.parametrize("scenario", ["client_deadline", "deadline_probe", "client_cancel"])
@pytest.mark.parametrize("probe_seconds", [.01, .02])
def test_designed_deadline_probe_at_or_above_request_timeout_stays_intentional(monkeypatch, scenario, probe_seconds):
    import asyncio
    from tests.virtual_clock import run_virtual

    async def probe():
        target = Target(name="service", url="http://service", model="test")
        run = runner._Run(RunConfig(targets=[target], checks=["cancellation"], request_timeout_seconds=.01),
                          None, None)

        class Client:
            async def execute(self, spec, **kwargs):
                await asyncio.sleep(1)

        value = await run.request(target, Client(), RequestSpec(
            fixture_id="deadline", scenario=scenario, check_ids=["cancellation"], messages=[]),
            timeout_override=probe_seconds)
        assert value.status == "timeout"
        assert value.outcome == "intentional_stop"
        assert run.errors == 0
        assert runner._stats([value])["error_rate"] is None

    run_virtual(monkeypatch, probe())


@pytest.mark.parametrize("values,count", [
    ([], 0),
    ([record(status="failed", error="request failed (ConnectError)", error_code="request_failed", exception_class="ConnectError")], 0),
    ([record(not_dispatched=True, intentional=True)], 1),
    ([record(not_dispatched=True), record(), record(not_dispatched=True)], 2),
])
def test_preparation_failure_reason_is_shared_and_accepts_iterators(values, count):
    from giraffe.request_outcome import preparation_failure_reason

    expected = (f"{count} request(s) could not be prepared locally and were not sent; "
                "fix the request inputs and rerun.") if count else None
    assert preparation_failure_reason(iter(values)) == expected


@pytest.mark.parametrize("scenario", ["initial", "deadline_probe"])
def test_live_failed_count_keeps_local_preparation_failures(scenario):
    value = record(not_dispatched=True, status="failed", scenario=scenario)
    assert runner._request_failed(value)
    assert not runner._serving_failure(value, scenario)


def test_pack_quiet_preparation_failure_is_inconclusive_even_with_scored_coverage():
    from tests.test_runner import _pack_config
    from giraffe.request_outcome import preparation_failure_reason

    config = _pack_config(checks=["correctness"])
    run = runner._Run(config, None, None)
    target = config.targets[0]
    run.records = [record(id=spec.fixture_id, target=target.name, fixture_id=spec.fixture_id,
                          scenario="pack_control", check_ids=["correctness"], score=True)
                   for spec in run.pack_specs]
    local = record(id="local", target=target.name, fixture_id=run.pack_specs[0].fixture_id,
                   scenario="pack_control", check_ids=["correctness"], valid=False,
                   status="failed", not_dispatched=True)
    run.records.append(local)
    pack, control_reasons = runner._pack_results(run, target)
    assert control_reasons == []
    assert pack["coverage_complete"]
    assert pack["control_status"] == "inconclusive"
    assert pack["cases"][0]["quiet"]["status"] == "inconclusive"
    assert pack["cases"][0]["quiet"]["reason"] == preparation_failure_reason([local])
    check = next(check for check in runner._checks(run, target) if check.id == "correctness")
    assert check.status == "inconclusive"
    assert check.summary.startswith("Some fixtures have no complete, locally scored answer.")


@pytest.mark.parametrize("scenario", ["initial", "client_deadline", "deadline_probe", "client_cancel"])
@pytest.mark.parametrize("exception", [
    httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout, httpx.TimeoutException, TimeoutError,
    httpx.ConnectTimeout,
])
async def test_real_transport_timeout_keeps_designed_probe_intent(monkeypatch, scenario, exception):
    target = Target(name="service", url="http://service", model="test")
    run = runner._Run(RunConfig(targets=[target], checks=["cancellation"], request_timeout_seconds=.01),
                      None, None)
    original = httpx.AsyncClient

    def timeout(request):
        raise exception("timeout")

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(timeout), **kw))
    async with LLMClient(target, run.config) as client:
        value = await run.request(target, client, RequestSpec(
            fixture_id="deadline", scenario=scenario, check_ids=["cancellation"], messages=[]),
            timeout_override=.02)
    expected = ("failed" if exception is httpx.ConnectTimeout else
                "timeout" if scenario == "initial" else "intentional_stop")
    assert value.outcome == expected
    assert not value.not_dispatched


async def test_preparation_callback_preserves_diagnostic_and_retains_local_failure(monkeypatch):
    target = Target(name="service", url="http://service", model="test")
    events, diagnostics = [], []
    run = runner._Run(RunConfig(targets=[target], checks=["serving"], stop_after_errors=1),
                      events.append, None)
    original = httpx.AsyncClient
    sent = []
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        transport=httpx.MockTransport(lambda request: sent.append(request) or httpx.Response(200)), **kw))
    async with LLMClient(target, run.config) as client:
        monkeypatch.setattr(client._client, "build_request", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad input")))
        value = await run.request(target, client, RequestSpec(
            fixture_id="prepare", scenario="warm", check_ids=["serving"], messages=[]),
            prepared_admission=True, admission_deadline=run.deadline,
            on_preparation_failure=lambda record: diagnostics.append(record.error))
    assert diagnostics == ["request failed (ValueError)"]
    assert value is not None and value.outcome == "not_dispatched"
    assert run.records == [value] and run.errors == 1
    assert run.stop_reason() == "error threshold reached"
    assert not sent and run.attempted == run.budget_used == 0
    assert value.dispatch_ms is None
    assert not any(event["event"] == "request_started" for event in events)
    assert next(event for event in events if event["event"] == "request_completed")["request"]["outcome"] == "not_dispatched"


@pytest.mark.parametrize(("status", "reason_code"), [
    ("pass", None), ("fail", "timing_limit_exceeded"), ("blocked", "internal_error"),
    ("skipped", "not_selected"), ("inconclusive", "missing_timing"),
])
def test_preparation_guard_preserves_nonpassing_check_status_and_prose(monkeypatch, status, reason_code):
    from giraffe import load_test
    from giraffe.models import CheckResult, Reason
    from tests.reasons import assert_reasons

    target = Target(name="service", url="http://service", model="test")
    run = runner._Run(RunConfig(targets=[target], checks=["load"]), None, None)
    run.records = [record(status="failed", valid=False, not_dispatched=True, check_ids=["load"])]
    monkeypatch.setattr(load_test, "result", lambda *args: CheckResult(
        id="load", target=target.name, title="Load", status=status,
        summary="Original result explanation.", finding_summary="Original finding.",
        metrics={"reason_code": "original_reason"}, reasons=[Reason(code=reason_code)] if reason_code else []))
    check = next(check for check in runner._checks(run, target) if check.id == "load")
    assert check.status == ("inconclusive" if status == "pass" else status)
    if status == "pass":
        assert_reasons(check, "not_dispatched", sentence="could not be prepared locally")
    else:
        assert_reasons(check, reason_code, sentence="Original result explanation.")
        assert check.summary == "Original result explanation."
        assert check.finding_summary == "Original finding."
        assert check.metrics["reason_code"] == "original_reason"


@pytest.mark.parametrize("exit_point,expected,sent,runner_errors", [
    ("prepare", "not_dispatched", False, 1),
    ("slot_cancel", "cancelled", False, 0),
    ("slot_timeout", "timeout", False, 1),
    ("cooldown_cancel", "cancelled", False, 0),
    ("cooldown_timeout", "timeout", False, 1),
    ("slot_intentional", "intentional_stop", False, 0),
    ("transport", "failed", True, 1),
])
def test_only_local_preparation_failure_is_not_dispatched(monkeypatch, exit_point, expected, sent, runner_errors):
    import asyncio
    from tests.virtual_clock import run_virtual

    async def scenario():
        target = Target(name="service", url="http://service", model="test")
        config = RunConfig(targets=[target], checks=["serving"], stop_after_errors=10)
        original = httpx.AsyncClient

        def refuse(request):
            raise httpx.ConnectError("refused")

        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(refuse), **kw))
        request_spec = RequestSpec(fixture_id="answer", scenario="initial", check_ids=["serving"],
                                   messages=[{"role": "user", "content": "answer"}],
                                   request_timeout_seconds=.05 if exit_point.endswith("timeout") else None,
                                   cancel_after_ms=50 if exit_point == "slot_intentional" else None)
        options = {}
        async with LLMClient(target, config) as client:
            if exit_point == "prepare":
                monkeypatch.setattr(client._client, "build_request", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad")))
            elif exit_point.startswith("slot"):
                slots = client._client._slots
                while not slots.locked():
                    await slots.acquire()
            elif exit_point.startswith("cooldown"):
                options["_wait_to_send"] = lambda: asyncio.sleep(10)
            task = asyncio.create_task(client.execute(request_spec, **options))
            if exit_point.endswith("cancel"):
                await asyncio.sleep(.02)
                task.cancel()
            value = await task
        assert (value.not_dispatched, value.sent, value.outcome) == (exit_point == "prepare", sent, expected)

        class Client:
            async def execute(self, spec, **kwargs):
                return value.model_copy()

        run = runner._Run(RunConfig(targets=[target], checks=["serving"], stop_after_errors=10), None, None)
        await run.request(target, Client(), request_spec.model_copy(update={"cancel_after_ms": None}))
        assert run.errors == runner_errors

    run_virtual(monkeypatch, scenario())


OUTCOME_ROWS = {
    "ok": {},
    "invalid": {"valid": False},
    "failed": {"status": "failed", "valid": False, "error": "request failed (ConnectError)", "error_code": "request_failed", "exception_class": "ConnectError"},
    "timeout": {"status": "timeout", "valid": False},
    "cancelled": {"status": "cancelled", "valid": False},
    "intentional_stop": {"status": "cancelled", "valid": False, "intentional": True},
    "not_dispatched": {"status": "failed", "valid": False, "not_dispatched": True},
    "budget_exhausted": BUDGET,
}


@pytest.mark.parametrize("outcome,expected", [
    ("ok", "pass"), ("invalid", "fail"), ("failed", "fail"), ("timeout", "fail"),
    ("cancelled", "inconclusive"), ("intentional_stop", "inconclusive"),
    ("not_dispatched", "inconclusive"), ("budget_exhausted", "inconclusive"),
])
def test_tools_check_follows_shared_outcome_rule(outcome, expected):
    from giraffe.tool_checks import resolved_tool_fixtures
    from giraffe.workloads import results

    target = Target(name="service", url="http://service", model="test")
    run = runner._Run(RunConfig(targets=[target], checks=["tools"], samples=1,
                                tool_checks={"modes": ["complete"]}), None, None)
    score = {"ok": True, "invalid": False}.get(outcome)
    run.records = [record(id=item.fixture_id, check_ids=["tools"], score=score, **OUTCOME_ROWS[outcome], workload={
        "selection": "automatic", "tool_fixture_id": item.fixture_id, "mode": "complete"})
        for item in resolved_tool_fixtures(run.config)]
    check = next(c for c in results(run, target, runner._stats, runner._timing_violations, runner._missing_timing)
                 if c.id == "tools")
    assert check.status == expected, check.summary


@pytest.mark.parametrize("outcome,status,reason", [
    ("invalid", "fail", "protocol_or_api_failure"), ("failed", "fail", "protocol_or_api_failure"),
    ("timeout", "inconclusive", "timeout"), ("cancelled", "inconclusive", "cancelled"),
    ("intentional_stop", "inconclusive", "cancelled"), ("not_dispatched", "inconclusive", "not_dispatched"),
    ("budget_exhausted", "inconclusive", "truncated"),
])
async def test_tool_conversation_turn_follows_shared_outcome_rule(outcome, status, reason):
    import uuid

    from giraffe.models import ToolConversationFixture
    from giraffe.tool_conversations import run_conversation
    from tests.test_tool_conversations import fixture

    target = Target(name="service", url="http://service", model="test")
    run = runner._Run(RunConfig(targets=[target], checks=["tools"], max_requests=10, context_limit=8192,
                                max_output_tokens=128), None, None)

    class Client:
        async def execute(self, spec, **kwargs):
            return record(id=uuid.uuid4().hex, fixture_id=spec.fixture_id, scenario=spec.scenario,
                          check_ids=spec.check_ids, **OUTCOME_ROWS[outcome])

    await run_conversation(run, target, Client(), ToolConversationFixture.model_validate(fixture()), "complete")
    session = run.observations[target.name]["tool_conversations"][0]
    assert (session["status"], session["reason"]) == (status, reason)


@pytest.mark.parametrize("updates", [
    {"status": "cancelled"}, {"status": "cancelled", "intentional": True}, {"status": "timeout", "intentional": True},
])
def test_serving_without_evaluated_requests_is_inconclusive(updates):
    target = Target(name="service", url="http://service", model="test")
    run = runner._Run(RunConfig(targets=[target], checks=["serving"]), None, None)
    run.records = [record(id=f"r{index}", valid=False, **updates) for index in range(3)]
    check = next(c for c in runner._checks(run, target) if c.id == "serving")
    assert check.metrics["evaluated"] == 0
    assert check.status == "inconclusive"


# Main saved a `retention: none` budget stop with the reasoning cleared, no token
# count, and no `reasoning_stripped` key; the completed diagnostic is the evidence.
MAIN_NONE_BUDGET = {"status": "completed", "valid": False, "finish_reason": "length", "output": "",
                    "reasoning": "", "reasoning_tokens": None, "score": None,
                    "error": "reasoning exhausted the output budget before an answer", "error_code": "reasoning_budget_exhausted"}


def _main_saved(updates):
    data = record(**updates).model_dump(mode="json")
    data.pop("reasoning_stripped", None)
    data.pop("outcome", None)
    return RequestRecord.model_validate(data)


def test_main_saved_retention_none_budget_record_keeps_budget_outcome():
    saved = _main_saved(MAIN_NONE_BUDGET)
    assert not saved.reasoning_stripped
    assert request_outcome(saved) == "budget_exhausted"
    assert count_outcomes([saved])["budget_exhausted"] == 1


def test_main_shaped_journal_recovery_stays_inconclusive(tmp_path):
    from tests.test_scale_down import statuses
    from tests.test_scale_down_reporting import journal_report, report_fixture
    report = report_fixture()
    report.requests[2] = _main_saved({**report.requests[2].model_dump(), **MAIN_NONE_BUDGET})
    recovered = journal_report(tmp_path, report)
    post = next(item for item in recovered.requests if item.id == "post")
    assert post.outcome == "budget_exhausted"
    check = next(item for item in recovered.checks if item.id == "scale_down")
    assert statuses(check)["capacity"] == "inconclusive"
    assert recovered.overall == "inconclusive"


def test_main_saved_retention_all_vs_none_baselines_are_not_comparable():
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import make_report
    current, baseline = make_report(count=8), make_report("baseline", count=8)
    current.requests[0] = _main_saved({**current.requests[0].model_dump(), **MAIN_NONE_BUDGET})
    baseline.requests[0] = _main_saved({**baseline.requests[0].model_dump(), **MAIN_NONE_BUDGET,
                                        "reasoning": "thinking", "reasoning_tokens": 12})
    for run in (current, baseline):
        run.manifest.pop("outcome_counting_version", None)
    compared = compare_baseline(current, baseline)
    # Both sides were counted by main's rule, so neither can establish a regression.
    assert compared.baseline["comparability"] == "not_comparable"
    assert not any(row["status"] == "fail" for row in compared.baseline["targets"][0]["comparisons"])
    assert compared.overall != "fail"


_NO_BODY = {"output": "", "reasoning": "", "answer_chunks": 0, "chunks": 0, "response_body_bytes": 0,
            "output_chars": 0, "first_output_ms": None, "http_status": None, "valid": False}
_IDENTITY = {**_NO_BODY, "status": "failed", "not_dispatched": True, "sent": False}
# One saved situation per reader code (enum-request section 7), the fact it must keep proving, and
# optional changes for the second request.
SENTENCE_CASES = {
    "reasoning_budget_exhausted": ({
        "status": "completed", "valid": False, "finish_reason": "length", "output": "", "reasoning": "thinking",
        "http_status": 200, "error": "reasoning exhausted the output budget before an answer",
        "error_code": "reasoning_budget_exhausted"}, {"outcome": "budget_exhausted", "observation": "allow"}, {}),
    "no_answer_output": ({
        "status": "failed", "valid": False, "finish_reason": "length", "output": "", "reasoning": "thinking",
        "http_status": 200, "error": "response contained no useful answer output", "error_code": "no_answer_output"},
        {"outcome": "budget_exhausted", "preflight_no_answer": True, "calibration_exempt": True},
        # A calibration answer that stopped with no answer text and no reasoning.
        {"finish_reason": "stop", "reasoning": "", "scenario": "load_calibration_v45_long_short_answer",
         "input_tokens": 100}),
    "intentional_cancellation": ({
        **_NO_BODY, "status": "cancelled", "intentional": False, "error": "intentional cancellation",
        "error_code": "intentional_cancellation"}, {"request_failed": False, "probe": True}, {}),
    "request_failed": ({
        **_NO_BODY, "status": "failed", "error": "request failed (ConnectError)", "error_code": "request_failed",
        "exception_class": "ConnectError", "check_ids": ["serving", "access"]},
        {"connection": True, "no_response": True, "preflight_blocking": True, "access": "blocked"}, {}),
    "transport_timeout": ({
        **_NO_BODY, "status": "timeout", "error": "request timeout (PoolTimeout)", "error_code": "transport_timeout",
        "exception_class": "PoolTimeout"}, {"no_response": False}, {}),
    "context_length_rejected": ({
        **_NO_BODY, "status": "failed", "http_status": 400, "error": "HTTP 400: context length rejection",
        "error_code": "context_length_rejected"}, {"context_rejection": True}, {}),
    "http_error_status": ({
        **_NO_BODY, "status": "failed", "http_status": 401, "error": "HTTP 401", "error_code": "http_error_status",
        "gateway_evidence": {"error_kind": "authentication"}}, {"observation": "deny"}, {}),
    "identity_unavailable": ({
        **_IDENTITY, "error": "Test identity credentials are unavailable.", "error_code": "identity_unavailable"},
        {"observation_reason": "identity_unavailable"}, {}),
    "identity_changed": ({
        **_IDENTITY, "error": "Test identity credentials changed after access preflight.",
        "error_code": "identity_changed"}, {"observation_reason": "identity_changed"}, {}),
}


def _sentence_facts(value, monkeypatch):
    """Every in-process reader of a saved request diagnostic, on a reloaded report."""
    import subprocess
    from pathlib import Path

    from giraffe import gateway_access, preflight
    from giraffe.client import no_response_failure
    from giraffe.fixtures import reasoning_budget
    from giraffe.reporting import connection_summary
    from tests.virtual_clock import run_virtual

    loaded = RunReport.model_validate(value)
    requests = loaded.requests
    for item in requests:
        item._gateway_access_metered_reasoning = True  # in-memory flag the client sets beside the budget code
    first = requests[0]

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def execute(self, spec, **kwargs):
            return first.model_copy()

    async def preflight_result():
        if first.status == "cancelled":
            return "cancelled before the preflight reads the record"
        original, preflight._PreflightClient = preflight._PreflightClient, Client
        try:
            target = Target(name="local", url="http://localhost:8000", model="test")
            return await preflight._check_target(target, RunConfig(targets=[target]))
        except preflight.PreflightError as error:
            return str(error), error.blocking, error.no_answer
        finally:
            preflight._PreflightClient = original

    run = runner._Run(RunConfig(targets=[Target(name="local", url="http://localhost:8000", model="test")],
                                checks=["access", "serving"]), None, None)
    run.records = list(requests)
    checks = [(check.id, check.status, check.summary) for check in runner._checks(run, run.config.targets[0])]
    module = (Path(runner.__file__).parent / "static/run-view.mjs").as_uri()
    from giraffe.run_wire import COMPACT_REQUEST_FIELDS
    rows = [item.model_dump(mode="json", include=set(COMPACT_REQUEST_FIELDS)) for item in requests]
    script = f"import {{isProbe}} from {json.dumps(module)}; console.log(JSON.stringify({json.dumps(rows)}.map(isProbe)))"
    probes = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True,
                                       text=True, check=True).stdout)
    stress = "load_primary_stress_long_short_concurrent_c4"
    return {
        "outcome": [request_outcome(item) for item in requests], "counts": count_outcomes(requests),
        "performance": loaded.performance,
        "request_failed": [runner._request_failed(item) for item in requests],
        "serving_failure": [(runner._serving_failure(item, item.scenario), runner._serving_failure(item, stress),
                             runner._serving_failure(item, "load_calibration_v45_long_short_answer"))
                            for item in requests],
        "context_rejection": [runner._context_rejection(item) for item in requests],
        "no_response": [no_response_failure(item) for item in requests],
        "reasoning_budget": [reasoning_budget(item) for item in requests],
        "observation": [gateway_access.observation(item) for item in requests],
        "connection": connection_summary(requests[:2], "http://service"),
        "preflight": run_virtual(monkeypatch, preflight_result()),
        "checks": checks, "probe": probes,
    }


@pytest.mark.parametrize("code", sorted(SENTENCE_CASES))
def test_editing_the_saved_error_sentence_changes_no_count(code, monkeypatch):
    from tests.test_reporting import make_report

    updates, expected, second = SENTENCE_CASES[code]
    report = make_report(count=4)
    for index, extra in ((0, {}), (1, second)):
        report.requests[index] = RequestRecord.model_validate(
            {**report.requests[index].model_dump(), **updates, **extra})
    saved = json.loads(RunReport.model_validate_json(report.model_dump_json()).model_dump_json())
    assert saved["requests"][0]["error_code"] == code
    edited = json.loads(json.dumps(saved))
    for row in edited["requests"]:
        if row.get("error") is not None:
            row["error"] = "edited"
    assert RunReport.model_validate(edited).requests[0].error == "edited"

    before, after = _sentence_facts(saved, monkeypatch), _sentence_facts(edited, monkeypatch)
    # The saved situation proves what it is meant to prove before the edit...
    facts = {
        "outcome": before["outcome"][0], "request_failed": before["request_failed"][0],
        "probe": before["probe"][0], "connection": before["connection"] is not None,
        "no_response": before["no_response"][0], "context_rejection": before["context_rejection"][0],
        "observation": before["observation"][0][0], "observation_reason": before["observation"][0][1],
        "preflight_no_answer": isinstance(before["preflight"], tuple) and before["preflight"][2],
        "preflight_blocking": isinstance(before["preflight"], tuple) and before["preflight"][1],
        "calibration_exempt": before["outcome"][1] == "failed" and before["serving_failure"][1][2] is False,
        "access": next(status for check, status, _ in before["checks"] if check == "access"),
    }
    assert {key: facts[key] for key in expected} == expected
    # ...and every reader gives the same answer after only the sentence changed.
    for key in before:
        assert after[key] == before[key], key
