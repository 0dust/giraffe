"""Each tool case is attempted ``samples`` times, and every attempt decides the check."""

import asyncio
import json
from collections import Counter

import httpx
import pytest

from giraffe.ci_output import _md_lines
from giraffe.conditions import aggregate_conditions, planned_conditions
from giraffe.interaction_evaluation import _evaluate_tools
from giraffe.models import RequestRecord, RunConfig, RunReport
from giraffe.planning import request_plan
from giraffe.reporting import write_report
from giraffe.runner import run_suite
from giraffe.summary_model import build_run_summary
from giraffe.summary_text import extra_section
from giraffe.tool_checks import default_tool_fixture, tool_schedule
from tests.check_text import shown
from tests.evidence_helpers import workload_records
from tests.fake_endpoint import _Scenario
from tests.sim_endpoint import SimEndpoint
from tests.test_tool_choice import fixture as choice_fixture
from tests.test_tool_conversations import fixture as conversation_fixture
from tests.virtual_clock import run_virtual


class ScriptedEndpoint(SimEndpoint):
    """Answer the nth tool request of one prompt and response mode as ``script(payload, n)`` says."""

    def __init__(self, script, delay=lambda payload, n: 0):
        super().__init__(response_delay=self._choose)
        self.script, self.delay = script, delay
        self.seen = Counter()
        self.tool_requests = []

    def _choose(self, payload):
        if not payload.get("tools"):
            self.mode = "healthy"
            return 0
        self.tool_requests.append(payload)
        key = payload["messages"][0]["content"], payload["stream"]
        self.seen[key] += 1
        self.mode = self.script(payload, self.seen[key])
        return self.delay(payload, self.seen[key])


def config(*endpoints, **updates):
    return RunConfig.model_validate({
        "targets": [{"name": f"local{index or ''}", "url": endpoint.url, "model": "fake"}
                    for index, endpoint in enumerate(endpoints)],
        "checks": ["tools"], "max_duration_seconds": 600, "request_timeout_seconds": 5,
        "max_output_tokens": 128, "context_limit": 8192, "retention": "all", **updates})


def execute(monkeypatch, script, *, delay=lambda payload, n: 0, stop_event=None, **updates):
    async def body():
        with ScriptedEndpoint(script, delay) as endpoint:
            return await run_suite(config(endpoint, **updates), stop_event=stop_event), endpoint
    return run_virtual(monkeypatch, body())


def tools_check(report, target="local"):
    return next(check for check in report.checks if check.id == "tools" and check.target == target)


def row(check, mode, fixture_id=None):
    return next(item for item in check.metrics["attempts"]
                if item["mode"] == mode and (fixture_id is None or item["fixture_id"] == fixture_id))


def counts(item):
    result = {name: item[name] for name in ("passed", "wrong", "errored", "unverified", "unfinished")}
    assert sum(result.values()) == item["planned"]
    return {name: value for name, value in result.items() if value}


def attempt_lines(report):
    summary = build_run_summary(report)
    return [extra_section(summary, section) for section in summary.sections if section.kind == "tool_attempts"]


def condition(report, identifier):
    return next(item for item in aggregate_conditions(report) if item["condition_id"] == identifier)


def test_one_wrong_attempt_fails_and_its_evidence_is_retained(monkeypatch, tmp_path):
    report, endpoint = execute(monkeypatch, lambda payload, n: "tool_wrong" if payload["stream"] and n == 4 else "healthy",
                               retention="failures")
    check = tools_check(report)
    assert (report.overall, check.status) == ("fail", "fail")
    assert len(endpoint.tool_requests) == 12
    assert [item["mode"] for item in check.metrics["attempts"]] == ["stream", "complete"]
    assert counts(row(check, "stream")) == {"passed": 5, "wrong": 1}
    assert counts(row(check, "complete")) == {"passed": 6}
    assert check.reasons[0].code == "workload_limits_violated"
    assert (check.reasons[0].params["violated"], check.reasons[0].params["failed_tasks"]) == (["task_check"], 1)
    assert check.metrics["missing_cases"] == []
    saved = RunReport.model_validate_json(write_report(report, tmp_path).read_text())
    records = workload_records(saved.requests)
    failed = [record for record in records if record.score is False]
    assert [record.tool_calls[0]["function"]["name"] for record in failed] == ["wrong"]
    assert attempt_lines(saved) == [("Tool-call attempts", [
        (0, "Tool calls · automatic · streaming: 5 of 6 passed · 1 wrong"),
        (0, "Tool calls · automatic · non-streaming: 6 of 6 passed")])]


def test_intermittent_server_error_is_errored_and_repeated(monkeypatch):
    report, endpoint = execute(monkeypatch, lambda payload, n: "http_error" if n == 2 else "healthy", stream=False, samples=3)
    check = tools_check(report)
    assert len(endpoint.tool_requests) == 3
    assert check.status == "fail"
    assert counts(row(check, "complete")) == {"passed": 2, "errored": 1}
    assert not row(check, "complete")["not_repeated"]
    assert check.reasons[0].code == "workload_limits_violated"
    assert (check.reasons[0].params["violated"], check.reasons[0].params["failed_tasks"]) == (["error_rate"], 0)
    assert "2 of 3 passed · 1 request error" in attempt_lines(report)[0][1][0][1]


def test_timeout_errors_a_response_but_leaves_a_conversation_unverified(monkeypatch):
    def slow(payload, n):
        return 60 if n == 2 else 0
    report, _ = execute(monkeypatch, lambda payload, n: "healthy", delay=slow, stream=False, samples=2)
    check = tools_check(report)
    assert check.status == "fail"
    assert counts(row(check, "complete")) == {"passed": 1, "errored": 1}

    report, _ = execute(monkeypatch, lambda payload, n: "conversation_success", delay=lambda payload, n: 60 if n == 3 else 0,
                        stream=False, samples=2, tool_checks={"conversations": [conversation_fixture()]})
    check = tools_check(report)
    assert check.status == "inconclusive"
    assert counts(row(check, "complete")) == {"passed": 1, "unverified": 1}
    assert "reason_code" not in check.metrics


def test_mixed_plan_matches_sends_in_rounds(monkeypatch):
    weather = {"fixture_id": "single", "messages": [{"role": "user", "content": "Single weather"}],
               "tools": conversation_fixture()["tools"],
               "expected_calls": [{"name": "get_weather", "arguments": {"city": "Warsaw"}}]}
    updates = dict(samples=3, forced_tool_diagnostic=True,
                   tool_checks={"conversations": [conversation_fixture()], "fixtures": [weather]})
    report, endpoint = execute(monkeypatch, lambda payload, n: "conversation_success", **updates)
    check = tools_check(report)
    assert check.status == "pass", check.summary
    with ScriptedEndpoint(None) as unused:
        planned = config(unused, **updates)
    # 2 modes x 3 attempts x (2 conversation turns + 1 response), then one forced request per mode.
    assert next(item for item in request_plan(planned)["rows"] if item["id"] == "tools")["requests_per_target"] == 20
    assert sum(item["planned"] for item in planned_conditions(planned) if item["check_id"] == "tools") == 20
    assert len(endpoint.tool_requests) == len(check.evidence_ids) == 20
    records = [record for record in workload_records(report.requests) if "tools" in record.check_ids]
    one_round = [("conversation", False), ("conversation", False), ("conversation", True), ("conversation", True),
                 ("automatic", False), ("automatic", True)]
    assert [(record.workload["selection"], record.stream) for record in records] == [
        *one_round * 3, ("forced diagnostic", False), ("forced diagnostic", True)]
    sessions = check.metrics["conversations"]
    assert len({session["session_id"] for session in sessions}) == len(sessions) == 6
    assert all(counts(item) == {"passed": 3} for item in check.metrics["attempts"])
    assert len(check.metrics["attempts"]) == 4
    assert {item["planned"] for item in aggregate_conditions(report) if item["check_id"] == "tools"} == {6, 3, 1}


def test_request_budget_leaves_attempts_unfinished_and_names_the_budget(monkeypatch):
    report, endpoint = execute(monkeypatch, lambda payload, n: "healthy", max_requests=5)
    check = tools_check(report)
    assert len(endpoint.tool_requests) == 5
    assert check.status == "inconclusive"
    assert counts(row(check, "complete")) == {"passed": 3, "unfinished": 3}
    assert counts(row(check, "stream")) == {"passed": 2, "unfinished": 4}
    assert check.metrics["reason_code"] == "unfinished"
    assert check.reasons[0].code == "budget_limited"
    assert check.reasons[0].params["minimum"] >= 12
    assert "Request budget reached" in shown(check) and "tool parser" not in shown(check)
    assert condition(report, "tools_auto_complete")["reason"] == "request budget reached"


@pytest.mark.parametrize("answer, case", [
    ("healthy", {}),
    # Five requests end inside the third conversation, whose condition says only that later turns were skipped.
    ("conversation_success", {"samples": 3, "tool_checks": {"conversations": [conversation_fixture()]}}),
], ids=["single", "conversation"])
@pytest.mark.parametrize("second, delay, limits, abort", [
    # The other target gives up early, so the run as a whole never reaches its request budget.
    ("rejects", 0, {}, None),
    # The run stops for another reason after this target used up its share.
    ("slow", 30, {"max_duration_seconds": 40}, "maximum run duration reached"),
    ("intermittent", 0, {"stop_after_errors": 1}, "error threshold reached"),
], ids=["gives-up", "deadline", "error-threshold"])
def test_target_that_uses_up_its_share_is_told_to_raise_the_budget(
        monkeypatch, answer, case, second, delay, limits, abort):
    def other_script(payload, n):
        return "http_error" if second == "rejects" or second == "intermittent" and n == 3 else answer

    async def body():
        with ScriptedEndpoint(lambda payload, n: answer) as first, \
                ScriptedEndpoint(other_script, lambda payload, n: delay) as other:
            return await run_suite(config(first, other, stream=False, max_requests=10,
                                          request_timeout_seconds=60, **case, **limits))

    report = run_virtual(monkeypatch, body())
    check = tools_check(report)
    assert report.abort_reason == abort
    assert sum(record.target == "local" for record in report.requests) == 5
    assert (check.status, check.reasons[0].code) == ("inconclusive", "budget_limited")
    assert "Request budget reached" in shown(check) and "tool parser" not in shown(check)


def test_user_stop_still_explains_a_target_that_had_used_up_its_share(monkeypatch):
    async def body():
        stop = asyncio.Event()
        with SimEndpoint() as first, SimEndpoint(response_delay=lambda payload: 4) as other:
            first.mode = other.mode = "healthy"
            asyncio.get_running_loop().call_later(3, stop.set)
            return await run_suite(config(first, other, checks=["correctness"], samples=12, max_requests=10),
                                   stop_event=stop)

    report = run_virtual(monkeypatch, body())
    assert "request budget reached" in {
        item["reason"] for item in report.observations["targets"]["local"]["conditions"]}
    check = next(check for check in report.checks if check.id == "correctness" and check.target == "local")
    assert (check.status, check.reasons[0].code) == ("inconclusive", "run_stopped_by_user")


@pytest.mark.parametrize("samples", [1, 3])
def test_cases_named_into_one_condition_add_up_their_plans(monkeypatch, samples):
    single = default_tool_fixture().model_dump() | {"fixture_id": "weather"}
    conversation = conversation_fixture() | {"fixture_id": "weather_auto"}
    report, endpoint = execute(monkeypatch, lambda payload, n: "conversation_success", stream=False, samples=samples,
                               tool_checks={"fixtures": [single], "conversations": [conversation]})
    assert condition(report, "tools_weather_auto_complete")["planned"] == len(endpoint.tool_requests) == 3 * samples


def test_schedule_drops_a_case_once_it_is_given_up():
    settings = RunConfig.model_validate({
        "targets": [{"name": "local", "url": "http://localhost:1", "model": "fake"}], "checks": ["tools"],
        "samples": 4, "forced_tool_diagnostic": True})
    given_up = set()
    sent = []
    for case in tool_schedule(settings, given_up):
        sent.append(case.scenario)
        if len(sent) in (1, 4):
            given_up.add(case.scenario)
    assert sent == ["tools_auto_complete", "tools_auto_stream", "tools_auto_stream", "tools_auto_stream",
                    "tools_forced_complete", "tools_forced_stream"]


def test_budget_that_only_cuts_the_forced_diagnostic_names_the_budget(monkeypatch):
    report, _ = execute(monkeypatch, lambda payload, n: "healthy", stream=False, samples=2, max_requests=2,
                        forced_tool_diagnostic=True)
    check = tools_check(report)
    assert check.status == "inconclusive"
    assert counts(row(check, "complete")) == {"passed": 2}
    assert check.reasons[0].code == "budget_limited"


def test_truncation_keeps_its_own_explanation_when_the_budget_also_ends(monkeypatch):
    report, _ = execute(monkeypatch, lambda payload, n: "conversation_truncated" if n == 2 else "conversation_success",
                        stream=False, samples=3, max_requests=4, tool_checks={"conversations": [conversation_fixture()]})
    check = tools_check(report)
    assert check.status == "inconclusive"
    assert counts(row(check, "complete")) == {"passed": 1, "unverified": 1, "unfinished": 1}
    assert "reason_code" not in check.metrics
    assert check.reasons[0].code == "tool_evaluation_unverified"
    assert check.reasons[0].params["conversation_reasons"] == ["truncated"]
    assert "Request budget reached" not in shown(check)


def test_exhausted_reasoning_keeps_the_output_cap_advice_when_the_budget_also_ends(monkeypatch):
    def reasoning_only(self, payload, mode):
        yield from self._json(200, {"model": payload["model"], "choices": [{
            "message": {"content": None, "reasoning_content": "Still thinking"}, "finish_reason": "length"}]})
    monkeypatch.setattr(_Scenario, "_tools", reasoning_only)
    report, _ = execute(monkeypatch, lambda payload, n: "healthy", stream=False, samples=3, max_requests=2)
    check = tools_check(report)
    assert check.status == "inconclusive"
    assert counts(row(check, "complete")) == {"unverified": 2, "unfinished": 1}
    assert "reason_code" not in check.metrics
    assert "max_output_tokens" in check.advice and "Request budget reached" not in check.advice


def test_history_limit_is_unverified_not_unfinished(monkeypatch):
    value = conversation_fixture()
    value["steps"][0]["expected_calls"][0]["result"]["padding"] = "x" * 1024
    report, endpoint = execute(monkeypatch, lambda payload, n: "conversation_success", stream=False, samples=2,
                               context_limit=512, tool_checks={"conversations": [value]})
    check = tools_check(report)
    assert len(endpoint.tool_requests) == 2
    assert check.status == "inconclusive"
    assert counts(row(check, "complete")) == {"unverified": 2}
    assert "reason_code" not in check.metrics
    assert condition(report, "tools_weather-result_complete")["reason"] == "dependent turns skipped"


@pytest.mark.parametrize("cause,code", [("user", "run_stopped_by_user"), ("deadline", "time_limited")])
def test_stop_during_an_attempt_is_unfinished(monkeypatch, cause, code):
    stop = asyncio.Event()

    def script(payload, n):
        if cause == "user" and n == 3:
            stop.set()
        return "healthy"
    report, _ = execute(monkeypatch, script, delay=lambda payload, n: 40 if n == 3 else 0, stop_event=stop,
                        stream=False, request_timeout_seconds=60, max_duration_seconds=30)
    check = tools_check(report)
    assert check.status == "inconclusive"
    assert counts(row(check, "complete")) == {"passed": 2, "unfinished": 4}
    assert check.metrics["reason_code"] == "unfinished"
    assert check.reasons[0].code == code


def test_rejecting_targets_send_each_case_once_and_do_not_abort_the_run(monkeypatch):
    async def body():
        script = lambda payload, n: "tool_rejection"  # noqa: E731
        with ScriptedEndpoint(script) as first, ScriptedEndpoint(script) as second, ScriptedEndpoint(script) as third:
            endpoints = first, second, third
            return await run_suite(config(*endpoints, stop_after_errors=10, tool_checks={
                "conversations": [conversation_fixture()],
                "fixtures": [choice_fixture("required").model_dump()], "modes": ["complete"]})), endpoints
    report, endpoints = run_virtual(monkeypatch, body())
    assert report.abort_reason is None
    for target, endpoint in zip(("local", "local1", "local2"), endpoints, strict=True):
        check = tools_check(report, target)
        assert len(endpoint.tool_requests) == 2
        assert check.status == "fail"
        single, conversation = row(check, "complete", "required"), row(check, "complete", "weather-result")
        assert single["not_repeated"] and conversation["not_repeated"]
        assert counts(single) == counts(conversation) == {"errored": 1, "unfinished": 5}
    conditions = [item for item in aggregate_conditions(report) if item["check_id"] == "tools"]
    assert len(conditions) == 6
    assert {item["reason"] for item in conditions} == {"not repeated after a request error"}
    lines = [line for _, section in attempt_lines(report) for _, line in section]
    assert len(lines) == 6
    assert all(line.endswith("0 of 6 passed · 1 request error · 5 not finished · not repeated after a request error")
               for line in lines)


@pytest.mark.parametrize("fixtures", [{}, {"conversations": [conversation_fixture()]}])
def test_hanging_tool_requests_do_not_cost_other_checks_their_results(monkeypatch, fixtures):
    report, endpoint = execute(monkeypatch, lambda payload, n: "healthy", delay=lambda payload, n: 60,
                               checks=["correctness", "json", "tools"], tool_checks=fixtures)
    assert len(endpoint.tool_requests) == 2
    assert {check.id: check.status for check in report.checks if check.id in {"correctness", "json"}} == {
        "correctness": "pass", "json": "pass"}
    assert report.abort_reason is None
    assert all(item["not_repeated"] for item in tools_check(report).metrics["attempts"])


def test_server_error_on_every_tool_request_leaves_the_next_target_tested(monkeypatch):
    fixtures = [choice_fixture("required").model_dump() | {"fixture_id": name} for name in ("one", "two")]

    async def body():
        with (ScriptedEndpoint(lambda payload, n: "http_error") as broken,
              ScriptedEndpoint(lambda payload, n: "tool_choice_honored") as healthy):
            return await run_suite(config(broken, healthy, tool_checks={"fixtures": fixtures}))
    report = run_virtual(monkeypatch, body())
    assert report.abort_reason is None
    assert (tools_check(report).status, tools_check(report, "local1").status) == ("fail", "pass")
    assert all(counts(item) == {"errored": 1, "unfinished": 5} for item in tools_check(report).metrics["attempts"])


@pytest.mark.parametrize("fixtures", [
    {"fixtures": [choice_fixture("required").model_dump() | {"fixture_id": name} for name in ("one", "two")]},
    {"conversations": [conversation_fixture() | {"fixture_id": name} for name in ("one", "two")]}])
def test_unprepared_tool_requests_leave_the_next_target_tested(monkeypatch, fixtures):
    build = httpx.AsyncClient.build_request

    async def body():
        with ScriptedEndpoint(lambda payload, n: "healthy") as broken, ScriptedEndpoint(
                lambda payload, n: "tool_choice_honored" if "fixtures" in fixtures else "conversation_success") as healthy:
            def build_request(self, method, url, **options):
                if str(url).startswith(broken.url) and "get_weather" in str(options):
                    raise ValueError("cannot prepare")
                return build(self, method, url, **options)
            monkeypatch.setattr(httpx.AsyncClient, "build_request", build_request)
            return await run_suite(config(broken, healthy, tool_checks=fixtures)), broken
    report, broken = run_virtual(monkeypatch, body())
    assert report.abort_reason is None
    assert broken.tool_requests == []
    assert sum(record.not_dispatched for record in report.requests) == 4
    assert (tools_check(report).status, tools_check(report, "local1").status) == ("inconclusive", "pass")
    assert all(counts(item) == {"unverified": 1, "unfinished": 5} and item["not_repeated"]
               for item in tools_check(report).metrics["attempts"])


def test_discovery_rejection_is_inconclusive_and_not_called_unfinished(monkeypatch):
    report, endpoint = execute(monkeypatch, lambda payload, n: "tool_rejection",
                               tool_checks={"fixtures": [choice_fixture("required", support="discover").model_dump()]})
    check = tools_check(report)
    assert [payload["stream"] for payload in endpoint.tool_requests] == [False, True]
    assert check.status == "inconclusive"
    assert check.reasons[0].code == "tool_evaluation_unverified"
    assert "reason_code" not in check.metrics
    assert all(counts(item) == {"unverified": 1, "unfinished": 5} and item["not_repeated"]
               for item in check.metrics["attempts"])


def test_error_after_an_answer_is_intermittent_and_keeps_repeating(monkeypatch):
    report, endpoint = execute(monkeypatch, lambda payload, n: (
        "tool_rejection" if payload["stream"] and n == 2 else "healthy"), samples=4)
    check = tools_check(report)
    assert Counter(payload["stream"] for payload in endpoint.tool_requests) == {False: 4, True: 4}
    assert counts(row(check, "complete")) == {"passed": 4}
    assert counts(row(check, "stream")) == {"passed": 3, "errored": 1}


def test_ci_markdown_keeps_the_failing_case_among_many(monkeypatch):
    fixtures = []
    for index in range(6):
        value = choice_fixture("required").model_dump()
        value["fixture_id"] = f"case-{index}"
        value["messages"] = [{"role": "user", "content": f"Question {index}"}]
        fixtures.append(value)
    report, _ = execute(monkeypatch, lambda payload, n: (
        "tool_choice_text" if payload["messages"][0]["content"] == "Question 5" and payload["stream"] and n == 2
        else "tool_choice_honored"), samples=2, tool_checks={"fixtures": fixtures})
    assert len(tools_check(report).metrics["attempts"]) == 12
    text = "\n".join(_md_lines(build_run_summary(report)))
    section = text.split("### Tool-call attempts", 1)[1].split("###", 1)[0]
    assert "Case 5 tool calls · required · streaming: 1 of 2 passed · 1 wrong" in section.split("\n- ")[1]
    assert "2 more in" in section


def test_check_override_beats_the_global_sample_count(monkeypatch):
    updates = {"samples": 5, "test_options": {"tools": {"samples": 2}}, "stream": False}
    report, endpoint = execute(monkeypatch, lambda payload, n: "healthy", **updates)
    assert len(endpoint.tool_requests) == 2
    assert row(tools_check(report), "complete")["planned"] == 2
    assert report.manifest["effective_checks"]["tools"]["samples"] == 2


def test_targets_keep_separate_attempts(monkeypatch):
    async def body():
        with (ScriptedEndpoint(lambda payload, n: "healthy") as good,
              ScriptedEndpoint(lambda payload, n: "tool_wrong" if n == 3 else "healthy") as bad):
            return await run_suite(config(good, bad, stream=False, samples=3))
    report = run_virtual(monkeypatch, body())
    good, bad = tools_check(report), tools_check(report, "local1")
    assert (good.status, bad.status) == ("pass", "fail")
    assert counts(row(good, "complete")) == {"passed": 3}
    assert counts(row(bad, "complete")) == {"passed": 2, "wrong": 1}
    assert not set(good.evidence_ids) & set(bad.evidence_ids)


def test_partly_run_conversation_condition_is_not_passed(monkeypatch):
    # Two complete sessions pass; the third never starts.
    report, _ = execute(monkeypatch, lambda payload, n: "conversation_success", stream=False, samples=3, max_requests=4,
                        tool_checks={"conversations": [conversation_fixture()]})
    check = tools_check(report)
    assert [session["status"] for session in check.metrics["conversations"]] == ["pass", "pass"]
    assert counts(row(check, "complete")) == {"passed": 2, "unfinished": 1}
    assert condition(report, "tools_weather-result_complete")["status"] == "inconclusive"
    assert check.reasons[0].code == "budget_limited"


@pytest.mark.parametrize("cause", ["timeout", "history_limit", "budget", "pass"])
def test_saved_sessions_alone_keep_their_condition_verdict(monkeypatch, cause):
    value = conversation_fixture()
    if cause == "history_limit":
        value["steps"][0]["expected_calls"][0]["result"]["padding"] = "x" * 1024
    options = {"timeout": {}, "history_limit": {"context_limit": 512}, "budget": {"max_requests": 3}, "pass": {}}[cause]
    report, _ = execute(monkeypatch, lambda payload, n: "conversation_success",
                        delay=lambda payload, n: 60 if cause == "timeout" else 0,
                        samples=1, tool_checks={"conversations": [value]}, **options)
    # Three requests complete the first session and cut the second.
    expected = {"pass": {"passed"}, "budget": {"passed", "inconclusive"}}.get(cause, {"inconclusive"})

    def verdicts():
        return {condition(report, f"tools_weather-result_{mode}")["status"] for mode in ("complete", "stream")}
    assert verdicts() == expected
    del tools_check(report).metrics["attempts"]
    assert verdicts() == expected


def test_duplicate_attempts_cannot_stand_in_for_a_missing_case():
    configured = RunConfig.model_validate({
        "targets": [{"name": "local", "url": "http://localhost/v1", "model": "fake"}], "checks": ["tools"], "samples": 2})
    fixture_id = default_tool_fixture().fixture_id
    records = [RequestRecord(id=str(index), target="local", fixture_id="tools", scenario="tools", check_ids=["tools"],
                             started_at="", status="completed", valid=True, score=True,
                             workload={"selection": "automatic", "mode": mode, "tool_fixture_id": fixture_id})
               for index, mode in enumerate(["complete"] * 3 + ["stream"])]
    metrics = {}
    status, _, reason = _evaluate_tools(records, [], configured, metrics)
    assert (status, reason.code) == ("inconclusive", "tool_coverage_incomplete")
    assert metrics["missing_cases"] == [{"fixture_id": fixture_id, "mode": "stream"}]
    assert [(item["mode"], item["passed"], item["unfinished"]) for item in metrics["attempts"]] == [
        ("stream", 1, 1), ("complete", 3, 0)]


@pytest.mark.realtime(reason="runs the browser code in a real Node process")
def test_run_page_lists_attempts_and_uses_them_for_conversation_conditions():
    from tests.test_ux_results import run_render_checks

    rows = [{"condition_id": "tools_trip_complete", "name": "<b>Trip</b> conversation", "kind": "conversation",
             "fixture_id": "trip", "mode": "complete", "planned": 6, "passed": 1, "wrong": 0, "errored": 1,
             "unverified": 1, "unfinished": 3, "not_repeated": True, "status": "fail"},
            {"condition_id": "tools_other_complete", "name": "Other conversation", "kind": "conversation",
             "fixture_id": "other", "mode": "complete", "planned": 6, "passed": 1, "wrong": 0, "errored": 0,
             "unverified": 0, "unfinished": 5, "not_repeated": False, "status": "inconclusive"}]
    run_render_checks(f"const attempts={json.dumps(rows)};" + r"""
const tools=check('tools','fail',{metrics:{attempts,conversations:[
  {fixture_id:'trip',mode:'complete',status:'pass'},{fixture_id:'other',mode:'complete',status:'pass'}]}});
const markup=renderCheck(tools,report([tools]));
assert.match(markup,/&lt;b&gt;Trip&lt;\/b&gt; conversation<\/dt><dd>1 of 6 passed<\/dd><small>1 request error · 1 not verified · 3 not finished · not repeated after a request error<\/small>/);
assert.doesNotMatch(markup,/<b>Trip/);
const conditions=['trip','other'].map(id=>({target:'local',condition:{id:`tools_${id}_complete`,label:id,check:'tools'},
  planned:12,planned_kind:'upper_bound',started:2,completed:2,failed:0,status:'finished',request_statuses:{passed:2}}));
renderTests([],{conditions,report:report([tools])});
assert.deepEqual([...runViewState.conditionViews.values()].map(view=>view.status),['failed','inconclusive']);
const sessions=check('tools','inconclusive',{metrics:{conversations:[
  {fixture_id:'trip',mode:'complete',status:'inconclusive'},{fixture_id:'other',mode:'complete',status:'pass'}]}});
renderTests([],{conditions:conditions.map(item=>({...item,failed:1,request_statuses:{failed:1,passed:1}})),report:report([sessions])});
assert.deepEqual([...runViewState.conditionViews.values()].map(view=>view.status),['inconclusive','passed']);
""")


@pytest.mark.realtime(reason="runs the browser code in a real Node process")
def test_setup_card_and_help_describe_attempts():
    from tests.test_ux_catalogue import browser_logic

    browser_logic(r"""
const check=bootstrap.checks.find(check=>check.id==='tools');
assert(check.option_fields.includes('samples'));
assert.match(effectiveCheckSummary(check,config),/ · 6 attempts per case · /);
const changed=structuredClone(config);changed.test_options={tools:{samples:1}};
assert.match(effectiveCheckSummary(check,changed),/ · 1 attempt per case · /);
assert.match(renderTestCard(check,config),/Attempts per case/);
assert.match(checkFieldHelp(check,'samples'),/one wrong attempt fails the check/i);
assert.equal(checkFieldHint(check,changed,'samples'),'Custom · run default: 6 per case');
""")
