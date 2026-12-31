"""An operator can choose the first inference request after a cold-start restart (issue 365)."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from giraffe import runner, states
from giraffe.ci_output import write_summary_md
from giraffe.cli_parser import configuration, parser
from giraffe.dataset_import import try_example_config
from giraffe.first_request import first_request_lines
from giraffe.invocation import cli_invocation
from giraffe.message_content import without_pack_images
from giraffe.models import ConfigDraft, RequestRecord, RunConfig
from giraffe.planning import request_plan
from giraffe.reporting import compare_baseline, write_report
from giraffe.request_outcome import request_outcome
from giraffe.request_pack import JUDGING_NOTICE, pack_preview, pack_specs, restart_first_spec
from giraffe.run_wire import api_report
from giraffe.web import create_app
from tests.test_gateway_attribution_review import restart_hook
from tests.test_image_questions import CANARY, IMAGE, OMITTED, data_url
from tests.test_server_error_message import mock_http
from tests.test_ui_question_navigation import navigation_browser
from tests.test_ux_catalogue import browser_logic
from tests.test_ux_results import run_render_checks
from tests.virtual_clock import run_virtual

BUILTIN = "The box label is K7P4. Reply with the box label only."
QUESTION = "What is the capital of France?"
TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}]
PACK = {"version": 1, "cases": [
    {"fixture_id": "capital", "messages": [{"role": "system", "content": "Be brief."},
                                           {"role": "user", "content": QUESTION}],
     "scorer": "contains", "expected": "PARIS", "max_tokens": 33, "options": {"temperature": .3}, "tools": TOOLS},
    {"fixture_id": "other", "messages": [{"role": "user", "content": "Say ok."}], "scorer": "none"},
]}
TARGET = {"name": "local", "url": "http://server", "model": "m", "restart_command": ["restart-hook"]}


def configured(**overrides):
    return RunConfig(**({
        "targets": [TARGET], "checks": ["access", "correctness"], "request_source": "request_pack",
        "request_pack": PACK, "restart_target": "local", "restart_first_case": "capital",
        "request_options": {"seed": 7}, "request_timeout_seconds": 20, "readiness_timeout_seconds": 60,
        "metrics": False, "samples": 1, "max_duration_seconds": 600} | overrides))


def stream(*deltas, finish="stop"):
    chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]} for delta in deltas]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                   "usage": {"prompt_tokens": 5, "completion_tokens": 3}})
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def answer(body, text="Paris."):
    if body["stream"]:
        return stream({"content": text})
    return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


class Server:
    """Answers the first requests with ``first`` replies, then normally; ``wire`` is every inference sent."""

    def __init__(self, monkeypatch, *first, loaded=None):
        self.wire, self.first, self.loaded = [], list(first), loaded
        restart_hook(monkeypatch)
        mock_http(monkeypatch, self.respond)

    async def respond(self, request):
        if request.method == "GET":
            if request.url.path == "/api/ps" and self.loaded is not None:
                return httpx.Response(200, json={"models": [{"model": name} for name in self.loaded]})
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "m"}]})
            return httpx.Response(404)
        body = json.loads(request.content)
        self.wire.append(body)
        reply = self.first.pop(0) if self.first else answer
        if isinstance(reply, (int, float)) and reply < 100:
            await asyncio.sleep(reply)
            reply = answer
        return reply(body) if callable(reply) else httpx.Response(reply, json={"error": {"message": "loading"}})


def run(monkeypatch, config):
    report = run_virtual(monkeypatch, runner.run_suite(config))
    return report, report.observations["targets"]["local"], first_request_lines(report).get("local")


def markdown(report, tmp_path):
    write_summary_md(report, tmp_path / "summary.md")
    return (tmp_path / "summary.md").read_text()


def prompt(body):
    return body["messages"][-1]["content"]


def test_the_chosen_question_is_the_first_inference_on_the_wire(monkeypatch):
    server = Server(monkeypatch, 4)
    report, observed, lines = run(monkeypatch, configured())
    assert server.wire[0] == {
        "model": "m", "messages": PACK["cases"][0]["messages"], "stream": True, "max_tokens": 33, "n": 1,
        "temperature": .3, "seed": 7, "tools": TOOLS, "stream_options": {"include_usage": True}}
    assert BUILTIN not in map(prompt, server.wire)
    first = report.requests[0]
    assert (first.scenario, first.check_ids) == (states.SETUP_PROBE_READINESS, ["access"])
    assert observed["readiness_requests"] == [first.id]
    assert report.observations["request_counts"]["budget_exempt_by_reason"] == {"restart_readiness": 1}
    assert lines == [
        "Question: capital", "Model before the first attempt: unknown whether it was loaded.",
        "First attempt: answered. First visible answer after 4 s; complete after 4 s.",
        "Restart to ready: 4 s, including the restart command, readiness polls and the attempts above."]


@pytest.mark.parametrize("checks", [["load"], ["access"], ["json"]])
def test_nothing_precedes_it_whatever_is_selected(monkeypatch, checks):
    server = Server(monkeypatch)
    report, _, lines = run(monkeypatch, configured(checks=checks, max_requests=20))
    assert prompt(server.wire[0]) == QUESTION and server.wire[0]["max_tokens"] == 33
    assert lines[0] == "Question: capital"
    assert report.requests[0].scenario == states.SETUP_PROBE_READINESS


def test_it_follows_the_restart_when_an_earlier_target_shares_the_server(monkeypatch):
    server = Server(monkeypatch)
    hooks = []
    actual = runner._restart

    async def hook(run, target):
        result = await actual(run, target)
        if target.name == "local":
            hooks.append(len(server.wire))
        return result
    monkeypatch.setattr(runner, "_restart", hook)
    run(monkeypatch, configured(targets=[TARGET | {"name": "earlier"}, TARGET]))
    assert hooks[0] > 0 and prompt(server.wire[hooks[0]]) == QUESTION


def test_default_mode_keeps_one_built_in_attempt_and_no_new_report_text(monkeypatch, tmp_path):
    server = Server(monkeypatch, 503)
    report, observed, lines = run(monkeypatch, configured(restart_first_case=None))
    assert [prompt(body) for body in server.wire] == [BUILTIN]
    assert observed["restart"]["status"] == states.RESTART_BLOCKED
    assert "first_request" not in observed["restart"]
    assert lines is None and "first_request" not in api_report(report)
    assert "First request after restart" not in markdown(report, tmp_path)


@pytest.mark.parametrize(("failure", "outcome"), [
    (30, "timed out after 20 s."), (503, "failed after 0 ms (Server rejected the request: HTTP 503)."),
    (429, "failed after 0 ms (HTTP 429).")])
def test_a_failed_first_attempt_stays_visible_and_the_next_is_a_retry(monkeypatch, failure, outcome):
    server = Server(monkeypatch, failure)
    report, observed, lines = run(monkeypatch, configured())
    assert server.wire[0] == server.wire[1] and prompt(server.wire[0]) == QUESTION
    assert observed["restart"]["status"] == states.RESTART_READY
    assert len(observed["readiness_requests"]) == 2
    failed, retried = lines[2:4]
    assert failed.startswith("First attempt: ") and failed.removeprefix("First attempt: ").split(" (")[0] == \
        outcome.split(" (")[0]
    assert retried.startswith("Retry: answered. First visible answer after ")
    # The failed attempt is evidence about the restart, not about a check.
    assert [record.check_ids for record in report.requests[:2]] == [[], ["access"]]
    assert next(check for check in report.checks if check.id == "access").status == "pass"


def test_two_failures_block_the_restart_and_both_are_shown(monkeypatch):
    server = Server(monkeypatch, 503, 503)
    _, observed, lines = run(monkeypatch, configured())
    assert len(server.wire) == 2
    assert observed["restart"]["status"] == states.RESTART_BLOCKED
    assert [line.split(":")[0] for line in lines] == [
        "Question", "Model before the first attempt", "First attempt", "Retry", "Restart to giving up"]


def test_a_rejected_question_is_not_sent_again(monkeypatch):
    server = Server(monkeypatch, 400)
    _, observed, lines = run(monkeypatch, configured())
    assert len(server.wire) == 1 and observed["restart"]["status"] == states.RESTART_BLOCKED
    assert "HTTP 400" in lines[2]


def test_a_cut_by_the_readiness_limit_reads_as_a_timeout(monkeypatch):
    server = Server(monkeypatch, 30)
    _, observed, lines = run(monkeypatch, configured(readiness_timeout_seconds=5))
    assert len(server.wire) == 1 and observed["restart"]["status"] == states.RESTART_BLOCKED
    assert lines[2] == "First attempt: timed out after 5 s, when readiness_timeout_seconds ran out."


def test_a_reply_that_spends_its_cap_on_reasoning_proves_the_server_ready(monkeypatch):
    server = Server(monkeypatch, lambda body: stream({"reasoning_content": "Hmm"}, finish="length"))
    _, observed, lines = run(monkeypatch, configured())
    assert observed["restart"]["status"] == states.RESTART_READY
    assert len(observed["readiness_requests"]) == 1 and len(server.wire) > 1
    assert lines[2] == "First attempt: no visible answer: reasoning used the whole output cap after 0 ms."


@pytest.mark.parametrize(("settings", "reply", "why"), [
    ({"stream": False}, answer, "streaming is off"),
    ({}, lambda body: stream({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                              "function": {"name": "lookup", "arguments": "{}"}}]},
                             finish="tool_calls"), "the reply was a tool call")])
def test_no_visible_answer_time_is_claimed_when_none_was_seen(monkeypatch, settings, reply, why):
    Server(monkeypatch, reply)
    _, _, lines = run(monkeypatch, configured(**settings))
    assert lines[2] == f"First attempt: answered. First visible answer not observed ({why}); complete after 0 ms."


@pytest.mark.parametrize(("discovery", "loaded", "claim"), [
    ("ollama", [], "not loaded, according to the server"),
    ("ollama", ["m:latest"], "already loaded, according to the server"),
    ("ollama", None, "unknown whether it was loaded"), ("none", [], "unknown whether it was loaded")])
def test_the_model_state_is_claimed_only_from_the_server_report(monkeypatch, discovery, loaded, claim):
    Server(monkeypatch, 4, loaded=loaded)
    target = TARGET | {"deployment": {"discovery": discovery}}
    _, _, lines = run(monkeypatch, configured(targets=[target]))
    assert lines[1] == f"Model before the first attempt: {claim}."


def test_the_model_state_is_read_after_the_restart_not_before_it(monkeypatch):
    server = Server(monkeypatch, loaded=["m:latest"])
    actual = runner._restart

    async def unloading_hook(run, target):
        result = await actual(run, target)
        server.loaded = []
        return result
    monkeypatch.setattr(runner, "_restart", unloading_hook)
    _, _, lines = run(monkeypatch, configured(targets=[TARGET | {"deployment": {"discovery": "ollama"}}]))
    assert lines[1] == "Model before the first attempt: not loaded, according to the server."


def test_it_is_never_scored_judged_or_counted_with_the_saved_questions(monkeypatch):
    Server(monkeypatch, lambda body: answer(body, "Wrong."), lambda body: answer(body, "1"),
           *[lambda body: answer(body, "PARIS")] * 20)
    report, _, _ = run(monkeypatch, configured())
    first = report.requests[0]
    assert first.workload["case_id"] == "capital" and first.score is None
    correctness = next(check for check in report.checks if check.id == "correctness")
    assert first.id not in correctness.evidence_ids
    assert correctness.metrics["request_pack"]["cases"][0]["quiet"]["offered"] == 1


def test_a_question_id_that_mimics_another_ones_request_id_is_not_judged_as_it(monkeypatch):
    # Question IDs are free text: the scored request of "other" is "pack:other", which is also a valid question ID.
    from giraffe.judging import judge_records
    pack = {"version": 1, "cases": [
        {"fixture_id": "pack:other", "messages": [{"role": "user", "content": "Say hi."}], "scorer": "none"},
        {"fixture_id": "other", "messages": [{"role": "user", "content": QUESTION}], "scorer": "judge",
         "expected": "Paris"}]}
    config = configured(request_pack=pack, restart_first_case="pack:other",
                        judging={"judges": [{"name": "judge", "url": "http://judge", "model": "j"}]})
    record = RequestRecord(id="r", target="local", fixture_id=restart_first_spec(config).fixture_id,
                           scenario=states.SETUP_PROBE_READINESS, check_ids=["access"], status="completed", valid=True,
                           started_at="2026-12-27T00:00:00Z", output="hi", finish_reason="stop")
    summary = asyncio.run(judge_records(config, [record], pack_specs(config)))
    assert (summary["eligible_requests"], summary["judge_calls_total"], record.judgement) == (0, 0, None)


def test_settings_of_a_check_that_is_not_selected_do_not_apply(monkeypatch):
    settings = {"request_pack": {"version": 1, "cases": [PACK["cases"][1]]}, "restart_first_case": "other",
                "max_output_tokens": 128, "test_options": {
                    "correctness": {"request_timeout_seconds": 1, "max_output_tokens": 2}}}
    server = Server(monkeypatch, 3)
    _, observed, lines = run(monkeypatch, configured(checks=["access"], **settings))
    assert server.wire[0]["max_tokens"] == 128 and len(observed["readiness_requests"]) == 1
    assert lines[2].startswith("First attempt: answered. First visible answer after 3 s")


@pytest.mark.parametrize(("status", "retried"), [
    (200, True), (202, True), (401, False), (422, False), (503, True)])
@pytest.mark.parametrize("failure", ["timeout", "disconnect"])
@pytest.mark.parametrize("streaming", [True, False])
def test_the_status_decides_the_retry_when_the_body_breaks_off(monkeypatch, status, retried, failure, streaming):
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"{"
            if failure == "timeout":
                await asyncio.sleep(1000)
            raise httpx.ReadError("gone")
    server = Server(monkeypatch, lambda body: httpx.Response(status, stream=Body()))
    _, observed, lines = run(monkeypatch, configured(stream=streaming))
    assert (len(server.wire) > 1) == retried
    assert observed["restart"]["status"] == (states.RESTART_READY if retried else states.RESTART_BLOCKED)
    assert lines[3].startswith("Retry: answered." if retried else "Restart to giving up")
    # The report says why a cut-off rejection was not sent again; a 2xx reply had no error status to name.
    assert lines[2].endswith(f" The server had replied HTTP {status}.") == (status >= 300)


def test_which_verdicts_the_first_request_reaches(monkeypatch):
    checks = {"checks": ["access", "serving", "first_output"], "limits": {"first_output_ms": 100}, "samples": 5}

    def verdicts(report):
        return {check.id: check for check in report.checks}
    with monkeypatch.context() as patch:
        Server(patch, 4)
        slow, _, _ = run(patch, configured(**checks))
    result = verdicts(slow)
    first = slow.requests[0].id
    assert first in result["access"].evidence_ids and first in result["serving"].evidence_ids
    # Judged on the later requests alone: a slow first request is reported, not failed.
    assert result["first_output"].status == "pass" and result["first_output"].metrics["first_output_p95_ms"] < 100
    with monkeypatch.context() as patch:
        Server(patch, lambda body: stream({"reasoning_content": "Hmm"}, finish="length"))
        capped, _, _ = run(patch, configured(**checks))
    assert {name: verdicts(capped)[name].status for name in checks["checks"]} == {
        "access": "pass", "serving": "inconclusive", "first_output": "pass"}


def test_every_report_surface_carries_the_same_lines(monkeypatch, tmp_path):
    Server(monkeypatch, 503)
    report, _, lines = run(monkeypatch, configured())
    assert api_report(report)["first_request"] == {"title": "First request after restart", "targets": {"local": lines}}
    text = markdown(report, tmp_path)
    assert "First request after restart" in text and "Retry: answered." in text


def test_a_stop_before_the_request_reads_as_not_sent(monkeypatch):
    server = Server(monkeypatch)
    restart_hook(monkeypatch, status=3)
    _, _, lines = run(monkeypatch, configured())
    assert not server.wire
    assert lines[-1] == "First attempt: not sent. Restart hook exited with status 3."


def test_the_first_question_changes_the_traffic_a_baseline_is_matched_on(monkeypatch):
    from giraffe.reporting import _request_traffic_comparison
    reports = []
    for case in ("capital", "other", "capital"):
        with monkeypatch.context() as patch:
            Server(patch)
            reports.append(run(patch, configured(restart_first_case=case))[0])
    configs = [report.manifest["config"] for report in reports]

    def controls(report):
        return [record for record in report.requests if record.scenario == "pack_control"]

    def differences(index):
        reason = _request_traffic_comparison(reports[0], reports[index], configs[0], configs[index], "local")
        return {reason(new, old) for new, old in zip(controls(reports[0]), controls(reports[index]), strict=True)}
    assert differences(2) == {None} and None not in differences(1)


@pytest.mark.parametrize(("edit", "status"), [
    ({}, "fail"), ({"messages": [{"role": "user", "content": "Explain 2+2"}]}, "inconclusive"),
    ({"options": {"temperature": .9}}, "inconclusive")])
def test_only_the_same_question_and_options_are_compared_with_a_baseline(monkeypatch, edit, status):
    def measured(changes, *first):
        case = {"fixture_id": "sum", "messages": [{"role": "user", "content": "Compute 2+2"}], "scorer": "none"}
        with monkeypatch.context() as patch:
            Server(patch, *first)
            return run(patch, configured(checks=["access"], restart_first_case="sum", max_output_tokens=128,
                                         request_pack={"version": 1, "cases": [case | changes]}))[0]
    unanswered = measured(edit, lambda body: stream({"reasoning_content": "Hmm"}, finish="length"))
    compared = compare_baseline(unanswered, measured({})).baseline
    assert compared["status"] == status
    different = [row["reason"] for row in compared["targets"][0]["comparisons"] if row["metric"] == "request_shapes"]
    assert different == ([] if not edit else [
        "The first request after the restart sent a different question or different options."])


@pytest.mark.parametrize("checks", [["access", "serving"], ["access", "serving", "correctness"]])
def test_the_plan_report_and_advice_name_the_limits_that_were_sent(monkeypatch, checks):
    config = configured(
        checks=checks, samples=5, restart_first_case="other", max_output_tokens=128,
        test_options={"access": {"request_timeout_seconds": 3}, "serving": {"max_output_tokens": 32}})
    server = Server(monkeypatch, lambda body: stream({"reasoning_content": "Hmm"}, finish="length"))
    report, _, _ = run(monkeypatch, config)
    sent = {"case_id": "other", "max_output_tokens": server.wire[0]["max_tokens"],
            "request_timeout_seconds": report.requests[0].request_timeout_seconds}
    assert sent == {"case_id": "other", "max_output_tokens": 128, "request_timeout_seconds": 20}
    plan = request_plan(config)
    assert plan["restart_first_request_settings"] == report.manifest["effective_restart_first"] == sent
    # The built-in request is not sent, so its limits are not reported either.
    assert "initial_request_settings" not in plan and "effective_initial" not in report.manifest
    serving = next(check for check in report.checks if check.id == "serving")
    assert "raise max_output_tokens " in serving.summary and "above 128" in serving.summary


def test_advice_ignores_good_answers_that_ended_at_their_own_cap(monkeypatch):
    config = configured(checks=["access", "serving"], samples=5, restart_first_case="other", max_output_tokens=128,
                        test_options={"serving": {"max_output_tokens": 32}})

    def exhausted(body):
        return stream({"reasoning_content": "Hmm"}, finish="length")

    def complete(body):
        return stream({"content": "K7P4"}, finish="length")

    def summary(*replies):
        with monkeypatch.context() as patch:
            Server(patch, *replies)
            report, _, _ = run(patch, config)
        assert any(record.finish_reason == "length" and record.requested_max_tokens == 32 for record in report.requests)
        return next(check for check in report.checks if check.id == "serving").summary
    first = summary(exhausted, *[complete] * 6)
    assert "raise max_output_tokens " in first and "above 128" in first
    # When a warm request is the one that ran out, its own setting is named.
    assert "raise test_options.serving.max_output_tokens above 32" in summary(answer, answer, exhausted, *[complete] * 4)


def test_advice_names_the_setting_of_every_request_that_ran_out(monkeypatch):
    def summary(config, *exhausted):
        def reply(body):
            if body["max_tokens"] in exhausted:
                return stream({"reasoning_content": "Hmm"}, finish="length")
            return answer(body, "K7P4")
        with monkeypatch.context() as patch:
            Server(patch, *[reply] * 40)
            report, _, _ = run(patch, config)
        assert {record.requested_max_tokens for record in report.requests
                if request_outcome(record) == "budget_exhausted"} == set(exhausted)
        return next(check for check in report.checks if check.id == "serving").summary

    for extra in ("json", "generation"):
        config = configured(checks=["access", "serving", extra], samples=5, restart_first_case="other", max_output_tokens=128,
                            test_options={"serving": {"max_output_tokens": 32}, extra: {"max_output_tokens": 96}})
        text = summary(config, 128, 96)
        assert "raise max_output_tokens (" in text and "above 128" in text
        assert f"test_options.{extra}.max_output_tokens above 96 " in text and "serving.max_output_tokens" not in text
        assert "test_options.serving.max_output_tokens above 32 " in summary(config, 128, 32)
        assert f"raise test_options.{extra}.max_output_tokens above 96 " in summary(config, 96)
    # A question with a limit of its own is named by that limit, once, though it also runs in its own check.
    first, second = ({"fixture_id": name, "messages": [{"role": "user", "content": name}], "scorer": "contains",
                      "expected": "K7P4", "max_tokens": cap} for name, cap in (("one", 48), ("two", 64)))
    config = configured(checks=["access", "serving", "correctness"], samples=5, restart_first_case="one",
                        request_pack={"version": 1, "cases": [first, second]}, max_output_tokens=128,
                        test_options={"serving": {"max_output_tokens": 32}})
    text = summary(config, 48, 64)
    assert text.count("request_pack.cases.0.max_tokens above 48 ") == 1 and "request_pack.cases.1" not in text.split("; ")[0]
    assert "; for the other requests, raise request_pack.cases.1.max_tokens above 64 " in text
    assert "for the other requests" not in summary(config, 48)


def test_built_in_limits_are_reported_whenever_the_built_in_request_is_sent():
    for config in (configured(restart_first_case=None),
                   configured(targets=[TARGET, TARGET | {"name": "second", "restart_command": None}])):
        assert request_plan(config)["initial_request_settings"] == config.effective_initial()
    assert "restart_first_request_settings" not in request_plan(configured(restart_first_case=None))


def test_a_choice_that_waits_for_a_restart_does_not_block_overlapping_targets():
    several = {"targets": [TARGET, TARGET | {"name": "second"}], "overlap_models": True}
    assert configured(restart_target=None, **several).restart_first_case == "capital"
    with pytest.raises(ValidationError, match="one after another"):
        configured(**several)


@pytest.mark.parametrize("path", ["/api/runs", "/api/config/cli", "/api/config/preview"])
def test_the_web_api_checks_the_configuration_with_its_restart_applied(tmp_path, path):
    config = configured(targets=[TARGET, TARGET | {"name": "second"}], overlap_models=True, restart_target=None)
    client = TestClient(create_app(tmp_path, allow_restart_command=True), base_url="http://localhost")
    body = {"config": config.model_dump(mode="json"), "mode": "cold-start", "restart_target": "local"}
    if path.endswith("preview"):
        body = body["config"] | {"restart_target": "local"}
    response = client.post(path, json=body)
    assert response.status_code == 422 and "one after another" in response.text
    assert not list(tmp_path.glob("*/.web.json"))


def test_settings_that_cannot_work_are_refused():
    with pytest.raises(ValidationError, match="none has the ID 'missing'"):
        configured(restart_first_case="missing")
    with pytest.raises(ValidationError, match="none has the ID 'capital'"):
        configured(request_source="builtin")
    with pytest.raises(ValidationError, match="overlap_models"):
        configured(targets=[TARGET, TARGET | {"name": "two"}], overlap_models=True)
    draft = ConfigDraft.model_validate(configured().model_dump(mode="json"))
    trial = try_example_config(draft, "other", "local")
    assert trial.restart_first_case is None


def test_the_command_line_offers_it_and_records_it(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(configured(restart_target=None, restart_first_case=None).model_dump(mode="json")))
    argv = ["cold-start", "--config", str(path), "--restart", "local", "--first-case", "capital"]
    assert configuration(parser().parse_args(argv)).restart_first_case == "capital"
    assert cli_invocation(argv)["argv"][-2:] == ["--first-case", "capital"]
    with pytest.raises(SystemExit):
        parser().parse_args(["run", "--config", str(path), "--first-case", "capital"])


def test_the_plan_names_the_question_and_does_not_call_its_dataset_unused():
    config = configured(checks=["access"], max_output_tokens=100, context_limit=128,
                        request_pack={"version": 1, "cases": [PACK["cases"][0] | {"max_tokens": 128}]})
    plan = request_plan(config)
    row = next(row for row in plan["rows"] if row["id"] == "restart_readiness")
    assert "your question capital as the first request" in row["summary"]
    warnings = " ".join([*plan["warnings"], *pack_preview(config)["warnings"]])
    assert "inactive" not in warnings
    assert "First request after restart: request_pack.cases.0.max_tokens=128 leaves no room" in warnings
    unused = configured(checks=["access"], restart_first_case=None)
    assert any("inactive" in warning for warning in request_plan(unused)["warnings"])


def test_the_plan_warns_about_the_built_in_request_only_when_it_is_sent():
    def warned(**overrides):
        warnings = request_plan(configured(**{"checks": ["access"], "max_output_tokens": 128, "context_limit": 128}
                                           | overrides))
        return any("max_output_tokens=128 leaves no room" in warning for warning in warnings["warnings"])
    assert warned(restart_first_case=None)
    assert not warned()  # The question's own limit of 33 is what is sent.
    assert warned(targets=[TARGET, TARGET | {"name": "second", "restart_command": None}])
    # Warm requests still use the built-in limits after the chosen question.
    assert warned(checks=["serving"]) and warned(checks=["first_output"])


def image_pack(data=IMAGE):
    parts = [{"type": "text", "text": "Which fruit?"}, {"type": "image_url", "image_url": {"url": data_url(data), "detail": "low"}}]
    return {"version": 1, "cases": [
        {"fixture_id": "fruit", "messages": [{"role": "user", "content": parts}], "scorer": "contains", "expected": "apple"},
        PACK["cases"][1]]}


@pytest.mark.parametrize("checks", [["access"], ["access", "correctness"]])
@pytest.mark.parametrize("failure", [503, 30])
def test_an_image_question_is_sent_unchanged_and_saved_without_its_image(monkeypatch, tmp_path, checks, failure):
    pack = image_pack()
    server = Server(monkeypatch, failure, lambda body: answer(body, f"An apple. {data_url()}"))
    report, observed, lines = run(monkeypatch, configured(
        checks=checks, request_pack=pack, restart_first_case="fruit", retention="all"))
    # The same bytes both times, even when no selected check uses the saved questions.
    assert [body["messages"] for body in server.wire[:2]] == [pack["cases"][0]["messages"]] * 2
    assert observed["restart"]["status"] == states.RESTART_READY and len(observed["readiness_requests"]) == 2
    assert lines[0] == "Question: fruit" and lines[3].startswith("Retry: answered. First visible answer after ")
    assert OMITTED in str(report.requests[1].evaluation) and "[image data omitted " in report.requests[1].output
    markdown(report, tmp_path)
    write_report(report, tmp_path)
    saved = {path.name: path.read_text() for path in tmp_path.rglob("*") if path.is_file()}
    assert {"report.json", "summary.md"} <= set(saved) and not [name for name, text in saved.items() if CANARY in text]


@pytest.mark.parametrize("checks", [["access"], ["correctness"]])
def test_a_saved_image_question_needs_its_image_only_when_it_is_sent(checks):
    settings = {"checks": checks, "restart_first_case": "fruit",
                "request_pack": without_pack_images({"request_pack": image_pack()})["request_pack"]}
    with pytest.raises(ValidationError, match="does not keep image data"):
        configured(**settings)
    assert ConfigDraft.model_validate({"targets": [TARGET], "request_source": "request_pack", **settings})
    if checks == ["access"]:
        assert configured(**settings | {"restart_first_case": "other"})
        assert configured(**settings | {"restart_target": None})


def test_the_plan_says_the_first_request_includes_an_image():
    def noted(case):
        config = configured(checks=["access"], request_pack=image_pack(), restart_first_case=case)
        return any(warning.startswith("1 saved question includes images.") for warning in request_plan(config)["warnings"])
    assert noted("fruit") and not noted("other")


@pytest.mark.realtime(reason="runs the UI harness in a Node subprocess")
def test_the_request_preview_describes_an_image_question_sent_only_after_the_restart():
    config = configured(checks=["access"], request_pack=image_pack(), restart_first_case="fruit",
                        judging={"judges": [{"name": "judge", "url": "http://judge", "model": "j"}]})
    preview = pack_preview(config) | {"warnings": [JUDGING_NOTICE, "Another warning"]}
    browser_logic(f"const preview={json.dumps(preview)};state.config={config.model_dump_json()};" + r"""
state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,config:state.config,data:preview};
nodes['#request-pack-preview']={innerHTML:''};renderRequestPreview();
const markup=nodes['#request-pack-preview'].innerHTML;
assert.match(markup,/Only the first request after the restart uses this dataset\./);
assert.match(markup,/12 input characters · 1 image · weight/);
assert.match(markup,/Another warning/);assert.doesNotMatch(markup,/AI judging runs after target traffic/);
""")


# Every redraw and change event walks the whole setup form in the DOM fixture, so each test does few of them:
# ``chosenIn`` reads the choice a run in that mode would send, without a change event.
FIRST_CASE_FORM = r"""
const form=()=>document.querySelector('#new-run-form'),select=()=>form().elements.restart_first_case;
const chosen=()=>readForm(true).config.restart_first_case,mode=value=>change(form().elements.mode,value);
const chosenIn=value=>{form().elements.mode.value=value;return chosen();};
const ids=()=>Array.from(select().querySelectorAll('option'),option=>option.getAttribute('value')).join();
"""
SERVE_STARTUP = r"""
const served=api,startup={...structuredClone(config),restart_first_case:'beta'};
api=async (path,options)=>path==='/api/bootstrap'?{...structuredClone(state.bootstrap),config:startup}:path==='/api/baselines'?{baselines:[]}:served(path,options);
initReticulate=()=>{};
const open=async()=>{await init();renderNew();};
"""


@pytest.mark.realtime(reason="drives the setup form in a Node subprocess")
def test_the_browser_offers_the_same_choice_and_never_sends_a_hidden_one():
    navigation_browser(FIRST_CASE_FORM + r"""
renderNew();
assert.equal(ids(),',alpha,beta');
assert.equal(chosen(),null);
mode('cold-start');assert.equal(document.querySelector('#restart-controls').hidden,false);assert.equal(chosen(),null);
change(select(),'beta');assert.equal(chosen(),'beta');
assert.equal(portableConfig(readForm(true)).restart_first_case,'beta');
// Hidden with the restart controls: nothing is sent, and the choice returns with them.
mode('normal');assert.equal(chosen(),null);
mode('cold-start');assert.equal(chosen(),'beta');
""")


@pytest.mark.realtime(reason="drives the setup form in a Node subprocess")
def test_the_browser_drops_a_choice_that_is_no_longer_offered():
    navigation_browser(FIRST_CASE_FORM + r"""
renderNew();form().elements.mode.value='cold-start';change(select(),'beta');assert.equal(chosen(),'beta');
// Built-in questions, or removing the chosen one, leave the built-in readiness question.
state.config.request_source='builtin';updateBounds();assert.equal(ids(),'');assert.equal(chosen(),null);
state.config.request_source='request_pack';updateBounds();change(select(),'beta');
state.config.request_pack.cases=state.config.request_pack.cases.filter(item=>item.fixture_id!=='beta');updateBounds();
assert.equal(ids(),',alpha');assert.equal(chosen(),null);
""")


@pytest.mark.realtime(reason="drives the setup form in a Node subprocess")
def test_the_browser_restores_the_choice_of_a_setup():
    navigation_browser(FIRST_CASE_FORM + SERVE_STARTUP + r"""
renderNew();
// An imported setup restores it; Run again starts from the running server and keeps the choice for a restart.
const setup={...structuredClone(config),restart_target:'local',restart_first_case:'alpha'};
state.jsonDraft=state.jsonBase;await applyConfig(JSON.stringify(setup),{importing:true});
assert.equal(form().elements.mode.value,'cold-start');assert.equal(chosen(),'alpha');
// It survives a redraw of the page.
captureFormDraft();renderNew();assert.equal(chosen(),'alpha');
state.detail={config:{...setup,restart_first_case:'beta'}};await rerun();renderNew();
assert.equal(form().elements.mode.value,'normal');assert.equal(chosen(),null);assert.equal(chosenIn('cold-start'),'beta');
// So does opening the UI with a configuration that names one.
startup.restart_first_case='alpha';state.formMode='normal';state.formFirstCase=null;await open();
assert.equal(form().elements.mode.value,'normal');assert.equal(chosen(),null);assert.equal(chosenIn('cold-start'),'alpha');
""")


@pytest.mark.realtime(reason="drives the setup form in a Node subprocess")
def test_a_browser_reload_keeps_the_choice_of_its_own_draft():
    navigation_browser(FIRST_CASE_FORM + SERVE_STARTUP + r"""
const store={};globalThis.sessionStorage={getItem:key=>store[key]??null,setItem:(key,value)=>{store[key]=value;},removeItem:key=>{delete store[key];}};
await open();
// A choice that is hidden when the draft is saved, and the built-in question, both win over that configuration.
for(const [choice,savedIn] of [['alpha','normal'],['','cold-start']]){
 change(select(),choice);form().elements.mode.value=savedIn;
 saveDraft();state.formMode='normal';state.formFirstCase='stale';await open();
 assert.equal(form().elements.mode.value,'normal');assert.equal(chosen(),null);assert.equal(chosenIn('cold-start'),choice||null);
}
// A draft of another configuration is dropped, with its choice.
saveDraft();startup.restart_first_case='alpha';await open();assert.equal(chosenIn('cold-start'),'alpha');
""")


@pytest.mark.realtime(reason="drives the setup form in a Node subprocess")
def test_the_json_view_shows_and_changes_a_choice_that_waits_for_a_restart():
    navigation_browser(FIRST_CASE_FORM + r"""
renderNew();change(select(),'beta');switchConfigView('json');
const shown=JSON.parse(state.jsonDraft);assert.equal(shown.restart_target,null);assert.equal(shown.restart_first_case,'beta');
await applyConfig(JSON.stringify({...shown,concurrency:7}));assert.equal(state.config.concurrency,7);assert.equal(chosenIn('cold-start'),'beta');
await applyConfig(JSON.stringify({...shown,restart_first_case:null}));assert.equal(chosenIn('cold-start'),null);
""")


@pytest.mark.realtime(reason="renders the run page in a Node subprocess")
def test_the_run_page_shows_the_lines_from_the_report():
    run_render_checks(r"""
const value=report([check('access','pass')]);
assert.doesNotMatch(detail(value),/first-request/);
value.first_request={title:'First request after restart',targets:{local:['Question: <b>','Retry: answered.']}};
const html=detail(value);
assert.match(html,/<strong>First request after restart<\/strong>/);
assert.match(html,/<p>Question: &lt;b&gt;<\/p><p>Retry: answered\.<\/p>/);
// The request itself opens as the question that was sent, even when another question's ID looks like its own.
value.manifest={config:{request_pack:{cases:[{fixture_id:'restart:other',messages:[{role:'user',content:'Wrong'}]},{fixture_id:'other',messages:[{role:'user',content:'Say ok.'}]}]}}};
assert.equal(requestQuestion({id:'r',fixture_id:'restart:other',workload:{case_id:'other'}},value),'Say ok.');
""")
