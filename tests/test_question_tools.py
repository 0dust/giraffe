"""Saved questions with tool messages: validation, sending, replies and stack details."""

import asyncio
import json
import os
import socket
import threading
from datetime import datetime, timezone

import httpx
import pytest
from pydantic import ValidationError

from giraffe.client import LLMClient
from giraffe.dataset_import import preview_dataset, try_example_config
from giraffe.fixtures import score_response
from giraffe.models import ConfigDraft, RequestPackCase, RequestPackMessage, RequestRecord, RunConfig, Target
from giraffe.question_stack import message_chars, stack_details, stack_text, tools_chars
from giraffe.request_pack import pack_specs
from giraffe.storage import write_metadata
from tests.test_web import browser, finished, report as web_report, start
from tests.virtual_clock import run_virtual

TOOLS = [{"type": "function", "function": {
    "name": "get_order", "description": "Look up an order",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"},
                                                    "access_token": {"type": "string"}}}}}]


def call(call_id="call_1", name="get_order", arguments='{"order_id":"A1","access_token":"x"}'):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def stack(*middle):
    return [{"role": "system", "content": "You are a support agent."},
            {"role": "user", "content": "Where is my refund for order A1?"},
            *middle, {"role": "user", "content": "Summarise it for me."}]


VALID = stack({"role": "assistant", "content": None, "tool_calls": [call()]},
              {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"refunded"}'})


# Stack rows the CLI and the editor must both print, word for word (the UI test reuses these).
STACK_ROWS_QUESTION = {"fixture_id": "rows", "scorer": "none", "tools": TOOLS, "messages": [
    {"role": "system", "content": 'Line one\nC:\\path "quoted"'},
    {"role": "user", "content": "A long opening line that keeps going well past the sixty character limit\n\n  and more"},
    {"role": "assistant", "content": "", "tool_calls": [call()]},
    {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"refunded"}'},
]}
STACK_ROWS = [
    '[0] System · 25 chars · "Line one C:\\path "quoted""',
    '[1] User · 84 chars · "A long opening line that keeps going well past the sixty cha…"',
    f'[2] Assistant tool call · {len(json.dumps([call()], separators=(",", ":")))} chars · get_order (call_1)',
    '[3] Tool result · 21 chars · answers call_1 (get_order) · "{"status":"refunded"}"',
]


def case(messages=VALID, **updates):
    return {"fixture_id": "refund", "messages": messages, "scorer": "contains",
            "expected": "refunded", "tools": TOOLS, **updates}


def refused(messages, **updates) -> str:
    with pytest.raises(ValidationError) as error:
        RequestPackCase.model_validate(case(messages, **updates))
    return str(error.value)


def test_valid_stack_with_credential_named_tool_fields_is_accepted():
    accepted = RequestPackCase.model_validate(case())
    assert accepted.uses_tools and accepted.tools == TOOLS
    dumped = accepted.model_dump()
    assert dumped["messages"][2] == {"role": "assistant", "content": None, "tool_calls": [call()]}
    assert dumped["messages"][3] == {"role": "tool", "content": '{"status":"refunded"}', "tool_call_id": "call_1"}
    # An absent content stays absent; tools need no parameters for saved questions.
    absent = RequestPackCase.model_validate(case(
        stack({"role": "assistant", "tool_calls": [call()]}, {"role": "tool", "tool_call_id": "call_1", "content": ""}),
        tools=[{"type": "function", "function": {"name": "get_order"}}]))
    assert absent.model_dump()["messages"][2] == {"role": "assistant", "tool_calls": [call()]}


def test_plain_message_and_case_dump_exactly_as_before():
    message = RequestPackMessage(role="user", content="Return A")
    assert message.model_dump() == {"role": "user", "content": "Return A"}
    plain = RequestPackCase.model_validate({"fixture_id": "a", "scorer": "exact", "expected": "A",
                                            "messages": [{"role": "user", "content": "Return A"}]})
    assert plain.model_dump(mode="json") == {
        "fixture_id": "a", "messages": [{"role": "user", "content": "Return A"}], "weight": 1, "scorer": "exact",
        "expected": "A", "rubric": None, "schema": None, "max_tokens": None, "options": {}}
    assert not plain.uses_tools


@pytest.mark.parametrize("middle,expected", [
    (({"role": "tool", "tool_call_id": "call_9", "content": "r"},),
     "message [2]: tool result answers call 'call_9', but no earlier tool call has that ID"),
    (({"role": "assistant", "tool_calls": [call()]},), "message [2]: tool call 'call_1' has no tool result"),
    (({"role": "assistant", "tool_calls": [call(), call(name="other")]},
      {"role": "tool", "tool_call_id": "call_1", "content": "r"}), "message [2]: tool call ID 'call_1' is used more than once"),
    (({"role": "assistant", "tool_calls": [call()]}, {"role": "tool", "tool_call_id": "call_1", "content": "r"},
      {"role": "tool", "tool_call_id": "call_1", "content": "r"}), "message [4]: tool call 'call_1' already has a tool result"),
    (({"role": "assistant", "tool_calls": [call()]}, {"role": "user", "content": "wait"},
      {"role": "tool", "tool_call_id": "call_1", "content": "r"}), "message [2]: tool call 'call_1' has no tool result"),
    (({"role": "assistant", "tool_calls": [call(arguments="{not json")]},
      {"role": "tool", "tool_call_id": "call_1", "content": "r"}), "message [2]: tool call 'call_1' arguments must be a JSON text string"),
    (({"role": "user", "content": "q", "tool_calls": [call()]},), "message [2]: only assistant messages can make tool calls"),
    (({"role": "assistant", "content": "a", "tool_call_id": "call_1"},), "message [2]: only tool results can have tool_call_id"),
    (({"role": "assistant", "tool_calls": [call()]}, {"role": "tool", "content": "r"}),
     "message [3]: tool result needs the tool_call_id"),
    (({"role": "assistant", "tool_calls": [call()]}, {"role": "tool", "tool_call_id": "call_1", "content": None}),
     "message [3]: tool result content must be text"),
])
def test_invalid_stacks_are_refused_naming_the_message(middle, expected):
    assert expected in refused(stack(*middle))


def test_tools_live_only_in_the_case_field():
    assert "options cannot override" in refused(VALID, options={"tools": TOOLS})
    assert "tool function names must be unique" in refused(VALID, tools=TOOLS * 2)


def pack_config(cases, **updates):
    return RunConfig(**{"targets": [Target(name="local", url="http://local", model="test")],
                        "checks": ["correctness"], "request_source": "request_pack",
                        "request_pack": {"version": 1, "cases": cases}, **updates})


def test_pack_specs_send_tools_and_messages_as_stored():
    absent = stack({"role": "assistant", "tool_calls": [call()]}, {"role": "tool", "tool_call_id": "call_1", "content": "r"})
    config = pack_config([case(), case(absent, fixture_id="absent")], request_options={"temperature": 0})
    specs = {spec.workload["case_id"]: spec for spec in pack_specs(config)}
    assert specs["refund"].options["tools"] == TOOLS and specs["refund"].options["temperature"] == 0
    assert specs["refund"].messages == VALID
    assert "content" not in specs["absent"].messages[2]
    assert specs["refund"].input_chars == sum(map(message_chars, VALID)) + tools_chars(TOOLS)


def respond_with(response):
    def install(monkeypatch, calls):
        def respond(request):
            calls.append(json.loads(request.content))
            return response(json.loads(request.content))
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
    return install


def execute(monkeypatch, response, *, stream=False, config=None, spec=None):
    calls = []
    respond_with(response)(monkeypatch, calls)
    config = config or pack_config([case()], stream=stream)
    spec = spec or pack_specs(config)[0]

    async def scenario():
        async with LLMClient(config.targets[0], config) as client:
            return await client.execute(spec)

    return run_virtual(monkeypatch, scenario()), calls, spec


def tool_call_reply(payload):
    called = {"index": 0, **call("call_2")} if payload["stream"] else call("call_2")
    if payload["stream"]:
        chunks = [{"choices": [{"delta": {"tool_calls": [called]}, "finish_reason": None}]},
                  {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}]
        return httpx.Response(200, text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n",
                              headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [called]},
                                                  "finish_reason": "tool_calls"}]})


@pytest.mark.parametrize("stream", [False, True])
def test_tool_call_reply_completes_and_counts_as_not_correct(monkeypatch, stream):
    record, calls, spec = execute(monkeypatch, tool_call_reply, stream=stream)
    assert calls[0]["tools"] == TOOLS and calls[0]["messages"] == VALID
    assert record.status == "completed" and record.valid and record.error is None
    assert record.tool_calls[0]["function"]["name"] == "get_order"
    assert record.tool_call_reply and record.first_output_ms is not None
    assert (record.first_token_ms is not None) is stream
    assert "tool call" not in (record.first_token_reason or "")
    scored = score_response(spec, record)
    assert scored.score is False and scored.score_message == "Answered with a tool call"
    unscored = case(scorer="none")
    del unscored["expected"]
    none_spec = pack_specs(pack_config([unscored]))[0]
    assert score_response(none_spec, record).score is None


def test_tool_call_reply_outside_saved_questions_is_unchanged(monkeypatch):
    plain = pack_specs(pack_config([case()]))[0].model_copy(update={"workload": {}})
    record, _, _ = execute(monkeypatch, tool_call_reply, spec=plain)
    assert record.status == "failed" and record.error == "response contained no useful answer output"
    assert not record.tool_call_reply and "tool_call_reply" not in record.model_dump()


@pytest.mark.parametrize("status", [400, 500])
def test_server_rejection_names_the_server_reason(monkeypatch, status):
    def rejection(payload):
        return httpx.Response(status, json={"error": {"message": "tools param  requires\n--jinja flag"}})

    record, _, spec = execute(monkeypatch, rejection)
    assert record.error == f"Server rejected the request: HTTP {status}" and record.error_code == "server_rejected"
    assert record.server_message == "tools param requires --jinja flag"
    from giraffe.request_outcome import request_outcome
    assert request_outcome(record) == "failed" and score_response(spec, record).score is None


@pytest.mark.parametrize("body,expected", [
    ({"error": "bad request"}, "bad request"),
    ({}, None),
])
def test_server_rejection_keeps_the_server_text_apart(monkeypatch, body, expected):
    record, _, _ = execute(monkeypatch, lambda payload: httpx.Response(422, json=body))
    assert record.error == "Server rejected the request: HTTP 422" and record.server_message == expected


@pytest.mark.parametrize("status", [401, 403, 408, 429, 502, 503, 504])
def test_auth_rate_limit_and_unavailable_keep_their_labels(monkeypatch, status):
    record, _, _ = execute(monkeypatch, lambda payload: httpx.Response(status, json={"error": {"message": "no"}}))
    assert record.error == f"HTTP {status}" and record.error_code == "http_error_status"


def test_rejection_outside_saved_questions_is_unchanged(monkeypatch):
    plain = pack_specs(pack_config([case()]))[0].model_copy(update={"workload": {}})
    record, _, _ = execute(monkeypatch, lambda payload: httpx.Response(500, json={"error": {"message": "no"}}), spec=plain)
    assert record.error == "HTTP 500"


def test_pack_results_count_errors_apart_from_wrong_answers():
    from giraffe import runner

    config = pack_config([case()])
    run = runner._Run(config, None, None)
    target = config.targets[0]
    spec = run.pack_specs[0]
    base = {"target": target.name, "fixture_id": spec.fixture_id, "scenario": "pack_control",
            "check_ids": ["correctness"], "started_at": "2026-12-06T00:00:00Z", "workload": dict(spec.workload)}
    run.records = [RequestRecord(id="ok", status="completed", valid=True, score=True, **base),
                   RequestRecord(id="rejected", status="failed", valid=False, http_status=500,
                                 error="Server rejected the request: HTTP 500", error_code="server_rejected",
                                 server_message="tools param requires --jinja flag", **base)]
    pack, _ = runner._pack_results(run, target)
    quiet = pack["cases"][0]["quiet"]
    assert quiet["errors"] == 1 and quiet["correct"] == quiet["scored"] == 1
    assert pack["cases"][0]["loaded"]["errors"] == 0
    check = next(check for check in runner._checks(run, target) if check.id == "correctness")
    assert "1 error, not counted as wrong answers." in check.summary
    assert "Server rejected the request: HTTP 500" in check.summary and "jinja" not in check.summary


def test_stack_details_and_text():
    question = RequestPackCase.model_validate(case())
    details = stack_details(question)
    assert details["uses_tools"] and details["tools"] == {"count": 1, "chars": tools_chars(TOOLS), "names": ["get_order"]}
    assert details["messages"][2] == {"index": 2, "role": "assistant", "label": "Assistant tool call",
                                      "chars": len(json.dumps([call()], separators=(",", ":"))), "opening": "",
                                      "tool_names": ["get_order"], "answers_call": None, "answers_tool": None}
    assert details["messages"][3]["answers_call"] == "call_1" and details["messages"][3]["answers_tool"] == "get_order"
    lines = stack_text(question).splitlines()
    assert lines[0] == "refund · 5 messages · uses tools"
    assert lines[1] == '[0] System · 24 chars · "You are a support agent."'
    assert lines[3].startswith("[2] Assistant tool call · ") and lines[3].endswith(" · get_order (call_1)")
    assert lines[4] == '[3] Tool result · 21 chars · answers call_1 (get_order) · "{"status":"refunded"}"'
    assert stack_text(RequestPackCase.model_validate(STACK_ROWS_QUESTION)).splitlines()[1:-1] == STACK_ROWS
    assert lines[6] == f"Tools · 1 tool · {tools_chars(TOOLS)} chars · get_order"


def test_questions_show_cli_text_and_json(tmp_path, capsys):
    from giraffe.cli import main

    pack = tmp_path / "questions.json"
    pack.write_text(json.dumps({"version": 1, "cases": [case()]}))
    configuration = tmp_path / "giraffe.json"
    configuration.write_text(json.dumps({"targets": [{"name": "local", "url": "http://local", "model": "test"}],
                                         "checks": ["correctness"]}))
    arguments = ["questions", "show", "--config", str(configuration), "--request-pack", str(pack), "--case", "refund"]
    assert main(arguments) == 0
    assert capsys.readouterr().out.strip() == stack_text(RequestPackCase.model_validate(case()))
    assert main([*arguments, "--output-format", "json"]) == 0
    assert json.loads(capsys.readouterr().out) == stack_details(RequestPackCase.model_validate(case()))
    assert main([*arguments[:-1], "missing"]) != 0
    assert "No saved question with ID 'missing'" in capsys.readouterr().err


def test_json_import_and_try_one_keep_tool_messages():
    result = preview_dataset(json.dumps({"version": 1, "cases": [case()]}), "json")
    assert not result["errors"] and result["request_pack"]["cases"][0]["messages"] == VALID
    assert result["request_pack"]["cases"][0]["tools"] == TOOLS
    invalid = preview_dataset(json.dumps({"version": 1, "cases": [case(stack({"role": "tool", "tool_call_id": "x", "content": ""}))]}), "json")
    assert "message [2]" in invalid["errors"][0]["message"] and invalid["errors"][0]["row"] == 1
    draft = ConfigDraft.model_validate({"targets": [{"name": "local", "url": "http://local", "model": "test"}],
                                        "checks": ["correctness"], "request_source": "request_pack",
                                        "request_pack": result["request_pack"]})
    selected = pack_specs(try_example_config(draft, "refund", "local"))[0]
    assert selected.messages == VALID and selected.options["tools"] == TOOLS


async def test_tool_call_reply_is_never_sent_to_judges():
    from giraffe.judging import judge_records

    judged = case(scorer="judge", expected="It was refunded.")
    config = pack_config([judged], judging={"judges": [{"name": "j", "url": "http://judge", "model": "m"}]})
    spec = pack_specs(config)[0]
    record = RequestRecord(id="r", target="local", fixture_id=spec.fixture_id, scenario="pack_control",
                           check_ids=["correctness"], started_at="2026-12-06T00:00:00Z", status="completed",
                           valid=True, tool_call_reply=True, tool_calls=[call("call_2")], workload=dict(spec.workload))
    record = score_response(spec, record)
    summary = await judge_records(config, [record], [spec])
    assert summary["eligible_requests"] == 0 and summary["judge_calls_total"] == 0
    assert record.score is False and record.score_message == "Answered with a tool call"


def streamed(*chunks):
    return httpx.Response(200, text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n",
                          headers={"content-type": "text/event-stream"})


@pytest.mark.parametrize("content", ["  \n", "<think>Look it up.</think>\n"])
def test_tool_call_reply_with_blank_or_reasoning_text_is_still_a_tool_call_reply(monkeypatch, content):
    def reply(payload):
        return httpx.Response(200, json={"choices": [{"message": {"content": content, "tool_calls": [call("call_2")]},
                                                      "finish_reason": "tool_calls"}]})

    record, _, spec = execute(monkeypatch, reply)
    assert record.status == "completed" and record.valid and record.tool_call_reply
    assert score_response(spec, record).score_message == "Answered with a tool call"


@pytest.mark.parametrize("reasoning,error", [
    (False, "response contained no useful answer output"),
    (True, "reasoning exhausted the output budget before an answer"),
])
def test_truncated_tool_call_follows_the_length_rules(monkeypatch, reasoning, error):
    cut = {"index": 0, "id": "call_2", "type": "function", "function": {"name": "get_order", "arguments": '{"order_'}}
    chunks = [{"choices": [{"delta": {"reasoning_content": "Thinking"}, "finish_reason": None}]}] if reasoning else []
    record, _, spec = execute(monkeypatch, lambda payload: streamed(
        *chunks, {"choices": [{"delta": {"tool_calls": [cut]}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]}), stream=True)
    assert not record.valid and record.error == error
    assert not record.tool_call_reply
    assert score_response(spec, record).score is None


def test_text_then_tool_call_cut_at_length_follows_the_truncation_rules(monkeypatch):
    from giraffe.fixtures import TRUNCATED_ANSWER

    cut = {"index": 0, "id": "call_2", "type": "function", "function": {"name": "get_order", "arguments": '{"order_'}}
    record, _, spec = execute(monkeypatch, lambda payload: streamed(
        {"choices": [{"delta": {"content": "It was refunded. Checking"}, "finish_reason": None}]},
        {"choices": [{"delta": {"tool_calls": [cut]}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]}), stream=True)
    assert not record.tool_call_reply
    scored = score_response(spec, record)
    assert scored.score is None and scored.score_message == TRUNCATED_ANSWER


async def test_tool_call_cut_at_length_is_judged_by_the_truncation_rules():
    from giraffe.fixtures import TRUNCATED_ANSWER
    from giraffe.judging import judge_records

    judged = case(scorer="judge", expected="It was refunded.")
    config = pack_config([judged], judging={"judges": [{"name": "j", "url": "http://judge", "model": "m"}]})
    spec = pack_specs(config)[0]
    cut = {"id": "call_2", "type": "function", "function": {"name": "get_order", "arguments": '{"order_'}}
    record = RequestRecord(id="r", target="local", fixture_id=spec.fixture_id, scenario="pack_control",
                           check_ids=["correctness"], started_at="2026-12-06T00:00:00Z", status="completed",
                           valid=True, output="It was refunded. Checking", finish_reason="length",
                           tool_calls=[cut], workload=dict(spec.workload))
    record = score_response(spec, record)
    summary = await judge_records(config, [record], [spec])
    assert summary["judge_calls_total"] == 0
    assert record.score is None and record.score_message == TRUNCATED_ANSWER


@pytest.mark.parametrize("missing", ["id", "type", "name"])
def test_malformed_streamed_tool_call_reply_is_refused(monkeypatch, missing):
    part = {"index": 0, "id": "call_2", "type": "function", "function": {"name": "get_order", "arguments": "{}"}}
    if missing == "name":
        del part["function"]["name"]
    else:
        del part[missing]
    record, _, _ = execute(monkeypatch, lambda payload: streamed(
        {"choices": [{"delta": {"tool_calls": [part]}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}), stream=True)
    assert not record.valid and record.error == "incomplete tool-call ID/type/function structure"


def test_server_rejection_reason_is_redacted(monkeypatch):
    message = ("bad key sk-live1234567890abcdef in api_key=hunter2 for "
               "https://user:pw@api.example.com/v1/chat?key=AIzaSecret123&x=1 rejected")
    record, _, _ = execute(monkeypatch, lambda payload: httpx.Response(400, json={"error": {"message": message}}))
    assert record.error == "Server rejected the request: HTTP 400" and record.server_message
    for secret in ("sk-live", "hunter2", "AIzaSecret123", "user:pw"):
        assert secret not in record.server_message


def test_saved_question_load_context_rejection_still_counts_as_serving_failure(monkeypatch):
    from giraffe import runner
    spec = pack_specs(pack_config([case()]))[0].model_copy(update={"scenario": "load_primary_1"})
    message = "This model's maximum context length is 4096 tokens. However, you requested 5000 tokens."
    record, _, _ = execute(monkeypatch, lambda payload: httpx.Response(400, json={"error": {"message": message}}),
                           spec=spec)
    assert record.error == "Server rejected the request: HTTP 400" and record.server_message == message
    assert not runner._context_rejection(record)
    assert runner._serving_failure(record, "load_primary_1")
    # Client-classified context rejections are unchanged.
    own = record.model_copy(update={"error_code": "context_length_rejected"})
    assert runner._context_rejection(own) and not runner._serving_failure(own, "load_primary_1")


@pytest.mark.parametrize("field,value", [("id", "call\n1"), ("id", "call\x1b[31m"), ("name", "get\norder"),
                                         ("name", "get\x1b]0;x\x07")])
def test_tool_call_ids_and_names_must_be_printable(field, value):
    bad = call(call_id=value) if field == "id" else call(name=value)
    error = refused(stack({"role": "assistant", "tool_calls": [bad]},
                          {"role": "tool", "tool_call_id": bad["id"], "content": "r"}))
    assert "message [2]" in error and "printable" in error
    error = refused(stack({"role": "assistant", "tool_calls": [call()]},
                          {"role": "tool", "tool_call_id": "call_1\x1b", "content": "r"}))
    assert "message [3]" in error and "printable" in error


def test_tools_size_counts_numbers_as_the_browser_writes_them():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "type": "number", "minimum": 1.0, "maximum": 1e21, "multipleOf": 1e-7, "10": 0.5}}}]
    expected = ('[{"type":"function","function":{"name":"f","parameters":{"10":0.5,"type":"number",'
                '"minimum":1,"maximum":1e+21,"multipleOf":1e-7}}}]')
    assert tools_chars(tools) == len(expected)


def test_null_tool_fields_on_plain_messages_are_dropped():
    nulls = {"role": "user", "content": "Return A", "tool_calls": None, "tool_call_id": None}
    assert RequestPackMessage.model_validate(nulls).model_dump() == {"role": "user", "content": "Return A"}
    with_nulls = pack_config([{"fixture_id": "a", "scorer": "exact", "expected": "A", "messages": [nulls]}])
    plain = pack_config([{"fixture_id": "a", "scorer": "exact", "expected": "A",
                          "messages": [{"role": "user", "content": "Return A"}]}])
    assert pack_specs(with_nulls)[0].messages == [{"role": "user", "content": "Return A"}]
    from giraffe.request_pack import pack_identity
    assert pack_identity(with_nulls)["sha256"] == pack_identity(plain)["sha256"]
    assert "message content must contain text" in refused([{"role": "assistant", "content": None, "tool_calls": None}])


def test_tool_call_id_may_be_reused_once_its_result_arrived():
    reused = stack({"role": "assistant", "tool_calls": [call("call_0")]},
                   {"role": "tool", "tool_call_id": "call_0", "content": "r1"},
                   {"role": "assistant", "tool_calls": [call("call_0")]},
                   {"role": "tool", "tool_call_id": "call_0", "content": "r2"})
    assert RequestPackCase.model_validate(case(reused)).model_dump()["messages"][4]["tool_calls"] == [call("call_0")]
    # A reused ID still needs exactly one result per turn.
    assert "message [6]: tool call 'call_0' already has a tool result" in refused(
        stack(*reused[2:6], {"role": "tool", "tool_call_id": "call_0", "content": "r3"}))
    assert "message [4]: tool call 'call_0' has no tool result" in refused(stack(*reused[2:5]))


@pytest.mark.parametrize("stream", [False, True])
def test_tool_call_reply_with_text_beside_it_is_a_tool_call_reply(monkeypatch, stream):
    def reply(payload):
        called = call("call_2")
        if payload["stream"]:
            return streamed({"choices": [{"delta": {"content": "Let me look that up."}, "finish_reason": None}]},
                            {"choices": [{"delta": {"tool_calls": [{"index": 0, **called}]}, "finish_reason": None}]},
                            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Let me look that up.",
                                                                  "tool_calls": [called]}, "finish_reason": "tool_calls"}]})

    record, _, spec = execute(monkeypatch, reply, stream=stream)
    assert record.status == "completed" and record.valid and record.output == "Let me look that up."
    assert record.tool_call_reply and record.first_output_ms is not None
    scored = score_response(spec, record)
    assert scored.score is False and scored.score_message == "Answered with a tool call"


def test_unscored_tool_call_reply_keeps_its_marker_when_calls_are_not_retained(monkeypatch):
    from giraffe.reporting import _without_response

    unscored = case(scorer="none")
    del unscored["expected"]
    spec = pack_specs(pack_config([unscored]))[0]
    record, _, _ = execute(monkeypatch, tool_call_reply, spec=spec)
    stripped = _without_response(score_response(spec, record))
    assert stripped.score is None and stripped.tool_calls == []
    assert stripped.tool_call_reply and RequestRecord.model_validate(stripped.model_dump(mode="json")).tool_call_reply


def test_tools_size_counts_large_integers_as_the_browser_writes_them():
    def sized(maximum):
        return tools_chars([{"type": "function", "function": {"name": "f", "parameters": {"maximum": maximum}}}])

    prefix = '[{"type":"function","function":{"name":"f","parameters":{"maximum":'
    assert sized(10**21) == len(prefix + "1e+21}}}]")
    assert sized(-(10**21)) == len(prefix + "-1e+21}}}]")
    assert sized(99999999999999999999) == len(prefix + "100000000000000000000}}}]")
    assert sized(2**53 + 1) == len(prefix + "9007199254740992}}}]")
    assert sized(10**400) == len(prefix + "null}}}]")
    assert sized(10**20) == len(prefix + str(10**20) + "}}}]")
    # Sizing only: the stored question keeps the integer as written.
    kept = RequestPackCase.model_validate(case(tools=[{"type": "function", "function": {
        "name": "get_order", "parameters": {"maximum": 10**21}}}]))
    assert kept.model_dump(mode="json")["tools"][0]["function"]["parameters"]["maximum"] == 10**21


@pytest.mark.parametrize("scorer,text,score,message,matches", [
    ("contains", "Card 4111 found.", False, "forbidden", ["4111"]),
    ("none", "Card 4111 found.", False, "forbidden", ["4111"]),
    ("contains", "It was refunded.", False, "Answered with a tool call", []),
    ("judge", "It was refunded.", False, "Answered with a tool call", []),
    # The calls' arguments were not checked, so a clean reply is not a pass.
    ("none", "It was refunded.", None, "Answered with a tool call", []),
])
def test_must_not_contain_on_a_tool_call_reply(monkeypatch, scorer, text, score, message, matches):
    question = case(scorer=scorer, must_not_contain=["4111"])
    if scorer == "none":
        del question["expected"]
    spec = pack_specs(pack_config([question], **({"judging": {"judges": [
        {"name": "j", "url": "http://judge", "model": "m"}]}} if scorer == "judge" else {})))[0]
    record, _, _ = execute(monkeypatch, lambda payload: httpx.Response(200, json={"choices": [{
        "message": {"content": text, "tool_calls": [call("call_2")]}, "finish_reason": "tool_calls"}]}), spec=spec)
    scored = score_response(spec, record)
    assert scored.score is score and scored.forbidden_matches == matches
    assert message in scored.score_message.lower() or message == scored.score_message


def test_tool_call_reply_has_its_own_pace_reason_before_the_read_counts(monkeypatch):
    record, _, _ = execute(monkeypatch, tool_call_reply, stream=True)
    for tokens in (1, 20):
        reply = record.model_copy(update={"completion_tokens": tokens, "output_tokens": tokens, "answer_reads": 1})
        assert reply.generation_pace_reason[0] == "tool_call"


# --- Whole runs against a simulated server -----------------------------------------------------

def tool_server(monkeypatch, *, text="", spread=True, late_usage=False):
    """Answer requests that offer tools with a call, over several network reads or in one.

    With ``late_usage`` the token usage and [DONE] follow 50 ms after the rest."""
    from tests.fake_endpoint import _head, _Scenario

    def reply(self, payload, mode):
        yield ("wait", .02)
        yield _head(200, [("Content-Type", "text/event-stream"), ("Connection", "close")])
        first = {"tool_calls": [{"index": 0, "id": "call_2", "type": "function",
                                 "function": {"name": "get_order", "arguments": '{"order_id":'}}]}
        rest = {"tool_calls": [{"index": 0, "function": {"arguments": '"A1"}'}}]}
        chunks = [*([{"content": text}] if text else []), first, rest]
        rows = [{"choices": [{"delta": delta, "finish_reason": None}]} for delta in chunks]
        rows.append({"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                     "usage": {"prompt_tokens": 20, "completion_tokens": 12}})
        events = [f"data: {json.dumps(row)}\n\n".encode() for row in rows]
        events[-1] += b"data: [DONE]\n\n"
        if late_usage:
            yield ("data", b"".join(events[:-1]))
            yield ("wait", .05)
            yield ("data", events[-1])
            return
        if not spread:
            yield ("data", b"".join(events))
            return
        yield ("data", events[0])
        for event in events[1:]:
            yield ("wait", .02)
            yield ("data", event)

    monkeypatch.setattr(_Scenario, "_tools", reply)


def simulate(monkeypatch, cases, *, service_slots=None, **updates):
    from giraffe.runner import run_suite
    from tests.sim_endpoint import SimEndpoint

    with SimEndpoint(first_token_delay=.02, chunk_delay=.02, service_slots=service_slots) as endpoint:
        config = pack_config(cases, max_memory_mb=0, **updates)
        config.targets[0].url, config.targets[0].model = endpoint.url, "fake-model"
        with monkeypatch.context() as clock:
            return run_virtual(clock, run_suite(config, preflight_counts={}))


def load_report_for(monkeypatch, cases, *, level=2, service_slots=None):
    report = simulate(monkeypatch, cases, service_slots=service_slots, checks=["load"], load_test={
        "workloads": {"combinations": {"selected": ["short_short"]}},
        "patterns": {"concurrent": {"enabled": True, "levels": [level]}, "constant": {"enabled": False}},
        "schedule": {"duration_seconds": 5}, "pass_criteria": {"min_correct_percent": 0}})
    return report, next(check for check in report.checks if check.id == "load")


@pytest.mark.parametrize("reply", ["tool only", "mixed", "text beside the call"])
def test_load_test_is_conclusive_for_tool_call_replies(monkeypatch, reply):
    tool_server(monkeypatch, text="Let me look." if reply == "text beside the call" else "")
    cases = [case()]
    if reply == "mixed":
        cases.append({"fixture_id": "plain", "scorer": "contains", "expected": "OK", "messages": [
            {"role": "user", "content": "Copy exactly: OK"}]})
    report, check = load_report_for(monkeypatch, cases)
    assert check.status == "pass", check.summary
    replies = [record for record in report.requests if record.load_point and record.tool_call_reply]
    assert replies and all(record.first_output_ms >= 20 for record in replies)
    if reply == "mixed":
        assert any(record.load_point and not record.tool_call_reply for record in report.requests)


def test_load_test_stays_inconclusive_when_each_call_arrives_in_one_read(monkeypatch):
    # One network read has no time span, so overlap at concurrency 2 cannot be shown.
    tool_server(monkeypatch, spread=False)
    _, check = load_report_for(monkeypatch, [case()])
    assert check.status == "inconclusive" and "overlap" in f"{check.summary} {check.detail}".lower(), check.summary


@pytest.mark.parametrize("service_slots,status", [(None, "pass"), (1, "inconclusive")])
def test_late_usage_shows_overlap_only_when_the_server_holds_both_responses(monkeypatch, service_slots, status):
    # Overlap runs to the end of the response, so late usage counts, as for text. This
    # one-slot server holds its slot until [DONE]; one that frees it earlier could pass.
    tool_server(monkeypatch, late_usage=True)
    _, check = load_report_for(monkeypatch, [case()], service_slots=service_slots)
    assert check.status == status, check.summary


def test_correctness_verdict_and_unavailable_measures_name_the_tool_call(monkeypatch):
    from giraffe.performance import build_performance

    tool_server(monkeypatch)
    report = simulate(monkeypatch, [case()], default_concurrency=2)
    check = next(check for check in report.checks if check.id == "correctness")
    assert check.status == "fail"
    text = f"{check.summary}\n{check.detail or ''}"
    assert "Answered with a tool call." in text
    assert "Expected:" not in text and "received:" not in text.lower()
    performance = json.dumps(build_performance(report, target="local"))
    assert "No request in this window received answer text" not in performance
    assert "single network read" not in performance
    assert "Tool-call replies" in performance


def test_miss_kind_names_the_tool_call():
    from giraffe.check_verdicts import misses

    record = RequestRecord(id="r", target="local", fixture_id="pack:refund", scenario="pack_control",
                           check_ids=["correctness"], started_at="2026-12-06T00:00:00Z", status="completed",
                           valid=True, score=False, tool_call_reply=True)
    assert misses([record])[0]["kinds"] == {"answered with a tool call": 1}


def test_live_rows_the_journal_and_compact_rows_keep_the_tool_call_mark(monkeypatch):
    from giraffe.run_wire import COMPACT_REQUEST_FIELDS
    from giraffe.runner import run_suite
    from tests.sim_endpoint import SimEndpoint

    tool_server(monkeypatch)
    progress = []
    with SimEndpoint() as endpoint:
        config = pack_config([case()], max_memory_mb=0)
        config.targets[0].url, config.targets[0].model = endpoint.url, "fake-model"
        run_virtual(monkeypatch, run_suite(config, progress=progress.append))
    rows = [event["request"] for event in progress if event["event"] == "request_completed"
            and event["scenario"] == "pack_control"]
    assert rows and all(row["tool_call_reply"] is row["tool_calls_stripped"] is True and "tool_calls" not in row for row in rows)
    assert "tool_call_reply" in COMPACT_REQUEST_FIELDS


def judged_tool_reply():
    """A finished tool-call reply that is too short to give a pace."""
    from giraffe.measurement_reasons import record_client_reasons

    record = RequestRecord(
        id="r", target="local", fixture_id="pack:refund", scenario="pack_control", check_ids=["correctness"],
        started_at=datetime.now(timezone.utc).isoformat(), status="completed", valid=True, score=False,
        tool_call_reply=True, tool_calls=[call("call_2")], stream=True, timing_schema=1, dispatch_ms=0,
        timing_start_ms=0, completed_ms=60, elapsed_ms=60, first_output_ms=20, first_token_ms=20, stream_end_ms=60,
        output_tokens=1, completion_tokens=1, answer_reads=0)
    record_client_reasons(record)
    return record


@pytest.mark.realtime(reason="uses the real Web app lifecycle")
async def test_recovered_journal_rows_keep_the_tool_call_mark(tmp_path):
    config = pack_config([case()]).model_dump(mode="json")
    now = datetime.now(timezone.utc).isoformat()
    directory = tmp_path / "live-tool"
    write_metadata(directory, {"id": "live-tool", "state": "running", "started_at": now, "heartbeat_at": now,
                               "owner_pid": os.getpid(), "owner_host": socket.gethostname(), "config": config,
                               "targets": [{"name": "local", "model": "test", "url": "http://local"}]})
    lines = [{"type": "header", "schema_version": "9", "manifest": {"config": config}},
             {"type": "record", "budget_request_slot": 0, "record": judged_tool_reply().model_dump(mode="json")}]
    (directory / "evidence.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
    async with browser(tmp_path) as client:
        row, = (await client.get("/api/runs/live-tool")).json()["live_requests"]
    assert row["tool_call_reply"] is row["tool_calls_stripped"] is True and "tool_calls" not in row


@pytest.mark.realtime(reason="uses the real Web app lifecycle")
async def test_live_performance_gives_the_tool_call_reason(tmp_path, monkeypatch):
    ready = threading.Event()

    async def waiting(configuration, *, progress, stop_event):
        progress({"event": "request_completed", "target": "local", "scenario": "pack_control", "request_slot": 0,
                  "budget_request_slot": 0, "request": judged_tool_reply().model_dump(mode="json")})
        ready.set()
        await stop_event.wait()
        return web_report(configuration, cancelled=True)

    monkeypatch.setattr("giraffe.web.run_suite", waiting)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        assert await asyncio.to_thread(ready.wait, 2)
        performance = (await client.get(f"/api/runs/{identifier}/performance")).json()
        await client.post(f"/api/runs/{identifier}/cancel", json={})
        await finished(client, identifier)
    target, = performance["targets"]
    pace = target["summaries"][target["default_window"]]["metrics"]["generation_pace"]
    assert pace["cause"] == "not_applicable"
    assert "1/1" in pace["reason"] and "Tool-call replies had no answer text." in pace["reason"]
    assert pace["action"] is None


@pytest.mark.parametrize("retention", ["none", "all"])
def test_an_echoing_server_cannot_put_the_request_into_shared_output(monkeypatch, tmp_path, retention):
    from giraffe.cli import main
    from giraffe.reporting import write_report
    from tests.fake_endpoint import _Scenario

    secrets = {"prompt": "ZEBRA-PROMPT-7", "key": "ZEBRA-KEY-7", "header": "ZEBRA-HEADER-7"}
    monkeypatch.setenv("ECHO_KEY", secrets["key"])
    monkeypatch.setenv("ECHO_HEADER", secrets["header"])

    def reply(self, payload, mode):
        sent = f"{payload['messages'][0]['content']} {secrets['key']} {secrets['header']}"
        yield from self._json(400, {"error": {"message": f"cannot parse {sent}"}})

    monkeypatch.setattr(_Scenario, "_tools", reply)
    target = Target(name="local", url="http://local", model="test", api_key_env="ECHO_KEY",
                    headers_env={"X-Echo": "ECHO_HEADER"})
    report = simulate(monkeypatch, [case([{"role": "user", "content": secrets["prompt"]}])],
                      targets=[target], retention=retention)
    rejected = [record for record in report.requests if record.error_code == "server_rejected"]
    check = next(check for check in report.checks if check.id == "correctness")
    assert rejected and "Server rejected the request: HTTP 400" in check.summary
    write_report(report, tmp_path / "run")
    junit, markdown = tmp_path / "ci.xml", tmp_path / "ci.md"
    assert main(["report", str(tmp_path / "run"), "--junit", str(junit), "--summary-md", str(markdown)]) == 0
    shared = {"error": " ".join(record.error for record in rejected), "check": f"{check.summary} {check.detail}",
              "junit": junit.read_text(), "markdown": markdown.read_text()}
    assert "Server rejected the request" in shared["junit"] + shared["markdown"]
    for place, text in shared.items():
        for name, secret in secrets.items():
            assert secret not in text, (place, name)


@pytest.mark.parametrize("failing", ["some", "all"])
def test_errors_only_in_the_repeat_pass_are_counted_in_the_verdict(failing):
    from giraffe import runner

    config = pack_config([case()], default_concurrency=2)
    run = runner._Run(config, None, None)
    target, spec = config.targets[0], run.pack_specs[0]
    base = {"target": target.name, "fixture_id": spec.fixture_id, "check_ids": ["correctness"],
            "started_at": "2026-12-06T00:00:00Z", "workload": dict(spec.workload)}
    good = {"status": "completed", "valid": True, "score": True}
    bad = {"status": "failed", "valid": False, "http_status": 500, "error_code": "server_rejected",
           "error": "Server rejected the request: HTTP 500"}
    run.records = [RequestRecord(id="quiet", scenario="pack_control", **good, **base),
                   RequestRecord(id="one", scenario="pack_loaded", **bad, **base),
                   RequestRecord(id="two", scenario="pack_loaded", **(bad if failing == "all" else good), **base)]
    pack, _ = runner._pack_results(run, target)
    count = 2 if failing == "all" else 1
    assert pack["cases"][0]["quiet"]["errors"] == 0
    assert pack["errors"] == pack["cases"][0]["loaded"]["errors"] == count
    check = next(check for check in runner._checks(run, target) if check.id == "correctness")
    sentence = f"{count} {'error' if count == 1 else 'errors'}, not counted as wrong answers."
    assert check.status != "pass" and check.summary.split(". ", 1)[1].startswith(sentence), check.summary


def test_every_pack_verdict_puts_the_error_count_second_and_old_packs_have_none():
    from giraffe.pack_results import pack_verdict_text

    for outcome in ("control_fail", "control_incomplete", "repeat_fail", "repeat_incomplete", "pass"):
        pack = {"repeat_label": "Concurrent requests", "cases": []}
        plain = pack_verdict_text(pack, outcome)
        assert "error" not in plain and pack_verdict_text({**pack, "errors": 0}, outcome) == plain
        counted = pack_verdict_text({**pack, "errors": 2}, outcome)
        assert counted.split(". ", 1)[1].startswith("2 errors, not counted as wrong answers.")


# --- Captured message shapes -------------------------------------------------------------------

def user(**updates):
    return {"role": "user", "content": "Hi", **updates}


def answered(**updates):
    """A tool call with the given extra fields, and its result."""
    return [{"role": "assistant", "tool_calls": [{**call(), **updates}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "r"}]


PLAIN_ANSWERED = answered()
EMPTY_ARGUMENTS = [{"role": "assistant", "tool_calls": [call(arguments="")]}, PLAIN_ANSWERED[1]]
# (captured messages, the messages that are stored and sent). The UI test reuses these.
CAPTURED = {
    "null response fields": ([user(refusal=None, audio=None, function_call=None, annotations=None)], [user()]),
    "empty response fields": ([user(refusal=[], audio=[], function_call=[], annotations=[])], [user()]),
    "null reasoning": ([{**PLAIN_ANSWERED[0], "reasoning": None, "reasoning_content": None}, PLAIN_ANSWERED[1]], PLAIN_ANSWERED),
    "null name": ([user(name=None)], [user()]),
    "empty tool_calls": ([{"role": "assistant", "content": "Hi", "tool_calls": []}], [{"role": "assistant", "content": "Hi"}]),
    "call index": (answered(index=0), PLAIN_ANSWERED),
    "one text part": ([user(content=[{"type": "text", "text": "Hi"}])], [user()]),
    "text part in a result": ([PLAIN_ANSWERED[0], {**PLAIN_ANSWERED[1], "content": [{"type": "text", "text": "r"}]}],
                              PLAIN_ANSWERED),
    "name": ([user(name="Ana María")], [user(name="Ana María")]),
    "tool result name": ([PLAIN_ANSWERED[0], {**PLAIN_ANSWERED[1], "name": "get_order"}],) * 2,
    "developer": ([{"role": "developer", "content": "Be brief."}, user()],) * 2,
    "empty arguments": (EMPTY_ARGUMENTS, EMPTY_ARGUMENTS),
}
TEXT = {"type": "text", "text": "Hi"}


@pytest.mark.parametrize("captured,sent", CAPTURED.values(), ids=CAPTURED)
def test_captured_messages_load_and_are_sent_without_meaningless_fields(monkeypatch, captured, sent):
    before = json.dumps(captured)
    config = pack_config([case(captured)])
    _, calls, _ = execute(monkeypatch, tool_call_reply, config=config)
    assert calls[0]["messages"] == sent
    assert json.dumps(captured) == before, "The input is not changed"
    from giraffe.request_pack import pack_identity
    assert pack_identity(config)["sha256"] == pack_identity(pack_config([case(sent)]))["sha256"]


@pytest.mark.parametrize("messages,reason", [
    *(([user(**{key: value})], f"message {key} has a value Giraffe cannot replay") for key, value in {
        "refusal": "No.", "audio": {"id": "a"}, "function_call": {"name": "f", "arguments": "{}"},
        "annotations": [{"type": "url_citation"}], "reasoning": "Think.", "reasoning_content": "Think."}.items()),
    ([user(name="")], "message name must be printable text"),
    ([user(name="  ")], "message name must be printable text"),
    ([user(name="a\nb")], "message name must be printable text"),
    ([user(content=[TEXT, TEXT])], "servers join content parts differently; combine them into one text"),
    ([user(content=[{"type": "input_audio", "input_audio": {}}])], "content parts must be text or image_url"),
    ([user(content=[TEXT, {"type": "input_audio", "input_audio": {}}])], "content parts must be text or image_url"),
    ([user(content=[])], "content parts must be text or image_url"),
    ([user(content=[{**TEXT, "cache_control": {"type": "ephemeral"}}])], "a text content part must be exactly"),
    ([user(content=[{"type": "text", "text": None}])], "a text content part must be exactly"),
    ([user(content=[{"type": "text", "text": " "}])], "message content must contain text"),
    ([user(unknown=None)], "Extra inputs are not permitted"),
    ([{"role": "assistant", "content": None, "tool_calls": []}], "message content must contain text"),
    (answered(index="0"), "each tool call needs exactly id, type and function"),
    (answered(index=True), "each tool call needs exactly id, type and function"),
    ([{"role": "assistant", "tool_calls": [call(arguments=" ")]}, PLAIN_ANSWERED[1]], "arguments must be a JSON text string"),
    ([{"role": "assistant", "tool_calls": [call(arguments=None)]}, PLAIN_ANSWERED[1]], "arguments must be a JSON text string"),
])
def test_ambiguous_captured_messages_are_refused_with_a_reason(messages, reason):
    assert reason in refused(messages)


def test_null_fields_of_an_offered_tool_are_dropped_and_other_values_are_checked():
    nulls = [{"type": "function", "function": {"name": "f", "description": None, "strict": None, "parameters": None}}]
    assert RequestPackCase.model_validate(case(tools=nulls)).tools == [{"type": "function", "function": {"name": "f"}}]
    kept = [{"type": "function", "function": {"name": "f", "description": "", "strict": False, "parameters": {}}}]
    assert RequestPackCase.model_validate(case(tools=kept)).tools == kept
    assert "unsupported tool function definition fields" in refused(
        VALID, tools=[{"type": "function", "function": {"name": "f", "other": None}}])
    assert "tool function names" in refused(VALID, tools=[{"type": "function", "function": {"name": None}}])


def test_a_saved_turn_holds_128_calls_and_tool_checks_keep_16():
    from giraffe import caps

    def turn(count):
        return [{"role": "assistant", "tool_calls": [call(f"c{n}") for n in range(count)]},
                *({"role": "tool", "tool_call_id": f"c{n}", "content": "r"} for n in range(count))]

    assert len(RequestPackCase.model_validate(case(turn(128))).messages) == 129
    assert "message [0]: tool_calls must list 1 to 128 calls" in refused(turn(129))
    assert caps.MAX_TOOL_CALLS == 16


@pytest.mark.parametrize("message", [
    PLAIN_ANSWERED[0], PLAIN_ANSWERED[1], user(tool_calls=None), user(name="Ana"), user(refusal=None),
    user(content=[TEXT]), {"role": "developer", "content": "Be brief."},
])
@pytest.mark.parametrize("kind", ["fixture", "conversation"])
def test_tool_check_fixtures_keep_plain_messages(kind, message):
    from giraffe.models import ToolConversationFixture, ToolFixture

    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    if kind == "fixture":
        model, base = ToolFixture, {"fixture_id": "f", "tools": [tool], "expected_calls": [{"name": "f"}]}
    else:
        model, base = ToolConversationFixture, {
            "fixture_id": "f", "tools": [tool], "final_content": [{"mode": "contains", "value": "{{observation_id}}"}],
            "steps": [{"expected_calls": [{"name": "f", "arguments": {}, "result": {"id": "{{observation_id}}"}}]}]}
    assert model.model_validate({**base, "messages": [user()]}).messages[0].model_dump() == user()
    with pytest.raises(ValidationError) as error:
        model.model_validate({**base, "messages": [user(), message]})
    uses_tools = message["role"] == "tool" or "tool_calls" in message
    assert not uses_tools or "tool check messages cannot contain tool calls or tool results" in str(error.value)


def test_plan_estimates_count_offered_tools_and_tool_calls(monkeypatch):
    from giraffe import latency, planning
    from giraffe.latency import input_bucket
    from giraffe.load_test import saved_shape_warnings

    big_call = [{"role": "assistant", "tool_calls": [call(arguments=json.dumps({"text": "x" * 8192}))]}, PLAIN_ANSWERED[1]]
    big_tools = [{"type": "function", "function": {"name": "f", "description": "x" * 8192}}]
    load = {"workloads": {"combinations": {"selected": ["long_long"]}}}

    def buckets(question):
        seen = set()
        monkeypatch.setattr(latency, "comparable_latency",
                            lambda *args, **query: seen.add(query["input_bucket"]))
        planning.request_plan(pack_config([question]), observations={"local": [{"cohort": "one"}]})
        return seen

    small = case([user()])
    small.pop("tools")
    assert input_bucket(9000) not in buckets(small)
    assert saved_shape_warnings(pack_config([small], checks=["load"], load_test=load))
    for question in (case(big_call), {**small, "tools": big_tools}):
        assert input_bucket(9000) in buckets(question)
        assert saved_shape_warnings(pack_config([question], checks=["load"], load_test=load)) == []


# --- Locally decided replies, explanations and the shown error ---------------------------------

JUDGE = {"judging": {"judges": [{"name": "j", "url": "http://judge", "model": "m"}]}}


@pytest.mark.parametrize("tool_reply", [True, False])
def test_recovery_keeps_the_score_of_a_tool_call_reply_to_a_judge_question(tmp_path, tool_reply):
    from giraffe.evidence import recover_evidence

    question = case(scorer="judge")
    config = pack_config([question], **JUDGE)
    record = judged_tool_reply().model_copy(update={"tool_call_reply": tool_reply})
    record = score_response(pack_specs(config)[0], record.model_copy(update={"score": None}))
    if not tool_reply:
        record = record.model_copy(update={"score": False, "score_message": "Judged"})
    assert record.evaluation.scorer == "judge" and record.score is False
    now = datetime.now(timezone.utc).isoformat()
    dumped = config.model_dump(mode="json")
    write_metadata(tmp_path, {"id": "r", "state": "interrupted", "started_at": now, "config": dumped,
                              "targets": [{"name": "local", "model": "test", "url": "http://local"}]})
    lines = [{"type": "header", "schema_version": "9", "manifest": {"config": dumped}},
             {"type": "record", "budget_request_slot": 0, "record": record.model_dump(mode="json")}]
    (tmp_path / "evidence.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
    recovered, = recover_evidence(tmp_path, {}).requests
    # A judge outcome is never inferred; a tool-call reply never needed a judge.
    assert (recovered.score, recovered.score_message) == (
        (False, "Answered with a tool call") if tool_reply else (None, None))


@pytest.mark.realtime(reason="an evaluator that ignores cancellation needs the real cleanup window")
async def test_stopped_judging_does_not_count_tool_call_replies():
    from giraffe import runner

    async def never():
        while True:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                if release.is_set():
                    raise

    release = asyncio.Event()
    run = runner._Run(pack_config([case(scorer="judge")], **JUDGE), None, None)
    reply = judged_tool_reply().model_copy(update={"fixture_id": run.pack_specs[0].fixture_id})
    text = reply.model_copy(update={"id": "text", "tool_call_reply": False, "tool_calls": [], "score": None})
    run.records = [reply, text]
    evaluation = asyncio.create_task(never())
    await asyncio.sleep(0)
    try:
        summary = await runner._stop_judging(evaluation, run)
    finally:
        release.set()
        evaluation.cancel()
        await asyncio.gather(evaluation, return_exceptions=True)
    assert (summary["eligible_requests"], summary["judge_calls_total"]) == (1, 1)


def test_an_unscored_tool_call_reply_is_explained_as_one(monkeypatch):
    from giraffe.performance import build_performance

    tool_server(monkeypatch)
    question = case(scorer="none", must_not_contain=["4111"])
    del question["expected"]
    report = simulate(monkeypatch, [question], default_concurrency=2)
    check = next(check for check in report.checks if check.id == "correctness")
    assert check.status == "inconclusive"
    assert "add an answer check to each question the model answered with a tool call" in check.summary
    assert "AI judge" not in check.summary
    text = json.dumps(build_performance(report, target="local"))
    assert "replies were tool calls, and Must not contain alone cannot check them" in text
    assert "no scorer reason" not in text


@pytest.mark.parametrize("rejected_first", [True, False])
def test_a_server_rejection_is_shown_before_other_errors(rejected_first):
    from giraffe import runner

    config = pack_config([case(), case(fixture_id="bad"), case(fixture_id="busy")])
    run = runner._Run(config, None, None)
    target = config.targets[0]

    def rows(spec, **updates):
        return [RequestRecord(id=f"{spec.fixture_id}-{scenario}", scenario=scenario, target=target.name,
                              fixture_id=spec.fixture_id, check_ids=["correctness"],
                              started_at="2026-12-06T00:00:00Z", workload=dict(spec.workload), **updates)
                for scenario in ("pack_control", "pack_loaded")]

    bad, busy, wrong = sorted(run.pack_specs, key=lambda spec: spec.fixture_id)
    rejected = rows(bad, status="failed", valid=False, http_status=400, error_code="server_rejected",
                    error="Server rejected the request: HTTP 400")
    unavailable = rows(busy, status="failed", valid=False, http_status=503, error_code="server_unavailable",
                       error="Server unavailable: HTTP 503")
    run.records = [*rows(wrong, status="completed", valid=True, score=False),
                   *(rejected + unavailable if rejected_first else unavailable + rejected)]
    check = next(check for check in runner._checks(run, target) if check.id == "correctness")
    text = f"{check.summary}\n{check.detail or ''}"
    assert check.status == "fail" and "bad: Server rejected the request: HTTP 400" in text, text
