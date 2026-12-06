"""Saved questions with tool messages: validation, sending, replies and stack details."""

import json

import httpx
import pytest
from pydantic import ValidationError

from giraffe.client import LLMClient
from giraffe.dataset_import import preview_dataset, try_example_config
from giraffe.fixtures import score_response
from giraffe.models import ConfigDraft, RequestPackCase, RequestPackMessage, RequestRecord, RunConfig, Target
from giraffe.question_stack import message_chars, stack_details, stack_text, tools_chars
from giraffe.request_pack import pack_specs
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
    return RunConfig(targets=[Target(name="local", url="http://local", model="test")], checks=["correctness"],
                     request_source="request_pack", request_pack={"version": 1, "cases": cases}, **updates)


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
    assert record.first_output_ms is None and record.first_token_ms is None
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


@pytest.mark.parametrize("status", [400, 500])
def test_server_rejection_names_the_server_reason(monkeypatch, status):
    def rejection(payload):
        return httpx.Response(status, json={"error": {"message": "tools param  requires\n--jinja flag"}})

    record, _, spec = execute(monkeypatch, rejection)
    assert record.error == f"Server rejected the request: HTTP {status}: tools param requires --jinja flag"
    from giraffe.request_outcome import request_outcome
    assert request_outcome(record) == "failed" and score_response(spec, record).score is None


@pytest.mark.parametrize("body,expected", [
    ({"detail": "x" * 400}, "Server rejected the request: HTTP 422: " + "x" * 299 + "…"),
    ({"error": "bad request"}, "Server rejected the request: HTTP 422: bad request"),
    ({}, "Server rejected the request: HTTP 422"),
])
def test_server_rejection_reason_is_bounded_and_optional(monkeypatch, body, expected):
    record, _, _ = execute(monkeypatch, lambda payload: httpx.Response(422, json=body))
    assert record.error == expected


@pytest.mark.parametrize("status", [401, 429, 503])
def test_auth_rate_limit_and_unavailable_keep_their_labels(monkeypatch, status):
    record, _, _ = execute(monkeypatch, lambda payload: httpx.Response(status, json={"error": {"message": "no"}}))
    assert record.error == f"HTTP {status}"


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
                                 error="Server rejected the request: HTTP 500: tools param requires --jinja flag", **base)]
    pack = runner._pack_results(run, target)
    quiet = pack["cases"][0]["quiet"]
    assert quiet["errors"] == 1 and quiet["correct"] == quiet["scored"] == 1
    assert pack["cases"][0]["loaded"]["errors"] == 0
    check = next(check for check in runner._checks(run, target) if check.id == "correctness")
    assert "1 error, not counted as wrong answers." in check.summary
    assert "Server rejected the request: HTTP 500: tools param requires --jinja flag" in check.summary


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
    assert lines[4] == '[3] Tool result · 21 chars · answers call_1 (get_order) · "{\\"status\\":\\"refunded\\"}"'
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
                           valid=True, tool_calls=[call("call_2")], workload=dict(spec.workload))
    record = score_response(spec, record)
    summary = await judge_records(config, [record], [spec])
    assert summary["eligible_requests"] == 0 and summary["judge_calls_total"] == 0
    assert record.score is False and record.score_message == "Answered with a tool call"
