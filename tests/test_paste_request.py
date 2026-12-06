"""Paste request: raw chat request bodies become saved questions with four lists and a match check."""

import json

import httpx
import pytest
from pydantic import ValidationError

from giraffe.cli import main
from giraffe.models import MAX_REQUEST_PACK_CASES, ConfigDraft, RequestPack, RequestPackCase
from giraffe.paste_request import preview_paste
from giraffe.question_stack import stack_details, stack_text
from giraffe.question_variants import pack_bytes
from giraffe.request_pack import pack_identity, pack_specs
from tests.test_question_tools import execute, pack_config

TOOLS = [{"type": "function", "function": {
    "name": "lookup_order", "description": "Look up an order",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}]
MESSAGES = [
    {"role": "system", "content": "You are a support agent."},
    {"role": "user", "content": "Where is my refund for order 1234?"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
        "name": "lookup_order", "arguments": "{\"order_id\": \"1234\"}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "{\"status\": \"refunded\"}"},
    {"role": "user", "content": "When will it arrive?"},
]
BODY = {"model": "gpt-4o", "stream": True, "n": 1, "messages": MESSAGES, "tools": TOOLS, "tool_choice": "auto",
        "max_completion_tokens": 512, "temperature": 0.2}
TARGET = {"name": "local", "url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:7b-instruct"}


def draft(cases=None, **updates):
    values = {"targets": [TARGET], "checks": ["correctness"], **updates}
    if cases is not None:
        values.update(request_source="request_pack", request_pack={"version": 1, "cases": cases})
    return ConfigDraft.model_validate(values)


def saved(fixture_id):
    return {"fixture_id": fixture_id, "messages": [{"role": "user", "content": "hi"}], "scorer": "none"}


def body(**updates):
    return {"messages": [{"role": "user", "content": "Hello"}], **updates}


def one(preview):
    assert len(preview["requests"]) == 1
    return preview["requests"][0]


def test_realistic_body_matches_with_correct_lists():
    preview = preview_paste(draft(), json.dumps(BODY))
    request = one(preview)
    assert request["line"] is None and request["name"] == "request-1"
    assert request["kept"] == [{"field": "messages", "detail": "5 messages"}, {"field": "tools", "detail": "1 tool"},
                               {"field": "tool_choice", "detail": '"auto"'},
                               {"field": "max_completion_tokens", "detail": "512"},
                               {"field": "temperature", "detail": "0.2"}]
    assert [item["field"] for item in request["ignored"]] == ["model", "stream", "n"]
    # Tools are sent, so the logprobs probe never applies; no token limit is added.
    assert request["added"] == [{"field": "stream_options.include_usage", "value": True,
                                 "reason": "Streaming runs ask the server to report token usage."}]
    assert request["rejected"] == []
    assert request["match"] == {"clean": True, "text": "Matches the pasted request", "differences": []}
    assert preview["errors"] == [] and preview["can_save"]
    case = RequestPackCase.model_validate(preview["cases"][0])
    assert case.scorer == "none" and "expected" not in preview["cases"][0]
    assert case.max_completion_tokens == 512 and case.max_tokens is None
    assert case.options == {"tool_choice": "auto", "temperature": 0.2} and case.tools == TOOLS
    # Messages are stored exactly: content null stays null.
    assert preview["cases"][0]["messages"] == MESSAGES
    assert request["stack"] == stack_details(case)


def test_saved_case_sends_max_completion_tokens_and_not_max_tokens(monkeypatch):
    case = preview_paste(draft(), json.dumps(BODY))["cases"][0]
    reply = lambda payload: httpx.Response(200, json={"choices": [{"message": {"content": "Soon"},  # noqa: E731
                                                                   "finish_reason": "stop"}]})
    _, calls, _ = execute(monkeypatch, reply, config=pack_config([case]))
    assert calls[0]["max_completion_tokens"] == 512 and "max_tokens" not in calls[0]
    assert calls[0]["messages"] == MESSAGES and calls[0]["tools"] == TOOLS and calls[0]["tool_choice"] == "auto"
    monkeypatch.undo()
    _, plain, _ = execute(monkeypatch, reply, config=pack_config([saved("plain")], max_output_tokens=77))
    assert plain[0]["max_tokens"] == 77 and "max_completion_tokens" not in plain[0]


def test_token_limit_rules_and_old_packs_dump_identically():
    with pytest.raises(ValidationError, match="max_tokens and max_completion_tokens cannot both be set"):
        RequestPackCase.model_validate({**saved("a"), "max_tokens": 5, "max_completion_tokens": 5})
    old = {"version": 1, "cases": [{**saved("a"), "max_tokens": 9, "options": {"temperature": 0}}]}
    dumped = RequestPack.model_validate(old).model_dump(mode="json")
    assert "max_completion_tokens" not in dumped["cases"][0]
    assert RequestPack.model_validate(dumped).model_dump(mode="json") == dumped
    config = pack_config(old["cases"])
    assert "token_field" not in pack_specs(config)[0].workload
    newer = pack_config([{**saved("a"), "max_completion_tokens": 9, "options": {"temperature": 0}}])
    assert pack_specs(newer)[0].max_tokens == 9 and pack_specs(newer)[0].workload["token_field"] == "max_completion_tokens"
    # The same limit under another name is a different request.
    assert pack_identity(newer)["sha256"] != pack_identity(config)["sha256"]


def test_no_token_limit_and_run_options_are_added():
    config = draft(request_options={"top_p": 0.9}, max_output_tokens=64)
    request = one(preview_paste(config, json.dumps(body())))
    added = {item["field"]: item for item in request["added"]}
    assert added["max_tokens"]["value"] == 64 and "output limit" in added["max_tokens"]["reason"]
    assert added["top_p"]["reason"] == "Run setting request_options.top_p; the pasted request did not set it."
    assert added["stream_options.include_usage"]["value"] is True
    # Plain text with streaming: the token-evidence probe may add logprobs, so it is listed with when.
    assert added["logprobs"]["value"] is True and "probe" in added["logprobs"]["reason"]
    assert request["match"]["clean"]


def test_dropped_values_are_differences():
    request = one(preview_paste(draft(stream=False), json.dumps(body(stop=None, stream_options={"include_usage": True}))))
    assert not request["match"]["clean"] and request["match"]["text"] == "Differs from the pasted request"
    assert {item["field"] for item in request["match"]["differences"]} == {"stop", "stream_options"}


def test_numbers_compare_as_json_numbers():
    request = one(preview_paste(draft(), json.dumps(body(temperature=1.0, top_p=1, logprobs=False))))
    assert request["match"]["clean"]
    from giraffe.paste_request import _same

    # The UI saves through JavaScript numbers, where 1.0 comes back as 1.
    assert _same(1, 1.0) and not _same(True, 1) and not _same(False, 0) and not _same([1], [True])


def test_integers_a_browser_would_round_are_rejected():
    request = one(preview_paste(draft(), json.dumps(body(seed=2 ** 53, metadata={"ids": [1, -(2 ** 60)]},
                                                          temperature=0.5))))
    assert request["rejected"] == [
        {"field": "seed", "reason": "Whole numbers beyond ±9,007,199,254,740,991 cannot be stored exactly."},
        {"field": "metadata.ids[1]", "reason": "Whole numbers beyond ±9,007,199,254,740,991 cannot be stored exactly."}]
    assert [item["field"] for item in request["kept"]] == ["messages", "temperature"]
    assert request["case"] is None
    assert one(preview_paste(draft(), json.dumps(body(seed=2 ** 53 - 1))))["rejected"] == []


def test_model_mismatch_warns_per_target():
    second = {**TARGET, "name": "other", "model": "gpt-4o"}
    request = one(preview_paste(draft(targets=[TARGET, second]), json.dumps(BODY)))
    assert request["warnings"] == ['Pasted model "gpt-4o" differs from target "local" model "qwen2.5:7b-instruct".']


@pytest.mark.parametrize("pasted,field,reason", [
    (body(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}]),
     "messages[0].content", "Images are not supported"),
    (body(messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}]),
     "messages[0].content", "Multi-part content is not supported"),
    (body(messages=[{"role": "developer", "content": "hi"}]), "messages[0].role", 'Role "developer" is not supported'),
    (body(messages=[{"role": "user", "content": "hi", "name": "bob"}]), "messages[0].name",
     'Message field "name" is not supported'),
    (body(api_key="sk-1"), "api_key", "Looks like a credential"),
    (body(extra_body={"headers": {"x": "y"}}), "extra_body.headers", "Looks like a credential"),
    (body(max_tokens=5, max_completion_tokens=5), "max_completion_tokens", "cannot both be set"),
    (body(max_tokens=0), "max_tokens", "whole number of at least 1"),
    ({"model": "m"}, "messages", "Missing"),
    (body(messages=[{"role": "tool", "tool_call_id": "c9", "content": "r"}]), "messages[0]",
     "no earlier tool call has that ID"),
])
def test_rejected_fields_name_the_path_and_block_saving(pasted, field, reason):
    preview = preview_paste(draft(), json.dumps(pasted))
    request = one(preview)
    assert any(item["field"] == field and reason in item["reason"] for item in request["rejected"]), request["rejected"]
    assert request["match"] is None and request["case"] is None and request["stack"] is None
    assert not preview["can_save"] and preview["cases"] is None


def test_jsonl_saves_all_or_none_with_default_names_skipping_saved_ids():
    lines = "\n".join(json.dumps(body(messages=[{"role": "user", "content": f"q{n}"}])) for n in range(3))
    preview = preview_paste(draft([saved("request-1")]), lines + "\n\n")
    assert [request["name"] for request in preview["requests"]] == ["request-2", "request-3", "request-4"]
    assert [request["line"] for request in preview["requests"]] == [1, 2, 3]
    assert preview["can_save"] and len(preview["cases"]) == 3
    bad = preview_paste(draft(), lines + "\n" + json.dumps(body(api_key="x")))
    assert not bad["can_save"] and bad["cases"] is None
    assert [request["case"] is not None for request in bad["requests"]] == [True, True, True, False]
    broken = preview_paste(draft(), lines + "\n{not json")
    assert not broken["can_save"] and broken["errors"][0].startswith("Line 4: not valid JSON")


@pytest.mark.parametrize("text,error", [
    ("", "Nothing to preview"), ("[1, 2]", "Paste one request object"),
    ('{"messages": [], "messages": []}', "duplicate field names"), ('{"temperature": NaN}', "finite numbers"),
    ('{"temperature": 1e999}', "finite numbers"), ('{"messages": [', "Not valid JSON"),
])
def test_file_level_errors(text, error):
    preview = preview_paste(draft(), text)
    assert preview["requests"] == [] and error in preview["errors"][0] and not preview["can_save"]


def test_name_clashes_are_refused():
    preview = preview_paste(draft([saved("refund")]), json.dumps(body()), ["refund"])
    assert preview["errors"] == ['Name "refund" is already used by a saved question.'] and not preview["can_save"]
    twice = preview_paste(draft(), json.dumps(body()) + "\n" + json.dumps(body()), ["dup", "dup"])
    assert twice["errors"] == ['Name "dup" is used by more than one pasted request.']
    named = preview_paste(draft(), json.dumps(body()) + "\n" + json.dumps(body()), ["request-1", None])
    assert [request["name"] for request in named["requests"]] == ["request-1", "request-2"] and named["can_save"]


def test_capacity_is_refused_with_numbers():
    full = draft([saved(f"q{n}") for n in range(MAX_REQUEST_PACK_CASES)])
    preview = preview_paste(full, json.dumps(body()))
    assert preview["errors"] == ["Cannot paste request: Saved questions would hold 1,001 of 1,000 allowed questions."]
    large = {**saved("large"), "messages": [{"role": "user", "content": "x" * 600_000}]}
    big = preview_paste(draft([large]), json.dumps(body(messages=[{"role": "user", "content": "y" * 500_000}])))
    size = pack_bytes([large, big["requests"][0]["case"]])
    assert not big["can_save"] and big["errors"] == [
        f"Cannot paste request: Saved questions would use {size:,} of 1,048,576 allowed bytes."]


def test_cli_paste_preview_save_and_answer_check(tmp_path, capsys):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(BODY))
    configuration = tmp_path / "giraffe.json"
    configuration.write_text(json.dumps({"targets": [TARGET], "checks": ["correctness"]}))
    arguments = ["questions", "paste", "--config", str(configuration), "--file", str(request)]
    assert main(arguments) == 0
    text = capsys.readouterr().out
    assert "Match check: Matches the pasted request" in text and "Answer check: No answer check" in text
    case = RequestPackCase.model_validate(preview_paste(draft(), json.dumps(BODY))["cases"][0])
    assert stack_text(case) in text
    assert main([*arguments, "--output-format", "json"]) == 0
    assert json.loads(capsys.readouterr().out) == preview_paste(draft(), json.dumps(BODY))
    assert "request_pack" not in json.loads(configuration.read_text())

    assert main([*arguments, "--name", "refund", "--save"]) == 0
    written = json.loads(configuration.read_text())
    assert written["request_source"] == "request_pack" and written["request_pack"]["cases"][0]["fixture_id"] == "refund"
    assert written["request_pack"]["cases"][0]["messages"] == MESSAGES
    capsys.readouterr()
    assert main([*arguments, "--name", "refund", "--save"]) == 4
    assert 'Name "refund" is already used by a saved question.' in capsys.readouterr().out

    check = ["questions", "answer-check", "--config", str(configuration), "--case", "refund"]
    assert main([*check, "--scorer", "contains", "--expected", "refunded"]) == 0
    updated = json.loads(configuration.read_text())["request_pack"]["cases"][0]
    assert updated["scorer"] == "contains" and updated["expected"] == "refunded"
    assert updated["max_completion_tokens"] == 512
    assert main([*check, "--scorer", "exact"]) != 0
    assert "requires a non-empty expected answer" in capsys.readouterr().err
    assert main([*check, "--scorer", "none"]) == 0
    assert "expected" not in json.loads(configuration.read_text())["request_pack"]["cases"][0]


def test_cli_saves_to_request_pack_file_and_refuses_yaml_config(tmp_path, capsys):
    lines = tmp_path / "requests.jsonl"
    lines.write_text(json.dumps(body()) + "\n" + json.dumps(body(temperature=0)) + "\n")
    configuration = tmp_path / "giraffe.yaml"
    configuration.write_text("targets:\n- name: local\n  url: http://local\n  model: test\nchecks: [correctness]\n")
    arguments = ["questions", "paste", "--config", str(configuration), "--file", str(lines), "--save"]
    assert main(arguments) != 0
    assert "pass --request-pack PATH" in capsys.readouterr().err
    pack = tmp_path / "questions.json"
    assert main([*arguments, "--request-pack", str(pack)]) == 0
    assert [case["fixture_id"] for case in json.loads(pack.read_text())["cases"]] == ["request-1", "request-2"]
    assert main([*arguments, "--request-pack", str(pack)]) == 0
    assert [case["fixture_id"] for case in json.loads(pack.read_text())["cases"]] == [
        "request-1", "request-2", "request-3", "request-4"]
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(body()) + "\n" + json.dumps(body(api_key="x")) + "\n")
    capsys.readouterr()
    assert main(["questions", "paste", "--config", str(configuration), "--file", str(bad), "--save",
                 "--request-pack", str(pack), "--output-format", "json"]) == 4
    assert not json.loads(capsys.readouterr().out)["can_save"]
    assert len(json.loads(pack.read_text())["cases"]) == 4


def test_web_preview_endpoint(tmp_path):
    from starlette.testclient import TestClient

    from giraffe.web import create_app

    config = draft([saved("request-1")]).model_dump(mode="json")
    # No lifespan: the preview needs no run loop, and the lifespan's timers would really wait.
    client = TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787")
    response = client.post("/api/questions/paste/preview", json={"config": config, "text": json.dumps(BODY)})
    assert response.status_code == 200
    result = response.json()
    assert result["requests"][0]["name"] == "request-2" and result["requests"][0]["match"]["clean"]
    assert result["can_save"] and result["cases"][0]["max_completion_tokens"] == 512
    named = client.post("/api/questions/paste/preview",
                        json={"config": config, "text": json.dumps(BODY), "names": ["request-1"]})
    assert named.json()["errors"] == ['Name "request-1" is already used by a saved question.']
    invalid = client.post("/api/questions/paste/preview", json={"config": {"targets": []}, "text": "{}"})
    assert invalid.status_code == 422
