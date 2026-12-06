"""Paste request: raw chat request bodies become saved questions with four lists and a match check."""

import json
from pathlib import Path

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


def test_stream_options_follow_the_streaming_setting_not_a_difference():
    pasted = body(stream=True, stream_options={"include_usage": True})
    request = one(preview_paste(draft(stream=False), json.dumps(pasted)))
    assert request["match"]["clean"] and request["match"]["differences"] == []
    assert request["ignored"] == [
        {"field": "stream", "reason": "The run's Streaming setting decides streaming."},
        {"field": "stream_options", "reason": "Saved, but sent only while streaming; the run's Streaming setting is off."}]
    streaming = one(preview_paste(draft(), json.dumps(pasted)))
    assert [item["field"] for item in streaming["ignored"]] == ["stream"] and streaming["match"]["clean"]


def test_top_level_nulls_are_ignored_not_saved():
    config = draft(request_options={"temperature": 0.7})
    pasted = body(stop=None, temperature=None, stream_options=None, max_tokens=None, tools=None)
    preview = preview_paste(config, json.dumps(pasted))
    request = one(preview)
    nulls = ["stop", "temperature", "stream_options", "max_tokens", "tools"]
    assert request["ignored"] == [{"field": field, "reason": "Null means server default; not sent."} for field in nulls]
    assert [item["field"] for item in request["kept"]] == ["messages"] and request["rejected"] == []
    saved_case = preview["cases"][0]
    assert saved_case["options"] == {} and "tools" not in saved_case and saved_case.get("max_tokens") is None
    assert request["match"]["clean"], request["match"]
    added = {item["field"]: item["value"] for item in request["added"]}
    # The run-level request_options value is no longer blocked by the pasted null.
    assert added["temperature"] == 0.7 and added["stream_options.include_usage"] is True
    assert one(preview_paste(draft(), json.dumps({"messages": None})))["rejected"][0]["field"] == "messages"


def test_load_test_lists_its_temperature_zero_as_added():
    request = one(preview_paste(draft(checks=["load", "correctness"]), json.dumps(body())))
    load = [item for item in request["added"] if item["field"] == "temperature"]
    assert load == [{"field": "temperature", "value": 0, "reason": (
        "When Load test is selected, saved questions are sent with temperature 0 unless the request "
        "or request_options sets it.")}]
    assert request["match"]["clean"]
    assert not any(item["field"] == "temperature" for item in one(preview_paste(draft(), json.dumps(body())))["added"])
    pasted = one(preview_paste(draft(checks=["load", "correctness"]), json.dumps(body(temperature=0.4))))
    assert not any(item["field"] == "temperature" for item in pasted["added"]) and pasted["match"]["clean"]
    configured = one(preview_paste(draft(checks=["load", "correctness"], request_options={"temperature": 0.9}),
                                   json.dumps(body())))
    assert [item["value"] for item in configured["added"] if item["field"] == "temperature"] == [0.9]


def test_load_only_lists_what_load_test_sends_once():
    config = draft(checks=["load"], test_options={"correctness": {"max_output_tokens": 77}})
    request = one(preview_paste(config, json.dumps(body())))
    fields = [item["field"] for item in request["added"]]
    assert len(fields) == len(set(fields))
    tokens = [item for item in request["added"] if item["field"] == "max_tokens"]
    assert tokens == [{"field": "max_tokens", "value": 128, "reason": (
        "When Load test is selected, saved questions are sent with the run's output limit (max_output_tokens).")}]
    both = one(preview_paste(draft(checks=["load", "correctness"], test_options={
        "correctness": {"max_output_tokens": 77}}), json.dumps(body())))
    fields = [item["field"] for item in both["added"]]
    assert len(fields) == len(set(fields)) and {"field": "max_tokens", "value": 128} in [
        {"field": item["field"], "value": item["value"]} for item in both["added"]]


def test_load_test_added_temperature_is_what_load_test_sends():
    from giraffe.client import build_request_payload
    from giraffe.fixtures import deterministic_options
    from giraffe.models import RunConfig

    preview = preview_paste(draft(checks=["load", "correctness"]), json.dumps(body()))
    config = RunConfig.model_validate({"targets": [TARGET], "checks": ["load", "correctness"],
                                       "request_source": "request_pack",
                                       "request_pack": {"version": 1, "cases": preview["cases"]}})
    spec = pack_specs(config)[0]
    # load_test.py sends saved questions with deterministic_options, as the preview lists.
    spec.options = deterministic_options(config, spec.options)
    assert build_request_payload(config, TARGET["model"], spec)["temperature"] == 0


RESPONSE_ONLY = {"refusal", "audio", "function_call", "annotations"}


def test_openai_sdk_response_only_fields_are_ignored_when_empty():
    sdk = {"role": "assistant", "content": "Hi", "refusal": None, "audio": None, "function_call": None,
           "annotations": [], "tool_calls": None}
    pasted = body(messages=[{"role": "user", "content": "Hello"}, sdk, {"role": "user", "content": "More"}])
    preview = preview_paste(draft(), json.dumps(pasted))
    request = one(preview)
    assert request["ignored"] == [*({"field": f"messages[1].{field}", "reason": "Response-only field, not sent."}
                                    for field in ("refusal", "audio", "function_call", "annotations")),
                                  {"field": "messages[1].tool_calls", "reason": "Null means not set; not sent."}]
    assert not RESPONSE_ONLY.intersection(preview["cases"][0]["messages"][1])
    assert request["match"]["clean"], request["match"]
    for field, value in (("refusal", "I can't"), ("annotations", [{"type": "url_citation"}]),
                         ("function_call", {"name": "f", "arguments": "{}"})):
        bad = one(preview_paste(draft(), json.dumps(body(messages=[
            {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi", field: value}]))))
        assert bad["rejected"] == [{"field": f"messages[1].{field}",
                                    "reason": f'Message field "{field}" is not supported; saving would drop it.'}]


@pytest.mark.parametrize("message,field", [
    ({"role": ["user"], "content": "x"}, "messages[0].role"),
    ({"role": {"a": 1}, "content": "x"}, "messages[0].role"),
    ({"role": "user", "content": [{"type": ["image_url"]}]}, "messages[0].content"),
    ({"role": "user", "content": [{"type": {"a": 1}}]}, "messages[0].content"),
])
def test_non_string_role_or_part_type_is_rejected_not_a_crash(message, field):
    request = one(preview_paste(draft(), json.dumps(body(messages=[message]))))
    assert any(item["field"] == field and item["reason"] for item in request["rejected"]), request["rejected"]
    assert request["case"] is None


def test_jsonl_splits_on_newline_only():
    separators = "a\u2028b\u2029c\u0085d\x0ce\x1cf"
    first = json.dumps(body(messages=[{"role": "user", "content": separators}]), ensure_ascii=False)
    second = json.dumps(body(), ensure_ascii=False)
    preview = preview_paste(draft(), first + "\r\n" + second + "\r\n")
    assert preview["errors"] == [] and preview["can_save"]
    assert [request["line"] for request in preview["requests"]] == [1, 2]
    assert preview["cases"][0]["messages"][0]["content"] == separators


def test_deep_nesting_is_rejected_not_a_crash():
    from giraffe.paste_request import MAX_NESTING

    def nested(depth):
        value = 1
        for _ in range(depth):
            value = {"a": value}
        return value

    allowed = preview_paste(draft(), json.dumps(body(extra_body=nested(MAX_NESTING))))
    assert allowed["can_save"]
    for depth in (MAX_NESTING + 1, 300):
        request = one(preview_paste(draft(), json.dumps(body(extra_body=nested(depth)))))
        assert request["rejected"] == [{"field": "extra_body", "reason": "Nested more than 64 levels deep; "
                                        "saved questions cannot hold it."}]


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
    *((body(metadata={name: "x"}), f"metadata.{name}", "Looks like a credential") for name in (
        "refresh_token", "id_token", "session_token", "sessionToken", "auth_token", "auth", "private_key", "jwt")),
    (body(extra_body={"schema": {"api_key": "x"}}), "extra_body.schema.api_key", "Looks like a credential"),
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


def test_null_token_field_does_not_conflict():
    for pasted in (body(max_tokens=None, max_completion_tokens=5), body(max_tokens=5, max_completion_tokens=None)):
        preview = preview_paste(draft(), json.dumps(pasted))
        request = one(preview)
        assert request["rejected"] == [] and preview["can_save"] and request["match"]["clean"]
        null = next(field for field in ("max_tokens", "max_completion_tokens") if pasted[field] is None)
        assert {"field": null, "reason": "Null means server default; not sent."} in request["ignored"]
    assert one(preview_paste(draft(), json.dumps(body(max_tokens=5, max_completion_tokens=5))))["rejected"] == [
        {"field": "max_completion_tokens", "reason": "max_tokens and max_completion_tokens cannot both be set."}]


def test_names_cannot_outnumber_requests():
    preview = preview_paste(draft(), json.dumps(body()), ["a", "b", "c"])
    assert preview["errors"] == ["3 names given for 1 request; give at most one name per request, in request order."]
    assert not preview["can_save"]
    # The UI sends one (possibly empty) name slot per previewed request.
    assert preview_paste(draft(), json.dumps(body()), ["a", None, " "])["can_save"]


def test_whole_number_floats_save_as_a_browser_saves_them():
    from giraffe.models import RunConfig

    preview = preview_paste(draft(), json.dumps(body(temperature=1.0, top_p=0.5, seed=7)))
    case = preview["cases"][0]
    assert type(case["options"]["temperature"]) is int and case["options"]["top_p"] == 0.5
    assert type(case["weight"]) is int and preview["requests"][0]["case"] == case

    def identity(values):
        return pack_identity(RunConfig.model_validate({"targets": [TARGET], "checks": ["correctness"],
                                                       "request_source": "request_pack",
                                                       "request_pack": {"version": 1, "cases": [values]}}))

    # The browser saves through JSON.parse/JSON.stringify, which writes 1.0 as 1.
    assert identity(case) == identity({**case, "options": {**case["options"], "temperature": 1}})


def test_large_jsonl_is_refused_before_sorting_requests():
    line = json.dumps(body())
    preview = preview_paste(draft(), "\n".join([line] * (MAX_REQUEST_PACK_CASES + 1)))
    assert preview == {"requests": [], "can_save": False, "cases": None, "errors": [
        "Cannot paste request: Saved questions would hold 1,001 of 1,000 allowed questions."]}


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


def test_credential_names_and_response_schema_exemption():
    from giraffe.models import credential_option_paths

    schema = {"type": "object", "properties": {"access_token": {"type": "string"}, "jwt": {"type": "string"}}}
    response = {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}}
    assert credential_option_paths(response) == []
    assert credential_option_paths({"response_format": {"type": "json_object", "schema": schema}}) == []
    assert credential_option_paths({"extra_body": {"schema": schema}}) == [
        "extra_body.schema.properties.access_token", "extra_body.schema.properties.jwt"]
    assert credential_option_paths({"metadata": {"author": "x", "valid": 1, "tokenizer": "y"}}) == []


SECRET_FIELDS = {"type": "object", "properties": {"auth_token": {}, "next_token": {}, "password": {}}}


@pytest.mark.parametrize("options", [
    {"guided_json": SECRET_FIELDS},
    {"extra_body": {"guided_json": SECRET_FIELDS}},
    {"structured_outputs": {"json": SECRET_FIELDS}},
    {"json_schema": SECRET_FIELDS},
    {"extra_body": {"guided_decoding": {"schema": SECRET_FIELDS}}},
    {"text": {"format": {"type": "json_schema", "name": "x", "schema": SECRET_FIELDS}}},
    {"grammar": {"type": "json", "value": SECRET_FIELDS}},
    {"chat_template_kwargs": {"eos_token": "</s>", "bos_token": "<s>", "pad_token": "<pad>"}},
    {"extra_body": {"chat_template_kwargs": {"eos_token": "</s>"}}},
])
def test_schema_and_template_token_options_are_not_credentials(options):
    from giraffe.models import RunConfig, credential_option_paths, validate_pack_options

    assert credential_option_paths(options) == []
    validate_pack_options(options)
    case = {"fixture_id": "a", "scorer": "none", "messages": [{"role": "user", "content": "hi"}], "options": options}
    config = {"targets": [TARGET], "checks": ["correctness"], "request_source": "request_pack",
              "request_pack": {"version": 1, "cases": [case]}, "request_options": options}
    RunConfig.model_validate(config)
    ConfigDraft.model_validate(config)


@pytest.mark.parametrize("options, found", [
    ({"chat_template_kwargs": {"api_token": "x"}}, ["chat_template_kwargs.api_token"]),
    ({"grammar": {"type": "json", "api_key": "x"}}, ["grammar.api_key"]),
    ({"structured_outputs": {"regex": "x", "auth_token": "x"}}, ["structured_outputs.auth_token"]),
    ({"extra_body": {"guided_decoding": {"password": "x"}}}, ["extra_body.guided_decoding.password"]),
    ({"extra_body": {"schema": {"api_key": "x"}}, "headers": {"a": "b"}}, ["extra_body.schema.api_key", "headers"]),
])
def test_credentials_beside_schemas_are_refused_with_their_paths(options, found):
    from giraffe.models import credential_option_paths, validate_pack_options

    assert credential_option_paths(options) == found
    with pytest.raises(ValueError) as error:
        validate_pack_options(options)
    assert str(error.value) == "credential-bearing request options are not allowed: " + ", ".join(found)


@pytest.mark.parametrize("options, found", [
    ({"extra_headers": {"X-Api-Token": "sk-secret"}}, ["extra_headers"]),
    ({"extra_headers": {}}, ["extra_headers"]),
    ({"api_token": "x"}, ["api_token"]), ({"hf_token": "x"}, ["hf_token"]), ({"x-token": "x"}, ["x-token"]),
    ({"client_token": "x"}, ["client_token"]), ({"apiToken": "x"}, ["apiToken"]),
    ({"metadata": {"user_api_token": "abc"}}, ["metadata.user_api_token"]),
    ({"max_tokens": 5, "max_completion_tokens": 5, "logit_bias": {"50256": -100}, "stop_token_ids": [2],
      "skip_special_tokens": True, "token_ids": [1], "prompt_token_ids": [1], "min_tokens": 1}, []),
])
def test_any_name_ending_in_token_is_a_credential(options, found):
    from giraffe.models import credential_option_paths

    assert credential_option_paths(options) == found
    if found:
        request = one(preview_paste(draft(), json.dumps(body(**options))))
        assert [item["field"] for item in request["rejected"]] == found and request["case"] is None


@pytest.mark.parametrize("value", [0.00005, 1e-05, 1e300, -2.5e-7, "😀   ünïcode"])
def test_cli_save_round_trips_values_through_the_config_loader(tmp_path, capsys, value):
    from giraffe.cli_parser import load_configuration
    from giraffe.paste_request import QuestionFile

    request = tmp_path / "request.json"
    request.write_text(json.dumps(body(min_p=value)))
    configuration = tmp_path / "giraffe.json"
    # An existing setting written with JSON escapes, as many editors and tools do.
    configuration.write_text(json.dumps({"targets": [TARGET], "checks": ["correctness"],
                                         "request_options": {"top_p": value}}, ensure_ascii=True))
    assert main(["questions", "paste", "--config", str(configuration), "--file", str(request), "--save"]) == 0
    capsys.readouterr()
    loaded = load_configuration(configuration)
    assert loaded["request_pack"]["cases"][0]["options"]["min_p"] == value
    assert loaded["request_options"]["top_p"] == value
    config = QuestionFile(configuration, None).config()
    assert config.request_pack.cases[0].options["min_p"] == value and config.request_options["top_p"] == value
    assert main(["questions", "answer-check", "--config", str(configuration), "--case", "request-1",
                 "--scorer", "contains", "--expected", "x"]) == 0
    reloaded = load_configuration(configuration)
    assert reloaded["request_pack"]["cases"][0]["options"]["min_p"] == value
    assert reloaded["request_options"]["top_p"] == value


def test_cli_writes_a_yaml_inline_pack_config_to_output(tmp_path, capsys):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(body()))
    configuration = tmp_path / "giraffe.yaml"
    yaml_text = ("targets:\n- {name: local, url: 'http://127.0.0.1:11434/v1', model: m}\nchecks: [correctness]\n"
                 "request_source: request_pack\nrequest_pack:\n  version: 1\n  cases:\n"
                 "  - {fixture_id: q1, messages: [{role: user, content: hi}], scorer: none}\n")
    configuration.write_text(yaml_text)
    paste = ["questions", "paste", "--config", str(configuration), "--file", str(request), "--save"]
    assert main(paste) != 0
    captured = capsys.readouterr()
    # Refused before the preview: nothing claims it is ready to save.
    assert "Ready to save" not in captured.out and "pass --output PATH" in captured.err
    assert "--request-pack PATH" not in captured.err
    assert main([*paste, "--request-pack", str(tmp_path / "p.json")]) != 0
    assert "pass --output PATH" in capsys.readouterr().err
    output = tmp_path / "giraffe-config.json"
    assert main([*paste, "--output", str(output)]) == 0
    assert configuration.read_text() == yaml_text
    written = json.loads(output.read_text())
    assert [case["fixture_id"] for case in written["request_pack"]["cases"]] == ["q1", "request-1"]
    check = ["questions", "answer-check", "--case", "q1", "--scorer", "contains", "--expected", "hi"]
    assert main([*check, "--config", str(configuration)]) != 0
    assert "pass --output PATH" in capsys.readouterr().err
    # An existing --output file is never replaced; the error names the working next step.
    before = output.read_text()
    assert main([*check, "--config", str(configuration), "--output", str(output)]) != 0
    assert f"pass --config {output}" in capsys.readouterr().err and output.read_text() == before
    assert main([*check, "--config", str(output)]) == 0
    assert json.loads(output.read_text())["request_pack"]["cases"][0]["scorer"] == "contains"
    assert main(["validate", "--config", str(output)]) == 0
    assert main([*paste[:-1], "--output", str(output)]) != 0
    assert "--output is used with --save" in capsys.readouterr().err


def test_cli_output_refuses_an_existing_file_before_the_preview(tmp_path, capsys):
    configuration = tmp_path / "giraffe.yaml"
    configuration.write_text("targets:\n- {name: local, url: 'http://127.0.0.1:11434/v1', model: m}\n"
                             "checks: [correctness]\n")
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    first.write_text(json.dumps(body()))
    second.write_text(json.dumps(body(messages=[{"role": "user", "content": "second"}])))
    output = tmp_path / "q.json"
    paste = ["questions", "paste", "--config", str(configuration), "--output", str(output), "--save"]
    assert main([*paste, "--file", str(first), "--name", "a"]) == 0
    capsys.readouterr()
    saved = output.read_text()
    assert main([*paste, "--file", str(second), "--name", "b"]) != 0
    captured = capsys.readouterr()
    assert "Ready to save" not in captured.out and "Saved" not in captured.err + captured.out
    assert f"Configuration already exists: {output}" in captured.err and f"pass --config {output}" in captured.err
    assert output.read_text() == saved
    # The suggested next step adds to the file in place.
    assert main(["questions", "paste", "--config", str(output), "--file", str(second), "--name", "b", "--save"]) == 0
    assert [case["fixture_id"] for case in json.loads(output.read_text())["request_pack"]["cases"]] == ["a", "b"]


def test_cli_stdin_config_and_file_are_refused_together(tmp_path, capsys, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(body())))
    assert main(["questions", "paste", "--config", "-", "--file", "-"]) != 0
    assert "--config and --file cannot both read stdin" in capsys.readouterr().err


def test_stdin_json_config_reads_as_a_json_file(tmp_path, monkeypatch):
    import io

    from giraffe.cli_parser import load_configuration

    text = '{"targets": [], "request_options": {"min_p": 1e-05}}'
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    assert load_configuration(Path("-"))["request_options"]["min_p"] == 1e-05
    monkeypatch.setattr("sys.stdin", io.StringIO("targets: []\nchecks: [correctness]\n"))
    assert load_configuration(Path("-")) == {"targets": [], "checks": ["correctness"]}


def test_invalid_json_config_is_a_clear_error(tmp_path):
    from giraffe.cli_parser import load_configuration

    configuration = tmp_path / "giraffe.json"
    configuration.write_text('{"targets": [}')
    with pytest.raises(ValueError, match=r"Invalid JSON configuration: .* \(line 1, column 14\)"):
        load_configuration(configuration)


def test_cli_save_keeps_file_mode_and_writes_through_symlinks(tmp_path, capsys):
    import os
    import stat

    request = tmp_path / "request.json"
    request.write_text(json.dumps(body()))
    real = tmp_path / "real" / "giraffe.json"
    real.parent.mkdir()
    real.write_text(json.dumps({"targets": [TARGET], "checks": ["correctness"]}))
    os.chmod(real, 0o640)
    link = tmp_path / "giraffe.json"
    link.symlink_to(real)
    assert main(["questions", "paste", "--config", str(link), "--file", str(request), "--save"]) == 0
    assert link.is_symlink() and os.readlink(link) == str(real)
    assert stat.S_IMODE(real.stat().st_mode) == 0o640
    assert json.loads(real.read_text())["request_pack"]["cases"][0]["fixture_id"] == "request-1"
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"targets": [TARGET], "checks": ["correctness"]}))
    pack = tmp_path / "pack.json"
    pack.write_text(json.dumps({"version": 1, "cases": [saved("q0")]}))
    os.chmod(pack, 0o664)
    assert main(["questions", "paste", "--config", str(plain), "--file", str(request), "--save",
                 "--request-pack", str(pack)]) == 0
    assert stat.S_IMODE(pack.stat().st_mode) == 0o664
    capsys.readouterr()
