"""A request that asked for no reasoning is compared with the reasoning in its reply."""

import json

import httpx
import pytest

from giraffe import reason_codes as rc
from giraffe.caps import DEFAULT_HTML_REQUEST_DETAILS
from giraffe.cli_parser import load_report
from giraffe.fixtures import score_response
from giraffe.report_html import WRITTEN, write_report_html
from giraffe.reporting import write_report
from giraffe.request_pack import pack_specs
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_performance import summary
from tests.test_question_tools import execute, pack_config, respond_with
from tests.test_report_export import mount
from tests.test_request_prefill_comparison import timed_report
from tests.test_tool_conversations import config as tool_config
from tests.test_ux_results import run_render_checks
from tests.virtual_clock import run_virtual

EFFORT_NONE = {"reasoning_effort": "none"}
THINKING_FALSE = {"chat_template_kwargs": {"enable_thinking": False}}


def reply(message, *, usage=None, finish="stop"):
    def respond(payload):
        body = {"usage": usage} if usage else {}
        if not payload["stream"]:
            return httpx.Response(200, json={**body, "choices": [{"message": message, "finish_reason": finish}]})
        rows = [{"choices": [{"delta": message, "finish_reason": None}]}]
        rows.append({**body, "choices": [{"delta": {}, "finish_reason": finish}]})
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text="".join(f"data: {json.dumps(row)}\n\n" for row in rows) + "data: [DONE]\n\n")
    return respond


def ask(monkeypatch, response, run_options=None, question_options=None, *, stream=False):
    config = pack_config([{"fixture_id": "sum", "scorer": "exact", "expected": "4",
                           "messages": [{"role": "user", "content": "2+2?"}], "options": question_options or {}}],
                         request_options=run_options or {}, stream=stream)
    spec = pack_specs(config)[0]
    record, calls, _ = execute(monkeypatch, response, config=config, spec=spec)
    return score_response(spec, record), calls[0]


def found(record):
    check = record.reasoning_off
    return check and (check.setting, check.result, check.evidence)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("message,evidence", [
    ({"reasoning_content": "Two and two.", "content": "4"}, ["field"]),
    ({"reasoning": "Two and two.", "content": "4"}, ["field"]),
    ({"content": "<think>Two and two.</think>4"}, ["inline"]),
    ({"content": "Two and two.</think>4"}, ["inline"]),
    ({"reasoning_content": "\n", "reasoning": "Two and two.", "content": "4"}, ["field"]),
    ({"reasoning_content": "<think></think>", "reasoning": "Two and two.", "content": "4"}, ["field"]),
    ({"reasoning_details": [{"type": "reasoning.text", "text": "Two and two."}], "content": "4"}, ["field"]),
    ({"reasoning_details": [{"type": "reasoning.summary", "summary": "Adds."}], "content": "4"}, ["field"]),
])
def test_reasoning_in_a_correct_answer_is_a_mismatch(monkeypatch, message, evidence, stream):
    record, _ = ask(monkeypatch, reply(message), EFFORT_NONE, stream=stream)
    assert found(record) == ('reasoning_effort: "none"', "mismatch", evidence)
    assert record.valid and record.score is True


@pytest.mark.parametrize("content", ["4", "<think>\n\n</think>\n\n4", "</think>4"])
def test_a_reply_without_reasoning_text_shows_none_observed(monkeypatch, content):
    record, _ = ask(monkeypatch, reply({"reasoning_content": "", "content": content}), THINKING_FALSE)
    assert found(record) == ("chat_template_kwargs.enable_thinking: false", "not_observed", [])
    assert record.score is True


@pytest.mark.parametrize("options", [
    {}, {"reasoning_effort": "low"}, {"reasoning_effort": "minimal"}, {"include_reasoning": False},
    {"chat_template_kwargs": {"enable_thinking": True}}, {"chat_template_kwargs": "enable_thinking"},
    {"chat_template_kwargs.enable_thinking": False}, {"reasoning.effort": "none"}])  # Not the nested settings.
def test_a_request_without_an_off_setting_reports_nothing(monkeypatch, options):
    record, _ = ask(monkeypatch, reply({"reasoning_content": "Two and two.", "content": "4"}), options)
    assert record.reasoning_off is None and "reasoning_off" not in record.model_dump()


@pytest.mark.parametrize("options,setting", [
    ({"think": False}, "think: false"),
    ({"enable_thinking": False}, "enable_thinking: false"),
    ({"thinking": {"type": "disabled"}}, 'thinking.type: "disabled"'),
    ({"reasoning": {"effort": "none"}}, 'reasoning.effort: "none"'),
    ({"reasoning": {"reasoning_effort": "none"}}, 'reasoning.reasoning_effort: "none"'),
    ({"reasoning": {"enabled": False}}, "reasoning.enabled: false"),
    ({"reasoning": {"enable": False}}, "reasoning.enable: false"),
    ({"reasoning_effort": "off"}, 'reasoning_effort: "off"'),
    ({"chat_template_kwargs": {"thinking": False}}, "chat_template_kwargs.thinking: false"),
    ({"chat_template_kwargs": {"reasoning_effort": "none"}}, 'chat_template_kwargs.reasoning_effort: "none"'),
    # Opposite settings: servers differ on which one wins.
    ({**EFFORT_NONE, "chat_template_kwargs": {"enable_thinking": True}}, 'reasoning_effort: "none"'),
    ({**THINKING_FALSE, "reasoning_effort": "high"}, "chat_template_kwargs.enable_thinking: false"),
])
def test_an_unverified_setting_is_never_a_mismatch(monkeypatch, options, setting):
    record, _ = ask(monkeypatch, reply({"reasoning_content": "Two and two.", "content": "4"}), options)
    assert found(record) == (setting, "unverified_setting", ["field"])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("question", [
    {"reasoning": {"effort": "high"}}, {"reasoning": {"reasoning_effort": "high"}},  # OpenRouter, SGLang
    {"reasoning": {"enabled": True}}, {"reasoning": {"enable": True}}, {"reasoning": {"max_tokens": 1024}},
    {"reasoning": "high"}, {"thinking": {"type": "enabled"}}, {"thinking": {"budget_tokens": 1024}},
    {"thinking_token_budget": 1024},  # vLLM
    {"reasoning_budget_tokens": 1024}, {"thinking_budget_tokens": 1024},  # llama.cpp
    {"chat_template_kwargs": {"reasoning_effort": "high"}}, {"chat_template_kwargs": {"thinking_budget": 1024}},
    # Ollama lets any reasoning object replace reasoning_effort; OpenRouter reads {} as include_reasoning.
    {"reasoning": {}}, {"reasoning": {"effort": None}}, {"thinking": {}}, {"chat_template_kwargs": {"enable_thinking": None}},
    {"a_future_thinking_setting": True}])
def test_another_reasoning_setting_makes_a_recognized_one_unverified(monkeypatch, question, stream):
    record, payload = ask(monkeypatch, reply({"reasoning_content": "Two and two.", "content": "4"}), EFFORT_NONE,
                          question, stream=stream)
    assert payload.items() >= {**EFFORT_NONE, **question}.items()
    assert found(record) == ('reasoning_effort: "none"', "unverified_setting", ["field"])


@pytest.mark.parametrize("others", [
    THINKING_FALSE, {"think": False}, {"reasoning": {"effort": "none"}}, {"chat_template_kwargs": {}},
    {"temperature": 0, "chat_template_kwargs": {"tone": "brief"}},
    {"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {
        "type": "object", "properties": {"reasoning": {"type": "string"}}}}}}])
def test_settings_that_do_not_ask_for_reasoning_keep_the_mismatch(monkeypatch, others):
    record, _ = ask(monkeypatch, reply({"reasoning_content": "Two and two.", "content": "4"}), {**EFFORT_NONE, **others})
    assert found(record) == ('reasoning_effort: "none"', "mismatch", ["field"])


@pytest.mark.parametrize("message,evidence", [
    ({"content": None, "reasoning_details": [{"type": "reasoning.text", "text": "Need weather."}]}, ["field"]),
    ({"content": "<think>Need weather.</think>Checking.", "function_call": None}, ["inline"]),
])
def test_a_tool_conversation_reply_that_is_rejected_still_shows_its_reasoning(monkeypatch, message, evidence):
    send = httpx.AsyncHTTPTransport.handle_async_request

    async def handle(transport, request):
        payload = json.loads(request.content or "{}")
        if not payload.get("tools"):
            return await send(transport, request)
        return reply({"role": "assistant", **message, "tool_calls": [{
            "index": 0, "id": "call-1", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Warsaw"}'}}]}, finish="tool_calls")(payload)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    with SimEndpoint() as endpoint:
        report = run_virtual(monkeypatch, run_suite(tool_config(endpoint, request_options=EFFORT_NONE)))
    records = [record for record in report.requests if record.workload.get("selection") == "conversation"]
    assert {record.stream for record in records} == {False, True}
    for record in records:
        assert (record.status, record.error_code) == ("failed", rc.INVALID_ASSISTANT_MESSAGE)
        assert found(record) == ('reasoning_effort: "none"', "mismatch", evidence)


@pytest.mark.parametrize("message,evidence", [
    ({"reasoning_content": "Two and two.", "content": "4"}, ["field"]),
    ({"content": "<think>Two and two.</think>4"}, ["inline"]),
    ({"reasoning_content": "Two and two.", "content": "<think>Two and two.</think>4"}, ["field", "inline"]),
])
@pytest.mark.parametrize("choices", [
    lambda choice: [{**choice, "index": 1}], lambda choice: [{"message": {"content": "4"}}, choice],
])
def test_a_reply_rejected_before_its_message_is_read_still_shows_its_reasoning(monkeypatch, choices, message, evidence):
    body = {"choices": choices({"message": message, "finish_reason": "stop"})}
    record, _ = ask(monkeypatch, lambda _: httpx.Response(200, json=body), EFFORT_NONE)
    assert (record.status, record.error_code, record.output) == ("failed", rc.INVALID_CHOICES, "")
    assert found(record)[1:] == ("mismatch", evidence)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reported,result", [
    ({"completion_tokens_details": {"reasoning_tokens": 8}}, "unverified_usage"),
    ({"reasoning_tokens": 8}, "unverified_usage"),  # SGLang
    ({"reasoning_tokens": 0}, "not_observed"),
])
def test_reported_tokens_without_text_are_unverified(monkeypatch, reported, result, stream):
    usage = {"prompt_tokens": 5, "completion_tokens": 9, **reported}
    record, _ = ask(monkeypatch, reply({"content": "4"}, usage=usage), EFFORT_NONE, stream=stream)
    assert found(record)[1:] == (result, []) and record.score is True


@pytest.mark.parametrize("details", [
    None, "", [], [None, "text"], [{"type": "reasoning.text", "text": None}],
    [{"type": "reasoning.encrypted", "data": "c2VjcmV0"}]])
def test_reasoning_details_without_readable_text_are_not_a_mismatch(monkeypatch, details):
    record, _ = ask(monkeypatch, reply({"reasoning_details": details, "content": "4"}), EFFORT_NONE)
    assert found(record)[1:] == ("not_observed", []) and record.score is True


def test_reasoning_details_in_their_own_stream_event_are_a_mismatch(monkeypatch):
    parts = [{"reasoning_details": [{"type": "reasoning.text", "text": text}]} for text in ("Two ", "and two.")]
    record, _ = ask(monkeypatch, streamed(*parts, {"content": "4"}), EFFORT_NONE, stream=True)
    assert found(record)[1:] == ("mismatch", ["field"]) and record.score is True


@pytest.mark.parametrize("earlier", [
    {"completion_tokens": 12}, {},
    {"completion_tokens": 1},  # xAI counts reasoning tokens outside completion_tokens.
])
def test_tokens_reported_before_the_final_usage_event_still_count(monkeypatch, earlier):
    usage = {"prompt_tokens": 5, "completion_tokens": 12}
    rows = [{"choices": [{"delta": {"content": "4"}, "finish_reason": None}],
             "usage": {"prompt_tokens": 5, **earlier, "completion_tokens_details": {"reasoning_tokens": 10}}},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]}, {"choices": [], "usage": usage}]
    record, _ = ask(monkeypatch, lambda _: httpx.Response(
        200, headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(row)}\n\n" for row in rows) + "data: [DONE]\n\n"), EFFORT_NONE, stream=True)
    assert record.reasoning_tokens is None and record.score is True
    assert found(record)[1:] == ("unverified_usage", [])
    assert record.missing_reasons["first_reasoning_ms"] == "reasoning_untimed"


def streamed(*deltas):
    rows = [{"choices": [{"delta": delta, "finish_reason": None}]} for delta in deltas]
    rows.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    return lambda _: httpx.Response(200, headers={"content-type": "text/event-stream"}, text="".join(
        f"data: {json.dumps(row)}\n\n" for row in rows) + "data: [DONE]\n\n")


@pytest.mark.parametrize("fields,expected", [
    ({"reasoning_content": "<think></think>", "reasoning": "Two"}, ("mismatch", ["field"])),
    ({"reasoning_content": "Two", "reasoning": "<think></think>"}, ("mismatch", ["field"])),
    ({"reasoning_content": "<think></think>", "reasoning": "<think></think>"}, ("not_observed", [])),
    ({"reasoning": "<think>\n</think>"}, ("not_observed", [])),
])
def test_the_result_does_not_depend_on_how_the_stream_is_split(monkeypatch, fields, expected):
    results = set()
    for cut in range(max(map(len, fields.values())) + 1):
        parts = [{name: text[:cut] for name, text in fields.items()}, {name: text[cut:] for name, text in fields.items()}]
        with monkeypatch.context() as patch:
            record, _ = ask(patch, streamed(*parts, {"content": "4"}), EFFORT_NONE, stream=True)
        results.add((record.reasoning_off.result, *record.reasoning_off.evidence))
    assert results == {(expected[0], *expected[1])}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("options", [{}, EFFORT_NONE])
@pytest.mark.parametrize("message,status,error_code", [
    ({"reasoning_content": "\n", "reasoning": "<think></think>"}, "failed", rc.NO_ANSWER_OUTPUT),
    ({"reasoning_content": "\n", "reasoning": "Two and two."}, "failed", rc.NO_ANSWER_OUTPUT),
    ({"reasoning_content": "Two and two."}, "completed", rc.REASONING_BUDGET_EXHAUSTED),
    ({"reasoning_content": "\n", "reasoning": {"summary": "Two and two."}, "content": "4"}, "completed", None),
])
def test_the_comparison_never_changes_the_request_outcome(monkeypatch, message, status, error_code, options, stream):
    record, _ = ask(monkeypatch, reply(message, finish="length"), options, stream=stream)
    assert (record.status, record.error_code) == (status, error_code)
    assert record.reasoning == message["reasoning_content"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("content,expected", [
    ("4<think>", ("unverified_reply", [])),
    ("<think>", ("unverified_reply", [])),
    ("4<think>Two", ("mismatch", ["inline"])),
])
def test_an_unclosed_tag_counts_only_the_text_after_it(monkeypatch, content, expected, finish, stream):
    record, _ = ask(monkeypatch, reply({"content": content}, finish=finish), EFFORT_NONE, stream=stream)
    assert not record.valid and found(record)[1:] == expected


@pytest.mark.parametrize("body", ['{"error": {"param": "reasoning_effort", "message": "unsupported"}}', "not json"])
def test_a_rejected_request_is_unverified_and_keeps_its_own_error(monkeypatch, body):
    config = pack_config([{"fixture_id": "a", "scorer": "none", "messages": [{"role": "user", "content": "Hi"}]}],
                         request_options=EFFORT_NONE)
    spec = pack_specs(config)[0].model_copy(update={"scenario": "connection", "check_ids": ["access"]})
    record, _, _ = execute(monkeypatch, lambda _: httpx.Response(400, text=body), config=config, spec=spec)
    assert record.http_status == 400 and record.status == "failed"
    assert record.workload.get("rejected_request_option") == ("reasoning_effort" if "param" in body else None)
    assert found(record)[1:] == ("unverified_reply", [])


@pytest.mark.parametrize("run,question,sent,result", [
    (EFFORT_NONE, {"reasoning_effort": "high"}, "high", None),
    (EFFORT_NONE, {"reasoning_effort": None}, None, None),
    ({"reasoning_effort": "high"}, EFFORT_NONE, "none", "mismatch"),
])
def test_the_question_setting_overrides_the_run_setting(monkeypatch, run, question, sent, result):
    record, payload = ask(monkeypatch, reply({"reasoning_content": "Two and two.", "content": "4"}), run, question)
    assert payload.get("reasoning_effort") == sent and "chat_template_kwargs" not in payload
    assert (record.reasoning_off and record.reasoning_off.result) == result


@pytest.mark.parametrize("options", [EFFORT_NONE, {}])
@pytest.mark.parametrize("stream,fields,usage,result", [
    (True, {"reasoning_details": [{"type": "reasoning.text", "text": "Private thoughts."}]}, {}, "mismatch"),
    (True, {"reasoning_details": [{"type": "reasoning.summary", "summary": "Private thoughts."}]}, {}, "mismatch"),
    (True, {}, {"reasoning_tokens": 2}, "unverified_usage"),
    (True, {}, {"reasoning_tokens": 0}, "not_observed"),
    (True, {"reasoning_details": [{"type": "reasoning.text", "text": "  "}]}, {}, "not_observed"),
    (True, {"reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque"}]}, {}, "not_observed"),
    (True, {}, {}, "not_observed"),
    (False, {"reasoning_content": "\n", "reasoning": "Private thoughts."}, {}, "mismatch"),
    (False, {"reasoning_content": "\n", "reasoning": " "}, {}, "not_observed"),
    (False, {"reasoning_content": "\n", "reasoning": "<think></think>"}, {}, "not_observed"),
])
def test_saved_measurement_reasons_preserve_reply_evidence(monkeypatch, tmp_path, options, stream, fields, usage, result):
    respond_with(reply({"content": "4", **fields},
                       usage={"prompt_tokens": 5, "completion_tokens": 9, **usage}))(monkeypatch, [])
    config = pack_config([{"fixture_id": "sum", "scorer": "exact", "expected": "4",
                           "messages": [{"role": "user", "content": "2+2?"}]}],
                         request_options=options, stream=stream, retention="none", context_limit=8192)
    report = run_virtual(monkeypatch, run_suite(config))
    path = write_report(report, tmp_path / "saved")
    assert "Private thoughts." not in path.read_text()
    saved = load_report(path)
    record = next(r for r in saved.requests if r.scenario == "pack_loaded")
    assert record.score is True and not record.output and not record.reasoning
    assert (record.reasoning_off and record.reasoning_off.result) == (result if options else None)
    assert record.first_reasoning_ms is None and record.reasoning_tokens is None
    assert record.output_tokens == 9
    observed = result != "not_observed"
    assert record.missing_reasons["first_reasoning_ms"] == ("reasoning_untimed" if observed else "no_reasoning")
    assert record.missing_reasons["reasoning_tokens"] == ("no_reasoning_tokens" if observed else "no_reasoning")
    metrics = summary(saved)["metrics"]
    for key in ("first_reasoning", "reasoning_read_gap", "reasoning_tokens", "reasoning_length"):
        if key == "reasoning_read_gap" and not stream:
            assert record.missing_reasons["reasoning_read_gaps_ms"] == "not_streamed"
            continue
        assert metrics[key]["cause"] == ("data_missing" if observed else "not_applicable")


@pytest.mark.parametrize("options", [EFFORT_NONE, {}])
def test_split_secondary_reasoning_does_not_replace_the_primary_field(monkeypatch, options):
    response = streamed({"reasoning_content": "\n", "reasoning": "Two "},
                        {"reasoning_content": " ", "reasoning": "and two."}, {"content": "4"})
    record, _ = ask(monkeypatch, response, options, stream=True)
    assert record.score is True and record.reasoning == "\n "
    assert record.first_reasoning_ms is None and record.reasoning_tokens is None
    assert record.missing_reasons["first_reasoning_ms"] == "reasoning_untimed"
    assert record.missing_reasons["reasoning_tokens"] == "no_reasoning_tokens"


@pytest.mark.parametrize("retention", ["failures", "none"])
def test_the_saved_report_keeps_the_mismatch_after_the_text_is_cleared(monkeypatch, tmp_path, retention):
    record, _ = ask(monkeypatch, reply({"reasoning_content": "Secret thoughts.", "content": "4"}), EFFORT_NONE)
    report = timed_report("saved")
    report.manifest["config"]["retention"] = retention
    report.requests[0] = report.requests[0].model_copy(update={
        "reasoning": record.reasoning, "reasoning_off": record.reasoning_off})
    path = write_report(report, tmp_path / "saved")
    assert "Secret thoughts" not in path.read_text()
    saved = load_report(path).requests[0]
    assert saved.score is True and not saved.reasoning
    assert found(saved) == ('reasoning_effort: "none"', "mismatch", ["field"])


@pytest.mark.realtime(reason="mounts the standalone HTML report in a Node subprocess")
def test_the_exported_report_shows_the_mismatch_beyond_the_full_record_limit(monkeypatch, tmp_path):
    record, _ = ask(monkeypatch, reply({"reasoning_content": "Two and two.", "content": "4"}), EFFORT_NONE)
    report = timed_report("saved", count=DEFAULT_HTML_REQUEST_DETAILS + 2)
    report.requests[-1].reasoning_off = record.reasoning_off
    write_report(report, tmp_path / "saved")
    assert write_report_html(tmp_path / "saved").status == WRITTEN
    mount(tmp_path / "saved" / "report.html", r"""
const {id}=payload.detail.report.requests.at(-1);
assert(!Object.hasOwn(payload.requests,id));
await fire('click',$('[data-request="'+id+'"]'));
assert.match($('#request-dialog .request-reasoning-off').textContent,/reasoning_effort: "none".*separate field.*Mismatch/s);
""")


@pytest.mark.realtime(reason="renders the request dialog in a Node subprocess")
def test_the_request_dialog_shows_setting_reply_and_result_apart_from_the_score():
    run_render_checks(r"""
const base={target:'local',scenario:'correctness',check_ids:['correctness'],status:'completed',valid:true,score:true,output:'4',output_chars:1};
const show=reasoning_off=>{
  detail(report([check('correctness','pass')],{requests:[{...base,id:'one',reasoning_off}]}));
  openRequest('one');
  return $('#request-dialog');
};
const block=dialog=>dialog.querySelector('.request-reasoning-off');
const cells=dialog=>[...block(dialog).querySelectorAll('dd')].map(node=>node.textContent);
const setting='reasoning_effort: "none"';
let dialog=show({setting,result:'mismatch',evidence:['field','inline']});
assert.deepEqual(cells(dialog),[setting,'Reasoning in a separate field · Reasoning inside the answer text','Mismatch']);
assert.match(block(dialog).querySelector('.notice.warning').textContent,/asked for no reasoning, but the reply contains reasoning/);
assert.match(dialog.querySelector('.statline').textContent,/Correct answer/);
assert.match(dialog.querySelector('.request-reasoning').textContent,/This report does not contain the reasoning text/);
assert.doesNotMatch(dialog.textContent,/does not establish whether the model reasoned/);
dialog=show({setting,result:'not_observed',evidence:[]});
assert.deepEqual(cells(dialog),[setting,'No reasoning text found','No reasoning observed']);
assert(!block(dialog).querySelector('.notice'));
dialog=show({setting:'think: false',result:'unverified_setting',evidence:['field']});
assert.deepEqual(cells(dialog),['think: false','Reasoning in a separate field','Unverified']);
assert(!block(dialog).querySelector('.notice'));
const reasons=['unverified_setting','unverified_reply','unverified_usage'].map(result=>block(show({setting,result,evidence:[]})).querySelector('small').textContent);
assert.equal(new Set(reasons).size,3);
assert.equal(block(show(undefined)),null);
""", dom=True)
