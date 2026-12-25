"""Scoring acceptance contracts; HTTP integration uses an in-process transport."""

import copy
import json
import re
from itertools import permutations

import httpx
import pytest


from giraffe import fixtures, runner
from giraffe.ci_output import _md_lines
from giraffe.client import LLMClient
from giraffe.fixtures import _context_request, builtin_fixtures, final_answer, score_response
from giraffe.judging import _vote
from giraffe.models import JudgeEndpoint, RequestRecord, RequestSpec, RunConfig, RunReport, ToolExpectation
from giraffe.planning import count_plan
from giraffe.reporting import write_report
from giraffe.summary_model import build_run_summary
from tests.summary_fixtures import render_summary
from tests.test_tool_contract import call, evaluate_fixture, fixture as tool_fixture
from tests.test_tool_conversations import fixture as conversation_fixture
from tests.test_ux_results import run_render_checks
from tests.test_workload_reliability import MemoryEndpoint
from tests.test_workloads import check, config
from tests.virtual_clock import run_virtual


pytestmark = pytest.mark.usefixtures("local_tokenizer")


def record(spec, output="", **changes):
    values = dict(id="r", target="local", fixture_id=spec.fixture_id, scenario=spec.scenario,
                  check_ids=spec.check_ids, started_at="now", status="completed", valid=True,
                  output=output, finish_reason="stop", input_chars=spec.input_chars)
    return RequestRecord(**(values | changes))


def answer_spec(scorer="exact", expected="K7P4", **changes):
    return RequestSpec(fixture_id="answer", scenario="answer", check_ids=["correctness"],
                       messages=[{"role": "user", "content": "Answer only."}],
                       scorer=scorer, expected=expected, **changes)


def test_sc1_truncated_contains_is_unscored():
    spec = answer_spec("contains", "25")
    assert score_response(spec, record(spec, "17 plus 8 is 25, but let me", finish_reason="length")).score is None


@pytest.mark.parametrize("output", ["-42", "+42", "answer: -42"])
def test_sc2_numeric_sign_is_part_of_number(output):
    spec = answer_spec("contains", "42")
    assert score_response(spec, record(spec, output)).score is False


def test_sc3_nested_reasoning_is_stripped_by_depth():
    assert final_answer("<think>a<think>b</think>c</think>K7P4") == ("K7P4", True, False)
    assert final_answer("<think>a<reasoning>b</reasoning>c</think>K7P4")[0] == "K7P4"
    assert final_answer("<think>a<think>b</think>K7P4")[2]


@pytest.mark.parametrize("output", ["K7P4.", "**K7P4**", "`K7P4`", '"K7P4"', "**K7P4.**"])
def test_q2_lenient_builtin_exact_keeps_user_sources_strict(output):
    spec = answer_spec()
    assert score_response(spec, record(spec, output)).score is True
    for source in ("request_pack", "custom_fixtures"):
        strict = spec.model_copy(update={"workload": {"request_source": source}})
        assert score_response(strict, record(strict, output)).score is False


@pytest.mark.parametrize("output,finish,expected", [
    ('```json\n{"count"', "length", None), ('```json {"count":', "length", None),
    ('```json {"count":3}', "length", None), ('```json {"count":3}```', "stop", True),
    ('```{"count":3}```', "stop", True), ('```json {"count":99}```', "length", False),
    ('```json {broken', "length", False),
])
def test_j1_j2_json_fences(output, finish, expected):
    spec = answer_spec("json", {"count": 3}, schema={"type": "object"})
    assert score_response(spec, record(spec, output, finish_reason=finish)).score is expected


def cache_simulator():
    seen = []
    def cached(payload, usage):
        text = "\n".join(m["content"] for m in payload["messages"])
        best = 0
        for old in seen:
            length = 0
            for a, b in zip(old, text):
                if a != b:
                    break
                length += 1
            best = max(best, length)
        seen.append(text)
        return best // 64 * 16
    return cached


@pytest.mark.asyncio
async def test_p1_p2_warm_server_reruns_with_period_answers(monkeypatch):
    class Period(MemoryEndpoint):
        async def handle(self, request):
            response = await super().handle(request)
            data = json.loads(response.content)
            data["choices"][0]["message"]["content"] += "."
            return httpx.Response(200, json=data)
    endpoint = Period(monkeypatch, cached=cache_simulator())
    settings = config(endpoint, checks=["prefix"], context_limit=16384, stream=False)
    for _ in range(2):
        result = check(await runner.run_suite(settings), "prefix")
        assert result.status == "pass", result.summary
        assert result.metrics["cache_controls_discriminative"]


@pytest.mark.asyncio
async def test_p3_oversized_prefix_is_not_sent(monkeypatch):
    endpoint = MemoryEndpoint(monkeypatch)
    result = check(await runner.run_suite(config(endpoint, checks=["prefix"],
        prefix={"prefix_chars": 65536}, stream=False)), "prefix")
    assert result.status == "inconclusive"
    assert not any("Trial" in p["messages"][0]["content"] for p in endpoint.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("size,status", [(128, "inconclusive"), (8192, "inconclusive")])
async def test_p4_small_prefix_misses_are_unverified(monkeypatch, size, status):
    endpoint = MemoryEndpoint(monkeypatch, cached=0)
    result = check(await runner.run_suite(config(endpoint, checks=["prefix"], context_limit=16384,
        prefix={"prefix_chars": size}, stream=False)), "prefix")
    assert result.status == status, result.summary


@pytest.mark.asyncio
async def test_se2_sessions_accept_period_answers(monkeypatch):
    class Period(MemoryEndpoint):
        async def handle(self, request):
            response = await super().handle(request)
            data = json.loads(response.content)
            data["choices"][0]["message"]["content"] += "."
            return httpx.Response(200, json=data)
    endpoint = Period(monkeypatch)
    result = check(await runner.run_suite(config(endpoint, checks=["sessions"], stream=False)), "sessions")
    assert result.metrics["correct"] == result.metrics["scored"] > 0
    assert result.metrics["failed"] == 0
    assert result.status == "inconclusive", result.summary
    assert "server-side concurrency needs streamed output timing" in result.summary


def mock_transport(monkeypatch, handler):
    async def enter(client):
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return client
    monkeypatch.setattr(LLMClient, "__aenter__", enter)


def tool_config(**changes):
    return RunConfig.model_validate(dict(targets=[{"name": "local", "url": "http://memory.test/v1", "model": "fake"}],
        checks=["tools"], stream=False, max_requests=100, max_duration_seconds=10,
        context_limit=16384, max_output_tokens=128) | changes)


@pytest.mark.asyncio
@pytest.mark.parametrize("check_id", ["prefix", "sessions", "tools"])
async def test_r1_t2_reasoning_budget_is_not_request_error(monkeypatch, check_id):
    cache = cache_simulator()
    def handler(request):
        payload = json.loads(request.content)
        usage = {"prompt_tokens": sum(len(m["content"]) for m in payload["messages"]) // 4,
                 "completion_tokens": payload["max_tokens"]}
        usage["prompt_tokens_details"] = {"cached_tokens": cache(payload, usage)}
        return httpx.Response(200, json={"choices": [{"message": {"content": None,
            "reasoning_content": "Thinking about the answer"}, "finish_reason": "length"}], "usage": usage})
    mock_transport(monkeypatch, handler)
    report = await runner.run_suite(tool_config(checks=[check_id], stop_after_errors=1, limits={"min_samples": 2}))
    result = check(report, check_id)
    assert result.status == ("pass" if check_id == "prefix" else "inconclusive"), result.summary
    assert all(r.score is None for r in report.requests)


@pytest.mark.parametrize("choice", [False, True])
@pytest.mark.parametrize("arguments,expected", [('{"city":"Delhi"}', None), ('{"city":"Paris"}', False),
    ('{"city":', None), ('{broken}', False)])
def test_t2_complete_wrong_calls_still_fail_when_truncated(choice, arguments, expected):
    value = tool_fixture(expected_content=None)
    expectation = ToolExpectation.model_validate({k: v for k, v in value.items()
        if k in {"tools", "expected_calls", "expected_content"}} | ({"choice": {"mode": "required"}} if choice else {}))
    spec = answer_spec("tool", None, tool_expectation=expectation)
    calls = [{"id": "c", "type": "function", "function": {"name": "weather", "arguments": arguments}}]
    assert score_response(spec, record(spec, finish_reason="length", tool_calls=calls)).score is expected


def test_t3_empty_arguments_are_empty_object():
    value = tool_fixture(expected_content=None, expected_calls=[{"name": "weather", "arguments": {}}])
    value["tools"][0]["function"]["parameters"] = {"type": "object", "properties": {}, "additionalProperties": False}
    item = call()
    item["function"]["arguments"] = "  "
    assert evaluate_fixture(value, "", [item]).score is True


def test_t4_parallel_calls_are_multiset_and_extras_fail():
    value = tool_fixture(expected_content=None, expected_calls=[{"name": "weather", "arguments": {"city": "Delhi"}},
        {"name": "weather", "arguments": {"city": "Paris"}}])
    calls = [call(arguments={"city": "Paris"}), call(arguments={"city": "Delhi"})]
    assert evaluate_fixture(value, "", calls).score is True
    assert evaluate_fixture(value, "", calls + calls[:1]).score is False
    assert evaluate_fixture(value, "", [calls[0], calls[0]]).score is False


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_kind,status", [("reasoning", "fail"), ("unclosed", "inconclusive"), ("answer", "pass")])
async def test_t1_conversation_matches_only_final_answer(monkeypatch, answer_kind, status):
    def handler(request):
        payload = json.loads(request.content)
        results = [m for m in payload["messages"] if m["role"] == "tool"]
        if not results:
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Warsaw"}'}}]}
        else:
            text = results[0]["content"]
            output = "<think>" + text + ("</think>Cannot help." if answer_kind == "reasoning" else "")
            message = {"role": "assistant", "content": text if answer_kind == "answer" else output}
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}]})
    mock_transport(monkeypatch, handler)
    report = await runner.run_suite(tool_config(tool_checks={"conversations": [conversation_fixture()], "modes": ["complete"]}))
    assert check(report, "tools").status == status


@pytest.mark.asyncio
async def test_t4_conversation_reordered_calls_keep_result_ids(monkeypatch):
    value = conversation_fixture()
    second = copy.deepcopy(value["steps"][0]["expected_calls"][0])
    second["arguments"]["city"] = "Paris"
    second["result"]["temperature_c"] = 20
    value["steps"][0]["expected_calls"].append(second)
    def handler(request):
        payload = json.loads(request.content)
        results = [m for m in payload["messages"] if m["role"] == "tool"]
        if not results:
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": city, "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": city})}}
                for city in ("Paris", "Warsaw")]}
        else:
            assert {m["tool_call_id"]: json.loads(m["content"])["temperature_c"] for m in results} == {"Paris": 20, "Warsaw": 15}
            message = {"role": "assistant", "content": next(m["content"] for m in results if m["tool_call_id"] == "Warsaw")}
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "tool_calls" if not results else "stop"}]})
    mock_transport(monkeypatch, handler)
    report = await runner.run_suite(tool_config(tool_checks={"conversations": [value], "modes": ["complete"]}))
    assert check(report, "tools").status == "pass"


@pytest.mark.parametrize("fence", ["```json\n{}\n```", "```json {} ```"])
def test_jd1_judge_accepts_one_complete_fence(fence):
    spec = answer_spec()
    vote = _vote(JudgeEndpoint(name="judge", url="http://judge", model="m"),
                 record(spec, fence.format('{"verdict":true,"reason":"Correct."}')))
    assert vote.verdict is True and vote.error_category is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status,wording", [(400, "maximum context"), (422, "context length"),
    (400, "context size"), (413, "too many tokens"), (400, "context_length"),
    (400, "context window"), (400, "max_model_len")])
async def test_x1_calibrated_near_limit_rejections_are_inconclusive(monkeypatch, status, wording):
    import re
    def handler(request):
        payload = json.loads(request.content)
        prompt = payload["messages"][-1]["content"]
        tokens = len(prompt) // 4
        if tokens > 2048:
            return httpx.Response(status, text=wording + " PRIVATE_REQUEST_TEXT")
        answer = re.search(r"The box label is (\w+)\.", prompt)[1]
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tokens, "completion_tokens": 2}})
    mock_transport(monkeypatch, handler)
    result = check(await runner.run_suite(tool_config(checks=["context"], context_limit=4096, concurrency=1)), "context")
    assert result.status == "inconclusive", result.summary
    assert "server rejected" in result.summary and "70% estimated" in result.summary
    assert "PRIVATE" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_x1_locally_sized_context_rejection_without_usage_is_failure(monkeypatch):
    mock_transport(monkeypatch, lambda request: httpx.Response(422, text="context size too small"))
    result = check(await runner.run_suite(tool_config(checks=["context"], context_limit=4096)), "context")
    # Even the medium case is locally known to be inside the safe context budget.
    assert result.status == "fail", result.summary
    assert "server rejected" in result.summary.lower()


def context_run():
    settings = tool_config(checks=["context"], context_limit=4096, limits={"min_correctness": .8})
    return runner._Run(settings, None, None)


def context_record(position, *, size="long", chars=12000, tokens=3400, score=True, scenario="context", **changes):
    spec = answer_spec().model_copy(update={"fixture_id": f"context.{size}.{position}.v2", "scenario": scenario,
        "check_ids": ["context"], "input_chars": chars})
    return record(spec, "K7P4", input_tokens=tokens, score=score,
        workload={"position_coverage": {"positions": ["beginning", "middle", "end"], "reduced": False}}, **changes)


def test_x2_near_limit_beginning_miss_cannot_hide_in_pooled_accuracy():
    run = context_run()
    run.records = [context_record(p, chars=4000, tokens=1000) for p in ("beginning", "middle", "end")] * 4
    run.records += [context_record(p, score=p != "beginning") for p in ("beginning", "middle", "end")]
    result = next(r for r in runner._checks(run, run.config.targets[0]) if r.id == "context")
    assert result.metrics["accuracy"] > .9
    assert result.status == "fail" and "beginning" in result.summary
    assert result.metrics["near_limit_positions"]


@pytest.mark.parametrize("probe_only", [False, True])
def test_x2_each_near_limit_size_needs_every_position(probe_only):
    run = context_run()
    run.records = [context_record(p, chars=4000, tokens=1000) for p in ("beginning", "middle", "end")]
    run.records += [context_record("middle", scenario="context_probe" if probe_only else "context")]
    if not probe_only:
        run.records += [context_record("beginning", chars=13000), context_record("end", chars=13000)]
    result = next(r for r in runner._checks(run, run.config.targets[0]) if r.id == "context")
    assert result.status == "inconclusive", result.summary


def test_x2_healthy_near_limit_recall_passes():
    run = context_run()
    run.records = [context_record(p) for p in ("beginning", "middle", "end")]
    assert next(r for r in runner._checks(run, run.config.targets[0]) if r.id == "context").status == "pass"


@pytest.mark.parametrize("minimum", [.8, 1.0], ids=["near-limit", "pooled"])
def test_context_recall_longer_label_keeps_evidence_without_generic_prefix_diagnosis(minimum):
    run = context_run()
    run.config.limits.min_correctness = minimum
    spec = _context_request(run.config, "long", "beginning")
    actual = f"{spec.expected}0"
    miss = score_response(spec, record(spec, actual, input_tokens=3400, workload=spec.workload))
    run.records = [context_record(p, chars=4000, tokens=1000) for p in ("beginning", "middle", "end")]
    run.records += [miss, *(context_record(p, chars=spec.input_chars) for p in ("middle", "end"))]

    result = next(r for r in runner._checks(run, run.config.targets[0]) if r.id == "context")
    assert result.status == "fail" and result.metrics["correct"] == 5
    if minimum < 1.0:
        assert result.reasons[0].code == "near_limit_recall_missed"
        assert result.reasons[0].params["positions"] == ["beginning"]
    else:
        assert result.reasons[0].code == "correctness_below_limit"
    assert miss.score is False and score_response(spec, record(spec, spec.expected)).score is True
    assert "wrong value" in result.summary
    check_text = f"{result.summary}\n{result.detail or ''}"
    assert f'Expected: "{spec.expected}"' in check_text and f'"{actual}"' in check_text
    assert "kept going past the expected answer" not in check_text.lower()
    assert "kept going past the expected answer" not in miss.score_message.lower()
    assert miss.answer_diff is not None
    assert "kept going past the expected answer" not in miss.answer_diff.summary.lower()


@pytest.mark.parametrize("template", ["{}.", "**{}**"])
def test_context_recall_accepted_wrappers_preserve_casing_requirement(template):
    spec = _context_request(context_run().config, "long", "beginning")
    exact = score_response(spec, record(spec, template.format(spec.expected)))
    incorrect = score_response(spec, record(spec, template.format(spec.expected.lower())))
    assert exact.score is True
    assert incorrect.score is False
    assert "label casing differs" in incorrect.score_message.lower()


def test_context_recall_replacement_labels_across_generated_fixtures():
    specs = builtin_fixtures(context_run().config)["context"]
    diagnostics = {}
    for spec, replacement in permutations(specs, 2):
        output = f"{spec.expected}. {replacement.expected} is my final answer."
        scored = score_response(spec, record(spec, output))
        diagnostics[output] = (scored.score, scored.recall_diagnostic)
    assert len(diagnostics) == 30
    assert diagnostics == dict.fromkeys(diagnostics, (False, "wrong_value"))


def test_context_recall_diagnosis_is_independent_of_other_packaged_answers(monkeypatch):
    settings = context_run().config
    spec = _context_request(settings, "long", "beginning")
    outputs = {
        f"{spec.expected}. {reply} is my final answer.": "wrong_value"
        for reply in ("000000", "543318")
    }
    outputs |= {
        f"{spec.expected} or {spec.expected} or 000000": "wrong_value",
        f"{spec.expected}. **Final answer**: 000000.": "wrong_value",
        f"{spec.expected}. My final answer is\n000000": "wrong_value",
        f"{spec.expected}. No explanation needed.": "extra_text",
        f"{spec.expected}. This took a DECADE.": "extra_text",
        f"{spec.expected}. The label is in paragraph 543.": "extra_text",
        f"{spec.expected}. The label is in paragraph 543318.": "wrong_value",
        "I don't see a label.": "wrong_answer",
    }

    def diagnoses():
        return {output: score_response(spec, record(spec, output)).recall_diagnostic for output in outputs}

    before = diagnoses()
    prefix, fact, filler, suffix, alternate, labels = fixtures._context_questions()
    replaced = {fixture_id: f"{index:06d}" for index, fixture_id in enumerate(labels, 1)}
    replaced[spec.fixture_id] = spec.expected
    monkeypatch.setattr(fixtures, "_context_questions", lambda: (prefix, fact, filler, suffix, alternate, replaced))
    assert {item.fixture_id: item.expected for item in builtin_fixtures(settings)["context"]} == replaced
    assert diagnoses() == before == outputs


@pytest.mark.parametrize(("expected", "output", "diagnosis"), [
    ("123456", "123456. extra", "extra_text"),
    ("004207", "004207. extra", "extra_text"),
    ("004207", "4207", "wrong_value"),
    ("543318", "5433180", "wrong_value"),
    ("543318", "543318. 5433180 is my final answer.", "wrong_value"),
    ("ZX9T12", "<think>K7P4 is my final answer.</think>  **zx9t12**.  ", "different_casing"),
    ("ZX9T12", "<think>K7P4 is my final answer.</think>  **ZX9T12**.  ", None),
])
def test_context_recall_diagnoses_use_the_request_expected_label(expected, output, diagnosis):
    spec = _context_request(context_run().config, "long", "beginning")
    spec = spec.model_copy(update={"expected": expected})
    scored = score_response(spec, record(spec, output))
    assert scored.score is (diagnosis is None)
    assert scored.recall_diagnostic == diagnosis


def test_context_recall_diagnosis_preserves_exact_answer_diff_offsets():
    output = "<think>💡 Check the label.</think>  **zx9t12**. "
    context = _context_request(context_run().config, "long", "beginning").model_copy(update={"expected": "ZX9T12"})
    exact = answer_spec(expected=context.expected)
    diagnosed = score_response(context, record(context, output))
    plain = score_response(exact, record(exact, output))
    assert diagnosed.score is plain.score is False
    assert diagnosed.recall_diagnostic == "different_casing"
    assert diagnosed.answer_diff.model_dump(exclude={"summary"}) == plain.answer_diff.model_dump(exclude={"summary"})


@pytest.mark.parametrize(("reply", "finish_reason", "score"), [
    ("I can't fulfill this request.", "stop", False),
    ("CC17C4. Extra text", "length", None),
])
def test_context_recall_scores_refusals_and_caps_before_classifying(reply, finish_reason, score):
    spec = _context_request(context_run().config, "long", "beginning")
    scored = score_response(spec, record(spec, reply, finish_reason=finish_reason))
    assert scored.score is score
    assert scored.recall_diagnostic is None


@pytest.mark.parametrize(("ending", "diagnosis"), [
    ("Thank you.", "extra_text"),
    ("000000 is my final answer.", "wrong_value"),
    ("The other box says 000000.", "wrong_value"),
])
def test_context_recall_diagnoses_large_multiline_replies(ending, diagnosis):
    spec = _context_request(context_run().config, "long", "beginning")
    output = f"{spec.expected}.\n" + "This took a DECADE. The label is in paragraph 3.\n" * 4000 + ending
    scored = score_response(spec, record(spec, output))
    assert scored.score is False
    assert scored.recall_diagnostic == diagnosis


@pytest.mark.parametrize(("output", "kind", "diagnosis"), [
    ("CC17", "stopped", "stopped early"),
    ("CC17C40", "continued", "kept going past the expected answer"),
])
def test_non_context_exact_scores_keep_generic_prefix_diagnoses(output, kind, diagnosis):
    spec = answer_spec(expected="CC17C4")
    miss = score_response(spec, record(spec, output))
    assert miss.score is False
    assert miss.answer_diff is not None and miss.answer_diff.kind == kind
    assert diagnosis in miss.score_message.lower()


def run_context_replies(monkeypatch, replies, **changes):
    sent = []

    def handler(request):
        payload = json.loads(request.content)
        sent.append(payload)
        prompt = payload["messages"][-1]["content"]
        label = re.search(r"The box label is ([0-9A-F]{6})\.", prompt)
        answer = label[1] if label else "42"
        answer = replies.get(answer, answer)
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": round(len(prompt) / 4), "completion_tokens": len(answer.split())}})

    mock_transport(monkeypatch, handler)
    settings = tool_config(**({
        "checks": ["context"], "context_limit": 4096, "samples": 2, "retention": "failures",
        "limits": {"min_samples": 2, "min_correctness": .6},
    } | changes))
    preview = count_plan(settings)
    run = run_virtual(monkeypatch, runner.run_suite(settings))
    return run, sent, preview


def test_context_recall_misses_survive_report_roundtrip_alongside_serving(monkeypatch, tmp_path):
    run, sent, preview = run_context_replies(monkeypatch, {"CC17C4": "CC17C40", "874B6E": "1. 874B6E"},
                                              checks=["context", "serving"])
    restored = RunReport.model_validate_json(write_report(run, tmp_path).read_text())
    recall = [item for item in restored.requests if item.scenario == "context"]
    context, serving = check(restored, "context"), check(restored, "serving")

    assert len(sent) == len(restored.requests) == preview["planned_total"] == 9
    assert [item.scenario for item in restored.requests] == ["initial", "warm", "warm", *["context"] * 6]
    assert all(item["max_tokens"] == 128 and item["stream"] is False for item in sent)
    assert all("context" in item.check_ids for item in recall)
    assert context.evidence_ids == [item.id for item in recall]
    assert serving.status == "pass"
    assert serving.evidence_ids == [item.id for item in restored.requests[:3]]
    assert context.status == "fail" and context.metrics["correct"] == 4
    assert context.reasons[0].code == "near_limit_recall_missed"
    assert context.reasons[0].params["positions"] == ["beginning", "end"]
    assert "/beginning (wrong value)" in context.summary
    assert "/end (format failure: expected label with extra text)" in context.summary
    assert check(run, "context").summary == context.summary
    example = context.metrics["near_limit_miss_example"]
    assert f"Example from {example['label']}." in context.summary
    assert context.summary.lower().count("wrong value") == 1
    for rendered in (render_summary(restored, monkeypatch=monkeypatch, width=240)[0],
                     "\n".join(_md_lines(build_run_summary(restored)))):
        assert "Near-limit exact answer failed at position(s):" in rendered
        assert "format failure: expected label with extra text" in rendered
    miss = next(item for item in recall if item.fixture_id == "context.long.beginning.v2")
    assert miss.evaluation.expected == "CC17C4" and miss.output == "CC17C40" and miss.score is False
    assert miss.answer_diff is not None
    assert "kept going past the expected answer" not in miss.answer_diff.summary.lower()
    saved_text = f"{context.summary}\n{context.detail or ''}\n{miss.score_message}"
    assert "kept going past the expected answer" not in saved_text.lower()
    assert 'Expected: "CC17C4"' in saved_text and '"CC17C40"' in saved_text


def test_near_limit_recall_verdict_shows_the_near_limit_miss_excerpt(monkeypatch, tmp_path):
    run, _, _ = run_context_replies(monkeypatch, {"15AE0B": "000000", "CC17C4": "The box label is CC17C4."})
    restored = RunReport.model_validate_json(write_report(run, tmp_path).read_text())
    context = check(restored, "context")

    assert context.status == "fail" and context.metrics["correct"] == 4
    assert context.reasons[0].code == "near_limit_recall_missed"
    assert context.reasons[0].params["positions"] == ["beginning"]
    assert "/beginning (format failure: expected label with extra text)" in context.summary
    text = f"{context.summary}\n{context.detail or ''}"
    assert 'Expected: "CC17C4"' in text
    assert '"The box label is CC17C4."' in text
    assert "Example from " not in text
    assert text.lower().count("format failure: expected label with extra text") == 1
    assert "15AE0B" not in text and "000000" not in text
    example = context.metrics["near_limit_miss_example"]
    miss = next(record for record in restored.requests if record.id == example["request_id"])
    assert "format failure: expected label with extra text" in miss.answer_diff.summary.lower()


@pytest.mark.parametrize(("reply", "kind"), [
    ("The box label is CC17C4.", "format failure: expected label with extra text"),
    ("I can't fulfill this request.", "refused"),
])
def test_near_limit_recall_with_no_retained_bodies_omits_the_excerpt(monkeypatch, tmp_path, reply, kind):
    run, _, _ = run_context_replies(monkeypatch, {"CC17C4": reply}, retention="none")
    restored = RunReport.model_validate_json(write_report(run, tmp_path).read_text())
    context = check(restored, "context")
    miss = next(item for item in restored.requests if item.fixture_id == "context.long.beginning.v2")

    assert context.status == "fail" and context.reasons[0].code == "near_limit_recall_missed"
    assert f"/beginning ({kind})" in context.summary
    text = f"{context.summary}\n{context.detail or ''}"
    assert "Example from" not in text and reply not in text
    assert miss.score is False and miss.output == ""


@pytest.mark.parametrize(("first_tokens", "near_tokens", "first_has_evidence", "near_reply_template"), [
    pytest.param(3000, 3400, True, "The box label is {}.", id="skip-smaller-repeat"),
    pytest.param(None, 3277, True, "The box label is {}.", id="skip-repeat-without-usage"),
    pytest.param(3400, 3400, False, "The box label is {}.", id="skip-repeat-without-evidence"),
    pytest.param(3000, 3400, True, None, id="no-eligible-example"),
    pytest.param(3276, 3277, True, "{}", id="wrong-repeat-just-below-threshold"),
])
def test_near_limit_recall_example_requires_a_near_limit_repeat_with_evidence(
    first_tokens, near_tokens, first_has_evidence, near_reply_template,
):
    run = context_run()
    run.config.limits.min_correctness = .6
    spec = _context_request(run.config, "long", "beginning")
    near_reply = (near_reply_template or "The box label is {}.").format(spec.expected)
    first = score_response(spec, record(spec, "000000", id="first", input_tokens=first_tokens, workload=spec.workload))
    near = score_response(spec, record(spec, near_reply, id="near", input_tokens=near_tokens, workload=spec.workload))
    assert first.score is False and near.score is (near_reply_template == "{}")
    if not first_has_evidence:
        first = first.model_copy(update={"evaluation": None})
    if near_reply_template is None:
        near = near.model_copy(update={"evaluation": None})
    run.records = [first, near,
                   *(context_record(p, chars=spec.input_chars, id=p) for p in ("middle", "end")),
                   context_record("beginning", size="short", chars=4000, tokens=1000, id="short")]

    result = next(r for r in runner._checks(run, run.config.targets[0]) if r.id == "context")
    assert result.status == "fail"
    assert result.reasons[0].code == "near_limit_recall_missed"
    assert result.reasons[0].params["positions"] == ["beginning"]
    assert (result.metrics["correct"], result.metrics["scored"]) == (3 + int(near.score is True), 5)
    positions = result.metrics["near_limit_positions"][f"long:{spec.input_chars}"]
    assert positions["beginning"] == {"attempted": 2, "scored": 2, "correct": int(near.score is True)}

    text = f"{result.summary}\n{result.detail or ''}"
    assert "000000" not in text
    if first_tokens is None or first_tokens < 3277:
        assert "below the 80% input threshold or without a reported token count" in result.summary
    if near.score is True:
        summary = result.summary.lower()
        assert "missed" in summary and "size group" in summary and "/beginning" in summary
        assert "below" in summary and "threshold" in summary
        assert "near-limit exact answer failed" not in summary and "wrong value" not in summary
    if near.score is False and near_reply_template is not None:
        assert f'Expected: "{spec.expected}"' in text and f'"{near_reply}"' in text
        if first_tokens is None or first_tokens < near_tokens:
            assert "expected label with extra text" in result.summary
            assert "wrong value" not in result.summary
    else:
        assert "Expected:" not in text and "Example from" not in text


@pytest.mark.realtime(reason="renders saved request evidence in a Node subprocess")
@pytest.mark.parametrize("retention", ["all", "failures", "none"])
def test_passing_context_retains_safe_request_diagnosis(monkeypatch, tmp_path, retention):
    raw_reply = "1. 15AE0B"
    run, _, _ = run_context_replies(monkeypatch, {"15AE0B": raw_reply}, retention=retention,
                                    limits={"min_samples": 2, "min_correctness": .8})
    restored = RunReport.model_validate_json(write_report(run, tmp_path).read_text())
    context = check(restored, "context")
    miss = next(item for item in restored.requests if item.fixture_id == "context.short.beginning.v2")

    assert context.status == "pass" and context.metrics["correct"] == 5
    assert miss.id in context.evidence_ids and miss.score is False
    assert miss.output == ("" if retention == "none" else raw_reply)
    assert miss.recall_diagnostic == "extra_text"
    assert "expected label with extra text" in miss.score_message.lower()
    if retention == "none":
        assert "15AE0B" not in miss.score_message and raw_reply not in miss.score_message
    run_render_checks(r"""
(async()=>{
  const saved=%s, id=%s, retention=%s;
  state.detail={report:saved};
  nodes['#request-dialog']={innerHTML:'',showModal(){this.open=true;}};
  await openRequest(id);
  const dialog=nodes['#request-dialog'];
  assert(dialog.open);
  assert.match(dialog.innerHTML,/Incorrect answer/);
  assert.match(dialog.innerHTML,/expected label with extra text/i);
  if (retention === 'none') {
    assert.match(dialog.innerHTML,/Body not retained \(retention: none\)/);
    assert.doesNotMatch(dialog.innerHTML,/1\. 15AE0B/);
  } else {
    assert.doesNotMatch(dialog.innerHTML,/Body not retained/);
  }
})();
""" % (restored.model_dump_json(), json.dumps(miss.id), json.dumps(retention)))


@pytest.mark.parametrize("check_id", ["prefix", "sessions"])
@pytest.mark.parametrize("real_failure", [False, True])
@pytest.mark.parametrize("status,error,error_code", [("failed", "response contained no useful answer output", "no_answer_output"),
    ("completed", "reasoning exhausted the output budget before an answer", "reasoning_budget_exhausted")])
def test_r1_both_reasoning_budget_record_contracts(check_id, real_failure, status, error, error_code):
    from giraffe.fixtures import reasoning_budget
    settings = tool_config(checks=[check_id], prefix={"repeats": 3}, limits={"min_samples": 2})
    run = runner._Run(settings, None, None)
    spec = answer_spec().model_copy(update={"check_ids": [check_id]})
    for kind in ("shared", "independent"):
        for index in range(3):
            item = record(spec, status=status, valid=False, error=error, error_code=error_code, finish_reason="length",
                reasoning="thinking",
                input_tokens=2100, cached_prompt_tokens=2048 if kind == "shared" else 0,
                scenario=f"prefix_{kind}", input_chars=8400, workload={"shared_prefix_chars": 8192})
            assert reasoning_budget(item)
            run.records.append(item)
    if real_failure:
        run.records.append(record(spec, status="failed", valid=False, error="HTTP 503"))
    result = next(r for r in runner._checks(run, settings.targets[0]) if r.id == check_id)
    assert result.status == ("inconclusive" if real_failure and check_id == "prefix" else "fail" if real_failure else "pass" if check_id == "prefix" else "inconclusive"), result.summary
    assert result.metrics["reasoning_budget_unscored"] == 6
    assert result.metrics["failed"] == int(real_failure)
    assert result.metrics["error_rate"] in ({1} if real_failure else {None, 0})


def test_t2_complete_wrong_call_is_not_hidden_by_later_partial_call():
    value = tool_fixture(expected_content=None, expected_calls=[{"name": "weather", "arguments": {"city": "Delhi"}},
        {"name": "weather", "arguments": {"city": "Paris"}}])
    expectation = ToolExpectation.model_validate({k: value[k] for k in ("tools", "expected_calls")})
    spec = answer_spec("tool", None, tool_expectation=expectation)
    calls = [call(arguments={"city": "Mumbai"}), call(arguments={"city": "Paris"})]
    calls[-1]["function"]["arguments"] = '{"city":'
    assert score_response(spec, record(spec, tool_calls=calls, finish_reason="length")).score is False


@pytest.mark.asyncio
async def test_t2_conversation_complete_wrong_call_fails_despite_truncation(monkeypatch):
    def handler(request):
        message = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]}
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "length"}]})
    mock_transport(monkeypatch, handler)
    report = await runner.run_suite(tool_config(tool_checks={"conversations": [conversation_fixture()], "modes": ["complete"]}))
    assert check(report, "tools").status == "fail"


@pytest.mark.parametrize("prefix_chars,context_limit,history_turns,expected", [
    (8192, 4096, 3, 15), (65536, 4096, 3, 0),
    (32, 128, 8, 0), (163, 128, 3, 0), (164, 128, 3, 0),
])
async def test_p3_prefix_plan_matches_token_admission_and_nonce_boundary(
    monkeypatch, prefix_chars, context_limit, history_turns, expected,
):
    from giraffe.planning import request_plan
    endpoint = MemoryEndpoint(monkeypatch)
    settings = RunConfig(targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}],
        checks=["prefix"], max_requests=100, max_duration_seconds=30, stream=prefix_chars == 8192,
        context_limit=context_limit, prefix={"prefix_chars": prefix_chars, "history_turns": history_turns})
    planned = request_plan(settings)
    report = await runner.run_suite(settings)
    assert planned["count_kind"] == "exact"
    probes = [r for r in report.requests if r.scenario == "performance_evidence_probe"]
    assert len(endpoint.requests) == len(report.requests) == expected + len(probes)
    assert planned["planned_total"] == expected
    if not expected:
        assert check(report, "prefix").status == "inconclusive"
        assert any("prefix" in warning.lower() for warning in planned["warnings"])
    for item in report.requests:
        assert item.input_tokens + item.requested_max_tokens + 32 <= context_limit
