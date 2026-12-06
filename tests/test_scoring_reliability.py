"""Answer scoring must use final answers and preserve missing evidence."""

import json
import math

import httpx
import pytest

from giraffe import runner
from giraffe.client import LLMClient
from giraffe.fixtures import builtin_fixtures, load_custom_fixtures, score_response, traffic_fixtures
from giraffe.models import Limits, RequestSpec
from tests.test_fixtures import config, custom_entry, custom_file, record


def fixture(scorer="exact", expected="4", **updates):
    return RequestSpec(fixture_id="answer", scenario="custom", check_ids=["correctness"],
                       messages=[{"role": "user", "content": "Compute the answer."}],
                       scorer=scorer, expected=expected, **updates)


@pytest.mark.parametrize("tag", ["think", "thinking", "reasoning", "ThInK"])
@pytest.mark.parametrize("scorer,expected,answer", [
    ("exact", "4", "4"), ("contains", "4", "Answer: 4."),
    ("json", {"count": 4}, '{"count":4}'),
])
def test_inline_reasoning_is_removed_before_all_text_scoring(tag, scorer, expected, answer):
    spec = fixture(scorer, expected, **({"schema": {}} if scorer == "json" else {}))
    original = record(spec, f" \n<{tag}>Possibly 14.</{tag}>\n{answer}", reasoning="Separate reasoning")
    scored = score_response(spec, original)
    assert scored.score is True
    assert scored.reasoning_stripped is True
    assert scored.output == original.output and scored.reasoning == original.reasoning
    assert original.score is None and original.reasoning_stripped is False


@pytest.mark.parametrize("scorer,expected,answer", [
    ("contains", "4", "Wrong"), ("exact", "4", "14"),
    ("json", {"count": 4}, '{"count":14}'),
])
def test_inline_reasoning_cannot_supply_expected_answer(scorer, expected, answer):
    spec = fixture(scorer, expected, **({"schema": {}} if scorer == "json" else {}))
    scored = score_response(spec, record(spec, f"<think>{json.dumps(expected)}</think>{answer}"))
    assert scored.score is False and scored.reasoning_stripped


@pytest.mark.parametrize("output", ["<think>4", " \n<THINKING>4</reasoning>4", "<reasoning>4</reasoning>  "])
@pytest.mark.parametrize("scorer", ["exact", "contains", "json", "judge"])
def test_reasoning_without_final_answer_is_unscored(output, scorer):
    spec = fixture(scorer, **({"schema": {}} if scorer == "json" else {}))
    scored = score_response(spec, record(spec, output))
    assert scored.score is None
    assert scored.score_message == "reasoning without final answer"
    assert scored.reasoning_stripped


def test_reasoning_anywhere_is_removed_and_consecutive_blocks_are_stripped():
    spec = fixture()
    assert score_response(spec, record(spec, "4<think>extra</think>")).score is True
    assert score_response(spec, record(spec, "<think>one</think> <reasoning>two</reasoning>4")).score is True


@pytest.mark.parametrize("expected,output,score", [
    ("4", "14", False), ("4", "40", False), ("4", "x4", False), ("4", "4x", False),
    ("4", "(4).", True), ("4", "14 then 4", True), ("A1", "A10", False),
    ("A1", "A1", True), ("A1", "a1", False), ("cat", "cat_", True),
    ("cat", "écat", False), ("4", "4٢", False), ("a b", "a\n b", True),
    ("#4", "x#4", True), ("4!", "4!x", True), ("+", "1+2", True), ("a-a", "xa-a-a", True),
])
def test_contains_requires_alphanumeric_boundaries(expected, output, score):
    spec = fixture("contains", expected)
    assert score_response(spec, record(spec, output)).score is score


@pytest.mark.parametrize("scorer,expected,output", [
    ("exact", "42", "4"), ("contains", "42", "4"),
    ("exact", "42", "Let me reason through this carefully before answering"),
    ("json", {"count": 42}, '{"count":'),
])
def test_truncated_incomplete_answer_is_unscored(scorer, expected, output):
    spec = fixture(scorer, expected, **({"schema": {}} if scorer == "json" else {}))
    scored = score_response(spec, record(spec, output, finish_reason="length"))
    assert scored.score is None and scored.score_message == "truncated before a complete answer"
    assert score_response(spec, record(spec, output, finish_reason="stop")).score is False


@pytest.mark.parametrize("scorer,expected,output", [
    ("exact", "42", "42"),
    ("json", {"count": 42}, '{"count":42}'),
])
def test_truncated_completion_with_complete_matching_value_is_scorable(scorer, expected, output):
    spec = fixture(scorer, expected, **({"schema": {}} if scorer == "json" else {}))
    assert score_response(spec, record(spec, output, finish_reason="length")).score is True


@pytest.mark.parametrize("expected,output,score", [
    (3, "3.0", True), (3.0, "3", True),
    ({"x": [3, {"y": 2.0}]}, '{"x":[3.0,{"y":2}]}', True),
    ({"x": [True]}, '{"x":[1]}', False), ({"x": [1]}, '{"x":[true]}', False),
    (False, "0", False), (0, "false", False), (3, '"3"', False),
    ([3], "[3.0,3]", False), ({"x": 3}, '{"y":3}', False),
])
def test_json_structural_comparison_normalizes_numbers_but_not_booleans(expected, output, score):
    spec = fixture("json", expected, schema={})
    assert score_response(spec, record(spec, output)).score is score


@pytest.mark.parametrize("context_limit", [128, 160, 200, 250, 512, 4096])
def test_context_positions_have_meaningful_separation_or_explicit_reduced_coverage(context_limit):
    specs = builtin_fixtures(config(context_limit=context_limit, max_output_tokens=24))["context"]
    for size in ("short", "long"):
        group = [spec for spec in specs if spec.fixture_id.startswith(f"context.{size}.")]
        offsets = sorted(spec.messages[0]["content"].index("The box label is") for spec in group)
        assert all(right - left >= 32 for left, right in zip(offsets, offsets[1:]))
        for spec in group:
            coverage = spec.workload["position_coverage"]
            assert coverage["positions"] == [item.context_position for item in group]
            assert coverage["reduced"] is (len(group) < 3)
            assert coverage["minimum_separation_chars"] == 32
            assert spec.input_chars + spec.max_tokens + 32 <= context_limit
    assert len(specs) < 6 if context_limit == 128 else len(specs) == 6 if context_limit >= 200 else True


@pytest.mark.parametrize("scorer", ["tool", "judge", "unsupported"])
def test_legacy_fixtures_reject_unsupported_scorers_with_allowed_list(tmp_path, scorer):
    with pytest.raises(ValueError, match="Allowed scorers: exact, contains, json, none"):
        load_custom_fixtures(custom_file(tmp_path, [custom_entry(scorer=scorer)]))


@pytest.mark.parametrize("temperature", [None, 0.7])
@pytest.mark.asyncio
async def test_known_answer_fixture_temperature_reaches_endpoint_and_respects_user(monkeypatch, temperature):
    configured = config(structured_json=True, stream=False,
                        request_options={} if temperature is None else {"temperature": temperature})
    groups = builtin_fixtures(configured) | {f"traffic_{key}": value for key, value in traffic_fixtures(configured).items()}
    specs = [spec for group in groups.values() for spec in group if spec.scorer in {"exact", "contains", "json"}]
    seen = []

    def handler(request):
        payload = json.loads(request.content)
        seen.append(payload)
        return httpx.Response(200, json={"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}]})

    original = httpx.AsyncClient
    monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs))
    async with LLMClient(configured.targets[0], configured) as client:
        for spec in specs:
            await client.execute(spec)
    assert seen and all(payload["temperature"] == (0 if temperature is None else temperature) for payload in seen)
    assert all(spec.options.get("temperature") == 0 for spec in specs) if temperature is None else all(
        "temperature" not in spec.options for spec in specs)


@pytest.mark.parametrize("output,score", [
    ("", True), ("<think>Need the weather.</think>", True),
    ("<think>Need the weather.", None),
])
def test_parsed_tool_call_is_an_answer_after_closed_reasoning(output, score):
    spec = fixture("tool", None)
    result = score_response(spec, record(spec, output, finish_reason="tool_calls", tool_calls=[{
        "id": "call1", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city":"Delhi"}'}}]))
    assert result.score is score
    if score is None:
        assert result.score_message == "reasoning without final answer"


@pytest.mark.parametrize('unclosed,wrong_call,expected', [
    (False, False, True), (True, False, None), (True, True, False),
])
def test_tool_content_scores_final_text_without_hiding_call_failures(unclosed, wrong_call, expected):
    from giraffe.models import ToolExpectation
    from giraffe.tool_checks import default_tool_fixture

    fixture_config = default_tool_fixture()
    expectation = ToolExpectation(tools=fixture_config.tools,
        expected_calls=fixture_config.expected_calls,
        expected_content={'mode': 'exact', 'value': 'Checking Delhi.'})
    spec = fixture('tool', None, tool_expectation=expectation)
    output = '<think>Need weather.' if unclosed else '<think>Need weather.</think>Checking Delhi.'
    scored = score_response(spec, record(spec, output, finish_reason='tool_calls', tool_calls=[{
        'id': 'call1', 'type': 'function', 'function': {'name': 'get_weather',
        'arguments': json.dumps({'city': 'Paris' if wrong_call else 'Delhi'})}}]))
    assert scored.score is expected
    assert scored.output == output
    if wrong_call:
        assert scored.tool_evaluation.calls.status == 'fail'
    elif unclosed:
        assert scored.tool_evaluation.content.status == 'inconclusive'
    else:
        assert scored.tool_evaluation.content.status == 'pass'


@pytest.mark.parametrize("check_id,scorer,expected,correct_output,wrong_output,capped_output", [
    ("correctness", "exact", "42", "42", "14", "4"),
    ("json", "json", {"count": 42}, '{"count":42}', '{"count":14}', '{"count":'),
])
@pytest.mark.parametrize("correct,wrong,capped,threshold,status", [
    (0, 1, 9, .9, "inconclusive"),
    (0, 1, 9, math.nextafter(.9, 0), "inconclusive"),
    (0, 1, 9, math.nextafter(.9, 1), "fail"),
    (0, 2, 8, .9, "fail"),
    (0, 0, 10, .9, "inconclusive"),
    (8, 2, 0, .8, "pass"),
    (8, 2, 0, math.nextafter(.8, 1), "fail"),
    (0, 10, 0, .9, "fail"),
    (10, 0, 0, .9, "pass"),
    (9, 0, 1, .9, "inconclusive"),
])
def test_incomplete_answer_verdict_requires_unrecoverable_correctness_failure(
    check_id, scorer, expected, correct_output, wrong_output, capped_output,
    correct, wrong, capped, threshold, status,
):
    settings = config(checks=[check_id], default_concurrency=1,
                      limits=Limits(min_correctness=threshold, min_samples=2))
    state = runner._Run(settings, None, None)
    spec = fixture(scorer, expected, **({"schema": {}} if scorer == "json" else {})).model_copy(
        update={"check_ids": [check_id]})
    answers = ([(correct_output, "stop")] * correct + [(wrong_output, "stop")] * wrong
               + [(capped_output, "length")] * capped)
    state.records = [score_response(spec, record(spec, output, id=str(index), finish_reason=finish))
                     for index, (output, finish) in enumerate(answers)]
    assert [item.score for item in state.records] == [True] * correct + [False] * wrong + [None] * capped

    result = next(item for item in runner._checks(state, settings.targets[0]) if item.id == check_id)
    assert result.status == status
    # JSON reports retain the observed score; the optimistic bound is not a measured accuracy.
    exported = result.model_dump(mode="json")
    assert exported["metrics"]["correct"] == correct
    assert exported["metrics"]["scored"] == correct + wrong
    assert exported["metrics"]["attempted"] == len(answers)
    assert exported["metrics"]["accuracy"] == (correct / (correct + wrong) if correct + wrong else None)


@pytest.mark.parametrize("threshold,status", [(.9, "inconclusive"), (math.nextafter(.9, 1), "fail")])
def test_recovery_incomplete_answers_use_the_full_attempted_set(threshold, status):
    settings = config(checks=["recovery"], default_concurrency=1, samples=2,
                      limits=Limits(min_correctness=threshold, min_samples=2))
    state = runner._Run(settings, None, None)
    state.observations["local"]["sustained_complete"] = True
    answers = ([("recovery_baseline", "42", "stop")] * 2
               + [("sustained", "14", "stop")]
               + [("sustained", "4", "length")] * 5
               + [("recovery", "4", "length")] * 2)
    for index, (scenario, output, finish) in enumerate(answers):
        spec = fixture(expected="42").model_copy(update={"scenario": scenario, "check_ids": ["recovery"]})
        state.records.append(score_response(spec, record(
            spec, output, id=str(index), finish_reason=finish, elapsed_ms=10, first_output_ms=1)))

    result = next(item for item in runner._checks(state, settings.targets[0]) if item.id == "recovery")
    assert result.status == status
    assert result.metrics["correct"] == 2 and result.metrics["scored"] == 3
    assert result.metrics["attempted"] == 10 and result.metrics["accuracy"] == 2 / 3
    assert result.metrics["unscored_completions"] == 7


@pytest.mark.parametrize("wrong,capped,threshold,status", [
    (1, 9, .9, "inconclusive"),
    (1, 9, math.nextafter(.9, 1), "fail"),
    (10, 0, .9, "fail"),
])
def test_pack_loaded_incomplete_answers_cannot_prematurely_fail_a_case(wrong, capped, threshold, status):
    settings = config(checks=["correctness"], default_concurrency=1, request_source="request_pack",
                      request_pack={"version": 1, "cases": [{
                          "fixture_id": "answer", "messages": [{"role": "user", "content": "Compute."}],
                          "scorer": "exact", "expected": "42"}]},
                      limits=Limits(min_correctness=threshold, min_samples=2))
    state = runner._Run(settings, None, None)
    original = state.pack_specs[0]
    answers = ([("pack_control", "42", "stop")]
               + [("pack_loaded", "14", "stop")] * wrong
               + [("pack_loaded", "4", "length")] * capped)
    for index, (scenario, output, finish) in enumerate(answers):
        spec = original.model_copy(update={"scenario": scenario})
        state.records.append(score_response(spec, record(
            spec, output, id=str(index), finish_reason=finish, workload=spec.workload)))

    result = next(item for item in runner._checks(state, settings.targets[0]) if item.id == "correctness")
    pack = result.metrics["request_pack"]
    loaded = pack["cases"][0]["loaded"]
    assert pack["control_status"] == "pass"
    assert loaded["status"] == pack["loaded_status"] == result.status == status
    assert loaded["correct"] == 0 and loaded["scored"] == wrong
    assert loaded["attempted"] == wrong + capped and loaded["accuracy"] == 0


def test_recovery_incomplete_baseline_cannot_become_a_pass():
    settings = config(checks=["recovery"], default_concurrency=1, samples=9,
                      limits=Limits(min_correctness=.95, min_samples=2))
    state = runner._Run(settings, None, None)
    state.observations["local"]["sustained_complete"] = True
    answers = ([("recovery_baseline", "4", "length")] * 9
               + [("sustained", "42", "stop")] * 2
               + [("recovery", "14", "stop")]
               + [("recovery", "42", "stop")] * 8)
    for index, (scenario, output, finish) in enumerate(answers):
        spec = fixture(expected="42").model_copy(update={"scenario": scenario, "check_ids": ["recovery"]})
        state.records.append(score_response(spec, record(
            spec, output, id=str(index), finish_reason=finish, elapsed_ms=10, first_output_ms=1)))

    result = next(item for item in runner._checks(state, settings.targets[0]) if item.id == "recovery")
    assert result.status == "inconclusive"
    assert result.metrics["correct"] == 10 and result.metrics["scored"] == 11
    assert result.metrics["attempted"] == 20 and result.metrics["accuracy"] == 10 / 11
    assert result.metrics["unscored_completions"] == 9


def test_recovery_tolerated_request_failure_does_not_require_an_answer_score():
    settings = config(checks=["recovery"], default_concurrency=1, samples=2,
                      limits=Limits(max_error_rate=.34, min_samples=2, recovery_max_ratio=2))
    state = runner._Run(settings, None, None)
    state.observations["local"]["sustained_complete"] = True
    for index, scenario in enumerate(["recovery_baseline"] * 2 + ["sustained"] * 3 + ["recovery"] * 2):
        spec = fixture(expected="42").model_copy(update={"scenario": scenario, "check_ids": ["recovery"]})
        answer = record(spec, "42", id=str(index), finish_reason="stop", elapsed_ms=10, first_output_ms=1)
        if index == 4:
            answer = answer.model_copy(update={"status": "failed", "valid": False,
                                               "output": "", "error": "HTTP 503"})
        else:
            answer = score_response(spec, answer)
        state.records.append(answer)

    result = next(item for item in runner._checks(state, settings.targets[0]) if item.id == "recovery")
    assert result.status == "pass"
    assert result.metrics["sustained_error_rate"] == 1 / 3
    assert result.metrics["scored"] == 6 and result.metrics["attempted"] == 7
    assert result.metrics["unscored_completions"] == 0


@pytest.mark.parametrize("request_status", ["failed", "timeout", "cancelled", "completed"])
@pytest.mark.parametrize("capped,threshold,status", [
    (0, .9, "fail"),
    (8, .9, "inconclusive"),
    (8, math.nextafter(.9, 1), "fail"),
])
def test_recovery_correctness_bound_excludes_invalid_requests(
    request_status, capped, threshold, status,
):
    settings = config(checks=["recovery"], default_concurrency=1, samples=2,
                      limits=Limits(min_correctness=threshold, max_error_rate=.8,
                                    min_samples=2, recovery_max_ratio=2))
    state = runner._Run(settings, None, None)
    state.observations["local"]["sustained_complete"] = True
    answers = ([("recovery_baseline", "42", "stop")] * 2
               + [("sustained", "42", "stop")] * 6
               + [("sustained", "14", "stop")] * 2
               + [("sustained", "4", "length")] * capped
               + [("sustained", "", None)] * 8
               + [("recovery", "42", "stop")] * 2)
    for index, (scenario, output, finish) in enumerate(answers):
        spec = fixture(expected="42").model_copy(update={"scenario": scenario, "check_ids": ["recovery"]})
        answer = record(spec, output, id=str(index), finish_reason=finish,
                        elapsed_ms=10, first_output_ms=1)
        if finish is None:
            answer = answer.model_copy(update={"status": request_status, "valid": False})
        state.records.append(score_response(spec, answer))

    result = next(item for item in runner._checks(state, settings.targets[0]) if item.id == "recovery")
    assert result.status == status
    assert result.metrics["correct"] == 10 and result.metrics["scored"] == 12
    assert result.metrics["accuracy"] == 10 / 12
    assert result.metrics["attempted"] == 20 + capped
    assert result.metrics["completed"] == 12 + capped
    assert result.metrics["unscored_completions"] == capped


@pytest.mark.parametrize("request_status", ["failed", "timeout", "cancelled", "completed"])
def test_correctness_bound_without_valid_completions_has_no_answer_evidence(request_status):
    spec = fixture()
    failed = record(spec, "", status=request_status, valid=False)
    assert runner._cannot_meet_correctness(runner._stats([failed]), .9) is False
    assert runner._cannot_meet_correctness(runner._stats([]), .9) is False


@pytest.mark.parametrize("output", ['{"count":14}', '{"other":42}'])
def test_complete_wrong_json_at_token_cap_still_fails(output):
    settings = config(checks=["json"], default_concurrency=1)
    state = runner._Run(settings, None, None)
    spec = fixture("json", {"count": 42}, schema={"type": "object", "required": ["count"]}).model_copy(
        update={"check_ids": ["json"]})
    state.records = [score_response(spec, record(spec, output, id=str(index), finish_reason="length"))
                     for index in range(2)]
    assert all(item.score is False for item in state.records)

    result = next(item for item in runner._checks(state, settings.targets[0]) if item.id == "json")
    assert result.status == "fail"
    assert result.metrics["correct"] == 0 and result.metrics["scored"] == 2
    assert result.metrics["accuracy"] == 0


LOOP = "The weather is nice today. " * 12


@pytest.mark.parametrize("text,looping", [
    ("", False), ("ab ab ab", False), ("4", False),
    ("The capital of France is Paris, a city on the Seine known for its museums and cafes.", False),
    ("no " * 40, True), (LOOP, True), (LOOP + "The weath", True),
    ("A plausible answer begins with careful reasoning about the numbers " + "no " * 3, False),
])
def test_repetition_loop_detects_only_degenerate_repetition(text, looping):
    from giraffe.fixtures import repetition_loop
    assert repetition_loop(text) is looping


@pytest.mark.parametrize("scorer", ["exact", "contains"])
def test_capped_reply_repeating_unrelated_text_is_scored_wrong(scorer):
    from giraffe.fixtures import REPEATED_AT_CAP
    spec = fixture(scorer, "42")
    scored = score_response(spec, record(spec, LOOP, finish_reason="length"))
    assert scored.score is False and scored.score_message == REPEATED_AT_CAP
    # Reasoning closed before the loop cannot supply the answer either.
    closed = record(spec, "<think>The answer is 42.</think>" + LOOP, finish_reason="length")
    assert score_response(spec, closed).score_message == REPEATED_AT_CAP


def test_capped_partial_answer_and_loop_containing_answer_stay_unscored():
    spec = fixture("exact", "The answer is 42 because six times seven is 42.")
    partial = score_response(spec, record(spec, "The answer is 42 because six", finish_reason="length"))
    assert partial.score is None and partial.score_message == "truncated before a complete answer"



@pytest.mark.parametrize("scorer,output", [
    ("exact", "42\n" * 60), ("exact", "The answer is 42. " * 12), ("contains", "Maybe 42. " * 12),
])
def test_capped_loop_repeating_the_answer_is_unscored_as_repeated(scorer, output):
    from giraffe.fixtures import REPEATED_ANSWER_AT_CAP
    spec = fixture(scorer, "42")
    looped = score_response(spec, record(spec, output, finish_reason="length"))
    assert looped.score is None and looped.score_message == REPEATED_ANSWER_AT_CAP


@pytest.mark.parametrize("check_id", ["sessions", "cancellation", "consistency", "recovery"])
def test_loops_outside_answer_checks_keep_truncated_behaviour(check_id):
    spec = fixture("exact", "42").model_copy(update={"check_ids": [check_id]})
    for output in (LOOP, "42\n" * 60):
        scored = score_response(spec, record(spec, output, finish_reason="length"))
        assert scored.score is None and scored.score_message == "truncated before a complete answer"


@pytest.mark.parametrize("scorer,expected,output", [
    ("exact", " ".join(["0"] * 200), " ".join(["0"] * 60)),
    ("contains", "ha " * 50, "ha " * 30),
    ("json", [{"id": 1}] * 40, '[' + '{"id": 1}, ' * 20),
    ("exact", "东京东京", "东京" * 3 + "东"),
])
def test_capped_loop_that_could_still_be_the_answer_stays_unscored(scorer, expected, output):
    spec = fixture(scorer, expected, **({"schema": {}} if scorer == "json" else {}))
    scored = score_response(spec, record(spec, output, finish_reason="length"))
    assert scored.score is None and scored.score_message == "truncated before a complete answer"


def test_capped_json_loop_without_expected_answer_keeps_schema_scoring():
    spec = fixture("json", None, schema={"type": "object"})
    scored = score_response(spec, record(spec, "I am not able to produce that record right now. " * 12,
                                         finish_reason="length"))
    assert scored.score is False and scored.score_message.startswith("Invalid JSON at line 1, column 1.")
