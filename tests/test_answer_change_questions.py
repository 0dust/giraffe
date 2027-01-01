"""What identifies a question: its text, answer key and effective task constraints."""

import asyncio
import base64
import json
from itertools import count

import httpx
import pytest

from giraffe import concurrent_load, question_identity, workloads
from giraffe.client import LLMClient
from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.fixtures import score_response
from giraffe.models import LoadTestSettings, RunConfig
from giraffe.question_identity import question_version
from giraffe.runner import record_sink, run_suite
from giraffe.scoring_facts import response_constraint_digest
from tests.answer_change_runs import (
    attempts, changes_between, linked, question_spec, questions, reasons, recorded, reloaded, unmatched, versioned_report,
)
from tests.fake_endpoint import FakeEndpoint
from tests.test_client import event
from tests.test_judging import response, transport
from tests.test_reporting import make_report
from tests.test_tool_conversations import config as tool_conversation_config
from tests.test_workloads import text_tool_fixture
from tests.virtual_clock import run_virtual


def version(spec):
    return recorded("run", 0, spec, spec.expected).question_version


@pytest.mark.parametrize("scorer, before, equivalent, changed", [
    ("exact", {"expected": "River Bend"}, {"expected": " River   Bend "}, {"expected": "River Bank"}),
    ("contains", {"expected": "River Bend"}, {"expected": " River\nBend "}, {"expected": "River Bank"}),
    ("none", {"expected": None, "must_not_contain": ["foo", "wrong"]},
     {"expected": None, "must_not_contain": ["wrong", "foo"]}, {"expected": None, "must_not_contain": ["bar", "wrong"]}),
])
def test_only_a_different_answer_key_changes_the_question(tmp_path, scorer, before, equivalent, changed):
    def saved(name, options, reply):
        report = versioned_report(name, [recorded(name, 0, question_spec(scorer=scorer, **options), reply)])
        return reloaded(report, tmp_path / name)

    baseline = saved("baseline", before, "River Bend")
    assert questions(changes_between(saved("equivalent", equivalent, "wrong"), baseline)) == (1, 0, 0, 0, 0)
    assert reasons(changes_between(saved("changed", changed, "wrong"), baseline)) == {"question_changed": (1, 1)}


def test_expecting_json_null_differs_from_checking_only_the_schema():
    records = [recorded("run", 0, question_spec(scorer="json", expected=None, expected_provided=provided,
                                                schema={"type": ["null", "integer"]}), "null")
               for provided in (True, False)]
    assert [record.score for record in records] == [True, True]
    assert records[0].question_version != records[1].question_version


def load_spec(filler=200, nonce="a" * 32, shape="short_short", settings=None):
    return concurrent_load.make_spec(settings or LoadTestSettings(), shape, "load", {}, filler, nonce=nonce)


def prefix_specs(nonce=lambda: "a" * 32, **prefix):
    config = RunConfig(targets=[{"name": "local", "url": "http://localhost", "model": "test"}], checks=["prefix"],
                       prefix={"prefix_chars": 128, "repeats": 2, "history_turns": 2, **prefix})
    return list(workloads.prefix_requests(config, nonce=nonce))


def test_generated_load_questions_ignore_nonce_and_filler_but_keep_task_and_size(monkeypatch):
    original, prepared_again = load_spec(), load_spec(250, "b" * 32)
    assert original.messages != prepared_again.messages
    expected = version(original)
    assert expected and version(prepared_again) == expected
    assert version(load_spec(shape="short_long")) != expected

    larger = LoadTestSettings()
    larger.profile.short.input_tokens += 1
    assert version(load_spec(settings=larger)) != expected
    monkeypatch.setattr(concurrent_load, "_LOAD_SHORT", "What is the box label? Reply with the label only.")
    assert version(load_spec()) != expected


def test_generated_prefix_questions_ignore_nonces_but_keep_trial_role_and_size():
    nonces = count()
    before, again = prefix_specs(), prefix_specs(lambda: f"{next(nonces):032x}")
    assert [spec.messages for spec in before] != [spec.messages for spec in again]
    versions = [version(spec) for spec in before]
    assert versions == [version(spec) for spec in again]
    assert len(set(versions[:4])) == 4
    assert all(old != version(spec) for old, spec in zip(versions[:4], prefix_specs(prefix_chars=256)))

    baseline = versioned_report("baseline", [recorded("baseline", i, spec, spec.expected) for i, spec in enumerate(before)])
    current = versioned_report("current", [recorded("current", i, spec, "Wrong" if i == 1 else spec.expected)
                                           for i, spec in enumerate(again)])
    assert linked(changes_between(current, baseline)) == {("baseline-1", "current-1")}


@pytest.mark.parametrize("module, name, replacement, specs", [
    (concurrent_load, "_NONCE", "Other {nonce}\n", lambda: [load_spec()]),
    (concurrent_load, "_LOAD_FILLER", "The team reviewed the revised delivery notes. ", lambda: [load_spec()]),
    (workloads, "_PREFIX_NONCE", "{nonce} ", lambda: prefix_specs()[:4]),
])
def test_generated_questions_include_the_prompt_template(monkeypatch, module, name, replacement, specs):
    before = [version(spec) for spec in specs()]
    monkeypatch.setattr(module, name, replacement)
    assert all(old != new for old, new in zip(before, map(version, specs()), strict=True))


@pytest.mark.parametrize("truncation, equal", [("absent", True), ("removed", True), ("active", False)])
@pytest.mark.parametrize("stream", [False, True])
def test_truncated_generated_prompts_are_identified_by_their_exact_text(monkeypatch, truncation, equal, stream):
    def reply(request):
        assert ("truncate_prompt_tokens" in json.loads(request.content)) is (truncation == "active")
        if stream:
            return httpx.Response(200, content=event("K7P4", finish="stop") + b"data: [DONE]\n\n")
        return response("K7P4")

    transport(monkeypatch, reply)
    config = RunConfig(targets=[{"name": "local", "url": "http://localhost", "model": "test"}], stream=stream,
                       request_options={} if truncation == "absent" else {"truncate_prompt_tokens": 4})

    async def versions():
        async with LLMClient(config.targets[0], config) as client:
            for filler in (200, 250):
                spec = load_spec(filler)
                if truncation == "removed":
                    spec.options["truncate_prompt_tokens"] = None
                record = score_response(spec, await client.execute(spec))
                record.answer_checked = True  # The request engine records this.
                yield question_version(record)

    async def collect():
        return [value async for value in versions()]

    first, second = run_virtual(monkeypatch, collect())
    assert first and second and (first == second) is equal


@pytest.mark.parametrize("cancel", [False, True])
def test_question_hashing_waits_until_all_requests_finish(monkeypatch, cancel):
    active, hashed = 0, []
    enter, leave = LLMClient.__aenter__, LLMClient.__aexit__

    async def client_enter(client):
        nonlocal active
        active += 1
        return await enter(client)

    async def client_exit(client, *args):
        nonlocal active
        try:
            return await leave(client, *args)
        finally:
            active -= 1

    def guarded(record):
        hashed.append(active)
        return question_version(record)

    transport(monkeypatch, lambda request: response("K7P4"))
    monkeypatch.setattr(LLMClient, "__aenter__", client_enter)
    monkeypatch.setattr(LLMClient, "__aexit__", client_exit)
    monkeypatch.setattr("giraffe.runner.question_version", guarded)
    config = RunConfig(targets=[{"name": "local", "url": "http://localhost", "model": "test"}], checks=["prefix"],
                       stream=False, context_limit=32768, prefix={"prefix_chars": 65536, "repeats": 2, "history_turns": 2})

    async def scenario():
        def finished(record):
            if cancel and record.scenario == "prefix_shared":
                task.cancel()

        token = record_sink.set(finished)
        try:
            task = asyncio.create_task(run_suite(config))
            if not cancel:
                return await task
            with pytest.raises(asyncio.CancelledError) as interrupted:
                await task
            return interrupted.value.giraffe_report
        finally:
            record_sink.reset(token)

    report = run_virtual(monkeypatch, scenario())
    assert hashed and not any(hashed)
    prefix = [record for record in report.requests if record.scenario == "prefix_shared"]
    assert prefix and all(record.question_version for record in prefix)


def test_a_recovered_run_has_no_question_identity(tmp_path, monkeypatch):
    spec = load_spec()
    writer = EvidenceWriter(tmp_path)
    finished = recorded("run", 0, spec, spec.expected)
    finished.question_version = None  # The runner adds it after the last request.
    writer.record_finished(finished)
    writer.close()
    monkeypatch.setattr(question_identity, "question_version", lambda record: pytest.fail("recovery must not hash"))
    recovered = recover_evidence(tmp_path, {"config": make_report(count=0).manifest["config"]})
    record, = recovered.requests
    assert record.score is True and record.question_version is None
    assert "grading_versions" not in recovered.manifest


@pytest.mark.parametrize("before, after, same", [
    pytest.param({}, {"bad_words": ["Paris"]}, False, id="bad-words"),
    pytest.param({"guided_choice": ["Paris"]}, {"guided_choice": ["Paris", "Oslo"]}, False, id="guided-choice"),
    pytest.param({"allowed_token_ids": [13]}, {"allowed_token_ids": [13, 18]}, False, id="allowed-token-ids"),
    pytest.param({}, {"opaque_provider_rule": "private-rule"}, False, id="unclassified-option"),
    pytest.param({}, {"stop_token_ids": [99]}, True, id="stop-token-ids"),
    pytest.param({"stop": "[END]"}, {"stop": "[DONE]"}, True, id="stop"),
    pytest.param({"stop": "[END]"}, {"stop": "[END]", "include_stop_str_in_output": True}, True, id="stop-inclusion"),
    pytest.param({"max_tokens": 16}, {"max_tokens": 32}, True, id="output-cap"),
    pytest.param({}, {"min_tokens": 4}, True, id="minimum-output"),
    pytest.param({}, {"ignore_eos": True}, True, id="ignore-eos"),
    pytest.param({"temperature": 0.1}, {"temperature": 0.7}, True, id="sampling"),
    pytest.param({}, {"truncate_prompt_tokens": 4}, False, id="truncation"),
    pytest.param({"truncate_prompt_tokens": 4, "truncation_side": "left"},
                 {"truncate_prompt_tokens": 4, "truncation_side": "right"}, False, id="truncation-side"),
    pytest.param({"truncation_side": "left"}, {"truncation_side": "right"}, True, id="inactive-truncation-side"),
    pytest.param({}, {"stream": True, "stream_options": {"include_usage": True}}, True, id="stream-telemetry"),
    pytest.param({}, {"stream_options": {"unknown": True}}, False, id="unknown-stream-options"),
])
def test_task_constraints_exclude_delivery_and_sampling(before, after, same):
    assert (response_constraint_digest(before) == response_constraint_digest(after)) is same


@pytest.mark.parametrize("envelope", ["response_format", "structured_outputs"])
def test_schema_property_order_is_part_of_the_task(tmp_path, monkeypatch, envelope):
    """Constrained decoding writes properties in schema order, so the order can change the answer."""
    def respond(request):
        payload = json.loads(request.content)
        if envelope not in payload:
            return response("OK")
        schema = payload[envelope]["json_schema"]["schema"] if envelope == "response_format" else payload[envelope]["json"]
        order = schema["properties"]["coords"]["properties"]
        return response(json.dumps({"coords": dict.fromkeys(order, 1)}, separators=(",", ":")))

    def run(label, order, reverse_keywords=False):
        coords = {"type": "object", "properties": {key: {"type": "integer"} for key in order},
                  "required": ["x", "y"], "additionalProperties": False}
        if reverse_keywords:
            coords = dict(reversed(coords.items()))
        schema = {"type": "object", "properties": {"coords": coords}, "required": ["coords"], "additionalProperties": False}
        constraint = {"json": schema} if envelope == "structured_outputs" else {
            "type": "json_schema", "json_schema": {"name": "coords", "strict": True, "schema": schema}}
        config = RunConfig(
            targets=[{"name": "local", "url": "http://target", "model": "candidate"}], checks=["correctness"],
            request_source="request_pack", concurrency=1, stream=False, max_memory_mb=0, request_pack={"version": 1, "cases": [
                {"fixture_id": "coords", "messages": [{"role": "user", "content": "Return compact coordinates."}],
                 "scorer": "exact", "expected": '{"coords":{"x":1,"y":1}}', "options": {envelope: constraint}},
                {"fixture_id": "control", "messages": [{"role": "user", "content": "Return OK."}],
                 "scorer": "exact", "expected": "OK"},
            ]})
        return reloaded(run_virtual(monkeypatch, run_suite(config)), tmp_path / label)

    transport(monkeypatch, respond)
    baseline = run("baseline", "xy")
    assert attempts(changes_between(run("same", "xy", reverse_keywords=True), baseline)) == (0, 0, 4, 0)
    changes = changes_between(run("reordered", "yx"), baseline)
    assert attempts(changes) == (0, 0, 2, 0) and reasons(changes) == {"task_compatibility_unknown": (2, 2)}


def test_saved_tool_history_and_offered_tools_are_part_of_the_question(tmp_path, monkeypatch):
    """A tool call in place of the answer is a wrong answer to the same question."""
    called = {"id": "call_2", "type": "function", "function": {"name": "get_order", "arguments": "{}"}}
    calls_again = False

    def respond(request):
        if not calls_again:
            return response("refunded")
        return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [called]},
                                                      "finish_reason": "tool_calls"}]})

    def run(label, result="refunded", description="Look up an order"):
        config = RunConfig(
            targets=[{"name": "local", "url": "http://target", "model": "candidate"}], checks=["correctness"],
            request_source="request_pack", concurrency=1, stream=False, max_memory_mb=0, retention="none",
            request_pack={"version": 1, "cases": [{
                "fixture_id": "refund", "scorer": "exact", "expected": "refunded",
                "tools": [{"type": "function", "function": {"name": "get_order", "description": description}}],
                "messages": [{"role": "user", "content": "Where is my refund?"},
                             {"role": "assistant", "content": None, "tool_calls": [called | {"id": "call_1"}]},
                             {"role": "tool", "tool_call_id": "call_1", "content": result}]}]})
        return reloaded(run_virtual(monkeypatch, run_suite(config)), tmp_path / label)

    transport(monkeypatch, respond)
    baseline = run("baseline")
    assert reasons(changes_between(run("other-result", result="pending"), baseline)) == {"question_changed": (2, 2)}
    assert reasons(changes_between(run("other-tools", description="Find an order"), baseline)) == {
        "task_compatibility_unknown": (2, 2)}
    calls_again = True
    changes = changes_between(run("calls-again"), baseline)
    assert questions(changes) == (1, 0, 0, 0, 0) and attempts(changes) == (2, 0, 0, 0) and unmatched(changes) == (0, 0)


def test_a_saved_image_is_part_of_the_question(tmp_path, monkeypatch):
    """Runs keep the type, size and SHA-256 of an image, which is enough to tell questions apart."""
    answer = "apple"

    def run(label, image=b"first", detail="low"):
        url = "data:image/png;base64," + base64.b64encode(image).decode()
        config = RunConfig(
            targets=[{"name": "local", "url": "http://target", "model": "candidate"}], checks=["correctness"],
            request_source="request_pack", concurrency=1, stream=False, max_memory_mb=0,
            request_pack={"version": 1, "cases": [{
                "fixture_id": "fruit", "scorer": "exact", "expected": "apple",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Which fruit?"},
                    {"type": "image_url", "image_url": {"url": url, "detail": detail}}]}]}]})
        return reloaded(run_virtual(monkeypatch, run_suite(config)), tmp_path / label)

    transport(monkeypatch, lambda request: response(answer))
    baseline = run("baseline")
    assert reasons(changes_between(run("other-image", b"other"), baseline)) == {"question_changed": (2, 2)}
    assert reasons(changes_between(run("other-detail", detail="high"), baseline)) == {"question_changed": (2, 2)}
    answer = "pear"
    changes = changes_between(run("same-image"), baseline)
    assert questions(changes) == (1, 0, 0, 0, 0) and attempts(changes) == (2, 0, 0, 0) and unmatched(changes) == (0, 0)


@pytest.mark.asyncio
@pytest.mark.realtime(reason="checks the options that reach a loopback endpoint")
async def test_a_fixture_option_outranks_a_changed_run_option(tmp_path):
    prompt = "Copy exactly: A"
    fixtures = tmp_path / "custom.json"
    fixtures.write_text(json.dumps([{
        "fixture_id": "overridden", "messages": [{"role": "user", "content": prompt}],
        "scorer": "exact", "expected": "A", "options": {"guided_choice": ["A", "INCORRECT"]},
    }]))
    with FakeEndpoint(fault_contains=prompt) as endpoint:
        async def run(name, choice):
            return reloaded(await run_suite(RunConfig(
                targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}], checks=["correctness"],
                concurrency=1, samples=4, stream=False, retention="none", custom_fixtures=str(fixtures),
                request_options={"guided_choice": [choice]})), tmp_path / name)

        baseline = await run("baseline", "OLD")
        endpoint.mode = "wrong"
        current = await run("current", "NEW")
    changes = changes_between(current, baseline)
    assert changes["changes"]["correct_to_incorrect"][0]["fixture_id"] == "overridden"
    assert attempts(changes) == (1, 0, 0, 0) and reasons(changes) == {"task_compatibility_unknown": (3, 3)}


@pytest.mark.asyncio
@pytest.mark.realtime(reason="checks tool options on streamed and complete loopback requests")
@pytest.mark.parametrize("fixture_changes", [True, False], ids=["fixture-parallel-calls", "outranked-run-choice"])
async def test_tool_answers_pair_by_the_options_that_were_sent(tmp_path, fixture_changes):
    with FakeEndpoint(mode="tool_content") as endpoint:
        async def run(name, current):
            override = {"options": {"parallel_tool_calls": current}} if fixture_changes else {"choice": {"mode": "auto"}}
            options = {} if fixture_changes else {"tool_choice": "required" if current else "none"}
            return reloaded(await run_suite(RunConfig(
                targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}], checks=["tools"],
                tool_checks={"fixtures": [text_tool_fixture() | override]}, samples=1, retention="none",
                request_options=options)), tmp_path / name)

        baseline = await run("baseline", False)
        endpoint.mode = "tool_content_missing"
        current = await run("current", True)
    changes = changes_between(current, baseline)
    if fixture_changes:
        assert reasons(changes)["task_compatibility_unknown"] == (2, 2)
    else:
        assert attempts(changes)[0] == 2 and unmatched(changes) == (0, 0)


def test_repeated_tool_cases_pair_by_attempt(tmp_path, monkeypatch):
    """Tool cases repeat one after another, so a miss on another attempt is both a loss and a gain."""
    sent, wrong = count(), 0

    def respond(request):
        if "tools" not in json.loads(request.content):
            return response("OK")
        city = "Berlin" if next(sent) == wrong else "Delhi"
        call = {"id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": json.dumps({"city": city})}}
        return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [call]},
                                                      "finish_reason": "tool_calls"}]})

    def run(label):
        config = RunConfig(targets=[{"name": "local", "url": "http://target", "model": "candidate"}],
                           checks=["tools"], samples=3, stream=False, max_memory_mb=0)
        return reloaded(run_virtual(monkeypatch, run_suite(config)), tmp_path / label)

    transport(monkeypatch, respond)
    baseline = run("baseline")
    sent, wrong = count(), 1
    changes = changes_between(run("current"), baseline)
    assert attempts(changes) == (1, 1, 1, 0) and unmatched(changes) == (0, 0)


@pytest.mark.asyncio
@pytest.mark.realtime(reason="runs a tool conversation over loopback HTTP")
async def test_tool_conversation_turns_are_never_paired(tmp_path):
    with FakeEndpoint(mode="conversation") as endpoint:
        baseline, current = [reloaded(await run_suite(tool_conversation_config(endpoint)), tmp_path / side)
                             for side in ("baseline", "current")]
    turns = sum(row.workload.get("selection") == "conversation" for row in current.requests)
    changes = changes_between(current, baseline)
    assert turns and reasons(changes) == {"unidentified": (turns, turns)}
    assert changes["counts"]["not_fully_compared"] and not changes["counts"]["unchanged"]
