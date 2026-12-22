"""Baseline answer matching across effective request constraints."""

import json

import pytest

from giraffe.cli_parser import load_report
from giraffe.models import RunConfig
from giraffe.reporting import compare_baseline, write_report
from giraffe.run_wire import api_report, public_request_record
from giraffe.runner import run_suite
from giraffe.scoring_facts import response_constraint_digest
from tests.fake_endpoint import FakeEndpoint, _Scenario
from tests.test_judging import response, transport
from tests.test_workloads import text_tool_fixture
from tests.virtual_clock import run_virtual


@pytest.mark.parametrize("before, after, comparable", [
    pytest.param({}, {"bad_words": ["Paris"]}, False, id="bad-words"),
    pytest.param({"guided_choice": ["Paris"]}, {"guided_choice": ["Paris", "Oslo"]}, False, id="guided-choice"),
    pytest.param({"allowed_token_ids": [13]}, {"allowed_token_ids": [13, 18]}, False, id="allowed-token-ids"),
    pytest.param({}, {"opaque_provider_rule": "private-rule"}, False, id="unclassified-option"),
    pytest.param({}, {"stop_token_ids": [99]}, True, id="stop-token-ids"),
    pytest.param({"stop": "[END]"}, {"stop": ["[END]"]}, True, id="equivalent-stop"),
    pytest.param({"stop": "[END]"}, {"stop": "[DONE]"}, True, id="active-stop-change"),
    pytest.param({"max_tokens": 16}, {"max_tokens": 32}, True, id="output-cap"),
    pytest.param({}, {"min_tokens": 4}, True, id="minimum-output"),
    pytest.param({}, {"ignore_eos": True}, True, id="ignore-eos"),
    pytest.param({"temperature": 0.1}, {"temperature": 0.7}, True, id="sampling"),
    pytest.param({}, {"truncate_prompt_tokens": 4}, False, id="truncate-prompt-tokens"),
    pytest.param({"truncation_side": "left"}, {"truncation_side": "right"}, True, id="inactive-truncation-side"),
    pytest.param({}, {"include_stop_str_in_output": True}, True, id="inactive-stop-inclusion"),
    pytest.param({"stop": "[END]"}, {"stop": "[END]", "include_stop_str_in_output": False},
                 True, id="default-stop-inclusion"),
    pytest.param({}, {"stream_options": {"unknown": True}}, False, id="unknown-stream-options"),
])
def test_response_constraint_digest_classifies_effective_options(before, after, comparable):
    assert (response_constraint_digest(before) == response_constraint_digest(after)) is comparable


@pytest.mark.parametrize("envelope", ["response_format", "structured_outputs"])
def test_saved_answer_matching_preserves_nested_schema_property_order(tmp_path, monkeypatch, envelope):
    expected = '{"coords":{"x":1,"y":1}}'
    seen = []

    def respond(request):
        payload = json.loads(request.content)
        if envelope not in payload:
            return response("OK")
        if envelope == "response_format":
            schema = payload[envelope]["json_schema"]["schema"]
        else:
            schema = payload[envelope]["json"]
        properties = schema["properties"]["coords"]["properties"]
        seen.append(tuple(properties))
        return response(json.dumps({"coords": dict.fromkeys(properties, 1)}, separators=(",", ":")))

    def run(label, order, *, reverse_keywords=False):
        coords = {"type": "object", "properties": {key: {"type": "integer"} for key in order},
                  "required": ["x", "y"], "additionalProperties": False}
        # A literal example can have a field named "properties" without declaring a schema.
        example = {"meta": 1, "tags": 2}
        coords["examples"] = [{"properties": example}]
        if reverse_keywords:
            coords = dict(reversed(list(coords.items())))
            coords["examples"][0]["properties"] = dict(reversed(list(example.items())))
        schema = {"type": "object", "properties": {"coords": coords},
                  "required": ["coords"], "additionalProperties": False}
        constraint = {"type": "json_schema", "json_schema": {"name": "coords", "strict": True, "schema": schema}}
        if envelope == "structured_outputs":
            constraint = {"json": schema}
        config = RunConfig(
            targets=[{"name": "local", "url": "http://target", "model": "candidate"}],
            checks=["correctness"], request_source="request_pack", concurrency=1, stream=False,
            max_memory_mb=0, retention="none", request_pack={"version": 1, "cases": [
                {"fixture_id": "coords", "messages": [{"role": "user", "content": "Return compact coordinates."}],
                 "scorer": "exact", "expected": expected, "options": {envelope: constraint}},
                {"fixture_id": "control", "messages": [{"role": "user", "content": "Return OK."}],
                 "scorer": "exact", "expected": "OK"},
            ]},
        )
        report = run_virtual(monkeypatch, run_suite(config))
        path = write_report(report, tmp_path / label)
        return load_report(path), json.loads(path.read_text())["requests"]

    transport(monkeypatch, respond)
    baseline, raw = run("baseline", ("x", "y"))
    same, _ = run("same", ("x", "y"), reverse_keywords=True)
    reordered, _ = run("reordered", ("y", "x"))
    assert seen == [("x", "y")] * 4 + [("y", "x")] * 2
    assert {r["response_constraints_sha256"] for r in raw if r["fixture_id"] == "pack:control"} == {"-"}

    for report, comparable in ((same, True), (reordered, False)):
        coords = [record for record in report.requests if record.fixture_id == "pack:coords"]
        assert len(coords) == 2 and all(record.score is comparable for record in coords)
        assert all(record.response_constraints_sha256 == response_constraint_digest({})
                   for record in report.requests if record.fixture_id == "pack:control")
        target, = compare_baseline(report, baseline).baseline["targets"]
        changes = target["answer_changes"]
        assert changes["counts"] == {
            "correct_to_incorrect": 0, "incorrect_to_correct": 0, "unchanged_correct": 4 if comparable else 2,
            "unchanged_incorrect": 0, "unscored": 0,
        }
        assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == (0 if comparable else 2)


@pytest.mark.asyncio
@pytest.mark.realtime(reason="checks effective response constraints over loopback HTTP")
@pytest.mark.parametrize("source, constraints, comparable", [
    pytest.param("request_pack", None, False, id="pack-response-format"),
    pytest.param("custom_fixtures", None, False, id="custom-response-format"),
    pytest.param("request_pack", ({"stream": False}, {"stream": True}), True, id="stream"),
    pytest.param("request_pack", (
        {"truncate_prompt_tokens": 4, "truncation_side": "left"},
        {"truncate_prompt_tokens": 4, "truncation_side": "right"},
    ), False, id="active-truncation-side"),
])
async def test_saved_answer_matching_uses_effective_constraints(tmp_path, source, constraints, comparable):
    city_question = "Which city is the capital of France?"
    control_question = "Return OK."

    class CityEndpoint(FakeEndpoint):
        city = "Paris"

        def _answer(self, prompt):
            if prompt == city_question:
                return json.dumps({"city": self.city})
            if prompt == control_question:
                return "OK"
            return super()._answer(prompt)

    def response_format(alternative):
        return {"type": "json_schema", "json_schema": {"name": "city_answer", "strict": True, "schema": {
            "type": "object", "properties": {"city": {"type": "string", "enum": ["Paris", alternative]}},
            "required": ["city"], "additionalProperties": False,
        }}}

    if constraints is None:
        baseline_options = {"response_format": response_format("Berlin")}
        current_options = {"response_format": response_format("Oslo")}
    else:
        baseline_options, current_options = constraints
    with CityEndpoint() as endpoint:
        async def run(name, options, reply):
            endpoint.city = reply
            start = len(endpoint.requests)
            cases = [{
                "fixture_id": "city", "messages": [{"role": "user", "content": city_question}],
                "scorer": "json", "expected": {"city": "Paris"},
                "schema": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"], "additionalProperties": False},
                "options": {key: value for key, value in options.items() if key != "stream"},
            }, {
                "fixture_id": "control", "messages": [{"role": "user", "content": control_question}],
                "scorer": "exact", "expected": "OK",
            }]
            fixture_settings = {"request_source": "request_pack", "request_pack": {"version": 1, "cases": cases}}
            if source == "custom_fixtures":
                path = tmp_path / "questions.json"
                path.write_text(json.dumps(cases), encoding="utf-8")
                fixture_settings = {"custom_fixtures": str(path)}
            settings = RunConfig(targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}],
                checks=["correctness"], concurrency=1, samples=5, stream=options.get("stream", False),
                retention="none", **fixture_settings)
            write_report(await run_suite(settings), tmp_path / name)
            report = load_report(tmp_path / name)
            traffic = [payload for payload in endpoint.requests[start:]
                       if payload["messages"][-1]["content"] in {city_question, control_question}]
            return report, traffic

        baseline, before = await run("baseline", baseline_options, "Berlin")
        current, after = await run("current", current_options, "Paris")

    packed = source == "request_pack"
    requests_per_question = 2 if packed else 1
    city_before, city_after = ([payload for payload in traffic if payload["messages"][-1]["content"] == city_question]
                               for traffic in (before, after))
    assert len(city_before) == len(city_after) == requests_per_question
    for payload in city_before:
        assert {key: payload[key] for key in baseline_options} == baseline_options
        assert (current_options.keys() - baseline_options.keys()).isdisjoint(payload)
    streaming = {"stream": True, "stream_options": {"include_usage": True}} if current_options.get("stream") else {}
    assert city_after == [payload | current_options | streaming for payload in city_before]
    controls_before, controls_after = ([payload for payload in traffic
                                       if payload["messages"][-1]["content"] == control_question]
                                      for traffic in (before, after))
    assert len(controls_before) == len(controls_after) == requests_per_question
    assert controls_after == [payload | streaming for payload in controls_before]

    phases = {"pack_control", "pack_loaded"} if packed else {"correctness_c1"}
    identities = set()
    for fixture_id in ("city", "control"):
        recorded_id = f"pack:{fixture_id}" if packed else fixture_id
        old, new = ({r.scenario: r for r in report.requests if r.fixture_id == recorded_id}
                    for report in (baseline, current))
        assert set(old) == set(new) == phases
        for phase in phases:
            assert old[phase].score is (fixture_id == "control") and new[phase].score is True
            assert not old[phase].output and not new[phase].output
            private_values = {value for row in (old[phase], new[phase])
                              for value in (row.question_version, row.response_constraints_sha256)}
            assert all(private_values)
            identities.update(private_values)
            public_row = public_request_record(new[phase])
            assert {"question_version", "question_input", "response_constraints_sha256"}.isdisjoint(public_row)
            serialized = json.dumps(public_row)
            assert all(value not in serialized for value in private_values)

    comparison = compare_baseline(current, baseline)
    target, = comparison.baseline["targets"]
    changes = target["answer_changes"]
    expected_pairs = requests_per_question if comparable else 0
    expected_unmatched = requests_per_question - expected_pairs
    assert changes["counts"] == {"correct_to_incorrect": 0, "incorrect_to_correct": expected_pairs,
                                 "unchanged_correct": 2 if packed else 4, "unchanged_incorrect": 0, "unscored": 0}
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == expected_unmatched
    assert changes["unmatched"]["reasons"]["task_compatibility_unknown"] == {
        "baseline": expected_unmatched, "current": expected_unmatched,
    }
    assert len(changes["changes"]["incorrect_to_correct"]) == expected_pairs
    public = api_report(comparison)["baseline"]["targets"][0]["answer_changes"]
    assert public["counts"] == changes["counts"]
    if expected_unmatched:
        assert [item["reason"] for item in public["unmatched_reasons"]] == ["task_compatibility_unknown"]
    else:
        assert len(public["changes"]["incorrect_to_correct"]) == expected_pairs
    serialized = json.dumps(public)
    for private in identities | {city_question, "question_version", "response_constraints_sha256"}:
        assert private not in serialized


@pytest.mark.asyncio
@pytest.mark.realtime(reason="checks stop-string inclusion over loopback HTTP")
@pytest.mark.parametrize("source, stop", [
    pytest.param("request_pack", {"stop": "[END]"}, id="active-stop-string"),
    pytest.param("request_pack", {"stop_token_ids": [99]}, id="active-stop-token-id"),
    pytest.param("custom_fixtures", {"stop": "[END]"}, id="custom-fixture-stop"),
])
async def test_saved_answer_matching_respects_stop_string_inclusion(tmp_path, monkeypatch, source, stop):
    city_prompt = "Which city is the capital of France?"
    sibling_prompt = "Return OK."

    class StopEndpoint(FakeEndpoint):
        def _answer(self, prompt):
            if prompt == city_prompt:
                return "Paris[END]"
            if prompt == sibling_prompt:
                return "OK"
            return super()._answer(prompt)

    complete = _Scenario._completion

    def completion(scenario, payload):
        if payload["messages"][-1]["content"] == city_prompt:
            marker = "[END]" if payload.get("stop_token_ids") == [99] else payload.get("stop")
            # FakeEndpoint strips the designated marker from the simulated reply.
            payload = payload | {"stop": None if payload.get("include_stop_str_in_output") else marker}
        return complete(scenario, payload)

    monkeypatch.setattr(_Scenario, "_completion", completion)
    packed = source == "request_pack"
    requests_per_question = 2 if packed else 1
    with StopEndpoint() as endpoint:
        async def run(name, include_stop):
            inclusion = {"include_stop_str_in_output": include_stop}
            options = stop | inclusion
            start = len(endpoint.requests)
            cases = [{
                "fixture_id": fixture_id, "messages": [{"role": "user", "content": prompt}],
                "scorer": "exact", "expected": expected, "options": case_options,
            } for fixture_id, prompt, expected, case_options in (
                ("city", city_prompt, "Paris", options if packed else stop),
                ("sibling", sibling_prompt, "OK", {}),
            )]
            if packed:
                fixture_settings = {"request_source": source, "request_pack": {"version": 1, "cases": cases}}
            else:
                path = tmp_path / "questions.json"
                path.write_text(json.dumps(cases), encoding="utf-8")
                fixture_settings = {source: str(path), "request_options": inclusion}
            settings = RunConfig(
                targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}],
                checks=["correctness"], concurrency=1, samples=5, stream=False, retention="none",
                **fixture_settings,
            )
            write_report(await run_suite(settings), tmp_path / name)
            traffic = endpoint.requests[start:]
            city = [payload for payload in traffic if payload["messages"][-1]["content"] == city_prompt]
            sibling = [payload for payload in traffic if payload["messages"][-1]["content"] == sibling_prompt]
            assert len(city) == len(sibling) == requests_per_question
            for payload in city:
                assert {key: payload[key] for key in options} == options
            return load_report(tmp_path / name), city, sibling

        baseline, old_city, old_sibling = await run("baseline", False)
        current, new_city, new_sibling = await run("current", True)

    after = {"include_stop_str_in_output": True}
    assert new_city == [payload | after for payload in old_city]
    assert new_sibling == [payload | ({} if packed else after) for payload in old_sibling]
    phases = {"pack_control", "pack_loaded"} if packed else {"correctness_c1"}
    for report, city_score in ((baseline, True), (current, False)):
        for fixture_id, score in (("city", city_score), ("sibling", True)):
            recorded_id = f"pack:{fixture_id}" if packed else fixture_id
            rows = {row.scenario: row.score for row in report.requests if row.fixture_id == recorded_id}
            assert rows == dict.fromkeys(phases, score)

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"] == {
        "correct_to_incorrect": requests_per_question, "incorrect_to_correct": 0,
        "unchanged_correct": 2 if packed else 4,
        "unchanged_incorrect": 0, "unscored": 0,
    }
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == 0

    fixture_ids = {f"pack:{key}" if packed else key for key in ("city", "sibling")}
    for name in ("baseline", "current"):
        persisted = json.loads((tmp_path / name / "report.json").read_text(encoding="utf-8"))
        rows = [row for row in persisted["requests"] if row["fixture_id"] in fixture_ids]
        assert len(rows) == 2 * requests_per_question
        serialized = json.dumps(rows)
        assert "[END]" not in serialized
        assert "include_stop_str_in_output" not in serialized


@pytest.mark.asyncio
@pytest.mark.realtime(reason="verifies a fixture override using the effective loopback payload")
async def test_custom_fixture_override_remains_pairable_when_global_constraint_changes(tmp_path, monkeypatch):
    prompt = "Copy exactly: A"
    choices = ["A", "INCORRECT"]
    fixture_file = tmp_path / "custom.json"
    fixture_file.write_text(json.dumps([{
        "fixture_id": "overridden", "messages": [{"role": "user", "content": prompt}],
        "scorer": "exact", "expected": "A", "options": {"guided_choice": choices},
    }]), encoding="utf-8")

    with FakeEndpoint(fault_contains=prompt) as endpoint:
        async def run(name, global_choice):
            start = len(endpoint.requests)
            settings = RunConfig(targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}],
                checks=["correctness"], concurrency=1, samples=4, stream=False, retention="none",
                custom_fixtures=str(fixture_file), request_options={"guided_choice": [global_choice]})
            write_report(await run_suite(settings), tmp_path / name)
            traffic = endpoint.requests[start:]
            overridden, = [payload for payload in traffic if payload["messages"][-1]["content"] == prompt]
            builtin, = [payload for payload in traffic if "17 cards" in payload["messages"][-1]["content"]]
            assert builtin["guided_choice"] == [global_choice]
            return load_report(tmp_path / name), overridden

        baseline, before = await run("baseline", "OLD")
        endpoint.mode = "wrong"
        current, after = await run("current", "NEW")

    assert before == after and before["guided_choice"] == choices
    old, = [r for r in baseline.requests if r.fixture_id == "overridden"]
    new, = [r for r in current.requests if r.fixture_id == "overridden"]
    assert old.score is True and new.score is False

    target, = compare_baseline(current, baseline).baseline["targets"]
    pair, = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert pair["fixture_id"] == "overridden"
    assert (pair["baseline_id"], pair["current_id"]) == (old.id, new.id)

    assert target["answer_changes"]["unmatched"]["reasons"]["task_compatibility_unknown"] == {
        "baseline": 3, "current": 3,
    }
    for field in ("response_constraints_sha256", "question_version"):
        for record in (old, new):
            with monkeypatch.context() as saved:
                saved.setattr(record, field, None)
                mixed_target, = compare_baseline(current, baseline).baseline["targets"]
                changes = mixed_target["answer_changes"]
                assert changes["counts"]["correct_to_incorrect"] == 0
                assert changes["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 1}


@pytest.mark.asyncio
@pytest.mark.realtime(reason="checks tool fixture overrides on actual streamed and non-streamed requests")
@pytest.mark.parametrize("fixture_changes", [True, False], ids=["fixture-parallel-calls", "global-choice-override"])
async def test_tool_matching_uses_effective_options(tmp_path, fixture_changes):
    with FakeEndpoint(mode="tool_content") as endpoint:
        async def run(name, current):
            start = len(endpoint.requests)
            override = ({"options": {"parallel_tool_calls": current}} if fixture_changes
                        else {"choice": {"mode": "auto"}})
            global_options = {} if fixture_changes else {"tool_choice": "required" if current else "none"}
            config = RunConfig(targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}],
                checks=["tools"], tool_checks={"fixtures": [text_tool_fixture() | override]},
                retention="none", request_options=global_options)
            write_report(await run_suite(config), tmp_path / name)
            payloads = {p["stream"]: p for p in endpoint.requests[start:] if p.get("tools")}
            return load_report(tmp_path / name), payloads

        baseline, before = await run("baseline", False)
        endpoint.mode = "tool_content_missing"
        current, after = await run("current", True)

    assert before.keys() == after.keys() == {False, True}
    if fixture_changes:
        assert all(payload["parallel_tool_calls"] is False for payload in before.values())
        assert after == {stream: payload | {"parallel_tool_calls": True} for stream, payload in before.items()}
    else:
        assert before == after
        assert all(payload["tool_choice"] == "auto" for payload in before.values())
        assert baseline.manifest["config"]["request_options"] != current.manifest["config"]["request_options"]

    saved_before, saved_after = ({r.stream: r for r in report.requests if "tools" in r.check_ids}
                                  for report in (baseline, current))
    assert saved_before.keys() == saved_after.keys() == {False, True}
    for stream, old in saved_before.items():
        new = saved_after[stream]
        assert old.score is True and new.score is False
        for record, sent in ((old, before[stream]), (new, after[stream])):
            assert record.tool_request_options == {key: sent[key] for key in
                ("tools", "tool_choice", "parallel_tool_calls") if key in sent}

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == (0 if fixture_changes else 2)
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == (2 if fixture_changes else 0)
    if fixture_changes:
        assert changes["unmatched"]["reasons"]["task_compatibility_unknown"] == {"baseline": 2, "current": 2}
