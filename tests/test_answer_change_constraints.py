"""Baseline answer matching across effective request constraints."""

import json
import re

import pytest

from giraffe.cli_parser import load_report
from giraffe.models import RunConfig
from giraffe.reporting import compare_baseline, write_report
from giraffe.runner import run_suite
from tests.fake_endpoint import FakeEndpoint, _Scenario
from tests.test_workloads import text_tool_fixture


@pytest.mark.asyncio
@pytest.mark.realtime(reason="checks effective response constraints over loopback HTTP")
@pytest.mark.parametrize("source, constraints, comparable", [
    pytest.param("request_pack", None, False, id="pack-response-format"),
    pytest.param("custom_fixtures", None, False, id="custom-response-format"),
    pytest.param("request_pack", ({}, {"bad_words": ["Paris"]}), False, id="bad-words"),
    pytest.param("request_pack", ({}, {"stop_token_ids": [99]}), False, id="stop-token-ids"),
    pytest.param("request_pack", ({}, {"truncate_prompt_tokens": 4}), False, id="truncate-prompt-tokens"),
    pytest.param("request_pack", (
        {"truncate_prompt_tokens": 4, "truncation_side": "left"},
        {"truncate_prompt_tokens": 4, "truncation_side": "right"},
    ), False, id="active-truncation-side"),
    pytest.param("request_pack", (
        {"truncation_side": "left"}, {"truncation_side": "right"},
    ), True, id="inactive-truncation-side"),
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
                "options": options,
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
                checks=["correctness"], concurrency=1, samples=5, stream=False, retention="none",
                **fixture_settings)
            write_report(await run_suite(settings), tmp_path / name)
            report = load_report(tmp_path / name)
            traffic = [payload for payload in endpoint.requests[start:]
                       if payload["messages"][-1]["content"] in {city_question, control_question}]
            return report, traffic

        baseline, before = await run("baseline", baseline_options, "Paris")
        current, after = await run("current", current_options, "Oslo")

    packed = source == "request_pack"
    requests_per_question = 2 if packed else 1
    if not packed:
        assert baseline.manifest["fixture_pack"]["custom_sha256"] != current.manifest["fixture_pack"]["custom_sha256"]
    city_before, city_after = ([payload for payload in traffic if payload["messages"][-1]["content"] == city_question]
                               for traffic in (before, after))
    assert len(city_before) == len(city_after) == requests_per_question
    for payload in city_before:
        assert {key: payload[key] for key in baseline_options} == baseline_options
        assert (current_options.keys() - baseline_options.keys()).isdisjoint(payload)
    assert city_after == [payload | current_options for payload in city_before]
    controls_before, controls_after = ([payload for payload in traffic
                                       if payload["messages"][-1]["content"] == control_question]
                                      for traffic in (before, after))
    assert len(controls_before) == requests_per_question and controls_before == controls_after

    phases = {"pack_control", "pack_loaded"} if packed else {"correctness_c1"}
    for fixture_id in ("city", "control"):
        recorded_id = f"pack:{fixture_id}" if packed else fixture_id
        old, new = ({r.scenario: r for r in report.requests if r.fixture_id == recorded_id}
                    for report in (baseline, current))
        assert set(old) == set(new) == phases
        for phase in phases:
            old_evaluation, new_evaluation = old[phase].evaluation, new[phase].evaluation
            assert old_evaluation.messages == new_evaluation.messages
            assert old_evaluation.scorer == new_evaluation.scorer
            assert old_evaluation.schema_ == new_evaluation.schema_
            assert old_evaluation.expected == new_evaluation.expected
            assert old[phase].score is True and new[phase].score is (fixture_id == "control")
            assert not old[phase].output and not new[phase].output
            assert old[phase].request_hash and new[phase].request_hash
            assert (old[phase].request_hash == new[phase].request_hash) is (fixture_id == "control")

    comparison = compare_baseline(current, baseline)
    target, = comparison.baseline["targets"]
    changes = target["answer_changes"]
    expected_pairs = requests_per_question if comparable else 0
    expected_unmatched = requests_per_question - expected_pairs
    assert changes["counts"] == {"correct_to_incorrect": expected_pairs, "incorrect_to_correct": 0,
                                 "unchanged_correct": 2 if packed else 4, "unchanged_incorrect": 0, "unscored": 0}
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == expected_unmatched
    assert changes["unmatched"]["reasons"]["question_changed"] == {
        "baseline": expected_unmatched, "current": expected_unmatched,
    }


@pytest.mark.asyncio
@pytest.mark.realtime(reason="checks stop-string inclusion over loopback HTTP")
@pytest.mark.parametrize("source, stop, before, after, comparable", [
    pytest.param("request_pack", {"stop": "[END]"}, {"include_stop_str_in_output": False},
                 {"include_stop_str_in_output": True}, False, id="active-stop-string"),
    pytest.param("request_pack", {"stop_token_ids": [99]}, {"include_stop_str_in_output": False},
                 {"include_stop_str_in_output": True}, False, id="active-stop-token-id"),
    pytest.param("request_pack", {}, {"include_stop_str_in_output": False},
                 {"include_stop_str_in_output": True}, True, id="inactive-stop"),
    pytest.param("request_pack", {"stop": "[END]"}, {}, {"include_stop_str_in_output": False},
                 True, id="default-omitted"),
    pytest.param("custom_fixtures", {"stop": "[END]"}, {"include_stop_str_in_output": False},
                 {"include_stop_str_in_output": True}, False, id="custom-fixture-stop"),
])
async def test_saved_answer_matching_respects_stop_string_inclusion(
    tmp_path, monkeypatch, source, stop, before, after, comparable,
):
    city_prompt = "Which city is the capital of France?"
    sibling_prompt = "Return OK."

    class StopEndpoint(FakeEndpoint):
        def _answer(self, prompt):
            if prompt == city_prompt:
                return "Paris[END]" if stop else "Paris"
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
        async def run(name, inclusion):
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
                if "include_stop_str_in_output" not in inclusion:
                    assert "include_stop_str_in_output" not in payload
            return load_report(tmp_path / name), city, sibling

        baseline, old_city, old_sibling = await run("baseline", before)
        current, new_city, new_sibling = await run("current", after)

    assert new_city == [payload | after for payload in old_city]
    assert new_sibling == [payload | ({} if packed else after) for payload in old_sibling]
    phases = {"pack_control", "pack_loaded"} if packed else {"correctness_c1"}
    for report, city_score in ((baseline, True), (current, comparable)):
        for fixture_id, score in (("city", city_score), ("sibling", True)):
            recorded_id = f"pack:{fixture_id}" if packed else fixture_id
            rows = {row.scenario: row.score for row in report.requests if row.fixture_id == recorded_id}
            assert rows == dict.fromkeys(phases, score)

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"] == {
        "correct_to_incorrect": 0, "incorrect_to_correct": 0,
        "unchanged_correct": (2 if packed else 4) + (requests_per_question if comparable else 0),
        "unchanged_incorrect": 0, "unscored": 0,
    }
    unmatched = 0 if comparable else requests_per_question
    assert changes["unmatched"]["reasons"]["question_changed"] == {"baseline": unmatched, "current": unmatched}

    if packed and not comparable:
        for report in (baseline, current):
            for row in report.requests:
                if row.fixture_id == "pack:city":
                    row.response_constraints_sha256 = "0" * 64
        restored_target, = compare_baseline(current, baseline).baseline["targets"]
        assert restored_target["answer_changes"] == changes

    if not packed:
        fingerprints = []
        for name in ("baseline", "current"):
            persisted = json.loads((tmp_path / name / "report.json").read_text(encoding="utf-8"))
            hashes = {}
            for row in persisted["requests"]:
                if row["fixture_id"] in {"city", "sibling"}:
                    digest = row["response_constraints_sha256"]
                    assert re.fullmatch(r"[0-9a-f]{64}", digest)
                    serialized = json.dumps(row)
                    assert "[END]" not in serialized
                    assert "include_stop_str_in_output" not in serialized
                    hashes[row["fixture_id"]] = digest
            fingerprints.append(hashes)
        before_hashes, after_hashes = fingerprints
        assert before_hashes["city"] != after_hashes["city"]
        assert before_hashes["sibling"] == after_hashes["sibling"]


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
    assert old.request_hash and old.request_hash == new.request_hash
    assert old.score is True and new.score is False

    target, = compare_baseline(current, baseline).baseline["targets"]
    pair, = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert pair["fixture_id"] == "overridden"
    assert (pair["baseline"]["request_id"], pair["current"]["request_id"]) == (old.id, new.id)

    assert old.response_constraints_sha256 and old.response_constraints_sha256 == new.response_constraints_sha256
    for record in (old, new):
        with monkeypatch.context() as saved:
            saved.setattr(record, "response_constraints_sha256", None)
            mixed_target, = compare_baseline(current, baseline).baseline["targets"]
            assert mixed_target["answer_changes"] == target["answer_changes"]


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
        assert old.request_hash and new.request_hash
        assert (old.request_hash != new.request_hash) is fixture_changes
        for record, sent in ((old, before[stream]), (new, after[stream])):
            assert record.tool_request_options == {key: sent[key] for key in
                ("tools", "tool_choice", "parallel_tool_calls") if key in sent}

    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    assert changes["counts"]["correct_to_incorrect"] == (0 if fixture_changes else 2)
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == (2 if fixture_changes else 0)
