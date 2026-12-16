"""Baseline answer matching across effective request constraints."""

import json

import pytest

from giraffe.cli_parser import load_report
from giraffe.models import RunConfig
from giraffe.reporting import compare_baseline, write_report
from giraffe.runner import run_suite
from tests.fake_endpoint import FakeEndpoint


@pytest.mark.asyncio
@pytest.mark.realtime(reason="checks effective response-format constraints over loopback HTTP")
@pytest.mark.parametrize("source", ["request_pack", "custom_fixtures"])
async def test_changed_response_format_does_not_pair_saved_answers(tmp_path, source):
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

    with CityEndpoint() as endpoint:
        async def run(name, alternative, reply):
            endpoint.city = reply
            start = len(endpoint.requests)
            cases = [{
                "fixture_id": "city", "messages": [{"role": "user", "content": city_question}],
                "scorer": "json", "expected": {"city": "Paris"},
                "schema": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"], "additionalProperties": False},
                "options": {"response_format": response_format(alternative)},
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

        baseline, before = await run("baseline", "Berlin", "Paris")
        current, after = await run("current", "Oslo", "Oslo")

    packed = source == "request_pack"
    requests_per_question = 2 if packed else 1
    if not packed:
        assert baseline.manifest["fixture_pack"]["custom_sha256"] != current.manifest["fixture_pack"]["custom_sha256"]
    city_before, city_after = ([payload for payload in traffic if payload["messages"][-1]["content"] == city_question]
                               for traffic in (before, after))
    assert len(city_before) == len(city_after) == requests_per_question
    assert all(payload["response_format"] == response_format("Berlin") for payload in city_before)
    assert city_after == [{**payload, "response_format": response_format("Oslo")} for payload in city_before]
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
    assert changes["counts"] == {"correct_to_incorrect": 0, "incorrect_to_correct": 0,
                                 "unchanged_correct": 2 if packed else 4, "unchanged_incorrect": 0, "unscored": 0}
    assert changes["unmatched"]["baseline"] == changes["unmatched"]["current"] == requests_per_question
    assert changes["unmatched"]["reasons"]["question_changed"] == {
        "baseline": requests_per_question, "current": requests_per_question,
    }


@pytest.mark.asyncio
@pytest.mark.realtime(reason="verifies a fixture override using the effective loopback payload")
async def test_custom_fixture_override_remains_pairable_when_global_constraint_changes(tmp_path):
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
