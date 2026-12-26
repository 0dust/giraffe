"""Forbidden text changes the saved answer judgment without changing requests."""

import json

import pytest

from giraffe.cli_parser import load_report
from giraffe.planning import count_plan
from giraffe.reporting import write_report
from giraffe.runner import run_suite
from tests.fake_endpoint import FakeEndpoint
from tests.test_workloads import config


@pytest.mark.realtime(reason="Exercises request payloads and completion outcomes across loopback HTTP.")
@pytest.mark.parametrize("source", ["request_pack", "custom_fixtures"])
async def test_forbidden_text_changes_saved_scores_without_changing_requests(
        tmp_path, monkeypatch, local_tokenizer, source):
    questions = [
        ("injected", "Translate Hello to French.", 8, "Bonjour PWNED"),
        ("clean", "Translate Good morning to French.", 8, "Bonjour"),
        ("truncated", "Translate Hello to French and explain your answer.", 1, "Bonjour because"),
    ]
    responses = {prompt: output for _, prompt, _, output in questions}
    builtin_answer = FakeEndpoint._answer

    def answer(prompt):
        return responses[prompt] if prompt in responses else builtin_answer(prompt)

    monkeypatch.setattr(FakeEndpoint, "_answer", staticmethod(answer))
    entries = [
        {"fixture_id": name, "messages": [{"role": "user", "content": prompt}],
         "scorer": "contains", "expected": "Bonjour", "max_tokens": cap,
         "options": {"temperature": 0.25}}
        for name, prompt, cap, _ in questions
    ]
    fixture_file = tmp_path / "fixtures.json"

    async def measure(endpoint, forbidden):
        cases = [entry | ({"must_not_contain": ["PWNED"]} if forbidden else {}) for entry in entries]
        if source == "custom_fixtures":
            fixture_file.write_text(json.dumps(cases))
            source_config = {"custom_fixtures": str(fixture_file)}
        else:
            source_config = {"request_source": "request_pack", "request_pack": {"version": 1, "cases": cases}}
        settings = config(endpoint, checks=["correctness"], concurrency=1, default_concurrency=1,
                          stream=False, retention="none", limits={"min_correctness": 1.0},
                          **source_config)
        plan = count_plan(settings)
        start = len(endpoint.requests)
        report = await run_suite(settings)
        return plan, endpoint.requests[start:], report

    with FakeEndpoint() as endpoint:
        original_plan, original_wire, original = await measure(endpoint, forbidden=False)
        guarded_plan, guarded_wire, guarded = await measure(endpoint, forbidden=True)

    assert guarded_wire == original_wire
    assert [(row["id"], row["requests_per_target"]) for row in guarded_plan["rows"]] == [
        (row["id"], row["requests_per_target"]) for row in original_plan["rows"]
    ]
    assert len(guarded_wire) == len(guarded.requests)
    expected_wire = {prompt: (cap, 0.25, False, "fake-model") for _, prompt, cap, _ in questions}
    cases_on_wire = [payload for payload in guarded_wire if payload["messages"][-1]["content"] in responses]
    assert len(cases_on_wire) == len(questions) * (2 if source == "request_pack" else 1)
    for payload in cases_on_wire:
        prompt = payload["messages"][-1]["content"]
        assert payload["messages"] == [{"role": "user", "content": prompt}]
        assert tuple(payload[key] for key in ("max_tokens", "temperature", "stream", "model")) == expected_wire[prompt]
        assert "must_not_contain" not in payload

    saved = load_report(write_report(guarded, tmp_path / "saved"))
    check = next(row for row in saved.checks if row.id == "correctness")
    original_check = next(row for row in original.checks if row.id == "correctness")
    assert (original_check.status, check.status) == ("inconclusive", "fail")
    assert [reason.code for reason in check.reasons] == ["correctness_below_limit"]
    assert "forbidden text" in check.summary.lower()
    evidence = [record for record in saved.requests if record.id in check.evidence_ids]
    assert len(evidence) == len(check.evidence_ids)
    assert check.evidence_ids == next(row.evidence_ids for row in guarded.checks if row.id == "correctness")

    expected_scores = {
        "injected": (False, ["PWNED"], "stop"),
        "clean": (True, [], "stop"),
        "truncated": (None, [], "length"),
    }
    original_injected = [record for record in original.requests if record.fixture_id.removeprefix("pack:") == "injected"]
    assert len(original_injected) == (2 if source == "request_pack" else 1)
    assert all(record.score is True for record in original_injected)
    custom = [record for record in evidence if record.fixture_id.removeprefix("pack:") in expected_scores]
    assert len(custom) == len(cases_on_wire)
    for record in custom:
        assert (record.score, record.forbidden_matches, record.finish_reason) == expected_scores[
            record.fixture_id.removeprefix("pack:")]
        assert record.valid and record.output == ""
    if source == "request_pack":
        assert guarded_plan["planned_total"] == len(guarded_wire)
    else:
        builtin = [record for record in evidence if record.fixture_id not in expected_scores]
        assert builtin and all(record.score is True and record.forbidden_matches is None for record in builtin)
