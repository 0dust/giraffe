"""Choice, exact, and built-in JSON scoring through the real HTTP path."""

import pytest

from giraffe.models import RunConfig, RunReport
from giraffe.planning import request_plan
from giraffe.reporting import write_report
from giraffe.runner import run_suite
from tests.fake_endpoint import FakeEndpoint
from tests.reasons import assert_reasons


@pytest.mark.realtime(reason="Exercises mixed checks and token-limit finish reasons over loopback HTTP")
@pytest.mark.parametrize(("reply", "choice_max_tokens", "finish", "score", "status"), [
    pytest.param("A, because B is wrong", 16, "stop", False, "fail", id="wrong-choice"),
    pytest.param("B\nIt is prime.", 1, "length", None, "inconclusive", id="truncated"),
    pytest.param("B\nIt is prime.", 16, "stop", True, "pass", id="correct-with-explanation"),
])
async def test_choice_and_exact_pack_with_builtin_json(tmp_path, monkeypatch, reply, choice_max_tokens,
                                                       finish, score, status):
    choice_prompt = "Which is prime? A. 4 B. 5 C. 6"
    choice_messages = [
        {"role": "system", "content": "Select one letter and explain briefly."},
        {"role": "user", "content": choice_prompt},
    ]
    exact_messages = [{"role": "user", "content": "What is six times seven?"}]

    def answer(prompt):
        return reply if choice_prompt in prompt else FakeEndpoint._answer(prompt)

    with FakeEndpoint() as endpoint:
        monkeypatch.setattr(endpoint, "_answer", answer)
        config = RunConfig(
            targets=[{"name": "local", "url": endpoint.url, "model": "test"}],
            checks=["correctness", "json"], default_concurrency=1, samples=1,
            stream=False, retention="all", limits={"min_correctness": 1},
            request_options={"temperature": 0.2, "top_p": 0.8},
            request_source="request_pack", request_pack={"version": 1, "cases": [
                {"fixture_id": "prime", "messages": choice_messages, "scorer": "choice", "expected": "b",
                 "max_tokens": choice_max_tokens, "options": {"temperature": 0.1}},
                {"fixture_id": "times-seven", "messages": exact_messages, "scorer": "exact", "expected": "42"},
            ]},
        )
        preview = request_plan(config)
        result = await run_suite(config)

    assert [(row["id"], row["requests_per_target"]) for row in preview["rows"] if row["requests_per_target"]] == [
        ("pack_control", 2), ("pack_loaded", 2), ("json", 1),
    ]
    assert preview["planned_total"] == len(endpoint.requests) == 5
    expected_choice = {"model": "test", "messages": choice_messages, "stream": False,
                       "max_tokens": choice_max_tokens, "n": 1, "temperature": 0.1, "top_p": 0.8}
    assert endpoint.requests[0] == endpoint.requests[2] == expected_choice
    assert endpoint.requests[1]["messages"] == endpoint.requests[3]["messages"] == exact_messages
    assert "Convert this box record to JSON." in endpoint.requests[4]["messages"][-1]["content"]

    saved = RunReport.model_validate_json(write_report(result, tmp_path).read_text())
    assert [(record.scenario, record.fixture_id) for record in saved.requests] == [
        ("pack_control", "pack:prime"), ("pack_control", "pack:times-seven"),
        ("pack_loaded", "pack:prime"), ("pack_loaded", "pack:times-seven"),
        ("json_c1", "json.record.v2"),
    ]
    serial_choice, serial_exact, repeat_choice, repeat_exact, json_record = saved.requests
    for record in (serial_choice, repeat_choice):
        assert record.valid and record.finish_reason == finish
        assert (record.evaluation.scorer, record.evaluation.expected, record.score) == ("choice", "B", score)
        assert record.output.strip() == ("B" if finish == "length" else reply)
        if score is False:
            assert 'received: "A"' in record.score_message
    for record, scorer in ((serial_exact, "exact"), (repeat_exact, "exact"), (json_record, "json")):
        assert record.evaluation.scorer == scorer and record.score is True

    checks = {check.id: check for check in saved.checks}
    correctness, json_check = checks["correctness"], checks["json"]
    assert correctness.evidence_ids == [record.id for record in saved.requests[:4]]
    assert json_check.evidence_ids == [json_record.id]
    assert json_check.status == "pass" and not json_check.reasons
    assert correctness.status == status
    prime = next(case for case in correctness.metrics["request_pack"]["cases"] if case["case_id"] == "prime")
    assert prime["quiet"]["status"] == prime["loaded"]["status"] == status
    if status == "fail":
        assert_reasons(correctness, "correctness_below_limit", sentence="request-pack answers failed",
                       phase="pack_serial")
    elif status == "inconclusive":
        assert_reasons(correctness, "missing_judgments", sentence="no complete, locally scored answer",
                       attempted=4, completed=4, scored=2)
    else:
        assert not correctness.reasons
