"""Known-answer verdicts include loaded outcomes and qualify actual overlap."""
from copy import deepcopy

import pytest
from pydantic import ValidationError

from giraffe import answer_evaluation, runner
from tests.test_runner import FakeClient, check, config, pack_config
from tests.reasons import assert_reasons


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    return FakeClient


@pytest.mark.parametrize("capacity", [True, False])
async def test_pack_loaded_wrong_answers_fail_correctness(client, monkeypatch, capacity):
    original = client.execute
    injected = []
    async def loaded_wrong(self, spec, **kwargs):
        record = await original(self, spec, **kwargs)
        if spec.load_point or spec.scenario == "pack_loaded":
            record.output = "wrong"
            injected.append(record.id)
        return record
    monkeypatch.setattr(client, "execute", loaded_wrong)
    # A client scheduling problem can invalidate overlap/timing attribution,
    # but it cannot make an observed wrong answer unknown.
    monkeypatch.setattr(answer_evaluation, "max_evidenced_overlap", lambda *args: 1)
    report = await runner.run_suite(pack_config(checks=["correctness", *(["load"] if capacity else [])]))
    result = check(report, "correctness")
    assert injected
    assert all(record.score is False for record in report.requests if record.id in injected)
    assert result.status == "fail"
    assert result.metrics["request_pack"]["control_status"] == "pass"
    pack = result.metrics["request_pack"]
    assert pack["loaded_status"] == "fail"
    repeat = "Load test traffic" if capacity else "Concurrent requests"
    assert pack["repeat_label"] == repeat
    assert repeat in result.summary
    if capacity:
        for case in pack["cases"]:
            if case["loaded"]["attempted"]:
                assert any("requests/second" in label for label in case["load_traffic"])


async def test_pack_case_failure_cannot_hide_in_aggregate_allowance(client, monkeypatch):
    original = client.execute
    async def wrong_case(self, spec, **kwargs):
        record = await original(self, spec, **kwargs)
        if spec.scenario == "pack_loaded" and spec.fixture_id == "pack:alpha":
            record.output = "wrong"
        return record
    monkeypatch.setattr(client, "execute", wrong_case)
    report = await runner.run_suite(pack_config(checks=["correctness"],
        test_options={"correctness": {"limits": {"min_correctness": .5}}}))
    result = check(report, "correctness")
    assert result.metrics["accuracy"] >= .5 and result.status == "fail"


@pytest.mark.parametrize("field,value", [("samples", 9), ("concurrency", 1)])
async def test_pack_correctness_overrides_are_explicitly_rejected(client, field, value):
    with pytest.raises(ValidationError, match="does not support request-setting overrides") as error:
        await runner.run_suite(pack_config(test_options={"correctness": {field: value}}))
    assert error.value.errors()[0]["ctx"]["fields"] == [f"test_options.correctness.{field}"]


async def test_pack_without_capacity_covers_all_cases_quietly_and_concurrently(client):
    report = await runner.run_suite(pack_config(checks=["correctness"], concurrency=4))
    quiet = [r for r in report.requests if r.scenario == "pack_control"]
    loaded = [r for r in report.requests if r.scenario == "pack_loaded"]
    assert len(quiet) == 2 and len(loaded) == 4
    assert all(r.overlap == 1 for r in quiet) and max(r.overlap for r in loaded) == 4
    assert {r.fixture_id for r in loaded} == {r.fixture_id for r in quiet}
    result = check(report, "correctness")
    assert result.status == "pass"
    assert "one request at a time" in result.summary
    assert "concurrent requests" in result.summary


@pytest.mark.parametrize("check_id", ["correctness", "json"])
async def test_builtin_scored_check_needs_actual_concurrent_exercise(client, check_id):
    report = await runner.run_suite(config(checks=[check_id],
        test_options={check_id: {"concurrency": 1}}))
    result = check(report, check_id)
    # Effective concurrency=1 was explicitly selected: report serial evidence honestly.
    assert result.status == "pass" and "under load" not in result.summary


@pytest.mark.parametrize("check_id", ["correctness", "json"])
@pytest.mark.parametrize("explicit", [False, True])
async def test_configured_concurrency_without_observed_overlap_is_inconclusive(client, monkeypatch, check_id, explicit):
    original = runner._Run.request
    async def serial_evidence(self, *args, **kwargs):
        record = await original(self, *args, **kwargs)
        if record:
            record.overlap = 1
            record.timing_start_ms = None
        return record
    monkeypatch.setattr(runner._Run, "request", serial_evidence)
    options = {"test_options": {check_id: {"concurrency": 2}}} if explicit else {}
    report = await runner.run_suite(config(checks=[check_id], **options))
    result = check(report, check_id)
    assert result.metrics["accuracy"] == 1
    assert result.metrics["scored"] == result.metrics["completed"] == result.metrics["attempted"]
    assert result.metrics["evidenced_overlap"] < 2
    if explicit:
        assert result.status == "inconclusive"
        assert "not shown to run concurrently" in result.summary
        assert_reasons(result, "missing_concurrent_answers", sentence="Known-answer checks were not shown to run concurrently",
                       configured_concurrency=2, evidenced_overlap=result.metrics["evidenced_overlap"])
    else:
        assert result.status == "pass"
        # The concurrency limitation is a separate caveat, never part of the pass sentence.
        assert "concurren" not in result.summary.lower()
        assert result.caveat["label"] == "Concurrency not tested"
        # No engine is declared, so no engine-specific setting is named.
        assert "OLLAMA_NUM_PARALLEL" not in result.caveat["next_step"]
        assert "reply timing could not show whether answers overlapped" in result.caveat["text"]
        assert result.metrics["concurrency_evidence"].startswith("not observed")


@pytest.mark.parametrize("check_id", ["correctness", "json"])
async def test_single_concurrency_summary_does_not_claim_load(client, check_id):
    report = await runner.run_suite(config(checks=[check_id], concurrency=1))
    assert "under load" not in check(report, check_id).summary
    assert "under observed concurrency" not in check(report, check_id).summary


@pytest.mark.parametrize("unscored", [False, True])
def test_end_only_parallel_responses_do_not_prove_serial_execution(unscored):
    from tests.test_timing import request

    settings = config(checks=["correctness"])
    settings.model_fields_set.discard("default_concurrency")
    state = runner._Run(settings, None, None)
    state.records = [request(str(i), start=i * .3).model_copy(update={
        "target": "service", "scenario": "correctness", "check_ids": ["correctness"],
        "first_output_ms": 306.9, "last_output_ms": 306.9, "stream_end_ms": 307,
        "elapsed_ms": 307, "completed_ms": i * .3 + 307,
        "score": None if unscored and i >= 2 else True,
        "output": "thinking" if unscored and i >= 2 else "4",
        "finish_reason": "length" if unscored and i >= 2 else "stop",
        "score_message": "truncated before a complete answer" if unscored and i >= 2 else None,
    }) for i in range(14 if unscored else 4)]
    result = next(c for c in runner._checks(state, settings.targets[0]) if c.id == "correctness")
    assert result.metrics["evidenced_overlap"] < 2
    assert "one at a time" not in result.summary and "one request at a time" not in result.summary
    if unscored:
        assert result.status == "inconclusive"
        assert result.metrics.get("reason_code") != "missing_concurrent_answers"
        assert "max_output_tokens" in result.summary and "OLLAMA_NUM_PARALLEL" not in result.summary
    else:
        assert result.status == "pass" and result.caveat["label"] == "Concurrency not tested"


@pytest.mark.parametrize("check_id", ["correctness", "json"])
async def test_serial_wrong_scores_do_not_claim_concurrent_failure(client, monkeypatch, check_id):
    original = runner._Run.request
    async def serial_wrong(self, *args, **kwargs):
        record = await original(self, *args, **kwargs)
        if record:
            record.overlap, record.score = 1, False
        return record
    monkeypatch.setattr(runner._Run, "request", serial_wrong)
    report = await runner.run_suite(config(checks=[check_id]))
    result = check(report, check_id)
    assert result.metrics["accuracy"] == 0
    assert result.status == "fail" and "answers correct (0%; required 100%)" in result.summary
    # Never a concurrency claim; overlapping answers only earn a conditional rerun suggestion.
    assert "concurrent correctness" not in result.summary.lower()
    assert ("--simultaneous-limit 1 --default-concurrency 1" in result.summary) == (result.metrics["concurrency_role"] == "untested")


@pytest.mark.parametrize(("level", "expected"), [(1, "One request at a time (repeat)"), (4, "Concurrent requests")])
def test_saved_pack_reports_refresh_generated_labels_without_mutating_evidence(level, expected):
    from giraffe.models import RunReport
    from tests.test_report_write_failures import tiny_report

    saved = tiny_report().model_dump(mode="json")
    row = saved["checks"][0]
    row.update(summary="Every request-pack case passed quiet and loaded scoring.",
               finding_summary="Operator-provided summary.",
               metrics={"request_pack": {"cases": [{"case_id": "tiny", "loaded": {"configured_concurrency": level}}]}})
    saved["manifest"]["config"]["checks"] = 42  # Opaque recorded config cannot supply a schedule.
    condition = {"id": "pack_loaded", "label": "Your questions under load"}
    saved["conditions"] = [{"target": "local", "name": condition["label"], "condition": condition}]
    saved["observations"]["targets"] = {"local": {"conditions": [{"condition": condition}]}}
    saved["warnings"] = ["Repeated, warmed workload: quiet controls and traffic repeat the same requests and may benefit caches.",
                         "Operator-provided warning."]
    original = deepcopy(saved)
    report = RunReport.model_validate(saved)
    check = report.checks[0]
    assert check.metrics["request_pack"]["repeat_label"] == expected
    assert expected.lower() in check.summary
    assert check.finding_summary == "Operator-provided summary."
    assert report.conditions[0]["name"] == expected
    assert report.observations["targets"]["local"]["conditions"][0]["condition"]["label"] == expected
    assert "quiet" not in report.warnings[0] and report.warnings[-1] == "Operator-provided warning."
    assert saved == original


def test_pack_traffic_only_labels_dispatched_requests_for_each_case():
    from giraffe.pack_results import describe_pack_passes
    from tests.test_report_write_failures import tiny_report

    base = tiny_report().requests[0]
    def record(case, point, **options):
        return base.model_copy(update={"fixture_id": f"pack:{case}", "load_point": point, **options})
    rate = {"pattern": "constant", "rate": 2.5, "bursts": {"size": 3}}
    probe = {"pattern": "interference", "phase": "probe", "level": 2, "interference_mode": "short_during_long"}
    pack = {"cases": [{"case_id": "a"}, {"case_id": "b"}]}
    describe_pack_passes(pack, [record("a", rate), record("a", rate), record("b", probe),
                                record("b", rate, not_dispatched=True), record("a", probe, sent=False)],
                         use_load=True, concurrency=4)
    assert pack["repeat_label"] == "Load test traffic"
    assert pack["cases"][0]["load_traffic"] == ["Constant + bursts · 2.5 requests/second"]
    assert pack["cases"][1]["load_traffic"] == ["Short request during an active long answer · concurrency 2"]


def test_pack_load_with_scored_answers_and_no_overlap_explains_missing_overlap(client, monkeypatch):
    from tests.virtual_clock import run_virtual

    monkeypatch.setattr(answer_evaluation, "max_evidenced_overlap", lambda *args: 1)
    report = run_virtual(monkeypatch, runner.run_suite(pack_config(checks=["correctness", "load"])))
    result = check(report, "correctness")
    assert result.status == "inconclusive"
    assert "lack evidence of overlapping responses" in result.summary
    assert_reasons(result, "missing_concurrent_answers", sentence="some scored cases lack evidence of overlapping responses.")
    assert "enable parallel serving" in result.summary
    assert "requests/second" in result.summary


def test_json_keeps_pack_scope_from_gating_its_own_concurrency(client, monkeypatch):
    from tests.virtual_clock import run_virtual

    request = runner._Run.request

    async def without_overlap(run, *args, **kwargs):
        record = await request(run, *args, **kwargs)
        if record is not None and "json" in record.check_ids:
            record.timing_start_ms = None
        return record

    monkeypatch.setattr(runner._Run, "request", without_overlap)
    report = run_virtual(monkeypatch, runner.run_suite(pack_config(
        checks=["correctness", "json"], structured_json=True, test_options={"json": {"concurrency": 2}},
    )))
    verdict = check(report, "json")
    assert verdict.status == "pass"
    assert "evidenced_overlap" not in verdict.metrics
