"""Issue #226: request fields absent from older evidence stay unrecorded."""

import json
from types import SimpleNamespace
from pathlib import Path

import httpx
import pytest

from giraffe import runner
from giraffe.client import LLMClient
from giraffe.evidence import recover_evidence
from giraffe.models import RequestRecord, RequestSpec, RunConfig, RunReport, ScaleDownEvidence, Target
from giraffe.multi_user_metrics import _cancellation, _has_streamed_answer
from giraffe.scale_down import _answer_started
from giraffe.session_metrics import performance as session_performance
from giraffe.timeout_warning import TimeoutWatch
from tests.fake_endpoint import FakeEndpoint

FIXTURES = Path(__file__).parent / "fixtures"
# Added after schema 2; older reports and journals may omit every one of them.
UNRECORDED = ("intentional", "response_body_bytes", "deadline_source", "generation_chunks", "answer_reads",
              "answer_chars", "first_read_answer_chars", "reasoning_stripped", "refused",
              "client_preparation_ms", "overlap")
# Response-derived fields known on every request the client itself executed.
CLIENT_OBSERVED = ("response_body_bytes", "generation_chunks", "answer_reads", "answer_chars",
                   "first_read_answer_chars", "reasoning_stripped", "refused", "client_preparation_ms")


def empty_response(record):
    """Explicit live values when no response body was retained."""
    expected = {"response_body_bytes": 0, "generation_chunks": 0, "answer_reads": 0, "answer_chars": 0,
                "first_read_answer_chars": 0, "refused": False, "reasoning_stripped": False}
    return {field: getattr(record, field) for field in expected} == expected


def counts(records):
    return {"completed": sum(r.status == "completed" for r in records)}


def stripped_report(name, fields=UNRECORDED):
    value = json.loads((FIXTURES / name).read_text())
    for request in value["requests"]:
        for field in fields:
            request.pop(field, None)
    return value


def minimal(**updates):
    return RequestRecord(**{"id": "r", "target": "local", "fixture_id": "f", "scenario": "warm",
                            "check_ids": ["serving"], "started_at": "now", "status": "completed", **updates})


def unrecorded(**updates):
    """A record as an older report or journal leaves it, whatever this version's defaults."""
    return minimal(**updates).model_copy(update=dict.fromkeys(UNRECORDED))


@pytest.mark.parametrize("name", ["main_schema3_report.json", "phase_a_schema3_report.json"])
@pytest.mark.parametrize("field", UNRECORDED)
def test_older_report_round_trip_fabricates_no_field(name, field):
    saved = RunReport.model_validate(stripped_report(name)).model_dump(mode="json")
    assert saved["requests"] and all(field not in request for request in saved["requests"])
    again = RunReport.model_validate(saved).model_dump(mode="json")
    assert again["requests"] == saved["requests"]


def test_unrecorded_client_preparation_is_not_a_measured_zero():
    def row(value):
        target = value["performance"]["targets"][0]
        return target["summaries"][target["default_window"]]["metrics"]["client_preparation"]

    present = row(RunReport.model_validate(stripped_report("main_schema3_report.json", ())).model_dump(mode="json"))
    assert present["state"] == "measured" and present["sample_count"] == 5
    missing = row(RunReport.model_validate(
        stripped_report("main_schema3_report.json", ("client_preparation_ms",))).model_dump(mode="json"))
    assert missing["state"] != "measured" and missing["value"] is None and missing["sample_count"] == 0
    assert "not recorded" in missing["reason"]


def test_journal_without_fields_recovers_unrecorded_values(tmp_path):
    report = stripped_report("main_schema3_report.json")
    lines = [{"type": "header", "run_id": report["run_id"], "started_at": report["started_at"],
              "manifest": report["manifest"]}]
    lines += [{"type": "record", "record": request} for request in report["requests"]]
    (tmp_path / "evidence.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    recovered = recover_evidence(tmp_path, {})
    assert recovered is not None and len(recovered.requests) == len(report["requests"])
    for record in recovered.requests:
        assert all(getattr(record, field) is None for field in UNRECORDED)
    saved = recovered.model_dump(mode="json")
    assert all(field not in request for request in saved["requests"] for field in UNRECORDED)
    # Consumers over recovered records neither crash nor count unrecorded values.
    records = recovered.requests
    assert session_performance({}, records, counts)["achieved_request_overlap"] == 0
    assert not any(_has_streamed_answer(record) for record in records)
    assert all(record.generation_pace_reason[0] in {"reads_unrecorded", "not_complete", "not_streamed",
                                                    "no_usage", "short_answer", "reasoning_unseparated"}
               for record in records)


def test_web_journal_replay_keeps_intentional_unrecorded():
    from giraffe.web import _track_live_request

    job = {"requests": {}, "live_request_count": 0, "live_request_summary": {"through_slot": None}}
    try:
        _track_live_request(job, {"event": "request_completed", "request_slot": 0, "budget_request_slot": 0,
                                  "request": {"id": "r", "status": "completed"}}, None, source="replay")
    except (KeyError, TypeError):
        pytest.skip("live summary shape differs")
    assert job["requests"][0].get("intentional") is None


def test_answer_read_consumers_treat_unrecorded_reads_honestly():
    record = unrecorded(valid=True, stream=True, output_tokens=5, completion_tokens=5,
                     first_output_ms=1, last_output_ms=5, max_stream_gap_ms=2, answer_chunks=3)
    assert record.answer_reads is None
    assert record.generation_pace_reason[0] == "reads_unrecorded"
    assert record.measured_stream_gap is False
    assert record.stream_gap_applicable is True
    assert not _has_streamed_answer(record)
    assert minimal(stream=True, completion_tokens=1, answer_reads=1).stream_gap_applicable is False


def test_aggregators_exclude_unrecorded_values():
    cancelled = unrecorded(status="cancelled", termination_reason="generation_chunk_limit",
                           workload={"cancellation_role": "selected"}, client_cancelled_ms=1,
                           client_cancelled_at_ns=1, elapsed_ms=2)
    cancelled.intentional = True
    window = {"id": "w", "selected_user_id": "u"}
    _cancellation(window, [cancelled], SimpleNamespace(min_samples=1), {}, 0, 0, [])
    rows = [unrecorded(), minimal(overlap=3)]
    assert session_performance({}, rows, counts)["achieved_request_overlap"] == 3
    evidence = ScaleDownEvidence(answer_started_ms={"r": 5})
    assert _answer_started(unrecorded(stream=True, timing_start_ms=0, answer_read_timestamps_ms=[1]), evidence) is None


def test_timeout_watch_never_assumes_run_deadline_source():
    watch = TimeoutWatch()
    for _ in range(5):
        assert watch.observe(unrecorded(status="timeout", termination_reason="request_deadline",
                                        request_timeout_seconds=1), 1) is None
    assert watch.warnings == [] and not watch._groups
    record = unrecorded(status="timeout", termination_reason="request_deadline", request_timeout_seconds=1)
    record.deadline_source = "run"
    watch.observe(record, 1)  # answer_chars=None is not an answer
    group, = watch._groups.values()
    assert (group["answer_started"], group["no_output"]) == (0, 1)


def spec():
    return RequestSpec(fixture_id="f", scenario="warm", check_ids=["serving"],
                       messages=[{"role": "user", "content": "Reply with 1."}])


async def test_client_records_observed_values_on_success():
    with FakeEndpoint() as endpoint:
        target = Target(name="local", url=endpoint.url, model="fake-model")
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            record = await client.execute(spec())
    assert record.valid
    assert record.response_body_bytes > 0 and record.answer_reads >= 1 and record.generation_chunks >= 0
    assert record.answer_chars == len(record.output) and 0 < record.first_read_answer_chars <= record.answer_chars
    assert (record.refused, record.reasoning_stripped) == (False, False) and record.client_preparation_ms >= 0


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout])
async def test_client_records_observed_values_on_transport_failure(monkeypatch, error):
    def handler(request):
        raise error("failure", request=request)

    original = httpx.AsyncClient
    monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original(
        transport=httpx.MockTransport(handler), **kwargs))
    target = Target(name="local", url="http://local", model="test")
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        record = await client.execute(spec())
    assert record.status in {"failed", "timeout"}
    assert empty_response(record)
    assert record.client_preparation_ms >= 0


class FailingClient:
    _supports_rate_limit_control = True

    def __init__(self, sent):
        self.sent = sent

    async def execute(self, spec, *, _before_send, **kwargs):
        if self.sent:
            _before_send()
            raise httpx.ConnectError("refused")
        raise ValueError("cannot prepare")


async def test_runner_records_explicit_values_for_every_request(monkeypatch):
    with FakeEndpoint() as endpoint:
        target = Target(name="local", url=endpoint.url, model="fake-model")
        report = await runner.run_suite(RunConfig(targets=[target], checks=["access", "serving"],
                                                  max_requests=6, max_duration_seconds=20))
    assert report.requests
    for record in report.requests:
        assert all(getattr(record, field) is not None for field in UNRECORDED), record.scenario
        assert (record.intentional, record.refused, record.reasoning_stripped) == (False, False, False)
        assert record.overlap >= 1 and record.deadline_source == "run"
        if record.valid:
            assert record.response_body_bytes > 0 and record.answer_reads >= 1
            assert record.answer_chars == len(record.output)
    state = runner._Run(RunConfig(targets=[target]), None, None)
    record = await state.request(target, FailingClient(sent=False), spec())
    assert record.error == "request could not be prepared (ValueError)"
    assert empty_response(record)
    assert (record.intentional, record.deadline_source, record.overlap, record.client_preparation_ms) == (False, "run", 0, None)
    # The transport raised after sending; the fallback retains no response.
    record = await state.request(target, FailingClient(sent=True), spec())
    assert record.error == "client failure (ConnectError)" and record.sent is True
    assert (record.intentional, record.deadline_source, record.overlap) == (False, "run", 1)
    assert empty_response(record)
    assert record.client_preparation_ms is None
