"""Exercise measurement provenance at the client and request-engine boundaries."""
import asyncio

import httpx
import pytest
from pydantic import ValidationError

from giraffe import reason_codes as rc
from giraffe.client import LLMClient
from giraffe.measurement_reasons import record_engine_reasons
from giraffe.models import RequestRecord, RunConfig, RunReport, Target
from giraffe.performance import same_value_as
from giraffe.runner import _Run
from tests.test_client import spec
from tests.test_event_timing import TimedStream, sse, streamed
from tests.test_performance import report, summary
from tests.virtual_clock import run_virtual


@pytest.mark.parametrize("whitespace_after", [False, True])
def test_tool_only_and_mixed_content_are_distinct(monkeypatch, whitespace_after):
    tool = {"tool_calls": [{"index": 0, "id": "call", "type": "function",
                           "function": {"name": "test", "arguments": "{}"}}]}
    reply = [(.2, sse(tool)), (.3, sse(finish="tool_calls", usage={"completion_tokens": 10})),
             (.4, b"data: [DONE]\n\n")]
    events = [reply[0], (.25, sse({"content": " "})), *reply[1:]] if whitespace_after else [
        (.1, sse({"content": " "})), *reply]
    record = streamed(monkeypatch, events, scorer="tool")
    assert record.valid and record.first_output_ms == 200
    assert record.answer_reads == 0 and record.missing_reasons["generation_pace"] == "tool_only_reply"
    if not whitespace_after:
        assert record.missing_reasons["last_output_ms"] == "tool_only_reply"
    assert record.missing_reasons["read_gaps_ms"] == "tool_only_reply"
    rows = summary(report([record], config={"targets": [{"name": "fake"}]}))["metrics"]
    for key in ("answer_read_gap", "longest_stream_pause", "generation_pace"):
        assert "Tool-call replies had no answer text" in rows[key]["reason"]
    mixed = streamed(monkeypatch, [(.1, sse({"content": "answer"})), *reply], scorer="tool")
    assert mixed.valid and mixed.last_output_ms == 100
    assert "tool_only_reply" not in mixed.missing_reasons.values()
    assert mixed.missing_reasons["read_gaps_ms"] == "single_answer_read"
    rows = summary(report([mixed], config={"targets": [{"name": "fake"}]}))["metrics"]
    assert "buffer" not in rows["answer_read_gap"]["action"]


@pytest.mark.parametrize("intermediate", [{"completion_tokens": 2}, {}])
def test_intermediate_reasoning_usage_survives_missing_final_breakdown(monkeypatch, intermediate):
    def reply(count):
        usage = {**intermediate, "completion_tokens_details": {"reasoning_tokens": count}}
        return streamed(monkeypatch, [(.1, sse({"content": "A"}, usage=usage)),
            (.2, sse({"content": "B"})), (.3, sse(finish="stop", usage={"completion_tokens": 3})),
            (.4, b"data: [DONE]\n\n")])

    observed = reply(1)
    assert observed.valid and observed.reasoning_tokens is None
    if "completion_tokens" in intermediate:
        assert observed.output_tokens is None
        assert observed.missing_reasons["output_tokens"] == "reasoning_unseparated"
    else:
        # Partial usage is evidence of reasoning but does not qualify for
        # cumulative usage accounting. Preserve the existing measured total.
        assert observed.output_tokens == 3
    assert observed.missing_reasons["reasoning_tokens"] == "no_reasoning_tokens"
    assert observed.missing_reasons["first_reasoning_ms"] == "reasoning_untimed"
    assert observed.missing_reasons["reasoning_read_gaps_ms"] == "reasoning_untimed"
    config = {"targets": [{"name": "fake"}]}
    saved = RunReport.model_validate_json(report([observed], config=config).model_dump_json())
    for key in ("first_reasoning", "reasoning_read_gap", "reasoning_tokens", "reasoning_length"):
        row = summary(saved)["metrics"][key]
        assert row["cause"] == "data_missing" and "no reasoning content" not in row["reason"]

    plain = [reply(0), reply(0)]
    assert same_value_as(summary(report(plain, config=config))["metrics"], "client_ttft")
    mixed = summary(report([*plain, observed], config=config))["metrics"]
    for key in ("first_reasoning", "reasoning_read_gap", "reasoning_tokens", "reasoning_length"):
        assert mixed[key]["cause"] == "data_missing"
    assert same_value_as(mixed, "client_ttft") is None


@pytest.mark.parametrize("order", [
    ("plain", "reasoning"), ("reasoning", "plain"), ("plain", "plain", "reasoning"),
    ("plain", "plain", "unrecorded"), ("plain", "plain"),
    ("reasoning", "unrecorded"), ("unrecorded", "reasoning"),
])
def test_reasoning_applicability_uses_the_whole_window(monkeypatch, order):
    records = []
    for index, kind in enumerate(order):
        events = [(.1, sse({"reasoning_content": "thinking"}))] if kind == "reasoning" else []
        row = streamed(monkeypatch, [*events, (.2, sse({"content": "answer"})),
            (.3, sse(finish="stop", usage={"completion_tokens": 3})), (.4, b"data: [DONE]\n\n")])
        assert row.valid
        row.id = str(index)
        row.dispatch_ms = index * 500
        row.completed_ms = row.dispatch_ms + row.elapsed_ms
        if kind == "unrecorded":
            row.missing_reasons.clear()
        records.append(row)
    value = report(records, config={"targets": [{"name": "fake"}]})
    for result in (summary(value), summary(RunReport.model_validate_json(value.model_dump_json()))):
        for key in ("reasoning_tokens", "reasoning_length", "reasoning_read_gap", "first_reasoning"):
            metric = result["metrics"][key]
            if key == "first_reasoning" and "reasoning" in order:
                assert metric["value"] == 100
                continue
            if set(order) == {"plain"}:
                expected = ("not_applicable", "not_applicable")
            elif key == "reasoning_read_gap" and "unrecorded" not in order:
                expected = ("insufficient_evidence", "too_few_samples")
            else:
                expected = ("insufficient_evidence", "data_missing")
            assert (metric["state"], metric["cause"]) == expected
            if key in result["distributions"]:
                dist = result["distributions"][key]
                assert (dist["state"], dist["cause"]) == expected


def test_streaming_timing_and_usage_have_separate_reasons(monkeypatch):
    record = streamed(monkeypatch, [], stream=False, body={"choices": [
        {"message": {"content": "answer"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 4}})
    assert record.valid and record.first_output_ms == record.last_output_ms == 0
    assert record.missing_reasons["elapsed_ms"] == "zero_elapsed"
    assert "last_output_ms" not in record.missing_reasons
    assert "input_tokens" not in record.missing_reasons
    assert record.missing_reasons["first_token_ms"] == record.missing_reasons["answer_streaming_ms"] == "not_streamed"
    assert record.missing_reasons["output_tokens"] == "no_usage_counts"
    assert record.missing_reasons["cached_prompt_tokens"] == "no_cached_tokens"
    assert RequestRecord.model_validate_json(record.model_dump_json()).missing_reasons == record.missing_reasons
    for bad in ({"untrusted": "not_streamed"}, {"first_token_ms": "untrusted"}):
        with pytest.raises(ValidationError):
            RequestRecord.model_validate({**record.model_dump(), "missing_reasons": bad})


def test_partial_timeout_keeps_measured_times_and_cannot_claim_no_answer(monkeypatch):
    record = streamed(monkeypatch, [(.1, sse({"content": "partial"})), (.2, httpx.ReadTimeout("late"))])
    assert record.first_output_ms == 100
    assert record.missing_reasons == {"outcome": "timed_out"}


@pytest.mark.parametrize("kind,gap", [
    ("one", "single_reasoning_read"), ("two", None), ("capped", "read_timestamps_capped"),
    ("usage", "reasoning_untimed"),
])
def test_reasoning_timing_survives_partial_timeout(monkeypatch, kind, gap):
    if kind == "capped":
        monkeypatch.setattr("giraffe.client._MAX_CONTENT_READS", 1)
    events = [(.1, sse({"reasoning_content": "thinking"}))]
    if kind in {"two", "capped"}:
        events.append((.2, sse({"reasoning_content": "..."})))
    if kind == "usage":
        events = [(.1, sse(usage={"completion_tokens_details": {"reasoning_tokens": 1}})),
                  (.2, sse(usage={"completion_tokens": 2}))]
    record = streamed(monkeypatch, [*events, (.3, httpx.ReadTimeout("late"))])
    assert record.missing_reasons["outcome"] == "timed_out"
    assert record.missing_reasons.get("reasoning_read_gaps_ms") == gap
    if kind == "usage":
        assert record.reasoning_tokens is None and record.first_reasoning_ms is None
        assert record.missing_reasons["first_reasoning_ms"] == "reasoning_untimed"
    else:
        assert record.first_reasoning_ms == 100
        assert "first_reasoning_ms" not in record.missing_reasons
    plain = streamed(monkeypatch, [(.1, sse({"content": "answer"})), (.2, sse(finish="stop")),
                                  (.3, b"data: [DONE]\n\n")])
    rows = summary(report([plain, record], config={"targets": [{"name": "fake"}]}))["metrics"]
    for key in ("first_reasoning", "reasoning_read_gap"):
        assert rows[key]["state"] != "not_applicable"


@pytest.mark.parametrize("status,updates,error_code", [
    (503, {}, rc.HTTP_ERROR_STATUS),
    (400, {"workload": {"request_source": "request_pack"}}, rc.SERVER_REJECTED),
    (413, {"scenario": "context"}, rc.CONTEXT_LENGTH_REJECTED),
    (503, {}, rc.TRANSPORT_TIMEOUT),
])
def test_recorded_http_failure_requires_a_completed_error_response(monkeypatch, status, updates, error_code):
    async def scenario():
        timeout = error_code == rc.TRANSPORT_TIMEOUT
        response = (httpx.Response(status, stream=TimedStream([(.1, httpx.ReadTimeout("late"))], [0.0]))
                    if timeout else httpx.Response(status, text="maximum context length exceeded"))
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
            transport=httpx.MockTransport(lambda request: response), **kw))
        target = Target(name="service", url="http://service", model="test")
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            record = await client.execute(spec().model_copy(update=updates))
        assert record.http_status == status and record.error_code == error_code
        assert record.missing_reasons == {"outcome": "timed_out" if timeout else "http_error_status"}

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("status,expected", [(399, "request_failed"), (503, "http_error_status"),
                                             (600, "request_failed"), ("503", "request_failed")])
def test_engine_http_failure_requires_a_bounded_status(status, expected):
    from tests.test_performance import record

    failed = record().model_copy(update={"valid": False, "status": "failed", "http_status": status})
    record_engine_reasons(failed)
    assert failed.missing_reasons["outcome"] == expected


@pytest.mark.parametrize("reads,expected", [
    (("<think>a", "b</think>yes"), "read_timestamps_capped"),
    (("start", "<thi", "nk>a", "b</think>yes"), "read_timestamps_capped"),
    (("<think>a", "b", "</think>yes"), "read_timestamps_capped"),
    (("<think>a</th", "ink>yes"), "single_reasoning_read"),
    (("<think>a", "  </think>yes"), "single_reasoning_read"),
    (("answer", "only"), "no_reasoning"),
])
def test_inline_reasoning_gap_depends_on_what_the_cap_omitted(monkeypatch, reads, expected):
    from giraffe.reporting import _without_response

    monkeypatch.setattr("giraffe.client._MAX_CONTENT_READS", 1)
    events = [(i / 10, sse({"content": text})) for i, text in enumerate(reads, 1)]
    reply = streamed(monkeypatch, [*events, (.5, sse(finish="stop")), (.6, b"data: [DONE]\n\n")])
    assert reply.valid and reply.read_timestamps_truncated
    assert reply.missing_reasons["reasoning_read_gaps_ms"] == expected
    value = report([_without_response(reply)], config={"targets": [{"name": "fake"}]})
    saved = RunReport.model_validate_json(value.model_dump_json())
    assert saved.requests[0].missing_reasons["reasoning_read_gaps_ms"] == expected
    row = summary(saved)["metrics"]["reasoning_read_gap"]
    assert row["value"] is None
    assert ("timestamp cap" in row["reason"]) == (expected == "read_timestamps_capped")


@pytest.mark.parametrize("coalesced", [True, False])
def test_inline_reasoning_counts_network_reads_before_the_cap(monkeypatch, coalesced):
    monkeypatch.setattr("giraffe.client._MAX_CONTENT_READS", 2)
    first, second = sse({"content": "<think>a"}), sse({"content": "b</think>yes"})
    events = [(.1, first + second)] if coalesced else [(.1, first), (.2, second)]
    reply = streamed(monkeypatch, [*events, (.3, sse(finish="stop")), (.4, b"data: [DONE]\n\n")])
    assert reply.valid and not reply.read_timestamps_truncated
    if coalesced:
        assert reply.missing_reasons["reasoning_read_gaps_ms"] == "single_reasoning_read"
    else:
        assert reply.reasoning_read_gaps_ms == [100]
        assert "reasoning_read_gaps_ms" not in reply.missing_reasons


def test_answer_cap_preserves_a_single_separate_reasoning_read(monkeypatch):
    monkeypatch.setattr("giraffe.client._MAX_CONTENT_READS", 1)
    reply = streamed(monkeypatch, [(.1, sse({"reasoning_content": "thinking"})),
        (.2, sse({"content": "yes"})), (.3, sse({"content": "!"})),
        (.4, sse(finish="stop")), (.5, b"data: [DONE]\n\n")])
    assert reply.valid and reply.read_timestamps_truncated
    assert reply.missing_reasons["reasoning_read_gaps_ms"] == "single_reasoning_read"


def test_reasoning_read_cap_does_not_erase_answer_timings(monkeypatch):
    monkeypatch.setattr("giraffe.client._MAX_CONTENT_READS", 1)
    record = streamed(monkeypatch, [(.1, sse({"reasoning_content": "thinking"})),
        (.2, sse({"reasoning_content": "..."})), (.3, sse({"content": "answer"})),
        (.4, sse(finish="stop")), (.5, b"data: [DONE]\n\n")])
    assert record.valid and record.last_output_ms == 300
    assert "last_output_ms" not in record.missing_reasons
    assert record.missing_reasons["reasoning_read_gaps_ms"] == "read_timestamps_capped"
    assert record.missing_reasons["read_gaps_ms"] == "single_answer_read"
    rows = summary(report([record], config={"targets": [{"name": "fake"}]}))["metrics"]
    assert "buffer" not in rows["answer_read_gap"]["action"]


@pytest.mark.parametrize("limit,tokens,expected", [
    (1, 1, "short_answer"), (1, 2, "output_events_capped"), (2, 2, None),
])
def test_event_cap_cannot_prove_a_single_token_from_partial_logprobs(monkeypatch, limit, tokens, expected):
    monkeypatch.setattr("giraffe.client._MAX_OUTPUT_EVENTS", limit)
    record = streamed(monkeypatch, [(.1, sse({"content": "A"}, tokens=["A"])),
        (.2, sse({"content": "B"}, tokens=["B"])),
        (.3, sse(finish="stop", usage={"completion_tokens": tokens})), (.4, b"data: [DONE]\n\n")])
    assert record.valid and record.read_gaps_ms == [100]
    assert record.missing_reasons.get("token_timing") == expected
    assert record.missing_reasons.get("generation_pace") == expected
    assert (record.itl_ms is None) == (expected is not None)


@pytest.mark.parametrize("point,workload,reason", [
    ({"pattern": "concurrent"}, {}, "held_concurrency"),
    (None, {"ready_ms": 0, "user_id": "user"}, "not_scheduled"),
    (None, {"scheduled_ms": 0, "turn_id": 0}, None),
    ({"pattern": "constant"}, {"scheduled_ms": 0}, None),
])
def test_schedule_reason_is_chosen_by_the_engine(monkeypatch, point, workload, reason):
    async def scenario():
        target = Target(name="service", url="http://service", model="test")
        run = _Run(RunConfig(targets=[target], checks=["serving"]), None, None)

        class Client:
            async def execute(self, spec, **kwargs):
                raise TimeoutError

        record = await run.request(target, Client(), spec(load_point=point, workload=workload))
        assert record.missing_reasons["outcome"] == "timed_out"
        assert record.missing_reasons.get("scheduled_ms") == reason
        assert (record.client_wait_ms is None) == (reason is not None)
        for key in ("dispatch_lag_ms", "arrival_first_output_ms", "arrival_elapsed_ms"):
            assert record.missing_reasons.get(key) == ("not_scheduled" if "turn_id" in workload else None)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("failure,reason", [
    ("prepare", "prepared_failed"), ("transport", "client_failed"), ("timeout", "timed_out"),
    ("cancel", "cancelled"), ("stop", "cancelled_by_stop"),
])
def test_terminal_request_and_live_snapshot_agree(monkeypatch, failure, reason):
    async def scenario():
        target = Target(name="service", url="http://service", model="test")
        events = []
        run = _Run(RunConfig(targets=[target], checks=["serving"]), events.append, None)

        class Client:
            _supports_dispatch_guard = True

            async def execute(self, spec, **kwargs):
                if failure == "prepare":
                    raise ValueError("not ready")
                kwargs["_before_send"]()
                if failure == "stop":
                    run.stop.set()
                if failure in {"stop", "cancel"}:
                    raise asyncio.CancelledError
                if failure == "timeout":
                    raise TimeoutError
                raise httpx.ReadError("failed")

        record = await run.request(target, Client(), spec(), prepared_admission=True, admission_deadline=run.deadline)
        live = next(event["request"] for event in events if event["event"] == "request_completed")
        assert record.sent == (failure != "prepare")
        assert live["missing_reasons"] == record.missing_reasons == {"outcome": reason, "scheduled_ms": "not_scheduled"}

    run_virtual(monkeypatch, scenario())
