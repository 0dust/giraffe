"""Exercise measurement provenance at the client and request-engine boundaries."""
import asyncio

import httpx
import pytest
from pydantic import ValidationError

from giraffe.models import RequestRecord, RunConfig, Target
from giraffe.runner import _Run
from tests.test_client import spec
from tests.test_event_timing import sse, streamed
from tests.virtual_clock import run_virtual


def test_tool_only_and_mixed_content_are_distinct(monkeypatch):
    tool = {"tool_calls": [{"index": 0, "id": "call", "type": "function",
                           "function": {"name": "test", "arguments": "{}"}}]}
    reply = [(.2, sse(tool)), (.3, sse(finish="tool_calls", usage={"completion_tokens": 10})),
             (.4, b"data: [DONE]\n\n")]
    record = streamed(monkeypatch, [(.1, sse({"content": " "})), *reply], scorer="tool")
    assert record.valid and record.first_output_ms == 200
    assert record.answer_reads == 0 and record.missing_reasons["generation_pace"] == "tool_only_reply"
    assert record.missing_reasons["last_output_ms"] == "tool_only_reply"
    assert record.missing_reasons["read_gaps_ms"] == "tool_only_reply"
    mixed = streamed(monkeypatch, [(.1, sse({"content": "answer"})), *reply], scorer="tool")
    assert mixed.valid and mixed.last_output_ms == 100
    assert "tool_only_reply" not in mixed.missing_reasons.values()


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


def test_reasoning_read_cap_does_not_erase_answer_timings(monkeypatch):
    monkeypatch.setattr("giraffe.client._MAX_CONTENT_READS", 1)
    record = streamed(monkeypatch, [(.1, sse({"reasoning_content": "thinking"})),
        (.2, sse({"reasoning_content": "..."})), (.3, sse({"content": "answer"})),
        (.4, sse(finish="stop")), (.5, b"data: [DONE]\n\n")])
    assert record.valid and record.last_output_ms == 300
    assert "last_output_ms" not in record.missing_reasons
    assert record.missing_reasons["reasoning_read_gaps_ms"] == "read_timestamps_capped"
    assert record.missing_reasons["read_gaps_ms"] == "single_answer_read"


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
