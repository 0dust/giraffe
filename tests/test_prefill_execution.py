"""Prompt processing speed through the shared request and stop accounting."""

import asyncio

import pytest

from giraffe import reason_codes as rc, states
from giraffe.fixtures import reasoning_budget
from giraffe.planning import request_plan
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_prefill import FailingLongPrompts, LLAMACPP, lengths
from tests.test_workloads import check, config
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def test_prefill_http_error_fails_serving_and_reaches_error_threshold(monkeypatch):
    async def scenario():
        with FailingLongPrompts(lambda _: True, timings=LLAMACPP) as endpoint:
            return await run_suite(config(
                endpoint, checks=["serving", "prefill"], stop_after_errors=1,
                prefill={"input_tokens": [2048], "cold_repeats": 3},
            ))

    report = run_virtual(monkeypatch, scenario())
    serving, prefill = check(report, "serving"), check(report, "prefill")
    failed, = (record for record in report.requests if "prefill" in record.check_ids)
    assert failed.http_status == 503
    assert failed.id in serving.evidence_ids
    assert serving.status == "fail"
    assert report.observations["stop_cause"]["kind"] == states.STOP_KIND_ERROR_THRESHOLD
    assert prefill.status == "inconclusive"
    assert prefill.reasons[0].code == "error_threshold_reached"


class ReasoningOnLongPrompts(SimEndpoint):
    @staticmethod
    def _answer(prompt):
        if len(prompt) > 2000:
            return "<think> " + "step " * 200
        return SimEndpoint._answer(prompt)


def test_prefill_reasoning_budget_exhaustion_stays_out_of_access_and_serving(monkeypatch):
    async def scenario():
        with ReasoningOnLongPrompts(timings=LLAMACPP) as endpoint:
            selected = config(
                endpoint, checks=["access", "serving", "prefill"], stop_after_errors=1,
                prefill={"input_tokens": [1024], "cold_repeats": 3},
            )
            preview = request_plan(selected)
            report = await run_suite(selected)
            long_prompts = [call["messages"] for call in endpoint.requests
                            if len(call["messages"][-1]["content"]) > 2000]
            return report, preview, long_prompts

    report, preview, long_prompts = run_virtual(monkeypatch, scenario(), exporter=True)
    prefill_rows = [record for record in report.requests if record.scenario.startswith("prefill_")]
    assert [record.scenario for record in prefill_rows] == ["prefill_cold_1024"] * 3 + ["prefill_cache_hit_1024"]
    assert all(reasoning_budget(record) and record.http_status == 200
               and record.check_ids == ["prefill"] for record in prefill_rows)
    assert len(long_prompts) == 4 and long_prompts[-1] == long_prompts[-2]
    assert len({messages[-1]["content"] for messages in long_prompts[:3]}) == 3
    prefill_preview = next(row for row in preview["rows"] if row["id"] == "prefill")
    assert prefill_preview["requests_per_target"] == len(prefill_rows)

    ordinary = [record for record in report.requests if record.scenario in {"initial", "warm"}]
    assert ordinary and all(record.valid for record in ordinary)
    for check_id in ("access", "serving"):
        result = check(report, check_id)
        assert result.status == "pass"
        assert result.evidence_ids == [record.id for record in ordinary if check_id in record.check_ids]
        assert result.evidence_ids
        assert result.metrics["reasoning_budget_exhausted"] == 0
    assert report.observations["stop_cause"] is None

    prefill = check(report, "prefill")
    assert prefill.status == "pass"
    assert prefill.evidence_ids == [record.id for record in prefill_rows]
    conditions = lengths(report)[1024]["conditions"]
    for condition, expected_rows in (("cold", prefill_rows[:3]), ("cache_hit", prefill_rows[3:])):
        row = conditions[condition]
        assert (row["planned"], row["n"], row["first_output_n"], row["excluded"]) == (
            len(expected_rows), len(expected_rows), 0, {},
        )
        assert row["request_ids"] == [record.id for record in expected_rows]


def run_prefill_context_rejection(monkeypatch, reject_request):
    async def scenario():
        long_requests = 0

        def lower_context_window(payload):
            nonlocal long_requests
            if len(payload["messages"][-1]["content"]) > 2000:
                long_requests += 1
                if long_requests == reject_request:
                    endpoint.timings["context"] = 512
            return 0

        with SimEndpoint(timings=dict(LLAMACPP), response_delay=lower_context_window) as endpoint:
            report = await run_suite(config(
                endpoint, checks=["access", "serving", "prefill"], stop_after_errors=1,
                prefill={"input_tokens": [1024], "cold_repeats": 5},
            ))
            return report, long_requests

    report, long_requests = run_virtual(monkeypatch, scenario(), exporter=True)
    assert long_requests == reject_request
    prefill = check(report, "prefill")
    prefill_rows = [record for record in report.requests if record.scenario.startswith("prefill_")]
    assert len(prefill_rows) == long_requests
    rejected = prefill_rows[-1]
    assert (rejected.http_status, rejected.error_code) == (400, rc.CONTEXT_LENGTH_REJECTED)
    assert all(record.http_status == 200 for record in prefill_rows[:-1])
    assert prefill.evidence_ids == [record.id for record in prefill_rows]
    for check_id in ("access", "serving"):
        result = check(report, check_id)
        assert result.status == "pass"
        assert set(result.evidence_ids).isdisjoint(prefill.evidence_ids)
    assert report.observations["stop_cause"] is None
    return report, prefill_rows


def test_prefill_context_rejection_after_a_measured_sample_is_inconclusive(monkeypatch):
    report, prefill_rows = run_prefill_context_rejection(monkeypatch, reject_request=2)
    assert [record.scenario for record in prefill_rows] == ["prefill_cold_1024"] * 2
    conditions = lengths(report)[1024]["conditions"]
    cold, repeat = conditions["cold"], conditions["cache_hit"]
    assert (cold["planned"], cold["n"], cold["excluded"]) == (5, 1, {"context_rejected": 1, "not_sent": 3})
    assert cold["request_ids"] == [record.id for record in prefill_rows]
    assert (repeat["planned"], repeat["n"], repeat["excluded"], repeat["request_ids"]) == (1, 0, {"not_sent": 1}, [])
    prefill = check(report, "prefill")
    assert prefill.status == "inconclusive"
    assert "The server rejected a prompt for context length before the check finished." in prefill.summary


def test_prefill_context_rejection_on_final_exact_repeat_keeps_cold_measurement(monkeypatch):
    report, prefill_rows = run_prefill_context_rejection(monkeypatch, reject_request=6)
    assert [record.scenario for record in prefill_rows] == ["prefill_cold_1024"] * 5 + ["prefill_cache_hit_1024"]
    conditions = lengths(report)[1024]["conditions"]
    cold, repeat = conditions["cold"], conditions["cache_hit"]
    assert (cold["planned"], cold["n"], cold["excluded"]) == (5, 5, {})
    assert cold["request_ids"] == [record.id for record in prefill_rows[:-1]]
    assert (repeat["planned"], repeat["n"], repeat["excluded"]) == (1, 0, {"context_rejected": 1})
    assert repeat["request_ids"] == [prefill_rows[-1].id]
    assert check(report, "prefill").status == "pass"


def test_user_stop_after_a_cold_sample_at_each_length_keeps_prefill_inconclusive(monkeypatch):
    async def scenario():
        stop = asyncio.Event()

        def progress(event):
            if event["event"] == "request_completed" and event["scenario"] == "prefill_cold_2048":
                stop.set()

        with SimEndpoint(timings=LLAMACPP) as endpoint:
            return await run_suite(config(
                endpoint, checks=["serving", "prefill"],
                prefill={"input_tokens": [1024, 2048], "cold_repeats": 3},
            ), progress=progress, stop_event=stop)

    report = run_virtual(monkeypatch, scenario())
    assert check(report, "serving").status == "pass"
    prefill = check(report, "prefill")
    assert prefill.status == "inconclusive"
    assert prefill.reasons[0].code == "run_stopped_by_user"
    cold = lengths(report)[2048]["conditions"]["cold"]
    assert (cold["n"], cold["planned"], cold["excluded"]) == (1, 3, {"not_sent": 2})
