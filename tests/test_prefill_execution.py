"""Prompt processing speed through the shared request and stop accounting."""

import asyncio

import pytest

from giraffe import states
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
