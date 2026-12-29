"""Prompt processing speed through the shared request and stop accounting."""

import asyncio
import json
import time

import pytest

from giraffe import local_tokenizer, prefill as prompt_workload
from giraffe import reason_codes as rc, states
from giraffe.fixtures import reasoning_budget
from giraffe.planning import request_plan
from giraffe.reporting import compare_baseline
from giraffe.run_wire import api_report
from giraffe.runner import run_suite
from giraffe.summary_model import build_run_summary
from tests.sim_endpoint import SimEndpoint
from tests.test_gpu_reliability import NAMES as GPU_METRIC_NAMES
from tests.test_prefill import FailingLongPrompts, LLAMACPP, OLLAMA, lengths, plan, runs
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
    assert prefill.advice == "Inspect the failed requests, fix the error cause, then rerun the unfinished checks."
    # The per-length text replaces the whole line in the check list and the web report, so the step stays out.
    line = next(row for row in build_run_summary(report).checks if row.id == "prefill")
    shown = next(row for row in api_report(report)["checks"] if row["id"] == "prefill")
    assert "Inspect the failed requests" not in line.finding + shown["summary"] and "advice" not in shown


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
               and record.check_ids == ["prefill"] and record.first_output_ms is None for record in prefill_rows)
    assert len(long_prompts) == 4 and long_prompts[-1] == long_prompts[-2]
    assert len({messages[-1]["content"] for messages in long_prompts[:3]}) == 3
    assert len({record.request_hash for record in prefill_rows[:3]}) == 3
    assert prefill_rows[-1].request_hash == prefill_rows[-2].request_hash
    assert len({record.workload["prefill_shape_hash"] for record in prefill_rows}) == 1
    assert [record.workload["planned_cache"] for record in prefill_rows] == ["unique"] * 3 + ["repeat"]
    assert [record.workload["order"] for record in prefill_rows] == list(range(4))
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


@pytest.mark.parametrize("reasoning_only", [False, True])
def test_prefill_bounds_prompt_duration_by_first_reasoning(monkeypatch, reasoning_only):
    text = "<think> test " + ("step " * 10 if reasoning_only else "</think> OK")
    monkeypatch.setattr(SimEndpoint, "_answer", staticmethod(lambda _: text))

    async def scenario():
        metadata = {
            "system_fingerprint": "b13269-467be7e23",
            "timings": {"prompt_n": 900, "cache_n": 0, "prompt_ms": 100},
            "usage": {"prompt_tokens": 900, "completion_tokens": 8 if reasoning_only else 4},
        }
        with SimEndpoint(first_token_delay=.105, chunk_delay=.150, completion_metadata=metadata) as endpoint:
            selected = config(endpoint, checks=["prefill"], stream=True,
                              prefill={"input_tokens": [1024], "cold_repeats": 2})
            baseline = await run_suite(selected)
            endpoint.first_token_delay = .005
            metadata["timings"]["prompt_ms"] = 300
            return baseline, await run_suite(selected)

    baseline, current = run_virtual(monkeypatch, scenario())
    assert lengths(baseline)[1024]["conditions"]["cold"]["median_tokens_per_second"] == pytest.approx(9000)
    for record in current.requests:
        if record.scenario != "prefill_cold_1024":
            continue
        assert record.first_reasoning_ms == pytest.approx(155.5)
        assert record.elapsed_ms > 300
        if reasoning_only:
            assert reasoning_budget(record)
            assert record.first_output_ms is None
        else:
            assert record.first_output_ms == pytest.approx(455.5)
    cold = lengths(current)[1024]["conditions"]["cold"]
    assert cold["n"] == 0
    assert cold["first_output_n"] == (0 if reasoning_only else 2)
    assert cold["excluded"] == {"inconsistent_timing": 2}
    restored = [type(report).model_validate_json(report.model_dump_json()) for report in (current, baseline)]
    comparison = compare_baseline(*restored)
    [row] = comparison.baseline["targets"][0]["prefill_rates"]
    assert row["matched"] == 0
    assert row["tokens_per_second"] is None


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
                prefill={"input_tokens": [1024, 2048], "cold_repeats": 5},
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
    assert lengths(report)[2048]["conditions"]["cold"]["excluded"] == {"not_sent": 5}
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
    assert check(report, "prefill").status == "inconclusive"


def test_prompt_shortened_by_ollama_reports_no_measurement_for_that_length(monkeypatch):
    report, = runs(monkeypatch, plan(timings={**OLLAMA, "context": 2048}, settings={"input_tokens": [1024, 4096]}, stream=True))
    shortened = [record for record in report.requests if record.workload.get("prefill_length") == 4096]
    assert [(record.http_status, record.input_tokens) for record in shortened] == [(200, 1026)] * 4
    # The first shortened prompt reuses almost nothing, so its cache counts alone look cold.
    assert shortened[0].cached_prompt_tokens == 4
    measured, unmeasured = (lengths(report)[length]["conditions"] for length in (1024, 4096))
    assert (measured["cold"]["n"], measured["cache_hit"]["n"]) == (3, 1)
    for condition, planned in (("cold", 3), ("cache_hit", 1)):
        row = unmeasured[condition]
        assert (row["n"], row["first_output_n"], row["excluded"]) == (0, 0, {"context_truncated": planned})
        assert row["reason"] == f"input shortened to fit the context window in {planned} of {planned}"
    assert check(report, "prefill").status == "inconclusive"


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


def test_repeat_cancelled_after_send_is_reported_as_cancelled(monkeypatch):
    async def scenario():
        stop = asyncio.Event()
        previous = None

        def stop_during_repeat(payload):
            nonlocal previous
            prompt = payload["messages"][-1]["content"]
            if prompt.startswith("Notes ") and prompt == previous:
                stop.set()
                return 2
            previous = prompt
            return 0

        with SimEndpoint(timings=LLAMACPP, response_delay=stop_during_repeat) as endpoint:
            return await run_suite(config(
                endpoint, checks=["prefill"],
                prefill={"input_tokens": [1024], "cold_repeats": 2},
            ), stop_event=stop)

    report = run_virtual(monkeypatch, scenario())
    repeat, = (record for record in report.requests if record.scenario == "prefill_cache_hit_1024")
    assert repeat.status == "cancelled" and repeat.sent is True
    result = check(report, "prefill")
    assert result.status == "inconclusive"
    condition = lengths(report)[1024]["conditions"]["cache_hit"]
    assert condition["request_ids"] == [repeat.id]
    assert condition["excluded"] == {"cancelled": 1}
    assert condition["reason"] == "cancelled after sending in 1 of 1"
    assert condition["label"] == "Exact repeat"


def test_prefill_timeouts_do_not_fail_serving(monkeypatch):
    async def scenario():
        with SimEndpoint(timings=LLAMACPP, response_delay=lambda p: 10 if len(p["messages"][-1]["content"]) > 2000 else 0) as endpoint:
            return await run_suite(config(endpoint, checks=["serving", "prefill"],
                                          prefill={"input_tokens": [1024], "cold_repeats": 5}, unresponsive_for_seconds=5))

    report = run_virtual(monkeypatch, scenario())
    assert check(report, "serving").status == "pass"
    assert report.observations["stop_cause"] is None
    timed_out = [r for r in report.requests if "prefill" in r.check_ids]
    assert len(timed_out) == 6 and all(r.status == "timeout" for r in timed_out)
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["n"] == 0 and cold["excluded"] == {"failed": 5}
    assert check(report, "prefill").status == "inconclusive"


def test_each_nonce_is_counted_before_admitting_the_length(monkeypatch):
    # It is the second unique prompt's count, not the nominal length or first prompt,
    # that crosses the known window. Both runs use the same prompt sizing.
    start = local_tokenizer._start_worker

    async def start_worker(*args, **kwargs):
        worker = await start(*args, **kwargs)
        write = worker.write

        def count(line):
            write(line)
            content = json.loads(line)["messages"][-1]["content"]
            if content.startswith("Notes " + "2" * 32 + "\n"):
                worker.rows[-1]["input_tokens"] += 7

        worker.write = count
        return worker

    nonces = iter(["1" * 32, "2" * 32] * 2)
    monkeypatch.setattr(local_tokenizer, "_start_worker", start_worker)
    monkeypatch.setattr(prompt_workload, "_nonce", lambda: next(nonces))
    settings = {"input_tokens": [1024], "cold_repeats": 2}
    admitted, skipped = runs(
        monkeypatch,
        plan(settings=settings, target={"deployment": {"serving": {"context_limit": 1039}}}),
        plan(settings=settings, target={"deployment": {"serving": {"context_limit": 1038}}}),
    )
    samples = [r for r in admitted.requests if "prefill" in r.check_ids]
    assert [r.workload["local_input_tokens"] for r in samples] == [1024, 1031, 1031]
    assert check(admitted, "prefill").status == "pass"
    assert [r for r in skipped.requests if "prefill" in r.check_ids] == []
    entry = lengths(skipped)[1024]
    assert (entry["local_input_tokens"], entry["window"]) == (1024, 1038)
    assert entry["window_source"] == "deployment.fields.serving.context_limit.configured (user-supplied)"
    assert entry["conditions"]["cold"]["excluded"] == {"window_exceeded": 2}
    assert entry["conditions"]["cache_hit"]["excluded"] == {"window_exceeded": 1}
    assert "1,031 input tokens" in entry["conditions"]["cold"]["reason"]
    assert check(skipped, "prefill").status == "inconclusive"


@pytest.mark.parametrize("has_timings", [True, False])
def test_prefill_leaves_the_last_gpu_sample_available_with_no_extra_polls(monkeypatch, has_timings):
    async def scenario():
        timings = {**LLAMACPP, "metrics": False} if has_timings else None
        with SimEndpoint(timings=timings) as endpoint:
            timestamp = time.time_ns() // 1_000_000
            endpoint.metrics_text = (
                "llamacpp:prompt_tokens_total 10\nllamacpp:prompt_seconds_total 0.001\n"
                + "".join(f'{family}{{gpu="0"}} {value} {timestamp}\n'
                          for family, value in zip(GPU_METRIC_NAMES, [100, 30, 45, 0, 0], strict=True))
            )
            selected = config(endpoint, checks=["gpu", "prefill"], metrics_max_samples=3,
                              gpu_min_observation_seconds=0,
                              prefill={"input_tokens": [1024, 2048], "cold_repeats": 2})
            selected.targets[0].metrics_profile = "llamacpp"
            report = await run_suite(selected)
            return report, endpoint.metrics_reads

    report, polls = run_virtual(monkeypatch, scenario(), exporter=True)
    target = report.observations["targets"]["local"]
    telemetry = target["serving_telemetry"]
    assert polls == len(telemetry["snapshots"]) == 3
    assert telemetry["snapshots"][0]["phase"] == "start"
    assert telemetry["snapshots"][-1]["phase"] == "end"
    assert target["gpu_observation_window"]["complete"]
    assert check(report, "gpu").status == "pass"
    assert check(report, "prefill").status == ("pass" if has_timings else "inconclusive")
    if not has_timings:
        cold = lengths(report)[1024]["conditions"]["cold"]
        assert cold["excluded"] == {"no_engine_timing": 2}
        assert cold["median_tokens_per_second"] is None


@pytest.mark.parametrize("duration", [{}, {"prompt_ms": 0}, {"prompt_ms": "invalid"}],
                         ids=["missing-duration", "zero-duration", "invalid-duration"])
@pytest.mark.parametrize(("counts", "usage", "answer_n", "verified"), [
    ({"cache_n": 900}, {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 0}}, 0, 0),
    ({"cache_n": 900}, {"prompt_tokens_details": {"cached_tokens": 0}}, 0, 0),
    ({"cache_n": 0}, {"prompt_tokens": 1000}, 2, 2),
    ({"prompt_n": 1100}, {"prompt_tokens": 1000}, 0, 0),
    ({"prompt_n": 1000}, {"prompt_tokens_details": {"cached_tokens": 0}}, 2, 2),
    ({}, {"prompt_tokens": 1000}, 2, 0),
])
def test_partial_cache_counts_preserve_first_answer_cache_without_duration(
    monkeypatch, counts, usage, answer_n, verified, duration,
):
    from giraffe.models import RunReport
    from giraffe.prefill import validated_condition_summary
    from giraffe.run_wire import public_request_record

    async def replay():
        with SimEndpoint(first_token_delay=.05, completion_metadata={
            "system_fingerprint": "b13269-467be7e23",
            "timings": {**counts, **duration},
            "usage": {**usage, "completion_tokens": 1},
        }) as endpoint:
            return await run_suite(config(endpoint, checks=["first_output", "prefill"], stream=True,
                                          prefill={"input_tokens": [1024], "cold_repeats": 2}))

    report = run_virtual(monkeypatch, replay())
    assert check(report, "first_output").status == "pass"
    restored = RunReport.model_validate_json(report.model_dump_json())
    for candidate in (report, restored):
        rows = [row for row in candidate.requests if row.scenario == "prefill_cold_1024"]
        assert len(rows) == 2 and all(row.first_output_ms == pytest.approx(50.5) for row in rows)
        assert all(row.prefill is None and "prefill_prompt_counts" not in public_request_record(row) for row in rows)
        ordinary = [row for row in candidate.requests if row.check_ids != ["prefill"]]
        assert ordinary and all(row.prefill is None and row.prefill_prompt_counts is None for row in ordinary)
        for row in rows:
            saved_counts = row.prefill_prompt_counts
            if counts:
                assert saved_counts.processed_tokens == counts.get("prompt_n")
                assert saved_counts.cached_tokens == counts.get("cache_n")
            else:
                assert saved_counts is None
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["n"] == 0 and cold["median_tokens_per_second"] is None
    assert (cold["first_output_n"], cold["first_output_verified_n"]) == (answer_n, verified)
    rows = [row for row in restored.requests if row.scenario == "prefill_cold_1024"]
    validated = validated_condition_summary(cold, rows, condition="cold", length=1024, planned=2)
    assert validated is not None and validated.rate_matches and validated.first_output_matches
    saved = validated.expected
    assert (saved["first_output_n"], saved["first_output_verified_n"]) == (answer_n, verified)
    assert saved["label"] == cold["label"]
