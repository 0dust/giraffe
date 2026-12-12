"""Prompt processing speed (#283): the engine's own prefill rate per prompt length."""

import json

import pytest
import yaml
from pydantic import ValidationError

from giraffe import reason_codes as rc, states
from giraffe.cli import load_report, main
from giraffe.conditions import condition_for
from giraffe.display_format import number
from giraffe.models import PrefillEvidence, RequestRecord, RunConfig
from giraffe.planning import request_plan
from giraffe.prefill import SERVER_MISSING, cache_state, classify, first_answer_text
from giraffe.reporting import compare_baseline, comparison_summary
from giraffe.runner import run_suite
from giraffe.summary_model import build_run_summary
from giraffe.summary_text import extra_section
from tests.fake_endpoint import FakeEndpoint
from tests.sim_endpoint import SimEndpoint
from tests.test_report_export import rendered_text
from tests.test_ux_results import run_render_checks
from tests.test_workloads import check, config
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")
LLAMACPP = {"preamble": 30, "metrics": True}


def runs(monkeypatch, *plans):
    """Run each (endpoint timings, prefill settings, target fields, run fields) against its own server."""
    async def scenario():
        reports = []
        for timings, settings, target, extra in plans:
            with SimEndpoint(timings=timings) as endpoint:
                values = config(endpoint, **{"checks": ["prefill"], **extra}, prefill=settings).model_dump(mode="json")
                values["targets"][0].update(target)
                reports.append(await run_suite(RunConfig.model_validate(values)))
        return reports
    return run_virtual(monkeypatch, scenario(), exporter=True)


def plan(timings=LLAMACPP, settings=None, target=None, **extra):
    return timings, {"input_tokens": [1024, 2048], "cold_repeats": 3, **(settings or {})}, target or {}, extra


def lengths(report):
    return {entry["requested_input_tokens"]: entry for entry in check(report, "prefill").metrics["prefill"]["lengths"]}


@pytest.mark.parametrize("stream", [True, False])
def test_llamacpp_timings_give_a_cold_and_cache_hit_rate_per_length(monkeypatch, stream):
    # A 30-token chat template ahead of the changed first line is still a cold prompt.
    report, = runs(monkeypatch, plan(stream=stream))
    result = check(report, "prefill")
    assert (result.status, result.required) == ("pass", False)
    assert result.summary == "1,024 tokens: measured · 2,048 tokens: measured"
    for length, entry in lengths(report).items():
        cold, hit = entry["conditions"]["cold"], entry["conditions"]["cache_hit"]
        assert entry["local_input_tokens"] == length
        assert (cold["state"], cold["n"], cold["planned"], cold["excluded"]) == ("measured", 3, 3, {})
        assert cold["median_tokens_per_second"] == pytest.approx(20000)
        assert cold["cached_tokens_median"] == 31 and cold["input_tokens_median"] == length + 30
        assert cold["processed_tokens_median"] == length - 1
        assert (hit["state"], hit["n"], hit["processed_tokens_median"]) == ("measured", 1, 1)
        assert entry["aggregate"]["state"] == "measured"
        assert entry["aggregate"]["tokens_per_second"] == pytest.approx(20000)
        assert entry["aggregate"]["token_delta"] == sum(
            r.prefill.processed_tokens for r in report.requests if r.scenario == f"prefill_cold_{length}")
    metrics = result.metrics["prefill"]
    assert metrics["definition"]["id"] == "prefill-v1" and metrics["builds"] == ["b9999-0123abc"]
    records = [r for r in report.requests if "prefill" in r.check_ids]
    assert len(records) == 8 and {r.workload["prefill_definition"] for r in records} == {"prefill-v1"}
    assert {r.requested_input_tokens for r in records} == {1024, 2048}
    assert all(r.prefill.build == "b9999-0123abc" and r.prefill.cached_tokens is not None for r in records)
    assert {r.model_dump(mode="json")["prefill"]["source"] for r in records} == {"llamacpp.timings"}
    repeat = next(r for r in records if r.scenario == "prefill_cache_hit_1024")
    assert repeat.workload["planned_cache"] == "repeat" and repeat.workload["prefill_condition"] == "cache_hit"
    assert condition_for("prefill_cold_8192")["label"] == "Cold · 8,192 tokens"
    assert condition_for("prefill_cache_hit_8192")["check"] == "prefill"


def test_missing_engine_timing_is_unavailable_and_never_fails(monkeypatch):
    report, = runs(monkeypatch, plan(timings=None))
    result = check(report, "prefill")
    assert result.status == "inconclusive"
    # The fake's /metrics is vLLM's: the reason names vLLM's missing per-request timing.
    assert result.summary == ("1,024 tokens: unavailable (vLLM reports no per-request prefill timing) · "
                              "2,048 tokens: unavailable (vLLM reports no per-request prefill timing)")
    assert report.overall != "fail" and not check(report, "prefill").required
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["median_tokens_per_second"] is None and cold["excluded"] == {"no_engine_timing": 3}
    # The fake's /metrics is vLLM's, without the request prefill histograms: a labelled Unavailable row.
    aggregate = lengths(report)[1024]["aggregate"]
    assert (aggregate["source"], aggregate["state"]) == ("vllm.metrics", "unavailable")
    assert aggregate["reason"] == SERVER_MISSING["vllm.metrics"]


def test_a_different_identified_engine_is_not_qualified(monkeypatch):
    target = {"metrics_profile": "sglang"}
    report, untimed = runs(monkeypatch, plan(timings={**LLAMACPP, "build": "fp_other"}, target=target),
                           plan(timings=None, target=target))
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["state"] == "unavailable" and cold["excluded"] == {"unqualified_engine": 3}
    assert "Response carried a timings field; engine identified as sglang." in cold["notes"]
    assert (cold["source"], cold["scope"]) == (None, None)
    metrics = check(report, "prefill").metrics["prefill"]
    assert metrics["engine"] == "sglang" and metrics["builds"] == [] and metrics["sources"] == {}
    # The timings field is saved as reported, without claiming it came from llama.cpp.
    saved = [r.model_dump(mode="json")["prefill"] for r in report.requests if "prefill" in r.check_ids]
    assert saved and all(evidence["source"] is None for evidence in saved)
    # No measured row: no llama.cpp source or build is shown.
    text = [line for _, line in terminal_lines(report)[1]]
    assert not any("llama.cpp timings" in line or "build" in line for line in text)
    assert lengths(untimed)[1024]["conditions"]["cold"]["excluded"] == {"no_engine_timing": 3}
    assert lengths(untimed)[1024]["conditions"]["cold"]["reason"] == "no engine timing in 3 of 3"


def test_other_checks_do_not_keep_engine_timings(monkeypatch):
    report, = runs(monkeypatch, plan(checks=["first_output", "prefill"]))
    others = [r for r in report.requests if "prefill" not in r.check_ids]
    assert others and all(r.prefill is None for r in others)
    assert all(r.prefill is not None for r in report.requests if "prefill" in r.check_ids)


def test_engine_count_far_from_the_requested_length_is_noted(monkeypatch):
    # The engine's tokenizer splits this prompt into more tokens than the local one counted.
    report, = runs(monkeypatch, plan(timings={**LLAMACPP, "chars_per_token": 2}, settings={"input_tokens": [1024]}))
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["state"] == "measured"
    assert "The engine counted a median of 2,078 input tokens for a 1,024-token request." in cold["notes"]


def test_context_rejection_stops_that_length_and_longer_ones(monkeypatch):
    report, = runs(monkeypatch, plan(timings={**LLAMACPP, "context": 1500}, settings={"input_tokens": [1024, 2048, 4096]}))
    entries = lengths(report)
    assert entries[1024]["conditions"]["cold"]["state"] == "measured"
    assert entries[2048]["conditions"]["cold"]["excluded"] == {"context_rejected": 1, "not_sent": 2}
    assert entries[4096]["conditions"]["cold"]["excluded"] == {"not_sent": 3}
    assert entries[4096]["conditions"]["cold"]["reason"] == "Not sent: a smaller prompt was rejected for context length."
    rejected = [r for r in report.requests if r.workload.get("prefill_exclusion") == "context_rejected"]
    assert len(rejected) == 1 and rejected[0].check_ids == ["prefill"]
    assert check(report, "prefill").status == "inconclusive"
    assert check(report, "serving").status == "skipped"


def test_prefill_timeouts_do_not_fail_serving(monkeypatch):
    # Only the long prefill prompts outlast the 3 s request timeout; Serving's short prompts answer at once.
    # Six consecutive silent timeouts also exceed the endpoint watchdog (5 failures, 5 s silence).
    async def scenario():
        with SimEndpoint(timings=LLAMACPP, response_delay=lambda p: 10 if len(p["messages"][-1]["content"]) > 2000 else 0) as endpoint:
            return await run_suite(config(endpoint, checks=["serving", "prefill"],
                                          prefill={"input_tokens": [1024], "cold_repeats": 5}, unresponsive_for_seconds=5))
    report = run_virtual(monkeypatch, scenario(), exporter=True)
    assert check(report, "serving").status == "pass" and not report.observations.get("stop_reason")
    timed_out = [r for r in report.requests if r.scenario.startswith("prefill_")]
    assert timed_out and all(r.check_ids == ["prefill"] and r.status == "timeout" for r in timed_out)
    assert lengths(report)[1024]["conditions"]["cold"]["excluded"] == {"failed": 5}


def test_known_context_window_skips_a_length_before_sending(monkeypatch):
    report, = runs(monkeypatch, plan(target={"deployment": {"serving": {"context_limit": 1500}}}))
    entry = lengths(report)[2048]
    assert entry["conditions"]["cold"]["excluded"] == {"window_exceeded": 3}
    assert entry["conditions"]["cold"]["reason"] == (
        "2,048 input tokens plus the 8-token output cap exceed the 1,500-token context window.")
    assert not [r for r in report.requests if r.workload.get("prefill_length") == 2048]


def record(planned="unique", *, processed=1000, cached=0, duration=50., reported=None, usage=None, **fields):
    """A llama.cpp response: raw timings with prompt_n new tokens and cache_n reused."""
    reported = processed / (duration / 1000) if reported is None else reported
    values = {"status": "completed", "valid": True, "http_status": 200, **fields}
    return RequestRecord(
        id="r", target="local", fixture_id="prefill.1024.v1", scenario="prefill_cold_1024", check_ids=["prefill"],
        started_at="2026-12-01T00:00:00Z", input_tokens=processed + cached if usage is None else usage,
        workload={"planned_cache": planned},
        prefill=PrefillEvidence(prompt_n=processed, cache_n=cached, prompt_ms=duration, prompt_per_second=reported),
        **values)


@pytest.mark.parametrize(("value", "expected"), [
    (record(cached=100, processed=900), ("cold", None)),
    (record(cached=101, processed=899), (None, "partial_reuse")),
    (record("repeat", cached=500, processed=500), ("cache_hit", None)),
    (record("repeat", cached=499, processed=501), (None, "partial_reuse")),
    (record(reported=20000 * 1.02), (None, "inconsistent_timing")),
    (record(reported=20000 * 1.009), ("cold", None)),
    (record(usage=1001), (None, "inconsistent_timing")),
    (record().model_copy(update={"input_tokens": None}), (None, "inconsistent_timing")),
    (record().model_copy(update={"prefill": PrefillEvidence(prompt_n=1000)}), (None, "inconsistent_timing")),
    (record().model_copy(update={"prefill": None}), (None, "no_engine_timing")),
    (record(status="failed", http_status=500), (None, "failed")),
    # Giraffe stopped or never sent these; the server reported nothing.
    (record(status="cancelled", http_status=None), (None, "not_sent")),
    (record(intentional=True), (None, "not_sent")),
    (record(not_dispatched=True, http_status=None), (None, "not_sent")),
    (record(status="failed", http_status=400, error_code=rc.CONTEXT_LENGTH_REJECTED), (None, "context_rejected")),
])
def test_prefill_v1_classification(value, expected):
    assert classify(value, "llamacpp")[:2] == expected
    interpreted = classify(value, "llamacpp")[3]
    # The interpreter fills the normalized fields from llama.cpp's raw timings only for a consistent response.
    assert (interpreted is not None) == (expected[0] is not None or expected[1] == "partial_reuse")
    if interpreted:
        raw = value.prefill
        assert interpreted == {"source": "llamacpp.timings", "processed_tokens": raw.prompt_n,
                               "cached_tokens": raw.cache_n, "duration_ms": raw.prompt_ms}
    if value.prefill is not None:
        value = value.model_copy(update={"prefill": value.prefill.model_copy(update={"build": "b1-17701e48d"})})
    assert classify(value, None)[:2] == expected


def test_every_exclusion_has_reason_text():
    from giraffe.prefill import EXCLUSION_TEXT

    assert list(EXCLUSION_TEXT) == list(states.PREFILL_EXCLUSIONS)


def test_classification_rejects_other_engines():
    assert classify(record(), "vllm")[:2] == (None, "unqualified_engine")


@pytest.mark.parametrize(("build", "expected"), [
    ("b1-17701e48d", ("cold", None)), (None, (None, "unqualified_engine")),
    # Ollama's own marker identifies Ollama, whose version must then be qualified.
    ("fp_ollama", (None, "unqualified_version")), ("b9999-fake", (None, "unqualified_engine")),
])
def test_unidentified_engine_needs_a_build_marker(build, expected):
    value = record().model_copy(update={"prefill": record().prefill.model_copy(update={"build": build})})
    assert classify(value, None)[:2] == expected
    if expected[1] == "unqualified_engine":
        assert classify(value, None)[2] == ("Response carried a timings field, but neither the target "
                                            "nor the response identified llama.cpp or Ollama.")


def test_conflicting_engine_declarations_need_a_llamacpp_build_marker(monkeypatch):
    target = {"metrics_profile": "ollama", "deployment": {"runtime": {"engine": "llamacpp"}}}
    report, = runs(monkeypatch, plan(timings={**LLAMACPP, "build": "fp_other"}, target=target))
    assert check(report, "prefill").metrics["prefill"]["engine"] is None
    assert lengths(report)[1024]["conditions"]["cold"]["excluded"] == {"unqualified_engine": 3}


def test_other_engines_without_timings_report_no_engine_timing():
    assert classify(record(), "vllm") == (
        None, "unqualified_engine", "Response carried a timings field; engine identified as vllm.", None)
    assert classify(record().model_copy(update={"prefill": None}), "ollama") == (None, "no_engine_timing", None, None)


@pytest.mark.parametrize(("raw", "expected"), [
    ({"prompt_n": 10, "cache_n": 2, "prompt_ms": 5, "prompt_per_second": 2000.0}, (10, 2, 5., 2000.)),
    ({"prompt_n": 3553, "prompt_ms": 463, "prompt_per_second": 7674.0}, (3553, None, 463., 7674.)),
    ({"prompt_n": "10", "cache_n": True, "prompt_ms": float("nan"), "prompt_per_second": -1}, None),
    ({"prompt_n": 10}, (10, None, None, None)),
])
def test_client_reads_engine_timings_strictly(raw, expected):
    from giraffe.client import _prefill_evidence

    evidence = _prefill_evidence(raw, "b1")
    fields = ("prompt_n", "cache_n", "prompt_ms", "prompt_per_second")
    assert (None if evidence is None else tuple(getattr(evidence, name) for name in fields)) == expected
    # Parsing keeps the raw fields only; classification interprets them.
    assert evidence is None or (evidence.source, evidence.processed_tokens, evidence.cached_tokens,
                                evidence.duration_ms) == (None, None, None, None)
    record_json = record().model_copy(update={"prefill": None}).model_dump(mode="json")
    assert "prefill" not in record_json


@pytest.mark.parametrize(("settings", "message"), [
    ({"input_tokens": [2048, 2048]}, "increasing order"),
    ({"input_tokens": [512]}, "greater than or equal to 1024"),
    ({"input_tokens": list(range(1024, 10240, 1024))}, "at most 8 items"),
    ({"cold_repeats": 0}, "greater than or equal to 1"),
    ({"input_tokens": [2048.0]}, "valid integer"),
])
def test_settings_are_validated(settings, message):
    with pytest.raises(ValidationError, match=message):
        RunConfig(targets=[{"name": "a", "url": "http://localhost:1/v1", "model": "m"}], checks=["prefill"],
                  prefill=settings)


def test_selecting_the_check_adds_defaults_and_plans_twelve_requests():
    values = {"targets": [{"name": "a", "url": "http://localhost:1/v1", "model": "m",
                           "deployment": {"serving": {"context_limit": 4096}}}]}
    selected = RunConfig(**values, checks=["prefill"])
    assert selected.prefill.model_dump() == {"input_tokens": [2048, 8192], "cold_repeats": 5, "max_tokens": 8}
    assert RunConfig(**values, prefill={}).checks[-1] == "prefill"
    preview = request_plan(selected)
    assert [(row["id"], row["requests_per_target"]) for row in preview["rows"]] == [("prefill", 12)]
    assert preview["warnings"] == [
        "Prompt processing speed: 8,192-token prompts plus the 8-token output cap may exceed the a server's "
        "4,096-token context window. Giraffe skips a length only if its prepared prompt plus the output cap exceeds the window."]
    few = request_plan(RunConfig(**values, checks=["prefill"], prefill={"input_tokens": [2048], "cold_repeats": 2}))
    assert few["warnings"] == ["Prompt processing speed: prefill.cold_repeats=2 is below min_samples=5; "
                               "each median rests on fewer samples."]


def rows(result):
    return [(row["scenario_label"], row["metric"], row["status"])
            for target in result.baseline["targets"] for row in target["comparisons"] if row["check"] == "prefill"]


def test_slower_prompt_processing_is_a_baseline_regression(monkeypatch):
    # Same Giraffe configuration; only the server's prompt speed changes (as with llama-server -ub).
    baseline, slower, same = runs(monkeypatch, plan(), plan(timings={**LLAMACPP, "ms_per_token": .1}), plan())
    result = compare_baseline(slower, baseline)
    assert result.baseline["status"] == "fail"
    assert ("Cold · 1,024 tokens", "prefill_tokens_per_second", "fail") in rows(result)
    assert ("Cold · 2,048 tokens", "prefill_tokens_per_second", "fail") in rows(result)
    assert not any(label.startswith("Cache hit") for label, _, _ in rows(result))
    labels = {row["label"] for row in comparison_summary(result)["rows"]}
    assert "Prefill rate · median" in labels or "Prefill rate" in labels
    unchanged = compare_baseline(same, baseline)
    assert unchanged.baseline["status"] == "pass"
    assert ("Cold · 2,048 tokens", "prefill_tokens_per_second", "pass") in rows(unchanged)
    # Passing prefill rates still appear in Key changes.
    assert any(row["label"].startswith("Prefill rate") for row in comparison_summary(unchanged)["rows"])


def test_changed_prefill_settings_are_not_comparable(monkeypatch):
    baseline, changed, added, checks = runs(monkeypatch, plan(), plan(settings={"cold_repeats": 4}),
                                            plan(settings={"input_tokens": [1024, 2048, 4096]}),
                                            plan(checks=["first_output", "prefill"]))
    for current, reasons in ((changed, {"Run setting prefill differs.", "Fixture pack identity differs."}),
                             (added, {"Run setting prefill differs.", "Fixture pack identity differs."}),
                             (checks, {"Run setting checks differs."})):
        result = compare_baseline(current, baseline)
        target = result.baseline["targets"][0]
        assert result.baseline["status"] == "inconclusive"
        assert reasons <= set(target["reasons"])
        assert not rows(result)


def test_errors_and_first_answers_alone_do_not_pass_a_prefill_comparison(monkeypatch):
    # Default cold_repeats, no engine timing in either run: nothing about prompt speed was compared.
    untimed = plan(timings=None, settings={"cold_repeats": 5})
    baseline, current, timed = runs(monkeypatch, untimed, untimed, plan(settings={"cold_repeats": 5}))
    for result in (compare_baseline(current, baseline), compare_baseline(current, timed)):
        assert result.baseline["status"] == "inconclusive"
        assert {status for _, _, status in rows(result)} == {"inconclusive"}
        target = result.baseline["targets"][0]
        others = [row for row in target["comparisons"] if row["metric"] in {"error_rate", "first_output_ms"}]
        assert others and all("prefill_rate_not_comparable" in {w["code"] for w in row["warnings"]} for row in others)


def prefill_rows(result):
    return {(row["scenario"], row["metric"]): row for target in result.baseline["targets"]
            for row in target["comparisons"] if row["check"] == "prefill"}


def test_every_long_prompt_timing_out_fails_the_baseline(monkeypatch):
    # Every 2,048-token prompt now times out: no rate is left to compare there, but the error rate alone fails.
    baseline, current = runs(monkeypatch, *[plan(settings={"cold_repeats": 5}, limits={"min_samples": 5})] * 2)
    for index, record in enumerate(current.requests):
        if record.workload.get("prefill_length") == 2048:
            current.requests[index] = reclassify(record, status="timeout", first_output_ms=None, prefill=None,
                                                 cached_prompt_tokens=None, input_tokens=None)
    result = compare_baseline(current, baseline)
    row = prefill_rows(result)
    assert row[("prefill_cold_2048", "prefill_tokens_per_second")]["status"] == "inconclusive"
    errors = row[("prefill_cold_2048", "error_rate")]
    assert errors["status"] == "fail" and "prefill_rate_not_comparable" not in {w["code"] for w in errors["warnings"]}
    assert result.baseline["status"] == "fail" and result.overall == "fail"


@pytest.mark.parametrize("update", [
    {"status": "timeout", "first_output_ms": None, "prefill": None},
    {"status": "failed", "http_status": 503, "valid": False, "first_output_ms": None, "prefill": None},
])
def test_failed_cold_prompts_with_defaults_fail_the_error_rate(monkeypatch, update):
    # Defaults: five cold prompts and min_samples 5, so any failure leaves the rate row short of samples.
    # Three of five failing is a material error-rate rise (one or two stay within sample uncertainty).
    baseline, current = runs(monkeypatch, *[plan(settings={"cold_repeats": 5}, limits={"min_samples": 5})] * 2)
    for index in [i for i, r in enumerate(current.requests) if r.scenario == "prefill_cold_1024"][:3]:
        current.requests[index] = reclassify(current.requests[index], **update)
    result = compare_baseline(current, baseline)
    row = prefill_rows(result)
    assert row[("prefill_cold_1024", "prefill_tokens_per_second")]["status"] == "inconclusive"
    assert row[("prefill_cold_1024", "error_rate")]["status"] == "fail"
    assert result.baseline["status"] == "fail"


def test_all_inconclusive_prefill_rows_leave_the_comparison_inconclusive(monkeypatch):
    baseline, current = runs(monkeypatch, plan(settings={"cold_repeats": 1}), plan(settings={"cold_repeats": 1}))
    result = compare_baseline(current, baseline)
    assert rows(result) and {status for _, _, status in rows(result)} == {"inconclusive"}
    assert result.baseline["status"] == "inconclusive"


def test_changed_classification_definition_makes_rate_rows_inconclusive(monkeypatch):
    baseline, current = runs(monkeypatch, plan(), plan())
    definition = check(baseline, "prefill").metrics["prefill"]["definition"]
    definition["thresholds"] = {**definition["thresholds"], "cold_max_cached_fraction": .2}
    result = compare_baseline(current, baseline)
    target = result.baseline["targets"][0]
    rate = next(row for row in target["comparisons"] if row["metric"] == "prefill_tokens_per_second")
    assert rate["status"] == "inconclusive"
    assert "measurement_definition_changed" in {warning["code"] for warning in rate["warnings"]}
    # Without a comparable rate, that length's errors and first answers do not count either.
    others = [row for row in target["comparisons"] if row["check"] == "prefill" and row["metric"] != "prefill_tokens_per_second"
              and row["scenario"] == rate["scenario"]]
    assert {row["metric"] for row in others} == {"error_rate", "first_output_ms"}
    assert all(row["status"] == "inconclusive" and "prefill_rate_not_comparable" in {w["code"] for w in row["warnings"]}
               for row in others)
    assert result.baseline["status"] != "pass"


@pytest.mark.parametrize(("processed", "expected"), [(819, "inconclusive"), (980, "pass")])
def test_prefill_input_work_change_beyond_ten_percent_is_not_comparable(monkeypatch, processed, expected):
    # Same configured 1,024 tokens and the same rate; the engine counted 1,054 -> 850 input tokens (19.4%, under the 20% speed threshold).
    baseline, current = runs(monkeypatch, plan(), plan())
    for index, record in enumerate(current.requests):
        if record.workload.get("prefill_condition") == "cold" and record.requested_input_tokens == 1024:
            scale = processed / record.prefill.processed_tokens
            current.requests[index] = record.model_copy(update={
                "input_tokens": processed + record.prefill.cached_tokens,
                "prefill": record.prefill.model_copy(update={
                    "processed_tokens": processed, "duration_ms": record.prefill.duration_ms * scale})})
    target = compare_baseline(current, baseline).baseline["targets"][0]
    rate = next(row for row in target["comparisons"]
                if row["metric"] == "prefill_tokens_per_second" and row["scenario"] == "prefill_cold_1024")
    assert rate["status"] == expected
    assert ("input_work_changed" in {w["code"] for w in rate.get("warnings", [])}) == (expected == "inconclusive")


def test_client_stall_makes_the_first_answer_row_inconclusive(monkeypatch):
    # Giraffe's own event loop stalled during three cold responses: the engine rate is unchanged.
    baseline, current = runs(monkeypatch, plan(), plan())
    windows = []
    for index, record in enumerate(current.requests):
        if record.scenario == "prefill_cold_1024":
            start = record.timing_start_ms if record.timing_start_ms is not None else record.dispatch_ms
            windows.append({"start_ms": start, "end_ms": start + 500, "lag_ms": 500})
            current.requests[index] = record.model_copy(update={"first_output_ms": record.first_output_ms + 500,
                                                               "elapsed_ms": record.elapsed_ms + 500,
                                                               "completed_ms": record.completed_ms + 500})
    current.observations["client_timing_health"] = {"schema_version": 1, "windows": windows}
    target = compare_baseline(current, baseline).baseline["targets"][0]
    row = {row["metric"]: row for row in target["comparisons"] if row["scenario"] == "prefill_cold_1024"}
    assert row["prefill_tokens_per_second"]["status"] == "pass"
    first = row["first_output_ms"]
    assert first["status"] == "inconclusive" and first["timing_quality"]["Current"]["status"] == "client_delayed"
    message = next(w["message"] for w in first["warnings"] if w["code"] == "client_delayed")
    assert message.startswith("Current client scheduling delay overlaps 3/3 requests for this metric")
    assert message.endswith("Some waiting time may come from Giraffe, so endpoint timing attribution is uncertain.")


@pytest.mark.parametrize(("value", "expected"), [
    (record(cached_prompt_tokens=0), ("uncached", "timings+usage")),
    (record(cached=100, processed=900), ("uncached", "timings")),
    (record(cached=101, processed=899), ("partial", "timings")),
    (record(cached=500, processed=500, cached_prompt_tokens=500), ("cached", "timings+usage")),
    (record(cached=499, processed=501), ("partial", "timings")),
    # Timings that fail rate validity still state the cached share.
    (record(cached=900, processed=100, reported=1.), ("cached", "timings")),
    (record().model_copy(update={"prefill": None, "cached_prompt_tokens": 100}), ("uncached", "usage")),
    (record().model_copy(update={"prefill": None, "cached_prompt_tokens": 800, "input_tokens": 1054}), ("cached", "usage")),
    (record(cached_prompt_tokens=800, usage=1054), ("conflicting", "timings+usage")),
    (record().model_copy(update={"prefill": PrefillEvidence(prompt_n=1000)}), ("unknown", None)),
    (record().model_copy(update={"prefill": None, "cached_prompt_tokens": 2000}), ("unknown", None)),
    (record().model_copy(update={"prefill": None}), ("unknown", None)),
])
def test_cache_state_reads_timings_and_usage_independently_of_rate_validity(value, expected):
    assert cache_state(value, "llamacpp") == expected
    # Timings of an engine that is not qualified say nothing; usage still does.
    assert cache_state(value, "vllm")[1] == ("usage" if "usage" in (expected[1] or "") else None)


def test_runs_store_each_records_cache_state(monkeypatch):
    report, ollama = runs(monkeypatch, plan(settings={"input_tokens": [1024]}),
                          plan(timings=None, settings={"input_tokens": [1024]}, target={"metrics_profile": "ollama"}))
    stored = {(r.workload["planned_cache"], r.workload["prefill_cache"], r.workload.get("prefill_cache_source"))
              for r in report.requests if "prefill" in r.check_ids}
    assert stored == {("unique", "uncached", "timings+usage"), ("repeat", "cached", "timings+usage")}
    # Ollama-shaped: no qualified timings and no usage cache counts. The first answer is shown, never compared,
    # and an unqualified row names no source.
    cold = lengths(ollama)[1024]["conditions"]["cold"]
    assert (cold["state"], cold["source"], cold["scope"]) == ("unavailable", None, None)
    assert (cold["first_output_n"], cold["first_output_verified_n"]) == (3, 0)
    assert {r.workload["prefill_cache"] for r in ollama.requests if "prefill" in r.check_ids} == {"unknown"}
    assert not any("prefill_cache_source" in r.workload for r in ollama.requests)


def reclassify(record, **update):
    """A changed response, classified as the run would have stored it (no engine declared; build marker present)."""
    from giraffe.prefill import classification

    changed = record.model_copy(update=update)
    kept = {k: v for k, v in record.workload.items() if k not in {"prefill_detail", "prefill_cache_source"}}
    return changed.model_copy(update={"workload": kept | classification(changed, None)})


# Engine timings say nothing was cached, usage says 800 of 1,054 tokens were; or the timings omit cached tokens
# (inconsistent_timing) and usage alone reports 800 of 1,054. Either way this is no cold first answer.
CACHED_ANSWERS = {
    "conflicting": lambda r: {"prefill": r.prefill.model_copy(update={"prompt_n": 1054, "cache_n": 0, "prompt_ms": 52.7,
                                                                      "prompt_per_second": 20000.}),
                              "cached_prompt_tokens": 800},
    "usage_cached": lambda r: {"prefill": r.prefill.model_copy(update={"cache_n": None}),
                               "cached_prompt_tokens": 800},
}


@pytest.mark.parametrize("variant", list(CACHED_ANSWERS))
def test_cached_responses_never_enter_the_cold_first_answer(monkeypatch, variant):
    from giraffe.prefill import _condition

    baseline, current = runs(monkeypatch, *[plan(settings={"input_tokens": [1024], "cold_repeats": 20})] * 2)
    for report in (baseline, current):
        cold = [i for i, r in enumerate(report.requests) if r.scenario == "prefill_cold_1024"]
        for position, index in enumerate(cold):
            record = report.requests[index]
            cached = report is baseline and position < 15
            report.requests[index] = reclassify(record, first_output_ms=5.5 if cached else 105.5,
                                                **(CACHED_ANSWERS[variant](record) if cached else {}))
    contaminated = [r for r in baseline.requests if r.scenario == "prefill_cold_1024" and r.first_output_ms == 5.5]
    assert len(contaminated) == 15 and {r.workload["prefill_cache"] for r in contaminated} == (
        {"conflicting"} if variant == "conflicting" else {"cached"})
    assert {r.workload["prefill_exclusion"] for r in contaminated} == (
        {None} if variant == "conflicting" else {"inconsistent_timing"})
    target = compare_baseline(current, baseline).baseline["targets"][0]
    row = {row["metric"]: row for row in target["comparisons"] if row["scenario"] == "prefill_cold_1024"}
    assert row["prefill_tokens_per_second"]["status"] == "pass"
    first = row["first_output_ms"]
    assert (first["status"], first["baseline_samples"], first["current_samples"]) == ("pass", 5, 20)
    assert first["baseline"] == pytest.approx(105.5)
    # The display leaves them out too; the cold median is the genuinely cold one.
    rows_1024 = [r for r in baseline.requests if r.workload.get("prefill_length") == 1024]
    entry = {"requested_input_tokens": 1024, "exclusion": None, "reason": None}
    shown = _condition(rows_1024, "cold", 20, entry)
    assert (shown["first_output_median_ms"], shown["first_output_n"], shown["first_output_verified_n"]) == (105.5, 5, 5)


def test_the_compared_first_answer_cohort_feeds_its_quality_evidence_and_input_work(monkeypatch):
    baseline, current = runs(monkeypatch, *[plan(settings={"input_tokens": [1024], "cold_repeats": 13})] * 2)
    cold = [i for i, r in enumerate(current.requests) if r.scenario == "prefill_cold_1024"]
    for position, index in enumerate(cold):
        record = current.requests[index]
        if position == 0:  # cache counts contradict a cold prompt
            current.requests[index] = reclassify(record, **CACHED_ANSWERS["usage_cached"](record))
        elif position < 8:  # confirmed cold, but the engine counted 200 more input tokens than its timings
            current.requests[index] = reclassify(record, input_tokens=1254)
    compared = [r for r in current.requests if r.scenario == "prefill_cold_1024"][1:]
    assert {r.workload["prefill_cache"] for r in compared} == {"uncached"}
    target = compare_baseline(current, baseline).baseline["targets"][0]
    row = {row["metric"]: row for row in target["comparisons"] if row["scenario"] == "prefill_cold_1024"}
    rate, first = row["prefill_tokens_per_second"], row["first_output_ms"]
    # The rate cohort is the five rate-qualified samples, whose input work matches the baseline.
    assert (rate["status"], rate["current_samples"]) == ("pass", 5)
    assert first["evidence_ids"] == [r.id for r in compared] and first["current_samples"] == 12
    assert first["timing_quality"]["Current"]["total_requests"] == 12
    assert first["status"] == "inconclusive" and "input_work_changed" in {w["code"] for w in first["warnings"]}


def terminal_lines(report):
    summary = build_run_summary(report)
    section = next(section for section in summary.sections if section.kind == "prefill")
    return extra_section(summary, section)


def test_terminal_rows_match_the_stored_measurements(monkeypatch):
    measured, missing = runs(monkeypatch, plan(), plan(timings=None, settings={"input_tokens": [1024]}))
    title, lines = terminal_lines(measured)
    assert title == "Prompt processing speed"
    assert lines[:6] == [
        (0, "Cold · 1,024 tokens: 20,000 tok/s median · 3 of 3 samples · input 1,054 tokens "
            "(new 1,023 / cached 31) · first answer 5.5 ms · llama.cpp timings · per request"),
        (1, "First answer over 3 responses; 3 with cache counts confirming a cold prompt are compared with a baseline."),
        (0, "Cache hit · 1,024 tokens: 1 of 1 samples · input 1,054 tokens (new 1 / cached 1,053) · first answer 5.5 ms "
            "· llama.cpp timings · per request"),
        (1, "Engine rate on the repeat: 20,000 tok/s; prompt time 0.1 ms."),
        (1, "First answer over 1 responses; cache-hit timing is never compared."),
        (0, "Server-wide · 1,024 tokens: 20,000 tok/s · llama.cpp /metrics · server-wide; "
            "includes other traffic; never compared")]
    # Plain llama-server declares no engine; its build marker on qualified samples names it.
    metrics = check(measured, "prefill").metrics["prefill"]
    assert (metrics["engine"], metrics["engine_source"]) == ("llamacpp", "build_marker")
    assert lines[-1] == (0, "Definition prefill-v1 · Engine llama.cpp (build marker) · version not reported · build b9999-0123abc")
    # Without engine timing the client-observed first answer of the three cold requests is still shown.
    cold = lengths(missing)[1024]["conditions"]["cold"]
    assert (cold["n"], cold["first_output_n"], cold["first_output_median_ms"]) == (0, 3, pytest.approx(5.5))
    _, lines = terminal_lines(missing)
    # The fake's /metrics is vLLM's: the reason names vLLM's missing per-request timing.
    assert lines[:2] == [
        (0, "Cold · 1,024 tokens: Unavailable · vLLM reports no per-request prefill timing. · first answer 5.5 ms"),
        (1, "First answer over 3 responses; 0 with cache counts confirming a cold prompt are compared with a baseline.")]
    assert check(missing, "prefill").metrics["prefill"]["engine_source"] is None
    # The fake answers /api/version; the reading names a version, never an engine.
    assert lines[-1] == (0, "Definition prefill-v1 · Engine Not identified · version 0.30.0 (reported)")


@pytest.mark.realtime(reason="executes the run view in a Node subprocess")
def test_run_view_renders_one_row_per_length_and_condition(monkeypatch):
    measured, missing = runs(monkeypatch, plan(), plan(timings=None, settings={"input_tokens": [1024]}))
    checks = json.dumps([check(report, "prefill").model_dump(mode="json") for report in (measured, missing)])
    # The UI's first-answer tooltip is the terminal's indented line.
    first = [first_answer_text(condition, lengths(report)[1024]["conditions"][condition])
             for report, condition in ((missing, "cold"), (measured, "cache_hit"))]
    run_render_checks(r'''
const [measured,missing]=%s;
const html=renderCheck(measured,report([measured]));
assert.match(html,/Prompt processing by length/);
assert.equal((html.match(/<tr><td>1,024 tokens<\/td>/g)||[]).length,3);
assert.match(html,/<td>Cold<\/td><td>20,000 tok\/s/);
assert.match(html,/<td>Cache hit<\/td><td>—<button[^>]*aria-label="About Cache hit · 1,024 tokens"/);
assert.match(html,/Engine rate on the repeat: 20,000 tok\/s/);
assert.match(html,/<td>Server-wide<\/td><td>20,000 tok\/s/);
assert.match(html,/3 of 3/);assert.match(html,/1,054/);assert.match(html,/1,023 \/ 31/);
assert.match(html,/Lengths measured/);assert.doesNotMatch(html,/More measurements|Response time · p95/);
assert.equal(keyMetric(measured),'2 / 2 lengths measured');
const unavailable=renderCheck(missing,report([missing]));
assert.match(unavailable,/<td>Cold<\/td><td>Unavailable<button/);
assert.match(unavailable,/<td>5\.5 ms<button[^>]*aria-label="About Time to first answer · Cold · 1,024 tokens"/);
assert.ok(unavailable.includes(%s));
assert.ok(html.includes(%s));
assert.doesNotMatch(unavailable,/llama\.cpp timings|Build /);
assert.match(html,/<td>Cold<\/td>.*1,023 \/ 31<button[^>]*aria-label="About Cached tokens"/);
assert.match(html,/llama\.cpp timings · per request/);
assert.match(unavailable,/vLLM reports no per-request prefill timing\./);
assert.equal(phaseName('prefill_cold_8192'),'Cold · 8,192 tokens');
const row={check:'prefill',metric:'prefill_tokens_per_second',scenario:'prefill_cold_2048',scenario_label:'Cold · 2,048 tokens'};
assert.equal(comparisonMetricLabel(row),'Prefill rate');
''' % (checks, *map(json.dumps, first)))


@pytest.mark.realtime(reason="executes the run view in a Node subprocess")
def test_terminal_and_run_view_show_one_engine_label(monkeypatch):
    reports = runs(monkeypatch, plan(target={"metrics_profile": "llamacpp"}), plan(), plan(timings=None))
    labels = [check(report, "prefill").metrics["prefill"]["engine_label"] for report in reports]
    assert labels == ["llama.cpp", "llama.cpp (build marker)", "Not identified"]
    for report, label in zip(reports, labels):
        assert terminal_lines(report)[1][-1][1].startswith(f"Definition prefill-v1 · Engine {label} · version ")
    checks = json.dumps([check(report, "prefill").model_dump(mode="json") for report in reports])
    # The fake without timings answers /api/version, which names a version but no engine.
    versions = ["not reported", "not reported", "0.30.0 (reported)"]
    run_render_checks(r'''
const checks=%s,labels=%s,versions=%s;
checks.forEach((check,i)=>assert.ok(renderCheck(check,report([check])).includes(`${labels[i]} · ${versions[i]}`),labels[i]));
''' % (checks, json.dumps(labels), json.dumps(versions)))


@pytest.mark.realtime(reason="runs the CLI against a socket endpoint and mounts the exported page in Node")
def test_exported_report_shows_the_terminal_rows(tmp_path):
    path = tmp_path / "prefill.yaml"
    with FakeEndpoint(timings=LLAMACPP) as endpoint:
        path.write_text(yaml.safe_dump({"targets": [{"name": "local", "url": endpoint.url, "model": "fake-model"}],
                                        "checks": ["prefill"], "prefill": {"input_tokens": [1024], "cold_repeats": 2}}))
        code = main(["run", "--config", str(path), "--output", str(tmp_path / "run")])
    report = load_report(tmp_path / "run" / "report.json")
    assert code == states.EXIT_CODES[report.overall] and report.overall != "fail"
    page = rendered_text(tmp_path / "run")
    data = check(report, "prefill").metrics["prefill"]["lengths"][0]
    cold, hit = data["conditions"]["cold"], data["conditions"]["cache_hit"]
    assert "Prompt processing by length" in page
    # The same numbers, formatted by display_format.number (the port of the page's number()).
    values = [f"{number(cold['median_tokens_per_second'])} tok/s", f"{cold['n']} of {cold['planned']}",
              f"{number(cold['processed_tokens_median'])} / {number(cold['cached_tokens_median'])}",
              f"{number(hit['processed_tokens_median'])} / {number(hit['cached_tokens_median'])}",
              f"{number(cold['first_output_median_ms'], 1)} ms"]
    for value in [*values, "llama.cpp timings · per request", "Server-wide"]:
        assert value in page, value
    _, lines = terminal_lines(report)
    terminal = "\n".join(line for _, line in lines)
    assert f"{number(cold['median_tokens_per_second'])} tok/s median · {cold['n']} of {cold['planned']} samples" in terminal
    for condition in (cold, hit):
        assert (f"(new {number(condition['processed_tokens_median'])} / cached {number(condition['cached_tokens_median'])})"
                f" · first answer {number(condition['first_output_median_ms'], 1)} ms") in terminal
    assert check(report, "prefill").status == "pass"
    assert states.PREFILL_MEASURED == cold["state"]


OLLAMA = {"engine": "ollama", "preamble": 30}
VLLM = {"engine": "vllm", "preamble": 30}


def raw_records(report, length, scenario="cold"):
    return [r for r in report.requests if r.scenario == f"prefill_{scenario}_{length}"]


def test_ollama_timings_give_ollamas_documented_rate(monkeypatch):
    # Discovery reads the version and the fake's 2,048-token context window.
    report, = runs(monkeypatch, plan(timings=OLLAMA, settings={"input_tokens": [1024, 1536]},
                                     target={"deployment": {"discovery": "ollama"}}))
    result = check(report, "prefill")
    metrics = result.metrics["prefill"]
    assert result.status == "pass" and result.summary == "1,024 tokens: measured · 1,536 tokens: measured"
    assert (metrics["engine"], metrics["engine_version"], metrics["engine_version_source"]) == ("ollama", "0.40.17", "reported")
    assert metrics["builds"] == [] and set(metrics["sources"]) == {"ollama.timings"}
    assert metrics["sources"]["ollama.timings"]["versions"][0] == "0.40.17"
    for length, entry in lengths(report).items():
        cold, hit = entry["conditions"]["cold"], entry["conditions"]["cache_hit"]
        assert (cold["state"], cold["n"], cold["source"], cold["scope"]) == ("measured", 3, "ollama.timings", "per_request")
        records = raw_records(report, length)
        # Ollama's rate: (usage.prompt_tokens - cached_tokens) / prompt_ms, never its whole-prompt prompt_n / prompt_ms.
        rates = [(r.input_tokens - r.cached_prompt_tokens) / (r.prefill.prompt_ms / 1000) for r in records]
        assert all(r.cached_prompt_tokens > 0 and r.prefill.prompt_n == r.input_tokens and r.prefill.cache_n is None
                   for r in records)
        assert cold["median_tokens_per_second"] == pytest.approx(sorted(rates)[1])
        assert cold["median_tokens_per_second"] != pytest.approx(
            sorted(r.prefill.prompt_n / (r.prefill.prompt_ms / 1000) for r in records)[1], rel=.01)
        assert {r.prefill.source for r in records} == {"ollama.timings"}
        # Ollama's cached share comes from usage alone and confirms the cold first answers.
        assert {(r.workload["prefill_cache"], r.workload["prefill_cache_source"]) for r in records} == {("uncached", "usage")}
        assert cold["first_output_verified_n"] == 3
        assert any(note.startswith("Ollama reports prompt time in whole milliseconds; at ") for note in cold["notes"])
        assert entry["aggregate"] is None
        # The repeat took under a millisecond: a qualified cache hit with no engine rate.
        assert (hit["state"], hit["n"], hit["median_tokens_per_second"], hit["prompt_ms_median"]) == ("measured", 1, None, 0)
    text = [line for _, line in terminal_lines(report)[1]]
    assert text[0].endswith(" · Ollama timings · per request")
    assert text[-1] == "Definition prefill-v1 · Engine Ollama · version 0.40.17 (reported)"
    assert any(line.startswith("Engine rate on the repeat: — tok/s") for line in text)


@pytest.mark.parametrize(("timings", "target", "expected"), [
    # Default configuration: the version is read once from /api/version; the fingerprint identifies Ollama.
    (OLLAMA, {}, ("measured", "0.40.17", "reported", None)),
    ({**OLLAMA, "api_version": None}, {}, ("unavailable", None, None,
     "Ollama version unknown: /api/version reported no version. Set deployment.runtime.version to the running "
     "version; checked versions: 0.40.17–0.40.22.")),
    ({**OLLAMA, "api_version": "0.39.0"}, {}, ("unavailable", "0.39.0", "reported",
     "Ollama 0.39.0 has not been checked; checked versions: 0.40.17–0.40.22.")),
    ({**OLLAMA, "api_version": None}, {"deployment": {"runtime": {"version": "v0.40.18"}}},
     ("measured", "0.40.18", "configured", None)),
])
def test_ollama_version_qualifies_the_timings(monkeypatch, timings, target, expected):
    report, = runs(monkeypatch, plan(timings=timings, target=target, settings={"input_tokens": [1024]}))
    metrics = check(report, "prefill").metrics["prefill"]
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert (cold["state"], metrics["engine_version"], metrics["engine_version_source"]) == expected[:3]
    if expected[3]:
        assert cold["excluded"] == {"unqualified_version": 3} and cold["notes"] == [expected[3]]
        assert cold["reason"] == "engine version not qualified in 3 of 3"
        assert {r.prefill.source for r in raw_records(report, 1024)} == {None}


def test_a_gateway_target_sends_no_version_read(monkeypatch):
    async def scenario():
        with SimEndpoint(timings=OLLAMA) as endpoint:
            values = config(endpoint, checks=["prefill"], prefill={"input_tokens": [1024], "cold_repeats": 3}).model_dump(mode="json")
            values["targets"][0]["route"] = "gateway"
            return await run_suite(RunConfig.model_validate(values)), endpoint.api_version_reads
    report, reads = run_virtual(monkeypatch, scenario(), exporter=True)
    assert reads == 0
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["excluded"] == {"unqualified_version": 3}
    assert cold["notes"][0].startswith("Ollama version unknown: the target is behind a gateway, so /api/version was not read.")


def test_ollama_context_shift_stops_that_length_and_longer_ones(monkeypatch):
    # Ollama shortens an over-long prompt without an error; an unchecked version still stops the longer lengths.
    report, = runs(monkeypatch, plan(timings={**OLLAMA, "context": 1500, "api_version": "0.39.0"},
                                     settings={"input_tokens": [1024, 2048, 4096]}))
    entries = lengths(report)
    assert entries[1024]["conditions"]["cold"]["excluded"] == {"unqualified_version": 3}
    cold = entries[2048]["conditions"]["cold"]
    assert cold["excluded"] == {"context_truncated": 1, "not_sent": 2} and cold["first_output_n"] == 0
    assert cold["notes"] == ["Ollama counted 750 input tokens for a prompt prepared as ~2,048 tokens. Ollama shortens "
                             "prompts longer than its context window (num_ctx / OLLAMA_CONTEXT_LENGTH) without an error."]
    assert entries[4096]["conditions"]["cold"]["excluded"] == {"not_sent": 3}
    assert entries[4096]["conditions"]["cold"]["reason"] == "Not sent: a smaller prompt came back shortened."
    assert not [r for r in report.requests if r.workload.get("prefill_length") == 4096]
    assert len([r for r in report.requests if r.workload.get("prefill_length") == 2048]) == 1


CACHED = "usage.prompt_tokens_details.cached_tokens"
CHECKED = {"version": "0.40.22", "provenance": "reported"}


def ollama_record(planned="unique", *, total=1054, cached=31, prompt_ms=51., prompt_n=None, cache_source=CACHED, **fields):
    """An Ollama response: prompt_n and usage.prompt_tokens count the whole prompt; usage carries cached tokens."""
    values = {"status": "completed", "valid": True, "http_status": 200, "input_tokens": total,
              "cached_prompt_tokens": cached, "cache_source": cache_source, **fields}
    return RequestRecord(
        id="r", target="local", fixture_id="prefill.1024.v1", scenario="prefill_cold_1024", check_ids=["prefill"],
        started_at="2026-12-01T00:00:00Z", workload={"planned_cache": planned, "local_input_tokens": 1024},
        prefill=PrefillEvidence(prompt_n=total if prompt_n is None else prompt_n, prompt_ms=prompt_ms,
                                prompt_per_second=1.0, build="fp_ollama"), **values)


@pytest.mark.parametrize(("value", "expected"), [
    (ollama_record(), ("cold", None, None)),
    # Ollama's own prompt_per_second is derived from the same fields and is not checked again.
    (ollama_record("repeat", cached=1053, prompt_ms=0.), ("cache_hit", None, None)),
    (ollama_record(cached=None, cache_source=None), (None, "inconsistent_timing",
     "Engine omitted usage.prompt_tokens, usage.prompt_tokens_details.cached_tokens or timings.prompt_ms.")),
    (ollama_record(prompt_n=1000), (None, "inconsistent_timing", "Engine reported timings.prompt_n 1,000; usage.prompt_tokens is 1,054.")),
    (ollama_record(prompt_ms=None), (None, "inconsistent_timing",
     "Engine omitted usage.prompt_tokens, usage.prompt_tokens_details.cached_tokens or timings.prompt_ms.")),
    (ollama_record(prompt_ms=0.), (None, "inconsistent_timing", "Engine reported 0 ms prompt time for 1,023 new tokens.")),
    (ollama_record(cached=1054), (None, "inconsistent_timing", "Engine reported 1,054 cached of 1,054 prompt tokens.")),
    (ollama_record(cached=200), (None, "partial_reuse", None)),
    (ollama_record(total=900), (None, "context_truncated",
     "Ollama counted 900 input tokens for a prompt prepared as ~1,024 tokens. Ollama shortens prompts longer than its "
     "context window (num_ctx / OLLAMA_CONTEXT_LENGTH) without an error.")),
])
def test_ollama_classification(value, expected):
    condition, exclusion, detail, interpreted = classify(value, None, CHECKED)
    assert (condition, exclusion, detail) == expected
    if condition:
        assert interpreted == {"source": "ollama.timings", "processed_tokens": value.input_tokens - value.cached_prompt_tokens,
                               "cached_tokens": value.cached_prompt_tokens, "duration_ms": value.prefill.prompt_ms}
    # Truncation needs no qualified version; the timing checks do.
    unchecked = classify(value, "ollama", {"version": "0.41.0", "provenance": "reported"})
    assert unchecked[1] == ("context_truncated" if exclusion == "context_truncated" else "unqualified_version")


def test_a_declared_engine_conflicting_with_the_ollama_fingerprint_is_not_qualified():
    assert classify(ollama_record(), "llamacpp", CHECKED)[1:3] == (
        "unqualified_engine", "Response system_fingerprint fp_ollama names a different engine than the identified llamacpp.")
    llamacpp = record().model_copy(update={"prefill": record().prefill.model_copy(update={"build": "b1-17701e48d"})})
    assert classify(llamacpp, "ollama", CHECKED)[1] == "unqualified_engine"
    assert classify(ollama_record(), "ollama", CHECKED)[0] == "cold"


def test_ollama_rows_compare_with_an_ollama_baseline_only(monkeypatch):
    baseline, current, llamacpp = runs(monkeypatch, plan(timings=OLLAMA), plan(timings=OLLAMA), plan())
    result = compare_baseline(current, baseline)
    assert ("Cold · 1,024 tokens", "prefill_tokens_per_second", "pass") in rows(result)
    changed = compare_baseline(current, llamacpp).baseline["targets"][0]
    rate = next(row for row in changed["comparisons"] if row["metric"] == "prefill_tokens_per_second")
    assert rate["status"] == "inconclusive"
    assert "measurement_definition_changed" in {warning["code"] for warning in rate["warnings"]}


def vllm_plan(timings=VLLM, **values):
    return plan(timings=timings, target={"metrics_profile": "vllm-v1"}, **values)


def test_vllm_shows_a_labelled_server_wide_row_per_length(monkeypatch):
    report, baseline = runs(monkeypatch, vllm_plan(), vllm_plan())
    result = check(report, "prefill")
    metrics = result.metrics["prefill"]
    assert result.status == "inconclusive" and metrics["engine"] == "vllm"
    assert set(metrics["sources"]) == {"vllm.metrics"}
    reason = "vLLM reports no per-request prefill timing."
    assert result.summary == ("1,024 tokens: unavailable (vLLM reports no per-request prefill timing) · server-wide 20,000 tok/s · "
                              "2,048 tokens: unavailable (vLLM reports no per-request prefill timing) · server-wide 20,000 tok/s")
    for length, entry in lengths(report).items():
        cold, hit, aggregate = entry["conditions"]["cold"], entry["conditions"]["cache_hit"], entry["aggregate"]
        assert (cold["state"], cold["n"], cold["reason"], hit["reason"]) == ("unavailable", 0, reason, reason)
        assert (aggregate["source"], aggregate["scope"], aggregate["state"]) == ("vllm.metrics", "server_wide", "measured")
        # New (uncached) tokens over summed prefill seconds, not vllm:prompt_tokens_total.
        records = raw_records(report, length)
        assert aggregate["requests_delta"] == 3 and aggregate["notes"] == []
        assert aggregate["token_delta"] < sum(r.input_tokens for r in records)
        assert aggregate["tokens_per_second"] == pytest.approx(20000)
    # Never compared: no prefill rate row, and the aggregate adds no cold sample.
    compared = compare_baseline(report, baseline)
    assert not any(metric == "prefill_tokens_per_second" and status != "inconclusive" for _, metric, status in rows(compared))
    text = [line for _, line in terminal_lines(report)[1]]
    assert ("Server-wide · 1,024 tokens: 20,000 tok/s · vLLM /metrics · server-wide · summed request prefill time; "
            "includes other traffic; never compared") in text


def test_vllm_server_wide_row_needs_the_histograms(monkeypatch):
    old, = runs(monkeypatch, vllm_plan({**VLLM, "kv_computed": False}, settings={"input_tokens": [1024]}))
    aggregate = lengths(old)[1024]["aggregate"]
    assert aggregate["state"] == "unavailable" and aggregate["reason"] == SERVER_MISSING["vllm.metrics"]

    async def scenario():
        with SimEndpoint(timings=VLLM) as endpoint:
            endpoint.metrics_status = 404
            values = config(endpoint, checks=["prefill"], prefill={"input_tokens": [1024], "cold_repeats": 3}).model_dump(mode="json")
            values["targets"][0]["deployment"] = {"runtime": {"engine": "vllm"}}
            return await run_suite(RunConfig.model_validate(values))
    unscraped = run_virtual(monkeypatch, scenario(), exporter=True)
    aggregate = lengths(unscraped)[1024]["aggregate"]
    assert (aggregate["source"], aggregate["state"], aggregate["reason"]) == (
        "vllm.metrics", "unavailable", "vLLM /metrics was not scraped.")


@pytest.mark.parametrize(("lag", "expected"), [
    ({"lag": 1}, ("measured", 3, None)),
    ({"lag": 1, "lag_scrapes": 99}, ("unavailable", 2, "The server had recorded 2 of 3 of these requests.")),
])
def test_vllm_late_observations_get_one_late_scrape(monkeypatch, lag, expected):
    # vLLM observes a request when it finishes; the first reading misses the newest cold request.
    report, = runs(monkeypatch, vllm_plan({**VLLM, **lag}, settings={"input_tokens": [1024]}))
    aggregate = lengths(report)[1024]["aggregate"]
    assert (aggregate["state"], aggregate["requests_delta"], aggregate["reason"]) == expected
    phases = [snap["phase"] for snap in report.observations["targets"]["local"]["serving_telemetry"]["snapshots"]]
    assert phases.count("prefill_1024_late") == 1


def test_a_stop_during_the_late_wait_names_the_stop(monkeypatch):
    import asyncio
    import math
    from types import SimpleNamespace

    from giraffe import prefill

    def snapshot(count, phase):
        labels = {"model_name": "m", "engine": "0"}
        samples = [{"family": family, "labels": labels, "value": value, "stale": False}
                   for family, value in (("prefill_computed_tokens_sum", count * 1000), ("prefill_seconds_sum", count * .05),
                                         ("prefill_computed_tokens_count", count), ("prefill_seconds_count", count))]
        return {"status": "available", "samples": samples, "elapsed_seconds": count + 1, "phase": phase}

    async def scrape(_run, _target, phase):
        return snapshot(2, phase)

    monkeypatch.setattr(prefill, "_scrape", scrape)
    run = SimpleNamespace(stop=asyncio.Event(), deadline=math.inf)
    run.stop.set()
    row = run_virtual(monkeypatch, prefill._server_aggregate(run, None, "vllm.metrics", True, snapshot(0, "before"), 3, 1024))
    assert (row["state"], row["reason"]) == ("unavailable", "The run stopped before this length's server-wide reading.")
    extra = prefill._server_rate("vllm.metrics", snapshot(0, "before"), snapshot(5, "after"), 3)
    assert (extra["state"], extra["notes"]) == ("measured", ["Includes 2 other finished requests."])
    unequal = snapshot(5, "after")
    unequal["samples"][2]["value"] = 4
    assert prefill._server_rate("vllm.metrics", snapshot(0, "before"), unequal, 3)["reason"] == (
        "The server's prefill time and computed-token histograms counted different requests (5 and 4) during this length.")


def test_vllm_prefill_histograms_map_in_the_v1_profile_only():
    from giraffe.telemetry import LEGACY, V1, parse

    names = ("vllm:request_prefill_time_seconds_sum", "vllm:request_prefill_time_seconds_count",
             "vllm:request_prefill_kv_computed_tokens_sum", "vllm:request_prefill_kv_computed_tokens_count")
    assert all(name in V1 and name not in LEGACY for name in names)
    endpoint = FakeEndpoint(timings=VLLM)
    body = endpoint.metrics_text + endpoint._vllm_prefill_metrics()
    settings = RunConfig(targets=[{"name": "a", "url": "http://localhost:1/v1", "model": "m"}])
    target = settings.targets[0]
    parsed = parse(body, target, settings)
    assert parsed["profile"] == "vllm-v1" and {"prefill_seconds_sum", "prefill_computed_tokens_count"} <= {
        sample["family"] for sample in parsed["samples"]}
    # Profile detection of existing exporters is unchanged.
    assert parse(endpoint.metrics_text, target, settings)["profile"] == "vllm-v1"
    legacy = body + 'vllm:gpu_cache_usage_perc{model_name="m"} 0.5\n'
    assert parse(legacy, target, settings)["profile"] == "vllm-legacy"
    assert not {"prefill_seconds_sum"} & {sample["family"] for sample in parse(legacy, target, settings)["samples"]}


@pytest.mark.realtime(reason="executes the run view in a Node subprocess")
def test_renderers_read_source_labels_from_the_result(monkeypatch):
    ollama, vllm = runs(monkeypatch, plan(timings=OLLAMA, settings={"input_tokens": [1024]}),
                        vllm_plan(settings={"input_tokens": [1024]}))
    for report, source in ((ollama, "ollama.timings"), (vllm, "vllm.metrics")):
        check(report, "prefill").metrics["prefill"]["sources"][source]["label"] = f"Renamed {source}"
        assert any(f"Renamed {source}" in line for _, line in terminal_lines(report)[1])
    checks = json.dumps([check(report, "prefill").model_dump(mode="json") for report in (ollama, vllm)])
    run_render_checks(r'''
const [ollama,vllm]=%s;
const o=renderCheck(ollama,report([ollama])),v=renderCheck(vllm,report([vllm]));
assert.match(o,/Renamed ollama\.timings/);assert.match(v,/Renamed vllm\.metrics/);
assert.match(v,/New \(uncached\) prompt tokens over summed per-request prefill time/);
assert.match(o,/Ollama · 0\.40\.17 \(reported\)/);
assert.match(v,/<td>Cold<\/td><td>Unavailable<button/);
''' % checks)


def test_undeclared_vllm_gets_the_vllm_reason(monkeypatch):
    # Default run against vLLM: the profile is detected from /metrics, no engine is declared.
    report, = runs(monkeypatch, plan(timings=VLLM, settings={"input_tokens": [1024]}))
    entry = lengths(report)[1024]
    assert check(report, "prefill").metrics["prefill"]["engine"] is None
    assert entry["aggregate"]["source"] == "vllm.metrics" and entry["aggregate"]["state"] == "measured"
    for condition in ("cold", "cache_hit"):
        assert entry["conditions"][condition]["reason"] == "vLLM reports no per-request prefill timing."


def test_declared_llamacpp_without_its_metrics_shows_no_server_wide_row(monkeypatch):
    async def scenario():
        with SimEndpoint(timings=LLAMACPP) as endpoint:
            endpoint.metrics_status = 404
            values = config(endpoint, checks=["prefill"], prefill={"input_tokens": [1024], "cold_repeats": 3}).model_dump(mode="json")
            values["targets"][0]["deployment"] = {"runtime": {"engine": "llamacpp"}}
            return await run_suite(RunConfig.model_validate(values))
    report = run_virtual(monkeypatch, scenario(), exporter=True)
    entry = lengths(report)[1024]
    assert entry["conditions"]["cold"]["state"] == "measured" and entry["aggregate"] is None
