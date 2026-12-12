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
from giraffe.prefill import cache_state, classify, first_answer_text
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
    assert result.summary == ("1,024 tokens: unavailable (no engine timing in 3 of 3) · "
                              "2,048 tokens: unavailable (no engine timing in 3 of 3)")
    assert report.overall != "fail" and not check(report, "prefill").required
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["median_tokens_per_second"] is None and cold["excluded"] == {"no_engine_timing": 3}
    assert lengths(report)[1024]["aggregate"] is None


def test_a_different_identified_engine_is_not_qualified(monkeypatch):
    report, untimed = runs(monkeypatch, plan(target={"metrics_profile": "ollama"}),
                           plan(timings=None, target={"metrics_profile": "ollama"}))
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["state"] == "unavailable" and cold["excluded"] == {"unqualified_engine": 3}
    assert "Response carried a timings field; engine identified as ollama." in cold["notes"]
    metrics = check(report, "prefill").metrics["prefill"]
    assert metrics["engine"] == "ollama" and metrics["builds"] == []
    # The timings field is saved as reported, without claiming it came from llama.cpp.
    saved = [r.model_dump(mode="json")["prefill"] for r in report.requests if "prefill" in r.check_ids]
    assert saved and all(evidence["source"] is None for evidence in saved)
    # No measured row: no llama.cpp source or build is shown.
    text = [line for _, line in terminal_lines(report)[1]]
    assert not any("llama.cpp timings" in line or "build" in line for line in text)
    assert lengths(untimed)[1024]["conditions"]["cold"]["excluded"] == {"no_engine_timing": 3}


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
    # The target's own context_limit, recorded as user-supplied deployment metadata: never a server report.
    assert entry["window_source"] == "configured" and lengths(report)[1024]["window_source"] == "configured"
    assert entry["conditions"]["cold"]["excluded"] == {"window_exceeded": 3}
    assert entry["conditions"]["cold"]["reason"] == (
        "2,048 input tokens plus the 8-token output cap exceed the 1,500-token context window.")
    assert not [r for r in report.requests if r.workload.get("prefill_length") == 2048]


def record(planned="unique", *, processed=1000, cached=0, duration=50., reported=None, usage=None, **fields):
    reported = processed / (duration / 1000) if reported is None else reported
    values = {"status": "completed", "valid": True, "http_status": 200, **fields}
    return RequestRecord(
        id="r", target="local", fixture_id="prefill.1024.v1", scenario="prefill_cold_1024", check_ids=["prefill"],
        started_at="2026-12-01T00:00:00Z", input_tokens=processed + cached if usage is None else usage,
        workload={"planned_cache": planned},
        prefill=PrefillEvidence(processed_tokens=processed, cached_tokens=cached, duration_ms=duration,
                                reported_tokens_per_second=reported), **values)


@pytest.mark.parametrize(("value", "expected"), [
    (record(cached=100, processed=900), ("cold", None)),
    (record(cached=101, processed=899), (None, "partial_reuse")),
    (record("repeat", cached=500, processed=500), ("cache_hit", None)),
    (record("repeat", cached=499, processed=501), (None, "partial_reuse")),
    (record(reported=20000 * 1.02), (None, "inconsistent_timing")),
    (record(reported=20000 * 1.009), ("cold", None)),
    (record(usage=1001), (None, "inconsistent_timing")),
    (record().model_copy(update={"input_tokens": None}), (None, "inconsistent_timing")),
    (record().model_copy(update={"prefill": PrefillEvidence(processed_tokens=1000)}), (None, "inconsistent_timing")),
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
    ("fp_ollama", (None, "unqualified_engine")), ("b9999-fake", (None, "unqualified_engine")),
])
def test_unidentified_engine_needs_a_llamacpp_build_marker(build, expected):
    value = record().model_copy(update={"prefill": record().prefill.model_copy(update={"build": build})})
    assert classify(value, None)[:2] == expected
    if expected[1]:
        assert classify(value, None)[2] == ("Response carried a timings field, but neither the target "
                                            "nor the response identified llama.cpp.")


def test_conflicting_engine_declarations_need_a_llamacpp_build_marker(monkeypatch):
    target = {"metrics_profile": "ollama", "deployment": {"runtime": {"engine": "llamacpp"}}}
    report, = runs(monkeypatch, plan(timings={**LLAMACPP, "build": "fp_other"}, target=target))
    assert check(report, "prefill").metrics["prefill"]["engine"] is None
    assert lengths(report)[1024]["conditions"]["cold"]["excluded"] == {"unqualified_engine": 3}


def test_other_engines_without_timings_report_no_engine_timing():
    # Ollama returns llama.cpp-style timings with system_fingerprint fp_ollama; without them nothing was timed.
    assert classify(record(), "ollama") == (
        None, "unqualified_engine", "Response carried a timings field; engine identified as ollama.")
    assert classify(record().model_copy(update={"prefill": None}), "ollama") == (None, "no_engine_timing", None)


@pytest.mark.parametrize(("raw", "expected"), [
    ({"prompt_n": 10, "cache_n": 2, "prompt_ms": 5, "prompt_per_second": 2000.0}, (10, 2, 5., 2000.)),
    ({"prompt_n": "10", "cache_n": True, "prompt_ms": float("nan"), "prompt_per_second": -1}, None),
    ({"prompt_n": 10}, (10, None, None, None)),
])
def test_client_reads_engine_timings_strictly(raw, expected):
    from giraffe.client import _prefill_evidence

    evidence = _prefill_evidence(raw, "b1")
    fields = ("processed_tokens", "cached_tokens", "duration_ms", "reported_tokens_per_second")
    assert (None if evidence is None else tuple(getattr(evidence, name) for name in fields)) == expected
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
    result = compare_baseline(current, baseline)
    assert result.baseline["status"] == "inconclusive"
    assert {status for _, _, status in rows(result)} == {"inconclusive"}
    target = result.baseline["targets"][0]
    others = [row for row in target["comparisons"] if row["metric"] in {"error_rate", "first_output_ms"}]
    assert others and all("prefill_rate_not_comparable" in {w["code"] for w in row["warnings"]} for row in others)
    # Against a baseline that measured each length, the lost timing is one inconclusive coverage row per length:
    # the server answered every prompt, so nothing it did removed the samples.
    result = compare_baseline(current, timed)
    assert result.baseline["status"] == "inconclusive"
    assert rows(result) == [(f"Cold · {n:,} tokens", "prefill_length_supported", "inconclusive") for n in (1024, 2048)]
    assert prefill_rows(result)[("prefill_cold_1024", "prefill_length_supported")]["reason"] == (
        "Measured in the baseline, not in this run: no engine timing in 5 of 5")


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
    (record().model_copy(update={"prefill": PrefillEvidence(processed_tokens=1000)}), ("unknown", None)),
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
    "conflicting": lambda r: {"prefill": r.prefill.model_copy(update={"processed_tokens": 1054, "cached_tokens": 0,
                                                                      "duration_ms": 52.7}),
                              "cached_prompt_tokens": 800},
    "usage_cached": lambda r: {"prefill": r.prefill.model_copy(update={"cached_tokens": None}),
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


def restate(report, length, *, exclusion=None, reason=None, window_source=None):
    """Recompute one length's stored conditions from the (changed) records, as the run would have."""
    from giraffe.prefill import _condition

    entry = lengths(report)[length]
    stub = {"requested_input_tokens": length, "exclusion": exclusion, "reason": reason}
    records = [r for r in report.requests if "prefill" in r.check_ids and r.workload.get("prefill_length") == length]
    entry["conditions"] = {"cold": _condition(records, "cold", entry["conditions"]["cold"]["planned"], stub),
                           "cache_hit": _condition(records, "cache_hit", 1, stub)}
    entry["window_source"] = window_source


def drop_length(report, length, exclusion, reason, window_source=None):
    report.requests[:] = [r for r in report.requests if r.workload.get("prefill_length") != length]
    restate(report, length, exclusion=exclusion, reason=reason, window_source=window_source)


def time_out(report, length, count, **update):
    unique = [i for i, r in enumerate(report.requests) if r.scenario == f"prefill_cold_{length}"]
    for index in unique[:count]:
        report.requests[index] = reclassify(report.requests[index], status="timeout", first_output_ms=None,
                                            prefill=None, cached_prompt_tokens=None, input_tokens=None, **update)
    restate(report, length)


def test_a_length_the_server_now_rejects_fails_the_baseline(monkeypatch):
    three = {"input_tokens": [1024, 2048, 4096]}
    baseline, current = runs(monkeypatch, plan(settings=three), plan(timings={**LLAMACPP, "context": 1500}, settings=three))
    result = compare_baseline(current, baseline)
    row = prefill_rows(result)
    failures = row[("prefill_cold_2048", "prefill_server_failures")]
    assert failures["status"] == "fail"
    assert failures["reason"] == "1 of 3 cold prompts were rejected for context length at 2,048 tokens; the baseline had none."
    assert len(failures["evidence_ids"]) == 1
    # The lost lengths each get a coverage row; the longer one was never sent, which by itself proves nothing.
    assert [key for key in row if key[0] != "prefill_cold_1024"] == [
        ("prefill_cold_2048", "prefill_server_failures"), ("prefill_cold_2048", "prefill_length_supported"),
        ("prefill_cold_4096", "prefill_length_supported")]
    assert {row[(f"prefill_cold_{n}", "prefill_length_supported")]["status"] for n in (2048, 4096)} == {"inconclusive"}
    assert result.baseline["status"] == "fail" and result.overall == "fail"
    assert "Failed prompts" in {row["label"] for row in comparison_summary(result)["rows"]}
    # The same rejection with prompts more than 10% larger than the baseline's is not like-for-like.
    lengths(current)[2048]["local_input_tokens"] = 2048 * 1.2
    larger = prefill_rows(compare_baseline(current, baseline))[("prefill_cold_2048", "prefill_server_failures")]
    assert larger["status"] == "inconclusive" and "more than 10% larger" in larger["reason"]


def test_a_length_lost_to_a_run_stop_is_inconclusive(monkeypatch):
    baseline, current = runs(monkeypatch, plan(), plan())
    drop_length(current, 2048, "not_sent", "The run stopped before this length.")
    result = compare_baseline(current, baseline)
    row = prefill_rows(result)[("prefill_cold_2048", "prefill_length_supported")]
    assert (row["status"], row["reason"]) == (
        "inconclusive", "Measured in the baseline, not in this run: The run stopped before this length.")
    assert result.baseline["status"] != "fail"


@pytest.mark.parametrize(("window_source", "expected"), [("reported", "fail"), ("declared", "inconclusive"),
                                                          ("configured", "inconclusive")])
def test_only_a_reported_smaller_window_fails_a_skipped_length(monkeypatch, window_source, expected):
    baseline, current = runs(monkeypatch, plan(), plan())
    reason = "2,048 input tokens plus the 8-token output cap exceed the 1,500-token context window."
    drop_length(current, 2048, "window_exceeded", reason, window_source)
    result = compare_baseline(current, baseline)
    row = prefill_rows(result)[("prefill_cold_2048", "prefill_length_supported")]
    assert row["status"] == expected and reason in row["reason"]
    assert (result.baseline["status"] == "fail") == (expected == "fail")


@pytest.mark.parametrize("count", [1, 5])
def test_timeouts_at_the_longest_length_fail_the_baseline(monkeypatch, count):
    # Defaults: five cold prompts and min_samples 5; one timeout already leaves the rate short of samples.
    baseline, current = runs(monkeypatch, *[plan(settings={"cold_repeats": 5}, limits={"min_samples": 5})] * 2)
    time_out(current, 2048, count)
    result = compare_baseline(current, baseline)
    row = prefill_rows(result)
    assert all(r["status"] == "pass" for key, r in row.items() if key[0] == "prefill_cold_1024")
    assert row[("prefill_cold_2048", "prefill_server_failures")]["status"] == "fail"
    assert row[("prefill_cold_2048", "prefill_server_failures")]["reason"] == (
        f"{count} of 5 cold prompts timed out at 2,048 tokens; the baseline had none.")
    if count == 1:
        assert row[("prefill_cold_2048", "prefill_tokens_per_second")]["status"] == "inconclusive"
    assert result.baseline["status"] == "fail"


SERVER_FAILURES = {
    "http_503": {"status": "failed", "http_status": 503, "valid": False},
    "connection_error": {"status": "failed", "http_status": None, "valid": False},
    "timeout": {"status": "timeout"},
    "context_rejection": {"status": "failed", "http_status": 400, "valid": False, "error_code": rc.CONTEXT_LENGTH_REJECTED},
}


def fail_cold(report, length, count, kind):
    unique = [i for i, r in enumerate(report.requests) if r.scenario == f"prefill_cold_{length}"]
    for index in unique[:count]:
        report.requests[index] = reclassify(report.requests[index], first_output_ms=None, prefill=None,
                                            cached_prompt_tokens=None, input_tokens=None, **SERVER_FAILURES[kind])
    restate(report, length)


@pytest.mark.parametrize("kind", list(SERVER_FAILURES))
@pytest.mark.parametrize(("current", "old"), [(1, 0), (5, 0), (5, 1), (1, 1), (0, 0)])
def test_more_failed_prompts_than_the_baseline_fail_it(monkeypatch, kind, current, old):
    # Defaults: five cold prompts and min_samples 5. Measured or not, comparable rate or not.
    baseline, run = runs(monkeypatch, *[plan(settings={"cold_repeats": 5}, limits={"min_samples": 5})] * 2)
    fail_cold(run, 2048, current, kind)
    fail_cold(baseline, 2048, old, kind)
    assert {r.workload["prefill_exclusion"] for r in run.requests if r.scenario == "prefill_cold_2048"
            and r.workload["prefill_exclusion"]} <= {"context_rejected" if kind == "context_rejection" else "failed"}
    result = compare_baseline(run, baseline)
    row = prefill_rows(result).get(("prefill_cold_2048", "prefill_server_failures"))
    if current > old:
        assert row["status"] == "fail" and len(row["evidence_ids"]) == current
        assert (row["current"], row["baseline"]) == (f"{current} of 5", f"{old} of 5")
        assert row["reason"].endswith(f"at 2,048 tokens; the baseline had {old or 'none'}.")
        assert result.baseline["status"] == "fail"
    else:
        assert row is None and result.baseline["status"] != "fail"
    if current == old == 0:
        assert result.baseline["status"] == "pass"


class FailingLongPrompts(SimEndpoint):
    """Answers HTTP 503 to the chosen long (2,048-token) prompts, in order of arrival."""
    def __init__(self, fail, **kwargs):
        self.fail, self.long_seen = fail, 0
        super().__init__(response_delay=self._choose, **kwargs)

    def _choose(self, payload):
        self.mode = "healthy"
        if len(payload["messages"][-1]["content"]) > 6000:
            self.long_seen += 1
            if self.fail(self.long_seen):
                self.mode = "http_error"
        return 0


@pytest.mark.parametrize(("fail", "failed"), [(lambda n: True, 5), (lambda n: n in (2, 3), 2)])
def test_http_errors_on_long_prompts_fail_the_baseline_end_to_end(monkeypatch, fail, failed):
    settings = {"input_tokens": [1024, 2048], "cold_repeats": 5}

    async def scenario():
        reports = []
        for endpoint in (SimEndpoint(timings=LLAMACPP), FailingLongPrompts(fail, timings=LLAMACPP)):
            with endpoint:
                reports.append(await run_suite(config(endpoint, checks=["prefill"], prefill=settings,
                                                      limits={"min_samples": 5})))
        return reports
    baseline, current = run_virtual(monkeypatch, scenario(), exporter=True)
    assert lengths(current)[2048]["conditions"]["cold"]["excluded"] == {"failed": failed}
    result = compare_baseline(current, baseline)
    row = prefill_rows(result)[("prefill_cold_2048", "prefill_server_failures")]
    assert row["status"] == "fail" and row["reason"] == (
        f"{failed} of 5 cold prompts failed with HTTP or connection errors at 2,048 tokens; the baseline had none.")
    assert result.baseline["status"] == "fail" and result.overall == "fail"


def test_timeouts_under_a_shorter_request_timeout_are_inconclusive(monkeypatch):
    baseline, current = runs(monkeypatch, *[plan(settings={"cold_repeats": 5}, limits={"min_samples": 5})] * 2)
    current.requests[:] = [r.model_copy(update={"request_timeout_seconds": 1}) for r in current.requests]
    time_out(current, 2048, 1)
    result = compare_baseline(current, baseline)
    row = prefill_rows(result)[("prefill_cold_2048", "prefill_server_failures")]
    assert (row["status"], row["reason"]) == ("inconclusive", "The current request timeout 1 s is shorter than the baseline's 3 s.")
    assert result.baseline["status"] != "fail"


def test_a_missing_timing_frame_keeps_the_first_answer_comparable(monkeypatch):
    baseline, current = runs(monkeypatch, plan(), plan())
    cold = [i for i, r in enumerate(current.requests) if r.scenario == "prefill_cold_1024"]
    for position, index in enumerate(cold):
        # 5.5 -> 50.5 ms; the first response lost its timings frame, its usage counts remain.
        current.requests[index] = reclassify(current.requests[index], first_output_ms=50.5,
                                             **({"prefill": None} if position == 0 else {}))
    assert current.requests[cold[0]].workload["prefill_cache"] == "uncached"
    row = {r["metric"]: r for r in compare_baseline(current, baseline).baseline["targets"][0]["comparisons"]
           if r["scenario"] == "prefill_cold_1024"}
    assert row["prefill_tokens_per_second"]["status"] == "pass"
    assert row["first_output_ms"]["status"] == "fail" and not row["first_output_ms"]["warnings"]


def test_missing_usage_counts_leave_work_unverified_not_changed(monkeypatch):
    baseline, current = runs(monkeypatch, plan(), plan())
    index = next(i for i, r in enumerate(current.requests) if r.scenario == "prefill_cold_1024")
    current.requests[index] = reclassify(current.requests[index], input_tokens=None, cached_prompt_tokens=None)
    row = {r["metric"]: r for r in compare_baseline(current, baseline).baseline["targets"][0]["comparisons"]
           if r["scenario"] == "prefill_cold_1024"}
    codes = {w["code"] for w in row["first_output_ms"]["warnings"]}
    assert row["first_output_ms"]["status"] == "inconclusive"
    assert "work_evidence_missing" in codes and "input_work_changed" not in codes


@pytest.mark.realtime(reason="executes the run view in a Node subprocess")
def test_an_unverified_repeat_is_labelled_by_what_was_sent(monkeypatch):
    report, = runs(monkeypatch, plan(settings={"input_tokens": [1024]}))
    index = next(i for i, r in enumerate(report.requests) if r.scenario == "prefill_cache_hit_1024")
    report.requests[index] = reclassify(report.requests[index], prefill=None, cached_prompt_tokens=None)
    restate(report, 1024)
    hit = lengths(report)[1024]["conditions"]["cache_hit"]
    assert hit["label"] == "Exact repeat · cache unverified"
    assert hit["first_output_text"] == ("First answer over 1 exact repeats; 0 with cache counts confirming reuse; "
                                        "cache-hit timing is never compared.")
    _, lines = terminal_lines(report)
    assert any(line.startswith("Exact repeat · cache unverified · 1,024 tokens: Unavailable") for _, line in lines)
    assert (1, hit["first_output_text"]) in lines
    run_render_checks(r'''
const measured=%s,html=renderCheck(measured,report([measured]));
assert.match(html,/<td>Exact repeat · cache unverified<\/td><td>Unavailable/);
assert.ok(html.includes(%s));
''' % (json.dumps(check(report, "prefill").model_dump(mode="json")), json.dumps(hit["first_output_text"])))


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
        (1, "First answer over 3 unique prompts; 3 with cache counts confirming a cold prompt are compared with a baseline."),
        (0, "Cache hit · 1,024 tokens: 1 of 1 samples · input 1,054 tokens (new 1 / cached 1,053) · first answer 5.5 ms "
            "· llama.cpp timings · per request"),
        (1, "Engine rate on the repeat: 20,000 tok/s; prompt time 0.1 ms."),
        (1, "First answer over 1 exact repeats; 1 with cache counts confirming reuse; cache-hit timing is never compared."),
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
    assert lines[:2] == [
        (0, "Unique prompt · cache unverified · 1,024 tokens: Unavailable · no engine timing in 3 of 3 · first answer 5.5 ms"),
        (1, "First answer over 3 unique prompts; 0 with cache counts confirming a cold prompt are compared with a baseline.")]
    assert check(missing, "prefill").metrics["prefill"]["engine_source"] is None
    assert lines[-1] == (0, "Definition prefill-v1 · Engine Not identified · version not reported")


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
assert.match(unavailable,/<td>Unique prompt · cache unverified<\/td><td>Unavailable<button/);
assert.match(unavailable,/<td>5\.5 ms<button[^>]*aria-label="About Time to first answer · Unique prompt · cache unverified · 1,024 tokens"/);
assert.ok(unavailable.includes(%s));
assert.ok(html.includes(%s));
assert.doesNotMatch(unavailable,/llama\.cpp timings|Build /);
assert.match(html,/<td>Cold<\/td>.*1,023 \/ 31<button[^>]*aria-label="About Cached tokens"/);
assert.match(html,/llama\.cpp timings · per request/);
assert.match(unavailable,/no engine timing in 3 of 3/);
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
    run_render_checks(r'''
const checks=%s,labels=%s;
checks.forEach((check,i)=>assert.ok(renderCheck(check,report([check])).includes(`${labels[i]} · not reported`),labels[i]));
''' % (checks, json.dumps(labels)))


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
