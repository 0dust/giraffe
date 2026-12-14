"""Saved-run prefill comparisons require comparable work and observed outcomes."""

import pytest

from giraffe.reporting import compare_baseline, comparison_summary
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_prefill import (LLAMACPP, check, config, drop_length, fail_cold, lengths, plan, prefill_rows,
                                reclassify, restate, runs)
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def test_context_rejection_does_not_make_unsent_baseline_prompts_successes(monkeypatch):
    long_seen = 0

    def delay(payload):
        nonlocal long_seen
        if len(payload["messages"][-1]["content"]) > 6000:
            long_seen += 1
            if long_seen <= 2:
                return 6
        return 0

    async def scenario():
        reports = []
        for endpoint in (SimEndpoint(timings={**LLAMACPP, "context": 1500}),
                         SimEndpoint(timings=LLAMACPP, response_delay=delay)):
            with endpoint:
                reports.append(await run_suite(config(
                    endpoint, checks=["prefill"], limits={"min_samples": 5},
                    prefill={"input_tokens": [1024, 2048], "cold_repeats": 5},
                )))
        return [type(report).model_validate_json(report.model_dump_json()) for report in reports]

    baseline, current = run_virtual(monkeypatch, scenario(), exporter=True)
    result = compare_baseline(current, baseline)
    rows = prefill_rows(result)
    assert rows["prefill_cold_1024", "prefill_tokens_per_second"]["status"] == "pass"
    failures = rows["prefill_cold_2048", "prefill_server_failures"]
    assert failures["status"] == "inconclusive"
    assert (failures["current"], failures["baseline"]) == ("2 of 5", "1 of 1")
    assert (failures["current_samples"], failures["baseline_samples"]) == (5, 1)
    assert rows["prefill_cold_2048", "error_rate"]["status"] == "inconclusive"
    assert result.baseline["status"] != "fail"


@pytest.mark.parametrize(("kind", "metric"), [
    ("timeout", "prefill_server_failures"), ("http_503", "error_rate"),
])
@pytest.mark.parametrize(("failures", "expected"), [(1, "inconclusive"), (5, "fail")])
def test_regression_can_exceed_the_missing_outcomes_bound(monkeypatch, kind, metric, failures, expected):
    baseline, current = runs(monkeypatch, *[plan(settings={"cold_repeats": 5}, limits={"min_samples": 4})] * 2)
    dropped = next(r for r in baseline.requests if r.scenario == "prefill_cold_2048")
    baseline.requests.remove(dropped)
    restate(baseline, 2048)
    fail_cold(current, 2048, failures, kind)

    result = compare_baseline(current, baseline)
    row = prefill_rows(result)["prefill_cold_2048", metric]
    assert row["status"] == expected
    assert (row["current_samples"], row["baseline_samples"]) == (5, 4)
    if kind == "timeout":
        assert (row["current"], row["baseline"]) == (f"{failures} of 5", "0 of 4")
    else:
        assert (row["current"], row["baseline"]) == (failures / 5, 0)
    assert (result.baseline["status"] == "fail") == (expected == "fail")


@pytest.mark.parametrize("perturbation", ["missing_rate", "zero_duration", "source", "definition", "input_work"])
def test_invalid_or_incompatible_saved_timings_do_not_produce_a_delta(monkeypatch, perturbation):
    baseline, current = runs(monkeypatch, plan(), plan())
    condition = "prefill_cold_1024"
    original = prefill_rows(compare_baseline(current, baseline))[condition, "prefill_tokens_per_second"]
    assert original["status"] == "pass" and original["observed_change"] == pytest.approx(0)
    for index, record in enumerate(current.requests):
        if record.scenario != condition:
            continue
        if perturbation == "input_work":
            evidence = record.prefill.model_copy(update={
                "processed_tokens": 1126, "cached_tokens": 0,
                "duration_ms": 112.6, "reported_tokens_per_second": 10_000,
            })
            current.requests[index] = reclassify(
                record, input_tokens=1126, cached_prompt_tokens=0, prefill=evidence,
            )
        else:
            update = {
                "missing_rate": {"prefill": None},
                "zero_duration": {"prefill": record.prefill.model_copy(update={"duration_ms": 0})},
                "source": {"prefill": record.prefill.model_copy(update={"source": None})},
                "definition": {"workload": {**record.workload, "prefill_definition": "prefill-v2"}},
            }[perturbation]
            current.requests[index] = record.model_copy(update=update)
    current = type(current).model_validate_json(current.model_dump_json())
    result = compare_baseline(current, baseline)
    rows = prefill_rows(result)
    rate = rows[condition, "prefill_tokens_per_second"]
    assert rate["status"] == "inconclusive"
    assert not {"observed_delta", "observed_change", "worsening_interval_95", "worsening"} & rate.keys()
    assert rate["baseline_samples"] == original["baseline_samples"]
    assert rate["current_samples"] == (original["current_samples"] if perturbation == "input_work" else 0)
    assert rows[condition, "first_output_ms"]["status"] == "inconclusive"
    display = next(
        row for row in comparison_summary(result)["rows"]
        if row["metric"] == rate["metric"] and "1,024 tokens" in row["scope"]
    )
    assert display["change"] == ("Not comparable" if perturbation == "input_work" else "Not recorded")


def test_client_timing_version_change_keeps_twenty_engine_rate_samples_comparable(monkeypatch):
    baseline, current = runs(monkeypatch, *[plan(settings={"input_tokens": [1024], "cold_repeats": 20})] * 2)
    baseline.manifest["timing_measurement_version"] = current.manifest["timing_measurement_version"] - 1

    result = compare_baseline(current, baseline)
    rows = prefill_rows(result)
    rate = rows["prefill_cold_1024", "prefill_tokens_per_second"]
    assert (rate["status"], rate["current_samples"], rate["baseline_samples"]) == ("pass", 20, 20)
    first = rows["prefill_cold_1024", "first_output_ms"]
    assert first["status"] == "inconclusive"
    assert "timing_version" in {warning["code"] for warning in first["warnings"]}
    assert "observed_change" not in first


@pytest.mark.parametrize("changed", ["baseline", "both"])
def test_missing_configured_length_cannot_be_hidden_by_passing_sibling(monkeypatch, changed):
    baseline, current = runs(monkeypatch, plan(), plan())
    for report in ((baseline, current) if changed == "both" else (baseline,)):
        check(report, "prefill").metrics["prefill"]["lengths"].pop()

    result = compare_baseline(current, baseline)
    rows = prefill_rows(result)
    assert rows["prefill_cold_1024", "prefill_tokens_per_second"]["status"] == "pass"
    assert rows["prefill_cold_2048", "prefill_evidence_missing"]["status"] == "inconclusive"
    assert result.baseline["status"] == "inconclusive"
    assert comparison_summary(result)["rows"][0]["metric"] == "prefill_evidence_missing"

    if changed == "baseline":
        fail_cold(current, 2048, 3, "timeout")
        result = compare_baseline(current, baseline)
        rows = prefill_rows(result)
        assert rows["prefill_cold_2048", "prefill_server_failures"]["status"] == "fail"
        assert result.baseline["status"] == "fail"


def test_malformed_optional_prefill_does_not_block_comparable_first_answer(monkeypatch):
    baseline, current = runs(monkeypatch, *[plan(checks=["prefill", "first_output"], samples=5)] * 2)
    check(baseline, "prefill").metrics["prefill"]["lengths"].pop()

    result = compare_baseline(current, baseline)
    assert prefill_rows(result)["prefill_cold_2048", "prefill_evidence_missing"]["status"] == "inconclusive"
    assert result.baseline["status"] == "pass"


@pytest.mark.parametrize("state", [None, "unavailable"])
def test_missing_or_contradictory_cold_state_withholds_a_planned_length(monkeypatch, state):
    baseline, current = runs(monkeypatch, plan(), plan())
    for report in (baseline, current):
        cold = lengths(report)[2048]["conditions"]["cold"]
        cold.update(state=state, n=0)

    result = compare_baseline(current, baseline)
    rows = prefill_rows(result)
    assert rows["prefill_cold_1024", "prefill_tokens_per_second"]["status"] == "pass"
    assert rows["prefill_cold_2048", "prefill_evidence_missing"]["status"] == "inconclusive"
    assert result.baseline["status"] == "inconclusive"


@pytest.mark.parametrize("mixed", [False, True])
def test_missing_saved_prefill_checks_do_not_compare_orphaned_requests(monkeypatch, mixed):
    checks = ["prefill", "first_output"] if mixed else ["prefill"]
    baseline, current = runs(monkeypatch, *[plan(checks=checks, samples=5)] * 2)
    for report in (baseline, current):
        report.checks.remove(check(report, "prefill"))
    for record in current.requests:
        if record.scenario.startswith("prefill"):
            record.first_output_ms *= 10
    assert any(r.scenario.startswith("prefill_cache_hit") for r in current.requests)

    result = compare_baseline(reloaded(current), reloaded(baseline))
    assert set(prefill_rows(result)) == {("prefill", "prefill_evidence_missing")}
    assert result.baseline["status"] == ("pass" if mixed else "inconclusive")
    if mixed:
        assert any(row["check"] == "first_output" and row["metric"] == "first_output_ms" and row["status"] == "pass"
                   for row in result.baseline["targets"][0]["comparisons"])


def reloaded(report):
    return type(report).model_validate_json(report.model_dump_json())


@pytest.mark.parametrize("side", ["baseline", "current"])
@pytest.mark.parametrize("damage", ["absent", "partial", "duplicate", "bad_count", "missing_count"])
def test_missing_or_inconsistent_cold_requests_cannot_pass(monkeypatch, side, damage):
    baseline, current = runs(monkeypatch, *[plan(settings={"cold_repeats": 5}, limits={"min_samples": 3})] * 2)
    condition = "prefill_cold_2048"
    report = baseline if side == "baseline" else current
    cold = lengths(report)[2048]["conditions"]["cold"]
    indexes = [i for i, record in enumerate(report.requests) if record.scenario == condition]
    assert cold["n"] == len(indexes) == 5
    assert prefill_rows(compare_baseline(current, baseline))[condition, "prefill_tokens_per_second"]["status"] == "pass"
    if damage == "absent":
        report.requests = [record for record in report.requests if record.scenario != condition]
    elif damage == "partial":
        report.requests.pop(indexes[0])
    elif damage == "duplicate":
        report.requests[indexes[0]] = report.requests[indexes[1]]
    else:
        cold["n"] = 555 if damage == "bad_count" else None

    result = compare_baseline(reloaded(current), reloaded(baseline))
    rows = prefill_rows(result)
    assert rows["prefill_cold_1024", "prefill_tokens_per_second"]["status"] == "pass"
    assert rows[condition, "prefill_evidence_missing"]["status"] == "inconclusive"
    assert not any(row["status"] == "pass" for (scenario, _), row in rows.items() if scenario == condition)
    assert result.baseline["status"] == "inconclusive"


@pytest.mark.parametrize(("kind", "metric"), [
    ("timeout", "prefill_server_failures"), ("http_503", "error_rate"),
])
def test_missing_saved_cold_request_keeps_independent_failure_evidence(monkeypatch, kind, metric):
    baseline, current = runs(monkeypatch, *[plan(settings={"cold_repeats": 5}, limits={"min_samples": 4})] * 2)
    baseline.requests.remove(next(r for r in baseline.requests if r.scenario == "prefill_cold_2048"))
    fail_cold(current, 2048, 5, kind)

    result = compare_baseline(reloaded(current), reloaded(baseline))
    rows = prefill_rows(result)
    assert rows["prefill_cold_2048", "prefill_evidence_missing"]["status"] == "inconclusive"
    assert rows["prefill_cold_2048", metric]["status"] == "fail"
    assert result.baseline["status"] == "fail"


@pytest.mark.parametrize("damage", ["input_count", "timing"])
def test_skipped_length_requires_qualified_baseline_window_evidence(monkeypatch, damage):
    settings = {"input_tokens": [1024]}
    width = 5 if damage == "input_count" else 4
    baseline, current = runs(monkeypatch, *[plan(settings=settings, timings={**LLAMACPP, "chars_per_token": width})] * 2)
    drop_length(current, 1024, "window_exceeded", "Prompt was skipped.", "reported")
    lengths(current)[1024]["window"] = 900
    lengths(baseline)[1024].update(window_source="reported", window=8192)
    key = "prefill_cold_1024", "prefill_length_supported"
    original = prefill_rows(compare_baseline(current, baseline))[key]
    if damage == "input_count":
        assert original["status"] == "inconclusive"
        assert "still fits" in original["reason"]
        lengths(baseline)[1024]["conditions"]["cold"]["input_tokens_median"] = 1054
    else:
        assert original["status"] == "fail"
        for record in baseline.requests:
            if record.scenario == "prefill_cold_1024":
                record.prefill = None

    result = compare_baseline(reloaded(current), reloaded(baseline))
    row = prefill_rows(result)[key]
    assert row["status"] == "inconclusive"
    assert result.baseline["status"] == "inconclusive"


def test_duplicate_saved_failure_cannot_establish_a_regression(monkeypatch):
    baseline, current = runs(monkeypatch, *[plan(settings={"cold_repeats": 5}, limits={"min_samples": 4})] * 2)
    condition = "prefill_cold_2048"
    fail_cold(current, 2048, 1, "timeout")
    baseline.requests[:] = [r for r in baseline.requests if r.scenario != condition
                            or r.id == lengths(baseline)[2048]["conditions"]["cold"]["request_ids"][0]]
    indexes = [i for i, record in enumerate(current.requests) if record.scenario == condition]
    for index in indexes[1:]:
        current.requests[index] = current.requests[indexes[0]]

    result = compare_baseline(reloaded(current), reloaded(baseline))
    rows = prefill_rows(result)
    assert rows[condition, "prefill_evidence_missing"]["status"] == "inconclusive"
    assert (condition, "prefill_server_failures") not in rows
    assert result.baseline["status"] == "inconclusive"
