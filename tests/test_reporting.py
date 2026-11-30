import json
import re
from pathlib import Path

import pytest

from giraffe.models import CheckResult, RequestRecord, RunConfig, RunReport, Target, check_title
from giraffe.reporting import _compare_metric, compare_baseline, write_report


def make_report(run_id: str = "current", *, latency: float = 100, count: int = 8) -> RunReport:
    config = RunConfig(targets=[Target(name="local", url="http://localhost:8000", model="test")])
    records = [RequestRecord(
        id=f"{run_id}-{index}", target="local", fixture_id="arithmetic-v1", scenario="warm",
        check_ids=["serving", "correctness"], started_at="2026-10-04T10:00:00Z",
        status="completed", http_status=200, elapsed_ms=latency, first_output_ms=latency / 2,
        last_output_ms=latency, answer_chunks=2, answer_reads=2, first_read_answer_chars=1,
        first_read_output_tokens=5, last_read_output_tokens=10,
        max_stream_gap_ms=latency / 10, output_tokens=10, output_chars=2, output="42",
        reasoning="computed", reasoning_tokens=1, stream_terminated=True, finish_reason="stop", valid=True,
        score=True, score_message="Exact answer matched", input_chars=30, requested_max_tokens=128,
    ) for index in range(count)]
    return RunReport(
        run_id=run_id, started_at="2026-10-04T10:00:00Z", finished_at="2026-10-04T10:00:01Z",
        overall="pass", manifest={"config": config.model_dump(),
                                  "fixture_pack": {"version": "0.1.0", "custom": None,
                                                   "workload_fixture_sha256": "a" * 64},
                                  "run_location": {"hostname": "laptop", "system": "Darwin"},
                                  "load_shape": {"levels": [1, 2, 4]}},
        checks=[CheckResult(id="correctness", target="local", title="Known-answer correctness",
                            status="pass", summary="All answers matched")], requests=records,
    )


def baseline_check(report: RunReport) -> CheckResult:
    return next(check for check in report.checks if check.id == "baseline")


@pytest.mark.parametrize("comparison_status", ["pass", "fail", "inconclusive"])
def test_comparison_summary_keeps_absolute_failure_separate_from_recorded_verdict(comparison_status):
    from giraffe.reporting import _render, comparison_summary
    from giraffe.web import _api_report

    report = make_report()
    report.checks[0].status = "fail"
    report.overall = "fail"
    report.baseline = {
        "run_id": "reference-run", "status": comparison_status,
        "source_started_at": "2026-10-24T12:00:00Z", "source_outcome": "pass",
        "acceptance": {"baseline": "fail", "current": "fail"},
        "targets": [{"target": "local", "comparisons": [{
            "check": "correctness", "scenario": "warm", "metric": "latency_ms",
            "aggregation": "median", "baseline": 222.6, "current": 288.4,
            "observed_delta": 65.8, "observed_change": 29.5597, "change_unit": "percent",
            "baseline_samples": 6, "current_samples": 6, "status": comparison_status,
            "reason": "Sample variation crosses the configured regression threshold.",
        }]}],
    }
    before = report.model_dump(mode="json")
    summary = comparison_summary(report)
    assert summary["current_acceptance"] == "fail"
    assert summary["comparison_status"] == comparison_status
    assert summary["reference"] == {
        "name": "reference-run", "run_id": "reference-run",
        "started_at": "2026-10-24T12:00:00Z", "finished_at": None, "acceptance": "fail",
    }
    row = summary["rows"][0]
    assert row["baseline"] == "222.6 ms" and row["current"] == "288.4 ms"
    assert row["change"] == "+29.6%"
    assert row["samples"] == "Baseline n=6 · Current n=6"
    assert row["scope"] == "local · Answer correctness · Warm-up"
    assert row["status"] == comparison_status
    assert row["evidence_section"] == "timing"
    assert "Sample variation" in row["reason"]
    assert _api_report(report)["comparison_summary"] == summary
    assert report.model_dump(mode="json") == before
    html = _render(report)
    top = html[html.index('class="comparison-summary"'):html.index('<div id="html-results"')]
    assert "Current acceptance:" in top and "Baseline comparison:" in top
    assert "222.6 ms" in top and "288.4 ms" in top and "+29.6%" in top
    assert "Oct 24, 2026, 12:00 UTC" in top and "Reference acceptance: fail" in top
    assert "Saving a reference does not approve its acceptance result." in top


def test_comparison_summary_absent_incompatible_and_legacy_evidence_remain_explicit():
    from giraffe.reporting import _render, comparison_summary

    report = make_report()
    assert comparison_summary(report) == {
        "current_acceptance": "pass", "comparison_status": "absent", "reference": None,
        "reason": "No baseline selected.", "rows": [], "total_rows": 0, "omitted_rows": 0,
    }
    assert "No baseline selected." in _render(report)
    report.baseline = {"run_id": "old", "status": "inconclusive", "source_outcome": "pass",
                       "targets": [{"target": "local", "reasons": ["Workloads differ."],
                                    "comparisons": []}]}
    summary = comparison_summary(report)
    assert summary["reference"]["acceptance"] is None
    assert summary["reference"]["started_at"] is None
    assert "cannot confirm or rule out a regression" in summary["reason"]
    assert "Workloads differ." in summary["rows"][0]["reason"]
    assert summary["rows"][0]["baseline"] == "Not recorded"
    assert summary["rows"][0]["change"] == "Not recorded"
    assert summary["rows"][0]["samples"] == "Baseline samples not recorded · Current samples not recorded"
    report.baseline["targets"][0]["comparisons"] = [{
        "metric": "latency_ms", "status": "inconclusive", "baseline": 0, "current": 10,
        "baseline_samples": 0, "reason": "Needs more samples.",
    }]
    row = comparison_summary(report)["rows"][0]
    assert row["baseline"] == "0.0 ms" and row["current"] == "10.0 ms"
    assert row["change"] == "+10 ms · from zero"
    assert row["samples"] == "Baseline n=0 · Current samples not recorded"


@pytest.mark.parametrize("metric,before,after,change,change_html", [
    ("correctness_rate", 1.0, 0.0, "-100 percentage points", "-100.0 pp"),
    ("latency_ms", 200, 260, "+30%", "+30.0%"),
    ("latency_ms", 200, 259, "+29.5%", "+29.5%"),
    ("latency_ms", None, None, "Not recorded", "Not recorded"),
    ("latency_ms", 200, 200, "No change", "+0.0%"),
])
def test_comparison_summary_legacy_change_matches_each_table(metric, before, after, change, change_html):
    from giraffe.reporting import comparison_summary

    report = make_report()
    report.baseline = {"run_id": "old", "status": "inconclusive", "targets": [{
        "target": "local", "comparisons": [{"metric": metric, "baseline": before,
            "current": after, "status": "inconclusive"}],
    }]}
    row = comparison_summary(report)["rows"][0]
    assert row["change"] == change
    assert row["change_html"] == change_html


def test_comparison_summary_deduplicates_scopes_and_prefers_recorded_values():
    from giraffe.reporting import comparison_summary

    report = make_report()
    report.baseline = {"run_id": "old", "status": "inconclusive", "targets": [{
        "target": "local", "comparisons": [{"metric": "correctness_rate", "status": "inconclusive"}]
        + [{"metric": "latency_ms", "baseline": 200, "current": 260,
            "scenario": scope, "status": "inconclusive"} for scope in ("warm", "cold", "other")],
    }]}
    summary = comparison_summary(report)
    assert summary["total_rows"] == 4 and summary["omitted_rows"] == 2
    assert len(summary["rows"]) == 2
    assert summary["rows"][0]["metric"] == "latency_ms"
    assert summary["rows"][0]["other_scopes"] == 2
    report.baseline["targets"][0]["comparisons"].pop(0)
    summary = comparison_summary(report)
    assert len(summary["rows"]) == 1 and summary["rows"][0]["other_scopes"] == 2
    for row in report.baseline["targets"][0]["comparisons"]:
        row["current"] = row["baseline"]
    report.baseline["targets"][0]["comparisons"].insert(0, {
        "metric": "correctness_rate", "status": "inconclusive",
    })
    assert comparison_summary(report)["rows"][0]["metric"] == "latency_ms"


@pytest.mark.parametrize("qualification", [None, "unverified"])
def test_comparison_summary_does_not_claim_a_policy_change_without_baseline_evidence(
    qualification, tmp_path, capsys,
):
    from giraffe.cli import _print_result
    from giraffe.reporting import _baseline_summary_html, comparison_summary
    from giraffe.web import _api_report
    from tests.test_gateway_policy import configuration

    current, previous = make_report(count=0), make_report("baseline", count=0)
    for report in (current, previous):
        report.manifest["config"] = configuration().model_dump(mode="json")
    previous.checks = []
    current.checks = [CheckResult(
        id="gateway_policy", target="proxy", title="Gateway policy", required=True,
        status="blocked" if qualification is None else "inconclusive",
        summary="No qualified policy evidence was collected.",
        metrics={} if qualification is None else {"gateway_policy": {
            "qualification": qualification, "settings": configuration().gateway_policy.model_dump(mode="json"),
            "users": [], "interpretation": "No qualified policy evidence was collected.",
        }},
    )]
    compared = compare_baseline(current, previous)
    recorded = compared.baseline["targets"][0]["comparisons"][0]
    assert recorded["metric"] == "policy_acceptance"
    assert recorded["baseline"] is None and recorded["current"] == qualification
    assert recorded["status"] == "inconclusive"
    before = compared.model_dump(mode="json")
    summary = comparison_summary(compared)
    row = summary["rows"][0]
    assert row["baseline"] == "Not recorded"
    assert row["change"] == row["change_html"] == "Not comparable"
    assert row["status"] == "inconclusive"
    assert _api_report(compared)["comparison_summary"] == summary
    html = _baseline_summary_html(compared)
    assert "<dt>Observed change</dt><dd>Not comparable</dd>" in html
    _print_result(compared, tmp_path / "report.json", None, {})
    output = capsys.readouterr().out
    assert "(Not comparable); Inconclusive" in " ".join(output.split())
    assert "Same qualification" not in output and "Qualification changed" not in output
    assert compared.model_dump(mode="json") == before


def test_comparison_summary_preserves_distinct_target_incompatibility_reasons():
    from giraffe.reporting import _baseline_summary_html, comparison_summary
    from giraffe.web import _api_report

    current, previous = make_report(count=0), make_report("baseline", count=0)
    for report in (current, previous):
        report.manifest["config"]["targets"].append(
            Target(name="other", url="http://localhost:8001", model="test").model_dump(mode="json")
        )
    previous.manifest["config"]["targets"][0]["model"] = "other-model"
    previous.manifest["config"]["targets"][1]["url"] = "http://another-endpoint"
    compared = compare_baseline(current, previous)
    summary = comparison_summary(compared)
    rows = {row["target"]: row for row in summary["rows"]}
    assert rows.keys() == {"local", "other"}
    assert "Target model differs or is unknown." in rows["local"]["reason"]
    assert "Target url differs or is unknown." in rows["other"]["reason"]
    assert all(not row.get("other_scopes") for row in rows.values())
    assert summary["total_rows"] == 2 and summary["omitted_rows"] == 0
    assert _api_report(compared)["comparison_summary"] == summary
    html = _baseline_summary_html(compared)
    assert all(row["reason"] in html for row in rows.values())


@pytest.mark.parametrize("same_scope", [False, True])
@pytest.mark.parametrize("difference", [
    {"baseline_samples": 60}, {"current_samples": 60}, {"sample_basis": "dispatched"},
    {"reason": "Input workload differs."},
    {"warnings": [{"code": "client_delayed", "message": "Client delay affected this scope."}]},
    {"current": 260.02}, {"threshold": 10},
    {"worsening_interval_95": [5, 35]},
    {"timing_quality": {"current": {"status": "client_delayed", "affected_requests": 1}}},
])
def test_comparison_summary_does_not_merge_different_recorded_evidence(same_scope, difference):
    from giraffe.reporting import _render, comparison_summary

    original = {
        "check": "correctness", "scenario": "warm", "metric": "latency_ms",
        "aggregation": "median", "baseline": 200, "current": 260.01,
        "status": "inconclusive", "reason": "Timing interpretation is limited.",
        "baseline_samples": 6, "current_samples": 6, "threshold": 20,
        "worsening_interval_95": [10, 40],
        "warnings": [{"code": "input_work_changed", "message": "Input workload differs."}],
    }
    different = {**original, "scenario": "warm" if same_scope else "cold", **difference}
    report = make_report()
    report.baseline = {"run_id": "old", "status": "inconclusive", "targets": [{
        "target": "local", "comparisons": [original, different],
    }]}
    before = report.model_dump(mode="json")
    summary = comparison_summary(report)
    assert len(summary["rows"]) == 2
    assert summary["total_rows"] == 2 and summary["omitted_rows"] == 0
    assert {row["evidence_id"] for row in summary["rows"]} == {
        "comparison-metric-0-0", "comparison-metric-0-1",
    }
    assert all(not row.get("other_scopes") for row in summary["rows"])
    html = _render(report)
    for row in summary["rows"]:
        assert f'href="#{row["evidence_id"]}"' in html
        assert html.count(f'id="{row["evidence_id"]}"') == 1
    assert report.model_dump(mode="json") == before


@pytest.mark.parametrize("value,expected", [
    (None, "Date not recorded"),
    ("2026-10-04T10:00:00.123456Z", "Oct 4, 2026, 10:00 UTC"),
    ("2026-10-04T10:00:00.123456", "Oct 4, 2026, 10:00"),
    ("<unrecorded>", "&lt;unrecorded&gt;"),
])
def test_comparison_summary_human_date(value, expected):
    from giraffe.reporting import _summary_when

    assert _summary_when(value) == expected


@pytest.mark.parametrize("row,expected", [
    ({"metric": "attribution_outcome", "baseline": "admitted", "current": "admitted", "status": "pass"}, "Same outcome"),
    ({"metric": "policy_acceptance", "check": "gateway_access", "baseline": "admitted", "current": "rejected", "status": "fail"}, "Outcome changed"),
    ({"metric": "attribution_outcome", "status": "inconclusive"}, "Not comparable"),
    ({"metric": "policy_acceptance", "baseline": "pass", "current": "pass"}, "Same qualification"),
    ({"metric": "policy_acceptance", "baseline": "pass", "current": "fail"}, "Qualification changed"),
    ({"metric": "latency_ms", "baseline": "unknown", "current": 10}, "Not recorded"),
    ({"metric": "latency_ms", "observed_change": 1234.05}, "+1,234.1%"),
    ({"metric": "latency_ms", "observed_change": -100}, "-100%"),
    ({"metric": "latency_ms", "baseline": 0, "current": 2000.25}, "+2,000.3 ms · from zero"),
    ({"metric": "other", "baseline": 0, "current": 2000.25}, "+2,000.3 · from zero"),
])
def test_comparison_summary_change_formats_outcomes_and_observed_values(row, expected):
    from giraffe.reporting import _summary_change

    assert _summary_change(row) == expected


@pytest.mark.parametrize("before,after,status,expected,expected_html", [
    (None, None, "pass", "Not recorded", "Not recorded"),
    (None, "unverified", "fail", "Not recorded", "Not recorded"),
    ("observed", None, "pass", "Not recorded", "Not recorded"),
    ("observed", "unverified", "inconclusive", "Not comparable", "Not comparable"),
    ("observed", "observed", "pass", "Same qualification", "Same outcome"),
    ("observed", "unverified", "fail", "Qualification changed", "Outcome changed"),
])
def test_comparison_summary_policy_change_uses_the_same_evidence_guard_in_html(
    before, after, status, expected, expected_html,
):
    from giraffe.reporting import _summary_change, _summary_change_html

    row = {"metric": "policy_acceptance", "check": "gateway_policy", "aggregation": "observed",
           "baseline": before, "current": after, "status": status}
    assert _summary_change(row) == expected
    assert _summary_change_html(row) == expected_html


@pytest.mark.parametrize("change,expected,expected_html", [
    ({"observed_change": 30}, "+30%", "+30.0%"),
    ({"observed_change": -25, "change_unit": "percentage_points"},
     "-25 percentage points", "-25.0 pp"),
    ({"observed_delta": 4}, "+4.0", "+4.0"),
])
def test_comparison_summary_policy_guard_preserves_recorded_numeric_changes(change, expected, expected_html):
    from giraffe.reporting import _summary_change, _summary_change_html

    row = {"metric": "policy_acceptance", "check": "gateway_policy", "status": "inconclusive", **change}
    assert _summary_change(row) == expected
    assert _summary_change_html(row) == expected_html


def test_comparison_summary_html_collapses_evidence_and_formats_reference_once():
    from giraffe.reporting import _baseline_summary_html, comparison_summary

    report = make_report()
    absent = _baseline_summary_html(report)
    assert absent.count("No baseline selected") == 1 and "<details" not in absent
    report.baseline = {"run_id": "unique-reference-id", "status": "fail",
        "source_started_at": "2026-10-04T15:30:00.123456+05:30", "targets": [{
            "target": "local", "comparisons": [{"metric": "correctness_rate", "baseline": 1,
                "current": 0, "status": "fail", "scenario": scope} for scope in ("warm", "cold", "other")],
        }]}
    html = _baseline_summary_html(report)
    head, details = html.split('<details class="comparison-summary-details">')
    assert " open" not in html
    assert "Oct 4, 2026, 10:00 UTC" in head
    assert "2026-10-04T" not in html and "123456" not in html
    assert html.count("unique-reference-id") == 1
    assert 'class="comparison-summary-row"' in details and "-100.0 pp" in details
    assert "same result in 2 other scopes" in details
    for text in (comparison_summary(report)["reason"], "Saving a reference does not approve its acceptance result."):
        assert text in details and text not in head


def test_comparison_summary_prioritizes_recorded_failures_and_bounds_the_headline():
    from giraffe.reporting import comparison_summary

    report = make_report()
    report.baseline = {"run_id": "old", "status": "fail", "targets": [{
        "target": "local", "comparisons": [
            {"metric": f"pass-{index}", "status": "pass"} for index in range(8)
        ] + [{"metric": "latency_ms", "status": "fail", "reason": "Slower."},
             {"metric": "correctness_rate", "status": "inconclusive", "reason": "Uncertain."}],
    }]}
    summary = comparison_summary(report)
    assert summary["total_rows"] == 10 and summary["omitted_rows"] == 7
    assert [row["status"] for row in summary["rows"]] == ["fail", "inconclusive", "pass"]


def test_comparison_summary_uses_load_dispatch_counts_and_keeps_unique_evidence_targets():
    from giraffe.reporting import _render, comparison_summary

    report = make_report()
    metric = {"metric": "latency_ms", "check": "correctness", "scenario": "warm",
              "status": "pass", "warnings": [{"message": "Interpretation needs qualification."}]}
    point = {"type": "combinations", "shape": "short_short", "pattern": "concurrent",
             "source": "primary", "level": 2, "rate": None, "bursts": False,
             "status": "pass", "dispatched": 8}
    report.baseline = {"run_id": "old", "status": "fail", "targets": [{
        "target": "local", "comparisons": [metric, metric], "load_test": {
            "status": "fail", "points": [{"baseline": point, "current": {**point, "status": "fail", "dispatched": 6},
                                           "status": "fail", "acceptance_change": "lost", "reason": "Load lost."}],
        },
    }]}
    summary = comparison_summary(report)
    assert summary["total_rows"] == 2
    load, qualified = summary["rows"]
    assert load["samples"] == "Baseline 8 dispatched · Current 6 dispatched"
    assert load["evidence_section"] == "load-acceptance"
    assert load["evidence_id"] == "comparison-load-0-0"
    assert qualified["status"] == "pass" and qualified["verdict"] == "Interpretation limited"
    assert qualified["evidence_id"] == "comparison-metric-0-0"
    html = _render(report)
    assert 'href="#comparison-metric-0-0"' in html
    assert html.count('id="comparison-metric-0-0"') == 1
    assert 'href="#comparison-load-0-0"' in html
    assert html.count('id="comparison-load-0-0"') == 1


@pytest.mark.parametrize("before,after,change,expected", [
    ("pass", "fail", "lost", "Lost"),
    ("fail", "pass", "gained", "Gained"),
])
def test_html_export_summary_preserves_recorded_load_acceptance_changes(tmp_path, before, after, change, expected):
    from giraffe.reporting import comparison_summary

    report = make_report(count=1)
    point = {"type": "combinations", "shape": "short_short", "pattern": "concurrent",
             "source": "primary", "level": 2, "rate": None, "bursts": False, "dispatched": 8}
    report.baseline = {"run_id": "old", "status": after, "targets": [{
        "target": "local", "load_test": {"status": after, "points": [{
            "baseline": {**point, "status": before}, "current": {**point, "status": after},
            "status": after, "acceptance_change": change, "reason": "Recorded load acceptance changed.",
        }]},
    }]}

    assert comparison_summary(report)["rows"][0]["change"] == expected
    _, html_path = write_report(report, tmp_path, html=True)
    html = html_path.read_text()
    summary = html.split('class="comparison-summary"', 1)[1].split('<div id="html-results"', 1)[0]
    assert f'<dt>Observed change</dt><dd>{expected}</dd>' in summary
    assert '<dt>Observed change</dt><dd>Not recorded</dd>' not in summary


def test_comparison_summary_surfaces_changed_latency_and_correctness_among_uncertain_metrics():
    from giraffe.reporting import _render, comparison_summary

    current = make_report(latency=288.4, count=4)
    reference = make_report("reference", latency=222.6, count=4)
    for report in (current, reference):
        report.checks[0].status = "fail"
        report.checks[0].summary = "Answer correctness below the configured requirement."
        report.overall = "fail"
        report.requests[0].score = False
    compared = compare_baseline(current, reference)
    summary = comparison_summary(compared)
    assert summary["current_acceptance"] == "fail"
    assert summary["comparison_status"] == "inconclusive"
    rows = {row["metric"]: row for row in summary["rows"]}
    assert {"latency_ms", "correctness_rate"} <= rows.keys()
    assert rows["latency_ms"]["baseline"] == "222.6 ms"
    assert rows["latency_ms"]["current"] == "288.4 ms"
    assert rows["latency_ms"]["change"] == "+29.6%"
    assert rows["latency_ms"]["status"] == "inconclusive"
    assert rows["correctness_rate"]["baseline"] == rows["correctness_rate"]["current"] == "75.0%"
    assert len(summary["rows"]) == 3
    html = _render(compared)
    top = html.split('class="comparison-summary"', 1)[1].split('<div id="html-results"', 1)[0]
    assert "222.6 ms" in top and "288.4 ms" in top and "75.0%" in top


@pytest.mark.parametrize("include_samples", [True, False])
def test_comparison_api_accepts_legacy_token_only_output_work_without_fabricating_missing_fields(include_samples):
    from giraffe.reporting import _render, comparison_summary
    from giraffe.web import _api_report

    report = make_report()
    work = {"baseline": {"reported_output_tokens_p50": 10},
            "current": {"reported_output_tokens_p50": 12}}
    if include_samples:
        work["baseline"]["reported_token_samples"] = 6
        work["current"]["reported_token_samples"] = 8
    report.baseline = {"run_id": "old", "status": "inconclusive", "targets": [{
        "target": "local", "comparisons": [{"metric": "latency_ms", "check": "load",
            "scenario": "warm", "status": "inconclusive", "output_work": work}],
    }]}
    before = report.model_dump(mode="json")
    api = _api_report(report)
    assert api["comparison_summary"] == comparison_summary(report)
    rows = {row["metric"]: row for row in api["comparison_summary"]["rows"]}
    assert rows["output_tokens"]["baseline"] == "10.0 tokens"
    assert rows["output_tokens"]["current"] == "12.0 tokens"
    assert rows["output_tokens"]["samples"] == ("Baseline n=6 · Current n=8" if include_samples
        else "Baseline samples not recorded · Current samples not recorded")
    assert rows["output_tokens"]["evidence_id"] == "comparison-output-0-0"
    assert rows["output_chars"]["baseline"] == rows["output_chars"]["current"] == "Not recorded"
    assert rows["output_chars"]["evidence_id"] == "comparison-output-0-1"
    html = _render(report)
    assert "10.0 tokens" in html
    assert html.count('id="comparison-output-0-0"') == 1
    assert 'href="#comparison-output-0-0"' in html
    assert report.model_dump(mode="json") == before


@pytest.mark.parametrize("empty_traffic", [False, True])
@pytest.mark.parametrize("empty_output_side", ["baseline", "current"])
def test_comparison_evidence_ids_follow_sources_despite_empty_optional_evidence(empty_traffic, empty_output_side):
    from giraffe.reporting import _render
    from giraffe.web import _api_report

    report = make_report()
    point = {"type": "combinations", "shape": "short_short", "pattern": "concurrent",
             "source": "primary", "level": 2, "rate": None, "bursts": False, "status": "pass"}
    work = {"baseline": {"reported_output_tokens_p50": 10},
            "current": {"reported_output_tokens_p50": 12}}
    work[empty_output_side] = {}
    report.baseline = {"run_id": "old", "status": "fail", "targets": [
        {"target": "other", "comparisons": []},
        {"target": "local", "comparisons": [{"metric": "latency_ms", "check": "load",
            "scenario": "warm", "status": "pass", "output_work": work}],
         "traffic_capacity": {} if empty_traffic else {
             "status": "fail", "baseline_highest_acceptable_rate_rps": 4,
             "current_highest_acceptable_rate_rps": 2, "delta_rps": -2, "reason": "Accepted rate fell.",
         },
         "load_test": {"status": "fail", "points": [
             {"baseline": point, "current": point, "status": "pass", "reason": "Still accepted."},
             {"baseline": {**point, "level": 4}, "current": {**point, "level": 4, "status": "fail"},
              "status": "fail", "reason": "Lost accepted load.", "acceptance_change": "lost"},
         ]}},
    ]}
    before = report.model_dump(mode="json")
    summary = _api_report(report)["comparison_summary"]
    load = next(row for row in summary["rows"] if row["reason"] == "Lost accepted load.")
    assert load["evidence_id"] == "comparison-load-1-1"
    html = _render(report)
    assert 'href="#comparison-load-1-1"' in html and html.count('id="comparison-load-1-1"') == 1
    if not empty_traffic:
        traffic = next(row for row in summary["rows"] if row["reason"] == "Accepted rate fell.")
        assert traffic["evidence_id"] == "comparison-traffic-1"
        assert html.count('id="comparison-traffic-1"') == 1
    else:
        assert all(not row["metric"].endswith("(requests/s)") for row in summary["rows"])
    assert report.model_dump(mode="json") == before


def test_rate_baseline_uses_percentage_point_threshold():
    error = _compare_metric("error_rate", [0.1125] * 200, [0.0] * 200, 2, 20,
                            rate_threshold=5)
    correctness = _compare_metric("correctness_rate", [0.88] * 200, [1.0] * 200, 2, 20,
                                  rate_threshold=5)
    timing = _compare_metric("latency_ms", [120.0] * 200, [100.0] * 200, 2, 20,
                             rate_threshold=5)
    assert error["threshold"] == correctness["threshold"] == 5
    assert error["status"] == correctness["status"] == "fail"
    assert timing["threshold"] == 20


def test_default_rate_threshold_detects_real_request_outcomes():
    baseline = make_report("baseline", count=400)
    current = make_report(count=400)
    for record in current.requests[:45]:
        record.status = "failed"
        record.http_status = 500
        record.valid = False
        record.score = None
    result = compare_baseline(current, baseline)
    rows = [row for target in result.baseline["targets"] for row in target["comparisons"]]
    error = next(row for row in rows if row["metric"] == "error_rate")
    assert error["threshold"] == 5
    assert error["status"] == "fail"

    baseline = make_report("baseline", count=200)
    current = make_report(count=200)
    for record in current.requests[:24]:
        record.score = False
    result = compare_baseline(current, baseline)
    rows = [row for target in result.baseline["targets"] for row in target["comparisons"]]
    correctness = next(row for row in rows if row["metric"] == "correctness_rate")
    assert correctness["threshold"] == 5
    assert correctness["status"] == "fail"


def test_comparison_setting_reasons_include_structured_values_without_changing_text():
    current, previous = make_report(), make_report("baseline")
    current.manifest["config"]["request_timeout_seconds"] = 300
    previous.manifest["config"]["request_timeout_seconds"] = 15
    target = compare_baseline(current, previous).baseline["targets"][0]
    assert "Run setting request_timeout_seconds differs." in target["reasons"]
    detail = next(item for item in target["reason_details"] if item.get("key") == "request_timeout_seconds")
    assert detail == {"code": "setting_differs", "key": "request_timeout_seconds",
                      "baseline": 15, "current": 300,
                      "text": "Run setting request_timeout_seconds differs."}


def dead_endpoint_report():
    from giraffe.models import EvaluationEvidence

    report = make_report(count=8)
    report.overall = "fail"
    report.checks = [CheckResult(id="capacity", target="local", title="Capacity", status="fail",
        summary="Some incoming rates exceeded known-answer, error or timing limits.",
        metrics={"traffic_stages": [], "highest_acceptable_rate_rps": None})]
    for record in report.requests:
        record.status, record.valid, record.http_status = "failed", False, None
        record.error, record.score = "request failed (ConnectError)", None
        record.output, record.reasoning = "", ""
        record.evaluation = EvaluationEvidence(messages=[{"role": "user", "content": "context <notes> " * 2000}],
            scorer="exact", expected="42", expected_provided=True)
    return report


def test_short_baseline_summary_names_sample_gate_for_both_runs():
    result = compare_baseline(make_report(count=1), make_report("baseline", count=1))
    check = baseline_check(result)
    assert check.status == "inconclusive"
    assert "at least 5 measured samples per metric" in check.summary
    assert "both the current and baseline runs" in check.summary


def test_dead_endpoint_headline_and_bounded_html_keep_complete_json(tmp_path):
    report = dead_endpoint_report()
    before = report.model_dump_json()
    json_path, html_path = write_report(report, tmp_path, html=True)
    html = html_path.read_text()
    print(f"dead endpoint HTML bytes: {html_path.stat().st_size}")
    assert "Could not connect to http://localhost:8000 (ConnectError); no checks could run" in html
    assert "highest tested acceptable arrival rate" not in html
    assert html_path.stat().st_size < 60_000
    assert 'href="report.json"' in html
    saved = RunReport.model_validate_json(json_path.read_text())
    assert saved.requests[0].evaluation == report.requests[0].evaluation
    assert report.model_dump_json() == before


def test_html_caps_request_details_and_raw_bodies_without_losing_json(tmp_path):
    report = make_report(count=80)
    report.manifest["config"]["retention"] = "all"
    report.requests[-1].output = "<script>" + "long body " * 10000
    report.requests[-1].score = False
    json_path, html_path = write_report(report, tmp_path, html=True)
    html = html_path.read_text()
    assert "Showing 25 of 80 request details" in html
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert html_path.stat().st_size < 120_000
    saved = RunReport.model_validate_json(json_path.read_text())
    assert saved.requests[-1].output == report.requests[-1].output


@pytest.mark.parametrize("policy,retained", [("all", True), ("none", False), ("failures", False)])
def test_html_logprob_alternatives_are_visible_despite_large_token_byte_arrays(policy, retained, tmp_path):
    from giraffe.logprobs import collect_logprobs

    report = make_report(count=1)
    report.manifest["config"]["retention"] = policy
    text, alternative = "retained chosen token " * 32, "ALT_ONLY_SECRET<script>"
    chosen = {"token": text, "bytes": list(text.encode()), "logprob": -.05}
    entry = {**chosen, "top_logprobs": [chosen.copy(), {
        "token": alternative, "bytes": list(alternative.encode()), "logprob": -2.0}]}
    record = report.requests[0]
    record.output, record.output_chars = text, len(text)
    record.logprob_evidence = collect_logprobs({"content": [entry]}, text, 2)
    before = report.model_dump_json()
    json_path, html_path = write_report(report, tmp_path, html=True)
    html, data = html_path.read_text(), json_path.read_text()
    assert ("ALT_ONLY_SECRET" in html) == retained
    assert ("ALT_ONLY_SECRET" in data) == retained
    assert "<script>" not in html
    assert ("ALT_ONLY_SECRET&lt;script&gt;" in html) == retained
    baseline = report.model_copy(deep=True)
    baseline.requests[0].logprob_evidence = None
    _, baseline_html = write_report(baseline, tmp_path / "without-logprobs", html=True)
    # Bound evidence growth independently of shared report markup. Raw byte
    # arrays must not be duplicated into the human-readable HTML.
    assert html_path.stat().st_size - baseline_html.stat().st_size < 6_000
    assert '"bytes":' not in html
    assert 'data:application/json' not in html
    saved = RunReport.model_validate_json(data)
    if retained:
        assert saved.requests[0].logprob_evidence == record.logprob_evidence
        assert 'href="report.json"' in html
    else:
        assert saved.requests[0].logprob_evidence.tokens == []
    assert report.model_dump_json() == before


@pytest.mark.parametrize("change", ["http_error", "success", "timeout", "no_requests"])
def test_connection_headline_requires_only_connection_failures(change, tmp_path):
    report = dead_endpoint_report()
    if change == "http_error":
        report.requests[0].http_status = 503
    elif change == "success":
        report.requests[0].status, report.requests[0].valid = "completed", True
    elif change == "timeout":
        report.requests[0].status, report.requests[0].error = "timeout", "request timeout (ReadTimeout)"
    else:
        report.requests = []
    _, path = write_report(report, tmp_path, html=True)
    assert "Could not connect to" not in path.read_text()
    assert "highest tested acceptable arrival rate" in path.read_text()


@pytest.mark.parametrize("policy", ["all", "failures", "none"])
def test_mismatch_excerpts_are_escaped_and_follow_retention(policy, tmp_path):
    from giraffe.fixtures import score_response
    from giraffe.models import RequestSpec

    report = make_report(count=1)
    report.manifest["config"]["retention"] = policy
    spec = RequestSpec(fixture_id="mismatch", scenario="warm", check_ids=["correctness"],
        messages=[], scorer="exact", expected='<expected "answer">')
    record = report.requests[0].model_copy(update={"output": '<received "answer">'})
    report.requests[0] = score_response(spec, record)
    check = report.checks[0]
    check.status = "fail"
    check.summary = report.requests[0].score_message
    check.metrics["scenarios"] = {"example": {"title": "Example", "status": "fail", "summary": check.summary}}
    json_path, html_path = write_report(report, tmp_path, html=True)
    saved = RunReport.model_validate_json(json_path.read_text())
    html = html_path.read_text()
    assert "<received" not in html
    assert ('&lt;received' in html) == (policy != "none")
    assert ("received:" in saved.requests[0].score_message) == (policy != "none")
    assert ("received:" in saved.checks[0].summary) == (policy != "none")
    assert ("received:" in saved.checks[0].metrics["scenarios"]["example"]["summary"]) == (policy != "none")


def test_same_evidence_passes_and_input_reports_are_unchanged():
    current, previous = make_report(), make_report("baseline")
    result = compare_baseline(current, previous)
    assert result.overall == "pass"
    assert baseline_check(result).status == "pass"
    assert current.baseline is None
    assert previous.baseline is None
    assert len(current.checks) == 1


def test_legacy_rate_reports_are_incomparable_with_new_generation_metrics():
    current, previous = make_report(), make_report("baseline")
    previous.schema_version = "1"
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert "Report schema versions differ." in result.baseline["targets"][0]["reasons"]


@pytest.mark.parametrize("verification,expected", [("required", "inconclusive"), ("off", "pass")])
def test_legacy_cancellation_grading_cannot_claim_a_server_stop_regression(verification, expected):
    current, previous = make_report(), make_report("baseline")
    for report in (current, previous):
        report.manifest["config"]["test_options"] = {"cancellation": {"backend_verification": verification}}
        report.checks.append(CheckResult(id="cancellation", target="local",
            title="Limits and cancellation", status="pass", summary="Recorded evidence"))
    current.checks[-1].metrics["cancellation_results"] = {"server_stopped": {"status": "inconclusive"}}
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == expected
    reasons = result.baseline["targets"][0]["reasons"]
    assert any("Cancellation verdict definitions differ" in reason for reason in reasons) == (verification == "required")


@pytest.mark.parametrize("change,expected", [
    ("legacy", "pass"), ("legacy_override", "inconclusive"), ("explicit_defaults", "pass"),
    ("inactive", "pass"), ("legacy_timer", "pass"),
    ("chunks", "inconclusive"), ("cleanup", "inconclusive"), ("clamped_cleanup", "pass"),
    ("unused_cleanup", "pass"), ("samples", "inconclusive"),
    ("enabled", "inconclusive"), ("required_cleanup", "inconclusive"),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_cancellation_baselines_ignore_only_inactive_backend_settings(change, expected, reverse):
    current, previous = make_report(), make_report("baseline")
    for report in (current, previous):
        report.manifest["config"]["checks"] = ["cancellation", "recovery"]
        config = RunConfig.model_validate(report.manifest["config"])
        report.manifest["effective_checks"] = {
            name: config.effective_check(name) for name in config.checks
        }
    settings = previous.manifest["effective_checks"]["cancellation"]
    if change in {"legacy", "legacy_override"}:
        if change == "legacy_override":
            previous.manifest["config"]["test_options"] = {"cancellation": {"cancel_after_chunks": 1}}
        previous.manifest["effective_checks"]["cancellation"] = {
            name: value for name, value in settings.items()
            if name in {"samples", "cancel_after_ms", "deadline_probe_ms", "limits"}
        }
    elif change == "explicit_defaults":
        previous.manifest["config"]["test_options"] = {
            "cancellation": {"cancel_after_chunks": 5, "cleanup_seconds": 5, "backend_verification": "off"}}
    elif change == "inactive":
        settings.update(trace_file="/another/trace", server_log="/another/log", trace_wait_seconds=2)
    elif change == "legacy_timer":
        settings["cancel_after_ms"] += 1
    elif change == "chunks":
        settings["cancel_after_chunks"] += 1
    elif change == "cleanup":
        settings["cleanup_seconds"] = 1
    elif change == "clamped_cleanup":
        settings["cleanup_seconds"] = 10
    elif change == "unused_cleanup":
        for report in (current, previous):
            report.manifest["config"]["checks"].remove("recovery")
            report.manifest["effective_checks"].pop("recovery")
        settings["cleanup_seconds"] = 1
    elif change == "samples":
        settings["samples"] += 1
    elif change == "enabled":
        settings["backend_verification"] = "required"
    else:
        for report in (current, previous):
            report.manifest["effective_checks"]["cancellation"]["backend_verification"] = "required"
        settings["cleanup_seconds"] += 1
    if reverse:
        current, previous = previous, current
    before = [report.model_dump_json() for report in (current, previous)]
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == expected
    reasons = result.baseline["targets"][0]["reasons"]
    assert ("Recorded effective_checks differs." in reasons) == (expected == "inconclusive")
    assert [report.model_dump_json() for report in (current, previous)] == before


def test_generation_rate_comparison_does_not_confuse_longer_prefill_with_slower_decoding():
    current, previous = make_report(), make_report("baseline")
    for record in current.requests:
        record.first_output_ms += 5000
        record.last_output_ms += 5000
        record.elapsed_ms += 5000
    result = compare_baseline(current, previous)
    rows = {row["metric"]: row for row in result.baseline["targets"][0]["comparisons"]}
    assert rows["generation_tokens_per_second"]["status"] == "pass"
    assert rows["output_tokens_per_second"]["status"] == "fail"
    assert rows["first_output_ms"]["status"] == "fail"


@pytest.mark.parametrize("change", ["route", "model", "url", "load", "fixture", "unknown", "aborted", "target_aborted"])
def test_incomparable_baseline_never_labels_regression(change):
    current, previous = make_report(latency=500), make_report("baseline")
    if change in {"route", "model", "url"}:
        previous.manifest["config"]["targets"][0][change] = "different"
    elif change == "load":
        previous.manifest["config"]["default_concurrency"] = 8
    elif change == "fixture":
        previous.manifest["fixture_pack"]["version"] = "unknown"
    elif change == "aborted":
        previous.abort_reason = "Request budget exhausted"
    elif change == "target_aborted":
        previous.observations["target_abort_reasons"] = {"local": "Endpoint local unresponsive"}
    else:
        previous.manifest = {}
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert result.baseline["targets"][0]["reasons"]
    assert not result.baseline["targets"][0]["comparisons"]


def test_changed_runtime_is_the_subject_of_comparison_not_an_incompatibility():
    current, previous = make_report(), make_report("baseline")
    current.manifest["config"]["targets"][0]["identity"] = {"image": "new-image"}
    previous.manifest["config"]["targets"][0]["identity"] = {"image": "old-image"}
    current.manifest["config"]["retention"] = "none"
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "pass"
    assert result.baseline["targets"][0]["identity_changes"]["image"] == {
        "baseline": "old-image", "current": "new-image",
    }


def test_seeded_timing_regression_is_detected_with_request_evidence():
    result = compare_baseline(make_report(latency=200), make_report("baseline"))
    check = baseline_check(result)
    assert check.required and check.status == "fail"
    assert result.overall == "fail"
    assert check.evidence_ids
    latency = next(row for row in result.baseline["targets"][0]["comparisons"]
                   if row["metric"] == "latency_ms")
    assert latency["status"] == "fail"
    assert latency["worsening"] == 100
    assert latency["worsening_interval_95"] == [100, 100]


@pytest.mark.parametrize("failure", ["wrong", "empty", "error"])
def test_seeded_valid_completion_correctness_and_errors(failure):
    current, previous = make_report(), make_report("baseline")
    for record in current.requests:
        if failure == "wrong":
            record.score = False
        elif failure == "empty":
            record.valid = False
            record.output = ""
            record.output_chars = 0
        else:
            record.status = "failed"
            record.valid = False
            record.error = "503 Service unavailable"
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "fail"
    expected_metric = {"wrong": "correctness_rate", "empty": "valid_completion_rate", "error": "error_rate"}[failure]
    assert any(row["metric"] == expected_metric and row["status"] == "fail"
               for row in result.baseline["targets"][0]["comparisons"])


def test_absent_samples_and_single_samples_are_inconclusive():
    for count in (0, 1):
        result = compare_baseline(make_report(count=count), make_report("baseline", count=count))
        assert baseline_check(result).status == "inconclusive"


def test_initial_single_request_does_not_prevent_comparing_sufficient_warm_samples():
    current, previous = make_report(), make_report("baseline")
    for report in (current, previous):
        initial = report.requests[0].model_copy(deep=True)
        initial.id += "-initial"
        initial.scenario = "initial"
        report.requests.append(initial)
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "pass"
    assert baseline_check(result).metrics["excluded_metrics"] > 0


def test_lost_timing_or_correctness_measurements_prevent_a_passing_comparison():
    current, previous = make_report(), make_report("baseline")
    for record in current.requests:
        record.first_output_ms = None
        record.score = None
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert "correctness" in baseline_check(result).summary
    assert "at least 5 measured samples" in baseline_check(result).summary


def test_noise_is_inconclusive_when_it_crosses_material_threshold():
    current, previous = make_report(), make_report("baseline")
    for record, timing in zip(current.requests, [80, 90, 100, 110, 140, 180, 250, 400]):
        record.elapsed_ms = timing
    result = compare_baseline(current, previous)
    # AM9: unchanged comparable correctness still covers the selected check;
    # uncertain timing stays visible as not comparable, without vetoing it.
    assert baseline_check(result).status == "pass"
    latency = next(row for row in result.baseline["targets"][0]["comparisons"]
                   if row["metric"] == "latency_ms")
    assert latency["status"] == "inconclusive"


def test_shorter_generations_do_not_establish_performance_stability():
    current, previous = make_report(latency=70), make_report("baseline")
    for record in current.requests:
        record.output_chars = 1
        record.output_tokens = 5
    result = compare_baseline(current, previous)
    # AM9: unchanged comparable correctness still covers the selected check;
    # uncertain timing stays visible as not comparable, without vetoing it.
    assert baseline_check(result).status == "pass"
    latency = next(row for row in result.baseline["targets"][0]["comparisons"]
                   if row["metric"] == "latency_ms")
    assert latency["status"] == "inconclusive"
    assert latency["output_work"]["current"]["output_chars_p50"] == 1


def test_different_fixture_proportions_are_not_a_timing_regression():
    current, previous = make_report(), make_report("baseline")
    for report, slow_count in ((current, 7), (previous, 1)):
        for index, record in enumerate(report.requests):
            record.fixture_id = "slow" if index < slow_count else "fast"
            record.elapsed_ms = 1000 if record.fixture_id == "slow" else 100
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert "correctness" in baseline_check(result).summary
    assert any("proportions" in row["reason"] for row in result.baseline["targets"][0]["comparisons"])


def test_absolute_failure_stays_failed_even_when_baseline_comparison_passes():
    current, previous = make_report(), make_report("baseline")
    current.checks[0].status = "fail"
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "pass"
    assert result.overall == "fail"


def test_operator_cancelled_current_run_cannot_create_a_completion_regression():
    current, previous = make_report(), make_report("baseline")
    current.abort_reason = "Operator cancelled the run"
    current.overall = "inconclusive"
    for record in current.requests:
        record.status = "cancelled"
        record.valid = False
        record.score = None
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert result.overall == "inconclusive"
    assert result.baseline["targets"][0]["comparisons"] == []
    assert "Current run was aborted" in baseline_check(result).summary


@pytest.mark.parametrize("saturated_run", ["current", "baseline"])
def test_generator_saturation_cannot_create_timing_regressions(saturated_run):
    current, previous = make_report(latency=200), make_report("baseline")
    noisy = current if saturated_run == "current" else previous
    noisy.observations["generator_max_lag_ms"] = 500
    result = compare_baseline(current, previous)
    # AM9: unchanged comparable correctness still covers the selected check;
    # uncertain timing stays visible as not comparable, without vetoing it.
    assert baseline_check(result).status == "pass"
    assert result.overall == "pass"
    rows = result.baseline["targets"][0]["comparisons"]
    timing = {"latency_ms", "first_output_ms", "max_stream_gap_ms", "output_tokens_per_second",
              "generation_tokens_per_second", "latency_p95_ms", "first_output_p95_ms", "max_stream_gap_p95_ms"}
    assert all(row["status"] == "inconclusive" for row in rows if row["metric"] in timing)
    assert all(row["status"] == "pass" for row in rows if row["metric"] not in timing)


@pytest.mark.parametrize("failure", ["wrong", "protocol"])
def test_generator_saturation_does_not_hide_correctness_or_protocol_regressions(failure):
    current, previous = make_report(latency=200), make_report("baseline")
    current.observations["generator_max_lag_ms"] = 500
    for record in current.requests:
        if failure == "wrong":
            record.score = False
        else:
            record.valid = False
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "fail"
    assert result.overall == "fail"


def test_generator_saturation_threshold_matches_warm_first_output_scale():
    current, previous = make_report(latency=20000), make_report("baseline", latency=10000)
    current.observations["generator_max_lag_ms"] = 500
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "fail"
    assert result.baseline["targets"][0]["generator_saturated_runs"] == []


def test_scoped_delay_does_not_taint_other_baseline_scenarios_or_first_output():
    current, previous = make_report(latency=200, count=12), make_report("baseline", count=12)
    for report in (current, previous):
        for index, record in enumerate(report.requests):
            record.scenario = "affected" if index < 6 else "unaffected"
            record.dispatch_ms = 1000 if index < 6 else 4000
            record.completed_ms = record.dispatch_ms + record.elapsed_ms
        report.observations["client_timing_health"] = {"schema_version": 1, "windows": [],
                                                       "overflow_window": None}
    current.observations["generator_max_lag_ms"] = 500
    current.observations["client_timing_health"]["windows"] = [
        {"start_ms": 1120, "end_ms": 1180, "lag_ms": 500}]
    result = compare_baseline(current, previous)
    rows = result.baseline["targets"][0]["comparisons"]
    assert all(row["status"] == "fail" for row in rows
               if row["scenario"] == "unaffected" and row["metric"] == "latency_ms")
    affected = {row["metric"]: row for row in rows if row["scenario"] == "affected"}
    assert affected["latency_ms"]["status"] == "inconclusive"
    assert affected["first_output_ms"]["status"] == "fail"
    assert affected["latency_ms"]["current_samples"] == 6


def test_changed_receive_boundaries_require_new_timing_baseline_only():
    current, previous = make_report(), make_report("baseline")
    current.manifest["timing_measurement_version"] = 2
    rows = compare_baseline(current, previous).baseline["targets"][0]["comparisons"]
    assert all(row["status"] == "inconclusive" for row in rows if row["metric"] == "latency_ms")
    assert all(row["status"] == "pass" for row in rows if row["metric"] == "correctness_rate")


def test_custom_fixture_path_without_content_hash_is_not_comparable():
    current, previous = make_report(), make_report("baseline")
    for report in (current, previous):
        report.manifest["config"]["custom_fixtures"] = "/tmp/fixtures.json"
        report.manifest["fixture_pack"]["custom"] = "/tmp/fixtures.json"
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert "content hash" in baseline_check(result).summary


def test_same_custom_pack_content_can_move_between_directories():
    current, previous = make_report(), make_report("baseline")
    for report, path in ((current, "/tmp/current-fixtures.json"), (previous, "/tmp/old-fixtures.json")):
        report.manifest["config"]["custom_fixtures"] = path
        report.manifest["fixture_pack"].update(custom=path, custom_sha256="same-content-hash")
    assert baseline_check(compare_baseline(current, previous)).status == "pass"


def test_missing_scenario_does_not_hide_regression_in_another_comparable_scenario():
    current, previous = make_report(latency=200), make_report("baseline")
    missing = previous.requests[0].model_copy(deep=True)
    missing.id = "initial-baseline-only"
    missing.scenario = "initial"
    previous.requests.append(missing)
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "fail"
    # AM9 records an unmatched scenario locally; other scenarios still compare.
    assert not result.baseline["targets"][0]["reasons"]
    assert any(row["metric"] == "request_shapes" for row in result.baseline["targets"][0]["comparisons"])


@pytest.mark.parametrize("policy", ["all", "failures", "none"])
def test_serialized_retention_preserves_measurements_scores_and_source(policy, tmp_path: Path):
    report = make_report()
    report.manifest["config"]["retention"] = policy
    report.requests[1].score = False
    report.requests[1].output = "incorrect"
    report.requests[1].output_chars = 9
    report.requests[2].status = "timeout"
    report.requests[2].valid = False
    report.requests[2].error = "Request timed out"
    json_path, html_path = write_report(report, tmp_path, html=True)
    saved = RunReport.model_validate_json(json_path.read_text())
    assert saved.requests[1].score is False
    assert saved.requests[1].output_chars == 9
    assert saved.requests[2].error == "Request timed out"
    assert saved.requests[0].elapsed_ms == report.requests[0].elapsed_ms
    assert report.requests[0].output == "42"
    assert bool(saved.requests[0].output) is (policy == "all")
    assert bool(saved.requests[1].output) is (policy != "none")
    assert bool(saved.requests[1].reasoning) is (policy != "none")
    assert html_path.exists()
    assert "Measurements by scenario" in html_path.read_text()
    assert "Errors / timeouts" in html_path.read_text()


@pytest.mark.parametrize("policy", ["all", "failures", "none"])
@pytest.mark.parametrize("content_status", ["pass", "fail", "not_checked"])
def test_tool_evidence_retention_and_html(policy, content_status, tmp_path):
    report = make_report(count=1)
    report.manifest["config"]["retention"] = policy
    record = report.requests[0]
    expected_content = None if content_status == "not_checked" else {
        "mode": "exact", "value": "Expected <tail>", "normalization": "none",
    }
    expectation = {
        "tools": [{"type": "function", "function": {
            "name": "lookup", "description": "Look up <city>",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }}],
        "expected_calls": [{"name": "lookup", "arguments": {"city": "<Delhi>"}}],
        "expected_content": expected_content,
    }
    outcomes = {
        "protocol": {"status": "pass", "message": "Completed protocol."},
        "content": {"status": content_status, "message": "Content <verdict>."},
        "calls": {"status": "pass", "message": "Matched configured calls."},
    }
    actual_calls = [{"id": "call_1", "type": "function", "function": {
        "name": "lookup", "arguments": '{"city":"<observed-secret>"}',
    }}]
    events = [
        {"sequence": 0, "kind": "content", "offset": 0, "length": 17},
        {"sequence": 1, "kind": "tool_call", "index": 0, "name_length": 6,
         "arguments_length": 28, "id_present": True, "type_present": True},
    ]
    report.requests[0] = RequestRecord.model_validate(record.model_dump() | {
        "score": content_status != "fail", "output": "<actual-response>",
        "output_chars": 17, "reasoning": "<actual-reasoning>", "tool_calls": actual_calls,
        "evaluation": {
            "messages": [{"role": "user", "content": "Check <city>"}],
            "scorer": "tool", "tool_expectation": expectation,
        },
        "tool_evaluation": outcomes,
        "response_events": events, "response_events_truncated": True,
    })
    before = report.model_dump()
    json_path, html_path = write_report(report, tmp_path, html=True)
    saved = RunReport.model_validate_json(json_path.read_text()).requests[0]
    retained = policy == "all" or (policy == "failures" and content_status == "fail")
    assert saved.tool_evaluation.model_dump() == outcomes | {
        "choice": None, "arguments": None, "task": None, "support": None,
    }
    assert saved.evaluation.tool_expectation.model_dump() == expectation | {"choice": None}
    assert bool(saved.output) == retained
    assert bool(saved.reasoning) == retained
    assert saved.tool_calls == (actual_calls if retained else [])
    assert saved.response_events == events
    assert saved.response_events_truncated is True
    assert saved.score == (content_status != "fail")
    assert report.model_dump() == before
    html = html_path.read_text()
    for label in ("Tool-call expectations", "Assistant content", "Tool calls", "Protocol"):
        assert label in html
    assert "Content &lt;verdict&gt;." in html
    assert "&lt;Delhi&gt;" in html
    assert "<actual-response>" not in html
    assert "<observed-secret>" not in html
    assert ("&lt;observed-secret&gt;" in html) == retained
    assert ("&lt;actual-response&gt;" in html) == retained
    assert ("Expected &lt;tail&gt;" in html) == (content_status != "not_checked")
    assert "No expected answer configured." not in html


def test_legacy_tool_report_remains_readable(tmp_path):
    report = make_report(count=1)
    report.requests[0].evaluation = None
    json_path, html_path = write_report(report, tmp_path, html=True)
    saved = RunReport.model_validate_json(json_path.read_text())
    assert saved.requests[0].tool_evaluation is None
    assert "Request evidence" in html_path.read_text()


def test_baseline_roundtrip_works_after_bodies_are_stripped(tmp_path: Path):
    previous = make_report("baseline")
    previous.manifest["config"]["retention"] = "none"
    saved, _ = write_report(previous, tmp_path)
    reloaded = RunReport.model_validate_json(saved.read_text())
    assert reloaded.requests[0].output == ""
    result = compare_baseline(make_report(latency=200), reloaded)
    assert baseline_check(result).status == "fail"


def test_html_escapes_target_response_and_request_links(tmp_path: Path):
    report = make_report()
    payload = '<script>alert("unsafe")</script>'
    report.manifest["config"]["targets"][0]["model"] = payload
    report.manifest["config"]["retention"] = "all"
    report.requests[0].output = payload
    report.requests[0].id = '" onclick="alert(1)'
    report.checks[0].evidence_ids = [report.requests[0].id]
    json_path, html_path = write_report(report, tmp_path, html=True)
    html = html_path.read_text()
    assert payload not in html
    assert "&lt;script&gt;" in html
    assert 'href="#request-0"' in html
    assert '<script' not in html
    assert 'src="http' not in html
    assert json.loads(json_path.read_text())["requests"][0]["output"] == payload


def test_regression_evidence_bodies_are_retained_as_failures(tmp_path: Path):
    report = compare_baseline(make_report(latency=200), make_report("baseline"))
    json_path, _ = write_report(report, tmp_path, html=True)
    saved = RunReport.model_validate_json(json_path.read_text())
    assert saved.requests[0].output == "42"
    assert saved.baseline["status"] == "fail"


@pytest.mark.parametrize("status", ["fail", "blocked", "inconclusive"])
@pytest.mark.parametrize("policy", ["all", "failures", "none"])
def test_retention_keeps_cited_unresolved_answer_evidence(status, policy):
    from giraffe.reporting import _retained

    source = make_report()
    source.manifest["config"]["retention"] = policy
    source.checks[0].status = status
    source.checks[0].evidence_ids = [source.requests[0].id]
    retained = _retained(source)
    assert bool(retained.requests[0].output) == (policy != "none")
    assert bool(retained.requests[1].output) == (policy == "all")
    assert source.requests[0].output == source.requests[1].output == "42"


@pytest.mark.parametrize("checks,comparable", [
    (["first_output"], True), (["first_output", "generation", "correctness"], True),
    (["scale_down"], False), (["capacity"], False),
])
def test_grading_limit_changes_preserve_only_core_measurement_comparability(checks, comparable):
    from giraffe.reporting import _settings_reasons

    current = make_report()
    current.manifest["config"]["checks"] = checks
    previous = current.model_copy(deep=True)
    current.manifest["config"]["limits"]["first_output_ms"] = 12345
    reasons = _settings_reasons(current, previous)
    assert (not reasons) == comparable
    current.manifest["config"]["limits"]["min_samples"] = 9
    assert _settings_reasons(current, previous)


def test_unknown_grading_fields_remain_incompatible():
    from giraffe.reporting import _settings_reasons

    source = make_report()
    source.manifest["config"]["checks"] = ["first_output"]
    config = RunConfig.model_validate(source.manifest["config"])
    source.manifest["effective_checks"] = {"first_output": config.effective_check("first_output")}
    previous = source.model_copy(deep=True)
    source.manifest["config"]["limits"]["future_limit"] = 7
    source.manifest["effective_checks"]["first_output"]["limits"]["future_limit"] = 7
    assert _settings_reasons(source, previous)


def test_intentional_cancellation_is_not_a_retention_failure(tmp_path: Path):
    report = make_report()
    report.requests[0].scenario = "client_cancel"
    report.requests[0].status = "cancelled"
    report.requests[0].valid = False
    report.requests[0].score = None
    json_path, _ = write_report(report, tmp_path, html=True)
    saved = RunReport.model_validate_json(json_path.read_text())
    assert saved.requests[0].output == ""


@pytest.mark.parametrize("scenario", ["client_deadline", "backend_cancel"])
def test_intentional_client_deadline_does_not_create_baseline_error_regression(scenario):
    current, previous = make_report(), make_report("baseline")
    for report in (current, previous):
        intentional = report.requests[0].model_copy(deep=True)
        intentional.id += "-deadline"
        intentional.scenario = scenario
        intentional.status = "timeout" if scenario == "client_deadline" else "cancelled"
        intentional.valid = False
        intentional.score = None
        report.requests.append(intentional)
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "pass"
    assert not any(row["scenario"] == scenario
                   for row in result.baseline["targets"][0]["comparisons"])


def test_unselected_traffic_configuration_does_not_invalidate_other_checks():
    current, previous = make_report(), make_report("baseline")
    for report in (current, previous):
        report.manifest["config"]["checks"] = ["correctness"]
        report.manifest["effective_traffic"] = report.manifest["config"]["traffic"].copy()
    current.manifest["config"]["traffic"]["rates"] = [1, 20]
    current.manifest["effective_traffic"]["rates"] = [1, 20]
    assert baseline_check(compare_baseline(current, previous)).status == "pass"


def test_pack_html_separates_rates_and_qualifies_quiet_failure():
    from giraffe.models import CheckResult
    from giraffe.reporting import _traffic_table

    check = CheckResult(id="capacity", target="local", title="Capacity", status="fail",
                        summary="Quiet failed", metrics={
        "request_pack": {"control_status": "fail", "all_cases_scored": False},
        "traffic_stages": [{"rate_rps": 10, "status": "pass", "goodput_rps": 3,
                            "valid_throughput_rps": 8}],
    })
    content = _traffic_table(check)
    assert "Valid throughput" in content and "8 requests/s" in content
    assert "Scored-subset correct goodput" in content and "3 requests/s" in content
    assert "Loaded result: pass; quiet failed" in content
    assert 'class="badge pass"' not in content


@pytest.mark.parametrize("policy,score,retained", [
    ("all", True, True), ("failures", False, True),
    ("failures", True, False), ("none", False, False),
])
def test_judge_rationale_follows_answer_retention_without_losing_votes(tmp_path, policy, score, retained):
    report = make_report(count=1)
    report.manifest["config"]["retention"] = policy
    vote = {"judge": "reviewer", "url": "http://localhost:9000/v1", "model": "judge-model",
            "verdict": score, "status": "completed", "reason": "<script>private rationale</script>"}
    report.requests[0] = RequestRecord.model_validate({
        **report.requests[0].model_dump(), "score": score,
        "judgement": {"status": "pass" if score else "fail", "votes": [vote]},
    })
    original = report.model_copy(deep=True)
    json_path, html_path = write_report(report, tmp_path, html=True)
    saved = json.loads(json_path.read_text())["requests"][0]
    assert saved["judgement"]["votes"][0]["verdict"] == score
    assert bool(saved["judgement"]["votes"][0]["reason"]) == retained
    content = html_path.read_text()
    assert "AI judge verdicts" in content
    assert "<script>private rationale</script>" not in content
    assert ("&lt;script&gt;private rationale&lt;/script&gt;" in content) == retained
    assert report == original


@pytest.mark.parametrize("policy", ["all", "failures", "none"])
def test_evaluation_context_and_schema_error_survive_report_retention(policy, tmp_path):
    from giraffe.models import EvaluationEvidence

    report = make_report()
    report.manifest["config"]["retention"] = policy
    record = report.requests[0]
    record.score = None
    record.evaluation_error = "schema_recursion"
    record.evaluation = EvaluationEvidence(messages=[{"role": "user", "content": "<question>"}],
                                            scorer="json", expected=None, expected_provided=True,
                                            schema={"$ref": "#"}, rubric="No <invention>")
    json_path, html_path = write_report(report, tmp_path, html=True)
    saved = RunReport.model_validate_json(json_path.read_text()).requests[0]
    assert saved.evaluation.messages == record.evaluation.messages
    assert saved.evaluation.schema_ == {"$ref": "#"}
    assert saved.evaluation.expected_provided and saved.evaluation.expected is None
    assert saved.evaluation_error == "schema_recursion"
    assert bool(saved.output) is (policy != "none")
    html = html_path.read_text()
    for text in ("Input messages", "Expected answer", "Answer check", "JSON schema", "&lt;question&gt;", "No &lt;invention&gt;"):
        assert text in html
    assert "<question>" not in html


@pytest.mark.parametrize("scorer", ["none", "json", "judge"])
def test_request_evidence_distinguishes_unscored_purpose_from_expected_answer(scorer):
    from giraffe.models import EvaluationEvidence
    from giraffe.reporting import _render

    report = make_report(count=1)
    record = report.requests[0]
    record.score = None
    record.evaluation = EvaluationEvidence(
        messages=[], scorer=scorer, expected={"purpose": "observe <sustained> answer generation"},
        expected_provided=True,
    )
    html = _render(report)
    assert "observe &lt;sustained&gt; answer generation" in html
    assert "<sustained>" not in html
    assert ("<h3>Purpose</h3>" in html) is (scorer == "none")
    assert ("<h3>Expected answer</h3>" in html) is (scorer != "none")
    assert record.score is None


@pytest.mark.parametrize("side", ["current", "baseline"])
def test_schema_evaluation_error_cannot_produce_passing_comparison(side):
    current, baseline = make_report(), make_report("baseline")
    affected = current if side == "current" else baseline
    affected.requests[0].score = None
    affected.requests[0].evaluation_error = "schema_recursion"
    result = compare_baseline(current, baseline)
    assert result.baseline["status"] == "inconclusive"
    assert "answer evaluation failed" in str(result.baseline)


@pytest.mark.parametrize("status", ["fail", "inconclusive", "blocked"])
@pytest.mark.parametrize("evidence_count", [3, 30])
def test_html_prioritizes_all_check_evidence_over_request_detail_cap(status, evidence_count, tmp_path):
    import re

    report = make_report(count=80)
    evidence = report.requests[-evidence_count:]
    for index, record in enumerate(evidence):
        record.score = None
        record.valid = index % 3 != 0
        record.elapsed_ms = 1000
    for record in report.requests[:30]:
        record.score = False
    report.checks = [CheckResult(id=name, target="local", title=name, status=status,
                                summary="Measured evidence", evidence_ids=[r.id for r in evidence] + ["missing"])
                     for name in ["generation", "first_output", "serving"]]
    _, path = write_report(report, tmp_path, html=True)
    html = path.read_text()
    for index, record in enumerate(evidence):
        assert f'href="#request-{index}"' in html
        assert f'<details id="request-{index}">' in html
        assert f'Request {record.id} ' in html
    links = re.findall(r'href="#(request-[^"]+)"', html)
    assert links and all(f'id="{anchor}"' in html for anchor in links)
    assert len(re.findall(r'<details id="request-', html)) == max(25, evidence_count)
    if evidence_count < 25:
        assert 'Request current-0 ' in html
    assert 'Request current-30 ' not in html


def test_old_baseline_none_effective_defaults_match_same_explicit_config():
    from copy import deepcopy
    from giraffe.reporting import _settings_reasons
    current = make_report()
    current.manifest['config'].update(checks=['first_output', 'generation'])
    config = RunConfig.model_validate(current.manifest['config'])
    current.manifest['effective_checks'] = {name: config.effective_check(name) for name in config.checks}
    previous = deepcopy(current)
    previous.run_id = 'main-baseline'
    # Old main saved a full config and None for the two formerly absent sanity defaults.
    previous.manifest['effective_checks']['first_output']['limits']['first_output_ms'] = None
    previous.manifest['effective_checks']['generation']['limits']['stream_gap_ms'] = None
    current.manifest['effective_checks']['first_output']['limits']['first_output_ms'] = 10000
    current.manifest['effective_checks']['generation']['limits']['stream_gap_ms'] = 5000
    assert _settings_reasons(current, previous) == []
    current.manifest['config']['test_options'] = {'generation': {'limits': {'stream_gap_ms': 2000}}}
    assert _settings_reasons(current, previous) == []
    current.manifest['config']['max_output_tokens'] += 1
    assert _settings_reasons(current, previous)


@pytest.mark.parametrize('explicit', [False, True])
async def test_saved_report_records_and_displays_applied_sanity_limits(tmp_path, monkeypatch, explicit):
    from giraffe import runner
    from tests.test_runner import FakeClient

    monkeypatch.setattr(runner, 'LLMClient', FakeClient)
    values = {'targets': [{'name': 'local', 'url': 'http://local', 'model': 'm'}],
              'checks': ['first_output', 'generation']}
    if explicit:
        values['limits'] = {'first_output_ms': 800, 'stream_gap_ms': 700}
    report = await runner.run_suite(RunConfig.model_validate(values))
    json_path, html_path = write_report(report, tmp_path, html=True)
    saved = RunReport.model_validate_json(json_path.read_text())
    html = html_path.read_text()
    for check_id, field, limit, label in (
        ('first_output', 'first_output_ms', 800 if explicit else 10000, 'p95 first useful output'),
        ('generation', 'stream_gap_ms', 700 if explicit else 5000, 'Stream pause'),
    ):
        assert saved.manifest['effective_checks'][check_id]['limits'][field] == limit
        assert (field in saved.manifest['default_check_limits'][check_id]) == (not explicit)
        duration = f'{limit / 1000:g} s' if limit >= 1000 else f'{limit} ms'
        assert f'{label} ≤ {duration}' + ('' if explicit else ' (default)') in html
    if not explicit:
        assert 'default_concurrency' not in saved.manifest['config']


def test_old_report_with_null_effective_limit_metadata_keeps_rendering(tmp_path):
    report = make_report()
    report.checks = [CheckResult(id='first_output', target='local', title='First useful output',
                                status='inconclusive', summary='Timing observed; no acceptance limit configured.')]
    report.manifest['effective_checks'] = {'first_output': {'limits': None}}
    report.manifest['default_check_limits'] = None
    _, html_path = write_report(report, tmp_path, html=True)
    html = html_path.read_text()
    assert 'Timing observed; no acceptance limit configured.' in html
    assert 'p95 first useful output ≤' not in html


@pytest.mark.parametrize('limit,label', [(999, '999 ms'), (1000, '1 s'), (1500, '1.5 s'), (10000, '10 s')])
def test_html_applied_limit_uses_readable_duration_units(tmp_path, limit, label):
    report = make_report()
    report.checks = [CheckResult(id='first_output', target='local', title='First useful output',
                                status='pass', summary='Timing met the recorded limit.')]
    report.manifest['effective_checks'] = {'first_output': {'limits': {'first_output_ms': limit}}}
    _, html_path = write_report(report, tmp_path, html=True)
    assert f'p95 first useful output ≤ {label}' in html_path.read_text()


def test_comparison_preserves_observations_and_all_interpretation_warnings():
    current, previous = make_report(), make_report('before')
    current.observations['generator_max_lag_ms'] = 500
    for record in current.requests:
        record.output_tokens = 5
        record.output_chars = 1
    result = compare_baseline(current, previous)
    target = result.baseline['targets'][0]
    latency = next(row for row in target['comparisons'] if row['metric'] == 'latency_ms')
    assert latency['current'] == latency['baseline'] == 100
    assert latency['observed_delta'] == 0
    assert latency['status'] == 'inconclusive'
    assert {warning['code'] for warning in latency['warnings']} == {'output_work_changed', 'client_delayed'}
    assert 'output lengths differ' in latency['reason']
    assert 'client scheduling delay' in latency['reason']
    outputs = next(row for row in target['observed_outputs'] if row['metric'] == 'output_tokens')
    assert outputs['baseline'] == 10 and outputs['current'] == 5
    assert outputs['observed_change'] == -50
    assert outputs['descriptive'] is True
    assert result.baseline['acceptance'] == {'baseline': 'pass', 'current': 'pass'}
    from giraffe.reporting import _render
    html = _render(result)
    assert 'What changed?' in html and 'Observed change' in html
    assert 'output lengths differ' in html and 'client scheduling delay' in html


@pytest.mark.parametrize("scoped", [False, True])
def test_comparison_timing_warning_distinguishes_legacy_delay_from_request_overlap(scoped):
    from giraffe.reporting import _render

    current, previous = make_report(), make_report("before")
    current.observations["generator_max_lag_ms"] = 500
    if scoped:
        current.observations["client_timing_health"] = {"schema_version": 1,
            "windows": [{"start_ms": 0, "end_ms": 100, "lag_ms": 500}]}
        for index, record in enumerate(current.requests):
            record.dispatch_ms = index * 1000
            record.completed_ms = record.dispatch_ms + record.elapsed_ms
    result = compare_baseline(current, previous)
    row = next(row for row in result.baseline["targets"][0]["comparisons"]
               if row["metric"] == "latency_ms")
    warning = next(warning["message"] for warning in row["warnings"]
                   if warning["code"] == "client_delayed")
    assert row["current"] == row["baseline"] == 100
    assert row["status"] == "inconclusive"
    if scoped:
        assert "overlaps 1/8 requests" in warning
        assert "run-wide" not in warning
    else:
        assert "run-wide maximum client scheduling delay of 500 ms" in warning
        assert "Request-level overlap was not recorded" in warning
        assert "overlaps 8/8" not in warning
        assert "maximum overlapping delay" not in warning
        assert "run-wide maximum client scheduling delay" in _render(result)
        assert "Overlapping client scheduling delay" not in result.baseline["targets"][0]["summary"]


def test_low_samples_keep_values_without_claiming_confidence():
    result = compare_baseline(make_report(count=2, latency=200), make_report('before', count=2))
    row = next(row for row in result.baseline['targets'][0]['comparisons'] if row['metric'] == 'latency_ms')
    assert row['status'] == 'inconclusive'
    assert row['baseline'] == 100 and row['current'] == 200
    assert row['observed_change'] == 100
    assert 'worsening_interval_95' not in row


@pytest.mark.parametrize('old_status,status,label', [('inconclusive', 'pass', 'Accepted now; not established in baseline'),
    ('fail', 'pass', 'Newly accepted'), ('pass', 'fail', 'Lost'),
    ('pass', 'pass', 'Still accepted'), ('fail', 'fail', 'Still not accepted')])
def test_load_comparison_html_labels_acceptance_and_response_measurements(old_status, status, label):
    from giraffe.reporting import _baseline_table_html, _load_baseline_html
    from tests.test_load_test_baseline import concurrent_report
    previous, current = concurrent_report(), concurrent_report()
    for run, outcome in [(previous, old_status), (current, status)]:
        point = run.checks[0].metrics['points'][1]
        point['status'] = point['groups'][0]['status'] = outcome
    target = compare_baseline(current, previous).baseline['targets'][0]
    html = _load_baseline_html(target)
    assert label in html
    assert 'Highest accepted concurrency (tested)' in html
    assert 'Baseline:' in html and 'Current:' in html
    assert 'Short input → Short output · maintained concurrency 4' in html
    measurements = _baseline_table_html({"targets": [target]})
    assert 'maintained concurrency 4' in measurements
    assert 'load_primary_' not in measurements


async def test_interference_comparison_keeps_phase_context_in_export(local_tokenizer):
    from giraffe.reporting import _baseline_table_html
    from tests.test_concurrent_load_reporting import saved_report
    report = await saved_report(interference=True)
    target = compare_baseline(report, report).baseline['targets'][0]
    rows = [row for row in target['comparisons'] if row['load_point']['role'] == 'short_stream']
    assert {row['load_point']['phase'] for row in rows} == {'baseline', 'probe'}
    outputs = [row for row in target['observed_outputs'] if row['load_point']['role'] == 'short_stream']
    assert {row['load_point']['phase'] for row in outputs} == {'baseline', 'probe'}
    html = _baseline_table_html({"targets": [target]})
    assert 'Short-only control' in html and 'During long-input probe' in html


def test_load_acceptance_export_shows_sample_evidence_neutral_changes_and_exclusions():
    from giraffe.reporting import _load_baseline_html
    from tests.test_load_test_baseline import concurrent_report
    previous, current = concurrent_report(), concurrent_report()
    point = previous.checks[0].metrics['points'][1]
    point.update(status='inconclusive', valid=2, reason_code='insufficient_responses',
                 reason='Two valid responses; more required.')
    point['groups'][0]['status'] = 'inconclusive'
    target = compare_baseline(current, previous).baseline['targets'][0]
    target['load_exclusions'] = [{'scenario': 'raw', 'load_point': target['comparisons'][0]['load_point'],
                                 'reason': 'Fixture <old> differs.'}]
    html = _load_baseline_html(target)
    assert 'Accepted now; not established in baseline' in html
    assert '2 valid' in html and '12 dispatched' in html and '2 required' in html
    assert 'Load measurements not compared' in html and 'Fixture &lt;old&gt; differs.' in html
    neutral = next(row for row in html.split('<tr>') if 'Accepted now; not established' in row)
    assert 'badge pass' not in neutral
    del target['load_test']
    assert 'Fixture &lt;old&gt; differs.' in _load_baseline_html(target)


def test_comparison_acceptance_keeps_memory_interruption_and_legacy_output_evidence():
    from giraffe.reporting import _comparison_outputs
    current, previous = make_report(), make_report('before')
    current.observations['resources'] = {'memory_interrupted_checks': [{'target': 'local', 'id': 'correctness'}]}
    result = compare_baseline(current, previous)
    assert result.baseline['acceptance']['current'] == 'inconclusive'
    target = result.baseline['targets'][0]
    expected = target.pop('observed_outputs')
    assert _comparison_outputs(target) == expected


def test_html_baseline_table_uses_actual_comparison_contract():
    from giraffe.reporting import _render

    report = compare_baseline(make_report(latency=200), make_report("baseline"))
    html = _render(report)
    assert '<th>Metric</th><th>Baseline</th><th>Current</th><th>Observed change</th><th>Interpretation</th>' in html
    assert '+100.0%' in html
    assert '>Worse</strong>' in html
    assert '>No material change</strong>' in html
    assert 'Material worsening exceeds observed sample uncertainty.' in html
    assert html.count('>Baseline comparison</h2>') == 1
    assert 'Entry 1' not in html
    assert 'Reference: <strong>baseline</strong>' in html
    assert 'Baseline comparison:</strong> Regression detected' in html


def test_html_json_export_is_relative_with_filename_note_and_no_embedded_json():
    from giraffe.reporting import _render

    report = make_report(count=1)
    for output in ('42', 'large retained answer ' * 110_000):
        report.requests[0].output = output
        html = _render(report)
        assert 'href="report.json"' in html
        assert 'report.json — keep it next to this file' in html
        assert 'data:application/json' not in html
        assert 'base64' not in html
        assert len(html.encode()) < 50_000


@pytest.mark.parametrize("current_latency, expected", [(50, "Better"), (100, "No material change"),
                                                       (200, "Worse")])
def test_html_baseline_verdicts_follow_material_comparison(current_latency, expected):
    from giraffe.reporting import _baseline_table_html

    report = compare_baseline(make_report(latency=current_latency), make_report("baseline"))
    html = _baseline_table_html(report.baseline)
    assert f'>{expected}</strong>' in html


def test_html_low_sample_comparison_is_not_comparable():
    from giraffe.reporting import _render

    report = compare_baseline(make_report(count=1), make_report("baseline", count=1))
    html = _render(report)
    assert '>Not comparable</strong>' in html
    assert 'Needs at least 5 measured samples in each run.' in html
    assert 'Entry 1' not in html


def test_html_findings_include_three_bounded_expected_received_rows():
    from giraffe.models import EvaluationEvidence
    from giraffe.reporting import _render

    report = make_report(count=5)
    report.overall = "fail"
    report.checks[0].status = "fail"
    report.checks[0].summary = "Answers did not match."
    for record in report.requests:
        record.score = False
        record.output = '<received> ' * 100
        record.evaluation = EvaluationEvidence(messages=[], scorer="exact", expected='<expected> ' * 100,
                                               expected_provided=True)
    html = _render(report)
    findings = html[html.index('<section id="findings">'):html.index('<section id="checks">')]
    assert findings.count('class="answer-finding"') == 3
    assert 'Expected: &lt;expected&gt;' in findings
    assert 'Received: &lt;received&gt;' in findings
    assert '<received>' not in findings


def test_html_traffic_only_baseline_includes_capacity_delta_and_summary():
    from giraffe.reporting import _render, comparison_summary
    from tests.test_traffic_reporting import traffic_report

    report = compare_baseline(traffic_report(high_failure="latency"), traffic_report("baseline"))
    assert report.baseline["targets"][0]["comparisons"] == []
    html = _render(report)
    summary = html.split('class="comparison-summary"', 1)[1].split('<div id="html-results"', 1)[0]
    assert 'Regression detected' in summary
    assert 'Highest acceptable tested arrival rate (requests/s)' in summary
    assert 'req/s' in summary and '-75.0%' not in summary  # Only recorded absolute capacity change is summarized.
    assert comparison_summary(report)["rows"][0]["change"].endswith(' req/s')
    assert '0 measurements' not in summary
    assert comparison_summary(report)["rows"][0]["evidence_id"] == "comparison-traffic-0"
    assert 'href="#comparison-traffic-0"' in summary
    assert html.count('id="comparison-traffic-0"') == 1
    table = html[html.index('<table class="baseline-table">'):]
    assert 'Highest acceptable tested arrival rate (requests/s)' in table
    assert '-75.0%' in table
    assert '>Worse</strong>' in table


@pytest.mark.parametrize('has_points', [True, False])
def test_html_load_baseline_table_names_qualification_and_missing_comparisons(has_points):
    from giraffe.reporting import _render, comparison_summary

    report = make_report()
    point = dict(type='combinations', shape='short_short', pattern='concurrent',
                 bursts=False, level=2, rate=None, source='primary', status='pass')
    comparison = dict(status='fail' if has_points else 'inconclusive',
                      reason='Lost acceptable load.' if has_points else 'No matched load points.',
                      points=[dict(baseline=point, current={**point, 'status': 'fail'},
                                   status='fail', reason='Lost acceptable load.')] if has_points else [])
    report.baseline = dict(run_id='before', status=comparison['status'],
                           targets=[dict(target='local', load_test=comparison)])
    html = _render(report)
    evidence_id = "comparison-load-0-0" if has_points else "comparison-load-0"
    assert comparison_summary(report)["rows"][0]["evidence_id"] == evidence_id
    assert f'href="#{evidence_id}"' in html
    assert html.count(f'id="{evidence_id}"') == 1
    table = re.search(r'<table class="baseline-table">(.*?)</table>', html, re.S).group(1)
    assert html.count('<section id="baseline">') == 1
    if has_points:
        assert 'short input' in table.lower() and 'concurrency 2' in table
        assert '<td>Pass</td>' in table and '<td>Fail</td>' in table
        assert 'Worse' in table and 'Lost acceptable load.' in table
    else:
        assert 'Not comparable' in table and 'No matched load points.' in table


def test_html_baseline_groups_each_condition_with_changed_rows_first():
    from giraffe.reporting import _baseline_table_html

    unchanged = dict(status="pass", reason="No material worsening detected in these samples.",
                     baseline=100, current=100, check="correctness", scenario="warm")
    rows = [dict(unchanged, metric="only-unchanged", scenario="quiet"),
            dict(unchanged, metric="unchanged"),
            dict(unchanged, metric="uncertain", status="inconclusive", reason="Needs more samples."),
            dict(unchanged, metric="better", current=50, worsening=-50,
                 worsening_interval_95=[-50, -50], threshold=10),
            dict(unchanged, metric="worse", current=200, status="fail", reason="Latency doubled.")]
    html = _baseline_table_html(dict(targets=[dict(target="local", comparisons=rows)]))
    assert html.index('local · Answer correctness · Warm-up') < html.index('local · Answer correctness · Quiet')
    assert html.index('>Worse (1)</h4>') < html.index('>Better (1)</h4>')
    assert html.index('>Better (1)</h4>') < html.index('<summary>Unchanged (1)</summary>')
    assert html.index('<summary>Unchanged (1)</summary>') < html.index('<summary>Not comparable (1)</summary>')
    assert html.count('<details class="baseline-group">') == 3
    assert '<details class="baseline-group" open' not in html
    assert 'Needs more samples.' in html and 'Latency doubled.' in html
    assert 'No material worsening detected in these samples.' not in html
    assert html.count('<th>Reason</th>') == 2
    assert 'Entry ' not in html


def test_html_baseline_no_regression_summary_includes_uncompared_count_and_focus_target():
    from giraffe.reporting import _render

    report = make_report()
    report.baseline = dict(name="before-upgrade", targets=[dict(target="local", comparisons=[
        dict(status="pass", metric=f"unchanged-{index}") for index in range(64)
    ] + [dict(status="inconclusive", metric=f"uncompared-{index}", reason="No samples.")
         for index in range(30)])])
    html = _render(report)
    assert 'Reference: <strong>before-upgrade</strong>' in html
    assert '<a href="#baseline-heading">Open full comparison (94 recorded rows)</a>' in html
    assert html.count('class="comparison-summary-row"') == 3
    assert '<h2 tabindex="-1" id="baseline-heading">Baseline comparison</h2>' in html
    assert '<summary>Unchanged (64)</summary>' in html
    assert '<summary>Not comparable (30)</summary>' in html


@pytest.mark.parametrize('status, verdict', [('pass', 'Better'), ('inconclusive', 'Not comparable')])
def test_html_load_improvement_requires_comparable_evidence(status, verdict):
    from giraffe.reporting import _baseline_table_html, _baseline_summary_html

    point = dict(type='combinations', shape='short_short', pattern='concurrent',
                 bursts=False, level=2, rate=None, source='primary', status='fail')
    baseline = dict(run_id='before', targets=[dict(target='local', load_test=dict(
        reason='Complete matched load evidence.' if status == 'pass' else 'Client-limited evidence.',
        points=[dict(baseline=point, current={**point, 'status': 'pass'}, status=status,
                     reason='Acceptance changed.')]))])
    html = _baseline_table_html(baseline)
    assert f'>{verdict}</strong>' in html
    assert ('Complete matched load evidence.' if status == 'pass' else 'Client-limited evidence.') in html
    assert '<td>Fail</td>' in html and '<td>Pass</td>' in html
    report = make_report()
    report.baseline = baseline
    summary = _baseline_summary_html(report)
    assert 'Open full comparison (1 recorded rows)' in summary
    assert '0 measurements' not in summary
    assert ('No material regression' if status == 'pass' else 'Inconclusive') in summary
    assert 'Baseline</dt><dd>Fail</dd>' in summary and 'Current</dt><dd>Pass</dd>' in summary


@pytest.mark.parametrize('scorer, criterion, options', [
    ('json', 'JSON schema', {'schema': {'type': 'object', 'required': ['answer']}}),
    ('judge', 'Rubric', {'rubric': 'Answer must identify the failed deployment.'}),
])
def test_html_findings_include_schema_and_rubric_failures_without_expected_value(scorer, criterion, options):
    from giraffe.models import EvaluationEvidence
    from giraffe.reporting import _render

    report = make_report(count=1)
    record = report.requests[0]
    report.overall = report.checks[0].status = 'fail'
    record.score = False
    record.score_message = 'Answer failed the configured criterion.'
    record.evaluation = EvaluationEvidence(messages=[{'role': 'user', 'content': 'What failed in this deployment?'}],
                                           scorer=scorer, **options)
    html = _render(report)
    findings = html[html.index('<section id="findings">'):html.index('<section id="checks">')]
    assert '<summary>What failed in this deployment?' in findings
    assert f'<strong>{criterion}:</strong>' in findings
    assert 'Answer failed the configured criterion.' in findings
    assert 'Expected: Not retained' not in findings


def test_html_tool_only_findings_and_request_evidence_show_tool_calls():
    from giraffe.models import EvaluationEvidence
    from giraffe.reporting import _render

    report = make_report(count=1)
    record = report.requests[0]
    report.overall = report.checks[0].status = 'fail'
    record.score, record.output = False, ''
    record.evaluation = EvaluationEvidence(messages=[{'role': 'user', 'content': 'Check the weather in Paris.'}],
                                           scorer='tool')
    record.tool_calls = [{'type': 'function', 'function': {'name': 'weather', 'arguments': '{"city":"Paris"}'}}]
    html = _render(report)
    assert 'Tool calls: weather({&quot;city&quot;:&quot;Paris&quot;})' in html
    assert '<h3>Tool response</h3>' in html
    assert 'No retained response body' not in html


def test_html_coverage_includes_selected_blocked_and_skipped_reasons():
    from giraffe.reporting import _render

    report = make_report()
    report.manifest['config']['checks'] = ['correctness', 'load']
    report.checks = [
        CheckResult(id='correctness', target='local', title='Answer correctness', status='blocked',
                    summary='Model unavailable.'),
        CheckResult(id='load', target='local', title='Load test', status='skipped', required=False,
                    summary='Request budget exhausted.'),
        CheckResult(id='json', target='local', title='JSON correctness', status='skipped', required=False,
                    summary='Not selected.'),
    ]
    html = _render(report)
    coverage = html[html.index('<h2>Coverage and limitations</h2>'):html.index('<section id="checks">')]
    assert 'Answer correctness: Model unavailable.' in coverage
    assert 'Load test: Request budget exhausted.' in coverage
    assert 'JSON correctness: Not selected.' not in coverage


@pytest.mark.parametrize("reason", [
    "Timing observed; no acceptance limit configured. To conclude, set limits.first_output_ms to your service's acceptance target and rerun.",
    "Timing observed; no acceptance limit configured. Set limits.first_output_ms (--first-output-ms) to your target and rerun.",
    "Stopped by you after 16 of 20 planned requests.",
])
def test_html_preserves_backend_reason_sentences_without_rewriting(reason):
    from html import escape
    from giraffe.reporting import _render

    report = make_report(count=1)
    report.overall = report.checks[0].status = "inconclusive"
    report.checks[0].summary = reason
    html = _render(report)
    # HTML does not strip prefixes or split sentences; preserve backend copy.
    assert f"<p>{escape(reason)}</p>" in html
    assert "Stopped by you Stopped by you" not in html
    assert "--First-output-ms" not in html








def test_html_integrates_findings_acceptance_warnings_and_observed_outputs():
    from giraffe.reporting import _render

    report = make_report(count=1)
    report.baseline = {
        "run_id": "before", "saved_baseline_name": "Before <upgrade>", "status": "fail",
        "acceptance": {"baseline": "pass", "current": "pass"},
        "targets": [{"target": "local", "comparisons": [{
            "check": "serving", "scenario": "warm", "metric": "latency_ms",
            "baseline": 100, "current": 200, "status": "inconclusive",
            "warnings": [{"message": "Longer <answers>"}, {"message": "Client delay"}],
        }], "observed_outputs": [{
            "check": "serving", "scenario": "warm", "metric": "output_tokens",
            "baseline": 10, "current": 20, "descriptive": True,
        }]}],
    }
    original = report.model_dump_json()
    html = _render(report)
    baseline = html.split('<section id="baseline">', 1)[1].split('</section>', 1)[0]
    assert '<h1>Passed</h1>' in html
    assert html.index('<section id="findings">') < html.index('<section id="baseline">')
    assert html.count('>Baseline comparison</h2>') == 1
    assert 'Reference: <strong>Before &lt;upgrade&gt;</strong>' in html
    assert 'Interpretation limited' in html and 'Longer &lt;answers&gt;' in html
    assert 'Baseline: pass · Current: pass' in baseline
    assert 'Interpretation limited' in baseline and 'Observed result' in baseline
    assert 'Longer &lt;answers&gt; Client delay' in baseline
    assert '<td>100.0</td><td>200.0</td>' in baseline and '<td>10.0</td><td>20.0</td>' in baseline
    assert '>Worse</strong>' not in baseline
    assert report.model_dump_json() == original


def test_html_preserves_partial_capacity_and_load_evidence_without_stage_details():
    from giraffe.reporting import _render

    report = make_report(count=1)
    report.baseline = {"run_id": "before", "targets": [{
        "target": "local", "traffic_capacity": {"status": "inconclusive", "delta_rps": 3},
        "load_test": {"status": "inconclusive", "reason": "No matched load points"},
    }]}
    html = _render(report)
    assert 'Change: +3 requests/s.' in html
    assert 'No matched load points' in html
    assert 'Tested load and arrival details' in html
    assert 'nan' not in html.lower()


@pytest.mark.parametrize("metric,before,after,expected_change", [
    ("output_tokens", 0, 10, "+10.0 tokens · from zero"),
    ("output_chars", 0, 10, "+10.0 chars · from zero"),
    ("latency_ms", 0, 10, "+10.0 ms · from zero"),
    ("generation_tokens_per_second", 0, 10, "+10.0 tok/s · from zero"),
    ("output_tokens", 0, 0, "+0.0%"),
    ("output_tokens", None, 10, "—"),
    ("output_tokens", 0, None, "—"),
    ("output_tokens", 10, 20, "+100.0%"),
    ("error_rate", 0, 0.25, "+25.0 pp"),
    ("error_rate", 0.25, 0, "-25.0 pp"),
])
def test_html_export_preserves_observed_changes_from_zero(tmp_path, metric, before, after, expected_change):
    report = make_report(count=1)
    descriptive = metric in {"output_tokens", "output_chars"}
    row = {"check": "serving", "scenario": "warm", "metric": metric,
           "baseline": before, "current": after, "status": "inconclusive",
           "descriptive": descriptive,
           "change_unit": "percentage_points" if metric.endswith("_rate") else "percent"}
    report.baseline = {"run_id": "before", "targets": [{
        "target": "local", "observed_outputs" if descriptive else "comparisons": [row],
    }]}
    _, html_path = write_report(report, tmp_path, html=True)
    html = html_path.read_text()
    table = re.search(r'<table class="baseline-table">(.*?)</table>', html, re.S).group(1)
    interpretation = "Observed result" if descriptive else "Not comparable"
    assert f'>{expected_change}</td>' in table
    assert f'>{interpretation}</strong>' in table
    assert '>Better</strong>' not in table and '>Worse</strong>' not in table


def test_html_export_zero_baseline_delta_keeps_interpretation_warning(tmp_path):
    report = make_report(count=1)
    report.baseline = {"run_id": "before", "targets": [{
        "target": "local", "comparisons": [{
            "check": "serving", "scenario": "warm", "metric": "latency_ms",
            "baseline": 0, "current": 10, "status": "inconclusive",
            "warnings": [{"message": "Client scheduling delay limits timing attribution."}],
        }],
    }]}
    _, html_path = write_report(report, tmp_path, html=True)
    html = html_path.read_text()
    table = re.search(r'<table class="baseline-table">(.*?)</table>', html, re.S).group(1)
    assert '>+10.0 ms · from zero</td>' in table
    assert '>Interpretation limited</strong>' in table
    assert 'Client scheduling delay limits timing attribution.' in table
    assert '>Better</strong>' not in table and '>Worse</strong>' not in table


@pytest.mark.parametrize("count", [1, 2])
def test_written_request_counts_are_explicit_and_match_cli_summaries(tmp_path, capsys, count):
    from giraffe.cli import _print_result, main
    from giraffe.reporting import _retained

    report = make_report(count=count)
    target = {"sent": count, "budget_counted": count, "budget_counted_unsent": 0,
              "budget_exempt": 0, "saved_observations": 99, "budget_exempt_by_reason": {}}
    report.observations["request_counts"] = {
        **target, "targets": {"local": dict(target)}, "complete": True, "available": True,
    }
    retained = _retained(report)
    retained.observations["request_counts"]["targets"]["local"]["saved_observations"] = 77
    assert report.observations["request_counts"]["targets"]["local"]["saved_observations"] == 99
    json_path, html_path = write_report(report, tmp_path, html=True)
    saved = json.loads(json_path.read_text())
    assert report.observations["request_counts"] == saved["observations"]["request_counts"]
    assert report.observations["request_counts"]["saved_observations"] == count
    assert report.observations["request_counts"]["targets"]["local"]["saved_observations"] == count
    _print_result(report, json_path, html_path, {}, quiet=True)
    live = capsys.readouterr().out
    main(["report", str(tmp_path)])
    replay = capsys.readouterr().out
    expected = f"Requests: {count} sent · {count} counted toward the limit · 0 exempt · {count} saved observation"
    if count != 1:
        expected += "s"
    html = html_path.read_text()
    assert expected in live and expected in replay and expected in html
    assert 'aria-label="Request count definitions"' in html
    assert f"{count} {'request' if count == 1 else 'requests'} sent" in live


def test_unavailable_recovered_counts_render_without_inventing_totals(tmp_path, capsys):
    from giraffe.cli import _print_result
    from giraffe.reporting import _request_counts_html, refresh_saved_observations, request_count_lines

    report = make_report(count=1)
    report.observations["request_counts"] = {"available": False, "complete": False, "saved_observations": 0}
    refresh_saved_observations(report)
    assert report.observations["request_counts"] == {
        "available": False, "complete": False, "saved_observations": 1,
    }
    line = "Requests: counts unavailable for this recovered run · 1 saved observation"
    assert request_count_lines(report) == [line]
    assert line in _request_counts_html(report)
    _print_result(report, tmp_path / "report.json", None, {}, quiet=True)
    output = capsys.readouterr().out
    assert line in output
    assert "requests sent" not in output


@pytest.mark.parametrize("counts", [None, {}, {"sent": 1}, {"available": True, "sent": 1},
                                     {"available": False, "complete": False, "saved_observations": "1"}])
def test_missing_or_invalid_request_counts_are_explicit(counts):
    from giraffe.reporting import request_count_lines, refresh_saved_observations, _request_counts_html

    source = make_report(count=1)
    if counts is not None:
        source.observations["request_counts"] = counts
    refresh_saved_observations(source)
    assert request_count_lines(source) == ["Requests: not recorded for this report"]
    assert _request_counts_html(source) == '<div class="muted">Requests: not recorded for this report</div>'


def test_saved_observations_does_not_invent_missing_target_accounting():
    from giraffe.reporting import refresh_saved_observations

    source = make_report(count=1)
    row = {"sent": 1, "budget_counted": 1, "budget_counted_unsent": 0, "budget_exempt": 0,
           "saved_observations": 0, "budget_exempt_by_reason": {}}
    source.observations["request_counts"] = {
        **row, "available": True, "complete": False, "targets": {"other": row},
    }
    refresh_saved_observations(source)
    counts = source.observations["request_counts"]
    assert counts["saved_observations"] == 1
    assert counts["targets"] == {"other": row}
    assert counts["targets"]["other"]["saved_observations"] == 0


_LEGACY_LOAD_IDS = ["buckets", "fairness", "mixed", "token_stress", "concurrency", "capacity", "arrivals"]


@pytest.mark.parametrize("legacy", _LEGACY_LOAD_IDS)
def test_saved_legacy_load_check_is_reported_as_load(legacy):
    from giraffe.reporting import _render
    report = make_report()
    def absent(html):
        return (re.search(r"Not included in this run: ([^<]*)", html) or [None, ""])[1]
    assert "Load test" in absent(_render(report))
    report.checks.append(CheckResult(id=legacy, target="local", title="Old", status="pass", summary="ok"))
    html = _render(report)
    assert "Load test" not in absent(html)
    assert f"<strong>{check_title(legacy)}</strong>" in html and f"<strong>{legacy}</strong>" not in html


@pytest.mark.parametrize("legacy", [*_LEGACY_LOAD_IDS, "load"])
def test_legacy_load_check_makes_mixed_gateway_run(legacy):
    from giraffe.reporting import _mixed_gateway_run
    report = make_report()
    report.manifest["config"]["checks"] = ["gateway_access", legacy]
    assert _mixed_gateway_run(report)
    report.manifest["config"]["checks"] = ["gateway_access"]
    assert not _mixed_gateway_run(report)


@pytest.mark.parametrize("legacy", ["capacity", "concurrency"])
def test_legacy_selected_load_id_requires_load_coverage(legacy):
    def summary(selected):
        runs = [make_report("current"), make_report("previous")]
        for run in runs:
            run.manifest["config"]["checks"] = ["correctness", selected]
            run.checks.append(CheckResult(id="load", target="local", title="Load test", required=True,
                                          status="pass", summary="ok"))
        return baseline_check(compare_baseline(*runs)).summary
    assert "selected check(s): load" in summary("load")
    assert summary(legacy) == summary("load")


def test_check_title_names_legacy_load_checks_distinctly():
    from giraffe.models import CHECK_NAMES, LEGACY_LOAD_CHECK_TITLES
    titles = [check_title(check) for check in LEGACY_LOAD_CHECK_TITLES]
    assert len(set(titles)) == 7 and all(title.startswith("Load test · ") for title in titles)
    assert all(check_title(check) == title for check, title in CHECK_NAMES.items())
    assert check_title("unknown_check") == "unknown_check"


def test_two_legacy_load_checks_keep_distinct_labels():
    from giraffe.reporting import _render
    report = make_report()
    for legacy in ("capacity", "arrivals"):
        report.checks.append(CheckResult(id=legacy, target="local", title="Old", status="pass", summary="ok"))
    html = _render(report)
    assert "Load test · Arrival traffic capacity" in html and "Load test · Scheduled arrivals" in html


def test_app_js_load_aliases_match_models():
    from giraffe.models import LOAD_CHECK_ALIASES
    source = (Path(__file__).parents[1] / "src/giraffe/static/app.js").read_text()
    body = re.search(r"const LOAD_CHECK_ALIASES=\{([^}]*)\};", source)[1]
    assert dict(re.findall(r"(\w+):'(\w+)'", body)) == LOAD_CHECK_ALIASES


@pytest.mark.parametrize("check,scenario,expected", [
    ("arrivals", "arrival", "Load test · Scheduled arrivals ·"),
    ("fairness", "fairness", "Load test · Mixed long/short fairness ·"),
    ("load", "fairness", "Load test · Mixed long/short fairness ·"),
    ("correctness", "fairness", "Answer correctness · Mixed long/short fairness ·"),
])
def test_answer_finding_label_names_the_check_once(check, scenario, expected):
    from giraffe.models import EvaluationEvidence
    from giraffe.reporting import _answer_findings_html
    report = make_report(count=1)
    record = report.requests[0].model_copy(update={"check_ids": [check], "scenario": scenario, "score": False,
        "evaluation": EvaluationEvidence(messages=[], scorer="exact", expected="a", expected_provided=True)})
    html = _answer_findings_html(CheckResult(id=check, target=record.target, title="Old", status="fail", summary=""),
                                 [record], report)
    assert f'<p class="muted">{expected} {record.id}' in html


def test_baseline_reports_malformed_config_checks_instead_of_raising():
    runs = [make_report("current"), make_report("previous")]
    for run in runs:
        run.manifest["config"]["checks"] = ["correctness", {"bad": 1}, ["load"]]
    check = baseline_check(compare_baseline(*runs))
    assert check.status == "inconclusive"
    assert "Current recorded configuration is invalid" in check.summary


@pytest.mark.parametrize("legacy", _LEGACY_LOAD_IDS)
def test_unselected_legacy_placeholder_does_not_hide_load_test(legacy):
    from giraffe.reporting import _render
    def absent(report):
        return (re.search(r"Not included in this run: ([^<]*)", _render(report)) or [None, ""])[1]
    for configured in (["serving"], None):  # Configured selection, then the runner's wording in older reports.
        report = make_report()
        if configured is None:
            report.manifest["config"].pop("checks")
        else:
            report.manifest["config"]["checks"] = configured
        report.checks.append(CheckResult(id=legacy, target="local", title="Old", status="skipped", summary="Not selected."))
        assert "Load test" in absent(report)
    report = make_report()
    report.manifest["config"]["checks"] = ["serving", legacy]
    report.checks.append(CheckResult(id=legacy, target="local", title="Old", status="pass", summary="ok"))
    assert "Load test" not in absent(report)


def _malformed_checks_report(run_id):
    report = make_report(run_id)
    report.manifest["config"].pop("load_test", None)
    report.manifest["config"]["checks"] = [{"bad": 1}, "serving", "arrivals"]
    report.checks.append(CheckResult(id="context", target="local", title="Old", status="skipped", summary="Not selected."))
    return report


@pytest.mark.parametrize("overall", ["pass", "blocked"])
def test_malformed_saved_check_entries_never_raise(tmp_path, overall):
    from giraffe.ci_output import write_junit, write_summary_md
    from giraffe.reporting import _render
    from tests.summary_fixtures import render_summary
    report = compare_baseline(_malformed_checks_report("current"), _malformed_checks_report("previous"))
    check = baseline_check(report)
    assert check.status == "inconclusive" and "Current recorded configuration is invalid" in check.summary
    report.overall = overall
    assert "Not included in this run" in _render(report)
    write_junit(report, tmp_path / "junit.xml")
    write_summary_md(report, tmp_path / "summary.md")
    assert "--checks serving,arrivals,<check id>" in render_summary(report)[0]


@pytest.mark.parametrize("check,scenario,expected", [
    ("arrivals", "arrival", "Load test · Scheduled arrivals"),
    ("fairness", "fairness", "Load test · Mixed long/short fairness"),
    ("load", "arrival", "Load test · Scheduled arrivals"),
    ("correctness", "warm", "Answer correctness · Warm-up"),
])
def test_comparison_labels_name_the_workload_once(check, scenario, expected):
    from giraffe.reporting import _baseline_table_html, comparison_summary
    report = make_report()
    row = {"check": check, "scenario": scenario, "metric": "latency_ms", "baseline": 100, "current": 300,
           "observed_change": 200, "change_unit": "percent", "baseline_samples": 6, "current_samples": 6,
           "status": "fail", "reason": "Slower."}
    report.baseline = {"run_id": "old", "status": "fail", "source_outcome": "pass",
                       "targets": [{"target": "local", "comparisons": [row]}]}
    assert comparison_summary(report)["rows"][0]["scope"] == f"local · {expected}"
    html = _baseline_table_html(report.baseline, report)
    assert f"<h3>local · {expected}</h3>" in html
