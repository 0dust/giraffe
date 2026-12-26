"""Saved cache cohorts require valid clocks and distinct request evidence."""

import pytest

from giraffe.cli_parser import load_report
from giraffe.load_observations import WINDOW_TOLERANCE_MS
from giraffe.reporting import _metric_values, compare_baseline, write_report
from tests.test_baseline_cache_split import cache_report, rows, scheduled_users
from tests.test_reporting import baseline_check

CACHED = "first_output_cached_ms"
UNCACHED = "first_output_uncached_ms"
POOLED = "first_output_ms"


def saved(report, tmp_path):
    return load_report(write_report(report, tmp_path / report.run_id))


def assert_withheld(row):
    assert row["status"] == "inconclusive"
    assert row["change_withheld"] is True
    assert not {"observed_change", "observed_delta", "worsening", "worsening_interval_95"} & row.keys()


@pytest.mark.parametrize("duration", [100, 1000], ids=["impossible-clock", "valid-slow-answer"])
def test_saved_cache_split_requires_first_output_within_request(tmp_path, duration):
    current, old = cache_report(uncached_ms=999), cache_report("baseline")
    for record in current.requests + old.requests:
        record.elapsed_ms = record.last_output_ms = 100
    for record in current.requests[14:]:
        record.elapsed_ms = record.last_output_ms = duration
    current, old = (saved(report, tmp_path) for report in (current, old))

    compared = compare_baseline(current, old)
    serving = rows(compared)
    uncached = serving[UNCACHED]
    assert serving[POOLED]["status"] == "pass"
    assert (serving[POOLED]["current"], serving[POOLED]["baseline"]) == (20, 20)
    assert serving[POOLED]["current_samples"] == 19
    assert serving[CACHED]["current_samples"] == 14
    assert uncached["cache_unknown_samples"] == {"current": 0, "baseline": 0}
    if duration == 100:
        assert (uncached["current_samples"], uncached["baseline_samples"]) == (0, 5)
        assert uncached["current"] is None
        assert not uncached["evidence_ids"]
        assert_withheld(uncached)
        assert compared.overall == baseline_check(compared).status == "pass"
    else:
        assert (uncached["current"], uncached["baseline"]) == (999, 100)
        assert uncached["evidence_ids"] == [record.id for record in current.requests[14:]]
        assert uncached["status"] == compared.overall == baseline_check(compared).status == "fail"


def test_saved_arrival_cache_split_uses_arrival_duration(tmp_path):
    rounded = 120 + WINDOW_TOLERANCE_MS / 2
    clocks = [
        # Dispatch first output, elapsed, lag, arrival first output, arrival elapsed.
        (90, 100, 40, 130, 140),
        (95, 100, None, 125, 120),
        (None, 100, None, rounded, 120),
        (95, 100, 20, 119, 120),
        (95, 100, None, None, 120),
        (None, 10, 1, 0.5, 11),
        (None, 10, 1, 1, 11),
        (95, 100, None, 95, 99),
    ]
    report = cache_report(count=len(clocks), cached=1)
    for record, (first, elapsed, lag, arrival_first, arrival_elapsed) in zip(report.requests, clocks, strict=True):
        record.first_output_ms = first
        record.elapsed_ms = elapsed
        record.dispatch_lag_ms = lag
        record.arrival_first_output_ms = arrival_first
        record.arrival_elapsed_ms = arrival_elapsed
        record.load_point = {"pattern": "poisson"}
    report = saved(report, tmp_path)

    timing = {}
    values = _metric_values(report.requests, timing_records=timing)
    assert values[POOLED] == [130, 125, rounded, 119, 0.5, 1, 95]
    assert values[CACHED] == [130]
    assert values[UNCACHED] == [rounded, 1]
    assert [record.id for record in timing[UNCACHED]] == [report.requests[index].id for index in (2, 6)]


@pytest.mark.parametrize("clock_fault", ["negative-ready", "late-dispatch"])
def test_scheduled_user_cache_split_rejects_invalid_clock_order(tmp_path, clock_fault):
    current, old = scheduled_users(60), scheduled_users(60)
    old.run_id = "baseline"
    for record in current.requests[2:4]:
        if clock_fault == "negative-ready":
            record.workload["ready_ms"] = -100
        else:
            record.dispatch_ms = record.timing_start_ms + 90
    current, old = (saved(report, tmp_path) for report in (current, old))

    compared = compare_baseline(current, old)
    metrics = {row["metric"]: row for row in compared.baseline["targets"][0]["comparisons"]
               if row.get("user_id") == "user-01"}
    uncached = metrics[UNCACHED]
    assert metrics[POOLED]["current_samples"] == 8
    assert (uncached["current_samples"], uncached["baseline_samples"]) == (4, 6)
    assert uncached["evidence_ids"] == [record.id for record in current.requests[4:8]]
    assert uncached["cache_unknown_samples"] == {"current": 0, "baseline": 0}
    assert_withheld(uncached)


@pytest.mark.parametrize("misses", [3, 5], ids=["below-floor", "unilateral-duplicates"])
def test_saved_repeated_check_membership_counts_each_request_once(tmp_path, misses):
    hits = 13 if misses == 3 else 14
    current = cache_report(count=hits + misses, cached=hits, uncached_ms=200)
    old = cache_report("baseline", count=hits + misses, cached=hits)
    for report in (current, old):
        for record in report.requests:
            record.request_hash = "a" * 64
    for report in ((current, old) if misses == 3 else (current,)):
        for record in report.requests[hits:]:
            record.check_ids.append("serving")
    current, old = (saved(report, tmp_path) for report in (current, old))

    compared = compare_baseline(current, old)
    for check in ("serving", "correctness"):
        by_metric = rows(compared, check)
        pooled = by_metric[POOLED]
        assert (pooled["current"], pooled["baseline"]) == (20, 20)
        assert pooled["status"] == ("inconclusive" if check == "serving" else "pass")
        assert "first_output_p95_ms" not in by_metric
        uncached = by_metric[UNCACHED]
        assert (uncached["current_samples"], uncached["baseline_samples"]) == (misses, misses)
        assert uncached["evidence_ids"] == [record.id for record in current.requests[hits:]]
        assert by_metric[CACHED]["current_samples"] == hits
        assert "cache_share_changed" not in {warning["code"] for warning in uncached["warnings"]}
        if misses == 3:
            assert_withheld(uncached)
        else:
            assert uncached["status"] == "fail"
            assert uncached["observed_change"] == 100
    assert compared.overall == baseline_check(compared).status == ("pass" if misses == 3 else "fail")


@pytest.mark.parametrize("across_cohorts", [False, True], ids=["five-misses", "hit-and-miss"])
def test_saved_conflicting_request_ids_are_excluded_from_each_split(tmp_path, across_cohorts):
    current, old = cache_report(uncached_ms=200), cache_report("baseline")
    for report in (current, old):
        records = report.requests[13:15] if across_cohorts else report.requests[14:]
        for index, record in enumerate(records):
            record.id = records[0].id
            record.first_output_ms += index
    current, old = (saved(report, tmp_path) for report in (current, old))

    compared = compare_baseline(current, old)
    serving = rows(compared)
    uncached, cached = serving[UNCACHED], serving[CACHED]
    expected_misses = 4 if across_cohorts else 0
    expected_hits = 13 if across_cohorts else 14
    assert (uncached["current_samples"], uncached["baseline_samples"]) == (expected_misses,) * 2
    assert (cached["current_samples"], cached["baseline_samples"]) == (expected_hits,) * 2
    assert uncached["evidence_ids"] == ([record.id for record in current.requests[15:]] if across_cohorts else [])
    assert cached["evidence_ids"] == [record.id for record in current.requests[:expected_hits]]
    assert_withheld(uncached)
    assert compared.overall == baseline_check(compared).status == "pass"


def test_saved_conflicting_cache_hits_do_not_hide_a_valid_miss_regression(tmp_path):
    current, old = cache_report(uncached_ms=200), cache_report("baseline")
    current.requests[1].id = current.requests[0].id
    current.requests[1].first_output_ms = 21
    current, old = (saved(report, tmp_path) for report in (current, old))

    compared = compare_baseline(current, old)
    serving = rows(compared)
    cached, uncached = serving[CACHED], serving[UNCACHED]
    assert (cached["current_samples"], cached["baseline_samples"]) == (12, 14)
    assert cached["evidence_ids"] == [record.id for record in current.requests[2:14]]
    assert "cache_request_ids_ambiguous" in {warning["code"] for warning in cached["warnings"]}
    assert (uncached["current_samples"], uncached["baseline_samples"]) == (5, 5)
    misses = [record.id for record in current.requests[14:]]
    assert uncached["evidence_ids"] == baseline_check(compared).evidence_ids == misses
    assert uncached["observed_change"] == 100
    assert uncached["status"] == compared.overall == baseline_check(compared).status == "fail"
