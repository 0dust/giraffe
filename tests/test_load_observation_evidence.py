"""Saved Load comparisons require consistent windows and evidence for each clock."""

import pytest

from tests.test_experiments import _compare, _report, _save
from tests.test_load_observations import make_report, observe


def test_completion_outside_observation_rejects_reversed_throughput_gain(tmp_path):
    a = _report("a", 0, work=[{}, {"completed_ms": 1200}], drain=.2)
    b = _report("b", 1, work=[{}, {"completed_ms": 1500}])
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "invalid"
    assert pair["deltas"] is pair["group_deltas"] is None
    assert pair["a"]["observation"]["window"]["consistent"]
    result = pair["b"]["observation"]
    assert result["recorded_rates"]["completed_requests_per_second"] == 2
    assert not result["window"]["consistent"]
    for cohort in (result, *result["groups"]):
        assert all(value is None for value in cohort["rates"].values())


@pytest.mark.parametrize("completed, end, consistent", [
    (499, 1500, False), (1601, 1500, False), (1550, 1550, False),
    (500, 1500, True), (1600.000001, 1500, True), (None, 1500, True),
])
def test_run_relative_boundaries_and_missing_completion(completed, end, consistent):
    report = make_report(work=[{"completed_ms": completed}], drain=.1)
    point, = report.checks[0].metrics["points"]
    point.update(sending_start_ms=500, sending_end_ms=end)
    window = observe(report)["window"]
    assert window["consistent"] is consistent
    if completed is None:
        assert window["completed_during_drain"] is window["completed_during_sending"] is None


def test_unassessed_clocks_keep_raw_observations_without_timing_deltas(tmp_path):
    pace = {"stream": True, "answer_reads": 2, "first_read_output_tokens": 1,
            "last_read_output_tokens": 10, "last_output_ms": 10}
    a = _report("a", 0, limits=False, work=[{**pace, "elapsed_ms": 10}])
    b = _report("b", 1, limits=False, work=[{**pace, "elapsed_ms": 900}])
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    result = pair["b"]["observation"]
    for cohort in (result, *result["groups"]):
        assert cohort["timing"]["raw_percentiles"]["completion_p95_ms"] == 900
        assert cohort["generation"]["count"] == 1
        assert not any(cohort["timing"]["qualified"].values())
        assert cohort["timing"]["generation_status"] == "unknown"
    for changes in (pair["deltas"], pair["group_deltas"]["short_short"]):
        assert changes["completed_requests_per_second"] == 0
        assert changes["first_answer_p50_ms"] is changes["completion_p95_ms"] is None
        assert changes["generation_p50_tokens_per_second"] is None


def test_fallback_requires_metric_evidence_in_each_group():
    report = make_report(mixed=True)
    first, second = report.checks[0].metrics["points"][0]["groups"]
    del second["timing_quality"]["affected_metrics"]["latency_ms"]
    result = observe(report)
    assert result["timing"]["qualified"] == {"first_answer": True, "completion": False, "generation": False}
    assert result["goodput"]["value"] is None
    a, b = result["groups"]
    assert a["timing"]["completion_p95_ms"] == 20
    assert a["goodput"]["value"] == 1
    assert b["timing"]["completion_p95_ms"] is b["goodput"]["value"] is None


@pytest.mark.parametrize("observations, expected", [
    ({"client_timing_health": {}}, "unknown"),
    ({"generator_max_lag_ms": 0}, "qualified"),
    ({"generator_max_lag_ms": 150}, "client_delayed"),
    ({"client_timing_health": {"schema_version": 1, "windows": []}}, "qualified"),
    ({"client_timing_health": {"schema_version": 1, "windows": [
        {"start_ms": 0, "end_ms": 200, "lag_ms": 150}
    ]}}, "client_delayed"),
])
def test_timing_evidence_without_limits(observations, expected):
    report = make_report(limits=False)
    report.observations.update(observations)
    result = observe(report)
    assert result["timing"]["generation_status"] == expected
    assert result["timing"]["qualified"]["generation"] is (expected == "qualified")


@pytest.mark.parametrize("field", ["sending_start_ms", "sending_end_ms"])
@pytest.mark.parametrize("value", [-1, "0", False, None])
def test_malformed_boundary_is_distinct_from_absent_boundary(field, value):
    report = make_report()
    point, = report.checks[0].metrics["points"]
    point[field] = value
    assert observe(report)["window"]["consistent"] is (value is None)
    report.requests[-1].completed_ms = 1001
    assert not observe(report)["window"]["consistent"]


def test_fallback_attributes_only_delays_supported_by_metric_evidence():
    report = make_report()
    group, = report.checks[0].metrics["points"][0]["groups"]
    quality = group["timing_quality"]
    quality["status"] = "client_delayed"
    assert not any(observe(report)["timing"]["qualified"].values())
    quality["affected_metrics"]["latency_ms"] = [report.requests[0].id]
    result = observe(report)
    assert result["timing"]["qualified"] == {"first_answer": True, "completion": False, "generation": False}
    assert result["timing"]["generation_status"] == "unknown"


@pytest.mark.parametrize("pattern", ["concurrent", "constant"])
@pytest.mark.parametrize("status", ["timeout", "failed"])
@pytest.mark.parametrize("completed_ms", [1500, None])
def test_terminal_request_must_fit_inside_window_but_is_not_a_completion(tmp_path, pattern, status, completed_ms):
    ended = {"status": status, "valid": False, "score": None, "output_tokens": None,
             "dispatch_ms": 20, "elapsed_ms": 1480, "completed_ms": 1500}
    a = _report("a", 0, pattern=pattern, work=[{}, ended], drain=.5)
    b = _report("b", 1, pattern=pattern, work=[{}, {**ended, "completed_ms": completed_ms}])
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    valid = pair["a"]["observation"]
    assert valid["issues"] == []
    assert valid["window"]["completed_during_sending"] == 1
    assert valid["window"]["completed_during_drain"] == 0
    assert valid["rates"]["completed_requests_per_second"] == pytest.approx(1 / 1.5)
    assert not pair["b"]["observation"]["window"]["consistent"]
    assert pair["status"] == "invalid"
    assert pair["deltas"] is pair["group_deltas"] is None


@pytest.mark.parametrize("intentional", [False, True])
def test_missing_point_cancellation_count_cannot_hide_a_cancelled_request(tmp_path, intentional):
    failure = {"status": "failed", "valid": False, "score": None}
    a = _report("a", 0, work=[{}, failure])
    b = _report("b", 1, work=[{}, {**failure, "status": "cancelled", "intentional": intentional}])
    point, = b.checks[0].metrics["points"]
    del point["cancelled"]
    assert point["groups"][0]["cancelled"] == 1
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["b"]["observation"]["delivery"]["state"] == "incomplete"
    assert pair["status"] == "invalid"
    assert pair["deltas"] is pair["group_deltas"] is None


def test_local_preparation_failure_still_blocks_comparison_when_dispatch_count_matches(tmp_path):
    a = _report("a", 0, work=[{}])
    b = _report("b", 1, work=[{}, {
        "sent": False, "status": "failed", "valid": False, "score": None, "not_dispatched": True,
    }])
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    result = pair["b"]["observation"]
    assert result["coverage"]["request_records_complete"]
    assert result["counts"]["recorded"] == 2
    assert result["recorded_counts"]["dispatched"] == result["counts"]["dispatched"] == 1
    assert result["delivery"]["state"] == "incomplete"
    assert result["issues"] == [result["delivery"]["reason"]]
    assert pair["status"] == "invalid"
    assert pair["deltas"] is pair["group_deltas"] is None


@pytest.mark.parametrize("work", [
    [{"elapsed_ms": 1001}, {"elapsed_ms": 1200}],
    [{"elapsed_ms": 1001}, {}],
])
def test_retained_completion_does_not_override_impossible_request_duration(work):
    result = observe(make_report(work=work))
    assert not result["window"]["consistent"]
    assert result["rates"]["completed_requests_per_second"] is None
    assert result["goodput"]["value"] is None


@pytest.mark.parametrize(("start", "end", "dispatch", "elapsed", "consistent"), [
    (500, 1500, 1400, 100.000001, True),
    (500, None, 1400, 101, False),
    (None, 1500, 1400, 101, False),
    (None, None, 1400, 101, True),
    (None, None, None, 1001, False),
    (500, 1500, None, 1000, True),
])
def test_partial_timestamps_only_bound_elapsed_without_inferring_a_completion(start, end, dispatch, elapsed, consistent):
    report = make_report(work=[{"dispatch_ms": dispatch, "elapsed_ms": elapsed, "completed_ms": None}])
    point, = report.checks[0].metrics["points"]
    point.update(sending_start_ms=start, sending_end_ms=end)
    window = observe(report)["window"]
    assert window["consistent"] is consistent
    assert window["completed_during_drain"] is window["completed_during_sending"] is None


@pytest.mark.parametrize(("field", "value"), [
    ("arrival_elapsed_ms", 4000),
    ("arrival_first_output_ms", 4000),
    ("arrival_elapsed_ms", 60),
    ("arrival_first_output_ms", 30),
])
def test_arrival_clocks_must_agree_with_window_and_transport(tmp_path, field, value):
    a, b = (_report(name, minute, pattern="constant", sending=3) for minute, name in enumerate(("a", "b")))
    for run in (a, b):
        for i, row in enumerate(run.requests):
            row.scheduled_offset_ms = i * 200
            row.dispatch_lag_ms = 20
            row.dispatch_ms = row.scheduled_offset_ms + 20
            row.completed_ms = row.dispatch_ms + 20
    for row in b.requests:
        setattr(row, field, value)
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["a"]["observation"]["window"]["consistent"]
    assert not pair["b"]["observation"]["window"]["consistent"]
    assert pair["status"] == "invalid"
    assert pair["deltas"] is pair["group_deltas"] is pair["repeatability"] is None


@pytest.mark.parametrize(("offset", "consistent"), [(960.000001, True), (961, False)])
def test_arrival_timing_uses_scheduled_offset_and_includes_drain(offset, consistent):
    report = make_report(pattern="constant", drain=.1, work=[{
        "scheduled_offset_ms": offset, "dispatch_lag_ms": 20, "completed_ms": None, "dispatch_ms": None,
        "elapsed_ms": 120, "arrival_elapsed_ms": 140,
    }])
    assert observe(report)["window"]["consistent"] is consistent
