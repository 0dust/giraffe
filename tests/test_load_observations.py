from copy import deepcopy

import pytest

from giraffe.load_observations import observe_load
from giraffe.load_test import assess_point, test_points as load_points
from giraffe.models import CheckResult, RunConfig, RunReport
from giraffe.runner import _Run
from tests.test_load_test_phase_a import config, record


def make_report(
    *, point_id="point", target="local", run_id="run", pattern="concurrent",
    work=None, sending=1.0, drain=0.0, level=1, limits=True, scheduled=None, mixed=False, criteria=None,
):
    """Generate saved metrics with the production Load assessor and deterministic windows."""
    cfg = config()
    cfg.targets[0].name = target
    if mixed:
        cfg.load_test.workloads.mixed.selected = ["short_short", "medium_short"]
        cfg.load_test.workloads.mixed.enabled = True
    if not limits:
        cfg.load_test.pass_criteria.max_first_answer_ms = None
        cfg.load_test.pass_criteria.max_completion_ms = None
    if criteria:
        cfg.load_test.pass_criteria = cfg.load_test.pass_criteria.model_copy(update=criteria)
    run = _Run(cfg, None, None)
    point = next(point for point in load_points(cfg.load_test)
                 if point["type"] == ("mixed" if mixed else "combinations"))
    point.update(id=point_id, pattern=pattern, level=level if pattern == "concurrent" else None,
                 rate=5 if pattern != "concurrent" else None, sending_start_ms=0,
                 sending_end_ms=sending * 1000, delivered_window_seconds=sending,
                 observation_seconds=sending + drain, drain_seconds=drain, cut_short=False, not_run=False)
    work = [{}, {}] if work is None else work
    rows = []
    for index, values in enumerate(work):
        base = record()
        shape = "medium_short" if mixed and index % 2 else "short_short"
        values = {
            "id": f"{point_id}-{index}", "target": target, "scenario": point_id, "sent": True,
            "load_point": {"point_id": point_id, "shape": shape},
            "input_tokens": 512 if shape == "medium_short" else 128,
            "completed_ms": 20 + index * 20, "arrival_elapsed_ms": 40,
            "arrival_first_output_ms": 22, **values,
        }
        rows.append(base.model_copy(update=values))
    if pattern != "concurrent":
        scheduled = len(rows) if scheduled is None else scheduled
        point["offers"] = [
            {"shape": "short_short", "outcome": "dispatched" if index < len(rows) else "dropped_local"}
            for index in range(scheduled)
        ]
    assess_point(run, cfg.targets[0], cfg.load_test, point, rows)
    metrics = {"points": [point], "effective_settings": cfg.load_test.model_dump(mode="json")}
    report = RunReport.model_validate({
        "run_id": run_id, "started_at": "now", "finished_at": "later", "overall": point["status"],
        "manifest": {"config": cfg.model_dump(mode="json"), "timing_measurement_version": 4},
        "checks": [CheckResult(id="load", target=target, title="Load", status=point["status"],
                               summary=point["reason"], metrics=metrics)],
        "requests": rows,
    }, context={"metadata_only": True})
    record_request_counts(report)
    return report


def record_request_counts(report):
    """Record the same accounting as a current run without inference preflights."""
    run = _Run(RunConfig.model_validate(report.manifest["config"]), None, None)
    run.records = report.requests
    run.sent_counts.update(row.target for row in run.records if row.sent)
    run.budget_counts.update(run.sent_counts)
    run.budget_used = run.sent_total()
    report.observations["request_counts"] = run.request_counts()


def observe(report, point_id="point"):
    return observe_load(report, target="local", point_id=point_id)


def test_identical_configuration_repeated_windows():
    a = make_report(run_id="a")
    b = make_report(run_id="b", point_id="repeat")
    a_before = a.model_dump()
    left, right = observe(a), observe(b, "repeat")
    assert left["issues"] == right["issues"] == []
    assert left["counts"] == right["counts"] == {
        "scheduled": None, "recorded": 2, "dispatched": 2, "sent": 2, "completed": 2,
        "valid": 2, "scored": 2, "correct": 2, "unscored": 0,
    }
    assert left["rates"] == right["rates"] == left["recorded_rates"] == {
        "completed_requests_per_second": 2, "aggregate_output_tokens_per_second": 20,
        "correct_work_per_second": 2,
    }
    assert left["goodput"]["state"] == "measured"
    assert left["timing"]["first_answer_p95_ms"] == 2
    assert left["window"]["completed_during_drain"] == 0
    assert a.model_dump() == a_before


def test_length_only_changes_token_throughput():
    a = observe(make_report())
    b = observe(make_report(work=[{"output_tokens": 15}, {"output_tokens": 15}]))
    assert a["counts"] == b["counts"]
    assert a["window"] == b["window"]
    assert a["rates"]["completed_requests_per_second"] == b["rates"]["completed_requests_per_second"]
    assert a["lengths"]["total_output_tokens"] == 20
    assert b["lengths"]["total_output_tokens"] == b["rates"]["aggregate_output_tokens_per_second"] == 30
    assert b["lengths"]["output_tokens"]["p95"] == 15


def test_drain_alone_changes_denominator():
    work = [{"completed_ms": 800}, {"completed_ms": 1100}]
    a = observe(make_report(work=work, drain=.2))
    b = observe(make_report(work=work, drain=.5))
    assert a["counts"] == b["counts"]
    assert a["window"]["completed_during_drain"] == b["window"]["completed_during_drain"] == 1
    assert a["rates"]["completed_requests_per_second"] == 2 / 1.2
    assert b["rates"]["completed_requests_per_second"] == 2 / 1.5


def test_one_completion_crossing_cutoff_preserves_full_window_rates():
    work = [{"completed_ms": t} for t in (100, 200, 300, 400)]
    before = observe(make_report(work=[*work, {"completed_ms": 990}], drain=.1))
    after = observe(make_report(work=[*work, {"completed_ms": 1010}], drain=.1))
    assert before["window"]["completed_during_sending"] == 5
    assert before["window"]["sending_completed_requests_per_second"] == 5
    assert after["window"]["completed_during_sending"] == 4
    assert after["window"]["sending_completed_requests_per_second"] == 4
    assert before["lengths"]["total_output_tokens"] == after["lengths"]["total_output_tokens"] == 50
    assert before["rates"] == after["rates"]


def test_unsent_dispatch_cancellation_and_invalid_completed_transport():
    report = make_report(work=[
        {"sent": False, "status": "cancelled", "valid": False, "score": None, "not_dispatched": False},
        {"valid": False, "score": None},
        {"sent": False, "status": "failed", "valid": False, "score": None, "not_dispatched": True},
    ])
    result = observe(report)
    assert result["counts"]["recorded"] == 3
    assert result["recorded_counts"]["dispatched"] == 2
    assert result["counts"]["dispatched"] == 2
    assert result["counts"]["sent"] == result["counts"]["completed"] == 1
    assert result["counts"]["valid"] == 0
    assert result["outcomes"]["invalid"] == result["outcomes"]["cancelled"] == 1
    assert result["outcomes"]["not_dispatched"] == result["outcomes"]["evaluated"] == 1
    assert result["delivery"]["state"] == "incomplete"
    assert result["rates"]["completed_requests_per_second"] == 1
    assert result["rates"]["correct_work_per_second"] is None
    assert result["issues"] == [result["delivery"]["reason"]]

    point, = report.checks[0].metrics["points"]
    point["dispatched"] = 3
    tampered = observe(report)
    assert "The saved point's dispatch count disagrees with its request records." in tampered["issues"]

    point["dispatched"] = 2
    report.requests.pop()
    missing = observe(report)
    assert missing["counts"]["dispatched"] == 2
    assert not missing["coverage"]["request_records_complete"]
    assert missing["rates"]["completed_requests_per_second"] is None


def test_arrival_delivery_shortfall_keeps_counts_and_arrival_clock():
    result = observe(make_report(pattern="constant", scheduled=3))
    assert result["counts"]["scheduled"] == 3
    assert result["counts"]["sent"] == 2
    assert result["delivery"]["state"] == "incomplete"
    assert result["delivery"]["sent_fraction"] == 2 / 3
    assert result["timing"]["first_answer_p95_ms"] == 22
    assert result["timing"]["completion_p95_ms"] == 40
    assert result["issues"]
    assert result["rates"]["completed_requests_per_second"] == 2


def test_undelivered_concurrency_is_independent_of_request_count():
    result = observe(make_report(level=8))
    assert result["counts"]["scheduled"] is None
    assert result["counts"]["sent"] == 2
    assert result["delivery"]["state"] == "incomplete"
    assert result["issues"]


def test_goodput_unknown_without_limits_or_scores_and_zero_with_late_answers():
    unlimited = observe(make_report(limits=False))
    unscored = observe(make_report(work=[{"score": None}, {"score": None}]))
    late = observe(make_report(drain=.2, work=[
        {"elapsed_ms": 1001, "completed_ms": 1001}, {"elapsed_ms": 1200, "completed_ms": 1200},
    ]))
    for result in unlimited, unscored:
        assert result["goodput"]["state"] == "unavailable"
        assert result["goodput"]["value"] is None
        assert result["recorded_rates"]["correct_work_per_second"] is not None
    assert late["goodput"]["state"] == "measured"
    assert late["goodput"]["value"] == 0
    assert late["status"] == "fail"


def test_partial_scoring_and_missing_output_counts():
    result = observe(make_report(work=[{}, {"score": None, "output_tokens": None}]))
    assert result["coverage"]["score_fraction"] == .5
    assert result["coverage"]["correct_fraction"] == 1
    assert result["goodput"]["value"] == 1
    assert result["goodput"]["state"] == "scored_subset"
    assert result["lengths"]["total_output_tokens"] is None
    assert result["coverage"]["output_tokens_known"] == 1
    assert result["rates"]["aggregate_output_tokens_per_second"] is None


def test_missing_timing_or_observation_duration():
    report = make_report(work=[{"first_output_ms": None}])
    missing_timing = observe(report)
    assert missing_timing["goodput"]["value"] is None
    assert missing_timing["timing"]["first_answer_p95_ms"] is None
    point = report.checks[0].metrics["points"][0]
    del point["observation_seconds"]
    missing_duration = observe(report)
    assert missing_duration["window"]["observation_seconds"] is None
    assert missing_duration["rates"]["completed_requests_per_second"] is None
    assert missing_duration["issues"]


def test_record_membership_is_scoped_and_withholds_recomputation_on_loss():
    report = make_report()
    point = report.checks[0].metrics["points"][0]
    unrelated = report.requests[0].model_copy(update={"target": "replica"})
    report.requests.append(unrelated)
    assert observe(report)["rates"]["completed_requests_per_second"] == 2
    report.requests.pop(0)
    missing = observe(report)
    assert missing["counts"]["recorded"] == 1
    assert missing["rates"]["completed_requests_per_second"] is None
    assert missing["goodput"]["value"] is None
    assert missing["issues"]
    report.checks[0].metrics["points"].append(deepcopy(point))
    with pytest.raises(ValueError, match="ambiguous"):
        observe(report)
    with pytest.raises(ValueError, match="was not found"):
        observe(report, "absent")


def test_recorded_rate_disagreement_prevents_comparison_and_qualified_goodput():
    report = make_report()
    group, = report.checks[0].metrics["points"][0]["groups"]
    group["correct_work_per_second"] = 0
    group["completed_requests_per_second"] = 1
    result = observe(report)
    assert len(result["issues"]) == 2
    assert result["recorded_rates"]["correct_work_per_second"] == 0
    assert result["goodput"]["value"] is None
    assert result["groups"][0]["goodput"]["value"] is None
    assert result["recorded_rates"]["completed_requests_per_second"] == 1
    assert result["rates"]["completed_requests_per_second"] == 2


def test_mixed_groups_share_their_point_window_without_pooling_other_points():
    report = make_report(mixed=True, sending=2.0, work=[{"output_tokens": 10}, {"output_tokens": 30}])
    other = make_report(point_id="other", work=[{"output_tokens": 500}], sending=4.0)
    report.checks[0].metrics["points"].extend(other.checks[0].metrics["points"])
    report.requests.extend(other.requests)
    result = observe(report)
    group_a, group_b = result["groups"]
    assert (group_a["shape"], group_b["shape"]) == ("short_short", "medium_short")
    assert group_a["rates"]["aggregate_output_tokens_per_second"] == 5
    assert group_b["rates"]["aggregate_output_tokens_per_second"] == 15
    assert result["rates"]["aggregate_output_tokens_per_second"] == 20
    assert result["rates"]["correct_work_per_second"] == 1
    assert observe(report, "other")["rates"]["aggregate_output_tokens_per_second"] == 125


def test_incompatible_outcome_version_withholds_derived_rates():
    report = make_report()
    report.manifest["outcome_counting_version"] = 1
    result = observe(report)
    assert result["counts"]["recorded"] == 2
    assert result["rates"]["completed_requests_per_second"] is None
    assert result["recorded_rates"]["completed_requests_per_second"] == 2
    assert result["goodput"]["value"] is None
    assert any("unsupported request outcome" in reason for reason in result["issues"])


@pytest.mark.parametrize("pattern,field", [("concurrent", "first_output_ms"), ("constant", "arrival_elapsed_ms")])
def test_required_timing_removed_from_retained_record_withholds_goodput(pattern, field):
    report = make_report(pattern=pattern)
    report.requests[0] = report.requests[0].model_copy(update={field: None})
    result = observe(report)
    assert result["goodput"]["value"] is None
    assert "missing from retained request records" in result["goodput"]["reason"]
    assert result["recorded_rates"]["correct_work_per_second"] == 2


def test_recomputed_timely_count_checks_retained_latency_against_limits():
    report = make_report(criteria={"max_completion_ms": 30}, work=[{"completed_ms": 31}, {}])
    report.requests[0] = report.requests[0].model_copy(update={"elapsed_ms": 31})
    result = observe(report)
    assert result["goodput"]["value"] is None
    assert "do not match the retained request records" in result["goodput"]["reason"]
    assert result["recorded_rates"]["correct_work_per_second"] == 2


def test_completion_timing_is_qualified_even_when_only_first_answer_has_a_limit():
    report = make_report(work=[{"elapsed_ms": 400, "completed_ms": 400}], criteria={"max_completion_ms": None})
    report.observations["client_timing_health"] = {
        "schema_version": 1,
        "windows": [{"start_ms": 150, "end_ms": 350, "lag_ms": 150}],
    }
    result = observe(report)
    assert result["timing"]["completion_p95_ms"] is None
    assert result["timing"]["raw_percentiles"]["completion_p95_ms"] == 400
    assert result["timing"]["first_answer_p95_ms"] == 2
    assert result["goodput"]["value"] == 1


@pytest.mark.parametrize(("limit", "threshold"), [
    ("max_completion_ms", 1000),
    ("max_stream_pause_ms", 1000),
    ("min_generation_tokens_per_second", 10),
])
def test_saved_timing_health_requalifies_goodput_for_each_configured_clock(limit, threshold):
    report = make_report(work=[{
        "elapsed_ms": 400, "completed_ms": 400, "stream": True, "answer_reads": 2,
        "last_output_ms": 390, "first_read_output_tokens": 1, "last_read_output_tokens": 10,
        "max_stream_gap_ms": 388,
    }], criteria={"max_completion_ms": None, limit: threshold})
    point, = report.checks[0].metrics["points"]
    group, = point["groups"]
    assert group["timing_quality"]["status"] == "qualified"
    assert observe(report)["goodput"]["value"] == 1

    report.observations["client_timing_health"] = {
        "schema_version": 1,
        "windows": [{"start_ms": 150, "end_ms": 350, "lag_ms": 150}],
    }
    result = observe(report)
    assert result["timing"]["first_answer_p95_ms"] == 2
    assert result["rates"]["completed_requests_per_second"] == 1
    assert result["recorded_rates"]["correct_work_per_second"] == 1
    for cohort in (result, *result["groups"]):
        assert cohort["goodput"]["state"] == "unavailable"
        assert "qualified required timing" in cohort["goodput"]["reason"]
        assert cohort["rates"]["correct_work_per_second"] is None
