"""First-answer time is compared separately for mostly cached and mostly uncached prompts (#291)."""
import json

import pytest

import giraffe.reporting as reporting
from giraffe.cli_parser import load_report
from giraffe.models import CheckResult, PrefillEvidence, RequestRecord
from giraffe.multi_user_metrics import summarize
from giraffe.reporting import _metric_values, compare_baseline, comparison_summary, write_report
from tests.test_reporting import baseline_check, make_report
from tests.test_ux_results import run_render_checks

SPLIT = {"first_output_uncached_ms", "first_output_cached_ms"}


def cache_report(run_id="current", *, uncached_ms=100, cached_ms=20, count=19, cached=14, unknown=0):
    """`cached` requests reuse 80 of 100 prompt tokens; the next `unknown` report no usable evidence.

    Below 20 samples there is no p95 row, so the pooled median is the only pooled first-answer verdict.
    """
    report = make_report(run_id, latency=400, count=count)
    for index, record in enumerate(report.requests):
        record.input_tokens = 100
        if index < cached:
            record.cached_prompt_tokens, record.first_output_ms = 80, cached_ms
        else:
            record.cached_prompt_tokens, record.first_output_ms = 0, uncached_ms
            if index < cached + unknown:
                # Alternate the two unusable forms: absent and larger than the prompt.
                record.cached_prompt_tokens = None if index % 2 else 101
    return report


def rows(report, check="serving"):
    return {row["metric"]: row for row in report.baseline["targets"][0]["comparisons"]
            if row.get("check") == check}


def test_uncached_regression_hidden_by_pooled_median_fails_the_baseline():
    compared = compare_baseline(cache_report(uncached_ms=200), cache_report("baseline"))
    serving = rows(compared)
    assert serving["first_output_ms"]["status"] == "pass"
    uncached, cached = serving["first_output_uncached_ms"], serving["first_output_cached_ms"]
    assert (uncached["baseline"], uncached["current"], uncached["status"]) == (100, 200, "fail")
    assert (cached["baseline"], cached["current"], cached["status"]) == (20, 20, "pass")
    assert uncached["current_samples"] == 5 and cached["current_samples"] == 14
    assert uncached["cache_unknown_samples"] == {"current": 0, "baseline": 0}
    assert uncached["observed_change"] == uncached["worsening"] == 100
    assert not uncached.get("change_withheld")
    assert "First-answer time is also compared separately" in compared.baseline["method"]
    assert baseline_check(compared).status == compared.baseline["status"] == "fail"
    assert compared.overall == "fail"


@pytest.mark.parametrize("engine_counts", [False, True], ids=["usage", "llamacpp"])
@pytest.mark.parametrize("reused", [2, 43, 49])
def test_small_cache_hits_cannot_hide_a_mostly_uncached_regression(tmp_path, reused, engine_counts):
    # Chat templates and shared prefixes reuse part of nearly every prompt, so no request reports zero.
    current, old = cache_report(uncached_ms=200), cache_report("baseline")
    for report in (current, old):
        for index, record in enumerate(report.requests):
            record.cached_prompt_tokens = 98 if index < 14 else reused
        if engine_counts:
            use_prefill_counts(report)
    current, old = [load_report(write_report(report, tmp_path / report.run_id)) for report in (current, old)]
    compared = compare_baseline(current, old)
    serving = rows(compared)
    assert serving["first_output_ms"]["status"] == "pass"
    uncached, cached = serving["first_output_uncached_ms"], serving["first_output_cached_ms"]
    assert (uncached["baseline"], uncached["current"], uncached["status"]) == (100, 200, "fail")
    assert (cached["baseline"], cached["current"], cached["status"]) == (20, 20, "pass")
    assert uncached["evidence_ids"] == [r.id for r in current.requests[14:]]
    assert cached["evidence_ids"] == [r.id for r in current.requests[:14]]
    assert baseline_check(compared).status == compared.overall == "fail"


@pytest.mark.parametrize("total,reused,metric", [
    (100, 50, "first_output_cached_ms"),
    (100, 49, "first_output_uncached_ms"),
    (101, 51, "first_output_cached_ms"),
    (101, 50, "first_output_uncached_ms"),
])
def test_half_the_prompt_reused_is_the_split_boundary(total, reused, metric):
    report = cache_report()
    for record in report.requests[14:]:
        record.input_tokens, record.cached_prompt_tokens = total, reused
    samples = {}
    _metric_values(report.requests, check="serving", timing_records=samples)
    boundary = {record.id for record in report.requests[14:]}
    assert boundary <= {record.id for record in samples[metric]}
    assert boundary.isdisjoint(record.id for record in samples[(SPLIT - {metric}).pop()])


def test_only_small_cache_hits_add_no_split_rows():
    current, old = cache_report(), cache_report("baseline")
    for record in current.requests + old.requests:
        record.cached_prompt_tokens = 22
    assert not SPLIT & rows(compare_baseline(current, old)).keys()


def test_mostly_uncached_rows_require_matching_partial_reuse():
    # The slower answers processed the whole prompt; the baseline skipped 43% of it.
    current, old = cache_report(uncached_ms=200), cache_report("baseline")
    for record in old.requests[14:]:
        record.cached_prompt_tokens = 43
    compared = compare_baseline(current, old)
    uncached = rows(compared)["first_output_uncached_ms"]
    assert (uncached["baseline_samples"], uncached["current_samples"]) == (5, 5)
    assert uncached["status"] == "inconclusive" and uncached["change_withheld"]
    assert [w["code"] for w in uncached["warnings"]] == ["input_work_changed"]
    assert baseline_check(compared).status == "pass"


def test_split_row_evidence_ids_are_exactly_its_cohort():
    current = cache_report(uncached_ms=200)
    serving = rows(compare_baseline(current, cache_report("baseline")))
    assert serving["first_output_uncached_ms"]["evidence_ids"] == [r.id for r in current.requests[14:]]
    assert serving["first_output_cached_ms"]["evidence_ids"] == [r.id for r in current.requests[:14]]
    assert baseline_check(compare_baseline(current, cache_report("baseline"))).evidence_ids == [
        r.id for r in current.requests[14:]]


def set_prefill(record, processed, reused):
    record.sent = True
    record.prefill = PrefillEvidence(source="llamacpp.timings", scope="per_request", duration_ms=2.5,
                                     processed_tokens=processed, cached_tokens=reused)


def use_prefill_counts(report):
    for record in report.requests:
        reused = record.cached_prompt_tokens
        set_prefill(record, record.input_tokens - reused, reused)
        record.input_tokens = record.cached_prompt_tokens = None


@pytest.mark.parametrize("baseline_prefill", [True, False], ids=["prefill-only", "cross-source"])
def test_prefill_counts_compare_saved_first_answers(tmp_path, baseline_prefill):
    current, old = cache_report(uncached_ms=200), cache_report("baseline")
    use_prefill_counts(current)
    if baseline_prefill:
        use_prefill_counts(old)
    current, old = [load_report(write_report(report, tmp_path / report.run_id)) for report in (current, old)]
    assert [(r.input_tokens, r.cached_prompt_tokens, r.prefill.processed_tokens, r.prefill.cached_tokens)
            for r in current.requests] == [(None, None, 20, 80)] * 14 + [(None, None, 100, 0)] * 5
    snapshots = [report.model_dump(mode="json") for report in (current, old)]
    compared = compare_baseline(current, old)
    serving = rows(compared)
    uncached = serving["first_output_uncached_ms"]
    cached = serving["first_output_cached_ms"]
    assert (uncached["baseline"], uncached["current"], uncached["status"]) == (100, 200, "fail")
    assert (cached["baseline"], cached["current"], cached["status"]) == (20, 20, "pass")
    for row, requests in ((uncached, current.requests[14:]), (cached, current.requests[:14])):
        assert row["current_samples"] == row["baseline_samples"] == len(requests)
        assert row["evidence_ids"] == [r.id for r in requests]
        assert row["cache_unknown_samples"] == {"current": 0, "baseline": 0}
    assert compared.overall == baseline_check(compared).status == "fail"
    assert [report.model_dump(mode="json") for report in (current, old)] == snapshots

    slower_prefill = current.model_copy(deep=True)
    for record in slower_prefill.requests:
        record.prefill.duration_ms = 25
    slower = compare_baseline(slower_prefill, old)
    assert rows(slower) == serving
    assert slower.checks == compared.checks
    assert slower.overall == compared.overall


def test_saved_engine_cache_counts_with_usage_total_match_complete_prefill(tmp_path):
    current, old = cache_report(uncached_ms=200), cache_report("baseline")
    saved = []
    for report in (current, old):
        for record in report.requests:
            reused = 40 if record.cached_prompt_tokens else 0
            record.input_tokens, record.cached_prompt_tokens = 49, None
            set_prefill(record, None, reused)
        saved.append(load_report(write_report(report, tmp_path / report.run_id)))
    for report in saved:
        assert [(r.input_tokens, r.cached_prompt_tokens, r.prefill.processed_tokens, r.prefill.cached_tokens)
                for r in report.requests] == [(49, None, None, 40)] * 14 + [(49, None, None, 0)] * 5
    complete = [report.model_copy(deep=True) for report in saved]
    for report in complete:
        for record in report.requests:
            record.prefill.processed_tokens = 49 - record.prefill.cached_tokens

    compared = compare_baseline(*saved)
    serving = rows(compared)
    assert serving == rows(compare_baseline(*complete))
    uncached, cached = serving["first_output_uncached_ms"], serving["first_output_cached_ms"]
    assert (uncached["baseline"], uncached["current"], uncached["status"]) == (100, 200, "fail")
    assert (cached["baseline"], cached["current"], cached["status"]) == (20, 20, "pass")
    for row, count in ((uncached, 5), (cached, 14)):
        assert row["current_samples"] == row["baseline_samples"] == count
        assert row["cache_unknown_samples"] == {"current": 0, "baseline": 0}
    assert baseline_check(compared).status == "fail"


@pytest.mark.parametrize(("usage", "prefill"), [
    ((100, 0), (50, 50)),
    ((100, None), (110, 0)),
    ((None, None), (100, None)),
    ((None, 50), (50, None)),
    ((49, None), (49, None)),
    ((49, 0), (None, 5)),
    ((49, None), (None, 50)),
    ((None, None), (None, 5)),
], ids=["conflicting-reuse", "conflicting-total", "partial-prefill", "incomplete-sources",
        "no-reported-reuse", "conflicting-partial-reuse", "reuse-over-total", "missing-total"])
def test_unusable_prefill_counts_leave_first_answers_unknown(usage, prefill):
    current, old = cache_report(uncached_ms=200), cache_report("baseline")
    for record in current.requests[14:]:
        record.input_tokens, record.cached_prompt_tokens = usage
        set_prefill(record, *prefill)
    compared = compare_baseline(current, old)
    serving = rows(compared)
    for metric in SPLIT:
        assert serving[metric]["cache_unknown_samples"] == {"current": 5, "baseline": 0}
    uncached = serving["first_output_uncached_ms"]
    assert (uncached["current_samples"], uncached["baseline_samples"]) == (0, 5)
    assert not uncached["evidence_ids"]
    assert uncached["status"] == "inconclusive"
    assert uncached["change_withheld"] and "observed_change" not in uncached
    assert compared.overall != "fail"


def test_same_total_prefill_counts_can_process_different_prompt_work():
    current, old = cache_report(cached_ms=40), cache_report("baseline")
    for report in (current, old):
        use_prefill_counts(report)
    for record in current.requests[:14]:
        set_prefill(record, 50, 50)
    compared = compare_baseline(current, old)
    cached = rows(compared)["first_output_cached_ms"]
    assert cached["current_samples"] == cached["baseline_samples"] == 14
    assert cached["evidence_ids"] == [r.id for r in current.requests[:14]]
    assert cached["status"] == "inconclusive"
    assert cached["change_withheld"] and "observed_change" not in cached
    assert "input_work_changed" in {warning["code"] for warning in cached["warnings"]}


def test_duration_only_prefill_does_not_displace_complete_usage():
    current, old = cache_report(uncached_ms=200), cache_report("baseline")
    expected = compare_baseline(current, old)
    for record in current.requests + old.requests:
        set_prefill(record, None, None)
    actual = compare_baseline(current, old)
    assert rows(actual) == rows(expected)
    assert actual.checks == expected.checks


@pytest.mark.parametrize("evidence", [0, None, 101], ids=["zero", "absent", "exceeds-input"])
def test_no_reported_cache_hit_adds_no_rows_and_keeps_the_verdict(evidence):
    def plain(run_id):
        report = make_report(run_id, latency=400, count=19)
        for record in report.requests:
            record.input_tokens = 100
        return report

    def without_hits(run_id):
        report = plain(run_id)
        for record in report.requests:
            record.cached_prompt_tokens = evidence
        return report

    compared = compare_baseline(without_hits("current"), without_hits("baseline"))
    reference = compare_baseline(plain("current"), plain("baseline"))
    target = compared.baseline["targets"][0]
    assert not SPLIT & {row["metric"] for row in target["comparisons"]}
    assert not any(w["code"] == "cache_evidence_missing" for row in target["comparisons"]
                   for w in row.get("warnings", []))
    assert target["comparisons"] == reference.baseline["targets"][0]["comparisons"]
    assert baseline_check(compared).metrics == baseline_check(reference).metrics
    assert baseline_check(compared).summary == baseline_check(reference).summary
    assert comparison_summary(compared)["rows"] == comparison_summary(reference)["rows"]
    assert "cache" not in compared.baseline["method"].lower()


def test_mostly_cached_runs_add_no_split_rows_or_extra_regressions():
    # Every request is mostly cached, so a cached row would only repeat the pooled one.
    current, old = cache_report(cached=19, cached_ms=40), cache_report("baseline", cached=19)
    compared = compare_baseline(current, old)
    assert rows(compared)["first_output_ms"]["status"] == "fail"
    assert not SPLIT & rows(compared).keys()
    for record in current.requests + old.requests:
        record.cached_prompt_tokens = None
    reference = baseline_check(compare_baseline(current, old))
    check = baseline_check(compared)
    assert check.status == "fail" and check.metrics["regressions"] > 0
    assert (check.metrics, check.summary) == (reference.metrics, reference.summary)


def test_slowdown_in_pooled_and_split_rows_counts_once():
    current, old = cache_report(cached_ms=40, uncached_ms=200), cache_report("baseline")
    compared = compare_baseline(current, old)
    serving = rows(compared)
    assert {serving[metric]["status"] for metric in ("first_output_ms", *SPLIT)} == {"fail"}
    for record in current.requests + old.requests:
        record.cached_prompt_tokens = None
    reference = baseline_check(compare_baseline(current, old))
    check = baseline_check(compared)
    assert check.metrics["regressions"] == reference.metrics["regressions"] > 0
    assert (check.summary, check.reasons, check.evidence_ids) == (
        reference.summary, reference.reasons, reference.evidence_ids)


def test_pooled_failure_does_not_absorb_a_split_failure_in_another_scenario():
    def report(run_id, *, slow):
        value = cache_report(run_id, count=38)
        for index, record in enumerate(value.requests):
            cached = index % 19 < 14
            record.scenario = "generation" if index < 19 else "warm"
            record.cached_prompt_tokens = 80 if cached else 0
            record.first_output_ms = 20 if cached else 100
            # Everything slows in one scenario; only the uncached requests slow in the other.
            if slow and (index < 19 or not cached):
                record.first_output_ms *= 2
        return value

    compared = compare_baseline(report("current", slow=True), report("baseline", slow=False))
    failed = [(row["check"], row["scenario"], row["metric"])
              for row in compared.baseline["targets"][0]["comparisons"] if row["status"] == "fail"]
    checks = {check for check, _, _ in failed}
    assert {(scenario, metric) for _, scenario, metric in failed} == {
        *(("generation", metric) for metric in ("first_output_ms", *SPLIT)), ("warm", "first_output_uncached_ms")}
    # Each check counts one slowdown per scenario.
    assert baseline_check(compared).metrics["regressions"] == 2 * len(checks)


@pytest.mark.parametrize("unknown_misses", [True, False], ids=["unknown-misses", "only-hit-untimed"])
def test_reported_hits_keep_empty_cache_cohorts_visible(unknown_misses):
    current = cache_report(cached=14 if unknown_misses else 1, unknown=5 if unknown_misses else 0)
    old = cache_report("baseline", cached=14 if unknown_misses else 0, unknown=5 if unknown_misses else 0)
    if not unknown_misses:
        current.requests[0].first_output_ms = None
    compared = compare_baseline(current, old)
    serving = rows(compared)
    assert SPLIT <= serving.keys()
    empty = serving["first_output_uncached_ms" if unknown_misses else "first_output_cached_ms"]
    assert empty["baseline_samples"] == empty["current_samples"] == 0
    assert empty["baseline"] is empty["current"] is None
    assert empty["status"] == "inconclusive"
    assert empty["reason"].startswith("Needs at least 5 measured samples")
    assert not empty["evidence_ids"]
    assert baseline_check(compared).status == "pass"
    for report in (current, old):
        for record in report.requests:
            record.cached_prompt_tokens = None
    assert baseline_check(compared).metrics == baseline_check(compare_baseline(current, old)).metrics


def test_invalid_completion_alone_cannot_activate_cache_rows():
    current = cache_report(cached=1)
    current.requests[0].valid = False
    compared = compare_baseline(current, cache_report("baseline", cached=0))
    assert not SPLIT.intersection(rows(compared))


@pytest.mark.parametrize("unknown", [0, 5])
def test_empty_cache_cohorts_skip_timing_quality_on_empty_sides(unknown):
    old = cache_report("baseline", cached=19)
    old.observations["generator_max_lag_ms"] = 1234
    serving = rows(compare_baseline(cache_report(unknown=unknown), old))
    uncached = serving["first_output_uncached_ms"]
    assert set(uncached["timing_quality"]) == ({"Current"} if not unknown else set())
    assert "client_delayed" not in [w["code"] for w in uncached["warnings"]]
    assert serving["first_output_cached_ms"]["timing_quality"]["Baseline"]["status"] == "client_delayed"


@pytest.mark.parametrize("current_input,expected", [(0, "fail"), (100, "inconclusive")])
def test_zero_uncached_input_baseline_requires_matching_work(current_input, expected):
    current, old = cache_report(uncached_ms=200), cache_report("baseline")
    for record in old.requests[14:]:
        record.input_tokens = 0
    for record in current.requests[14:]:
        record.input_tokens = current_input
    compared = compare_baseline(current, old)
    uncached = rows(compared)["first_output_uncached_ms"]
    assert uncached["status"] == expected
    assert ("input_work_changed" in [w["code"] for w in uncached["warnings"]]) == bool(current_input)
    assert baseline_check(compared).status == ("pass" if current_input else "fail")


@pytest.mark.parametrize("old_hits,untimed,population", [
    (11, 7, "valid completions"),  # Measured hit shares are similar (11/19 vs 7/12).
    (14, 7, "measured first answers"),  # Reported shares match (14/19 each).
    (11, 0, "measured first answers"),  # Both populations shifted.
])
def test_share_warning_checks_reported_and_measured_hits(old_hits, untimed, population):
    current = cache_report(uncached_ms=200)
    for record in current.requests[:untimed]:
        record.first_output_ms = None
    compared = compare_baseline(current, cache_report("baseline", cached=old_hits))
    serving = rows(compared)
    for metric in SPLIT:
        row = serving[metric]
        assert row["status"] == "inconclusive"
        warnings = [w["message"] for w in row["warnings"] if w["code"] == "cache_share_changed"]
        assert len(warnings) == 1 and population in warnings[0]
    assert baseline_check(compared).status == "pass"


@pytest.mark.parametrize("untimed", [0, 4])
def test_exact_ten_point_hit_share_shift_still_compares(untimed):
    current = cache_report(count=20, cached=12, cached_ms=100)
    for record in current.requests[:untimed]:
        record.first_output_ms = None
    old = cache_report("baseline", count=20, cached=10, cached_ms=100)
    serving = rows(compare_baseline(current, old))
    assert all(serving[metric]["status"] == "pass" for metric in SPLIT)


def test_too_few_cached_samples_is_inconclusive_without_a_not_comparable_count():
    # Equal timings keep the pooled rows comparable while current reports only two cache hits.
    compared = compare_baseline(cache_report(count=8, cached=2, cached_ms=100),
                                cache_report("baseline", cached=5, cached_ms=100))
    serving = rows(compared)
    cached = serving["first_output_cached_ms"]
    assert cached["status"] == "inconclusive"
    assert cached["reason"].startswith("Needs at least 5 measured samples")
    assert cached["change_withheld"]
    assert "observed_change" not in cached
    assert serving["first_output_uncached_ms"]["status"] == "pass"
    check = baseline_check(compared)
    assert check.status == "pass"
    assert check.metrics["excluded_metrics"] == 0
    assert "not comparable" not in check.summary
    reference = compare_baseline(make_report(latency=400, count=19), make_report("baseline", latency=400, count=19))
    assert check.metrics["compared_metrics"] == baseline_check(reference).metrics["compared_metrics"]


@pytest.mark.parametrize("unknown,uncached_ms,expected", [
    (2, 100, "pass"),            # 5% unknown: no warning.
    (8, 100, "inconclusive"),    # 20% unknown: a pass cannot be certified.
    (8, 200, "fail"),            # 20% unknown: a measured regression stays.
])
def test_unknown_cache_evidence_is_counted_and_qualifies_split_rows(unknown, uncached_ms, expected):
    compared = compare_baseline(cache_report(unknown=unknown, uncached_ms=uncached_ms, count=40, cached=24),
                                cache_report("baseline", count=40, cached=24, unknown=unknown))
    row = rows(compared)["first_output_uncached_ms"]
    assert row["cache_unknown_samples"] == {"current": unknown, "baseline": unknown}
    assert row["current_samples"] == 16 - unknown
    codes = [warning["code"] for warning in row["warnings"]]
    assert ("cache_evidence_missing" in codes) is (unknown == 8)
    assert row["status"] == expected
    assert bool(row.get("change_withheld")) is (expected == "inconclusive")


def test_cached_cohort_with_different_requests_is_not_like_for_like():
    current, old = (cache_report(run_id, count=20, cached_ms=100) for run_id in ("current", "baseline"))
    # Both runs send ten of each fixture; the cache hits land on different fixtures.
    for report, fixtures in ((current, "aaaaaaabbbbbbbaaabbb"), (old, "aaaaaaaaaabbbbbbbbbb")):
        for record, fixture in zip(report.requests, fixtures):
            record.fixture_id = fixture
    serving = rows(compare_baseline(current, old))
    assert serving["first_output_ms"]["status"] == "pass"
    cached = serving["first_output_cached_ms"]
    assert cached["status"] == "inconclusive"
    assert cached["change_withheld"]
    assert "requested_work_changed" in [w["code"] for w in cached["warnings"]]


def session_report(run_id, *, mode="live"):
    report = cache_report(run_id)
    report.manifest["config"]["checks"] = ["sessions"]
    report.checks = [CheckResult(id="sessions", target="local", title="Sessions",
                                 status="pass", summary="Recorded", required=True)]
    for index, record in enumerate(report.requests):
        record.check_ids = ["sessions"]
        record.scenario = f"session_{mode}_turn1"
        record.workload = {"mode": mode, "turn_id": 1, "session_id": str(index)}
        record.request_hash = f"history-{index}"
    return report


@pytest.mark.parametrize("mode", ["live", "fixed"])
def test_sessions_cache_cohorts_require_matching_histories(mode):
    current, old = (session_report(run_id, mode=mode) for run_id in ("current", "baseline"))
    # Each history takes the same time in both runs. Only which five miss changes.
    for index, record in enumerate(old.requests):
        record.cached_prompt_tokens = 0 if index < 5 else 80
    compared = compare_baseline(current, old)
    sessions = rows(compared, "sessions")
    assert sessions["first_output_ms"]["status"] == "pass"
    for metric, count in (("first_output_uncached_ms", 5), ("first_output_cached_ms", 14)):
        row = sessions[metric]
        assert row["status"] == "inconclusive"
        assert row["current_samples"] == row["baseline_samples"] == count
        assert row["change_withheld"]
        assert not {"observed_delta", "observed_change", "worsening", "worsening_interval_95"} & row.keys()
        assert "input_work_changed" in [w["code"] for w in row["warnings"]]
    assert baseline_check(compared).status == "pass"


def test_matching_fixed_session_cache_cohorts_keep_a_real_regression():
    current, old = (session_report(run_id, mode="fixed") for run_id in ("current", "baseline"))
    for record in current.requests[14:]:
        record.first_output_ms = 200
    compared = compare_baseline(current, old)
    sessions = rows(compared, "sessions")
    uncached = sessions["first_output_uncached_ms"]
    assert (uncached["baseline"], uncached["current"], uncached["status"]) == (100, 200, "fail")
    assert uncached["observed_change"] == 100
    assert sessions["first_output_cached_ms"]["status"] == "pass"
    assert baseline_check(compared).status == "fail"


@pytest.mark.parametrize("scenario", ["sessions", "multi_user", "arrivals"])
def test_one_sided_cache_cohort_does_not_report_different_histories(scenario):
    from tests.test_multi_user_reporting import live_user_report

    if scenario == "sessions":
        current = session_report("current")
    elif scenario == "multi_user":
        current = live_user_report()
    else:
        current = scheduled_users(60)
    old = current.model_copy(deep=True)
    old.run_id = "baseline"
    for record in current.requests:
        record.cached_prompt_tokens = 60
    for record in old.requests:
        record.cached_prompt_tokens = 0
    compared = compare_baseline(current, old)
    split = [row for row in compared.baseline["targets"][0]["comparisons"] if row["metric"] in SPLIT]
    assert split
    for row in split:
        assert row["status"] == "inconclusive"
        assert row["reason"].startswith("Needs at least 5 measured samples")
        assert {w["code"] for w in row["warnings"]} == {"sample_uncertainty", "cache_share_changed"}


def test_live_sessions_cached_history_changes_cannot_hide_an_uncached_regression():
    current, old = session_report("current"), session_report("baseline")
    for record in current.requests:
        if record.cached_prompt_tokens:
            record.request_hash = f"changed-{record.request_hash}"
        else:
            record.first_output_ms = 200
    compared = compare_baseline(current, old)
    sessions = rows(compared, "sessions")
    assert sessions["first_output_ms"]["status"] == "inconclusive"
    assert sessions["first_output_cached_ms"]["status"] == "inconclusive"
    assert sessions["first_output_uncached_ms"]["status"] == "fail"
    assert baseline_check(compared).status == "fail"


@pytest.mark.parametrize("missing", [None, "", " "])
@pytest.mark.parametrize("mode", ["live", "fixed"])
def test_sessions_missing_hashes_cannot_establish_matching_histories(mode, missing):
    current, old = (session_report(run_id, mode=mode) for run_id in ("current", "baseline"))
    for run in (current, old):
        run.requests[-1].request_hash = missing
    for record in current.requests[14:]:
        record.first_output_ms = 200
    compared = compare_baseline(current, old)
    sessions = rows(compared, "sessions")
    assert sessions["first_output_ms"]["status"] == sessions["first_output_cached_ms"]["status"] == "pass"
    uncached = sessions["first_output_uncached_ms"]
    assert uncached["status"] == "inconclusive"
    assert "missing" in uncached["reason"].lower()
    assert uncached["change_withheld"] and "observed_change" not in uncached
    assert baseline_check(compared).status == "pass"


def test_live_baseline_requires_matching_hash_multiplicities_even_if_current_mode_is_missing():
    current, old = session_report("current"), session_report("baseline")
    for record in current.requests:
        del record.workload["mode"]
    for report, histories in ((current, "aaabb"), (old, "aabbb")):
        for record, history in zip(report.requests[14:], histories):
            record.request_hash = history
    sessions = rows(compare_baseline(current, old), "sessions")
    assert sessions["first_output_uncached_ms"]["status"] == "inconclusive"
    assert sessions["first_output_cached_ms"]["status"] == "pass"


@pytest.mark.parametrize("session_ids", [False, True])
@pytest.mark.parametrize("missing_hash", [False, True])
def test_multi_user_live_history_checks_follow_measured_cache_cohorts(session_ids, missing_hash):
    from tests.test_multi_user_reporting import live_user_report

    current, old = (live_user_report(session_ids=session_ids) for _ in range(2))
    for run in (current, old):
        for record in run.requests:
            record.cached_prompt_tokens = 60 if record.workload["conversation_sequence"] == 1 else 0
            if missing_hash and record.workload["conversation_sequence"] == 2 and record.workload["turn_id"] == 1:
                record.request_hash = " "
    for record in current.requests:
        if record.cached_prompt_tokens:
            record.request_hash = f"changed-{record.request_hash}"
        else:
            record.first_output_ms *= 2
            if record.arrival_first_output_ms is not None:
                record.arrival_first_output_ms *= 2
    compared = compare_baseline(current, old)
    uncached = [row for row in compared.baseline["targets"][0]["comparisons"]
                if row["metric"] == "first_output_uncached_ms"]
    assert uncached
    for row in uncached:
        assert (row["baseline"], row["current"]) == (50, 100)
        assert row["status"] == ("inconclusive" if missing_hash else "fail")
        if missing_hash:
            assert "missing" in row["reason"].lower()
    assert (baseline_check(compared).status == "fail") is not missing_hash


def test_cached_cohort_with_different_uncached_input_is_not_like_for_like():
    current = cache_report()
    for record in current.requests[:14]:
        record.cached_prompt_tokens = 60
    serving = rows(compare_baseline(current, cache_report("baseline")))
    cached = serving["first_output_cached_ms"]
    assert cached["status"] == "inconclusive"
    assert "input_work_changed" in [w["code"] for w in cached["warnings"]]
    assert serving["first_output_uncached_ms"]["status"] == "pass"


def test_split_rows_alone_never_cover_a_check(monkeypatch):
    original = reporting._compare_metric

    def only_split_assessed(name, *args, **kwargs):
        row = original(name, *args, **kwargs)
        if name not in SPLIT:
            row.pop("worsening", None)
            row["status"] = "inconclusive"
        return row

    def prefix_report(run_id):
        report = cache_report(run_id)
        report.manifest["config"]["checks"] = ["prefix"]
        report.checks = [CheckResult(id="prefix", target="local", title="Prompt cache evidence",
                                     status="pass", summary="Recorded", required=True)]
        for record in report.requests:
            record.check_ids = ["prefix"]
        return report

    monkeypatch.setattr(reporting, "_compare_metric", only_split_assessed)
    compared = compare_baseline(prefix_report("current"), prefix_report("baseline"))
    split = rows(compared, "prefix")
    assert split["first_output_uncached_ms"]["status"] == split["first_output_cached_ms"]["status"] == "pass"
    check = baseline_check(compared)
    assert check.status == "inconclusive"
    assert "prefix" in check.summary
    assert check.metrics["compared_metrics"] == 0


def arrival_points(*, current_first=2, missing=False):
    from tests.test_load_test_baseline import arrival_report

    report = arrival_report(count=12)
    report.manifest["config"]["limits"]["min_samples"] = 5
    for index, record in enumerate(report.requests):
        record.cached_prompt_tokens = 32 if index % 2 else 0
        # Dispatch clocks would pass; arrival clocks carry the slowdown.
        record.arrival_first_output_ms = current_first
    if missing:
        report.requests[0].arrival_first_output_ms = None
    return report


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("missing", [False, True])
def test_arrival_load_points_split_on_arrival_clock_and_flag_only_missing_timing(missing):
    current, old = arrival_points(current_first=6, missing=missing), arrival_points()
    compared = compare_baseline(current, old)
    split = [row for row in compared.baseline["targets"][0]["comparisons"]
             if row["metric"] in SPLIT and row["check"] == "load"]
    assert split and len(split) == 2 * len({row["scenario"] for row in split})
    for row in split:
        assert (row["baseline"], row["current"]) == (2, 6)
        # Each split cohort is a part of the first answers, so completeness is judged on all of them.
        flagged = "missing_timing" in [w["code"] for w in row["warnings"]]
        assert flagged is (missing and row["scenario"] == current.requests[0].scenario + ".short_short")
        assert row["status"] == ("inconclusive" if flagged else "fail")


def test_metric_values_split_uses_arrival_clock_and_partitions_first_answers():
    records = [RequestRecord(id=f"r{index}", target="local", fixture_id="f", scenario="s", check_ids=["load"],
                             started_at="now", status="completed", valid=True, elapsed_ms=10, first_output_ms=2,
                             arrival_elapsed_ms=30, arrival_first_output_ms=20 + index, input_tokens=10,
                             cached_prompt_tokens=cached, load_point={"pattern": "poisson"})
               for index, cached in enumerate((0, 5, None, 11, 0))]
    timing = {}
    values = _metric_values(records, timing_records=timing)
    assert values == _metric_values(records)
    assert values["first_output_ms"] == [20, 21, 22, 23, 24]
    assert values["first_output_uncached_ms"] == [20, 24]
    assert values["first_output_cached_ms"] == [21]
    assert [r.id for r in timing["first_output_uncached_ms"]] == ["r0", "r4"]
    assert list(values).index("first_output_uncached_ms") == list(values).index("first_output_ms") + 1


def scheduled_users(cached_tokens, *, hits=2):
    from tests.test_multi_user_reporting import user_report

    report = user_report()
    settings = report.manifest["config"]["multi_user"]
    settings["scenarios"] = ["arrivals"]
    source = report.observations["targets"]["local"]["multi_user"]
    window = source["windows"][0]
    window.update(scenario="arrivals", role="arrivals", offer_accounting={
        "planned": len(report.requests), "offered": len(report.requests), "dispatched": len(report.requests)})
    for request in report.requests:
        request.workload.update(scenario="arrivals", role="arrivals", population=window["population"])
        index = int(request.id.rsplit("-", 1)[1])
        request.cached_prompt_tokens = cached_tokens if index < hits else 0
    source["settings"] = settings
    summary = summarize(source, report.requests)
    report.checks[0].metrics["multi_user"] = summary
    report.checks[0].status = report.overall = summary["status"]
    return report


def test_scheduled_users_compare_uncached_first_answers_when_cached_input_changes():
    # Same cache-hit share; the hits reuse less of the prompt now, so pooled uncached input differs.
    compared = compare_baseline(scheduled_users(60, hits=3), scheduled_users(100, hits=3))
    by_user = {}
    for row in compared.baseline["targets"][0]["comparisons"]:
        if row["check"] == "multi_user" and row["metric"] in {"first_output_ms", "first_output_uncached_ms"}:
            by_user.setdefault(row["user_id"], {})[row["metric"]] = row
    assert by_user
    for user in by_user.values():
        assert user["first_output_ms"]["status"] == "inconclusive"
        assert "input_work_changed" in [w["code"] for w in user["first_output_ms"]["warnings"]]
        assert user["first_output_uncached_ms"]["status"] == "pass"
        assert "input_work_changed" not in [w["code"] for w in user["first_output_uncached_ms"]["warnings"]]


def test_headline_keeps_pooled_rows_unless_a_split_row_fails():
    passing = compare_baseline(cache_report(cached=2, cached_ms=100), cache_report("baseline", cached_ms=100))
    stripped = passing.model_copy(deep=True)
    for target in stripped.baseline["targets"]:
        target["comparisons"] = [row for row in target["comparisons"] if row["metric"] not in SPLIT]
    assert any(row["metric"] in SPLIT and row["status"] != "fail"
               for row in passing.baseline["targets"][0]["comparisons"])
    assert comparison_summary(passing)["rows"] == comparison_summary(stripped)["rows"]

    failing = comparison_summary(compare_baseline(cache_report(uncached_ms=200), cache_report("baseline")))
    first = failing["rows"][0]
    assert first["metric"] == "first_output_uncached_ms"
    assert first["label"] == "First useful output · mostly uncached prompt · median"
    assert first["verdict"] == "Regression detected"


def test_summary_labels_and_unknown_cache_counts():
    compared = compare_baseline(cache_report(unknown=3), cache_report("baseline"))
    projected = []
    for metric in SPLIT:
        row = next(row for row in compared.baseline["targets"][0]["comparisons"] if row["metric"] == metric)
        target = {**compared.baseline["targets"][0], "comparisons": [row], "observed_outputs": []}
        only = compared.model_copy(deep=True)
        only.baseline["targets"] = [target]
        projected.append(comparison_summary(only)["rows"][0])
    by_metric = {row["metric"]: row for row in projected}
    assert by_metric["first_output_cached_ms"]["label"] == "First useful output · mostly cached prompt · median"
    assert by_metric["first_output_uncached_ms"]["label"] == "First useful output · mostly uncached prompt · median"
    assert by_metric["first_output_uncached_ms"]["samples"] == "Baseline n=5 · Current n=2 · 3 unknown cache"
    assert all(row["evidence_section"] == "timing" for row in projected)


def test_performance_view_lists_split_timing_rows():
    from tests.test_performance import summary

    compared = compare_baseline(cache_report(uncached_ms=200), cache_report("baseline"))
    timing = summary(compared)["metrics"]["baseline_timing"]
    assert any(row["metric"] == "first_output_uncached_ms" and row["status"] == "fail" for row in timing["value"])
    assert any(row["metric"] == "first_output_cached_ms" for row in timing["value"])


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_browser_comparison_labels_and_unknown_cache_counts():
    run_render_checks(r"""
for(const [metric,label] of [['first_output_uncached_ms','First useful output · mostly uncached prompt'],['first_output_cached_ms','First useful output · mostly cached prompt']]){
 const row={metric,aggregation:'median',status:'inconclusive',baseline:100,current:110,baseline_samples:40,current_samples:37,
   cache_unknown_samples:{baseline:0,current:3},
   warnings:[{code:'cache_evidence_missing',message:'3 current and 0 baseline first-answer samples lacked usable prompt-cache evidence.'}]};
 const html=comparisonTable([row]);
 assert(html.includes(`<h4>${label}</h4>`));
 assert(html.includes('n=37 · 3 unknown cache'));
 assert(html.includes('<small>n=40</small>'));
 assert(html.includes('Some responses lack prompt-cache evidence.'));
 const share=comparisonTable([{...row,warnings:[{code:'cache_share_changed',message:'The share changed.'}]}]);
 assert(share.includes('Share of mostly cached requests changed between runs.'));
}
""")


def test_changed_cache_hit_share_does_not_fail_the_uncached_row():
    # Baseline without prompt caching; current with it. Current's few uncached requests are the
    # cold first ones, so the uncached row compares different populations rather than a slowdown.
    compared = compare_baseline(cache_report(uncached_ms=200), cache_report("baseline", cached=0))
    serving = rows(compared)
    assert serving["first_output_ms"]["status"] == "pass"
    uncached = serving["first_output_uncached_ms"]
    assert (uncached["baseline"], uncached["current"]) == (100, 200)
    assert uncached["status"] == "inconclusive"
    assert "cache_share_changed" in [w["code"] for w in uncached["warnings"]]
    assert not [row for row in compared.baseline["targets"][0]["comparisons"]
                if row["metric"] in SPLIT and row["status"] == "fail"]


def unmatched_cache_split():
    current = cache_report(uncached_ms=200)
    return compare_baseline(current, cache_report("baseline", cached=0))


def test_unmatched_split_withholds_change_in_json_and_summary():
    compared = unmatched_cache_split()
    payload = json.loads(compared.model_dump_json())
    comparisons = payload["baseline"]["targets"][0]["comparisons"]
    uncached = next(row for row in comparisons if row["metric"] == "first_output_uncached_ms")
    assert uncached["change_withheld"] is True
    assert not {"observed_delta", "observed_change", "worsening", "worsening_interval_95"} & uncached.keys()
    assert (uncached["baseline"], uncached["current"]) == (100, 200)
    assert (uncached["baseline_samples"], uncached["current_samples"]) == (19, 5)
    assert uncached["evidence_ids"] == [request.id for request in compared.requests[14:]]
    assert "share of mostly cached requests" in uncached["reason"]

    # Put the unqualified secondary row in the summary's limited display.
    target = compared.baseline["targets"][0]
    target["comparisons"] = [uncached]
    target["observed_outputs"] = []
    assert comparison_summary(compared)["rows"][0]["change"] == "Not comparable"


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_browser_does_not_recompute_unmatched_cache_split_delta():
    uncached = rows(unmatched_cache_split())["first_output_uncached_ms"]
    run_render_checks(f"""
const html=comparisonTable([{json.dumps(uncached)}]);
assert(html.includes('<dt>Change</dt><dd>Not comparable</dd>'));
assert(!html.includes('+100%'));
assert(!html.includes('95% interval'));
assert(html.includes('Share of mostly cached requests changed between runs.'));
""")


def test_matched_split_keeps_change_when_sample_variation_crosses_threshold():
    current = cache_report()
    for request in current.requests[-2:]:
        request.first_output_ms = 200
    uncached = rows(compare_baseline(current, cache_report("baseline")))["first_output_uncached_ms"]
    assert uncached["status"] == "inconclusive"
    assert "Sample variation" in uncached["reason"]
    assert uncached["observed_change"] == 0
    assert uncached["worsening_interval_95"] == [0, 100]
    assert not uncached.get("change_withheld")


def test_split_rows_keep_the_load_points_shape_mix_qualification():
    import random

    from tests.test_load_test_baseline import concurrent_report

    def build(count, slow):
        run = concurrent_report(count)
        shapes = ["short_short", "long_short"]
        for point in run.checks[0].metrics["points"]:
            point.update(type="mixed", workload="mixed", shape=None,
                         groups=[{"shape": shape, "status": "pass"} for shape in shapes])
            rng = random.Random(42)
            for index, record in enumerate(r for r in run.requests if r.id in point["request_ids"]):
                shape = rng.choices(shapes, weights=[50, 50])[0]
                record.load_point.update(type="mixed", workload="mixed", shape=shape)
                record.fixture_id = "load." + shape
                record.input_tokens = 100
                cached = index % 3 != 0
                record.cached_prompt_tokens = 80 if cached else 0
                record.first_output_ms = 2 if cached or not slow else 4
        return run

    checked = 0
    for old_count in (30, 40, 60):
        for current_count in range(20, 121, 7):
            target = compare_baseline(build(current_count, True), build(old_count, False)).baseline["targets"][0]
            by_key = {(row["scenario"], row["metric"]): row for row in target["comparisons"]}
            for (scenario, metric), row in by_key.items():
                pooled = by_key.get((scenario, "first_output_ms"))
                if metric in SPLIT and pooled and "request_mix_changed" in [w["code"] for w in pooled["warnings"]]:
                    checked += 1
                    assert "request_mix_changed" in [w["code"] for w in row["warnings"]]
                    assert row["status"] != "fail"
    assert checked


def test_terminal_baseline_lines_show_split_samples_and_unknown_cache():
    from tests.summary_fixtures import render_summary

    compared = compare_baseline(cache_report(uncached_ms=200, count=40, cached=24, unknown=3),
                                cache_report("baseline", count=40, cached=24, unknown=3))
    text = " ".join(render_summary(compared)[0].split())
    assert "First useful output · mostly uncached prompt · median" in text
    assert "; Baseline n=13 · 3 unknown cache · Current n=13 · 3 unknown cache" in text
    assert text.count("; Baseline n=") == text.count("· mostly uncached prompt") + text.count("· mostly cached prompt")


def test_conversation_cached_row_keeps_its_uncached_input_check():
    from tests.test_multi_user_reporting import live_user_report

    def conversation(cached_tokens):
        report = live_user_report(session_ids=True)
        for request in report.requests:
            request.cached_prompt_tokens = cached_tokens if request.workload["turn_id"] == 1 else 0
        return report

    target = compare_baseline(conversation(60), conversation(100)).baseline["targets"][0]
    cached = [row for row in target["comparisons"] if row["metric"] == "first_output_cached_ms"]
    assert cached
    for row in cached:
        assert "input_work_changed" in [w["code"] for w in row["warnings"]]
        assert row["status"] != "fail"
