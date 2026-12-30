"""Accepted tested loads remain comparable when optional metrics are sparse."""

import json
import random

import pytest

from giraffe.load_test import test_points as load_points
from giraffe.models import CheckResult, RequestRecord
from giraffe.reporting import compare_baseline
from giraffe.run_wire import api_report
from tests.test_concurrent_load import configuration
from tests.test_web import report as empty_report


pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.mark.parametrize("request_source", ["builtin", "request_pack"])
@pytest.mark.parametrize("load_result", ["absent", "skipped", "empty_points"])
def test_correctness_baseline_ignores_unselected_load_without_cohorts(request_source, load_result):
    from giraffe.models import RunConfig
    from giraffe.request_pack import pack_identity
    from tests.test_reporting import make_report

    current = make_report(count=16)
    values = {
        "targets": current.manifest["config"]["targets"], "checks": ["correctness"],
        "request_source": request_source, "limits": {"regression_percent": 1_000_000},
    }
    if request_source == "request_pack":
        values["request_pack"] = {"version": 1, "cases": [{
            "fixture_id": "answer", "messages": [{"role": "user", "content": "Return 42"}],
            "scorer": "exact", "expected": "42"}]}
    config = RunConfig.model_validate(values)
    current.manifest["config"] = config.model_dump(mode="json")
    if request_source == "request_pack":
        current.manifest["request_pack"] = pack_identity(config)
    assert current.manifest["config"]["checks"] == ["correctness"]
    for index, record in enumerate(current.requests):
        record.check_ids = ["correctness"]
        record.scenario = ("pack_control" if index < 8 else "pack_loaded") if request_source == "request_pack" else "correctness_c4"
        if request_source == "request_pack":
            record.fixture_id = "pack:answer"
    if load_result != "absent":
        current.checks.append(CheckResult(id="load", title="Load test", target="local",
            required=False, status="skipped", summary="Not selected.",
            metrics={} if load_result == "skipped" else {"points": []}))
    previous = current.model_copy(deep=True)
    previous.run_id = "baseline"
    before = current.model_dump_json(), previous.model_dump_json()

    compared = compare_baseline(current, previous)

    assert compared.baseline["status"] == compared.overall == "pass"
    target = compared.baseline["targets"][0]
    assert "load_test" not in target
    assert target["comparisons"] and all(row["status"] == ("inconclusive" if row["aggregation"] == "p95" and min(row["current_samples"], row["baseline_samples"]) < 20 else "pass")
                                       for row in target["comparisons"])
    assert (current.model_dump_json(), previous.model_dump_json()) == before


def arrival_report(shapes=("short_short",), *, concurrent=False, count=None):
    config = configuration(limits={"min_samples": 5 if concurrent else 100}, load={
        "combinations": {"selected": list(shapes)},
        "patterns": {"concurrent": {"enabled": concurrent, "levels": [1, 4]}, "constant": {"enabled": not concurrent},
                     "rates": [10, 50]},
    })
    report = empty_report(config)
    report.manifest.update(timing_measurement_version=2,
        fixture_pack={"version": "1", "builtin_sha256": "fixed", "workload_fixture_sha256": "a" * 64},
        effective_checks={"load": config.load_test.model_dump()}, effective_traffic=None,
        load_shape={}, run_location={})
    report.requests = []
    points = load_points(config.load_test)
    for point in points:
        sample_count = count if count is not None else int(point["rate"])
        records = [RequestRecord(id=f'{point["id"]}-{index}', target="local",
            fixture_id=f'load.{point["shape"]}', scenario=point["id"], check_ids=["load"],
            started_at="now", status="completed", valid=True, score=True,
            input_chars=256, input_tokens=64, output="K7P4", output_chars=4, output_tokens=1,
            elapsed_ms=10, first_output_ms=2, arrival_elapsed_ms=10, arrival_first_output_ms=2,
            load_point={**point, "point_id": point["id"], "role": "request"})
            for index in range(sample_count)]
        point.update(status="pass", dispatched=sample_count, scheduled=None if concurrent else sample_count,
            server_evidenced_concurrency=point['level'] if concurrent else None, not_sent=0, cancelled=0,
            request_ids=[row.id for row in records],
            groups=[{"shape": point["shape"], "status": "pass"}])
        report.requests.extend(records)
    report.checks = [CheckResult(id="load", title="Load test", target="local", status="pass",
        summary="All tested arrival rates accepted.", metrics={"points": points,
        "highest_accepted": [{"source": "primary", "type": "combinations", "bursts": False,
                              "pattern": "concurrent" if concurrent else "constant", "workload": shape,
                              "value": 4 if concurrent else 50,
                              "label": "Highest accepted concurrency" if concurrent else "Highest accepted request rate"}
                             for shape in shapes]})]
    return report


def lose_rate(report, *, shape="short_short", status="fail"):
    point = next(point for point in report.checks[0].metrics["points"]
                 if point["shape"] == shape and point["rate"] == 50)
    point["status"] = point["groups"][0]["status"] = status
    report.checks[0].metrics["highest_accepted"][0]["value"] = 10
    return point


def test_losing_accepted_rate_fails_baseline_without_bootstrap_sample_minimum():
    old = arrival_report()
    current = old.model_copy(deep=True)
    point = lose_rate(current)
    compared = compare_baseline(current, old)
    assert compared.baseline["status"] == compared.overall == "fail"
    target = compared.baseline["targets"][0]
    assert target["comparisons"] and all(row["status"] == "inconclusive" for row in target["comparisons"])
    comparison = target["load_test"]
    assert comparison["status"] == "fail"
    assert comparison["baseline_highest_accepted"][0]["value"] == 50
    assert comparison["current_highest_accepted"][0]["value"] == 10
    assert [row["status"] for row in comparison["points"]] == ["pass", "fail"]
    assert next(check for check in compared.checks if check.id == "baseline").evidence_ids == point["request_ids"]


@pytest.mark.parametrize("pooled_current", [False, True])
def test_pooled_arrival_rates_cannot_establish_an_acceptance_gain_or_loss(pooled_current):
    clean = arrival_report(count=5)
    pooled = clean.model_copy(deep=True)
    point = lose_rate(pooled)
    # Older rounded point IDs could link a failed point to both rates' requests.
    point.update(request_ids=[r.id for r in pooled.requests], dispatched=len(pooled.requests))

    compared = compare_baseline(pooled, clean) if pooled_current else compare_baseline(clean, pooled)
    load = compared.baseline["targets"][0]["load_test"]
    assert [row["acceptance_change"] for row in load["points"]] == ["unchanged_accepted", "work_changed"]
    assert load["points"][1]["status"] == "inconclusive"


def test_load_acceptance_qualifies_only_the_point_with_changed_stream_options():
    baseline = arrival_report(count=5)
    baseline.manifest["config"]["limits"]["min_samples"] = 2
    for record in baseline.requests:
        record.stream = True
        record.requested_stream_logprobs = record.requested_stream_usage = True
    current = baseline.model_copy(deep=True)
    point = lose_rate(current)
    for record in current.requests:
        if record.id in point["request_ids"]:
            record.requested_stream_logprobs = False
            record.arrival_elapsed_ms = 130

    compared = compare_baseline(current, baseline).baseline
    target = compared["targets"][0]
    assert not target["reasons"] and target["status"] == "inconclusive"
    assert [row["acceptance_change"] for row in target["load_test"]["points"]] == ["unchanged_accepted", "work_changed"]
    # The changed 50 req/s work carries no reason prose but still bounds the verdict.
    assert target["reason_details"] == []
    assert target["comparability"] == compared["comparability"] == "not_comparable"
    latency_rows = {row["load_point"]["rate"]: row for row in target["comparisons"] if row["metric"] == "latency_ms"}
    assert latency_rows[10]["status"] == "pass"
    assert latency_rows[50]["status"] == "inconclusive"
    assert any(warning["code"] == "stream_options_changed" for warning in latency_rows[50]["warnings"])


@pytest.mark.parametrize("missing_current", [False, True])
def test_browser_load_acceptance_preserves_loss_or_missing_evidence_under_filters(missing_current):
    from tests.test_ux_results import run_render_checks

    old = arrival_report()
    old.manifest["config"]["limits"]["min_samples"] = 5
    current = old.model_copy(deep=True)
    if missing_current:
        current.checks[0].metrics = {"points": []}
    else:
        lose_rate(current)
    compared = compare_baseline(current, old)
    target = compared.baseline["targets"][0]
    assert all(row["status"] == ("inconclusive" if row["aggregation"] == "p95" and min(row["current_samples"], row["baseline_samples"]) < 20 else "pass")
                                       for row in target["comparisons"])
    assert target["load_test"]["status"] == ("inconclusive" if missing_current else "fail")
    run_render_checks(r"""
const value=VALUE,missing=MISSING;
state.detail={report:value};
for(const filter of ['all','with_warnings','without_warnings']){
  runViewState.comparisonFilter=filter;runViewState.comparisonCheck='correctness';
  const html=renderComparison(value);
  assert.match(html,/id="results-load-acceptance"/);
  assert.match(html,/Tested load acceptance/);
  assert.match(html,/Highest accepted request rate \(tested\)/);
  assert.match(html,/50 requests\/second/);
  if(missing){
    assert.match(html,/This level was not tested in the current/);assert.match(html,/Not tested in current/);assert.doesNotMatch(html,/<strong>Lost<\/strong>/);
    assert.match(html,/Not established/);
  }else{
    assert.match(html,/10 requests\/second/);
    assert.match(html,/previously acceptable tested load now fails; current:/);
    assert.match(html,/1 lost/);assert.match(html,/<strong>Lost<\/strong>/);
    assert.match(html,/<th scope="col">Change<\/th>/);assert.match(html,/<th scope="col">Reason<\/th>/);
  }
}
assert(resultsSections().some(section=>section[0]==='load-acceptance'));
""".replace("VALUE", json.dumps(api_report(compared)))
        .replace("MISSING", json.dumps(missing_current)))


@pytest.mark.parametrize("missing_side", ["current", "baseline"])
def test_missing_load_cohorts_preserve_only_previously_accepted_levels(missing_side):
    current = arrival_report()
    previous = current.model_copy(deep=True)
    missing = current if missing_side == "current" else previous
    missing.checks[0].metrics = {"points": []}

    compared = compare_baseline(current, previous)

    assert compared.baseline["status"] == 'inconclusive'  # Metric samples remain below their minimum.
    expected = 'inconclusive'
    comparison = compared.baseline["targets"][0]["load_test"]
    assert comparison["status"] == expected
    assert len(comparison['points']) == 2
    assert all(row['acceptance_change'] == f'not_tested_in_{missing_side}' for row in comparison['points'])


@pytest.mark.parametrize("change", ["inconclusive", "truncated", "missing_shape", "configuration"])
def test_incomplete_or_changed_load_cannot_claim_lost_accepted_rate(change):
    old = arrival_report()
    current = old.model_copy(deep=True)
    point = lose_rate(current)
    if change == "inconclusive":
        point["status"] = point["groups"][0]["status"] = "inconclusive"
    elif change == "truncated":
        point["status"] = point["groups"][0]["status"] = "pass"
        point["cut_short"] = True
    elif change == "missing_shape":
        point["groups"][0]["shape"] = "long_short"
    else:
        current.manifest["config"]["load_test"]["patterns"]["rates"] = [10, 100]
    compared = compare_baseline(current, old)
    # A qualified lower-rate point cannot establish preservation of the
    # previously accepted higher rate. Ordinary metric coverage stays separate.
    assert compared.baseline["status"] == "inconclusive"
    assert compared.baseline["targets"][0]["load_test"]["status"] == "inconclusive"
    if change != "configuration":
        assert compared.baseline["targets"][0]["load_test"]["points"][0]["status"] == "pass"
        assert compared.baseline["targets"][0]["load_test"]["points"][1]["status"] == "inconclusive"
        assert "Preservation of previously accepted load is unverified" in compared.baseline["targets"][0]["summary"]
    assert not next(check for check in compared.checks if check.id == "baseline").evidence_ids


def test_matching_shapes_are_not_collapsed_at_the_same_tested_arrival_rate():
    shapes = ("short_short", "long_short", "short_long")
    old = arrival_report(shapes)
    current = old.model_copy(deep=True)
    point = lose_rate(current, shape="long_short")
    compared = compare_baseline(current, old)
    rows = compared.baseline["targets"][0]["load_test"]["points"]
    assert len(rows) == 6
    assert {(row["current"]["shape"], row["current"]["rate"]) for row in rows} == {
        (shape, rate) for shape in shapes for rate in (10, 50)}
    failed = [row for row in rows if row["status"] == "fail"]
    assert len(failed) == 1 and failed[0]["current"]["id"] == point["id"]
    assert compared.baseline["status"] == "fail"


@pytest.mark.parametrize("change", ["input_chars", "requested_max_tokens", "missing_metadata"])
def test_same_config_with_changed_or_missing_actual_request_work_cannot_establish_acceptance_loss(change):
    old = arrival_report()
    current = old.model_copy(deep=True)
    point = lose_rate(current)
    record = next(row for row in current.requests if row.id in point["request_ids"])
    if change == "missing_metadata":
        current.requests.remove(record)
    else:
        setattr(record, change, getattr(record, change) + 1)
    compared = compare_baseline(current, old)
    # Unchanged lower-rate acceptance cannot verify the previously accepted
    # higher rate when its actual request work is missing or different.
    assert compared.baseline["status"] == "inconclusive"
    rows = compared.baseline["targets"][0]["load_test"]["points"]
    assert rows[0]["status"] == "pass"
    affected = next(row for row in rows if row["current"]["id"] == point["id"])
    assert affected["status"] == "inconclusive"
    assert affected["reason"] == {"missing_metadata": "Dispatched request metadata is incomplete.",
                                  "input_chars": "Requested work differs: input identities.",
                                  "requested_max_tokens": "Requested work differs: requested output caps."}[change]
    assert not next(check for check in compared.checks if check.id == "baseline").evidence_ids


@pytest.mark.parametrize("change", ["intact", "changed_input", "missing_record", "wrong_count",
                                    "duplicate_reference", "duplicate_record"])
def test_load_comparison_retains_unsent_evidence_separately_from_dispatch_count(change):
    old = arrival_report(count=3)
    current = old.model_copy(deep=True)
    point = lose_rate(current, status="inconclusive")
    point.update(dispatched=2, not_sent=1, reason_code="not_dispatched",
                 reason="A request could not be prepared locally.")
    unsent = current.requests[-1]
    unsent.status, unsent.valid, unsent.score = "failed", False, None
    unsent.sent, unsent.not_dispatched = False, True
    if change == "changed_input":
        unsent.input_chars += 1
    elif change == "missing_record":
        current.requests.remove(unsent)
    elif change == "wrong_count":
        point["dispatched"] = 3
    elif change == "duplicate_reference":
        point["request_ids"].append(unsent.id)
    elif change == "duplicate_record":
        current.requests[-2].id = current.requests[-3].id

    row = compare_baseline(current, old).baseline["targets"][0]["load_test"]["points"][1]
    if change == "intact":
        assert row["acceptance_change"] == "not_established_in_current"
        assert row["current"]["valid"] == row["current"]["dispatched"] == 2
        assert row["evidence_ids"] == point["request_ids"]
    else:
        assert row["acceptance_change"] == "work_changed"
        assert row["reason"] == ("Requested work differs: input identities." if change == "changed_input"
                                 else "Dispatched request metadata is incomplete.")


def test_observed_mixed_share_variation_does_not_change_work_within_each_shape():
    old = arrival_report()
    for point in old.checks[0].metrics["points"]:
        point.update(type="mixed", workload="mixed", shape=None)
        point["groups"] = [{"shape": shape, "status": "pass"}
                           for shape in ("short_short", "long_short")]
        for index, record in enumerate(row for row in old.requests if row.id in point["request_ids"]):
            record.load_point["shape"] = "long_short" if index % 2 else "short_short"
            record.fixture_id = "load." + record.load_point["shape"]
            record.input_chars = 512 if index % 2 else 256
    current = old.model_copy(deep=True)
    point = current.checks[0].metrics["points"][1]
    point["status"] = point["groups"][0]["status"] = "fail"
    # A completion-driven random mix can observe different shape counts while
    # each shape's prompt size and output cap remain identical between runs.
    changed = next(row for row in current.requests if row.id in point["request_ids"]
                   and row.load_point["shape"] == "short_short")
    changed.load_point["shape"] = "long_short"
    changed.fixture_id, changed.input_chars = "load.long_short", 512
    compared = compare_baseline(current, old)
    assert compared.baseline["status"] == "fail"
    rows = compared.baseline["targets"][0]["load_test"]["points"]
    assert [row["status"] for row in rows] == ["pass", "fail"]


# Fake inference clients in this module use the matching local tokenizer.


def test_failed_baseline_does_not_block_observed_metric_comparison():
    old = arrival_report()
    old.manifest['config']['limits']['min_samples'] = 5
    for point in old.checks[0].metrics['points']:
        point['status'] = point['groups'][0]['status'] = 'fail'
    old.checks[0].status = 'fail'
    old.checks[0].metrics['highest_accepted'] = []
    current = old.model_copy(deep=True)
    compared = compare_baseline(current, old)
    assert compared.baseline['status'] == 'pass'
    assert compared.overall == 'fail'
    assert compared.baseline['acceptance'] == {'baseline': 'fail', 'current': 'fail'}
    target = compared.baseline['targets'][0]
    assert target['load_test']['reason_code'] == 'no_accepted_baseline'
    assert target['load_test']['status'] == 'inconclusive'
    assert all(row['status'] == 'inconclusive' for row in target['load_test']['points'])
    assert target['comparisons']
    assert all(row['status'] == ('inconclusive' if row['aggregation'] == 'p95' and min(row['current_samples'], row['baseline_samples']) < 20 else 'pass')
               for row in target['comparisons'])


def test_failed_baseline_with_too_few_samples_still_has_no_regression_verdict():
    old = arrival_report()  # min_samples=100, greater than either tested cohort
    for point in old.checks[0].metrics['points']:
        point['status'] = point['groups'][0]['status'] = 'fail'
    old.checks[0].status = 'fail'
    old.checks[0].metrics['highest_accepted'] = []
    compared = compare_baseline(old.model_copy(deep=True), old)
    assert compared.baseline['status'] == 'inconclusive'
    assert compared.baseline['targets'][0]['comparisons'][0]['current'] is not None


def concurrent_report(count=12):
    report = arrival_report(concurrent=True, count=count)
    for record in report.requests:
        record.workload['input_preparation'] = {
            'target_tokens': 128, 'method': 'tokenizer', 'tokenizer': 'test'}
    return report


def test_calibrated_concurrency_compares_counts_and_character_jitter():
    old, current = concurrent_report(10), concurrent_report(12)
    for record in current.requests:
        record.input_chars += 4
    target = compare_baseline(current, old).baseline['targets'][0]
    assert not target['reasons']
    assert target['load_test']['status'] == 'pass'
    timing = [row for row in target['comparisons'] if row['metric'] == 'latency_ms']
    assert len(timing) == 2 and all(row['status'] == 'pass' for row in timing)
    assert timing[1]['baseline_samples'] == 10 and timing[1]['current_samples'] == 12
    assert timing[1]['load_point']['level'] == 4
    assert all(row['load_point']['shape'] == 'short_short' for row in target['observed_outputs'])


@pytest.mark.parametrize('change', ['target_tokens', 'method', 'tokenizer', 'chat_template', 'count_scope', 'token_count_scope', 'encoding', 'uncalibrated', 'fixture_id', 'stream', 'requested_max_tokens'])
def test_different_load_work_still_blocks_metrics_and_acceptance(change):
    old, current = concurrent_report(), concurrent_report()
    if change == 'uncalibrated':
        current.requests[0].workload.clear()
        current.requests[0].input_chars += 4
    elif change in {'target_tokens', 'method', 'tokenizer', 'chat_template', 'count_scope', 'token_count_scope', 'encoding'}:
        current.requests[0].workload['input_preparation'][change] = 256 if change == 'target_tokens' else 'different'
    else:
        setattr(current.requests[0], change, {'fixture_id': 'different', 'stream': False, 'requested_max_tokens': 100}[change])
    target = compare_baseline(current, old).baseline['targets'][0]
    assert not target['reasons'] and target['load_exclusions']
    assert target['load_test']['status'] == 'inconclusive'
    assert not any(row['load_point']['level'] == 1 for row in target['comparisons'])


@pytest.mark.parametrize('baseline_status,current_status,change,status', [
    ('pass', 'pass', 'unchanged_accepted', 'pass'),
    ('fail', 'fail', 'unchanged_not_accepted', 'inconclusive'),
    ('pass', 'fail', 'lost', 'fail'),
    ('fail', 'pass', 'gained', 'pass'),
    ('inconclusive', 'pass', 'accepted_baseline_not_established', 'inconclusive'),
    ('inconclusive', 'fail', 'not_established_in_baseline', 'inconclusive'),
    ('pass', 'inconclusive', 'not_established_in_current', 'inconclusive'),
    ('inconclusive', 'inconclusive', 'not_established', 'inconclusive'),
])
def test_load_acceptance_changes(baseline_status, current_status, change, status):
    old, current = concurrent_report(), concurrent_report()
    for run, outcome in [(old, baseline_status), (current, current_status)]:
        point = run.checks[0].metrics['points'][1]
        point['status'] = point['groups'][0]['status'] = outcome
        if outcome == 'inconclusive':
            point.update(reason_code='load_not_delivered', server_evidenced_concurrency=1,
                         reason='Requested concurrency not delivered.')
    target = compare_baseline(current, old).baseline['targets'][0]
    comparison = target['load_test']
    row = comparison['points'][1]
    assert row['acceptance_change'] == change and row['status'] == status
    assert comparison['status'] == ('fail' if change == 'lost' else 'inconclusive' if change == 'not_established_in_current' else 'pass')
    assert comparison['summary_counts'][change] == (2 if change == 'unchanged_accepted' else 1)
    if baseline_status == 'inconclusive':
        assert row['baseline_acceptance'] == 'not_established'
    if change == 'gained':
        assert 'newly accepted' in target['summary']
    if baseline_status == 'inconclusive' and current_status == 'pass':
        assert 'not delivered' in row['reason']
        timing = next(r for r in target['comparisons'] if r['load_point']['level'] == 4 and r['metric'] == 'latency_ms')
        warning = next(w for w in timing['warnings'] if w['code'] == 'load_not_delivered')
        assert 'Baseline' in warning['message'] and 'Server queueing is not established' in warning['message']
        assert timing['status'] == 'inconclusive'


@pytest.mark.parametrize('share,changed', [(6, False), (7, True)])
def test_load_request_mix_warns_only_above_ten_percentage_points(share, changed):
    old, current = concurrent_report(10), concurrent_report(10)
    for run, split in [(old, 5), (current, share)]:
        for point in run.checks[0].metrics['points']:
            for index, record in enumerate(r for r in run.requests if r.id in point['request_ids']):
                record.fixture_id = 'a' if index < split else 'b'
    target = compare_baseline(current, old).baseline['targets'][0]
    assert not target['reasons'] and target['load_test']['status'] == 'pass'
    for row in target['comparisons']:
        assert ('request_mix_changed' in [w['code'] for w in row['warnings']]) == changed
        assert row['status'] == ('inconclusive' if changed or row['aggregation'] == 'p95' and min(row['current_samples'], row['baseline_samples']) < 20 else 'pass')


@pytest.mark.parametrize('metric', ['correctness_rate', 'error_rate', 'valid_completion_rate'])
def test_seeded_case_mix_qualifies_aggregate_rates_without_losing_observations(metric):
    old, current = concurrent_report(5), concurrent_report(200)
    choices = [random.Random(6637 + index).choices([True, False], weights=[10, 90])[0]
               for index in range(200)]
    for run in (old, current):
        for point in run.checks[0].metrics['points']:
            records = [record for record in run.requests if record.id in point['request_ids']]
            for record, easy in zip(records, choices):
                record.fixture_id = 'easy' if easy else 'hard'
                if metric == 'correctness_rate':
                    record.score = easy
                elif not easy:
                    record.status = 'failed' if metric == 'error_rate' else 'cancelled'
                    record.valid = False
                    record.score = None
    before = old.model_dump_json(), current.model_dump_json()

    target = compare_baseline(current, old).baseline['targets'][0]

    # Both fixtures behave identically in both runs; only their shares changed.
    assert target['status'] != 'fail'
    rows = [row for row in target['comparisons'] if row['metric'] == metric]
    assert len(rows) == 2
    for row in rows:
        expected = (0.865, 0.2) if metric == 'error_rate' else (0.135, 0.8)
        assert (row['current'], row['baseline']) == pytest.approx(expected)
        assert (row['current_samples'], row['baseline_samples']) == (200, 5)
        assert row['worsening'] == pytest.approx(66.5)
        assert row['worsening_interval_95'] == pytest.approx([25.5, 90])
        assert row['status'] == 'inconclusive'
        assert [warning['code'] for warning in row['warnings']] == ['request_mix_changed']
        assert len(row['evidence_ids']) == 200
    assert (old.model_dump_json(), current.model_dump_json()) == before


def test_rate_regression_in_matching_cohort_survives_mix_warning_elsewhere():
    old, current = concurrent_report(10), concurrent_report(10)
    for run, share in [(old, 5), (current, 8)]:
        point = run.checks[0].metrics['points'][1]
        for index, record in enumerate(r for r in run.requests if r.id in point['request_ids']):
            record.fixture_id = 'easy' if index < share else 'hard'
            record.score = index < share
    for record in current.requests:
        if record.load_point['level'] == 1:
            record.score = False

    target = compare_baseline(current, old).baseline['targets'][0]

    rows = {row['load_point']['level']: row for row in target['comparisons']
            if row['metric'] == 'correctness_rate'}
    assert target['status'] == 'fail'
    assert rows[1]['status'] == 'fail' and rows[1]['warnings'] == []
    assert (rows[1]['current'], rows[1]['baseline']) == (0, 1)
    assert rows[4]['status'] == 'inconclusive'
    assert [warning['code'] for warning in rows[4]['warnings']] == [
        'sample_uncertainty', 'request_mix_changed']


@pytest.mark.parametrize('count,changed', [(36, False), (37, True)])
def test_seeded_mixed_window_prefixes_qualify_every_shape_timing(count, changed):
    old, current = concurrent_report(16), concurrent_report(count)
    shapes = ['short_short', 'long_short']
    for run in (old, current):
        for point in run.checks[0].metrics['points']:
            point.update(type='mixed', workload='mixed', shape=None,
                         groups=[{'shape': shape, 'status': 'pass'} for shape in shapes])
            rng = random.Random(42)
            for record in (r for r in run.requests if r.id in point['request_ids']):
                shape = rng.choices(shapes, weights=[50, 50])[0]
                record.load_point.update(type='mixed', workload='mixed', shape=shape)
                record.fixture_id = 'load.' + shape
                record.elapsed_ms = 20 if run is current else 10
    target = compare_baseline(current, old).baseline['targets'][0]
    timing = [row for row in target['comparisons'] if row['metric'] in {'latency_ms', 'first_output_ms'}]
    assert len(timing) == 8 and not target['load_exclusions']
    assert target['load_test']['status'] == 'pass'
    for row in timing:
        assert row['status'] == ('inconclusive' if changed else 'fail' if row['metric'] == 'latency_ms' else 'pass')
        assert ('request_mix_changed' in [warning['code'] for warning in row['warnings']]) == changed
        assert (row['baseline_samples'], row['current_samples']) in {(9, 17), (7, count - 17)}
        if row['metric'] == 'latency_ms':
            assert (row['baseline'], row['current'], row['observed_change']) == (10, 20, 100)

    # These per-shape windows have fewer than 20 samples, so no p95 rows are emitted.
    assert not [row for row in target['comparisons'] if row['aggregation'] == 'p95']


def test_load_delivery_warning_preserves_low_sample_reason_and_measurements():
    old, current = concurrent_report(2), concurrent_report(2)
    server_limited(old.checks[0].metrics['points'][1])
    target = compare_baseline(current, old).baseline['targets'][0]
    timing = next(r for r in target['comparisons'] if r['load_point']['level'] == 4 and r['metric'] == 'latency_ms')
    assert timing['status'] == 'inconclusive' and timing['current'] == timing['baseline'] == 10
    assert timing['warnings'][0] == {'code': 'sample_uncertainty', 'message': 'Needs at least 5 measured samples in each run.'}
    assert 'load_not_delivered' in [w['code'] for w in timing['warnings']]


@pytest.mark.parametrize('side', ['baseline', 'current'])
@pytest.mark.parametrize('incomplete', ['cut_short', 'not_run', 'not_sent', 'insufficient_responses'])
def test_incomplete_nonfailing_load_cannot_establish_a_loss_or_gain(side, incomplete):
    old, current = concurrent_report(), concurrent_report()
    run = old if side == 'baseline' else current
    point = run.checks[0].metrics['points'][1]
    point['status'] = point['groups'][0]['status'] = 'pass'
    if incomplete == 'insufficient_responses':
        point['status'] = point['groups'][0]['status'] = 'inconclusive'
        point.update(reason_code=incomplete, reason='Too few valid responses.')
    else:
        point[incomplete] = True if incomplete != 'not_sent' else 1
    comparison = compare_baseline(current, old).baseline['targets'][0]['load_test']
    row = comparison['points'][1]
    assert row['acceptance_change'] == ('accepted_baseline_not_established' if side == 'baseline' else 'not_established_in_current')
    assert row['status'] == 'inconclusive'
    assert comparison['status'] == ('pass' if side == 'baseline' else 'inconclusive')


@pytest.mark.parametrize('side', ['baseline', 'current'])
@pytest.mark.parametrize('coverage_flag', ['cut_short', 'not_sent'])
@pytest.mark.parametrize('reason_code', ['timing', 'error_rate'])
def test_recorded_load_failure_precedes_incomplete_coverage(side, coverage_flag, reason_code):
    old, current = concurrent_report(), concurrent_report()
    point = (old if side == 'baseline' else current).checks[0].metrics['points'][1]
    point['status'] = point['groups'][0]['status'] = 'fail'
    point.update(reason_code=reason_code, reason='A configured acceptance criterion failed.')
    point[coverage_flag] = True if coverage_flag == 'cut_short' else 1
    target = compare_baseline(current, old).baseline['targets'][0]
    comparison = target['load_test']
    row = comparison['points'][1]
    change, status = ('gained', 'pass') if side == 'baseline' else ('lost', 'fail')
    assert row['acceptance_change'] == change
    assert row['status'] == comparison['status'] == target['status'] == status
    assert reason_code in row['reason']


@pytest.mark.parametrize('interference_only', [True, False])
@pytest.mark.parametrize('change', ['work_changed', 'missing_group'])
def test_uncovered_interference_exclusion_makes_target_inconclusive(interference_only, change):
    old = concurrent_report()
    for point in old.checks[0].metrics['points'][:2 if interference_only else 1]:
        point.update(type='interference', workload='interference', pattern='interference')
        for index, record in enumerate(r for r in old.requests if r.id in point['request_ids']):
            phase = 'baseline' if index % 2 else 'probe'
            record.scenario = point['id'] + '.' + phase
            record.load_point.update(type='interference', workload='interference', pattern='interference',
                                     phase=phase, role='short_stream')
    current = old.model_copy(deep=True)
    original = compare_baseline(current, old).baseline['targets'][0]
    assert original['status'] == 'pass'
    record = current.requests[0]
    if change == 'work_changed':
        record.requested_max_tokens += 1
    else:
        current.requests = [r for r in current.requests if r.scenario != record.scenario]
    target = compare_baseline(current, old).baseline['targets'][0]
    assert target['status'] == 'inconclusive'
    assert target['load_exclusions']
    exclusion = target['load_exclusions'][0]
    assert exclusion['load_point']['pattern'] == 'interference'
    assert exclusion['reason'] in target['summary']
    assert any(exclusion['reason'] in reason for reason in target['reasons'])
    if interference_only:
        assert 'load_test' not in target
    else:
        assert target['load_test']['status'] == 'pass'


def test_load_exclusion_without_acceptance_rows_cannot_pass():
    old = concurrent_report()
    old.checks[0].metrics = {'points': []}
    current = old.model_copy(deep=True)
    current.requests[0].requested_max_tokens += 1
    target = compare_baseline(current, old).baseline['targets'][0]
    assert 'load_test' not in target and target['status'] == 'inconclusive'
    assert target['load_exclusions'][0]['reason'] in target['summary']


def test_gain_without_any_accepted_baseline_has_a_passing_gained_summary():
    old, current = concurrent_report(), concurrent_report()
    for point in old.checks[0].metrics['points']:
        point['status'] = point['groups'][0]['status'] = 'fail'
        point.update(reason_code='timing', reason='Response timing exceeded the limit.')
    old.checks[0].metrics['highest_accepted'] = []
    comparison = compare_baseline(current, old).baseline['targets'][0]['load_test']
    assert comparison['status'] == 'pass'
    assert comparison['summary_counts']['gained'] == 2
    assert 'newly accepted' in comparison['reason'] and 'reason_code' not in comparison


@pytest.mark.parametrize('outcome,change,status', [('fail', 'lost', 'fail'),
    ('inconclusive', 'not_established_in_current', 'inconclusive')])
def test_gained_level_cannot_hide_lost_or_unverified_baseline_acceptance(outcome, change, status):
    old, current = concurrent_report(), concurrent_report()
    old_point, current_point = old.checks[0].metrics['points'][1], current.checks[0].metrics['points'][0]
    old_point['status'] = old_point['groups'][0]['status'] = 'fail'
    current_point['status'] = current_point['groups'][0]['status'] = outcome
    target = compare_baseline(current, old).baseline['targets'][0]
    comparison = target['load_test']
    # A gain at another level cannot establish preservation of accepted load.
    assert comparison['status'] == target['status'] == status
    assert comparison['summary_counts']['gained'] == comparison['summary_counts'][change] == 1
    assert '1 tested load(s) newly accepted' in target['summary']
    assert target['summary'].count(comparison['reason']) == 1


QUEUED_EVIDENCE = {'multi_chunk_streams': 8, 'required_streams': 8, 'first_answer_p50_ms': 300,
                   'completion_p50_ms': 400, 'baseline_first_answer_p50_ms': 10,
                   'baseline_completion_p50_ms': 100, 'stalled_fraction': 0, 'window_ms': 10_000}


def server_limited(point):
    from giraffe.load_test import delivery_cause
    point['status'] = point['groups'][0]['status'] = 'inconclusive'
    point.update(reason_code='load_not_delivered', reason='Requested concurrency not delivered.',
                 client_mean_inflight=point['level'], server_evidenced_concurrency=1,
                 concurrency_reason=None, delivery_evidence=dict(QUEUED_EVIDENCE))
    point['delivery_cause'] = delivery_cause(point, True)
    assert point['delivery_cause'] == 'serialised'


@pytest.mark.parametrize('baseline_status,current_status,change,status', [
    ('limited', 'pass', 'gained', 'pass'), ('pass', 'limited', 'lost', 'fail'),
    ('fail', 'limited', 'unchanged_not_accepted', 'inconclusive'),
    ('limited', 'fail', 'unchanged_not_accepted', 'inconclusive'),
    ('pass', 'fail', 'lost', 'fail')])
def test_server_capacity_shortfall_and_failure_are_established_not_accepted(baseline_status, current_status, change, status):
    old, current = concurrent_report(), concurrent_report()
    for run, outcome in [(old, baseline_status), (current, current_status)]:
        point = run.checks[0].metrics['points'][1]
        if outcome == 'limited':
            server_limited(point)
        else:
            point['status'] = point['groups'][0]['status'] = outcome
            point.update(server_evidenced_concurrency=1, reason_code='timing' if outcome == 'fail' else 'criteria_met')
    comparison = compare_baseline(current, old).baseline['targets'][0]['load_test']
    row = comparison['points'][1]
    assert row['acceptance_change'] == change and row['status'] == status
    assert comparison['status'] == ('fail' if change == 'lost' else 'pass')
    assert row['baseline']['valid'] == row['baseline']['dispatched'] == 12
    assert row['baseline']['required'] == 2
    if 'limited' in (baseline_status, current_status) and change in {'gained', 'lost'}:
        assert 'the endpoint did not run requests in parallel at 4 requested concurrent requests' in row['reason']


@pytest.mark.parametrize('reason_code', ['insufficient_responses', 'client_delay', 'context_exceeded', 'cached_input', 'load_not_delivered', 'cut_short'])
def test_unestablished_baseline_pass_is_accepted_now_without_a_gain(reason_code):
    old, current = concurrent_report(), concurrent_report()
    point = old.checks[0].metrics['points'][1]
    point.update(status='blocked' if reason_code == 'context_exceeded' else 'inconclusive',
                 reason_code=reason_code, reason='Original baseline reason.', valid=2,
                 server_evidenced_concurrency=0, client_mean_inflight=1)
    point['groups'][0]['status'] = point['status']
    if reason_code == 'cut_short':
        point.update(status='pass', reason_code='criteria_met', reason='Per-response criteria met.', cut_short=True)
    comparison = compare_baseline(current, old).baseline['targets'][0]['load_test']
    row = comparison['points'][1]
    assert row['acceptance_change'] == 'accepted_baseline_not_established'
    assert row['status'] == 'inconclusive' and comparison['summary_counts'].get('gained', 0) == 0
    assert 'requested concurrency not delivered' not in row['reason']
    if reason_code == 'cut_short':
        assert 'cut short' in row['reason'] and 'criteria met' not in row['reason']
    else:
        assert 'Original baseline reason' in row['reason'] and reason_code in row['reason']


def test_nonstream_level_one_pass_is_established_without_stream_concurrency_evidence():
    old, current = concurrent_report(), concurrent_report()
    for run in (old, current):
        run.checks[0].metrics['points'][0]['server_evidenced_concurrency'] = 0
        for record in run.requests:
            record.stream = False
    comparison = compare_baseline(current, old).baseline['targets'][0]['load_test']
    assert comparison['points'][0]['acceptance_change'] == 'unchanged_accepted'
    assert comparison['status'] == 'pass'
    assert not any(w['code'] == 'load_not_delivered' for row in compare_baseline(current, old).baseline['targets'][0]['comparisons'] for w in row['warnings'])


@pytest.mark.parametrize('side,latency,expected', [('baseline', 10, 'inconclusive'),
    ('baseline', 100, 'inconclusive'), ('current', 10, 'inconclusive'), ('current', 100, 'fail')])
def test_not_delivered_metric_qualification_depends_on_side(side, latency, expected):
    old, current = concurrent_report(), concurrent_report()
    server_limited((old if side == 'baseline' else current).checks[0].metrics['points'][1])
    for record in current.requests:
        if record.load_point['level'] == 4:
            record.elapsed_ms = latency
    compared = compare_baseline(current, old)
    target = compared.baseline['targets'][0]
    row = next(row for row in target['comparisons'] if row['metric'] == 'latency_ms' and row['load_point']['level'] == 4)
    assert row['status'] == expected
    assert any(w['code'] == 'load_not_delivered' and 'the endpoint did not run requests in parallel at 4 requested concurrent requests' in w['message'] for w in row['warnings'])
    if expected != 'fail':
        assert not any(r['status'] == 'fail' for r in target['comparisons'])


@pytest.mark.parametrize('side', ['baseline', 'current', 'both'])
@pytest.mark.parametrize('latency', [10, 100])
@pytest.mark.parametrize('delivery', ['qualified', 'unqualified', 'legacy_missing'])
def test_scoring_failure_preserves_independent_delivery_qualification(side, latency, delivery):
    from giraffe.load_test import assess_point
    from giraffe.models import RunConfig
    from giraffe.runner import _Run

    old, current = concurrent_report(), concurrent_report()
    for label, report in [('baseline', old), ('current', current)]:
        config = RunConfig.model_validate(report.manifest['config'])
        run = _Run(config, None, None)
        point = report.checks[0].metrics['points'][1]
        affected = side in {label, 'both'}
        duration = latency if label == 'current' else 10
        point.update(sending_start_ms=0, sending_end_ms=3 * duration)
        records = [record for record in report.requests if record.id in point['request_ids']]
        for index, record in enumerate(records):
            start = index // 4 * duration
            record.timing_start_ms = record.dispatch_ms = start
            record.completed_ms = start + duration
            record.elapsed_ms = duration
            record.first_output_ms, record.stream_end_ms = 2, duration
            record.score = not affected
            if affected and delivery != 'qualified':
                # Four client requests overlap, but their answer streams do not.
                record.first_output_ms = index % 4 * duration / 4
                record.stream_end_ms = record.first_output_ms + duration / 8
        assess_point(run, config.targets[0], config.load_test, point, records)
        assert point['client_mean_inflight'] == 4
        assert point['load_qualified'] is (not affected or delivery == 'qualified')
        assert point['reason_code'] == ('correctness' if affected else 'criteria_met')
        if affected and delivery == 'legacy_missing':
            del point['load_qualified']

    target = compare_baseline(current, old).baseline['targets'][0]
    timing = next(row for row in target['comparisons']
                  if row['metric'] == 'latency_ms' and row['load_point']['level'] == 4)
    unqualified = delivery == 'unqualified'
    expected = 'fail' if latency == 100 else 'pass'
    if unqualified and (side != 'current' or expected == 'pass'):
        expected = 'inconclusive'
    assert timing['status'] == expected
    warnings = [warning for warning in timing['warnings'] if warning['code'] == 'load_not_delivered']
    labels = {'Current', 'Baseline'} if side == 'both' else {side.title()}
    assert {warning['message'].split()[0] for warning in warnings} == (labels if unqualified else set())
    for warning in warnings:
        # Non-overlapping streams without a queue baseline do not establish a server limit.
        assert 'Server queueing is not established' in warning['message']
    acceptance = target['load_test']['points'][1]
    assert acceptance['acceptance_change'] == {
        'baseline': 'gained', 'current': 'lost', 'both': 'unchanged_not_accepted'}[side]
    assert 'correctness' in acceptance['reason']


def test_arrival_false_concurrency_flag_does_not_qualify_delivered_timing():
    old, current = arrival_report(count=100), arrival_report(count=100)
    for report in (old, current):
        for point in report.checks[0].metrics['points']:
            # assess_point's concurrency flag has no meaning for arrival rates.
            assert point['pattern'] == 'constant' and point['level'] is None
            point['load_qualified'] = False
    rows = compare_baseline(current, old).baseline['targets'][0]['comparisons']
    assert rows and all(row['status'] == 'pass' for row in rows)
    assert not any(warning['code'] == 'load_not_delivered' for row in rows for warning in row['warnings'])


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_preserved_metric_failure_displays_verdict_and_delivery_warning():
    from tests.test_ux_results import run_render_checks

    old, current = concurrent_report(), concurrent_report()
    server_limited(current.checks[0].metrics['points'][1])
    for record in current.requests:
        if record.load_point['level'] == 4:
            record.elapsed_ms = 100
    target = compare_baseline(current, old).baseline['targets'][0]
    row = next(row for row in target['comparisons'] if row['metric'] == 'latency_ms' and row['load_point']['level'] == 4)
    assert row['status'] == 'fail' and row['observed_change'] == 900
    run_render_checks('const row=' + json.dumps(row) + ";" + r'''
const html=comparisonTable([row]);
assert.match(html,/Regression detected/);
assert(html.includes(row.warnings[0].message));
''')


@pytest.mark.parametrize('mode,peak', [('buffered', 0), ('nonstream', 0), ('missing_end', 0), ('serial_output', 1)])
@pytest.mark.parametrize('side', ['baseline', 'current', 'both'])
def test_native_stream_evidence_qualification_controls_gain_or_loss(mode, peak, side):
    from giraffe.load_test import assess_point
    from giraffe.models import RunConfig
    from giraffe.runner import _Run

    old, current = concurrent_report(), concurrent_report()
    for label, report in [('baseline', old), ('current', current)]:
        unavailable = side in {label, 'both'}
        config = RunConfig.model_validate(report.manifest['config'])
        config.stream = not (unavailable and mode == 'nonstream')
        run = _Run(config, None, None)
        point = report.checks[0].metrics['points'][1]
        point.update(sending_start_ms=0, sending_end_ms=300)
        records = [r for r in report.requests if r.id in point['request_ids']]
        for index, record in enumerate(records):
            start = index // 4 * 100
            record.stream = config.stream
            record.timing_start_ms = record.dispatch_ms = start
            record.completed_ms = start + 100
            record.elapsed_ms = 100
            record.first_output_ms = 100 if unavailable and mode == 'buffered' else 2
            record.stream_end_ms = None if unavailable and mode == 'missing_end' else 100
            if unavailable and mode == 'serial_output':
                record.first_output_ms = index % 4 * 20 + 2
                record.stream_end_ms = record.first_output_ms + 10
        assess_point(run, config.targets[0], config.load_test, point, records)
        assert point['client_mean_inflight'] == 4
        assert point['server_evidenced_concurrency'] == (peak if unavailable else 4)
        assert point['reason_code'] == ('load_not_delivered' if unavailable else 'criteria_met')
    row = compare_baseline(current, old).baseline['targets'][0]['load_test']['points'][1]
    # Non-overlapping output alone (no multi-chunk streams, no 1-concurrent queue
    # baseline) does not establish a server limit, so neither side counts as a loss.
    assert point['delivery_cause'] in (None, 'few_streams', 'no_stream')
    for label in ('baseline', 'current'):
        assert row[label + '_acceptance'] == ('not_established' if side in {label, 'both'} else 'pass')
    assert row['acceptance_change'] not in {'gained', 'lost', 'unchanged_not_accepted'}
    assert 'at most' not in row['reason']


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
@pytest.mark.parametrize('status', ['fail', 'pass', 'inconclusive'])
def test_historical_load_comparison_renders_recorded_status(status):
    from giraffe.models import RunReport
    from tests.test_ux_results import run_render_checks

    old, current = arrival_report(), arrival_report()
    lose_rate(current, status=status)
    compared = compare_baseline(current, old)
    comparison = compared.baseline['targets'][0]['load_test']
    for row in comparison['points']:
        row.pop('acceptance_change')
    # Saved reports predate acceptance_change; loading must preserve their verdict.
    target = RunReport.model_validate_json(compared.model_dump_json()).baseline['targets'][0]
    row = target['load_test']['points'][1]
    assert row['status'] == status
    expected = 'Recorded: ' + status.capitalize()
    run_render_checks('const target=' + json.dumps(target) + ';const expected=' + json.dumps(expected) + ';' + r'''
const html=renderLoadAcceptance([target]);
assert(html.includes(expected));
assert(html.includes(target.load_test.points[1].reason));
assert(!html.includes('Newly accepted') && !html.includes('Still accepted'));
''')


@pytest.mark.parametrize('change', ['gained', 'lost'])
@pytest.mark.parametrize('mixed_shapes', [False, True])
def test_shifted_work_or_shape_mix_prevents_attributing_acceptance_change(change, mixed_shapes):
    old, current = concurrent_report(10), concurrent_report(10)
    failing = (old if change == 'gained' else current).checks[0].metrics['points'][1]
    failing['status'] = failing['groups'][0]['status'] = 'fail'
    for run, share in [(old, 5), (current, 8)]:
        point = run.checks[0].metrics['points'][1]
        for index, record in enumerate(r for r in run.requests if r.id in point['request_ids']):
            record.fixture_id = 'a' if index < share else 'b'
            if mixed_shapes:
                record.load_point['shape'] = 'short_short' if index < share else 'long_short'
        if mixed_shapes:
            point['groups'] = [{'shape': shape, 'status': point['status']} for shape in ('short_short', 'long_short')]
    comparison = compare_baseline(current, old).baseline['targets'][0]['load_test']
    row = comparison['points'][1]
    assert row['acceptance_change'] == 'work_changed' and row['status'] == 'inconclusive'
    assert row['reason'] == 'Request mix shifted by more than 10 percentage points; acceptance change is not attributable.'
    assert comparison['summary_counts'].get(change, 0) == 0


SCOPE = 'Short input → Short output · maintained concurrency '
UNMATCHED = ('1 load level(s) could not be matched between the runs. Rerun both with matching requests to compare them; '
             'longer load windows help saved prompts match.')


def set_acceptance(run, status, *levels):
    for point in run.checks[0].metrics['points']:
        if point['level'] in levels:
            point['status'] = point['groups'][0]['status'] = status


def level_records(run, level):
    return [record for record in run.requests if record.load_point['level'] == level]


def change_prompts(run, *levels):
    for level in levels:
        level_records(run, level)[0].fixture_id = 'different'


def drop_level(run, level):
    metrics = run.checks[0].metrics
    metrics['points'] = [point for point in metrics['points'] if point['level'] != level]
    run.requests = [record for record in run.requests if record.load_point['level'] != level]


def send_nothing(run, level):
    point = next(point for point in run.checks[0].metrics['points'] if point['level'] == level)
    point.update(status='inconclusive', dispatched=0, request_ids=[], groups=[])
    run.requests = [record for record in run.requests if record.load_point['level'] != level]


def compared_levels(current, old):
    from giraffe.reporting import comparison_summary

    compared = compare_baseline(current, old)
    target = compared.baseline['targets'][0]
    check = next(check for check in compared.checks if check.id == 'baseline')
    return target, comparison_summary(compared)['load_levels'], check.reasons


@pytest.mark.parametrize('baseline_status', ['fail', 'inconclusive'])
def test_work_exclusion_for_unaccepted_baseline_makes_target_inconclusive(baseline_status):
    old, current = concurrent_report(), concurrent_report()
    for run in (old, current):
        set_acceptance(run, baseline_status, 4)
    change_prompts(current, 4)
    target, sentences, reasons = compared_levels(current, old)
    assert target['status'] == target['load_test']['status'] == 'inconclusive'
    assert [row['comparison'] for row in target['load_test']['points']] == ['compared', 'excluded']
    assert sentences == [f'Load levels compared: {SCOPE}1.',
                         f'Load levels not compared: {SCOPE}4 (Requested work differs: fixtures).']
    assert target['load_test']['reason'].endswith(UNMATCHED)
    assert 'Preservation' not in target['load_test']['reason']
    assert reasons[0].code == 'baseline_load_acceptance_unverified' and reasons[0].params['unmatched_levels'] == 1
    assert not target['reasons'] and target['load_exclusions']
    assert target['load_exclusions'][0]['load_point']['level'] == 4
    assert 'fixtures' in target['load_exclusions'][0]['reason']


def test_every_matched_level_is_named_as_compared():
    target, sentences, _ = compared_levels(concurrent_report(), concurrent_report())
    assert target['status'] == 'pass' and sentences == ['All 2 tested load levels were compared.']
    assert not any('unmatched' in row for row in target['load_test']['points'])


@pytest.mark.parametrize('accepted', [True, False])
def test_excluding_every_level_cannot_conclude(accepted):
    old, current = concurrent_report(), concurrent_report()
    if not accepted:
        for run in (old, current):
            set_acceptance(run, 'fail', 1, 4)
    change_prompts(current, 1, 4)
    target, sentences, _ = compared_levels(current, old)
    assert target['status'] == 'inconclusive'
    assert sentences == [f'Load levels not compared: {SCOPE}1, 4 (Requested work differs: fixtures).']
    assert '2 load level(s) could not be matched' in target['summary']
    assert ('Preservation of previously accepted load is unverified.' in target['summary']) == accepted


@pytest.mark.parametrize('regression', ['metric', 'lost_level'])
def test_regression_alongside_an_excluded_level_fails_and_lists_the_exclusion(regression):
    old, current = concurrent_report(), concurrent_report()
    if regression == 'metric':
        for record in level_records(current, 1):
            record.elapsed_ms = 100
    else:
        set_acceptance(current, 'fail', 1)
    change_prompts(current, 4)
    target, sentences, _ = compared_levels(current, old)
    assert target['status'] == 'fail'
    assert target['load_test']['status'] == ('fail' if regression == 'lost_level' else 'inconclusive')
    assert sentences == [f'Load levels compared: {SCOPE}1.',
                         f'Load levels not compared: {SCOPE}4 (Requested work differs: fixtures).']


@pytest.mark.parametrize('status,expected', [('pass', 'pass'), ('fail', 'inconclusive')])
def test_shifted_mix_excludes_a_level_unless_both_runs_accepted_it(status, expected):
    old, current = concurrent_report(10), concurrent_report(10)
    for run, share in [(old, 5), (current, 7)]:
        set_acceptance(run, status, 4)
        for index, record in enumerate(level_records(run, 4)):
            record.fixture_id = 'a' if index < share else 'b'
    target, sentences, _ = compared_levels(current, old)
    assert target['status'] == target['load_test']['status'] == expected
    assert sentences == (['All 2 tested load levels were compared.'] if status == 'pass' else [
        f'Load levels compared: {SCOPE}1.',
        f'Load levels not compared: {SCOPE}4 (Request mix shifted by more than 10 percentage points).'])


@pytest.mark.parametrize('change,side,status,reason', [
    (drop_level, 'baseline', 'pass', 'Not tested in the baseline run'),
    (drop_level, 'current', 'inconclusive', 'Not tested in the current run'),
    (send_nothing, 'baseline', 'pass', 'No requests were sent in the baseline run'),
    (send_nothing, 'current', 'inconclusive', 'No requests were sent in the current run')])
def test_level_with_requests_from_one_run_blocks_only_when_the_baseline_sent_them(change, side, status, reason):
    old, current = concurrent_report(), concurrent_report()
    set_acceptance(old, 'fail', 4)
    change(old if side == 'baseline' else current, 4)
    target, sentences, reasons = compared_levels(current, old)
    assert target['status'] == target['load_test']['status'] == status
    assert sentences == [f'Load levels compared: {SCOPE}1.', f'Load levels not compared: {SCOPE}4 ({reason}).']
    assert [row.params['unmatched_levels'] for row in reasons] == ([1] if status == 'inconclusive' else [])


@pytest.mark.parametrize('only_level', [True, False])
@pytest.mark.parametrize('side,change,status', [('current', 'lost', 'fail'), ('baseline', 'gained', 'pass')])
def test_level_that_failed_before_sending_is_compared_on_acceptance_only(side, change, status, only_level):
    old, current = concurrent_report(), concurrent_report()
    run = current if side == 'current' else old
    send_nothing(run, 4)
    run.checks[0].metrics['points'][1].update(status='fail', reason_code='calibration_failed',
                                              reason='Input calibration failed.',
                                              groups=[{'shape': 'short_short', 'status': 'fail'}])
    if only_level:
        for report in (old, current):
            drop_level(report, 1)
    target, sentences, _ = compared_levels(current, old)
    row = target['load_test']['points'][-1]
    assert (target['status'], row['acceptance_change'], row['comparison']) == (status, change, 'acceptance_only')
    assert sentences == ([] if only_level else [f'Load levels compared: {SCOPE}1.']) + [
        f'Load levels compared on acceptance only: {SCOPE}4 (No requests were sent in the {side} run).']
    assert 'could not be matched' not in target['summary']


def noisy_cached_report(count=24, *, cached_ms=95):
    """One level whose pooled metrics all vary too much to conclude, so only cached and uncached rows can."""
    run = concurrent_report(count)
    drop_level(run, 1)
    set_acceptance(run, 'inconclusive', 4)
    for index, record in enumerate(level_records(run, 4)):
        cached = index % 2 == 0
        record.stream, record.input_tokens, record.cached_prompt_tokens = True, 100, 90 if cached else 0
        record.first_output_ms = record.arrival_first_output_ms = (cached_ms if cached else 965) + index % 3
        record.elapsed_ms = record.arrival_elapsed_ms = 1000 if index % 4 < 2 else 5000
        record.score = index % 4 != 3
        if index % 8 > 5:
            record.status, record.valid, record.score = 'failed', False, None
    return run


@pytest.mark.parametrize('cached_ms,status,comparison', [(173, 'fail', 'compared'), (95, 'inconclusive', 'insufficient')])
def test_level_that_fails_only_on_cached_first_answers_is_compared(cached_ms, status, comparison):
    target, sentences, _ = compared_levels(noisy_cached_report(cached_ms=cached_ms), noisy_cached_report())
    concluded = {row['metric']: row['status'] for row in target['comparisons'] if row['status'] != 'inconclusive'}
    assert concluded == {'first_output_uncached_ms': 'pass', 'first_output_cached_ms': 'fail' if status == 'fail' else 'pass'}
    assert target['status'] == status
    assert [row['comparison'] for row in target['load_test']['points']] == [comparison]
    assert sentences == (['The tested load level was compared.'] if status == 'fail' else [
        f'Load levels with too little evidence: {SCOPE}4; see comparison details.'])


@pytest.mark.parametrize('matched', [True, False])
def test_any_metric_that_alone_fails_a_level_marks_it_compared(monkeypatch, matched):
    from giraffe import reporting

    old, current = noisy_cached_report(32), noisy_cached_report(32)  # Enough completed answers for p95 rows.
    if not matched:  # The level's saved result differs, but its requests still give metrics.
        current.checks[0].metrics['points'][0]['groups'] = [{'shape': 'long_short', 'status': 'inconclusive'}]
    metrics = {row['metric'] for row in compared_levels(current, old)[0]['comparisons']}
    assert metrics >= {'latency_ms', 'latency_p95_ms', 'error_rate', 'correctness_rate', *reporting._CACHE_SPLIT_METRICS}
    for metric in metrics:
        def only_failure(name, *args, **kwargs):
            return ({'metric': name, 'status': 'fail', 'worsening': 90, 'worsening_interval_95': [80, 99], 'reason': 'Slower.'}
                    if name == metric else {'metric': name, 'status': 'inconclusive', 'reason': 'Varies.'})
        monkeypatch.setattr(reporting, '_compare_metric', only_failure)
        target, _, _ = compared_levels(current, old)
        assert [row['metric'] for row in target['comparisons'] if row['status'] == 'fail'] == [metric]
        assert (target['status'], target['load_test']['points'][0]['comparison']) == (
            'fail', 'compared' if matched else 'partial'), metric


@pytest.mark.parametrize('dispatched', [None, 0])
def test_baseline_dispatch_count_that_its_records_contradict_cannot_pass(dispatched):
    old, current = concurrent_report(), concurrent_report()
    set_acceptance(old, 'fail', 4)
    set_acceptance(current, 'fail', 4)
    change_prompts(current, 4)
    old.checks[0].metrics['points'][1]['dispatched'] = dispatched
    target, sentences, reasons = compared_levels(current, old)
    assert target['status'] == target['load_test']['status'] == 'inconclusive'
    assert sentences == [f'Load levels compared: {SCOPE}1.',
                         f'Load levels not compared: {SCOPE}4 (Dispatched request metadata is incomplete).']
    assert reasons[0].params['unmatched_levels'] == 1


def test_matched_level_with_too_little_evidence_keeps_the_verdict():
    old, current = concurrent_report(), concurrent_report()
    for run in (old, current):
        point = run.checks[0].metrics['points'][1]
        run.requests = [r for r in run.requests if r.id not in point['request_ids'][2:]]
        point.update(request_ids=point['request_ids'][:2], dispatched=2)
        set_acceptance(run, 'inconclusive', 4)
    target, sentences, _ = compared_levels(current, old)
    assert target['status'] == 'pass'
    assert sentences == [f'Load levels compared: {SCOPE}1.',
                         f'Load levels with too little evidence: {SCOPE}4; see comparison details.']


@pytest.mark.parametrize('errors,status', [(False, 'inconclusive'), (True, 'fail')])
def test_level_with_changed_stream_options_is_partly_compared(errors, status):
    old, current = concurrent_report(), concurrent_report()
    for run in (old, current):
        set_acceptance(run, 'fail', 4)
        for record in run.requests:
            record.stream = record.requested_stream_logprobs = record.requested_stream_usage = True
    for record in level_records(current, 4):
        record.requested_stream_logprobs = False
        if errors:
            record.status, record.valid, record.score = 'failed', False, None
    target, sentences, _ = compared_levels(current, old)
    assert target['status'] == status
    row = target['load_test']['points'][1]
    assert row['comparison'] == 'partial'
    assert sentences == [f'Load levels compared: {SCOPE}1.',
                         f"Load levels partly compared: {SCOPE}4 ({row['unmatched'].rstrip('.')})."]


def test_load_level_sentences_group_rates_bursts_and_reasons():
    from giraffe.reporting import load_level_sentences

    def row(rate, comparison, **values):
        point = {'shape': 'short_short', 'pattern': 'constant', 'level': None, 'rate': rate, 'bursts': values.pop('bursts', None)}
        return {'current': point, 'baseline': None, 'comparison': comparison, **values}

    scope = 'Short input → Short output · constant arrivals · '
    assert load_level_sentences({'load_test': {'points': [
        row(1, 'compared'), row(2.5, 'compared'), row(1, 'compared', bursts={'factor': 2}),
        row(5.0, 'compared'), row(5.000001, 'excluded', unmatched='First.'),
        row(10, 'excluded', unmatched='Second.')]}}) == [
        f'Load levels compared: {scope}1, 2.5, 5 requests/second; {scope}1 requests/second + bursts.',
        f'Load levels not compared: {scope}5.000001 requests/second (First); {scope}10 requests/second (Second).']


def test_load_level_sentences_separate_workloads_that_share_a_shape():
    from giraffe.reporting import load_level_sentences

    def row(kind, level, comparison, **values):
        point = {'type': kind, 'shape': 'long_short', 'pattern': 'concurrent', 'level': level, 'rate': None}
        return {'current': point, 'baseline': None, 'comparison': comparison, **values}

    scope = 'Long input → Short output · maintained concurrency '
    assert load_level_sentences({'load_test': {'points': [
        row('combinations', 1, 'compared'), row('combinations', 4, 'compared'),
        row('stress', 1, 'compared'), row('stress', 4, 'excluded', unmatched='First.')]}}) == [
        f'Load levels compared: {scope}1, 4; Token stress · {scope}1.',
        f'Load levels not compared: Token stress · {scope}4 (First).']


def excluded_level_reports(status):
    old, current = concurrent_report(), concurrent_report()
    old.run_id = 'before'
    if status != 'pass':
        change_prompts(current, 4)
    if status == 'fail':
        for record in level_records(current, 1):
            record.elapsed_ms = 100
    return current, old


@pytest.mark.parametrize('status,exit_code', [('pass', 0), ('fail', 1), ('inconclusive', 2)])
def test_every_python_surface_shows_the_same_load_level_sentences(tmp_path, capsys, status, exit_code):
    import html
    import xml.etree.ElementTree as ET

    from giraffe.ci_output import write_junit
    from giraffe.cli import main
    from giraffe.report_export import _noscript
    from giraffe.reporting import comparison_summary, write_report
    from giraffe.summary_model import build_run_summary
    from giraffe.summary_text import extra_section

    current, old = excluded_level_reports(status)
    compared = compare_baseline(current, old)
    comparison = comparison_summary(compared)
    sentences = comparison['load_levels']
    assert len(sentences) == (1 if status == 'pass' else 2)

    args = ['compare', str(write_report(current, tmp_path / 'after')), '--baseline',
            str(write_report(old, tmp_path / 'before'))]
    capsys.readouterr()
    assert main(args) == exit_code
    lines = capsys.readouterr().out.splitlines()
    verdict = next(index for index, line in enumerate(lines) if line.startswith(f'Comparison: {status}.'))
    assert lines[verdict - len(sentences):verdict] == sentences
    assert main([*args, '--output-format', 'json']) == exit_code
    assert json.loads(capsys.readouterr().out)['comparison']['load_levels'] == sentences

    summary = build_run_summary(compared)
    section = next(section for section in summary.sections if section.kind == 'baseline')
    assert extra_section(summary, section)[1][1:len(sentences) + 1] == [(1, sentence) for sentence in sentences]

    write_junit(compared, tmp_path / 'junit.xml')
    case = ET.parse(tmp_path / 'junit.xml').find(".//testcase[@name='baseline']")
    assert case.find('system-out').text.splitlines()[1:] == sentences

    fallback = _noscript(compared, 'report.json', comparison)
    assert all(f'<p>{html.escape(sentence)}</p>' in fallback for sentence in sentences)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
@pytest.mark.parametrize('status', ['pass', 'fail', 'inconclusive'])
def test_run_page_shows_load_level_sentences_with_the_comparison_reason(status):
    from giraffe.run_wire import api_report
    from tests.test_ux_results import run_render_checks

    value = api_report(compare_baseline(*excluded_level_reports(status)))
    value['comparison_summary']['load_levels'].append('Escaped <b>level</b>.')
    run_render_checks('const value=' + json.dumps(value) + ';' + r"""
state.detail={id:'run',report:value};
const html=renderBaselineSummary(value,'pass'),{load_levels,reason}=value.comparison_summary;
if(value.baseline.status==='inconclusive')for(const text of [reason,...load_levels])
  assert(html.includes(`<p class="comparison-summary-reason">${escape(text)}</p>`),html);
else{
  assert(html.includes(`${escape([reason,...load_levels].join(' '))}</p>`),html);
  assert(!html.includes('<p class="comparison-summary-reason">'));
}
assert(!html.includes('<b>level'));
""")


def test_load_level_sentences_name_the_target_on_multi_target_runs():
    from giraffe.reporting import comparison_summary

    compared = compare_baseline(concurrent_report(), concurrent_report())
    compared.baseline['targets'].append({**compared.baseline['targets'][0], 'target': 'second'})
    assert comparison_summary(compared)['load_levels'] == [
        'local: All 2 tested load levels were compared.', 'second: All 2 tested load levels were compared.']


@pytest.mark.parametrize('field,value,change', [('client_mean_inflight', 3.6, 'gained'),
    ('client_mean_inflight', 3.59, 'accepted_baseline_not_established'),
    ('server_evidenced_concurrency', None, 'accepted_baseline_not_established'),
    ('concurrency_reason', 'Non-streaming responses cannot establish overlap.', 'accepted_baseline_not_established')])
def test_server_shortfall_requires_client_occupancy_and_stream_evidence(field, value, change):
    old, current = concurrent_report(), concurrent_report()
    point = old.checks[0].metrics['points'][1]
    from giraffe.load_test import delivery_cause
    server_limited(point)
    point[field] = value
    point['delivery_cause'] = delivery_cause(point, True)
    row = compare_baseline(current, old).baseline['targets'][0]['load_test']['points'][1]
    assert row['acceptance_change'] == change


@pytest.mark.parametrize('field', ['chat_template', 'count_scope', 'token_count_scope', 'encoding'])
def test_missing_calibration_metadata_differs_from_present_null(field):
    old, current = concurrent_report(), concurrent_report()
    for record in current.requests:
        record.workload['input_preparation'][field] = None
    target = compare_baseline(current, old).baseline['targets'][0]
    assert len(target['load_exclusions']) == 2 and not target['comparisons']
    assert target['load_test']['status'] == 'inconclusive'


@pytest.mark.parametrize("limited_side, before, after, verdict", [
    ("baseline", "Fail", "Pass", "Better"), ("current", "Pass", "Fail", "Worse"),
])
@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_html_load_acceptance_uses_qualified_outcomes_not_raw_point_status(limited_side, before, after, verdict):
    from tests.test_ux_results import run_render_checks

    old, current = concurrent_report(), concurrent_report()
    run = old if limited_side == "baseline" else current
    point = run.checks[0].metrics['points'][1]
    server_limited(point)
    target = compare_baseline(current, old).baseline['targets'][0]
    row = target['load_test']['points'][1]
    assert row[limited_side]['status'] == 'inconclusive'
    assert row[limited_side + '_acceptance'] == 'fail'
    # The change follows the qualified acceptance (fail), not the raw point status (inconclusive).
    change = {'Better': 'Newly accepted', 'Worse': 'Lost'}[verdict]
    run_render_checks('const target=' + json.dumps({'target': 'local', 'load_test': {'points': [row]}}) + ';const change='
                      + json.dumps(change) + ';' + r'''
const html=renderLoadAcceptance([target]);
assert(html.includes(`>${change}<`),html);
assert(html.includes('the endpoint did not run requests in parallel at 4 requested concurrent requests'),html);
''')
