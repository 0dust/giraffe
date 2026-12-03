"""Final Load test groups, baseline clocks and retained historical rendering."""

import pytest
from giraffe.reporting import _groups, _metric_values, compare_baseline
from tests.clock_helpers import seam_time
from tests.test_concurrent_load import configuration, perform
from tests.test_web import report as empty_report
from tests.virtual_clock import run_virtual
from tests.test_concurrent_load import run_load_virtual


pytestmark = pytest.mark.usefixtures("local_tokenizer")


async def saved_report(interference=False):
    settings = {'combinations': {'enabled': False}, 'pass_criteria': {'max_completion_ms': 1000}}
    settings.update({'interference': {'enabled': True}, 'schedule': {'levels': [2]}}
                    if interference else {'mixed': {'enabled': True, 'shares': {'short_short': 50, 'long_short': 50}}})
    config = configuration(limits={'min_samples': 2}, load=settings)
    run, check, _, _ = await perform(config)
    report = empty_report(config)
    report.requests, report.checks = run.records, [check]
    report.manifest.update(timing_measurement_version=2,
        fixture_pack={'version': '1', 'builtin_sha256': 'fixed', 'workload_fixture_sha256': 'a' * 64},
        effective_checks={'load': config.load_test.model_dump()}, effective_traffic=None, load_shape={}, run_location={})
    return report


def test_final_load_columns_and_old_scenario_renderer(monkeypatch, tmp_path):
    async def virtual_body():
        from giraffe.models import CheckResult
        from giraffe.report_html import write_report_html
        from giraffe.reporting import write_report
        from tests.test_report_export import rendered_text

        report = await saved_report()
        write_report(report, tmp_path)
        assert write_report_html(tmp_path).status == "written"
        text = rendered_text(tmp_path)
        for phrase in ("Requested vs observed mix", "Actual input median", "Client peak inflight",
                       "% errors; OK responses plus invalid completions, failures and timeouts",
                       "highest tested, not an absolute capacity limit"):
            assert phrase in text, phrase
        old = report.model_copy(deep=True)
        old.checks = [CheckResult(id='concurrency', title='Concurrent workloads', target='local', status='pass',
            summary='Saved report', metrics={'scenarios': {'size_matrix': {'title': 'Old size matrix',
            'status': 'pass', 'summary': 'Saved legacy results', 'metrics': {}}}})]
        legacy = tmp_path / "legacy"
        write_report(old, legacy)
        assert write_report_html(legacy).status == "written"
        text = rendered_text(legacy)
        assert 'Old size matrix' in text and 'Saved legacy results' in text

    run_load_virtual(monkeypatch, virtual_body())


def test_changed_load_settings_block_baseline_comparison(monkeypatch):
    async def virtual_body():
        report = await saved_report()
        old = report.model_copy(deep=True)
        old.manifest['config']['load_test']['patterns']['poisson']['seed'] += 1
        compared = compare_baseline(report, old)
        assert compared.baseline['status'] == 'inconclusive'
        assert 'Run setting load_test differs.' in compared.baseline['targets'][0]['reasons']

    run_load_virtual(monkeypatch, virtual_body())


def test_final_mixed_baseline_compares_each_shape_group_independently(monkeypatch):
    async def virtual_body():
        report = await saved_report()
        groups = _groups(report.requests, 'local')
        shapes = {scenario.rsplit('.', 1)[-1] for check, scenario in groups if check == 'load'}
        assert shapes == {'short_short', 'long_short'}
        compared = compare_baseline(report, report.model_copy(deep=True))
        rows = compared.baseline['targets'][0]['comparisons']
        assert {row['scenario'].rsplit('.', 1)[-1] for row in rows} == shapes
        assert not compared.baseline['targets'][0]['reasons']

    run_load_virtual(monkeypatch, virtual_body())


def test_final_interference_baseline_compares_each_role_independently(monkeypatch):
    async def virtual_body():
        report = await saved_report(interference=True)
        groups = _groups(report.requests, 'local')
        roles = {scenario.rsplit('.', 1)[-1] for check, scenario in groups if check == 'load'}
        assert {'short_stream', 'probe'} == roles
        compared = compare_baseline(report, report.model_copy(deep=True))
        assert {row['scenario'] for row in compared.baseline['targets'][0]['comparisons']} == {s for c, s in groups}

    run_load_virtual(monkeypatch, virtual_body())


def test_arrival_baseline_uses_planned_arrival_clock_and_preserves_missing_evidence():
    from tests.test_load_test_phase_a import record
    rows = [record().model_copy(update={'elapsed_ms': 10, 'first_output_ms': 2, 'arrival_elapsed_ms': 50,
                   'arrival_first_output_ms': 42, 'load_point': {'pattern': 'constant'}})]
    assert _metric_values(rows)['latency_ms'] == [50]
    assert _metric_values(rows)['first_output_ms'] == [42]
    rows[0].arrival_elapsed_ms = None
    assert _metric_values(rows)['latency_ms'] == []
    rows[0].load_point['pattern'] = 'concurrent'
    assert _metric_values(rows)['latency_ms'] == [10]


def test_arrival_baseline_missing_one_response_clock_excludes_only_that_metric(monkeypatch):
    monkeypatch.setattr("tests.test_concurrent_load.time", seam_time())
    report = run_virtual(monkeypatch, saved_report())
    for record in report.requests:
        if (record.load_point or {}).get('point_id'):
            record.load_point['pattern'] = 'constant'
            record.arrival_elapsed_ms = record.elapsed_ms + 50
            record.arrival_first_output_ms = record.first_output_ms + 50
    old = report.model_copy(deep=True)
    changed = next(record for record in report.requests if (record.load_point or {}).get('point_id'))
    changed.arrival_elapsed_ms = None
    compared = compare_baseline(report, old)
    affected = [row for row in compared.baseline['targets'][0]['comparisons']
                if row['metric'] == 'latency_ms' and changed.id in row['evidence_ids']]
    assert affected and all(row['status'] == 'inconclusive' for row in affected)
    # AM9: an undefined latency excludes that metric. Comparable unchanged
    # first-output evidence still covers the selected Load test check.
    assert any(row['metric'] == 'first_output_ms' and row['status'] == 'pass'
               for row in compared.baseline['targets'][0]['comparisons'])
    assert compared.baseline['status'] == 'pass'


# Fake inference clients in this module use the matching local tokenizer.
