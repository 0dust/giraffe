"""Additive timing evidence and compact measurements, without network sockets."""
import pytest

from giraffe import runner
from giraffe.models import Limits, RequestRecord, RunConfig, Target
from giraffe.run_wire import api_report
from tests.test_reporting import make_report


def record(identifier='slow', check='capacity', scenario='traffic_short', elapsed=300, **extra):
    return RequestRecord(id=identifier, target='local', fixture_id='arithmetic', scenario=scenario,
                         check_ids=[check], started_at='now', status='completed', valid=True, score=True,
                         elapsed_ms=elapsed, first_output_ms=5, last_output_ms=elapsed-1,
                         output='42', output_chars=2, output_tokens=10, answer_reads=2,
                         first_read_answer_chars=1, max_stream_gap_ms=20,
                         arrival_elapsed_ms=elapsed, arrival_first_output_ms=5, **extra)


def test_timing_only_runner_checks_record_failing_request_ids():
    check = 'recovery'
    config = RunConfig(targets=[Target(name='local', url='http://localhost/v1', model='test')],
                       checks=[check], samples=2, concurrency=2, max_requests=200,
                       limits=Limits(latency_ms=100, min_samples=2))
    run = runner._Run(config, None, None)
    run.records = [record('slow', check, 'recovery'), record('good', check, 'recovery', 50)]
    run.records += [record(f'baseline-{i}', check, 'recovery_baseline', 50) for i in range(2)]
    run.records += [record(f'sustained-{i}', check, 'sustained', 50) for i in range(2)]
    run.observations['local']['sustained_complete'] = True
    result = next(row for row in runner._checks(run, config.targets[0]) if row.id == check)
    assert result.status == 'fail'
    assert result.metrics['violations'] == ['slow']
    assert all(row.score is True and row.valid for row in run.records)


@pytest.mark.parametrize("reported_boundaries", [True, False])
def test_compact_report_keeps_pause_and_generation_measurements(reported_boundaries):
    report = make_report(count=1)
    report.requests = [record(first_read_output_tokens=5, last_read_output_tokens=10)
                       if reported_boundaries else record()]
    report.requests[0].max_stream_gap_ms = 6000
    row = api_report(report)['requests'][0]
    assert row['max_stream_gap_ms'] == 6000
    assert row['arrival_elapsed_ms'] == 300
    assert row['arrival_first_output_ms'] == 5
    assert row['generation_tokens_per_second'] == report.requests[0].generation_tokens_per_second
    assert row['generation_tokens_per_second'] == (pytest.approx(5 * 1000 / (299 - 5))
                                                  if reported_boundaries else None)
    assert 'output' not in row and 'evaluation' not in row


def test_recovery_ratio_only_failure_records_the_slow_probe():
    config = RunConfig(targets=[Target(name='local', url='http://localhost/v1', model='test')],
                       checks=['recovery'], samples=2, concurrency=2, max_requests=200,
                       limits=Limits(recovery_max_ratio=2, min_samples=2))
    run = runner._Run(config, None, None)
    run.records = [record('slow', 'recovery', 'recovery'), record('good', 'recovery', 'recovery', 50)]
    run.records += [record(f'baseline-{i}', 'recovery', 'recovery_baseline', 50) for i in range(2)]
    run.records += [record(f'sustained-{i}', 'recovery', 'sustained', 50) for i in range(2)]
    result = next(row for row in runner._checks(run, config.targets[0]) if row.id == 'recovery')
    assert result.status == 'fail' and result.metrics['latency_ratio'] > 2
    assert result.metrics['violations'] == ['slow']
