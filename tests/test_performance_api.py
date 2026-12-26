"""Derived performance stays bounded and separate from stored request evidence."""
import threading
import json

import httpx
import pytest

from giraffe.reporting import write_report
from giraffe.web import create_app
from tests.performance_fixture import synthetic_report_1000
from tests.clock_helpers import patch_clock


@pytest.mark.asyncio
async def test_default_payload_and_selected_window_are_bounded(tmp_path):
    report = synthetic_report_1000()
    report.requests[0].sent = False  # Unsent compact records still carry the marker.
    path = write_report(report, tmp_path / 'saved')
    raw = json.loads(path.read_text())
    assert raw['performance']
    assert all('request_series' not in target for target in raw['performance']['targets'])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(tmp_path)), base_url='http://localhost') as client:
        response = await client.get('/api/runs/saved')
        assert response.status_code == 200
        # Cause/detail fields and specific guidance repeat in the existing metric
        # sections; keep a tight bound around the expanded availability contract.
        assert len(response.content) < 1_520_000
        data = response.json()['report']
        assert data['requests_compact'] and data['request_counts'] is None
        assert len(data['requests']) == 1000
        target = data['performance']['targets'][0]
        assert len(target['summaries']) == 1
        assert len(target['request_series']) == 1000
        assert target['full_series_summary_window'] == target['default_window']
        assert 'full_actual_concurrency' not in target
        assert 'full_completion_buckets' not in target
        assert target['summaries'][target['default_window']]['window']['request_count'] == 1000
        assert all('request_series' not in summary for summary in target['summaries'].values())
        window = target['windows'][-1]['id']
        selected = (await client.get('/api/runs/saved/performance', params={'window': window})).json()
        assert list(selected['targets'][0]['summaries']) == [window]
        summary = selected['targets'][0]['summaries'][window]
        assert summary['window']['id'] == window
        assert summary['request_row_indices']
        evidence = await client.get('/api/runs/saved/requests/SYNTHETIC-0001')
        assert evidence.status_code == 200
        assert evidence.json()['output_events']
        assert 'output_events' not in data['requests'][0]
        assert data['requests'][0]['generation_tokens_per_second'] is None
        assert data['requests'][0]['sent'] is False
        assert 'sent' not in data['requests'][1]
        assert (await client.get('/api/runs/saved/performance', params={'window':'missing'})).status_code == 422
        assert (await client.get('/api/runs/saved/performance', params={'target':'missing'})).status_code == 422


@pytest.mark.asyncio
async def test_saved_selection_cache_is_small_and_invalidated_by_file_revision(tmp_path, monkeypatch):
    from giraffe import web

    report = synthetic_report_1000()
    path = write_report(report, tmp_path / 'saved')
    calls = []
    original = web._ReportProcess.read

    def counting(self, *selection):
        calls.append(selection)
        return original(self, *selection)

    # This report exceeds the cold-parse threshold; observe helper dispatches,
    # while retaining the cache-hit and changed-measurement assertions.
    monkeypatch.setattr(web._ReportProcess, 'read', counting)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(tmp_path)), base_url='http://localhost') as client:
        url = '/api/runs/saved/performance'
        default = (await client.get(url)).json()
        count = len(calls)
        assert count == 1
        assert (await client.get(url)).json() == default
        assert len(calls) == count
        windows = default['targets'][0]['windows']
        for descriptor in windows[1:3]:
            assert (await client.get(url, params={'window': descriptor['id']})).status_code == 200
        count = len(calls)
        assert (await client.get(url)).status_code == 200
        assert len(calls) == count  # Encoded selections share the bounded byte cache.
        raw = json.loads(path.read_text())
        raw['requests'][0]['elapsed_ms'] = 999999
        path.write_text(json.dumps(raw))
        count = len(calls)
        refreshed = (await client.get(url)).json()
        assert len(calls) > count
        assert refreshed['targets'][0]['request_series'][0]['values']['response_latency_ms'] == 999999


@pytest.mark.asyncio
async def test_live_performance_is_on_demand_debounced_and_discloses_bounded_coverage(tmp_path, monkeypatch):
    import asyncio
    from giraffe import web

    fixture = synthetic_report_1000()
    release = threading.Event()
    dispatched = threading.Event()
    updated = threading.Event()
    now = [1.0]
    patch_clock(monkeypatch, monotonic=lambda: now[0])
    monkeypatch.setattr(web, 'MAX_LIVE_REQUESTS', 1)

    async def runner(config, *, progress, stop_event):
        def emit(slot):
            row = fixture.requests[slot].model_copy(update={'target': 'local'})
            progress({'event':'request_completed', 'target':'local', 'scenario':row.scenario,
                      'request_slot':slot, 'budget_request_slot': slot, 'request':row.model_dump(mode='json'),
                      'performance':{'must_not_leak':True}})
        emit(0)
        dispatched.set()
        assert await asyncio.to_thread(release.wait, 3)
        emit(1)
        updated.set()
        await stop_event.wait()
        return fixture

    monkeypatch.setattr(web, 'run_suite', runner)
    app = create_app(tmp_path)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            response = await client.post('/api/runs', json={'config':{'targets':[{'name':'local','url':'http://localhost/v1','model':'test'}],'checks':['serving']}})
            assert response.status_code == 202
            identifier = response.json()['id']
            assert await asyncio.to_thread(dispatched.wait, 3)
            detail = (await client.get(f'/api/runs/{identifier}')).json()
            assert detail['report'] is None
            assert 'performance' not in detail['progress']
            assert all('performance' not in event for event in detail['events'])
            first = (await client.get(f'/api/runs/{identifier}/performance')).json()
            assert first['coverage']['retained_requests'] == 1
            release.set()
            assert await asyncio.to_thread(updated.wait, 3)
            same = (await client.get(f'/api/runs/{identifier}/performance')).json()
            assert same == first
            now[0] += .6
            changed = (await client.get(f'/api/runs/{identifier}/performance')).json()
            assert changed['coverage']['retained_requests'] == 1
            assert changed['coverage']['started_requests'] == 2
            assert changed['coverage']['partial'] is True
            assert changed['targets'][0]['request_series'][0]['request_id'] == 'SYNTHETIC-0002'
            await client.post(f'/api/runs/{identifier}/cancel', json={})


def test_embedded_performance_is_preserved_on_load(tmp_path):
    from giraffe.cli import load_report
    from giraffe.performance import PERFORMANCE_SCHEMA
    from giraffe.report_stream import expanded_report_chunks

    report = synthetic_report_1000()
    path = write_report(report, tmp_path)
    raw = json.loads(path.read_text())
    raw['performance'] = {'performance_schema':PERFORMANCE_SCHEMA, 'obsolete':True}
    path.write_text(json.dumps(raw))
    loaded = load_report(path)
    exported = json.loads(''.join(expanded_report_chunks(path)))
    # AM5: saved summaries of the current performance schema are authoritative.
    assert loaded.performance == raw['performance']
    assert exported['performance'] == loaded.performance
    assert exported['performance']['obsolete'] is True


def test_compact_request_rows_preserve_false_and_zero_measurements():
    from giraffe.run_wire import api_report

    report = synthetic_report_1000()
    report.requests[0] = report.requests[0].model_copy(update={
        'status': 'completed', 'valid': False, 'score': None,
        'elapsed_ms': 0, 'dispatch_ms': 0, 'output_chars': 0,
        'evaluation_error': 'Evaluator unavailable',
    })
    row = api_report(report)['requests'][0]
    assert row['valid'] is False
    assert row['elapsed_ms'] == 0
    assert row['dispatch_ms'] == 0
    assert row['output_chars'] == 0
    assert row['evaluation_error'] == 'Evaluator unavailable'
    assert 'output_events' not in row


@pytest.mark.asyncio
async def test_current_saved_performance_names_are_refreshed_only_in_display(tmp_path):
    from tests.test_performance import record, report

    config = {'targets': [{'name': 't', 'url': 'http://localhost/v1', 'model': 'test'}]}
    path = write_report(report([record(str(index)) for index in range(6)], config=config), tmp_path / 'saved')
    raw = json.loads(path.read_text())
    saved = raw['performance']['targets'][0]
    window_id = saved['default_window']
    saved['cohorts'][0]['label'] = 'Generation speed'
    saved['windows'][0]['workload_label'] = 'Generation speed'
    saved['summaries'][window_id]['window']['workload_label'] = 'Generation speed'
    saved['summaries'][window_id]['metrics']['request_throughput']['value'] = 3.25
    original = json.dumps(raw)
    path.write_text(original)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(tmp_path)), base_url='http://localhost') as client:
        response = await client.get('/api/runs/saved')
        assert response.status_code == 200
        target = response.json()['report']['performance']['targets'][0]
        assert target['cohorts'][0]['label'] == 'Generation'
        summary = target['summaries'][window_id]
        assert summary['window']['workload_label'] == 'Generation'
        assert summary['metrics']['request_throughput']['value'] == 3.25
    assert path.read_text() == original


@pytest.mark.asyncio
async def test_stale_saved_report_window_catalog_is_rebuilt_from_its_requests(tmp_path):
    from giraffe.cli import load_report
    from giraffe.performance import PERFORMANCE_SCHEMA
    from giraffe.report_export import performance_selections
    from tests.test_performance import LOAD_COHORT, load_record, point, staged

    report = staged([load_record('a', start=0, end=500, level=2), load_record('b', start=250, end=1000, level=2)], [
        dict(stage_id=point(2), kind='concurrency', label='C2', start_ms=0, end_ms=500, intended_concurrency=2),
        dict(stage_id=point(2) + '.drain', kind='drain', start_ms=500, end_ms=1000, intended_concurrency=0)])
    stage_id, full_id = f'stage:0:{LOAD_COHORT}', f'full:{LOAD_COHORT}'
    path = write_report(report, tmp_path / 'saved')
    raw = json.loads(path.read_text())
    # Performance schema 2 listed Drain as its own window.
    raw['performance']['performance_schema'] = 2
    windows = raw['performance']['targets'][0]['windows']
    stage = next(window for window in windows if window['kind'] == 'stage')
    windows[:] = [window for window in windows if window['kind'] == 'full'] + [
        dict(stage, end_ms=500, label='C2'), dict(stage, id=f'stage:1:{LOAD_COHORT}', label='Drain', start_ms=500, end_ms=1000)]
    path.write_text(json.dumps(raw))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(tmp_path)), base_url='http://localhost') as client:
        response = await client.get('/api/runs/saved')
        assert response.status_code == 200
        performance = response.json()['report']['performance']
        assert performance['performance_schema'] == PERFORMANCE_SCHEMA
        target = performance['targets'][0]
        assert [(window['id'], window['end_ms']) for window in target['windows'] if window['kind'] == 'stage'] == [(stage_id, 1000)]
        selected = await client.get('/api/runs/saved/performance', params={'window': stage_id})
        assert selected.status_code == 200
        assert selected.json()['targets'][0]['summaries'][stage_id]['metrics']['attempted']['value'] == 2
    selections = performance_selections(load_report(path))
    default = selections['values'][selections['keys']['|']]['targets'][0]
    assert [window['id'] for window in default['windows']] == [full_id, stage_id]
    assert f't|{stage_id}' in selections['keys'] and not selections['errors']
