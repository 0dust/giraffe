"""Knee discovery uses the recorded estimate and the measured points in each view."""

import pytest

from giraffe.ci_output import write_summary_md
from giraffe.live_progress import LiveProgress
from giraffe.models import CheckResult, RunReport
from giraffe.performance import PERFORMANCE_SCHEMA
from tests.summary_fixtures import render_summary
from tests.test_live_progress import Stream, config, rendered
from tests.test_performance import record, report, summary
from tests.test_terminal_summary import progress_console
from tests.test_ux_results import run_render_checks


def test_performance_only_shows_a_knee_for_its_own_measurement():
    request = record().model_copy(update={"scenario": "knee", "check_ids": ["knee"]})
    check = CheckResult(id="knee", title="Knee discovery", target="t", status="pass",
                        summary="Estimated knee at 4.", evidence_ids=["a"],
                        metrics={"knee": 4, "cap": 64, "points": [
                            {"complete": True, "superseded": True}, {"complete": True}]})
    run = report([request, record("b")], checks=[check])
    rows = summary(run)["metrics"]
    assert rows["configured_ceiling"]["value"] == 64
    assert rows["knee"]["value"] == 4
    assert rows["knee"]["state"] == "estimated"
    assert rows["knee"]["sample_count"] == rows["knee"]["eligible_count"] == 1
    other = summary(run, window="full:generation")["metrics"]["knee"]
    assert other["value"] is None and other["cause"] == "not_applicable"

    check.status = "inconclusive"
    check.metrics.update(knee=None, stop_reason="No plateau within the tested range.")
    row = summary(report([request], checks=[check]))["metrics"]["knee"]
    assert row["value"] is None and row["reason"] == check.metrics["stop_reason"]


@pytest.mark.parametrize("schema", [9, 10, 11, 12, 13, 14])
def test_stale_performance_rebuilds_discovery_and_server_diagnostics(schema):
    request = record().model_copy(update={"scenario": "knee", "check_ids": ["knee"]})
    check = CheckResult(id="knee", title="Knee discovery", target="t", status="pass",
                        summary="Estimated knee at 4.", evidence_ids=["a"],
                        metrics={"knee": 4, "cap": 64, "points": [{"complete": True}]})
    saved = report([request], checks=[check]).model_dump(mode="json")
    saved["performance"]["performance_schema"] = schema
    target = saved["performance"]["targets"][0]
    metrics = target["summaries"][target["default_window"]]["metrics"]
    metrics["knee"]["value"] = None
    del metrics["spec_decode_request"]
    loaded = RunReport.model_validate(saved)
    assert loaded.performance["performance_schema"] == PERFORMANCE_SCHEMA
    assert summary(loaded)["metrics"]["knee"]["value"] == 4
    assert "spec_decode_request" in summary(loaded)["metrics"]


@pytest.mark.realtime(reason="Executes the browser run view in a Node subprocess.")
def test_live_knee_progress_has_measurements_not_a_promised_total():
    view = LiveProgress(Stream(tty=True), config())
    event = {"scenario": "knee", "target": "alpha",
             "knee": {"concurrency": 8, "measurements": 3, "throughput_concurrency": 4, "throughput_rps": 12.3}}
    view({**event, "event": "request_started"})
    assert "8 concurrent · 3 measurements · last 12.3 req/s at 4 concurrent" in rendered(view)
    progress, lines = progress_console(config())
    progress({**event, "event": "knee_measured"})
    assert "8 concurrent · 3 measurements · last 12.3 req/s at 4 concurrent" in lines[-1]
    run_render_checks(r"""
const knee={concurrency:8,measurements:3,target:'alpha',throughput_concurrency:4,throughput_rps:12.3};
state.detail={id:'live',state:'running',config:{targets:[{name:'alpha'}],checks:['knee']},
  progress:{knee,request_counts:requestCounts({budget_counted:24})},
  live_conditions:[{target:'alpha',condition:{id:'knee',check:'knee'},planned:32}]};
renderDetail();
const text=$('#main').textContent;
assert.match(text,/3 measurements collected · 8 concurrent · Last throughput · 12.3 req\/s at 4 concurrent/);
assert.match(text,/Default maximum: 64 concurrent requests/);
assert.doesNotMatch(text,/planned requests/);
assert($('[data-action="stop"]'));
""", dom=True)


@pytest.mark.realtime(reason="Executes the browser run view in a Node subprocess.")
def test_knee_curve_sorts_by_concurrency_but_table_retains_execution_order_and_partial_rows():
    run_render_checks(r"""
const metrics={knee:4,cap:64,tested_range:[1,8],max_duration_seconds:45,max_requests:null,
  stop_reason:'Plateau established.',points:[1,2,4,8,3].map(concurrency=>({
    concurrency,peak_concurrency:concurrency,average_concurrency:concurrency*.9,
    throughput_rps:Math.min(4,concurrency)*5,p95_ms:30.5*concurrency,
    complete:true,completed:8,sent:8,errors:0,seconds:.6}))};
metrics.points.splice(2,0,{...metrics.points[2],throughput_rps:99,superseded:true});
const run=report([check('knee','pass',{metrics})]);
let html=detail(run);
assert.match(html,/<text [^>]+>Knee · 4<\/text>/);
assert.match(html,/Estimated knee · 4 concurrent requests/);
assert.match(html,/Tested concurrency · 1–8 · Maximum per endpoint · 64/);
assert.match(html,/Total time limit · 45 s · Total request limit · Not set/);
const xs=Array.from(html.matchAll(/<circle cx="([^"]+)"[^>]*><title>\d+ concurrent/g),m=>Number(m[1]));
assert.equal(xs.length,5);
assert.deepEqual(xs,xs.slice().sort((a,b)=>a-b));
const rows=html.split('<table aria-label="Knee measurements in execution order">')[1].split('</table>')[0];
assert.match(rows,/Requested">4 · Superseded<.*Valid req\/s">99<.*Requested">4 · Knee</s);
assert.match(rows,/Requested">8<.*Requested">3</s);
assert.match(rows,/Mean \/ peak in flight">3.6 \/ 4/);
assert.match(rows,/Latency p95">122 ms/);
metrics.knee=null;metrics.stop_reason='User stopped <here>.';
Object.assign(metrics.points.at(-1),{complete:false,errors:1,p95_ms:null,throughput_rps:null});
run.checks[0].status='inconclusive';
html=detail(run);
assert.match(html,/No knee established/);
assert.match(html,/User stopped &lt;here&gt;./);
assert.match(html,/3 · Partial.*Valid req\/s">—.*Errors">1</s);
assert.doesNotMatch(html,/Estimated knee|NaN|<text [^>]+>Knee/);
""")


@pytest.mark.realtime(reason="The ASGI client reads a live CLI run's evidence journal.")
async def test_cli_live_knee_progress_exposes_only_measurement_fields(tmp_path):
    import os
    import socket

    from giraffe.evidence import EvidenceWriter
    from giraffe.storage import write_metadata
    from giraffe.web import _now
    from tests.test_web import browser, config as web_config

    directory = tmp_path / "cli"
    write_metadata(directory, {"id": "cli", "state": "running", "heartbeat_at": _now(),
                               "owner_pid": os.getpid(), "owner_host": socket.gethostname(),
                               "config": web_config(checks=["knee"])})
    knee = {"target": "local", "concurrency": 4, "measurements": 2, "throughput_concurrency": 2, "throughput_rps": 10.5}
    writer = EvidenceWriter(directory)
    writer.progress({"event": "knee_measured", "knee": {**knee, "prompt": "private"}})
    writer.close()
    async with browser(tmp_path) as client:
        detail = (await client.get("/api/runs/cli")).json()
        assert detail["progress"]["knee"] == knee


def test_text_reports_show_each_knee_measurement_instead_of_a_pooled_rate(tmp_path):
    request = record().model_copy(update={"scenario": "knee", "check_ids": ["knee"]})
    point = {"concurrency": 4, "throughput_rps": 32, "complete": True, "completed": 16, "sent": 16,
             "average_concurrency": 3.9, "peak_concurrency": 4, "p95_ms": 125, "errors": 0}
    check = CheckResult(id="knee", title="Knee discovery", target="t", status="pass",
                        summary="Estimated knee at 4.", evidence_ids=["a"],
                        metrics={"knee": 4, "cap": 64, "tested_range": [1, 16], "stop_reason": "Plateau.",
                                 "points": [{**point, "superseded": True, "throughput_rps": 36}, point,
                                            {**point, "concurrency": 16, "p95_ms": 500}]})
    run = report([request], checks=[check])
    path = tmp_path / "summary.md"
    write_summary_md(run, path)
    for text in (render_summary(run)[0], path.read_text()):
        assert "4 concurrent · superseded · 36 req/s" in text
        assert "4 concurrent · estimated knee · 32 req/s · 125 ms p95" in text
        assert "16 concurrent · 32 req/s · 500 ms p95" in text
        assert "Completed request throughput" not in text
        assert "Tested concurrency 1–16" in text
    check.status = "inconclusive"
    check.metrics.update(knee=None, stop_reason="User stopped.")
    check.metrics["points"][-1].update(complete=False, throughput_rps=None, p95_ms=None, errors=1)
    text = render_summary(report([request], checks=[check]))[0]
    assert "16 concurrent · partial · throughput unavailable · p95 unavailable" in text
    assert "Discovery ended · User stopped." in text
    assert "· estimated knee" not in text
