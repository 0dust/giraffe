"""The same server prefill evidence in live, saved and self-contained request views."""

import json
import os
import socket
from datetime import datetime, timezone

import pytest

from giraffe import states
from giraffe.caps import DEFAULT_HTML_REQUEST_DETAILS
from giraffe.report_html import WRITTEN, write_report_html
from giraffe.reporting import compare_baseline, write_report
from giraffe.storage import write_metadata
from tests.test_report_export import mount
from tests.test_ui_report_additions import HOST_MEMORY_COMPARISON
from tests.test_ux_results import run_render_checks
from tests.test_web import browser


@pytest.mark.realtime(reason="executes the live and saved request dialogs in a Node subprocess")
def test_live_and_saved_request_dialog_show_qualified_measurements_only():
    run_render_checks(r"""
(async()=>{
  const request={id:'one',slot:0,target:'local',scenario:'pack_control',status:'completed',first_output_ms:44};
  const timing={source:'llamacpp.timings',scope:'per_request',duration_ms:30.958,processed_tokens:1,cached_tokens:236};
  state.detail={id:'live',state:'running',live_requests:[{...request,prefill:timing}]};
  openLiveRequest(0);
  const metricFor=label=>$$('#request-dialog .metric').find(node=>node.querySelector('dt').textContent===label);
  const prefill=()=>metricFor('Server prefill time');
  assert.equal(metricFor('Time to first answer').querySelector('dd').textContent,'44 ms');
  assert.equal(prefill().querySelector('dd').textContent,'30.958 ms');
  assert.match(prefill().textContent,/llama\.cpp · 1 new token · 236 cached tokens/);
  $('#request-dialog').close();
  const samples=[undefined,{}, {...timing,source:'other'}, {...timing,scope:'server_wide'},
    ...[undefined,null,true,-1,0,'12',NaN,Infinity].map(duration_ms=>({...timing,duration_ms})),
    {...timing,duration_ms:.00004,cached_tokens:undefined}];
  const requests=samples.map((_,index)=>({...request,id:String(index)}));
  detail(report([check('correctness','pass')],{requests,requests_compact:true,baseline:{targets:[]}}));
  api=async path=>{
    const index=Number(path.split('/').at(-1));
    return {...requests[index],prefill:samples[index]};
  };
  for(const record of requests){
    await openRequest(record.id);
    const last=record===requests.at(-1);
    assert.equal(prefill().querySelector('dd').textContent,last?'0.00004 ms':'Unavailable');
    assert.match(prefill().textContent,/Baseline comparison · Unavailable/);
    if(last)assert.doesNotMatch(prefill().textContent,/cached/);
    if(!last)assert.doesNotMatch(prefill().textContent,/llama|new token|cached token/);
    closeRequestEvidence();
  }
})()
""", dom=True)


@pytest.mark.realtime(reason="renders and inspects baseline comparison headers in a Node subprocess")
def test_timing_only_baseline_comparison_acknowledges_measured_requests():
    run_render_checks(r"""
const timing={
  request_id:'matched',fixture_id:'example',scenario:'warm',
  first_output_ms:{baseline:50,current:45,delta:-5},
  prefill_ms:{baseline:2.5,current:8.25,delta:5.75},
};
const target={target:'local',request_timings:[timing]};
detail(report([check('serving','pass')],{baseline:{targets:[target]}}));
assert.match($('#results-comparison').textContent,/No check-level measurements were compared/);
assert.match($('#baseline-content .request-timing-comparison').textContent,/2\.5 ms → 8\.25 ms/);
detail(report([check('serving','pass')],{baseline:{targets:[{...target,request_timings:[],
  request_timing_exclusions:{prefill_evidence_unavailable:1}}]}}));
assert.match($('#results-comparison').textContent,/No check-level measurements were compared/);
assert.match($('#baseline-content .request-timing-comparison').textContent,/Timing comparison unavailable/);
""", dom=True)


@pytest.mark.realtime(reason="renders a mixed baseline comparison and opens request evidence in Node")
def test_host_memory_comparison_survives_when_request_timing_is_withheld():
    run_render_checks(r"""
(async()=>{
const hostMemory=HOST_MEMORY;
const request={id:'matched',target:'local',fixture_id:'example',scenario:'warm',
  status:'completed',first_output_ms:45,
  prefill:{source:'llamacpp.timings',scope:'per_request',duration_ms:8.25,processed_tokens:45,cached_tokens:15}};
const timing={
  request_id:request.id,fixture_id:request.fixture_id,scenario:request.scenario,
  first_output_ms:{baseline:50,current:45,delta:-5},
  prefill_ms:{baseline:2.5,current:8.25,delta:5.75},
};
const render=target=>detail(report([check('serving','pass')],{
  requests:[request],baseline:{targets:[{target:'local',host_memory:hostMemory,...target}]}
}));
const hostRam=()=>$('#baseline-content').textContent.match(/Host RAM used[^;]+; peak difference -4 GiB/)?.[0];
render({request_timings:[timing]});
assert.match($('#results-comparison').textContent,/No check-level measurements were compared/);
const matchedRam=hostRam();
assert(matchedRam);
assert.match($('#baseline-content .request-timing-comparison').textContent,/2\.5 ms → 8\.25 ms \(\+5\.75 ms\)/);
const requestLink=$('#baseline-content .request-timing-comparison [data-request]');
await listeners.click({target:requestLink,preventDefault(){}});
assert.match($('#request-dialog').textContent,/45 new tokens · 15 cached tokens/);
closeRequestEvidence();
render({request_timing_exclusions:{prefill_evidence_unavailable:1}});
assert.match($('#results-comparison').textContent,/No check-level measurements were compared/);
assert.equal(hostRam(),matchedRam);
const withheld=$('#baseline-content .request-timing-comparison');
assert.match(withheld.textContent,/Timing comparison unavailable/);
assert.doesNotMatch(withheld.textContent,/5\.75 ms/);
})()
""".replace("HOST_MEMORY", json.dumps(HOST_MEMORY_COMPARISON)), dom=True)


@pytest.mark.realtime(reason="mounts the standalone HTML and opens its full and compact records in Node")
async def test_standalone_report_keeps_matched_timings_beyond_full_record_limit(tmp_path):
    from tests.test_request_prefill_comparison import timed_report

    count = DEFAULT_HTML_REQUEST_DETAILS + 2
    before, after = timed_report("before", count=count), timed_report("after", count=count, latency=90)
    for record in after.requests:
        record.prefill.duration_ms = 8.25
    changed_cache = after.requests[-2]
    changed_cache.cached_prompt_tokens = 16
    changed_cache.prefill.cached_tokens = 16
    changed_cache.prefill.processed_tokens = 44
    warning = after.requests[-1]
    warning.response_warnings = ["repeated_tail"]
    directory = tmp_path / "saved"
    write_report(compare_baseline(after, before), directory)
    async with browser(tmp_path) as client:
        detail = await client.get("/api/runs/saved")
        assert detail.status_code == 200
        compact = detail.json()["report"]["requests"][-1]
        full = await client.get(f"/api/runs/saved/requests/{warning.id}")
        assert full.status_code == 200
    assert compact["prefill"] == full.json()["prefill"] == warning.prefill.measurements()
    assert "request_hash" not in compact
    assert write_report_html(directory).status == WRITTEN
    mount(directory / "report.html", r"""
const section=$('#baseline-content .request-timing-comparison');
assert(section);
assert.match(section.textContent,/Comparable prefill evidence unavailable/);
assert.match(section.textContent,/50 ms → 45 ms \(-5 ms\)/);
assert.match(section.textContent,/2\.5 ms → 8\.25 ms \(\+5\.75 ms\)/);
const links=section.querySelectorAll('[data-request]');
assert(links.length>0&&links.length<payload.detail.report.requests.length);
const checkTiming=()=>{
  const dialog=$('#request-dialog');
  assert(dialog.open);
  assert.match(dialog.textContent,/Time to first answer/);
  assert.match(dialog.textContent,/50 ms → 45 ms \(-5 ms\)/);
  assert.match(dialog.textContent,/Server prefill time/);
  assert.match(dialog.textContent,/45 new tokens · 15 cached tokens/);
  assert.match(dialog.textContent,/2\.5 ms → 8\.25 ms \(\+5\.75 ms\)/);
};
await fire('click',links[0]);
checkTiming();
$('#request-dialog').close();
const {id}=payload.detail.report.requests.at(-1);
assert(!Object.hasOwn(payload.requests,id));
const compact=payload.detail.report.requests.at(-1);
assert(!Object.hasOwn(compact,'request_hash'));
await fire('click',$('[data-request="'+id+'"]'));
checkTiming();
assert.match($('#request-dialog').textContent,/Full record is in report\.json/);
assert.match($('#request-dialog').textContent,/Repeated text/);
$('#request-dialog').close();
const changed=payload.detail.report.requests.at(-2);
await fire('click',$('[data-request="'+changed.id+'"]'));
assert.match($('#request-dialog').textContent,/44 new tokens · 16 cached tokens/);
assert.match($('#request-dialog').textContent,/Baseline comparison · Unavailable/);
assert.doesNotMatch($('#request-dialog').textContent,/5\.75 ms/);
""")


@pytest.mark.realtime(reason="starts the web lifespan and reads CLI journal evidence through the ASGI API")
async def test_cli_live_journal_exposes_only_qualified_prefill_measurements(tmp_path):
    directory = tmp_path / "cli"
    stamp = datetime.now(timezone.utc).isoformat()
    write_metadata(directory, {
        "id": "cli", "state": "running", "started_at": stamp, "heartbeat_at": stamp,
        "owner_pid": os.getpid(), "owner_host": socket.gethostname(),
    })
    measurement = {"source": "llamacpp.timings", "scope": "per_request", "duration_ms": 8.25,
                   "processed_tokens": 45, "cached_tokens": 15}
    samples = [
        {"prefill": {**measurement, "prompt": "private prompt", "request_hash": "private fingerprint"}},
        {"prefill": {"duration_ms": 8.25}},
        {"prefill": {key: value for key, value in measurement.items() if key != "scope"}},
        {"prefill": {**measurement, "duration_ms": "8.25"}},
        {"prefill": None},
        {"status": "failed"},
        {"http_status": 503},
        {"identity": "isolated-identity"},
        {"scenario": states.SETUP_PROBE_READINESS},
    ]
    with (directory / "evidence.jsonl").open("w") as journal:
        for index, sample in enumerate(samples):
            row = {"id": str(index), "target": "local", "scenario": "warm", "status": "completed",
                   "http_status": 200, "first_output_ms": 45, "prefill": measurement, **sample}
            event = {"type": "record", "request_slot": index, "budget_request_slot": index, "record": row}
            journal.write(json.dumps(event) + "\n")
    async with browser(tmp_path) as client:
        response = await client.get("/api/runs/cli")
    assert response.status_code == 200
    requests = response.json()["live_requests"]
    assert [request["id"] for request in requests] == [str(index) for index in range(len(samples))]
    assert requests[0]["prefill"] == measurement
    assert all("prefill" not in request for request in requests[1:])
