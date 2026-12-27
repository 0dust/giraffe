"""Content carried over from the old HTML report into the shared run view (UI and export)."""

import pytest

from tests.test_ux_results import run_render_checks


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_coverage_limits_line_lists_each_warning_in_its_popover():
    run_render_checks(r'''
const warnings=['Other traffic on the target is unknown.','Backend/replica identity is unverified.'];
detail(report([check('access','pass')],{warnings}));
const line=document.querySelector('.coverage-limits');assert(line);
assert.match(line.textContent,/^Coverage limits · 2/);
const help=document.querySelector('#field-coverage_limits-help');assert(help);
for(const warning of warnings)assert(help.textContent.includes(warning));
assert.equal(help.querySelectorAll('p').length,2);
// The heading's endpoint line comes first.
const lines=[...document.querySelectorAll('.result-heading .hint')];
assert(lines.findIndex(node=>node===line)>lines.findIndex(node=>node.textContent.includes('http://localhost:8000/v1')));
detail(report([check('access','pass')],{warnings:[]}));
assert.equal(document.querySelector('.coverage-limits'),null);
''', dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_answered_by_is_the_first_row_under_each_target_in_the_deployment_card():
    run_render_checks(r'''
const coverage=[{target:'alpha',observed_models:['m-1','m-2'],observed_backend_ids:['b-7'],other_replicas:'unverified'},
                {target:'beta',observed_models:[],observed_backend_ids:[],other_replicas:'unverified'}];
const targets={alpha:{deployment:{}},beta:{deployment:{}}};
const saved=report([check('access','pass')],{observations:{replica_coverage:coverage,targets}});
saved.manifest.config.targets=[{name:'alpha',model:'m',url:'http://a/v1'},{name:'beta',model:'m',url:'http://b/v1'}];
state.detail={id:'saved-run',state:'completed',report:saved};
const html=renderConfig(saved);document.querySelector('#main').innerHTML=html;
const card=[...document.querySelectorAll('.panel')].find(panel=>panel.textContent.includes('Deployment and serving observations'));
const rows=[...card.querySelectorAll('.deployment-answered-by')];
assert.equal(rows.length,2);
const before=row=>row.parentNode.childNodes[row.parentNode.childNodes.indexOf(row)-1];
for(const row of rows)assert.equal(before(row).tagName,'H3');
assert.equal(before(rows[0]).textContent,'alpha');assert.equal(before(rows[1]).textContent,'beta');
assert.equal(rows[0].textContent,'Answered by m-1, m-2 · backend b-7 · other replicas unverified');
assert.equal(rows[0].querySelectorAll('.mono').length,2);assert.equal(rows[0].querySelector('.hint').textContent,'· other replicas unverified');
assert.equal(rows[1].textContent,'Answered by Not reported by the server');
// Recorded configuration keeps exactly its earlier markup.
assert.match(html,/<h2>Recorded configuration<\/h2><div class="actions"><span class="hint">Suite [^<]*<\/span><a class="text-button" href="[^"]*config.json" download>Download config<\/a><\/div><\/div><pre class="config-display">/);
document.querySelector('#main').innerHTML=renderConfig(report([check('access','pass')],{observations:{targets:{local:{}}}}));
assert.equal(document.querySelector('.deployment-answered-by').textContent,'Answered by Not reported by the server');
''', dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_target_stopped_reasons_appear_in_guidance_details():
    run_render_checks(r'''
const saved=report([check('access','fail')],{overall:'fail',abort_reason:'Run limit reached',
  observations:{target_abort_reasons:{alpha:'Endpoint stopped answering',beta:'Run limit reached'}}});
detail(saved);
const details=document.querySelector('.finding-reason');assert(details);
assert(details.textContent.includes('Target stopped: alpha — Endpoint stopped answering'));
// A target reason equal to the run's stop reason is said once.
assert(!details.textContent.includes('Target stopped: beta'));
detail(report([check('access','fail')],{overall:'fail'}));
assert(!document.querySelector('#main').textContent.includes('Target stopped'));
''', dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_by_scenario_table_uses_the_percentile_table_layout_and_one_column_per_value():
    run_render_checks(r'''
const rows=[{target:'alpha',scenario:'initial',label:'First request',requests:1,valid:1,errors:0,timeouts:0,cancelled:0,latency_p50_ms:112.4,latency_p95_ms:112.4,first_output_p50_ms:70.6,generation_pace_p50:null,generation_pace_samples:0,end_to_end_p50:null,scored_correct:1,scored:1},
            {target:'beta',scenario:'warm',label:'Warm-up',requests:1206,valid:5,errors:1,timeouts:2,cancelled:0,latency_p50_ms:117.1,latency_p95_ms:2207.1,first_output_p50_ms:14.8,generation_pace_p50:112.6,generation_pace_samples:4,end_to_end_p50:100.1,scored_correct:4,scored:6},
            {target:'beta',scenario:'cold',label:'Cold',requests:2,valid:2,errors:0,timeouts:0,cancelled:0,latency_p50_ms:50,latency_p95_ms:60,first_output_p50_ms:null,generation_pace_p50:30,generation_pace_samples:2,end_to_end_p50:20,scored_correct:0,scored:0}];
const saved=report([check('access','pass')],{scenario_measurements:rows});
state.detail={id:'saved-run',state:'completed',report:saved};runViewState.reportView.tab='performance';
document.querySelector('#main').innerHTML=renderPerformance();
const section=document.querySelector('#performance-scenarios');assert(section);
// The explanation is in the heading's info button, not a caption.
assert.equal(section.querySelector('.performance-section-head').childNodes.map(node=>node.tagName).join(),'H2');
// Other sections keep their caption paragraph exactly as before.
assert.equal(document.querySelector('#performance-timing .performance-section-head').childNodes.map(node=>node.tagName).join(),'H2,P');
assert.match(section.querySelector('#field-performance_scenarios-help').textContent,/across the whole run, not the selected window\. Generation pace is estimated from streamed chunks/);
const scroll=section.querySelector('.performance-distribution-scroll.performance-scenario-table');assert(scroll);
const heads=JSON.stringify([...scroll.querySelectorAll('thead th')].map(node=>[node.childNodes[0].textContent,node.querySelector('small')?.textContent||'']));
assert.equal(heads,JSON.stringify([['Scenario',''],['Requests',''],['Valid',''],['Errors',''],['Timeouts',''],['Cancelled',''],['Latency p50','ms'],['Latency p95','ms'],['First output p50','ms'],['Generation pace p50','tok/s · estimate'],['End-to-end p50','tok/s'],['Correct','']]));
const cells=[...scroll.querySelectorAll('tbody tr')].map(row=>JSON.stringify([...row.childNodes].map(node=>node.textContent)));
assert.equal(cells[0],JSON.stringify(['First requestalpha','1','1','0','0','0','112.4','112.4','70.6','—','—','1 / 1']));
assert.equal(cells[1],JSON.stringify(['Warm-upbeta','1,206','5','1','2','0','117.1','2,207.1','14.8','112.6 n=4','100.1','4 / 6']));
assert.equal(JSON.stringify(JSON.parse(cells[2]).slice(8)),JSON.stringify(['—','30','20','—']));
assert.equal(scroll.querySelector('tbody th small').textContent,'alpha');
// One target: no target line.
state.detail.report={...saved,scenario_measurements:[rows[0]]};document.querySelector('#main').innerHTML=renderPerformance();
assert.equal(document.querySelector('#performance-scenarios tbody th').textContent,'First request');
state.detail.report={...saved,scenario_measurements:undefined};document.querySelector('#main').innerHTML=renderPerformance();
assert.match(document.querySelector('#performance-scenarios').textContent,/No measurements available/);
''', dom=True)


def test_by_scenario_table_css_keeps_numbers_unwrapped_and_headers_in_view():
    from pathlib import Path
    css = (Path(__file__).parents[1] / "src/giraffe/static/styles.css").read_text()
    for rule in (".performance-scenario-table td { text-align:right; white-space:nowrap; }",
                 ".performance-scenario-table thead th { position:sticky; top:0;",
                 ".performance-scenario-table tbody th { position:sticky; left:0;"):
        assert rule in css


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_comparison_scope_names_each_part_once_and_targets_only_on_multi_target_runs():
    run_render_checks(r'''
const row=(target,label)=>({target,comparisons:[{metric:'latency_ms',check:'correctness',scenario:'correctness',scenario_label:label,baseline:100,current:130,status:'fail',worsening:30}]});
const summaryRow={label:'Full response time',status:'fail',verdict:'Regression detected',scope:'Answer correctness',other_scopes:2,baseline:'100 ms',current:'130 ms',change:'+30%',reason:'',samples:'',evidence_section:'timing',evidence_id:null};
const single=report([check('correctness','pass')],{baseline:{run_id:'old',status:'fail',targets:[row('local','Answer correctness')]},
  comparison_summary:{current_acceptance:'pass',comparison_status:'fail',reference:{name:'Old'},reason:'',rows:[summaryRow],total_rows:3,omitted_rows:0}});
detail(single);
assert.equal(document.querySelector('.comparison-summary-scope').textContent,'Answer correctness · same result in 2 other scopes');
assert.equal(document.querySelector('.comparison-group-heading').textContent,'Answer correctness');
const multi=report([check('correctness','pass')],{baseline:{run_id:'old',status:'fail',targets:[row('alpha','Warm-up'),row('beta','Warm-up')]}});
multi.manifest.config.targets=[{name:'alpha',model:'m',url:'http://a'},{name:'beta',model:'m',url:'http://b'}];
detail(multi);
assert.deepEqual([...document.querySelectorAll('.comparison-group-heading')].map(node=>node.textContent).join('|'),
  'alpha · Answer correctness · Warm-up|beta · Answer correctness · Warm-up');
''', dom=True)


UNSUPPORTED = {
    "vllm": "vLLM reports KV-cache usage only as a fraction, not where it loaded the model.",
    "tensorrt-llm": "TensorRT-LLM reports model memory only through its opt-in signed /memory_report, which Giraffe does not read.",
    "tgi": "TGI /info names the model but reports no device or memory.",
    "lmdeploy": "LMDeploy reports model identity only, not device or memory.",
}
PLACEMENTS = {
    "cpu": {"state": "observed", "placement": "cpu", "gpu_share": 0.0, "share_basis": "total_allocation", "runtime": "ollama",
            "source": "ollama /api/ps", "memory": [{"measure": "total_allocation", "device": None, "bytes": 4 * 1024**3},
                                                   {"measure": "gpu_allocation", "device": None, "bytes": 0}]},
    "gpu": {"state": "observed", "placement": "gpu", "gpu_share": 1.0, "share_basis": "weights", "runtime": "llamacpp",
            "source": "llamacpp /models", "memory": [{"measure": "weights", "device": "CUDA0", "bytes": 512 * 1024**2}]},
    "mixed": {"state": "observed", "placement": "mixed", "gpu_share": 5333539264 / 6591830464,
              "share_basis": "total_allocation", "runtime": "ollama", "source": "ollama /api/ps", "memory": []},
    "mixed_weights": {"state": "observed", "placement": "mixed", "gpu_share": 0.95, "share_basis": "weights",
                      "runtime": "llamacpp", "source": "llamacpp /models", "memory": []},
    "unavailable": {"state": "unavailable", "placement": None, "runtime": "ollama", "source": "ollama /api/ps",
                    "reason": "Requested model was not loaded when placement was observed.", "memory": []},
    "sglang": {"state": "partial", "placement": None, "gpu_share": None, "share_basis": None, "runtime": "sglang",
               "source": "sglang /get_server_info",
               "scope": "configured endpoint; per data-parallel rank, measured on each rank's first tensor-parallel "
                        "device; other replicas unverified",
               "reason": "SGLang reports device memory for the model but not a CPU/GPU split.",
               "memory": [{"measure": "weight_load_delta", "device": "cuda DP0", "location": "gpu", "bytes": 3 * 1024**3},
                          {"measure": "kv_cache_pool", "device": "cuda DP0", "location": "gpu", "bytes": 1024**3}]},
    **{engine: {"state": "unavailable", "placement": None, "runtime": engine, "source": None, "reason": reason, "memory": []}
       for engine, reason in UNSUPPORTED.items()},
    "disabled": {"state": "unavailable", "placement": None, "runtime": None, "source": None,
                 "reason": "Runtime discovery is not enabled.", "memory": []},
}
UNSUPPORTED_PLACEMENTS = tuple(UNSUPPORTED)
PLACEMENT_TEXT = {
    "cpu": "CPU · ollama /api/ps", "gpu": "GPU · llamacpp /models", "mixed": "Mixed · 19% CPU / 81% GPU · ollama /api/ps",
    "mixed_weights": "Mixed · 5% CPU / 95% GPU of weights · llamacpp /models",
    "unavailable": "Unavailable · Requested model was not loaded when placement was observed. · ollama /api/ps",
    "sglang": "Memory only · SGLang reports device memory for the model but not a CPU/GPU split. · sglang /get_server_info",
    **{engine: f"Unavailable · {PLACEMENTS[engine]['reason']}" for engine in UNSUPPORTED_PLACEMENTS},
}
PLACEMENT_MEMORY = {"cpu": "Total allocation 4 GiB · GPU memory (VRAM) 0 MiB", "gpu": "Weights (CUDA0) 512 MiB",
                    "sglang": "Weight load memory (cuda DP0) 3 GiB · KV cache pool (cuda DP0) 1 GiB"}
PLACEMENT_COMPARISON = {"baseline": PLACEMENTS["cpu"], "current": {**PLACEMENTS["cpu"], "memory": [
    {"measure": "total_allocation", "device": None, "bytes": 5 * 1024**3},
    {"measure": "gpu_allocation", "device": None, "bytes": 0}]}, "changed": False, "memory": [
    {"measure": "total_allocation", "device": None, "baseline": 4 * 1024**3, "current": 5 * 1024**3, "difference": 1024**3}],
    "memory_note": None, "interpretation": "Placement is a runtime observation; it does not change the comparison outcome."}
PLACEMENT_COMPARISON_LINES = [
    "Baseline model placement: CPU · ollama /api/ps", "Current model placement: CPU · ollama /api/ps",
    "Total allocation: 4 GiB → 5 GiB (+1 GiB)"]


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_model_placement_line_follows_answered_by_for_supported_runtimes():
    import json
    run_render_checks(r'''
const placements=%s,texts=%s,memory=%s;
const targets=Object.fromEntries(Object.entries(placements).map(([name,record])=>[name,{deployment:{model_placement:record}}]));
const saved=report([check('access','pass')],{observations:{targets}});
saved.manifest.config.targets=Object.keys(placements).map(name=>({name,model:'m',url:'http://a/v1'}));
state.detail={id:'saved-run',state:'completed',report:saved};
document.querySelector('#main').innerHTML=renderConfig(saved);
const lines=[...document.querySelectorAll('.deployment-placement')];
assert.equal(lines.length,Object.keys(texts).length);
for(const [index,name] of Object.keys(texts).entries()){
  const line=lines[index];
  assert.equal(line.querySelector('strong').textContent,'Model placement');
  assert.equal(line.childNodes[1].textContent.trim(),texts[name]);
  assert(line.parentNode.childNodes[line.parentNode.childNodes.indexOf(line)-1].textContent.startsWith('Answered by'));
  const next=line.parentNode.childNodes[line.parentNode.childNodes.indexOf(line)+1];
  if(memory[name])assert.equal(next.textContent,memory[name]);
}
assert(lines[0].querySelector('.field-help').textContent.includes('other replicas unverified'));
const sglangHelp=lines[Object.keys(texts).indexOf('sglang')].querySelector('.field-help').textContent;
assert(sglangHelp.includes(`Scope: ${placements.sglang.scope}.`));
const timed=renderPlacement({...placements.cpu,collected_at:'2026-12-04T10:00:00Z'});
assert(timed.includes('CPU · ollama /api/ps · '));
''' % (json.dumps(PLACEMENTS), json.dumps(PLACEMENT_TEXT), json.dumps(PLACEMENT_MEMORY)), dom=True)


def _host_record(ram, swap):
    def metric(values, definition, total):
        if values is None:
            return {"state": "not_measured", "reason": "Not measured on this platform or the measurement failed."}
        start, peak = values
        return {"definition": definition, "unit": "bytes", "start_used_bytes": start, "peak_used_bytes": peak,
                "peak_total_bytes": total, "end_used_bytes": peak, "samples": 12, "attempted": 12,
                "coverage_complete": True}
    return {"scope": "host-wide", "source": "giraffe-local-sampler",
            "host": {"label": "Machine running Giraffe", "os": "macOS"},
            "window": {"definition": "this target's requests", "interval_seconds": 1.0, "elapsed_seconds": 11.0,
                       "requests": 12, "cut_requests": 0, "workload": {"serving": 12},
                       "started_at": "2026-12-07T10:00:00+00:00", "finished_at": "2026-12-07T10:00:11+00:00"},
            "ram": metric(ram, "macos-app-wired-compressed", 64 * 1024**3),
            "swap": metric(swap, "macos-vm-swapusage", 6 * 1024**3)}


def _host_memory_comparison():
    from giraffe.resources import host_memory_comparison
    return host_memory_comparison(_host_record((17 * 1024**3, 18 * 1024**3), None),
                                  _host_record((20 * 1024**3, 22 * 1024**3), (1024**3, 1536 * 1024**2)))


def _host_memory_unmeasured():
    from giraffe.resources import host_memory_comparison
    return host_memory_comparison(_host_record(None, None), _host_record(None, None))


HOST_MEMORY_COMPARISON = _host_memory_comparison()
HOST_MEMORY_COMPARISON_LINES = [
    "Host RAM used (host-wide, start → peak): baseline 20 GiB → 22 GiB of 64 GiB (+2 GiB), 12 readings, "
    "current 17 GiB → 18 GiB of 64 GiB (+1 GiB), 12 readings; peak difference -4 GiB",
    "Host swap used (host-wide, start → peak): baseline 1 GiB → 1.5 GiB of 6 GiB (+512 MiB), 12 readings, "
    "current not measured; comparison unavailable: not measured in the current run: "
    "not measured on this platform or the measurement failed",
    "Measured on Machine running Giraffe (macOS) by Giraffe's local sampler; window: this target's requests, every 1 s."]
HOST_MEMORY_OVERLAP_SOURCE_LINES = [
    "Baseline: measured on Machine running Giraffe (macOS) by Giraffe's local sampler; window: this target's requests, every 1 s.",
    "Current: measured on Machine running Giraffe (macOS) by Giraffe's local sampler; window: this target's requests, every 1 s; targets overlapped."]
HOST_MEMORY_UNMEASURED = _host_memory_unmeasured()
HOST_MEMORY_UNMEASURED_LINES = ["Host memory comparison unavailable: not measured in either run: "
                                "not measured on this platform or the measurement failed."]


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_comparison_shows_host_memory_side_by_side():
    import json
    run_render_checks(r'''
const comparison=%s,expected=%s,unmeasured=%s,unmeasuredLines=%s,overlapSources=%s;
const container=document.createElement('div');
const lines=()=>[...container.childNodes].filter(node=>node.tagName==='P').map(node=>node.childNodes[0].textContent);
container.innerHTML=renderHostMemoryComparison(comparison,'local');
assert.deepEqual(lines(),expected);
const help=container.querySelector('.field-help').textContent;
assert(help.includes('every process on the serving host')&&help.includes('targets[].host_metrics_url')&&help.includes(comparison.interpretation));
container.innerHTML=renderHostMemoryComparison(unmeasured,'local');
assert.deepEqual(lines(),unmeasuredLines);
assert.equal(renderHostMemoryComparison(null),'');
const overlapped={...comparison,current:{...comparison.current,window:{...comparison.current.window,overlapping_targets:true}}};
container.innerHTML=renderHostMemoryComparison(overlapped,'local');
assert.deepEqual(lines().slice(-2),overlapSources);
''' % (json.dumps(HOST_MEMORY_COMPARISON), json.dumps(HOST_MEMORY_COMPARISON_LINES),
       json.dumps(HOST_MEMORY_UNMEASURED), json.dumps(HOST_MEMORY_UNMEASURED_LINES),
       json.dumps(HOST_MEMORY_OVERLAP_SOURCE_LINES)), dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_comparison_shows_both_placements_and_comparable_memory():
    import json
    run_render_checks(r'''
const placement=%s,expected=%s,unsupported=%s,sglang=%s;
const container=document.createElement('div');
container.innerHTML=renderPlacementComparison(placement,'local');
const text=[...container.childNodes].filter(node=>node.tagName==='P').map(node=>node.childNodes[0].textContent);
assert.deepEqual(text,expected);
assert(container.querySelector('.field-help').textContent.includes(placement.interpretation));
container.innerHTML=renderPlacementComparison({...placement,memory:[],memory_note:'Memory values come from different sources and are not compared.'},'local');
assert.equal(container.querySelectorAll('p.hint')[0].textContent,'Memory values come from different sources and are not compared.');
assert.equal(renderPlacementComparison(null),'');
container.innerHTML=renderPlacementComparison({...placement,current:sglang},'local');
assert(container.querySelector('.field-help').textContent.includes(`Scope: ${sglang.scope}.`));
for(const [record,line] of unsupported){
  container.innerHTML=renderPlacementComparison({baseline:record,current:record,changed:null,memory:[],memory_note:null},'local');
  assert.deepEqual([...container.querySelectorAll('p.deployment-placement')].map(node=>node.childNodes[0].textContent),
    [`Baseline model placement: ${line}`,`Current model placement: ${line}`]);
}
''' % (json.dumps(PLACEMENT_COMPARISON), json.dumps(PLACEMENT_COMPARISON_LINES),
       json.dumps([[PLACEMENTS[e], PLACEMENT_TEXT[e]] for e in UNSUPPORTED_PLACEMENTS]),
       json.dumps(PLACEMENTS["sglang"])), dom=True)


@pytest.mark.realtime(reason="renders the shared saved run view in a Node subprocess")
def test_starting_gpu_memory_shows_verified_and_unverified_measurements():
    run_render_checks(r"""
const gate={status:'blocked',max_mib:1024,source:'https://host/metrics?x=<img>',devices:[
  {device:'0',gpu:'0',status:'pass',used_mib:0,sample_timestamp_ms:1700000000123,metric:'DCGM_FI_DEV_FB_USED'},
  {device:'GPU-abc',gpu:'1',uuid:'GPU-abc',status:'over_limit',used_mib:1536,sample_timestamp_ms:1700000000124},
  {device:'2',status:'unverified',used_mib:null,sample_timestamp_ms:null,reason:'Missing <img>'}
]};
const saved=report([check('access','blocked')],{overall:'blocked',observations:{targets:{local:{starting_gpu_memory:gate}}}});
detail(saved);
assert.equal(document.querySelector('[data-action="show-inconclusive"]').textContent,'Show blocked checks');
const panel=document.querySelector('.starting-gpu-memory');assert(panel.open);
assert.equal(panel.querySelector('img'),null);
assert(panel.textContent.includes('https://host/metrics?x=<img>'));
assert(panel.textContent.includes('Blocked'));
assert(panel.textContent.includes(number(1024)+' MiB'));
const rows=panel.querySelectorAll('tbody tr');
assert.equal(rows.length,3);
assert.match(rows[0].textContent,/GPU 0\s*0 MiB\s*Within limit/);
assert(rows[0].textContent.includes('2023-11-14T22:13:20.123Z'));
assert(rows[0].textContent.includes('DCGM_FI_DEV_FB_USED'));
assert(rows[1].textContent.includes('GPU-abc'));
assert(rows[1].textContent.includes(number(1536)+' MiB'));
assert(rows[1].textContent.includes('Above limit'));
assert.match(rows[2].textContent,/Unavailable\s*Unverified\s*Missing <img>/);
gate.status='pass';gate.devices.length=1;
detail(report([check('access','pass')],{observations:{targets:{local:{starting_gpu_memory:gate}}}}));
assert.match(document.querySelector('.starting-gpu-memory').textContent,/Pass/);
detail(report([check('access','blocked')],{
  overall:'blocked',observations:{targets:{local:{starting_gpu_memory:gate}}}
}));
assert.equal(document.querySelector('[data-action="show-inconclusive"]').textContent,'Show inconclusive checks');
detail(report([check('access','blocked')],{overall:'blocked'}));
assert.equal(document.querySelector('[data-action="show-inconclusive"]').textContent,'Show inconclusive checks');
assert.equal(document.querySelector('.starting-gpu-memory'),null);
""", dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_expected_placement_result_shows_its_facts_without_request_metrics():
    run_render_checks(r'''
const placement=check('placement','fail',{title:'Expected placement',
  summary:'Expected full GPU placement; the runtime reported CPU. This shows a mismatch, not its cause.',
  detail:'Expected: full GPU placement\\nObserved: CPU\\nRuntime: ollama, version 0.12.5',
  metrics:{expected:'gpu',observed:'cpu',gpu_share:0}});
const saved=report([placement],{overall:'fail'});
detail(saved);
const card=document.querySelector('[data-finding="local:placement"]');
assert(card.textContent.includes('Expected placement'));
assert(card.textContent.includes('Expected full GPU placement; the runtime reported CPU. This shows a mismatch, not its cause.'));
for(const line of ['Expected: full GPU placement','Observed: CPU','Runtime: ollama, version 0.12.5'])assert(card.textContent.includes(line));
const html=renderCheck(placement,saved);
assert.doesNotMatch(html,/0 \/ 0|Requests completed|More measurements|No request evidence|gpu_share|metrics-grid/);
assert.match(renderCheck(check('serving','pass'),saved),/Requests completed/);
''', dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_results_and_performance_tabs_have_unique_host_memory_and_placement_help_ids():
    """F10 (PR 312): both report tabs render the comparison; each popover ID must resolve to its own tab."""
    import json
    run_render_checks(r'''
const target={target:'local',placement:%s,host_memory:%s};
const result=report([],{baseline:{run_id:'reference',targets:[target]}});
const page=document.createElement('div');
page.innerHTML=renderComparison(result,{scope:'results'})+renderComparison(result,{scope:'performance'});
const ids=[...page.querySelectorAll('.field-help')].map(node=>node.id).filter(id=>/host-memory|placement/.test(id));
assert.equal(ids.length,4);
assert.equal(new Set(ids).size,4);
const all=[...page.querySelectorAll('[id]')].map(node=>node.id);
for(const button of page.querySelectorAll('.field-info'))assert.equal(all.filter(id=>id===button.getAttribute('popovertarget')).length,1);
assert(page.textContent.includes('of 64 GiB'));
''' % (json.dumps(PLACEMENT_COMPARISON), json.dumps(HOST_MEMORY_COMPARISON)), dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_host_memory_single_reading_is_singular_like_the_cli():
    import json
    from giraffe.resources import host_memory_comparison
    from giraffe.summary_text import host_memory_comparison_lines
    record = _host_record((1024**3, 2 * 1024**3), None)
    record["ram"]["samples"] = record["ram"]["attempted"] = 1
    comparison = host_memory_comparison(record, record)
    run_render_checks(r'''
const container=document.createElement('div');
container.innerHTML=renderHostMemoryComparison(%s,'local');
const lines=[...container.childNodes].filter(node=>node.tagName==='P').map(node=>node.childNodes[0].textContent);
assert.equal(lines[0],%s);
''' % (json.dumps(comparison), json.dumps(host_memory_comparison_lines(comparison)[0])), dom=True)
    assert host_memory_comparison_lines(comparison)[0].count("1 reading") == 2


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_host_memory_reports_coverage_for_each_metric():
    import json

    from giraffe.resources import host_memory_comparison
    from giraffe.summary_text import host_memory_comparison_lines

    gib = 1024**3
    baseline = _host_record((19 * gib, 20 * gib), (gib, gib))
    current = _host_record((14 * gib, 15 * gib), (gib, 2 * gib))
    current["swap"].update(samples=3, attempted=12, coverage_complete=False)
    comparison = host_memory_comparison(current, baseline)
    lines = host_memory_comparison_lines(comparison)
    assert "peak difference -5 GiB" in lines[0]
    assert lines[0].count("12 readings") == 2
    assert "3 of 12 readings" in lines[1]
    assert "comparison unavailable" in lines[1]
    run_render_checks(r'''
const container=document.createElement('div');
container.innerHTML=renderHostMemoryComparison(%s,'local');
const lines=[...container.childNodes].filter(node=>node.tagName==='P').map(node=>node.childNodes[0].textContent);
assert.deepEqual(lines,%s);
''' % (json.dumps(comparison), json.dumps(lines)), dom=True)
