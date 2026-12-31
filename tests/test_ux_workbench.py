"""Behavior contracts for the redesigned endpoint-check workbench."""

import json

import pytest

from tests.test_ux_catalogue import browser_logic
from tests.test_ux_setup import run_browser_logic


def test_editing_from_review_returns_directly_after_validation():
    run_browser_logic(r"""
state.jsonDraft=state.jsonBase='synced';state.setupStep=3;
tokenizerSetupReady=()=>true;
nodes['#new-run-form']={};
const validations=[];
validateRunForm=(form,step)=>{validations.push(step);return true;};
validateSetupChecks=()=>validations.push('checks');
captureFormDraft=updateBounds=()=>{};
await listeners.click({target:{closest:q=>q==='[data-setup-step]'?{dataset:{setupStep:'1',reviewEdit:'true'}}:null}});
assert.equal(state.setupStep,1);assert.equal(state.returnToReview,true);
await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'setup-next'}}:null}});
assert.equal(validations.join(','),'1,2,checks');
assert.equal(state.setupStep,3);assert.equal(state.returnToReview,false);
state.setupStep=2;state.returnToReview=true;validateRunForm=()=>false;
await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'setup-next'}}:null}});
assert.equal(state.setupStep,2);assert.equal(state.returnToReview,true);
""")


def test_return_from_advanced_editor_at_launch_keeps_step_and_reveals_form():
    run_browser_logic(r"""
state.jsonDraft=state.jsonBase='synced';state.setupStep=3;state.configView='json';
nodes['#config-panel-form']=element();
syncConfigView=syncSetupStep=()=>{};
for(const returnToReview of [false,true]){
 state.returnToReview=returnToReview;state.configView='json';
 await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'setup-next'}}:null}});
 assert.equal(state.setupStep,3);assert.equal(state.configView,'form');assert.equal(state.returnToReview,false);
}
""")


def test_run_blueprint_uses_current_allocations_and_never_invents_results():
    run_browser_logic(r"""
state.config={checks:['access','correctness'],targets:[{model:'<private>',url:'http://local/v1'}],max_requests:12,max_duration_seconds:30,concurrency:2};
state.jsonDraft=state.jsonBase='synced';
const original=JSON.stringify(state.config);
const plan={count_kind:'exact',planned_total:4,request_limit:12,required_request_limit:4,
 rows:[{id:'initial',title:'Connection check',requests_per_target:1,kind:'exact',summary:'Shared connection request.',source:'generated'},
 {id:'access',title:'Endpoint response',requests_per_target:0,kind:'exact',summary:'Reused.',source:'generated'},
 {id:'correctness',title:'Known answers',requests_per_target:3,kind:'exact',summary:'Three questions.',source:'generated'}]};
api=()=>{throw new Error('Preview rendering must not send traffic');};
let html=renderRunBlueprint(state.config,plan);
assert.match(html,/4 requests planned/);assert.match(html,/Maximum requests/);
assert.match(html,/data-plan-row="access"/);assert.doesNotMatch(html,/data-plan-row="initial"/);
assert.doesNotMatch(html,/data-plan-check=/);assert.match(html,/per endpoint/);
assert.doesNotMatch(html,/Play example|800 ms|Passed/);
html=renderRunBlueprint(state.config,null);assert.doesNotMatch(html,/4 requests planned|data-plan-row=/);
assert.match(html,/Calculating traffic/);
plan.rows[0].requests_per_target=null;plan.rows[0].kind='bounded';
plan.rows[2].kind='estimate';html=renderRunBlueprint(state.config,plan);
assert.match(html,/adaptive per endpoint/);assert.match(html,/About 3 requests per endpoint/);
assert.equal(JSON.stringify(state.config),original);
""")


def test_check_choices_precede_settings_without_changing_the_run():
    browser_logic(r"""
config.test_options.correctness={samples:11,limits:{min_correctness:.8}};
const original=JSON.stringify(config),markup=renderSharedRunSettings(config)+renderCheckSelection(config);
assert(markup.indexOf('id="shared-settings"')<markup.indexOf('id="test-selection"'));
assert.equal((markup.match(/name="check"/g)||[]).length,bootstrap.checks.length);
assert.equal((markup.match(/id="shared-settings"/g)||[]).length,1);
assert.equal(JSON.stringify(config),original);
""")


def test_intent_browsing_never_selects_checks_or_sends_requests():
    browser_logic(r"""
config.test_options.correctness={samples:11};
const original=JSON.stringify(config),revision=state.configRevision;
nodes['#check-search']={value:'cache'};
let rendered=0;syncTestControls=()=>rendered++;
api=()=>{throw new Error('Browsing must not send traffic');};
for(const category of ['answers','speed','reliability']){
  state.catalogueSearch='cache';
  await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'check-intent'}}:
    q==='[data-category]'?{dataset:{category}}:null}});
  assert.equal(state.catalogueCategory,category);assert.equal(state.catalogueFilter,'all');
  assert.equal(state.catalogueSearch,'');assert.equal(nodes['#check-search'].value,'');
  assert.equal(JSON.stringify(config),original);assert.equal(state.configRevision,revision);
}
assert.equal(rendered,3);browseCheckIntent('unknown');assert.equal(rendered,3);
""")


def test_runtime_shortcuts_preserve_manual_configuration_and_invalidate_discovery():
    run_browser_logic(r"""
const form={elements:{
  url:element({value:'http://remote/v1',setCustomValidity(){}}),
  model:element({value:'manual-model'}),api_key_env:element({value:'MY_KEY'}),
  baseline_id:element({value:'baseline'}),mode:element({value:'normal'}),restart_target:element({value:'primary'})}};
nodes['#new-run-form']=form;nodes['#config-error']=element();
state.config={targets:[{name:'primary',url:'http://remote/v1',model:'manual-model',api_key_env:'MY_KEY',headers_env:{'X-Auth':'HEADER_KEY'}},
 {name:'secondary',url:'http://second/v1',model:'other'}],checks:['access','correctness'],max_requests:123,
 test_options:{correctness:{samples:17}},request_options:{temperature:.3}};
const original=structuredClone(state.config);
state.jsonDraft=state.jsonBase='synced';
state.requestPreview={status:'current'};state.modelDiscovery={status:'connected'};
renderModelDiscovery=renderRequestPreview=updateBounds=()=>{};
readForm=(allowEmpty,{metricsProfile}={})=>{const draft=structuredClone(state.config);draft.targets[0].url=form.elements.url.value;
 draft.targets[0].model=form.elements.model.value;retargetMetricsProfile(state.config.targets[0],draft.targets[0],metricsProfile);return {config:draft};};
api=()=>{throw new Error('A runtime shortcut must not send traffic');};
await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'runtime-shortcut'}}:
 q==='[data-runtime]'?{dataset:{runtime:'Ollama'}}:null}});
assert.equal(form.elements.url.value,'http://localhost:11434/v1');
assert.equal(form.elements.model.value,'manual-model');assert.equal(form.elements.api_key_env.value,'MY_KEY');
assert.equal(state.modelDiscovery,null);assert.equal(state.requestPreview.status,'stale');
const expected=structuredClone(original);expected.targets[0].url=form.elements.url.value;
assert.equal(JSON.stringify(state.config),JSON.stringify(expected));assert(form.elements.url.focused);
assert.equal(state.prefillBaseline,'baseline');
const revision=state.configRevision;useRuntimeShortcut('Ollama');assert.equal(state.configRevision,revision);
state.autoModel='manual-model';state.modelDiscovery={status:'connected'};useRuntimeShortcut('vLLM');
assert.equal(form.elements.url.value,'http://localhost:8000/v1');assert.equal(form.elements.model.value,'');
assert.equal(state.autoModel,null);assert.equal(state.modelDiscovery,null);
useRuntimeShortcut('llama.cpp');
assert.equal(form.elements.url.value,'http://localhost:9931/v1');
state.config.targets[0].metrics_profile='vllm-v1';
useRuntimeShortcut('mlx-lm');
assert.equal(form.elements.url.value,'http://localhost:8080/v1');
assert.equal(state.config.targets[0].metrics_profile,'mlx-lm');
const mlxRevision=state.configRevision;useRuntimeShortcut('mlx-lm');assert.equal(state.configRevision,mlxRevision);
state.config.targets[0].metrics_profile='unknown';
useRuntimeShortcut('mlx-lm');
assert.equal(state.config.targets[0].metrics_profile,'mlx-lm');
useRuntimeShortcut('vLLM');
assert.equal(form.elements.url.value,'http://localhost:8000/v1');
assert.equal(state.config.targets[0].metrics_profile,'unknown');
state.jsonDraft='unapplied';const before=JSON.stringify(state.config);useRuntimeShortcut('SGLang');
assert.equal(JSON.stringify(state.config),before);assert.match(nodes['#config-error'].textContent,/Apply or discard/);
""")


@pytest.mark.realtime(reason="runs the UI in a Node subprocess")
def test_server_switches_through_the_form_follow_the_metrics_source():
    from tests.test_concurrent_load_ui_review import FORM
    browser_logic(FORM + r'''
const remount=()=>{mount();for(const name of ['url','model'])form.elements[name].setCustomValidity=()=>{};};remount();
updateBounds=renderModelDiscovery=syncConfigView=toast=()=>{};renderNew=remount;configError=error=>{if(error)throw error;};
const vllm='http://localhost:8000/v1',sglang='http://localhost:30000/v1',profile=()=>state.config.targets[0].metrics_profile;
const loaded=structuredClone(state.config);Object.assign(loaded.targets[0],{url:vllm,metrics_profile:'vllm-v1',metrics_url:null});
loaded.targets.push({...structuredClone(loaded.targets[0]),name:'other',url:'http://other/v1',metrics_profile:'sglang'});
api=async(path,options)=>{assert.equal(path,'/api/config/draft');return {config:JSON.parse(options.body)};};
await applyConfig(JSON.stringify(loaded),{importing:true});assert.equal(profile(),'vllm-v1');
// Typing goes through the real form reader; leaving and returning restores the known profile.
form.elements.url.value=sglang;captureFormDraft();assert.equal(profile(),'unknown');
assert.equal(state.config.targets[1].metrics_profile,'sglang');
form.elements.url.value=vllm+'/';captureFormDraft();assert.equal(profile(),'vllm-v1');
form.elements.url.value=' '+vllm+' ';form.elements.model.value='other-model';captureFormDraft();assert.equal(profile(),'vllm-v1');
// A past run's recorded profile is reused only for the same metrics source.
state.runs=[{targets:[{url:'http://gpu-a/v1',model:'m',metrics_profile:'sglang',metrics_url:null},
 {url:'http://gpu-b/v1',model:'m',metrics_profile:'sglang',metrics_url:'http://gpu-b:9/metrics'},{url:'http://gpu-c/v1',model:'m'}]}];
useRecentEndpoint('http://gpu-a/v1','m');assert.equal(profile(),'sglang');
useRecentEndpoint('http://gpu-b/v1','m');assert.equal(profile(),'unknown');
useRecentEndpoint('http://gpu-c/v1','m');assert.equal(profile(),'unknown');
// An explicit metrics URL owns the source: server moves keep it, metrics moves reset it.
state.config.targets[0].metrics_profile='vllm-v1';form.elements.metrics_url.value='http://scrape/metrics';captureFormDraft();assert.equal(profile(),'unknown');
state.config.targets[0].metrics_profile='vllm-v1';form.elements.url.value=sglang;captureFormDraft();assert.equal(profile(),'vllm-v1');
form.elements.metrics_url.value='http://scrape-2/metrics';captureFormDraft();assert.equal(profile(),'unknown');
form.elements.metrics_url.value='';
// Quick fill shares the same choke point and keeps its no-op guarantee.
useRuntimeShortcut('mlx-lm');assert.equal(profile(),'mlx-lm');
const revision=state.configRevision;useRuntimeShortcut('mlx-lm');assert.equal(state.configRevision,revision);
useRuntimeShortcut('vLLM');assert.equal(profile(),'vllm-v1');useRuntimeShortcut('SGLang');assert.equal(profile(),'unknown');
// Whole-config replacements are authoritative, even when the server changes too.
const applied=structuredClone(state.config);Object.assign(applied.targets[0],{url:'http://new/v1',metrics_profile:'sglang'});
await applyConfig(JSON.stringify(applied));assert.equal(profile(),'sglang');
form.elements.url.value='http://elsewhere/v1';captureFormDraft();form.elements.url.value='http://new/v1';captureFormDraft();assert.equal(profile(),'sglang');
// A non-mlx Quick fill on the same URL clears a stale mlx-lm profile, once.
form.elements.url.value='http://localhost:8000/v1';captureFormDraft();state.config.targets[0].metrics_profile='mlx-lm';
let quickRevision=state.configRevision;useRuntimeShortcut('vLLM');assert.equal(profile(),'unknown');assert.notEqual(state.configRevision,quickRevision);
quickRevision=state.configRevision;useRuntimeShortcut('vLLM');assert.equal(state.configRevision,quickRevision);
// A profile chosen through the form survives a URL round trip.
const mlx=structuredClone(state.config);Object.assign(mlx.targets[0],{url:'http://localhost:8080/v1',metrics_profile:'unknown'});
await applyConfig(JSON.stringify(mlx));useRuntimeShortcut('mlx-lm');assert.equal(profile(),'mlx-lm');
form.elements.url.value='http://away/v1';captureFormDraft();form.elements.url.value='http://localhost:8080/v1';captureFormDraft();assert.equal(profile(),'mlx-lm');
// The most recent run on a source decides, including 'unknown'; an authoritative 'unknown' load is remembered too.
state.runs=[{targets:[{url:'http://gpu-d/v1',model:'m',metrics_profile:'unknown'}]},{targets:[{url:'http://gpu-d/v1',model:'m',metrics_profile:'sglang'}]}];
useRecentEndpoint('http://gpu-d/v1','m');assert.equal(profile(),'unknown');
state.runs=[];const plain=structuredClone(state.config);Object.assign(plain.targets[0],{url:'http://gpu-e/v1',metrics_profile:'sglang'});
await applyConfig(JSON.stringify(plain));plain.targets[0].metrics_profile='unknown';await applyConfig(JSON.stringify(plain));
form.elements.url.value='http://away/v1';captureFormDraft();form.elements.url.value='http://gpu-e/v1';captureFormDraft();assert.equal(profile(),'unknown');
// A newer authoritative 'unknown' replaces an older profile for the same source.
const older=structuredClone(state.config);Object.assign(older.targets[0],{url:'http://gpu-u/v1',metrics_profile:'sglang'});
await applyConfig(JSON.stringify(older));const newer=structuredClone(state.config);newer.targets[0].metrics_profile='unknown';
await applyConfig(JSON.stringify(newer));
form.elements.url.value='http://away/v1';captureFormDraft();form.elements.url.value='http://gpu-u/v1';captureFormDraft();assert.equal(profile(),'unknown');
// Review 4810587967: the source is the URL the runner scrapes, not the address text.
const proxied=structuredClone(state.config);Object.assign(proxied.targets[0],{url:'http://localhost:8000/v1',metrics_profile:'vllm-v1',metrics_url:null});
await applyConfig(JSON.stringify(proxied));form.elements.url.value='http://localhost:8000/proxy/v1';captureFormDraft();assert.equal(profile(),'vllm-v1');
Object.assign(proxied.targets[0],{metrics_url:'http://localhost:9400/metrics'});await applyConfig(JSON.stringify(proxied));
form.elements.metrics_url.value='http://localhost:9400/metrics/';captureFormDraft();assert.equal(profile(),'unknown');
// Review 4810587968: Quick fill leaves an explicit exporter's profile alone.
const exporter=structuredClone(state.config);Object.assign(exporter.targets[0],{url:'http://localhost:8000/v1',metrics_url:'http://localhost:9400/metrics',metrics_profile:'vllm-v1'});
await applyConfig(JSON.stringify(exporter));
form.elements.metrics_url.value='http://localhost:9400/metrics';captureFormDraft();assert.equal(profile(),'vllm-v1');
useRuntimeShortcut('mlx-lm');assert.equal(profile(),'vllm-v1');useRuntimeShortcut('vLLM');assert.equal(profile(),'vllm-v1');
assert.equal(form.elements.url.value,'http://localhost:8000/v1');
// Review 4810587972: Recent follows the newest run's 'unknown', not an older override.
form.elements.metrics_url.value='';captureFormDraft();
state.runs=[{targets:[{url:'http://sglang-host:30000/v1',model:'m',metrics_profile:'unknown'}]},{targets:[{url:'http://sglang-host:30000/v1',model:'m',metrics_profile:'vllm-v1'}]}];
useRecentEndpoint('http://sglang-host:30000/v1','m');assert.equal(profile(),'unknown');
// Review 4810587978: two targets sharing an exporter keep their own profiles.
const shared=structuredClone(state.config);shared.targets=[{...shared.targets[0],url:'http://a/v1',metrics_url:'http://localhost:9400/metrics',metrics_profile:'sglang'},
 {...shared.targets[0],name:'second',url:'http://b/v1',metrics_url:'http://localhost:9400/metrics',metrics_profile:'vllm-v1'}];
await applyConfig(JSON.stringify(shared));
form.elements.metrics_url.value='http://localhost:9401/metrics';captureFormDraft();form.elements.metrics_url.value='http://localhost:9400/metrics';captureFormDraft();
assert.equal(profile(),'sglang');assert.equal(state.config.targets[1].metrics_profile,'vllm-v1');
''')



@pytest.mark.realtime(reason="runs the UI in a Node subprocess")
def test_metrics_profile_matrix_follows_target_and_normalized_scrape_url():
    from tests.test_concurrent_load_ui_review import FORM
    browser_logic(FORM + r"""
const remount=()=>{mount();for(const name of ['url','model'])form.elements[name].setCustomValidity=()=>{};};remount();
updateBounds=renderModelDiscovery=syncConfigView=toast=()=>{};renderNew=remount;configError=error=>{if(error)throw error;};
api=async(path,options)=>{assert.equal(path,'/api/config/draft');return {config:JSON.parse(options.body)};};
const base=structuredClone(state.config.targets[0]),profile=()=>state.config.targets[0].metrics_profile;
const load=async(...targets)=>{metricsProfiles.clear();state.runs=[];const config=structuredClone(state.config);
 config.targets=targets.map((t,i)=>({...structuredClone(base),name:i?'t'+i:'local',model:'m',metrics_url:null,...t}));
 await applyConfig(JSON.stringify(config));form.elements.metrics_url.value=config.targets[0].metrics_url || '';};
const type=(fields)=>{for(const [k,v] of Object.entries(fields))form.elements[k].value=v;captureFormDraft();return profile();};
// Typing a new server, the same server, a path-only change, and host case / default-port variants.
await load({url:'http://localhost/v1',metrics_profile:'vllm-v1'});
assert.equal(type({url:'http://localhost/v1'}),'vllm-v1');assert.equal(type({url:'http://localhost/proxy/v1'}),'vllm-v1');
assert.equal(type({url:'http://LOCALHOST:80/v1'}),'vllm-v1');assert.equal(type({url:'http://elsewhere/v1'}),'unknown');
assert.equal(type({url:'http://localhost/v1'}),'vllm-v1');
// Explicit metrics_url: set to a new exporter, trailing slash is distinct, equivalent spelling and clearing keep it.
assert.equal(type({metrics_url:'http://scrape/metrics'}),'unknown');assert.equal(type({metrics_url:'http://localhost/metrics/'}),'unknown');
assert.equal(type({metrics_url:'http://localhost:80/metrics'}),'vllm-v1');assert.equal(type({metrics_url:''}),'vllm-v1');
// Review 4810702906: an explicit, differently spelled scrape URL equal to the inferred one keeps the profile when cleared.
await load({url:'http://localhost/v1',metrics_url:'http://LOCALHOST:80/metrics',metrics_profile:'vllm-v1'});
assert.equal(type({metrics_url:''}),'vllm-v1');
// Quick fill for every runtime without metrics_url: mlx-lm and TensorRT-LLM force their profile, the others resolve normally, repeats are no-ops.
const urls={Ollama:'http://localhost:11434/v1',vLLM:'http://localhost:8000/v1',SGLang:'http://localhost:30000/v1','LM Studio':'http://localhost:1234/v1','llama.cpp':'http://localhost:9931/v1','mlx-lm':'http://localhost:8080/v1',
 TGI:'http://localhost:8080/v1',LMDeploy:'http://localhost:23333/v1','TensorRT-LLM':'http://localhost:8000/v1'};
const forced={'mlx-lm':'mlx-lm','TensorRT-LLM':'tensorrt-llm'};
assert.deepEqual(Array.from(quickFillEngines(),engine=>engine.name),Object.keys(urls));
for(const runtime of Object.keys(urls)){
 await load({url:'http://start/v1',metrics_profile:'sglang'});useRuntimeShortcut(runtime);
 assert.equal(form.elements.url.value,urls[runtime]);assert.equal(profile(),forced[runtime] || 'unknown');
 const revision=state.configRevision;useRuntimeShortcut(runtime);assert.equal(state.configRevision,revision);
 // Another engine's forced profile on the runtime's own source is replaced once.
 for(const [other,stale] of Object.entries(forced))if(runtime!==other){await load({url:urls[runtime],metrics_profile:stale});useRuntimeShortcut(runtime);assert.equal(profile(),forced[runtime] || 'unknown');
  const again=state.configRevision;useRuntimeShortcut(runtime);assert.equal(state.configRevision,again);}
 // With an explicit metrics URL Quick fill never touches the profile.
 await load({url:'http://start/v1',metrics_url:'http://localhost:9400/metrics',metrics_profile:'mlx-lm'});useRuntimeShortcut(runtime);
 assert.equal(form.elements.url.value,urls[runtime]);assert.equal(profile(),'mlx-lm');
}
// Engines that share a default port: the second click never keeps the first engine's forced profile.
for(const [first,second] of [['TensorRT-LLM','vLLM'],['mlx-lm','TGI']]){
 await load({url:'http://start/v1',metrics_profile:'unknown'});
 useRuntimeShortcut(first);assert.equal(profile(),forced[first]);useRuntimeShortcut(second);assert.equal(profile(),'unknown');
}
// Review 4810702896: a different URL on the same scrape source clears mlx-lm on the first vLLM click; the second is a no-op.
await load({url:'http://localhost:8000/proxy/v1',metrics_profile:'mlx-lm'});
useRuntimeShortcut('vLLM');assert.equal(form.elements.url.value,'http://localhost:8000/v1');assert.equal(profile(),'unknown');
let revision=state.configRevision;useRuntimeShortcut('vLLM');assert.equal(state.configRevision,revision);assert.equal(profile(),'unknown');
// Quick fill's known profile still comes back when the source has memory.
await load({url:'http://localhost:8000/v1',metrics_profile:'vllm-v1'});type({url:'http://away/v1'});useRuntimeShortcut('vLLM');assert.equal(profile(),'vllm-v1');
// Review 4810702893: Recent on a shared exporter picks the target with the same url and model.
await load({url:'http://unrelated/v1',metrics_profile:'unknown'});
state.runs=[{targets:[{url:'http://shared:8000/vllm/v1',model:'v',metrics_profile:'vllm-v1'},{url:'http://shared:8000/sglang/v1',model:'s',metrics_profile:'sglang'}]}];
useRecentEndpoint('http://shared:8000/sglang/v1','s');assert.equal(profile(),'sglang');
type({url:'http://unrelated/v1'});useRecentEndpoint('http://shared:8000/vllm/v1','v');assert.equal(profile(),'vllm-v1');
// No exact match: disagreeing targets keep auto-detection, agreeing targets give their profile.
type({url:'http://unrelated/v1'});useRecentEndpoint('http://shared:8000/other/v1','s');assert.equal(profile(),'unknown');
state.runs=[{targets:[{url:'http://agree:8000/a/v1',model:'a',metrics_profile:'sglang'},{url:'http://agree:8000/b/v1',model:'b',metrics_profile:'sglang'}]}];
type({url:'http://unrelated/v1'});useRecentEndpoint('http://agree:8000/c/v1','c');assert.equal(profile(),'sglang');
// Single-target runs: the newest run on the source decides, even with 'unknown' over an older explicit profile.
state.runs=[{targets:[{url:'http://solo/v1',model:'m',metrics_profile:'unknown'}]},{targets:[{url:'http://solo/v1',model:'m',metrics_profile:'vllm-v1'}]}];
type({url:'http://unrelated/v1'});useRecentEndpoint('http://solo/v1','m');assert.equal(profile(),'unknown');
state.runs=[{targets:[{url:'http://solo2/v1',model:'m',metrics_profile:'vllm-v1'}]}];
type({url:'http://unrelated/v1'});useRecentEndpoint('http://SOLO2:80/v1','m');assert.equal(profile(),'vllm-v1');
// Review 4810702901: renaming the endpoint keeps its memory across a Quick fill round trip.
await load({url:'http://localhost:8000/v1',metrics_profile:'vllm-v1'});
assert.equal(type({name:'renamed'}),'vllm-v1');useRuntimeShortcut('SGLang');assert.equal(profile(),'unknown');
assert.equal(type({url:'http://localhost:8000/v1'}),'vllm-v1');form.elements.name.value='local';
// A multi-target config sharing an exporter: only the form's target is remembered, in either order.
await load({url:'http://a/v1',metrics_url:'http://localhost:9400/metrics',metrics_profile:'sglang'},{url:'http://b/v1',metrics_url:'http://localhost:9400/metrics',metrics_profile:'vllm-v1'});
type({metrics_url:'http://localhost:9401/metrics'});assert.equal(type({metrics_url:'http://localhost:9400/metrics'}),'sglang');
assert.equal(state.config.targets[1].metrics_profile,'vllm-v1');
// JSON apply with a new url and explicit profile is authoritative, and a later whole load overrides memory and history.
await load({url:'http://first/v1',metrics_profile:'unknown'});
const applied=structuredClone(state.config);Object.assign(applied.targets[0],{url:'http://new/v1',metrics_profile:'sglang'});
await applyConfig(JSON.stringify(applied));assert.equal(profile(),'sglang');
state.runs=[{targets:[{url:'http://new/v1',model:'m',metrics_profile:'vllm-v1'}]}];
type({url:'http://away/v1'});assert.equal(type({url:'http://new/v1'}),'sglang');
applied.targets[0].metrics_profile='unknown';await applyConfig(JSON.stringify(applied));
type({url:'http://away/v1'});assert.equal(type({url:'http://new/v1'}),'unknown');
// Review 4810897513: an explicit exporter path is kept as written; only the origin is normalized.
await load({url:'http://localhost:8000/v1',metrics_url:'http://localhost:9400/service/%2E/metrics',metrics_profile:'vllm-v1'});
assert.equal(type({metrics_url:'http://localhost:9400/service/metrics'}),'unknown');
assert.equal(type({metrics_url:'http://LOCALHOST:9400/service/%2E/metrics#frag'}),'vllm-v1');
// Review 4810976028: compare as HTTPX requests it; dot segments clear, UTF-8 escapes match, %2E stays distinct.
await load({url:'http://localhost/v1',metrics_url:null,metrics_profile:'vllm-v1'});
assert.equal(type({metrics_url:'http://LOCALHOST:80/monitor/../metrics'}),'vllm-v1');
await load({url:'http://localhost:8000/v1',metrics_url:'http://localhost:9400/café/metrics',metrics_profile:'sglang'});
assert.equal(type({metrics_url:'http://localhost:9400/caf%C3%A9/metrics'}),'sglang');
await load({url:'http://localhost:8000/v1',metrics_url:'http://localhost:9400/service/metrics',metrics_profile:'vllm-v1'});
assert.equal(type({metrics_url:'http://localhost:9400/service/%2E/metrics'}),'unknown');
// Review 4810897508: Quick fill decides on the edited form, not the last captured config.
await load({url:'http://unrelated/v1',metrics_profile:'unknown'});
state.runs=[{targets:[{url:'http://localhost:8000/v1',model:'m',metrics_profile:'mlx-lm'}]}];
form.elements.url.value='http://localhost:8000/v1';useRuntimeShortcut('vLLM');captureFormDraft();assert.equal(profile(),'unknown');
revision=state.configRevision;useRuntimeShortcut('vLLM');assert.equal(state.configRevision,revision);
await load({url:'http://remote-mlx:8080/v1',metrics_profile:'mlx-lm'});
form.elements.url.value='http://localhost:8080/v1';useRuntimeShortcut('mlx-lm');captureFormDraft();assert.equal(profile(),'mlx-lm');
revision=state.configRevision;useRuntimeShortcut('mlx-lm');assert.equal(state.configRevision,revision);
// Review 4810897502: a Recent pick on the form's scrape source uses that saved target's profile, without remembering it.
const vllmTarget={url:'http://shared:8000/vllm/v1',model:'v',metrics_profile:'vllm-v1'},sglangTarget={url:'http://shared:8000/sglang/v1',model:'s',metrics_profile:'sglang'};
await load({url:'http://unrelated/v1',metrics_profile:'unknown'});state.runs=[{targets:[vllmTarget,sglangTarget]}];
useRecentEndpoint(vllmTarget.url,'v');assert.equal(profile(),'vllm-v1');useRecentEndpoint(sglangTarget.url,'s');assert.equal(profile(),'sglang');
assert(!metricsProfiles.has('http://shared:8000/metrics'));
await load({url:'http://unrelated/v1',metrics_profile:'unknown'});state.runs=[{targets:[vllmTarget]},{targets:[sglangTarget]}];
useRecentEndpoint(sglangTarget.url,'s');assert.equal(profile(),'sglang');
""")

HTTPX_PARITY_URLS = [
    "http://LOCALHOST:80/monitor/../metrics", "http://localhost:9400/café/metrics",
    "http://localhost:9400/caf%C3%A9/metrics", "http://localhost:9400/service/%2E/metrics",
    "http://localhost:9400/a b/metrics?x=1#f", "http://localhost:9400/a/./metrics", "http://localhost:9400/a/..",
    "http://localhost:9400/../../metrics", "http://localhost:9400/a/%2e/metrics", "http://localhost:9400/a%2Fb/metrics",
    "http://localhost:9400/a%c3%a9/%C3%A9/metrics", "http://Exporter.LOCAL:9400/metrics", "http://localhost:80/metrics",
    "http://localhost:8080/metrics", "https://localhost:443/metrics", "http://localhost:9400/metrics?q=a b&n=é",
    "http://localhost:9400", "http://localhost:9400/metrics#section", "http://localhost:9400/a//../b",
]


@pytest.mark.realtime(reason="runs the UI in a Node subprocess")
def test_explicit_metrics_source_matches_httpx_request_url():
    httpx = pytest.importorskip("httpx")
    expected = []
    for raw in HTTPX_PARITY_URLS:
        url = httpx.URL(raw)
        # The request line HTTPX sends: normalized netloc plus raw path (an empty path is requested as "/").
        expected.append(f"{url.scheme}://{url.netloc.decode()}{url.raw_path.decode()}")
    browser_logic(f"""
const urls={json.dumps(HTTPX_PARITY_URLS)},expected={json.dumps(expected)};
assert.deepEqual(urls.map(metrics_url=>metricsSource({{metrics_url}})),expected);
""")


def test_history_search_combines_with_outcome_and_escapes_terms():
    run_browser_logic(r"""
nodes['#main']=element();nodes['#run-filter']=element();nodes['#run-search']=element();
state.runs=[{id:'alpha',run_id:'external-one',state:'completed',overall:'fail',targets:[{name:'Production',model:'Llama',url:'http://gpu-a/v1'}]},
 {id:'beta',state:'completed',overall:'pass',targets:[{name:'Staging',model:'Llama',url:'http://gpu-b/v1'}]},
 {id:'gamma',state:'running',targets:[{name:'Canary',model:'Qwen'}]}];
for(const query of [' ALPHA ','external-one','Production','GPU-A']){
 state.historySearch=query;assert.equal(filteredRuns().map(run=>run.id).join(','),'alpha');
}
state.historySearch='llama';state.filter='pass';assert.equal(filteredRuns().map(run=>run.id).join(','),'beta');
state.filter='active';state.historySearch='qWen';assert.equal(filteredRuns().map(run=>run.id).join(','),'gamma');
state.filter='pass';renderRuns();assert(!nodes['#main'].innerHTML.split('class="history-layout')[1].includes('href="#runs/alpha"'));
state.historySearch='"><img src=x>';renderRuns();
assert.match(nodes['#main'].innerHTML,/&quot;&gt;&lt;img src=x&gt;/);assert.doesNotMatch(nodes['#main'].innerHTML,/<img src=x>/);
await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'clear-filter'}}:null}});
assert.equal(state.filter,'all');assert.equal(state.historySearch,'');assert.equal(filteredRuns().length,3);
""")


def test_history_poll_redraw_keeps_search_selection_and_filter_focus():
    run_browser_logic(r"""
nodes['#main']=element();nodes['#run-filter']=element({id:'run-filter'});
nodes['#run-search']=element({id:'run-search',selectionStart:1,selectionEnd:3,
 setSelectionRange(start,end){this.restored=[start,end];}});
state.runs=[{id:'first',state:'completed',overall:'pass',targets:[]}];state.historySearch='test';
document.activeElement=nodes['#run-search'];
refreshRuns=async()=>{state.runs.push({id:'second',state:'completed',overall:'fail',targets:[]});};
schedulePoll=connectionError=()=>{};
await pollRuns(state.routeVersion);assert(nodes['#run-search'].focused);
assert.equal(nodes['#run-search'].restored.join(','),'1,3');
document.activeElement=nodes['#run-filter'];await pollRuns(state.routeVersion);
assert(nodes['#run-filter'].focused);
""")


def test_single_navigator_preserves_target_identity_and_focuses_selected_evidence():
    browser_logic(r"""
config.targets=[{name:'local',model:'one'},{name:'staging <b>',model:'two'}];config.checks=['access','correctness','tools'];
const check=(target,id,status)=>({target,id,status,title:id,required:true,summary:'Recorded '+status,metrics:{},evidence_ids:[]});
const report={checks:[check('local','access','pass'),check('staging <b>','access','fail'),
 check('local','tools','skipped'),check('local','json','skipped'),check('local','baseline','fail')],
 manifest:{config},requests:[]};
state.detail={report};runViewState.selectedCheck='staging <b>:access';
const markup=renderChecks(report);
assert.match(markup,/data-check="local:access"/);assert.match(markup,/data-check="staging &lt;b&gt;:access"/);
assert.doesNotMatch(markup,/result-check-strip/);
assert.match(markup,/data-check="local:tools"/);assert.doesNotMatch(markup,/data-check="local:baseline"/);
assert.match(markup,/>[^<]*staging &lt;b&gt;/);
nodes['#result-content']={};
let focused=false;
nodes['.check-detail h2']={setAttribute(){},focus(){focused=true;}};
const clicked={dataset:{check:'local:access'},closest:q=>q==='.result-check-strip'?{}:null};
await listeners.click({target:{closest:q=>q==='[data-check]'?clicked:null}});
assert.equal(runViewState.selectedCheck,'local:access');
// The expanded evidence belongs to the clicked target's check, not the same check on the other target.
const expanded=nodes['#result-content'].innerHTML,finding=key=>expanded.split('data-finding="').find(part=>part.startsWith(key+'"'))||'';
assert.match(finding('local:access'),/class="finding-expanded check-detail"/);assert.doesNotMatch(finding('staging &lt;b&gt;:access'),/finding-expanded/);
assert.match(finding('local:access'),/data-check="local:access" aria-pressed="true"/);assert(focused);
""")


def test_request_inspector_prioritizes_answers_without_losing_measurements():
    browser_logic(r"""
nodes['#request-dialog']={showModal(){this.shown=true;}};
const record={id:'request-one',fixture_id:'example',target:'local',scenario:'correctness',status:'completed',
 score:false,score_message:'Expected <Paris>',output:'Actual <London>',output_chars:15,reasoning:'Reason <text>',
 evaluation:{scorer:'exact',expected:'Reference <Paris>',expected_provided:true,messages:[{role:'user',content:'Capital?'}]},
 traffic_stage:0,traffic_rate_rps:3,traffic_class:'short',dispatch_lag_ms:7,elapsed_ms:123,first_output_ms:11,
 last_output_ms:119,first_reasoning_ms:9,max_stream_gap_ms:14,input_tokens:22,output_tokens:33,
 http_status:200,finish_reason:'stop',valid:true,stream:true,stream_terminated:true};
state.detail={report:{manifest:{config},requests:[record]}};const before=JSON.stringify(record);
openRequest('request-one');assert(nodes['#request-dialog'].shown);
const markup=nodes['#request-dialog'].innerHTML;
const timing=markup.indexOf('<details class="request-timing">');assert(timing>0);
assert(markup.indexOf('Expected answer')<timing);assert(markup.indexOf('Actual answer')<timing);
assert.match(markup,/Reference &lt;Paris&gt;/);assert.match(markup,/Actual &lt;London&gt;/);
assert.match(markup,/<details class="request-timing"><summary>Timing & transport details<\/summary>/);
const measurements=markup.slice(timing,markup.indexOf('</details>',timing));
for(const label of ['Arrival rate','Local dispatch delay','Elapsed','First answer','Last answer',
 'First reasoning','Longest stream gap','Input / output tokens','HTTP / finish reason'])assert(measurements.includes(label));
for(const value of ['3 requests/s','7 ms','123 ms','11 ms','119 ms','9 ms','14 ms','22 / 33','200 / stop'])assert(measurements.includes(value));
assert.match(markup,/<details class="request-reasoning"><summary>Reasoning output<\/summary>/);
assert.match(markup,/Reason &lt;text&gt;/);assert.equal(JSON.stringify(record),before);
delete record.output;openRequest('request-one');
assert.match(nodes['#request-dialog'].innerHTML,/Body not retained/);
assert.match(nodes['#request-dialog'].innerHTML,/123 ms/);
""")


def test_default_route_opens_setup_and_history_is_explicit():
    run_browser_logic(r"""
nodes['#main']=element();let rendered=0,scheduled=0,requests=0;
clearPoll=updateNav=()=>{};renderRuns=()=>rendered++;schedulePoll=()=>scheduled++;
refreshRuns=async()=>{};api=()=>{requests++;throw new Error('Navigation must not send endpoint traffic');};
location.hash='';state.runs=[];state.active=null;await route();
assert.equal(location.hash,'#new');assert.equal(rendered,0);assert.equal(scheduled,0);
location.hash='#runs';await route();assert.equal(location.hash,'#runs');assert.equal(rendered,1);
location.hash='';state.runs=[{id:'saved'}];await route();assert.equal(location.hash,'#new');assert.equal(rendered,1);
location.hash='';state.runs=[];state.active='active-run';await route();assert.equal(location.hash,'#runs/active-run');assert.equal(rendered,1);
assert.equal(requests,0);
""")


def test_clear_api_key_keeps_regenerated_section_open_and_focuses_fresh_input():
    run_browser_logic(r"""
const oldInput=element({value:'secret'}),oldSection=element({open:true});
nodes['#connection-auth']=oldSection;nodes['#new-run-form']={elements:{api_key:oldInput}};
sessionAPIKey={url:'http://local/v1',key:'secret'};
let renders=0;
invalidateModelDiscovery=captureFormDraft=configChanged=()=>{};
renderNew=()=>{
 renders++;assert.equal(sessionAPIKey,null);assert.equal(oldInput.value,'');
 nodes['#connection-auth']=element({open:false});nodes['#new-run-form']={elements:{api_key:element()}};
};
await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'clear-api-key'}}:null}});
assert.equal(renders,1);assert.notEqual(nodes['#connection-auth'],oldSection);
assert.equal(nodes['#connection-auth'].open,true);
assert.equal(nodes['#new-run-form'].elements.api_key.focused,true);
assert.equal(oldInput.focused,undefined);
""")


def quick_fill_regression(script):
    from tests.test_concurrent_load_ui_review import FORM
    browser_logic(FORM + r'''
const remount=()=>{mount();for(const name of ['url','model'])form.elements[name].setCustomValidity=()=>{};};remount();
updateBounds=renderModelDiscovery=syncConfigView=syncSetupStep=toast=()=>{};renderNew=remount;
configError=error=>{if(error)throw error;};
api=async(path,options)=>{assert.equal(path,'/api/config/draft');return {config:JSON.parse(options.body)};};
const base=structuredClone(state.config.targets[0]);
const load=async target=>{metricsProfiles.clear();state.runs=[];const config=structuredClone(state.config);
 config.targets=[{...structuredClone(base),name:'local',model:'m',metrics_url:null,...target}];
 await applyConfig(JSON.stringify(config),{importing:true});form.elements.metrics_url.value=target.metrics_url || '';};
const profile=()=>readForm(true).config.targets[0].metrics_profile;
const typeMetrics=url=>{form.elements.metrics_url.value=url;captureFormDraft();};
''' + script)


@pytest.mark.realtime(reason="runs the UI in a Node subprocess")
def test_new_shortcuts_reject_incompatible_history_profiles():
    quick_fill_regression(r'''
for(const [engine,url,stale,matching] of [
 ['TGI','http://localhost:8080/v1','vllm-v1','tgi'],
 ['LMDeploy','http://localhost:23333/v1','sglang','lmdeploy']]){
 for(const previous of [stale,matching]){
  await load({url:'http://start/v1',metrics_profile:'unknown'});
  state.runs=[{targets:[{url,model:'m',metrics_profile:previous}]}];
  useRuntimeShortcut(engine);assert.equal(profile(),previous===matching?matching:'unknown');
 }
}
''')


@pytest.mark.realtime(reason="runs the UI in a Node subprocess")
def test_shared_port_shortcuts_invalidate_connection_and_preserve_repeat_and_manual_model():
    quick_fill_regression(r'''
for(const [first,second] of [['mlx-lm','TGI'],['vLLM','TensorRT-LLM']]){
 await load({url:'http://start/v1',metrics_profile:'unknown'});useRuntimeShortcut(first);
 const url=form.elements.url.value;
 form.elements.model.value='found-model';state.autoModel='found-model';
 sessionAPIKey={url,key:'dummy-key'};state.modelDiscovery={status:DISCOVERY.PENDING,key:modelDiscoveryKey()};
 const sequence=state.modelDiscoverySequence;
 useRuntimeShortcut(second);
 assert.equal(form.elements.url.value,url);assert.equal(apiKeyFor(url),'');
 assert.equal(form.elements.model.value,'');assert.equal(state.autoModel,null);
 assert.equal(state.modelDiscovery,null);assert(state.modelDiscoverySequence>sequence);
 form.elements.model.value='manual-model';sessionAPIKey={url,key:'new-key'};
 const revision=state.configRevision;useRuntimeShortcut(second);
 assert.equal(form.elements.model.value,'manual-model');assert.equal(apiKeyFor(url),'new-key');
 assert.equal(state.configRevision,revision);
 useRuntimeShortcut(first);assert.equal(form.elements.model.value,'manual-model');assert.equal(apiKeyFor(url),'');
}
// A whole-target import must not retain the prior shortcut identity.
await load({url:'http://localhost:8000/v1',metrics_profile:'vllm-v1'});
form.elements.model.value='found-model';state.autoModel='found-model';
sessionAPIKey={url:form.elements.url.value,key:'imported-key'};
useRuntimeShortcut('TensorRT-LLM');assert.equal(form.elements.model.value,'');assert.equal(apiKeyFor(form.elements.url.value),'');
''')


@pytest.mark.parametrize('exporter', ['http://localhost:9400/metrics', 'http://localhost:8000/metrics'])
@pytest.mark.realtime(reason="runs the UI in a Node subprocess")
def test_clearing_exporter_restores_the_selected_engine_profile(exporter):
    quick_fill_regression('const exporter=' + json.dumps(exporter) + r''';
await load({url:'http://start/v1',metrics_profile:'unknown'});
useRuntimeShortcut('TensorRT-LLM');typeMetrics(exporter);
const explicitProfile=profile();useRuntimeShortcut('vLLM');assert.equal(profile(),explicitProfile);
// An unrelated JSON edit must preserve the choice while the exporter is active.
const edited=structuredClone(state.config);edited.max_requests=77;
await applyConfig(JSON.stringify(edited));form.elements.metrics_url.value=exporter;
typeMetrics('');assert.equal(profile(),'unknown');
// The pending choice must not overwrite an explicit exporter's remembered parser.
await load({url:'http://localhost:8000/v1',metrics_url:exporter,metrics_profile:'sglang'});
useRuntimeShortcut('TensorRT-LLM');assert.equal(profile(),'sglang');
assert.equal(metricsProfiles.get(metricsSource({metrics_url:exporter})),'sglang');
typeMetrics('');assert.equal(profile(),'tensorrt-llm');
typeMetrics(exporter);assert.equal(profile(),'sglang');
typeMetrics('');assert.equal(profile(),'tensorrt-llm');
// The displaced exporter survives eviction from the general session cache.
metricsProfiles.clear();state.runs=[{targets:[{...state.config.targets[0],metrics_url:exporter,metrics_profile:'sglang'}]}];
typeMetrics(exporter);assert.equal(profile(),'sglang');
// With no remembered exporter, adding the same scrape address preserves the current parser.
await load({url:'http://localhost:8000/v1',metrics_profile:'unknown'});
useRuntimeShortcut('TensorRT-LLM');
typeMetrics('http://LOCALHOST:8000/metrics');assert.equal(profile(),'tensorrt-llm');
''')


@pytest.mark.parametrize('repeat_shortcut', [False, True])
@pytest.mark.realtime(reason="runs the UI in a Node subprocess")
def test_explicit_same_source_preserves_recent_profile_over_stale_memory(repeat_shortcut):
    quick_fill_regression('const repeatShortcut=' + json.dumps(repeat_shortcut) + r'''
const url='http://localhost:8000/v1',exporter='http://LOCALHOST:8000/metrics';
await load({url,metrics_profile:'tensorrt-llm'});
state.runs=[{targets:[{url,model:'m',metrics_profile:'vllm-v1'}]}];
useRecentEndpoint(url,'m');assert.equal(profile(),'vllm-v1');
assert.equal(metricsProfiles.get(metricsSource({url})),'tensorrt-llm');
if(repeatShortcut)useRuntimeShortcut('vLLM');
typeMetrics(exporter);assert.equal(profile(),'vllm-v1');
typeMetrics('');assert.equal(profile(),'vllm-v1');
// A different exporter still resolves its own remembered profile.
metricsProfiles.set('http://localhost:9400/metrics','sglang');
typeMetrics('http://localhost:9400/metrics');assert.equal(profile(),'sglang');
''')


@pytest.mark.realtime(reason="runs the UI in a Node subprocess")
def test_json_removing_exporter_keeps_its_explicitly_requested_profile():
    quick_fill_regression(r'''
const url='http://localhost:8080/v1',exporter='http://localhost:8080/metrics';
await load({url,metrics_url:exporter,metrics_profile:'tgi'});
useRuntimeShortcut('mlx-lm');
const edited=structuredClone(state.config);edited.targets[0].metrics_url=null;
await applyConfig(JSON.stringify(edited));captureFormDraft();
assert.equal(profile(),'tgi');
typeMetrics(exporter);assert.equal(profile(),'tgi');
// The authoritative imported engine still invalidates a later same-port switch.
form.elements.model.value='found-model';state.autoModel='found-model';
sessionAPIKey={url,key:'dummy-key'};
// Return to implicit metrics, where the JSON target declares TGI.
typeMetrics('');useRuntimeShortcut('mlx-lm');
assert.equal(form.elements.model.value,'');assert.equal(apiKeyFor(url),'');
''')
