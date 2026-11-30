"""User-visible regressions from the Concurrent load UI review."""
import pytest
from giraffe.models import RunConfig


from tests.test_ux_catalogue import browser_logic

TARGET = {"name": "local", "url": "http://localhost:1/v1", "model": "test"}

FORM = r'''
config.checks=['load'];state.config=structuredClone(config);state.setupStep=3;
state.jsonDraft=state.jsonBase=null;
const controls=[],form={elements:{},querySelectorAll:selector=>selector.includes('[data-test-editor]')?controls.filter(input=>input.name.startsWith('load_')):controls},focused=[];
const details={tagName:'DETAILS',open:false};
function mount(source=state.config){
 controls.length=0;form.elements={};
 const markup=renderTestCard(bootstrap.checks.find(check=>check.id==='load'),source);
 const decode=value=>(value||'').replace(/&quot;/g,'"').replace(/&#39;/g,"'").replace(/&amp;/g,'&');
 const attr=(tag,key)=>decode(tag.match(new RegExp('(?:^|\\s)'+key+'="([^"]*)"'))?.[1]);
 function add(name,value,type='text',checked=false){
  const input={name,value:String(value??''),type,checked,dataset:{},attributes:{},style:{},parentElement:name.startsWith('load_pass_criteria_')?details:null,
   setAttribute(k,v){this.attributes[k]=v;},removeAttribute(k){delete this.attributes[k];},getAttribute(k){return this.attributes[k]||'';},
   matches:()=>false,closest:q=>q==='#new-run-form'?form:q==='[data-test-settings]'?{dataset:{testSettings:'load'}}:null,
   focus(){focused.push(name);}};
  controls.push(input);form.elements[name]=input;nodes['#field-'+name]=input;return input;
 }
 for(const match of markup.matchAll(/<input\b[^>]*>|<select\b[^>]*>[\s\S]*?<\/select>/g)){
  const tag=match[0],name=attr(tag,'name');if(!name)continue;
  const options=[...tag.matchAll(/<option\b([^>]*)>/g)],option=options.find(row=>/\bselected\b/.test(row[1]))||options[0];
  add(name,tag.startsWith('<select')?attr(option?.[1]||'','value'):attr(tag,'value'),attr(tag,'type'),/\bchecked\b/.test(tag));
 }
 for(const key of ['url','model','name'])add(key,source.targets[0][key]);
 for(const [key] of numericFields)add(key,source[key]);
 for(const [key,value] of Object.entries({metrics_url:'',baseline_id:'',mode:'normal',restart_target:'',stream:'true',traffic_mode:'default'}))add(key,value);
 for(const id of source.checks)if(!controls.some(input=>input.name==='check'&&input.value===id))add('check',id,'checkbox',true);
 nodes['#new-run-form']=form;
 for(const type of Object.keys(loadTitles)){nodes['#load-panel-'+type]={hidden:true};nodes['[data-load-collapse="'+type+'"]']={setAttribute(){}};}
 return markup;
}
FormData=class{
 constructor(){this.data=new Map();for(const input of controls){if(['checkbox','radio'].includes(input.type)&&!input.checked)continue;this.data.set(input.name,[...(this.data.get(input.name)||[]),input.type==='checkbox'?input.value||'on':input.value]);}}
 set(k,v){this.data.set(k,[v]);}get(k){return this.data.get(k)?.[0]??null;}getAll(k){return this.data.get(k)||[];}has(k){return this.data.has(k);}keys(){return this.data.keys();}
};
for(const id of ['form-error','start-run','request-plan','cli-fallback','selection-summary','load-guidance','run-bounds'])nodes['#'+id]={hidden:false,innerHTML:'',textContent:''};
renderRequestPreview=()=>{};renderRequestPlan=()=>{};scheduleRequestPlan=()=>{};
revealSetupStep=step=>state.setupStep=step;revealCatalogueCheck=id=>state.openTest=id;
syncTestControls=()=>{};syncSetupIdentity=()=>{};refreshDefaultProfileFields=()=>{};
updateDatasetReadiness=()=>{};updateCheckRow=()=>{};updateSharedSettingsSummaries=()=>{};updateCheckFieldHints=()=>{};
mount();
'''


def test_untouched_drawer_and_reset_do_not_create_overrides():
    browser_logic(FORM + r'''
const check=bootstrap.checks.find(item=>item.id==='load');
let read=readForm(false).config;
assert.equal(testSettingsLabel(check,read),'');
read.load_test.profile.short.input_tokens=1;state.config=read;
captureFormDraft=()=>{};renderNew=()=>mount();state.migrationNotes=['old'];state.dismissedMigrationNotes=['old'];
await listeners.click({target:{closest:q=>q==='[data-reset-test]'?{dataset:{resetTest:'load'}}:null}});
read=readForm(false).config;assert.equal(testSettingsLabel(check,read),'');assert.equal(state.migrationNotes.length,0);assert.equal(state.dismissedMigrationNotes.length,0);
assert.deepEqual(Object.keys(loadSettings(read).workloads.mixed.shares).sort(),Object.keys(bootstrap.load_test.defaults.workloads.mixed.shares).sort());
''')


@pytest.mark.parametrize('name,value,path', [
    ('load_patterns_concurrent_levels','bad','load_test.patterns.concurrent.levels'),
    ('load_profile_short_input_tokens','0','load_test.profile.short.input_tokens'),
    ('load_profile_long_output_tokens','999999','load_test.profile.long.output_tokens'),
    ('load_profile_long_output_tokens','0','load_test.profile.long.output_tokens'),
    ('load_workloads_mixed_shares_short_short','bad','load_test.workloads.mixed.shares.short_short'),
    ('load_workloads_stress_min_output_percent','0','load_test.workloads.stress.min_output_percent'),
    ('load_pass_criteria_min_valid_responses','0','load_test.pass_criteria.min_valid_responses'),
    ('load_pass_criteria_max_first_answer_ms','0','load_test.pass_criteria.max_first_answer_ms'),
    ('load_pass_criteria_max_completion_ms','0','load_test.pass_criteria.max_completion_ms'),
    ('load_pass_criteria_max_error_percent','101','load_test.pass_criteria.max_error_percent'),
    ('load_pass_criteria_min_correct_percent','101','load_test.pass_criteria.min_correct_percent'),
])
def test_start_focuses_local_error_before_any_api_request(name, value, path):
    import json
    browser_logic(FORM + f"form.elements[{json.dumps(name)}].value={json.dumps(value)};\n" + r'''
if(form.elements.load_workloads_mixed_shares_short_short.value==='bad'){form.elements.load_workloads_mixed_enabled.checked=true;form.elements.load_workloads_mixed_share_mode.value='custom';}
if(form.elements.load_workloads_stress_min_output_percent.value==='0')form.elements.load_workloads_stress_enabled.checked=true;
validateRunForm=()=>true;canStartRun=()=>true;
state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,plan:{rows:[],errors:[]}};
api=()=>assert.fail('local validation must precede the API');
await startRun({target:form,preventDefault(){}});
''' + f"assert.equal(focused.at(-1),{json.dumps(name)});\n" + r'''
assert.equal(state.setupStep,2);assert.equal(state.openTest,'load');assert.equal(nodes['#form-error'].hidden,false);
''' + f"const destination=settingDestination({json.dumps(path)});assert.equal(destination.name,focused.at(-1));\n" +
        ("assert(details.open);" if '.pass_criteria.' in path else ''))


def test_dormant_load_range_errors_do_not_block_form_submission():
    browser_logic(FORM + r'''
controls.find(input=>input.name==='check').value='access';
for(const [key,value] of Object.entries({load_patterns_concurrent_levels:'bad',load_profile_short_input_tokens:'0',load_workloads_mixed_shares_short_short:'wrong',load_workloads_stress_min_output_percent:'0',load_pass_criteria_min_valid_responses:'1'}))form.elements[key].value=value;
assert.equal(readForm(false).config.checks.join(','),'access');
''')


def test_concurrent_output_cap_can_exceed_suite_default():
    browser_logic(FORM + r'''
form.elements.load_profile_long_output_tokens.value='1024';
const read=readForm(false).config;
assert.equal(config.max_output_tokens,128);
assert.equal(read.max_output_tokens,128);
assert.equal(read.load_test.profile.long.output_tokens,1024);
''')


def test_actual_input_events_recalculate_ceil_coverage_without_broad_live_region():
    browser_logic(FORM + r'''
for(const id of ['load-share-note','load-output-threshold','load-interference-schedule','load-slowdown-help','load-ceiling-label','load-seed-field'])nodes['#'+id]={classList:{toggle(){}}};
const html=renderLoadEditor(state.config);assert.doesNotMatch(html,/<section[^>]*aria-live=/);assert.equal((html.match(/aria-live="polite"/g)||[]).length,2);
assert.equal((renderRunBlueprint(config).match(/aria-live="polite"/g)||[]).length,1);
form.elements.load_workloads_stress_enabled.checked=true;
const percent=form.elements.load_workloads_stress_min_output_percent,cap=form.elements.load_profile_long_output_tokens;
percent.value='80';cap.value='256';listeners.input({target:percent});
assert.match(nodes['#load-output-threshold'].textContent,/At least 205 generated tokens/);
cap.value='512';listeners.input({target:cap});assert.match(nodes['#load-output-threshold'].textContent,/At least 410 generated tokens/);
percent.value='50';listeners.input({target:percent});assert.match(nodes['#load-output-threshold'].textContent,/At least 256 generated tokens/);
form.elements.load_patterns_concurrent_levels.value='wrong';listeners.input({target:form.elements.load_patterns_concurrent_levels});
assert.match(nodes['#load-interference-schedule'].textContent,/Enter positive, increasing whole-number levels/);
form.elements.load_workloads_mixed_enabled.checked=true;form.elements.load_workloads_mixed_share_mode.value='custom';
form.elements.load_workloads_mixed_shares_short_short.value='wrong';listeners.input({target:form.elements.load_workloads_mixed_shares_short_short});
assert.match(nodes['#load-share-note'].textContent,/positive share/);
for(const node of Object.values(nodes))assert.doesNotMatch(node.textContent || '',/NaN/);
''')


def test_drawer_labels_enabled_panels_review_and_invalid_live_values():
    browser_logic(r'''
config.checks=['load'];const settings=config.load_test;
for(const type of Object.keys(loadTitles))settings.workloads[type].enabled=true;
settings.patterns.concurrent.levels=[4];settings.pass_criteria.max_first_answer_ms=123;settings.pass_criteria.max_completion_ms=456;
settings.pass_criteria.max_error_percent=2.5;settings.pass_criteria.min_correct_percent=98.25;settings.pass_criteria.min_valid_responses=1;
let html=renderLoadEditor(config);
for(const label of Object.values(loadCriteriaLabels))assert(html.includes(label),label);
for(const type of Object.keys(loadTitles))assert.match(html,new RegExp('id="load-panel-'+type+'" >'));
state.loadPanels.mixed=false;html=renderLoadEditor(config);assert.match(html,/id="load-panel-mixed" hidden/);
html=renderReviewPassCriteria(config);
for(const value of ['Load test','123','456','2.5','98.25','Minimum valid responses per result group: 1','Maximum allowed slowdown of short answers 1.5×','Minimum generated output 80%'])assert(html.includes(value),value);
settings.workloads.interference.enabled=false;settings.workloads.stress.enabled=false;html=renderReviewPassCriteria(config);assert.doesNotMatch(html,/Maximum allowed slowdown|Minimum generated output/);
settings.patterns.concurrent.levels=['wrong'];settings.workloads.mixed.share_mode='custom';settings.workloads.mixed.shares={short_short:'wrong'};
assert.doesNotMatch(renderLoadEditor(config)+renderLoadPlan(config)+JSON.stringify(loadDisplay(settings)),/NaN/);
assert.match(loadDisplay(settings).allocation,/Enter positive, increasing/);
assert.match(loadDisplay(settings).shares,/positive share/);
assert.match(effectiveCheckSummary(bootstrap.checks.find(check=>check.id==='load'),config),/Enter valid concurrency levels/);
''')


def test_applied_sources_replace_notes_but_same_source_validation_merges():
    browser_logic(r'''
state.config=structuredClone(config);state.setupStep=3;
const form={elements:{baseline_id:{value:''},mode:{value:'normal'},restart_target:{value:''}}};nodes['#new-run-form']=form;
for(const id of ['form-error','start-run','request-plan'])nodes['#'+id]={innerHTML:'',hidden:false};
captureFormDraft=()=>{};renderNew=()=>{};invalidateModelDiscovery=()=>{};toast=()=>{};renderRequestPreview=()=>{};setActive=()=>{};
readForm=()=>({config:structuredClone(state.config),mode:'normal'});validateRunForm=()=>true;
let sent;
api=async(path,options)=>{
 const source=JSON.parse(options.body);if(path==='/api/runs'){sent=source;return {id:'run'};}
 const normalized=structuredClone(source),notes=source.concurrent_workloads?['A migrated']:[];delete normalized.concurrent_workloads;
 return {config:normalized,migration_notes:notes,request_plan:{rows:[],errors:[]}};
};
await applyConfig(JSON.stringify({...config,concurrent_workloads:{samples_per_bucket:7}}));
assert.match(renderMigrationNotes(),/A migrated/);
state.dismissedMigrationNotes=['A migrated'];acceptMigrationNotes(['A migrated','A second note']);
assert.doesNotMatch(renderMigrationNotes(),/A migrated/);assert.match(renderMigrationNotes(),/A second note/);
state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,plan:{rows:[],errors:[]}};
await startRun({preventDefault(){},target:form});assert.deepEqual(sent.migration_notes,['A migrated','A second note']);
await applyConfig(JSON.stringify(config));assert.equal(renderMigrationNotes(),'');assert.equal(state.dismissedMigrationNotes.length,0);
state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,plan:{rows:[],errors:[]}};
await startRun({preventDefault(){},target:form});assert.deepEqual(sent.migration_notes,[]);
// New run starts a new source lifecycle, preserving the edited configuration.
state.migrationNotes=['old source'];state.dismissedMigrationNotes=['old source'];
enterRoute=()=>{};state.config.max_requests=33;await startNewRun();
assert.equal(state.config.max_requests,33);assert.equal(renderMigrationNotes(),'');assert.equal(state.migrationNotes.length,0);assert.equal(state.dismissedMigrationNotes.length,0);
''')


def test_server_interference_plan_wording_matches_one_point_per_level():
    from giraffe.planning import request_plan
    config=RunConfig(targets=[TARGET],checks=['load'],concurrency=8,load_test={
        'workloads':{'combinations':{'enabled':False},'interference':{'enabled':True}},
        'patterns':{'concurrent':{'levels':[2,4,8]},'constant':{'enabled':False}},'schedule':{'duration_seconds':10}})
    plan=request_plan(config)
    row=next(row for row in plan['rows'] if row['id']=='load_interference')
    assert '3 tests, 6 sending windows; 60 s sending' in row['summary']
    assert plan['load_test']['workloads']['interference']['test_points']==3
    assert plan['configured_load_seconds']==60


def test_old_dismissed_draft_retains_notes_as_start_metadata():
    browser_logic(r'''
const note='Legacy note accepted before the UI update';
sessionStorage.setItem('giraffe-draft-v1',JSON.stringify({bootstrap:state.bootstrap.config,config,migrationNotes:[],dismissedMigrationNotes:[note]}));
restoreDraft();assert.equal(renderMigrationNotes(),'');assert.deepEqual(state.migrationNotes,[note]);
''')
