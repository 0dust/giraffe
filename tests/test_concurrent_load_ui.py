"""Concurrent load's browser contract, exercised through the real UI in node VM."""

import pytest
from tests.test_ux_catalogue import browser_logic


pytestmark = pytest.mark.usefixtures("local_tokenizer")


def test_drawer_structure_and_labels():
    browser_logic(r'''
const html=renderTestCard(bootstrap.checks.find(c=>c.id==='load'),config);let previous=-1;
for(const title of ['Request timing &amp; delivery','Data profile','Workloads','Traffic patterns','Pass criteria']){
 const index=html.indexOf((title==='Pass criteria'?'<summary>':'<h3>')+title);assert(index>previous,title);previous=index;
}
assert(html.indexOf('name="load_request_timeout_seconds"')<html.indexOf('<h3>Data profile'));
for(const label of ['Input tokens · target','Output tokens · cap','Choose one or more','Bursts use this same mix. Shares describe request counts, not tokens or time.',...Object.values(loadTitles),...Object.values(loadCriteriaLabels)])assert(html.includes(label),label);
for(const type of Object.keys(loadTitles)){assert(html.includes('name="load_workloads_'+type+'_enabled"'));assert(html.includes('data-load-collapse="'+type+'"'));assert(html.includes('aria-controls="load-panel-'+type+'"'));}
assert.doesNotMatch(html,/<span class="eyebrow">This check only<\/span>/);
assert.match(html,/Load test only\./);
assert.equal((html.match(/name="load_workloads_combinations_selected_/g)||[]).length,9);
assert.equal((html.match(/name="load_workloads_mixed_selected_/g)||[]).length,9);
assert.equal((html.match(/name="load_workloads_stress_cases_/g)||[]).length,3);
assert.equal((html.match(/placeholder="Measure only"/g)||[]).length,4);
assert.doesNotMatch(html,/Load types|Load schedule|p95|Context length|Pairs per|pending|in.flight|data-profile-settings/);
assert.equal((html.match(/aria-live="polite"/g)||[]).length,2);assert.doesNotMatch(html,/<section[^>]*aria-live/);
assert.equal((renderRunBlueprint(config).match(/aria-live="polite"/g)||[]).length,1);
assert.match(effectiveCheckSummary(bootstrap.checks.find(c=>c.id==='load'),config),/1 workload · 1, 4 concurrent/);
assert.equal(bootstrap.checks.filter(c=>['load','concurrency','capacity','arrivals'].includes(c.id)).length,1);
''')


def test_shape_selection_collapse_and_live_text():
    from tests.test_concurrent_load_ui_review import FORM
    browser_logic(FORM + r'''
configChanged=()=>{};updateBounds=()=>{};
for(const kind of ['combinations','mixed']){
 for(const shape of loadShapes)form.elements['load_workloads_'+kind+'_selected_'+shape].checked=false;
 await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'load-select-grid'}}:q==='[data-load-grid]'?{dataset:{loadGrid:kind}}:null}});
 assert(loadShapes.every(shape=>form.elements['load_workloads_'+kind+'_selected_'+shape].checked));
 selectLoadShapes(kind);assert(loadShapes.every(shape=>!form.elements['load_workloads_'+kind+'_selected_'+shape].checked));
}
for(const type of Object.keys(loadTitles)){
 const panel={hidden:true},button={attributes:{},setAttribute(k,v){this.attributes[k]=v;}};nodes['#load-panel-'+type]=panel;nodes['[data-load-collapse="'+type+'"]']=button;
 setLoadPanel(type,true);assert.equal(panel.hidden,false);assert.equal(button.attributes['aria-expanded'],'true');
 setLoadPanel(type,false);assert.equal(panel.hidden,true);assert.equal(button.attributes['aria-expanded'],'false');
 const input=form.elements['load_workloads_'+type+'_enabled'];input.checked=true;
 await listeners.change({target:{name:input.name,checked:true,dataset:{loadEnable:type},matches:q=>q==='[data-load-enable]',closest:()=>null}});assert.equal(panel.hidden,false);assert(input.checked);
 setLoadPanel(type,false);assert(input.checked);
}
const s=loadSettings(config);s.workloads.mixed.selected=['short_short','long_short','short_long'];assert.equal(loadDisplay(s).shares,'33.3% expected per selected combination; actual counts vary.');
s.workloads.mixed.share_mode='custom';s.workloads.mixed.shares={short_short:20,long_short:30,short_long:40};assert.equal(loadDisplay(s).shares,'90% total · must equal 100%.');
s.profile.long.output_tokens=512;assert.match(loadDisplay(s).coverage,/At least 410 generated tokens/);
assert.match(loadDisplay(s).slowdown,/1.5× means up to 50% longer.*at most 3 seconds/);
s.patterns.concurrent.levels=[1,4,8];s.schedule.duration_seconds=10;assert.match(loadDisplay(s).allocation,/At 4 concurrent requests: 3 short streams, with room for one added long request/);assert.match(loadDisplay(s).allocation,/Level 1 is not applicable/);
const rows=loadShapes.map(shape=>({dataset:{loadShareRow:shape}}));groups['[data-load-share-row]']=rows;nodes['#load-shares']={};nodes['#load-share-note']={};syncLoadDisplay({...config,load_test:s});assert.equal(rows.filter(row=>!row.hidden).length,3);assert.equal(nodes['#load-shares'].hidden,false);
''')


def test_every_structured_error_has_inline_and_focus_destination():
    from tests.test_concurrent_load_ui_review import FORM
    browser_logic(FORM + r'''
state.jsonDraft=state.jsonBase='synced';localSettingErrors=()=>[];const markup=mount();
const paths=['concurrency','max_requests','max_duration_seconds','load_test.workloads','load_test.patterns.concurrent.levels.0','load_test.patterns.rates.0','load_test.workloads.combinations.selected.0','load_test.workloads.mixed.selected','load_test.workloads.mixed.shares','load_test.workloads.stress.cases','load_test.workloads.interference.trigger'];
for(const input of controls)if(input.name.startsWith('load_')&&input.name!=='load_rendered')paths.push(settingPath(input.name));
for(const path of paths){
 const dest=settingDestination(path);let input=form.elements[dest.name];
 if(!input){input={style:{},dataset:{},setAttribute(){},removeAttribute(){},getAttribute(){return '';},focus(){focused.push(dest.name);}};form.elements[dest.name]=input;nodes['#field-'+dest.name]=input;}
 nodes['#field-'+dest.name+'-error']={hidden:true};state.openTest=null;
 state.requestPreview={status:'error',revision:state.configRevision,route:state.routeVersion,errors:[{fields:[path],msg:'Server rejected '+path,actions:[{field:path,label:'Fix field'}]}]};
 syncInlineErrors();assert.equal(nodes['#field-'+dest.name+'-error'].hidden,false,path);
 assert.match(renderSettingIssues(),/data-action="edit-setting"/);assert(renderSettingIssues().includes('data-setting-path="'+path+'"'));
 await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'edit-setting'}}:q==='[data-setting-path]'?{dataset:{settingPath:path}}:null}});
 assert.equal(focused.at(-1),dest.name,path);assert.equal(state.setupStep,2);if(path.startsWith('load_test'))assert.equal(state.openTest,'load');
 const type=path.split('.')[2];if(Object.hasOwn(loadTitles,type))assert.equal(nodes['#load-panel-'+type].hidden,false);
}
assert.equal(settingDestination('load_test.patterns.concurrent.levels.0').name,'load_patterns_concurrent_levels');
assert.equal(settingDestination('load_test.workloads.combinations.selected.0').name,'load_workloads_combinations_selected_short_short');
state.configRevision++;syncInlineErrors();assert.equal(currentSettingErrors().length,0);
''')


def test_plan_breakdown_and_duration_rows_use_server_numbers():
    import json
    from giraffe.models import RunConfig
    from giraffe.planning import request_plan
    config=RunConfig(targets=[{'name':'local','url':'http://unused/v1','model':'test'}],checks=['load'])
    plan=request_plan(config)
    browser_logic('const plan='+json.dumps(plan)+r''';
config.checks=['load'];const html=renderRunBlueprint(config,plan);
assert.equal((html.match(/data-plan-row="load"/g)||[]).length,1);
assert.match(html,/aria-label="Load test details"/);assert.doesNotMatch(html,/Load test plan/);
assert.match(html,/Scheduled load tests/);assert.match(html,/12<\/dd>/);assert.match(html,/3m 0s/);assert.match(html,/63m 0s/);
assert.match(html,/Scheduled requests per endpoint/);assert.match(html,/135 scheduled requests per endpoint \+ completion-driven requests/);assert.doesNotMatch(html,/Unknown \+ 135/);
assert.match(html,/Execution order/);
for(const row of plan.rows){assert(html.includes('data-plan-phase="'+row.id+'"'));assert(html.includes(escape(row.summary||'')));}
for(const phase of plan.load_test.execution_order)assert(html.includes(escape(phase)));
assert.equal(plan.has_complete_time_estimate,false);
assert.doesNotMatch(html,/Estimated duration:|Confidence:|test traffic only/);
assert.doesNotMatch(renderLoadPlan(config),/12<\/dd>|3m 0s/); // No independent planner fallback.
''')


def test_migration_notes_survive_normalization_dismiss_and_start():
    browser_logic(r'''
state.jsonDraft=state.jsonBase='synced';state.config=structuredClone(config);config.checks=['access','concurrency'];
state.setupStep=3;state.routeVersion=2;
const form={elements:{baseline_id:{value:''},mode:{value:'normal'},restart_target:{value:''}}};nodes['#new-run-form']=form;
for(const id of ['form-error','start-run','request-plan'])nodes['#'+id]={innerHTML:'',hidden:false};
readForm=()=>({config:structuredClone(config),mode:'normal'});validateRunForm=()=>true;
let resultNotes=['Old samples_per_bucket=7 was dropped.'],sent,paths=[];
api=async(path,options)=>{paths.push(path);if(path==='/api/runs'){sent=JSON.parse(options.body);return {id:'new-run'};}const normalized=JSON.parse(options.body);delete normalized.concurrent_workloads;return {config:normalized,migration_notes:resultNotes,request_plan:{rows:[],errors:[]}};};
setActive=()=>{};
await refreshRequestPreview(undefined,{draft:true});
assert.match(renderLoadEditor(config),/Old samples_per_bucket=7/);
assert.match(nodes['#request-plan'].innerHTML,/Old samples_per_bucket=7/);
resultNotes=[];await refreshRequestPreview();await validatedSnapshot();
assert.equal(state.migrationNotes.length,1);assert(paths.includes('/api/config/draft'));assert(paths.includes('/api/config/preview'));assert(paths.includes('/api/config/validate'));
await startRun({preventDefault(){},target:form});assert.deepEqual(sent.migration_notes,['Old samples_per_bucket=7 was dropped.']);
assert.equal(sent.config.migration_notes,undefined);
// Dismissal hides notes but preserves the accepted metadata across saved drafts.
saveDraft();state.migrationNotes=[];restoreDraft();assert.equal(state.migrationNotes.length,1);
await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'dismiss-migration-notes'}}:null}});
assert.equal(state.migrationNotes.length,1);assert.equal(renderMigrationNotes(),'');
restoreDraft();assert.equal(state.migrationNotes.length,1);assert.equal(renderMigrationNotes(),'');
acceptMigrationNotes(['Old samples_per_bucket=7 was dropped.']);assert.equal(state.migrationNotes.length,1);assert.equal(renderMigrationNotes(),'');
state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,plan:{rows:[],errors:[]}};
await startRun({preventDefault(){},target:form});assert.deepEqual(sent.migration_notes,['Old samples_per_bucket=7 was dropped.']);
// Rerunning legacy config recomputes notes rather than carrying saved report metadata forever.
state.detail={report:{manifest:{config:{...config,concurrent_workloads:{levels:[1,4]}}}},baseline_id:null};
resultNotes=['Legacy rerun migrated'];await rerun();assert.deepEqual(state.migrationNotes,['Legacy rerun migrated']);assert.equal(state.config.concurrent_workloads,undefined);
''')


async def test_live_finished_conditions_carry_authoritative_point_measurements():
    from tests.test_load_test_phase_a import config, Client
    from giraffe.runner import _Run
    from giraffe.load_test import execute
    c=config()
    c.load_test.schedule.duration_seconds=.01
    events=[]
    run=_Run(c,lambda event:events.append(event),None)
    obs=await execute(run,c.targets[0],Client((.001,)))
    finished=[event for event in events if event['event']=='condition_finished' and event['condition_summary'].get('load_point_result')]
    assert len(finished)==1
    assert finished[0]['condition_summary']['load_point_result']=={key:value for key,value in obs['points'][0].items() if key!='offers'}
    assert finished[0]['condition_summary']['load_point_result']['groups']


# Fake inference clients in this module use the matching local tokenizer.
