"""Catalogue behavior, honest summaries and lossless specialist settings."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from giraffe.capabilities import capabilities
from giraffe.fixtures import builtin_fixtures
from giraffe.models import RunConfig


STATIC = Path(__file__).parents[1] / "src/giraffe/static"


def browser_logic(body, config=None):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to exercise catalogue behavior")
    config = config or RunConfig(targets=[{
        "name": "local", "url": "http://localhost/v1", "model": "test",
    }], checks=["access", "correctness"])
    script = r"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const {loadApp}=await import(process.env.GIRAFFE_TEST_APP_VM);
const nodes={},groups={},listeners={},storage=new Map();
const context={assert,structuredClone,FormData,AbortController,TextEncoder,URL,nodes,groups,listeners,console,
  sessionStorage:{getItem:key=>storage.get(key)||null,setItem:(key,value)=>storage.set(key,value),removeItem:key=>storage.delete(key)},
  document:{querySelector:q=>nodes[q],querySelectorAll:q=>groups[q] || [],addEventListener:(event,fn)=>listeners[event]=fn},
  window:{addEventListener(){}},location:{hash:'#new'},setTimeout(){},clearTimeout(){}};
context.bootstrap=BOOTSTRAP;context.config=CONFIG;
await (await loadApp(context)).run('\nstate.bootstrap=bootstrap;state.bootstrap.config=config;state.config=config;\n(async()=>{'+BODY+'\n})()');
"""
    substitutions = {
        "MODULE_PATH": json.dumps((STATIC / "form-config.mjs").as_uri()),
        "APP_PATH": json.dumps(str(STATIC / "app.js")),
        "BOOTSTRAP": json.dumps(capabilities()),
        "CONFIG": json.dumps(config.model_dump(mode="json")),
        "BODY": json.dumps(body),
    }
    # Replace template tokens once; injected constants can contain CONFIG/BODY.
    script = re.sub(r"\b(?:MODULE_PATH|APP_PATH|BOOTSTRAP|CONFIG|BODY)\b",
                    lambda match: substitutions[match[0]], script)
    result = subprocess.run([node, "--input-type=module", "-"], input=script,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout) if result.stdout.strip() else None


def test_all_checks_have_local_settings_and_one_question_source():
    browser_logic(r"""
const original=JSON.stringify(config),markup=renderCheckSelection(config);
assert.equal((markup.match(/data-test-card="/g)||[]).length,bootstrap.checks.length);
assert.equal((markup.match(/data-test-card="/g)||[]).length,22);
for(const check of bootstrap.checks){
  assert.equal((markup.match(new RegExp('data-test-card="'+check.id+'"','g'))||[]).length,1);
  const row=renderTestCard(check,config);
  if(['serving','correctness'].includes(check.id))assert.doesNotMatch(row,/<dt>Sends<\/dt>|<dt>Shows<\/dt>/);
  else {assert.match(row,/<dt>Sends<\/dt>/);assert.match(row,/<dt>Shows<\/dt>/);}
}
for(const group of checkGroups)assert(markup.includes('data-action="catalogue-category" data-category="'+group.id+'"'));
assert.equal((markup.match(/id="setup-dataset"/g)||[]).length,1);
assert.match(renderTestCard(bootstrap.checks.find(x=>x.id==='correctness'),config),/id="setup-dataset"/);
const capacity={...config,checks:['load']};
assert.match(renderTestCard(bootstrap.checks.find(x=>x.id==='load'),capacity),/id="setup-dataset"/);
assert.doesNotMatch(renderCheckSelection({...config,checks:['access']}),/id="setup-dataset"/);
for(const name of ['load_patterns_rates','load_schedule_duration_seconds','load_patterns_concurrent_levels','load_profile_short_input_tokens','profile_sessions_concurrency']){
  assert.equal((markup.match(new RegExp('name="'+name+'"','g'))||[]).length,1,name);
}
assert.doesNotMatch(markup,/name="setup_goal"|name="setup_load"/);
assert.match(markup,/Correct answers \(%\)/);assert.match(markup,/<h4>Requests<\/h4>/);assert.match(markup,/<h4>Pass criteria<\/h4>/);
assert.equal(JSON.stringify(config),original);
""")


def test_session_description_matches_initial_mode_and_updates_on_switch():
    browser_logic(r"""
const correct=renderSessionEditor({...config,sessions:{profile:'correctness'}});
const performance=renderSessionEditor({...config,sessions:{profile:'performance'}});
assert(correct.includes('data-session-description>Giraffe assigns a unique name'));
assert.equal((correct.match(/Giraffe assigns a unique name/g)||[]).length,1);
assert(performance.includes('data-session-description>Measure conversation performance'));
const editor=renderProfileEditor({id:'sessions'},config);
assert.equal((editor.match(/name="profile_sessions_modes"/g)||[]).length,1);
assert.match(editor,/data-session-description>[^<]+<\/p>\s*<div data-session-legacy[^>]*><div[^>]*>[\s\S]*?Conversation history/);
assert(editor.indexOf('name="profile_sessions_modes"')<editor.indexOf('name="profile_sessions_concurrency"'));
for(const label of ['Prewritten replies','Replies from this run','Test both'])assert(editor.includes('>'+label+'</option>'));
assert.doesNotMatch(editor,/Uses the saved fixed\/live exact-repeat/);
assert(editor.indexOf('Conversation tasks')<editor.indexOf('Traffic and timing'));
assert(editor.indexOf('Add custom task')<editor.indexOf('Traffic and timing'));
assert(editor.indexOf('Traffic and timing')<editor.indexOf('name="session_pause_mode"'));
assert(editor.indexOf('Recall prompts')<editor.indexOf('Traffic and timing'));
assert(editor.includes('Recall prompts (one line per turn)'));
assert.doesNotMatch(editor,/<summary>Recall prompts<\/summary>/);
assert.doesNotMatch(editor,/Giraffe adds a name-recall instruction|expected replies are generated automatically/);
assert(correct.includes('<legend>Pause between turns</legend>'));
assert(correct.includes('type="radio" name="session_pause_mode" value="fixed" checked'));
assert(correct.includes('type="radio" name="session_pause_mode" value="dynamic"'));
assert.doesNotMatch(editor,/Sample pauses|name="sessions_delay"|<select name="session_pause_mode"/);
assert(performance.includes('<summary>Vary message lengths and turns</summary>'));
assert.doesNotMatch(editor,/name="profile_sessions_saved_answers"|Conversation questions|Prepared answers/);
const selector={value:'correctness'},description={textContent:''};
const controls={'[data-session-description]':description,'[data-session-mix]':{},'[data-session-legacy]':{},'[data-session-fixed]':{},'[data-session-correctness-traffic]':{},'[data-session-performance-traffic]':{}};
nodes['#new-run-form']={elements:{sessions_profile:selector},querySelector:key=>controls[key]};
state.bootstrap.checks=[];syncPackControls=()=>{};
for(const mode of ['correctness','performance','correctness']){
  selector.value=mode;syncTestControls();
  assert.equal(description.textContent,sessionProfileDescription(mode));
  assert.equal(controls['[data-session-mix]'].hidden,mode!=='performance');
  if(mode==='correctness')assert.match(description.textContent,/every reply repeats it exactly/);
  else assert.match(description.textContent,/without scoring answer quality/);
  assert.equal(controls['[data-session-legacy]'].hidden,mode==='performance');
  assert.equal(controls['[data-session-correctness-traffic]'].hidden,mode==='performance');
  assert.equal(controls['[data-session-performance-traffic]'].hidden,mode!=='performance');
}
const historySelector={value:'live'},historyHint={textContent:''};
nodes['#new-run-form'].elements.profile_sessions_modes=historySelector;
controls['#field-profile_sessions_modes-hint']=historyHint;
const historyDescriptions={
  fixed:'Use prewritten earlier replies to test each answer against a controlled conversation.',
  live:'Keep the model’s actual replies in the conversation to test it like a normal chat.',
  'fixed,live':'Test each conversation twice: once with prewritten replies and once with the model’s actual replies.',
};
for(const [mode,expected] of Object.entries(historyDescriptions)){
  const initial=renderSessionEditor({...config,sessions:{profile:'correctness',modes:mode.split(',')}});
  assert(initial.includes(escape(expected)));
  historySelector.value=mode;syncTestControls();assert.equal(historyHint.textContent,expected);
}
const legacy={...config,sessions:{...clone(bootstrap.profile_defaults.sessions),saved_answers:['Old reply','Old reply']}};
const edits=new FormData();edits.set('profile_edits_sessions','["turns","delay_seconds"]');
edits.set('profile_sessions_turns','Remember the assigned name.\nRepeat the assigned name.');edits.set('profile_sessions_delay_seconds','2');
const edited=configureProfiles(legacy,edits,bootstrap.profile_defaults);
assert.equal(edited.sessions.turns.length,2);assert.equal(edited.sessions.delay_seconds,2);
assert.equal(JSON.stringify(edited.sessions.saved_answers),JSON.stringify(legacy.sessions.saved_answers));
""")


def test_pause_radio_change_shows_only_selected_fields_without_erasing_values():
    browser_logic(r"""
const controls={'[data-session-mix]':{},'[data-session-legacy]':{},'[data-session-fixed-pause]':{},'[data-session-dynamic-pause]':{},'[data-session-seed]':{}};
const mode={value:'fixed'},lengths={value:''},pauses={value:'0, 1, 5'};
const form={elements:{sessions_profile:{value:'correctness'},session_pause_mode:mode,session_sample_input_tokens:lengths,session_sample_think_time_seconds:pauses},querySelector:key=>controls[key]};
nodes['#new-run-form']=form;state.bootstrap.checks=[];syncPackControls=()=>{};updateBounds=()=>{};
const input={name:'session_pause_mode',dataset:{},matches:()=>false,closest:()=>null};
for(const profile of ['correctness','performance']){
  form.elements.sessions_profile.value=profile;
  for(const value of ['dynamic','fixed','dynamic']){
    mode.value=value;listeners.change({target:input});
    assert.equal(controls['[data-session-fixed-pause]'].hidden,value==='dynamic');
    assert.equal(controls['[data-session-dynamic-pause]'].hidden,value!=='dynamic');
    assert.equal(controls['[data-session-seed]'].hidden,value!=='dynamic');
    assert.equal(pauses.value,'0, 1, 5');
  }
}
mode.value='fixed';lengths.value='128, 512';syncTestControls();
assert.equal(controls['[data-session-seed]'].hidden,false);
form.elements.sessions_profile.value='correctness';syncTestControls();
assert.equal(controls['[data-session-seed]'].hidden,true);
""")


def test_history_select_change_event_refreshes_hint_and_records_profile_edit():
    browser_logic(r"""
const hint={textContent:'stale'},marker={value:'[]'},profile={dataset:{profileSettings:'sessions'}};
const controls={'#field-profile_sessions_modes-hint':hint,'[data-session-mix]':{},'[data-session-legacy]':{}};
const form={elements:{sessions_profile:{value:'correctness'},profile_edits_sessions:marker},querySelector:key=>controls[key]};
const selector={name:'profile_sessions_modes',id:'field-profile_sessions_modes',tagName:'SELECT',dataset:{},value:'fixed',
  matches:()=>false,closest:key=>({'[data-profile-settings]':profile,'[data-test-editor]':{},'#new-run-form':form})[key]||null};
form.elements.profile_sessions_modes=selector;nodes['#new-run-form']=form;
state.bootstrap.checks=[];syncPackControls=()=>{};configChanged=()=>{};scheduleRequestPlan=()=>{};updateBounds=()=>{};
for(const mode of ['fixed','live','fixed,live','fixed']){
  selector.value=mode;listeners.change({target:selector});
  assert.equal(hint.textContent,sessionHistoryDescription(mode));
  assert.equal(marker.value,'["modes"]');
}
""")


def test_session_task_edits_keep_settings_visible_and_reveal_the_edited_task():
    browser_logic(r"""
state.config.sessions={...clone(bootstrap.session_workloads.defaults),profile:'performance',
  workloads:clone(bootstrap.session_workloads.presets)};
const advanced={open:true},taskNodes={};
let renders=0,focused=null,scrolled=null;
nodes['#setup-advanced']=advanced;
nodes['[data-action="add-session-workload"]']={closest:()=>advanced,focus:()=>{focused='add';},scrollIntoView:()=>{scrolled='add';}};
function taskForm(){
  const elements={};
  state.config.sessions.workloads.forEach((item,index)=>{
    const details={open:false};
    const input={value:item.name,closest:()=>details,
      focus:()=>{focused=item.name;},scrollIntoView:()=>{scrolled=item.name;}};
    elements['session_name_'+index]=input;elements['session_enabled_'+index]={checked:true};
    nodes['#field-session_name_'+index]=input;taskNodes[item.name]=details;
  });
  nodes['#new-run-form']={elements};
}
taskForm();captureFormDraft=()=>{};configChanged=()=>{};
renderNew=()=>{renders++;advanced.open=false;taskForm();};syncTestControls=()=>{};
const original=JSON.stringify(state.config.sessions.workloads);
editSessionWorkload('add-session-workload');
assert.equal(renders,1);assert.equal(advanced.open,true);
assert.equal(taskNodes['custom-1'].open,true);assert.equal(focused,'custom-1');assert.equal(scrolled,'custom-1');
assert.equal(JSON.stringify(state.config.sessions.workloads.slice(0,-1)),original);
editSessionWorkload('add-session-workload');assert.equal(taskNodes['custom-2'].open,true);
const index=state.config.sessions.workloads.findIndex(item=>item.name==='custom-1');
const starter=['Explain a topic relevant to your users in detail.','Build on your previous answer with a detailed example.'];
assert.equal(JSON.stringify(state.config.sessions.workloads[index].turns),JSON.stringify(starter));
editSessionWorkload('add-session-turn',index);
const expected=[...starter,'Build on your previous answer and explain the next step in detail.'];
assert.equal(JSON.stringify(state.config.sessions.workloads[index].turns),JSON.stringify(expected));
assert.equal(JSON.stringify(state.config.sessions.workloads.at(-1).turns),JSON.stringify(starter));
assert.equal(advanced.open,true);assert.equal(taskNodes['custom-1'].open,true);
editSessionWorkload('remove-session-turn',index);
assert.equal(state.config.sessions.workloads[index].turns.length,2);
assert.equal(advanced.open,true);assert.equal(taskNodes['custom-1'].open,true);
assert.equal((renderSessionEditor(state.config).match(/>Delete task<\/button>/g)||[]).length,2);
const remaining=JSON.stringify(state.config.sessions.workloads.filter(item=>item.name!=='custom-1'));
nodes['#new-run-form'].elements['session_enabled_'+index].checked=false;
editSessionWorkload('remove-session-workload',index);
assert.equal(JSON.stringify(state.config.sessions.workloads),remaining);
assert.equal(advanced.open,true);assert.equal(focused,'add');assert.equal(scrolled,'add');
assert(!renderSessionEditor(state.config).includes('Custom-1 ·'));
state.config.sessions.workloads=state.config.sessions.workloads.filter(item=>item.name==='custom-2');taskForm();
editSessionWorkload('remove-session-workload',0);
assert.equal(state.config.sessions.workloads.length,0);
const empty=renderSessionEditor(state.config);
assert(!empty.includes('Custom-2 ·'));assert.doesNotMatch(empty,/name="session_enabled_\d+" checked/);
assert.doesNotMatch(empty,/>Delete task<\/button>/);
editSessionWorkload('add-session-workload');
assert.equal(state.config.sessions.workloads[0].name,'custom-1');
""")


def test_saved_questions_summary_does_not_claim_inactive_sample_settings():
    browser_logic(r"""
const check=bootstrap.checks.find(x=>x.id==='correctness');
config.request_source='request_pack';config.request_pack={cases:Array.from({length:12},()=>({}))};
config.test_options.correctness={samples:4,concurrency:2,limits:{min_correctness:.95}};
const summary=effectiveCheckSummary(check,config);
assert.match(summary,/12 saved questions · Individual pass, then repeated pass/);assert.match(summary,/95% correct required/);
assert.doesNotMatch(summary,/sample requests|at a time/);
config.request_pack.cases.length=1;assert.match(effectiveCheckSummary(check,config),/1 saved question · Individual pass, then repeated pass/);
""")


def test_check_rows_keep_details_in_accessible_info_and_update_live_settings():
    browser_logic(r"""
for(const check of bootstrap.checks){
  const row=renderTestCard(check,config),helpId='field-check_'+check.id+'-help';
  assert(row.includes('<p class="test-description">'+escape(checkGuide[check.id].purpose)+'</p>'));
  assert.doesNotMatch(row,/test-effective-summary|traffic-profile-summary|check-explanation-disclosure/);
  assert.match(row,new RegExp('</label><button type="button" class="field-info"[^>]*popovertarget="'+helpId+'"'));
  assert(row.includes('aria-label="About '+escape(catalogTitle(check.id))+'"'));
  assert(row.includes('id="'+helpId+'" class="field-help" popover="auto"'));
  if(['serving','correctness'].includes(check.id)){
    assert(row.includes('id="'+helpId+'-text">'+escape(checkGuide[check.id].help)+'</p>'));
    assert.doesNotMatch(renderCheckInfo(check,config),/<dt>|data-effective-settings/);
  }else{
    assert.match(row,/<dt>Sends<\/dt>/);assert.match(row,/<dt>Shows<\/dt>/);
    assert.match(row,/<dt>Settings<\/dt><dd data-effective-settings>/);
    assert.equal((row.match(/data-effective-settings/g)||[]).length,1);
  }
}
const check=bootstrap.checks.find(item=>item.id==='correctness');
const status={},effective={};const card={querySelector:selector=>({'[data-setting-state]':status,'[data-effective-settings]':effective})[selector]};
updateCheckRow(check,config,card);assert.match(effective.textContent,/At least 6 requests/);
config.test_options.correctness={samples:9,limits:{min_correctness:.95}};
updateCheckRow(check,config,card);assert.match(effective.textContent,/At least 9 requests/);assert.match(effective.textContent,/95% correct required/);
assert.equal(status.textContent,'Overrides');
config.checks=[];updateCheckRow(check,config,card);
assert.equal(status.textContent,'Saved overrides');assert.match(effective.textContent,/At least 9 requests/);
assert.equal(effective.hidden,undefined); // Info stays available for checks not selected.
assert.equal(catalogTitle('access'),'Endpoint response');
assert.equal(catalogTitle('prefix'),'Prompt cache evidence');
""")


def test_catalogue_filters_keep_selection_and_settings():
    browser_logic(r"""
const original=JSON.stringify(config),cards=[];
nodes['#new-run-form']={elements:{metrics_url:{}}};nodes['#catalogue-empty']={};nodes['#check-search']={value:''};
syncPackControls=()=>{};
for(const check of bootstrap.checks){
  const controls={'input[name="check"]':{checked:config.checks.includes(check.id)},'[data-configure-test]':{setAttribute(){}},
    '.draft-notice':{},'[data-effective-settings]':{},'[data-test-editor]':{querySelectorAll:()=>[]}};
  const card={id:check.id,hidden:false,classList:{toggle(){}},querySelector:q=>controls[q],
    dataset:{category:checkGroups.find(x=>x.checks.includes(check.id)).id,search:(checkGuide[check.id].name+' '+checkGuide[check.id].purpose).toLowerCase()}};
  nodes['[data-test-card="'+check.id+'"]']=card;cards.push(card);
}
syncTestControls();assert.equal(cards.filter(x=>!x.hidden).length,bootstrap.checks.length);
assert.equal(cards.filter(x=>!x.hidden).length,22);
state.catalogueFilter='all';syncTestControls();assert.equal(cards.filter(x=>!x.hidden).length,bootstrap.checks.length);
state.catalogueCategory='server';syncTestControls();assert.equal(cards.filter(x=>!x.hidden).map(x=>x.id).sort().join(','),'cancellation,gateway_access,gateway_attribution,gateway_policy,gpu,prefix');
state.catalogueCategory='all';state.catalogueFilter='selected';syncTestControls();assert.equal(cards.filter(x=>!x.hidden).length,2);
// Browse filters must not hide selected checks when returning to the run.
state.catalogueCategory='server';state.catalogueSearch='gpu';syncTestControls();assert.equal(cards.filter(x=>!x.hidden).length,2);
state.catalogueCategory='all';
state.catalogueFilter='all';state.catalogueSearch='concurrent conversations';syncTestControls();assert.equal(cards.filter(x=>!x.hidden)[0].id,'sessions');
revealCatalogueCheck('prefix');assert.equal(state.openTest,'prefix');assert.equal(cards.filter(x=>!x.hidden).length,bootstrap.checks.length);
assert.equal(cards.filter(x=>!x.hidden).length,22);
assert.equal(JSON.stringify(config),original);
""")


def test_dataset_validation_focuses_compact_actions_and_evaluator_opens_explicitly():
    browser_logic(r"""
nodes['#check-search']={value:'gpu'};nodes['[data-action="manage-questions"]']={focus(){this.focused=true;}};
nodes['[data-action="configure-evaluator"]']={focus(){this.focused=true;}};
nodes['[name="judge_0_model"]']={focus(){this.focused=true;}};
nodes['#run-setup-content']={};nodes['#setup-workspace']={};
syncTestControls=()=>{};revealSetupStep=step=>state.setupStep=step;
readForm=()=>({config:state.config});state.config.request_source='request_pack';state.config.request_pack={cases:[]};
state.catalogueCategory='server';state.catalogueFilter='selected';state.catalogueSearch='gpu';
assert.throws(()=>validateSetupChecks(),/Add a question/);
assert.equal(state.openTest,'correctness');assert.equal(state.setupStep,2);assert.equal(state.catalogueCategory,'all');
assert(nodes['[data-action="manage-questions"]'].focused);
state.config.checks=['load'];state.config.judging={judges:[{}]};state.openTest=null;state.setupStep=3;
focusSetting('judging');assert.equal(state.openTest,'load');assert.equal(state.setupStep,2);
assert.equal(state.setupWorkspace,null);assert(nodes['[data-action="configure-evaluator"]'].focused);
const before=JSON.stringify(state.config.judging);configureEvaluator();
assert.equal(state.setupWorkspace.view,'evaluator');assert(nodes['[name="judge_0_model"]'].focused);
assert.equal(nodes['#run-setup-content'].hidden,true);assert.equal(nodes['#run-setup-content'].inert,true);
assert.equal(JSON.stringify(state.config.judging),before);finishEvaluator();
state.config.judging=null;configureEvaluator();assert.equal(state.config.judging,null);
assert.equal(state.setupWorkspace.evaluatorDraft.judges.length,1);
""")


def test_browse_warnings_follow_selection_and_open_draft_without_losing_values():
    browser_logic(r"""
config.limits.min_samples=5;config.max_output_tokens=32;
config.load_test=structuredClone(bootstrap.load_test.defaults);config.load_test.patterns.concurrent.levels=[1];
config.consistency={...bootstrap.profile_defaults.consistency,repetitions:4,levels:[1,2],shapes:['short','long']};
config.test_options.generation={max_output_tokens:64};
state.catalogueFilter='all';state.openTest=null;
const warnings={},selections={};
groups['[data-check-override-warning]']=[];groups['[data-check-coverage]']=[];
nodes['#new-run-form']={elements:{metrics_url:{}}};syncPackControls=()=>{};
for(const check of bootstrap.checks){
  const override={dataset:{checkOverrideWarning:check.id},textContent:checkOverrideWarning(check,config,true)};
  const coverage={dataset:{checkCoverage:check.id},textContent:checkCoverageWarning(check,config)};
  const selection={checked:config.checks.includes(check.id)};
  groups['[data-check-override-warning]'].push(override);groups['[data-check-coverage]'].push(coverage);
  warnings[check.id]={override,coverage};selections[check.id]=selection;
  const controls={'input[name="check"]':selection,'[data-configure-test]':{setAttribute(){}},'.draft-notice':{},
    '[data-test-editor]':{querySelectorAll:()=>[]},'[data-check-override-warning]':override,'[data-check-coverage]':coverage};
  nodes['[data-test-card="'+check.id+'"]']={dataset:{category:'all',search:''},classList:{toggle(){}},querySelector:selector=>controls[selector]};
}
const original=JSON.stringify(config);
for(const id of ['consistency']){
  const check=bootstrap.checks.find(item=>item.id===id),markup=renderTestCard(check,config);
  assert.match(markup,new RegExp('data-check-coverage="'+id+'" hidden'));
  assert(warnings[id].coverage.textContent.length>0);
}
syncTestControls();updateCheckFieldHints(config);
for(const id of ['load','consistency'])assert.equal(warnings[id].coverage.hidden,true);
assert.equal(warnings.generation.override.hidden,true);
// An unselected draft gets feedback only while the user is editing it.
state.openTest='consistency';syncTestControls();updateCheckFieldHints(config);
assert.equal(warnings.consistency.coverage.hidden,false);
state.openTest='generation';syncTestControls();updateCheckFieldHints(config);
assert.equal(warnings.consistency.coverage.hidden,true);assert.equal(warnings.generation.override.hidden,true); // Suite output is a default, not a ceiling.
assert.equal(checkOverrideWarning(bootstrap.checks.find(x=>x.id==='generation'),config,true),'');
state.openTest=null;syncTestControls();updateCheckFieldHints(config);
assert.equal(warnings.generation.override.hidden,true);
assert.equal(JSON.stringify(config),original);
// Selected checks keep warnings visible with their editor closed.
config.checks.push('load');selections.load.checked=true;syncTestControls();updateCheckFieldHints(config);
assert.equal(warnings.load.coverage.hidden,true); // Duration windows have no planned sample target.
config.checks=config.checks.filter(id=>id!=='load');selections.load.checked=false;
state.openTest='load';syncTestControls();assert.equal(warnings.load.coverage.hidden,true); // Duration windows have no planned sample target.
state.openTest=null;syncTestControls();updateCheckFieldHints(config);
assert.equal(warnings.load.coverage.hidden,true);
assert.equal(config.test_options.generation.max_output_tokens,64);
""")


def test_specialist_edits_preserve_profiles_and_use_backend_bounded_defaults():
    config = RunConfig(targets=[{"name": "local", "url": "http://localhost/v1", "model": "test"}],
                       checks=["access", "sessions", "consistency"], concurrency=1,
                       max_output_tokens=16)
    payload = browser_logic(r"""
const values=new Map();const original=JSON.stringify(config);
assert.equal(JSON.stringify(configureProfiles(config,values,bootstrap.profile_defaults)),original);
const saved={...config,prefix:{...bootstrap.profile_defaults.prefix,repeats:9,extra_future_setting:{keep:true}}};
values.set('profile_edits_prefix','["repeats"]');values.set('profile_prefix_repeats','10');
const patched=configureProfiles(saved,values,bootstrap.profile_defaults);
assert.equal(patched.prefix.repeats,10);assert.equal(patched.prefix.extra_future_setting.keep,true);
assert.equal(saved.prefix.repeats,9);
values.clear();values.set('profile_edits_sessions','["sessions"]');values.set('profile_sessions_sessions','3');
values.set('profile_edits_consistency','["repetitions"]');values.set('profile_consistency_repetitions','3');
const bounded=configureProfiles(config,values,bootstrap.profile_defaults);
assert.equal(effectiveProfileDefaults(bounded,bootstrap.profile_defaults,'sessions').concurrency,1);assert.equal(effectiveProfileDefaults(bounded,bootstrap.profile_defaults,'sessions').max_tokens,16);
assert.equal(effectiveProfileDefaults(bounded,bootstrap.profile_defaults,'consistency').levels.join(','),'1');assert.equal(bounded.sessions.sessions,3);
assert.equal(JSON.stringify(config),original);console.log(JSON.stringify(bounded));
""", config)
    valid = RunConfig.model_validate(payload)
    assert valid.sessions.concurrency == 1
    assert valid.sessions.max_tokens == 16
    assert valid.consistency.levels == [1]


def test_untouched_profile_fields_follow_global_limits_without_overwriting_edits():
    browser_logic(r"""
const elements={profile_edits_sessions:{value:'["sessions"]'},profile_sessions_sessions:{value:'7'},
  profile_sessions_concurrency:{value:'2'},profile_sessions_max_tokens:{value:'32'},profile_sessions_modes:{value:'fixed,live'},
  profile_edits_consistency:{value:'[]'},profile_consistency_levels:{value:'1, 2'},profile_consistency_shapes:{value:'short,long'}};
nodes['#new-run-form']={elements};
refreshDefaultProfileFields({...config,concurrency:1,max_output_tokens:16});
assert.equal(elements.profile_sessions_sessions.value,'7');
assert.equal(elements.profile_sessions_concurrency.value,1);assert.equal(elements.profile_sessions_max_tokens.value,16);
assert.equal(elements.profile_consistency_levels.value,'1');
assert.equal(elements.profile_sessions_modes.value,'fixed,live');assert.equal(elements.profile_consistency_shapes.value,'short,long');
state.config.sessions={...bootstrap.profile_defaults.sessions,concurrency:3};
elements.profile_sessions_concurrency.value='3';refreshDefaultProfileFields({...config,concurrency:1});
assert.equal(elements.profile_sessions_concurrency.value,'3');
""")


def test_percentage_inputs_and_inheritance_keep_backend_ratios():
    browser_logic(r"""
const check=bootstrap.checks.find(x=>x.id==='correctness'),values=new Map();
values.getAll=key=>key==='check'?['correctness','serving']:[];values.set('traffic_mode','default');values.set('test_mode_correctness','custom');values.set('test_mode_serving','custom');
for(const name of check.option_fields)values.set('test_correctness_'+name,String(optionDefault(config,check,name)));
for(const name of check.limit_fields)values.set('test_correctness_limit_'+name,config.limits[name]==null?'':String(config.limits[name]));
values.set('test_correctness_limit_min_correctness','95');values.set('test_serving_limit_max_error_rate','5');
const saved=configureTests(config,values,bootstrap.checks,{percentageInputs:true});
assert.equal(saved.test_options.correctness.limits.min_correctness,.95);
assert.equal(saved.test_options.serving.limits.max_error_rate,.05);
const elements={samples:{value:'3'}};
for(const [name] of numericFields)elements[name]={value:String(config[name])};
for(const name of check.option_fields)elements['test_correctness_'+name]={value:'old',dataset:{inherited:'true'}};
for(const name of check.limit_fields){
  elements['limit_'+name]={value:name==='min_correctness'?'98':name==='max_error_rate'?'2':config.limits[name]??''};
  elements['test_correctness_limit_'+name]={value:'old',dataset:{inherited:'true'}};
}
nodes['#new-run-form']={elements};refreshInheritedFields('correctness',true);
assert.equal(elements.test_correctness_limit_min_correctness.value,98);
assert.equal(elements.test_correctness_samples.value,3);
elements.test_correctness_limit_min_correctness.dataset.inherited='false';elements.test_correctness_limit_min_correctness.value=95;
refreshInheritedFields('correctness',true);assert.equal(elements.test_correctness_limit_min_correctness.value,95);
refreshInheritedFields('correctness');assert.equal(elements.test_correctness_limit_min_correctness.value,98);
""")


@pytest.mark.parametrize("materialized", [False, True])
def test_invalid_unselected_saved_profile_reveals_field_on_done_and_review(materialized):
    browser_logic(r"""
const fieldset={disabled:true},details={tagName:'DETAILS',open:false,parentElement:null};
const profile={dataset:{profileSettings:'prefix'}};
const input={name:'profile_prefix_prefix_chars',value:'',disabled:true,parentElement:details,
  closest(selector){return selector==='[data-profile-settings]'?profile:selector==='fieldset'?fieldset:null;},
  checkValidity(){assert.equal(this.disabled,false);assert.equal(fieldset.disabled,false);return this.value!=='';},
  focus(){this.focused=true;},reportValidity(){this.reported=true;}};
const form={elements:{profile_edits_prefix:{value:MATERIALIZED?'[]':'["prefix_chars"]'}},querySelectorAll:()=>[input]};
nodes['#new-run-form']=form;nodes['#form-error']={};nodes['#check-search']={value:'hidden row'};
state.config.checks=['access'];state.config.prefix=MATERIALIZED?{...bootstrap.profile_defaults.prefix,prefix_chars:null}:null;
state.openTest='prefix';state.catalogueFilter='selected';state.catalogueCategory='answers';state.catalogueSearch='hidden row';
syncTestControls=()=>{fieldset.disabled=false;input.disabled=false;};updateBounds=()=>{};
revealSetupStep=step=>state.setupStep=step;
toggleTestEditor('prefix',true);
assert.equal(state.openTest,'prefix');assert.equal(state.setupStep,2);assert.equal(state.catalogueFilter,'all');
assert.equal(state.catalogueCategory,'all');assert.equal(state.catalogueSearch,'');assert(details.open&&input.focused&&input.reported);
assert.match(nodes['#form-error'].textContent,/Fix this saved setting/);
state.setupStep=3;state.openTest=null;assert.equal(validateRunForm(form),false);assert.equal(state.setupStep,2);
assert.equal(input.value,''); // Recovery must not silently replace the saved draft.
input.value='1024';assert.equal(validateProfileDrafts(form),true);
""".replace("MATERIALIZED", json.dumps(materialized)))


def test_catalogue_example_is_an_actual_scored_builtin_request():
    config = RunConfig(targets=[{"name": "local", "url": "http://localhost/v1", "model": "test"}],
                       context_limit=128)
    example = builtin_fixtures(config)["correctness"][0]
    assert capabilities()["builtin_question_example"] == {
        "question": example.messages[0]["content"], "expected": example.expected,
    }


def test_run_limits_are_collapsed_and_keep_controls_without_repeating_workload():
    browser_logic(r"""
config.max_requests=160;config.max_duration_seconds=300;config.concurrency=4;
const before=JSON.stringify(config),markup=renderSharedRunSettings(config);
assert.match(markup,/<details class="shared-settings-editor" id="shared-settings">/);
assert.match(markup,/<summary class="shared-settings-summary"><h2 id="shared-settings-title">Run limits<\/h2>/);
assert.match(markup,/160 requests · 5m 0s · 4 at once/);
assert.match(markup,/<span class="shared-settings-edit" aria-hidden="true"><span class="when-closed">Edit limits<\/span><span class="when-open">Close limits<\/span><\/span>/);
assert.equal(sharedLimitsSummary({...config,max_requests:null,max_duration_seconds:null,concurrency:null}),'Requests not set · Duration not set · Simultaneous not set');
assert.equal(sharedLimitsSummary({...config,max_duration_seconds:null}),'160 requests · Duration not set · 4 at once');
assert.equal(sharedLimitsSummary({...config,max_requests:50000,max_duration_seconds:7200,concurrency:128}),'50,000 requests · 2h 0m · 128 at once');
assert.doesNotMatch(markup,/Up to|No suite limits set/);
assert(markup.lastIndexOf('</details>')<markup.indexOf('id="checks-plan-summary"'));
assert.match(markup,/class="run-ceilings-values" id="run-ceilings-summary"/);
assert.match(markup,/class="checks-plan-summary sr-only" id="checks-plan-summary"/);
assert.doesNotMatch(markup,/aria-live=/);
const expected=['max_requests','max_duration_seconds','concurrency','max_requests_enabled','max_duration_seconds_enabled','concurrency_enabled','max_duration_unit'];
for(const name of expected)assert.equal((markup.match(new RegExp('name="'+name+'"','g'))||[]).length,1,name);
let depth=0,maximumDepth=0;
for(const tag of markup.matchAll(/<(\/?)details\b[^>]*>/g)){depth+=tag[1]?-1:1;maximumDepth=Math.max(maximumDepth,depth);}
assert.equal(depth,0);assert.equal(maximumDepth,1); // One run-limits disclosure; check panels retain their own criteria.
assert.doesNotMatch(markup,/Set the limits once|run-limit-note/);
assert.doesNotMatch(markup,/Request default|Resource protection/);
for(const name of ['request_timeout_seconds','max_memory_mb'])assert.equal((markup.match(new RegExp('name="'+name+'"','g'))||[]).length,1,name);
assert.match(markup,/Giraffe stops sending new requests and cancels all requests still in progress/);
for(const name of ['max_requests','max_duration_seconds','concurrency'])assert.match(markup,new RegExp('id="field-'+name+'-hint"></span>')); // Empty enabled-state hint receives Not set when unchecked.
assert.match(markup,/AI evaluator calls have separate limits/); // Available through the field help.
assert.equal(JSON.stringify(config),before);
for(const id of ['run-ceilings-summary','request-defaults-summary','acceptance-summary'])nodes['#'+id]={};
config.max_requests=80;config.max_duration_seconds=12.5;config.concurrency=2;updateSharedSettingsSummaries(config);
assert.equal(nodes['#run-ceilings-summary'].textContent,'80 requests · 12.5s · 2 at once');
state.catalogueFilter='selected';const catalogue=renderCheckSelection(config);
assert(!catalogue.includes('id="shared-settings"')); // Run limits is a preceding sibling in renderNew.
assert.match(markup,/name="request_timeout_seconds"/);
assert.doesNotMatch(markup,/name="samples"|name="max_output_tokens"|name="context_limit"|name="stream"|name="limit_/);
assert.match(catalogue,/<div id="catalogue-browse-tools" hidden>/);
assert(catalogue.indexOf('id="catalogue-browse-tools"')<catalogue.indexOf('data-action="quick-checks"'));
assert.doesNotMatch(catalogue,/catalogue-view-hint/);
""")


def test_displayed_concurrency_defaults_are_not_saved_as_user_overrides():
    browser_logic(r"""
assert.equal(Object.hasOwn(config,'default_concurrency'),false);
assert.equal(effectiveParallelism(config),4);
const check=bootstrap.checks.find(item=>item.id==='correctness');
assert.equal(optionValue(config,check,'concurrency'),4);
const values=new FormData();values.append('check','correctness');
values.set('test_mode_correctness','custom');values.set('test_correctness_concurrency','4');
const saved=configureTests(config,values,bootstrap.checks);
assert.equal(Object.hasOwn(saved,'default_concurrency'),false);
assert.equal(Object.hasOwn(saved.test_options.correctness || {},'concurrency'),false);
const explicit={...config,default_concurrency:4};
assert.equal(configureTests(explicit,values,bootstrap.checks).default_concurrency,4);
""", RunConfig(targets=[{'name': 'local', 'url': 'http://local', 'model': 'm'}], checks=['correctness']))


@pytest.mark.realtime(reason="Executes the setup catalogue and launch review in a Node subprocess.")
def test_knee_card_and_launch_show_effective_cap_and_inherit_questions_without_grading():
    browser_logic(r"""
const check=bootstrap.checks.find(check=>check.id==='knee');
assert(checkGroups.find(group=>group.id==='speed').checks.includes('knee'));
const draft={...config,checks:['knee'],request_source:'request_pack',
  request_pack:{cases:[{fixture_id:'example',scorer:'judge'}]}};
const card=renderTestCard(check,draft);
assert.match(card,/Automatically find where more concurrent requests stop improving throughput\./);
assert.match(card,/data-load-card-summary>Default maximum: 64 concurrent requests/);
assert.equal((card.match(/type="number"/g)||[]).length,3);
assert.doesNotMatch(card,/name="(model|url|knee_.+_tokens)"|stages/i);
assert.match(card,/Answers are not graded/);
for(const request_pack of [draft.request_pack,null]){
  const markup=renderCheckSelection({...draft,request_pack});
  assert.equal((markup.match(/id="setup-dataset"/g)||[]).length,1);
  assert.match(markup,/name="request_source" value="builtin"/);
}
for(const seconds of [.01,90.75,3601.234]){
  const timed={...draft,max_duration_seconds:seconds};
  assert(sharedLimitsSummary(timed).includes(seconds+' s'));
  assert(renderPlanBounds(timed).includes(seconds+' s'));
}

assert.doesNotMatch(renderReviewScope({config:draft}),/Configure the AI evaluator/);
assert.match(renderReviewScope({config:{...draft,checks:['knee','load']}}),/Configure the AI evaluator/);
assert.match(renderPlanBounds(draft),/Default maximum: 64 concurrent requests/);
const plan={request_count_label:'Unknown',rows:[{id:'knee',requests_per_target:null}]};
assert.match(setupPlanCount(plan),/measured throughput/);
draft.overlap_models=true;draft.targets=[...draft.targets,...draft.targets];draft.concurrency=15;
assert.match(renderCheckPlan(draft,plan),/Custom maximum: 15 concurrent requests · 7 per endpoint/);
""")
