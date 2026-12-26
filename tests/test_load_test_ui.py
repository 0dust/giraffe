"""Final #45 drawer, planner parity and #50 browser interaction contracts."""
import json
import re
from pathlib import Path

import httpx
import pytest

from giraffe.conditions import planned_conditions
from giraffe.models import RunConfig
from giraffe.planning import request_plan
from giraffe.web import create_app
from tests.test_concurrent_load_ui_review import FORM
from tests.test_ux_catalogue import browser_logic
from tests.test_ux_results import run_render_checks

STATIC=Path(__file__).parents[1]/'src/giraffe/static'

# Each tuple is a real form edit, its exact field destination, and the mock copy.
ISSUES=[
    ("form.elements.load_profile_short_input_tokens.value='0'",'load_test.profile.short.input_tokens','Token sizes must be positive whole numbers.'),
    ("form.elements.load_profile_medium_output_tokens.value='1'",'load_test.profile.medium.output_tokens','Use increasing Short, Medium and Long token sizes.'),
    ("for(const shape of loadShapes)form.elements['load_workloads_combinations_selected_'+shape].checked=false",'load_test.workloads.combinations.selected','Select at least one size combination.'),
    ("form.elements.load_workloads_mixed_enabled.checked=true;for(const shape of loadShapes)form.elements['load_workloads_mixed_selected_'+shape].checked=shape==='short_short'",'load_test.workloads.mixed.selected','Select at least two request types for mixed traffic.'),
    ("form.elements.load_workloads_mixed_enabled.checked=true;form.elements.load_workloads_mixed_share_mode.value='custom';form.elements.load_workloads_mixed_shares_short_short.value='10'",'load_test.workloads.mixed.share_mode','Give each selected mix type a positive share, totaling 100%.'),
    ("form.elements.load_workloads_stress_enabled.checked=true;for(const shape of ['long_short','short_long','long_long'])form.elements['load_workloads_stress_cases_'+shape].checked=false",'load_test.workloads.stress.cases','Select at least one token-stress case.'),
    ("for(const type of Object.keys(loadTitles))form.elements['load_workloads_'+type+'_enabled'].checked=false",'load_test.workloads.combinations.enabled','Select at least one workload.'),
    ("for(const type of ['concurrent','constant','poisson','bursts'])form.elements['load_patterns_'+type+'_enabled'].checked=false",'load_test.patterns.poisson.enabled','Select a traffic pattern for the selected workloads.'),
    ("form.elements.load_patterns_concurrent_levels.value='2, 1'",'load_test.patterns.concurrent.levels','Enter positive, increasing whole-number levels separated by commas.'),
    ("form.elements.load_patterns_rates.value='0'",'load_test.patterns.rates','Enter positive, increasing rates separated by commas.'),
    ("form.elements.load_schedule_duration_seconds.value='0'",'load_test.schedule.duration_seconds','Enter a whole number of at least 1 and no more than 3600 for Send new requests for (seconds).'),
    ("form.elements.load_patterns_poisson_enabled.checked=true;form.elements.load_patterns_poisson_seed.value='-1'",'load_test.patterns.poisson.seed','Enter a whole number of at least 0 and no more than 9007199254740991 for Random seed.'),
    ("form.elements.load_patterns_bursts_enabled.checked=true;form.elements.load_patterns_bursts_size.value='0'",'load_test.patterns.bursts.size','Enter a whole number of at least 1 and no more than 1024 for Requests per burst.'),
    ("form.elements.load_patterns_bursts_enabled.checked=true;form.elements.load_patterns_bursts_first_seconds.value='-1'",'load_test.patterns.bursts.first_seconds','Enter a number of at least 0 for First burst after (seconds).'),
    ("form.elements.load_patterns_bursts_enabled.checked=true;form.elements.load_patterns_bursts_gap_seconds.value='0'",'load_test.patterns.bursts.gap_seconds','Enter a number greater than 0 for Time between burst starts (seconds).'),
    ("form.elements.load_patterns_bursts_enabled.checked=true;form.elements.load_patterns_bursts_first_seconds.value='15'",'load_test.patterns.bursts.first_seconds','The first burst must start before the sending window ends.'),
    ("form.elements.concurrency.value='4';form.elements.load_patterns_concurrent_levels.value='8'",'concurrency','Concurrency levels exceed the run ceiling. Update Run limits or lower the levels.'),
    ("form.elements.load_patterns_bursts_enabled.checked=true;form.elements.concurrency.value='4';form.elements.load_patterns_bursts_size.value='8'",'concurrency','One burst exceeds the concurrency ceiling and cannot be dispatched in full.'),
    ("form.elements.load_workloads_interference_enabled.checked=true;form.elements.load_patterns_concurrent_levels.value='1'",'load_test.patterns.concurrent.levels','The long-input / short-answer test needs a concurrency level of at least 2.'),
    ("form.elements.load_workloads_interference_enabled.checked=true;form.elements.load_workloads_interference_max_slowdown.value='1'",'load_test.workloads.interference.max_slowdown','Enter a slowdown greater than 1×; 1.5× means up to 50% longer.'),
    ("form.elements.load_workloads_stress_enabled.checked=true;form.elements.load_workloads_stress_min_output_percent.value='0'",'load_test.workloads.stress.min_output_percent','Enter a number of at least 1 and no more than 100 for Minimum generated output (% of long-output cap).'),
    ("form.elements.load_workloads_stress_enabled.checked=true;form.elements.load_workloads_stress_min_output_percent.value='101'",'load_test.workloads.stress.min_output_percent','Output coverage cannot exceed 100% of the cap.'),
    ("form.elements.load_request_timeout_seconds.value='0'",'load_test.request_timeout_seconds','Enter a number greater than 0 for Request timeout (seconds).'),
    ("form.elements.load_pass_criteria_min_valid_responses.value='0'",'load_test.pass_criteria.min_valid_responses','Enter a whole number of at least 1 for Minimum valid responses per result group.'),
    ("form.elements.load_pass_criteria_max_error_percent.value='-1'",'load_test.pass_criteria.max_error_percent','Enter a number of at least 0 and no more than 100 for Errors allowed (%).'),
    ("form.elements.load_pass_criteria_min_correct_percent.value='101'",'load_test.pass_criteria.min_correct_percent','Percentages must be from 0 to 100.'),
    *[(f"form.elements.load_pass_criteria_{key}.value='0'",'load_test.pass_criteria.'+key,'Enter a number greater than 0 for '+label+'.') for key,label in [
        ('max_first_answer_ms','Maximum time to first answer per response (ms)'),('max_completion_ms','Maximum completion time per response (ms)'),('max_stream_pause_ms','Maximum pause between streamed chunks (ms)'),('min_generation_tokens_per_second','Minimum generation speed per response (tokens/sec)')]],
    ("form.elements.concurrency.value='0'",'concurrency','Enter a whole number greater than 0 for Simultaneous limit.'),
    ("form.elements.max_requests.value='0'",'max_requests','Enter a whole number greater than 0 for Maximum requests.'),
    ("form.elements.max_duration_seconds.value='0'",'max_duration_seconds','Enter a number greater than 0 for Maximum duration.'),
]


@pytest.mark.parametrize('edit,path,message',ISSUES,ids=[row[1]+':'+str(i) for i,row in enumerate(ISSUES)])
def test_every_local_issue_is_inline_in_plan_and_focusable_before_api(edit,path,message):
    browser_logic(FORM+'\n'+edit+';\nconst path='+json.dumps(path)+',message='+json.dumps(message)+r''';
const errors=currentSettingErrors(),error=errors.find(issue=>issue.fields.includes(path)&&issue.msg===message);assert(error,JSON.stringify(errors));
const dest=settingDestination(path);nodes['#field-'+dest.name+'-error']={};syncInlineErrors();
assert(nodes['#field-'+dest.name+'-error'].textContent.includes(message));assert.equal(nodes['#field-'+dest.name+'-error'].hidden,false);
const plan=renderRunBlueprint(readForm(true).config);assert(plan.includes(escape(message)));assert(plan.includes('data-setting-path="'+path+'"'));
await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'edit-setting'}}:q==='[data-setting-path]'?{dataset:{settingPath:path}}:null}});
assert.equal(focused.at(-1),dest.name);assert.equal(state.setupStep,2);if(path.startsWith('load_test.'))assert.equal(state.openTest,'load');
api=()=>assert.fail('invalid local field reached API');await assert.rejects(refreshRequestPreview(undefined,{draft:true}));
''')


@pytest.mark.parametrize('constant,poisson,expected,tests,label',[
    (False,False,160,1,'160'),(False,True,760,1,'≈ 760'),(True,True,1520,2,'≈ 1,520')])
async def test_worked_plan_examples_use_preview_numbers(tmp_path,constant,poisson,expected,tests,label):
    config=RunConfig(targets=[{'name':'local','url':'http://unused.test/v1','model':'test'}],checks=['load'],concurrency=128,max_requests=20000,max_duration_seconds=1800,
        load_test={'workloads':{'combinations':{'selected':['short_short']}},'patterns':{'concurrent':{'enabled':False},'constant':{'enabled':constant},'poisson':{'enabled':poisson},'bursts':{'enabled':True,'first_seconds':10,'gap_seconds':10,'size':32},'rates':[10]},'schedule':{'duration_seconds':60}})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(tmp_path)),base_url='http://127.0.0.1:8787') as client:
        body=(await client.post('/api/config/preview',json=config.model_dump(mode='json'))).json()
    plan=body['request_plan']
    assert plan['load_test']==request_plan(config)['load_test']
    assert plan['load_test']['expected_scheduled_requests']==expected
    assert plan['load_test']['scheduled_tests']==tests
    browser_logic('const plan='+json.dumps(plan)+',label='+json.dumps(label)+r''';
const html=renderLoadPlan(config,plan);assert(html.includes(label.replace(/^≈ /,'About ')));assert(html.includes(loadElapsed(plan.load_test.configured_load_seconds)));assert(html.includes(loadElapsed(plan.load_test.time_with_allowances_seconds)));
for(const text of plan.load_test.execution_summary)assert(html.includes(escape(text)));
state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,plan,config};nodes['#load-burst-preview']={};syncLoadDisplay(config);
const text=nodes['#load-burst-preview'].textContent;assert.match(text,/5 bursts per test: at 10, 20, 30, 40, 50 seconds. 160/);
if(config.load_test.patterns.poisson.enabled)assert.match(text,/160 additional requests per arrival-pattern test/);else assert.match(text,/160 scheduled requests in this burst-only test/);
''',config)


def test_cached_backend_plan_validates_limit_changes_without_recounting():
    config=RunConfig(targets=[{'name':'local','url':'http://unused.test/v1','model':'test'}],checks=['load'])
    browser_logic('const backend='+json.dumps(request_plan(config))+r''';
state.requestPreview={plan:backend,config:structuredClone(config)};
const draft=structuredClone(config);draft.max_requests=1;draft.max_duration_seconds=1;
const issues=runLimitIssues(draft);assert(issues.some(issue=>issue.msg.includes('initial concurrent groups')));assert(issues.some(issue=>issue.msg.includes('Expected scheduled requests')));assert(!issues.some(issue=>issue.fields.includes('max_duration_seconds')));
backend.load_test.expected_scheduled_requests=0;backend.load_test.minimum_initial_requests_per_target=0;
assert.equal(runLimitIssues(draft).length,0); // Request-budget counts are server owned; timing waits for the current preview.
''',config)


def test_run_limits_click_targets_and_scrollable_plan_css():
    css=(STATIC/'styles.css').read_text()
    selectors=[match.group(1).strip() for match in re.finditer(r'([^{}]+)\{[^{}]*\}',css) if '.test-selection::after' in match.group(1)]
    assert selectors and all('.test-card > .test-card-heading ' in selector for selector in selectors)
    assert re.search(r'\.test-card-heading\s*\{[^}]*position:\s*relative',css)
    desktop=re.search(r'\.run-blueprint\s*\{([^}]+)',css)[1]
    for rule in ['max-height: calc(100dvh - 76px - var(--run-dock-clearance, 112px) - env(safe-area-inset-bottom, 0px))','overflow-y: auto','overscroll-behavior: contain']:
        assert rule in desktop
    assert re.search(r'@media\s*\(max-width:\s*\d+px\)[\s\S]*?\.run-blueprint\s*\{[^}]*position:\s*static;[^}]*max-height:\s*none;[^}]*overflow-y:\s*visible',css)
    browser_logic(r'''
const html=renderSharedRunSettings(config);assert.equal((html.match(/class="run-limit-selection"/g)||[]).length,3);assert.doesNotMatch(html,/class="test-selection"/);
const toggles=[...html.matchAll(/<label class="run-limit-selection"><input type="checkbox" name="([^"]+)" data-limit-toggle="([^"]+)" aria-controls="([^"]+)"/g)];
assert.deepEqual(toggles.map(match=>match[2]).sort(),['concurrency','max_duration_seconds','max_requests']);
for(const [,name,field,controls] of toggles){assert.equal(name,field+'_enabled');assert.equal(controls,'field-'+field);assert(html.includes('id="'+controls+'"'));}
assert.match(html,/<input\b(?=[^>]*type="number")(?=[^>]*name="max_memory_mb")[^>]*>/);
assert.doesNotMatch(html,/name="max_memory_mb_enabled"/);
for(const label of html.matchAll(/<label\b[^>]*>[\s\S]*?<\/label>/g))assert.doesNotMatch(label[0],/class="field-info"/);
for(const field of ['max_duration_seconds','max_requests','concurrency','max_memory_mb','request_timeout_seconds'])assert(html.includes('popovertarget="field-'+field+'-help"'));
assert.match(renderNew.toString(),/class="run-blueprint" tabindex="0" aria-label="Run plan"/);
''')


def test_new_load_results_keep_keyed_nodes_and_disclosures_during_updates():
    config = RunConfig(
        targets=[dict(name=name, url='http://unused.test/v1', model='test') for name in ('alpha', 'beta')],
        checks=['context', 'load'],
        load_test={
            'workloads': {
                'combinations': {'selected': ['short_short']},
                'mixed': {'enabled': True},
                'interference': {'enabled': True, 'mode': 'short_during_long'},
            },
            'patterns': {'concurrent': {'levels': [2, 4]}, 'constant': {'enabled': False}},
        },
    )
    detail = dict(state='running', config=config.model_dump(mode='json'),
                  live_conditions=planned_conditions(config))
    run_render_checks('const liveDetail=' + json.dumps(detail) + r''';
const parent=$('#main');
state.detail=liveDetail;
const render=()=>patchHTML(parent,renderLiveLoadResults(liveDetail));
const target=name=>$('[data-live-key="load:'+name+'"]');
const workload=(name,type)=>$('[data-load-workload="'+type+'"]',target(name));
const status=section=>$('.load-workload-head .status',section)?.getAttribute('data-state');
const resultNode=(section,id)=>$('[data-load-point="'+id+'"]',section);
const update=(...checks)=>{mergeRunEvents(liveDetail,{checks});render();};
render();
const section=workload('alpha','mixed'),beta=workload('beta','mixed');
assert.deepEqual($$('[data-load-workload]',target('alpha')).map(node=>node.getAttribute('data-load-workload')),
  ['combinations','mixed','interference']);
assert.equal($('h3',workload('alpha','interference')).textContent,'Short request during an active long answer');
assert.match($('.load-workload-head .status',section).textContent,/Waiting$/);
assert.equal(status(beta),'waiting');assert.equal($$('[data-load-point]').length,0);

const row=(target,id)=>liveDetail.live_conditions.find(item=>item.target===target&&item.condition.id===id);
const mixId=level=>'load_primary_mixed_mixed_concurrent_c'+level;
const point={id:mixId(2),type:'mixed',workload:'mixed',pattern:'concurrent',level:2,
  status:'pass',reason:'Recorded condition reason',groups:[
    {id:'shape1',shape:'short_short',status:'pass',dispatched:2,scheduled:3,local_drops:1,valid:2,required:1,
      lengths:{input_target:128,output_cap:64}}]};
const finish=(target,id,point)=>({...row(target,id),status:'finished',lifecycle_status:'finished',load_point_result:point});
update({...row('alpha',point.id),status:'running',lifecycle_status:'running'});
assert.equal(status(section),'running');assert.equal(resultNode(section,point.id),null);
update(finish('alpha',point.id,point));
const article=resultNode(section,point.id),group=$('[data-live-key="group:shape1"]',article),details=$('details',article);
details.open=true;
assert.equal(status(section),'running');assert.equal(status(beta),'waiting');
assert.equal($('h4',article).textContent,'Maintain concurrent requests · 2 concurrent requests');

point.groups[0].dispatched=3;
const second={...point,id:mixId(4),level:4,groups:[]};
update(finish('alpha',point.id,point),finish('alpha',second.id,second));
assert.equal(status(section),'running'); // Completed traffic alone does not establish the workload verdict.
const summary={id:'mixed',title:'Mixed traffic',status:'pass',reason:'Both conditions passed.',key_results:[
  {label:'Highest accepted concurrency (tested)',items:[{name:'',value_text:'4'}]}]};
update({...finish('alpha',second.id,second),load_workload_summary:summary},
  finish('beta',point.id,point),{...finish('beta',second.id,second),load_workload_summary:summary});
assert.equal(status(section),'pass');assert.equal($('.load-workload-head > p',section).textContent,summary.reason);
assert.match($('.load-workload-head',section).textContent,/Highest accepted concurrency \(tested\): 4/);
const buttons=[section,beta].map(node=>$('.load-workload-head button.field-info',node));
const ids=buttons.map(button=>button.getAttribute('popovertarget'));assert.notEqual(...ids);
assert(ids.every(id=>document.getElementById(id)));
assert.equal(workload('alpha','mixed'),section);assert.equal(resultNode(section,point.id),article);
assert.equal($('[data-live-key="group:shape1"]',article),group);assert.equal($('details',article),details);assert(details.open);
assert.equal(article.animationCalls.length,0);

const comparison={id:'load_primary_interference_c2',type:'interference',pattern:'interference',
  level:2,interference_mode:'short_during_long',status:'inconclusive',groups:[]};
update(...['baseline','probe'].map(phase=>finish('alpha',comparison.id+'.'+phase,comparison)));
assert.equal($$('[data-load-point]',workload('alpha','interference')).length,1);
assert.equal(status(workload('alpha','interference')),'running');
liveDetail.state='interrupted';render();
assert.equal(status(section),'pass');
assert.equal(status(workload('alpha','interference')),undefined);
assert.equal(workload('alpha','combinations'),null); // No measured article or completed summary.
''',dom=True)


def test_dormant_settings_keep_valid_edits_and_omit_invalid_drafts():
    browser_logic(FORM+r'''
form.elements.load_workloads_interference_max_slowdown.value='2';
form.elements.load_patterns_poisson_seed.value='57';
let read=readForm(false).config;assert.equal(read.load_test.workloads.interference.max_slowdown,2);assert.equal(read.load_test.patterns.poisson.seed,57);
form.elements.load_workloads_interference_max_slowdown.value='0';form.elements.load_patterns_poisson_seed.value='-1';
read=readForm(false).config;assert.equal(read.load_test.workloads.interference.max_slowdown,config.load_test.workloads.interference.max_slowdown);assert.equal(read.load_test.patterns.poisson.seed,42);
// Valid settings of an unselected check remain an editable saved draft.
controls.find(input=>input.name==='check').value='access';form.elements.load_profile_long_output_tokens.value='1024';
assert.equal(readForm(false).config.load_test.profile.long.output_tokens,1024);
configChanged=()=>{};updateBounds=()=>{};
const panel=nodes['#load-panel-combinations'];panel.hidden=false;
await listeners.change({target:{name:'load_workloads_combinations_enabled',checked:false,dataset:{loadEnable:'combinations'},matches:q=>q==='[data-load-enable]',closest:()=>null}});assert(panel.hidden);
''')


def test_plan_viewport_tracks_the_actual_bottom_dock():
    browser_logic(r'''
let height=82,disconnects=0,observed,callback;
nodes['#run-blueprint']={style:{setProperty(name,value){this[name]=value;}}};nodes['.setup-navigation']={getBoundingClientRect:()=>({height})};
ResizeObserver=class{constructor(fn){callback=fn;}observe(node){observed=node;}disconnect(){disconnects++;}};
watchPlanViewport();assert.equal(observed,nodes['.setup-navigation']);assert.equal(nodes['#run-blueprint'].style['--run-dock-clearance'],'112px');
height=140;callback();assert.equal(nodes['#run-blueprint'].style['--run-dock-clearance'],'170px');watchPlanViewport();assert.equal(disconnects,1);
''')


@pytest.mark.realtime(reason="renders interference results in a Node subprocess")
def test_interference_distinguishes_unmeasured_comparisons_from_zero_matches():
    run_render_checks(r'''
function comparison(count) {
  const interference={mode:'short_during_long',baseline:{matched_count:count},probe:{matched_count:count},
    first_answer_slowdown:null,slowdown:null,slowdown_text:'unknown',slowdown_limit_text:'1.5×',
    matched_measurement_windows:[],actual_overlap_request_ids:[],triggered:0};
  const point={id:'comparison',type:'interference',pattern:'interference',level:2,interference};
  return renderLoadTestResults({points:[point]}).split('<section class="load-comparison"')[1].split('</section>')[0];
}
const missing=comparison(null),zero=comparison(0);
for(const label of ['Short answers alone','During a long answer']) {
  assert(missing.includes(label+'</th><td>unknown</td>'));
  assert(zero.includes(label+'</th><td>0</td>'));
}
assert.match(missing,/Comparison unavailable/);
assert.doesNotMatch(missing,/matched measurement windows|actual overlapping requests|trigger not exercised/);
assert.match(zero,/0 matched measurement windows · 0 actual overlapping requests · trigger not exercised/);
assert(zero.includes('First-answer slowdown: unknown · Completion slowdown: unknown · limit: 1.5×'));
assert.doesNotMatch(zero,/unknown×|not reported×/);
''')


@pytest.mark.realtime(reason="renders interference results in a Node subprocess")
def test_interference_details_keep_reported_precision_near_the_slowdown_limit():
    run_render_checks(r'''
for(const [status,slowdown,slowdown_text,slowdown_limit_text] of [
  ['pass',1.5051,'1.5051×','1.5052×'],
  ['fail',1.5045,'1.5045×','1.504×'],
]) {
  const interference={baseline:{matched_count:2},probe:{matched_count:2},slowdown,slowdown_text,slowdown_limit_text};
  const point={id:'comparison',type:'interference',pattern:'interference',level:2,status,interference};
  const html=renderLoadTestResults({points:[point]});
  assert(html.includes('Completion slowdown: '+slowdown_text+' · limit: '+slowdown_limit_text));
}
''')


def test_result_comparisons_burst_evidence_and_accepted_values_keep_their_meaning():
    from giraffe import load_test
    scope = {'type': 'combinations', 'workload': 'long_short', 'shape': 'long_short', 'pattern': 'poisson', 'bursts': {'size': 32}}
    accepted = load_test._accepted_key_results([scope], {('combinations', 'long_short', 'poisson', True): {'value': 10}})
    unconfirmed = load_test._accepted_key_results([scope], {})
    run_render_checks('const accepted=' + json.dumps(accepted) + ',unconfirmed=' + json.dumps(unconfirmed) + r''';
const group={id:'long',shape:'long_short',status:'inconclusive',requested:null,scheduled:2,dispatched:2,lengths:{input_target:2048,output_cap:64,input_tokens:{median:null},output_tokens:{median:32,min:30,max:34},unknown_input_count:2,input_shortfall_tokens:[null,null]},coverage:{threshold_tokens:410,output_covered:1,input_verified:0,required:5},completed:2,valid:2,required:5,cancelled:1};
const point={id:'comparison',type:'interference',workload:'interference',pattern:'interference',level:4,windows:2,groups:[group],status:'inconclusive',delivered_window_seconds:20,configured_window_seconds:10,interference:{baseline:{matched_count:5,completion_median_ms:20,longest_stream_pause_ms:1},probe:{matched_count:5,completion_median_ms:30,longest_stream_pause_ms:3},slowdown:1.5,slowdown_text:'1.50×',slowdown_limit_text:'1.5×',matched_measurement_windows:[{},{}],actual_overlap_request_ids:['a','b'],extra_pause_ms:2,triggered:1}};
let html=renderLoadTestResults({points:[point],highest_accepted:[]});assert.match(html,/2 matched measurement windows/);assert.match(html,/2 actual overlapping requests/);assert.match(html,/Completion slowdown: 1.50× · limit: 1.5×/);assert.match(html,/20 seconds delivered · 10 seconds configured per window/);assert.doesNotMatch(html,/NaN/);assert.match(html,/not reported \/ 2,048/);
const rate={...point,id:'arrival',source:'primary',type:'combinations',workload:'long_short',shape:'long_short',pattern:'poisson',level:null,rate:10,bursts:{size:32},interference:null,burst_delivery:[{index:0,scheduled:32,dispatched:24,not_sent:8,spread_ms:5,completion_p50_ms:40}],response_by_origin:{arrival:{dispatched:10,completion_p50_ms:20,failed:0},burst:{dispatched:24,completion_p50_ms:40,failed:1}}};
const workload=key_results=>({id:'combinations',title:'Input → output combinations',status:'pass',reason:'1 of 1 load conditions passed.',key_results});
html=renderLoadTestResults({points:[rate],workloads:[workload(accepted)]});
for(const text of ['Highest accepted request rate (tested) · Poisson + bursts: Long input → Short output <strong>10 req/s</strong>','<h4>Long input → Short output · Poisson + bursts · 10 requests/second</h4>','Burst delivery and degradation','Dispatch spread','Arrival and burst response degradation','Highest tested, not an absolute capacity limit'])assert(html.includes(text),text);
assert.match(renderLoadTestResults({points:[rate],workloads:[workload(unconfirmed)]}),/Highest accepted request rate \(tested\) · Poisson \+ bursts: Long input → Short output <strong>unconfirmed<\/strong>/);
const conditions=[{target:'local',condition:{id:'load_primary_combinations_long_short_poisson_bursts_r10',check:'load'}},{target:'local',condition:{id:'load_primary_combinations_long_short_constant_r10',check:'load'}}];
html=renderTests([],{conditions,live:true});
const views=[...runViewState.conditionViews.values()];assert.equal(views.length,2);
assert(views.every(view=>view.name==='Long input / short output'));
assert.equal(views[0].description,'Poisson arrivals · 10 requests/s · with bursts');
assert.equal(views[1].description,'Constant arrivals · 10 requests/s');
assert.match(html,/Poisson arrivals · 10 requests\/s · with bursts/);assert.match(html,/Constant arrivals · 10 requests\/s/);
assert.equal((html.match(/class="condition-spot request-spot /g)||[]).length,2);assert.equal((html.match(/class="condition-mosaic"/g)||[]).length,1);
''')


def test_load_issue_buttons_use_exact_field_labels_and_levels_hint():
    browser_logic(FORM+r'''
const html=renderLoadEditor(config);
for(const [path,label] of [
 ['load_test.profile.short.input_tokens','Short input tokens'],
 ['load_test.workloads.mixed.shares.long_short','Long → Short (%)'],
 ['load_test.workloads.interference.max_slowdown','Maximum allowed slowdown of short answers (×)'],
 ['load_test.patterns.concurrent.levels','Concurrency levels'],
 ['load_test.patterns.rates','Rates (requests/second)'],
 ['load_test.patterns.bursts.first_seconds','First burst after (seconds)'],
 ['load_test.schedule.duration_seconds','Send new requests for (seconds)'],
 ['load_test.request_timeout_seconds','Request timeout (seconds)'],
 ['load_test.pass_criteria.min_correct_percent','Correct answers required (%)']]){
 assert.equal(settingDestination(path).label,label,path);assert(settingActions([path]).includes('Edit '+escape(label)));
}
assert(html.includes('Used by maintained-concurrency traffic and the long-input / short-answer test.'));
for(const label of html.matchAll(/<label for="field-(load_[^"]+)">([^<]+)<\/label>/g)){
 const path=loadSettingPath(label[1]);assert.equal(escape(settingDestination(path).label),label[2],path);
 assert(settingActions([path]).includes('Edit '+label[2]),path);
}
nodes['#field-load_patterns_concurrent_levels-hint']={};updateRunLimitHints(config);
assert.equal(nodes['#field-load_patterns_concurrent_levels-hint'].textContent,'Used by maintained-concurrency traffic and the long-input / short-answer test.');
''')


def test_unknown_dispatch_delay_has_no_unit_and_interference_request_titles_are_readable():
    run_render_checks(r'''
const point={id:'load_primary_interference_c4',type:'interference',workload:'interference',pattern:'interference',level:4,groups:[{id:'short',shape:'short_short'}]};
const html=renderLoadTestResults({points:[point]});
assert.doesNotMatch(html,/not reported ms/);
for(const [suffix,label] of [['.baseline','Short answers alone'],['.probe','Short answers with a long request']]){
 const record={scenario:point.id+suffix};assert.equal(phaseName(record.scenario),label+' at 4 concurrent requests');
 assert.equal(testLabel(record),label+' at 4 concurrent requests');
}
''')


def test_python_interference_conditions_name_baseline_and_probe():
    from giraffe.conditions import condition_for
    for phase,label in [('baseline','Short answers alone'),('probe','Short answers with a long request')]:
        condition=condition_for('load_primary_interference_c4.'+phase)
        assert condition['label']==label+' at 4 concurrent requests'
        assert condition['check']=='load'
        assert condition['level']==4


@pytest.mark.parametrize('poisson,label',[(False,'Unknown + 20'),(True,'Unknown + ≈ 20')])
def test_mixed_unknown_count_keeps_scheduled_requests_in_headline_and_footer(poisson,label):
    config=RunConfig(targets=[{'name':'local','url':'http://unused.test/v1','model':'test'}],checks=['load'],
        load_test={'workloads':{'combinations':{'selected':['short_short']}},'patterns':{'concurrent':{'levels':[1]},'constant':{'enabled':not poisson},'poisson':{'enabled':poisson},'rates':[2]},'schedule':{'duration_seconds':10}})
    plan=request_plan(config)
    assert plan['request_count_label']==label
    browser_logic('const plan='+json.dumps(plan)+',label='+json.dumps(label)+r''';
nodes['#request-plan']={};nodes['#dock-summary']={};state.jsonDraft=state.jsonBase='synced';state.setupStep=2;
state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,config,plan};renderRequestPlan();
const headline=label.startsWith('Unknown + ≈')?'≈ 20 expected requests + adaptive checks':'20 known planned requests + adaptive checks';
assert(nodes['#request-plan'].innerHTML.includes(headline));assert(nodes['#dock-summary'].innerHTML.includes(headline));
''',config)


def test_positive_subcentisecond_burst_gap_matches_server_contract():
    browser_logic(FORM+r"""
form.elements.load_patterns_bursts_enabled.checked=true;
form.elements.load_patterns_bursts_gap_seconds.value='0.000000001';
assert(!localSettingErrors().some(issue=>issue.fields.includes('load_test.patterns.bursts.gap_seconds')));
""")


@pytest.mark.parametrize('poisson,label,headline',[(False,'20','20 requests planned'),(True,'≈ 20','≈ 20 requests')])
def test_local_preparation_preserves_exact_and_expected_scheduled_counts(poisson,label,headline):
    config=RunConfig(targets=[{'name':'local','url':'http://unused.test/v1','model':'test'}],checks=['load'],
        load_test={'workloads':{'combinations':{'selected':['short_short']}},'patterns':{'concurrent':{'enabled':False},'constant':{'enabled':not poisson},'poisson':{'enabled':poisson},'rates':[2]},'schedule':{'duration_seconds':10}})
    plan=request_plan(config)
    assert plan['count_kind']==('estimate' if poisson else 'exact')
    assert next(row for row in plan['rows'] if row['id']=='load_calibration')['requests_per_target']==0
    assert plan['request_count_label']==label
    browser_logic('const plan='+json.dumps(plan)+',headline='+json.dumps(headline)+r""";
nodes['#request-plan']={};nodes['#dock-summary']={};state.jsonDraft=state.jsonBase='synced';state.setupStep=2;
state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,config,plan};renderRequestPlan();
assert(nodes['#request-plan'].innerHTML.includes(headline));assert(nodes['#dock-summary'].innerHTML.includes(headline));
""",config)


def test_server_load_edit_actions_use_visible_labels_and_focus_exact_fields():
    browser_logic(FORM+r'''
for(const [path,raw,label] of [
 ['load_test.patterns.rates','Edit sending rate','Rates (requests/second)'],
 ['load_test.profile.long.input_tokens','Edit Long input token target','Long input tokens'],
 ['load_test.workloads.interference.max_slowdown','Edit interference limit','Maximum allowed slowdown of short answers (×)']]){
 const error={fields:[path],msg:'Server validation conflict',actions:[{field:path,label:raw}]};
 state.requestPreview={status:'error',revision:state.configRevision,route:state.routeVersion,errors:[error]};
 const html=renderSettingIssues();assert(html.includes('>Edit '+escape(label)+'</button>'),html);
 assert(!html.includes(raw));assert(html.includes('data-setting-path="'+path+'"'));
 await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'edit-setting'}}:q==='[data-setting-path]'?{dataset:{settingPath:path}}:null}});
 assert.equal(focused.at(-1),settingDestination(path).name);assert.equal(state.openTest,'load');assert.equal(state.setupStep,2);
}
const preserved=renderSettingIssues([{msg:'Suggested corrections',actions:[
 {field:'max_requests',value:100,label:'Use 100 requests'},
 {field:'load_test.patterns.rates',value:[2],label:'Use suggested rates'},
 {field:'context_limit',label:'Edit server context setting'}]}]);
assert(preserved.includes('data-action="use-request-budget"'));assert(preserved.includes('>Use 100 requests</button>'));
assert(preserved.includes('>Use suggested rates</button>'));assert(preserved.includes('>Edit server context setting</button>'));
''')


def test_load_results_disclose_saved_budgets_and_input_qualification_without_hiding_metrics():

    budget = 'Saved question budget 256 tokens used instead of profile Short output cap 64'
    reason = 'Long input not exercised: actual median 2 tokens, target 2048 (Long ≥ 1024)'
    group = {'id': 'long', 'shape': 'long_short', 'status': 'inconclusive', 'reason': reason,
             'input_qualification': {'qualified': False, 'size': 'long', 'target_tokens': 2048,
                 'lower_bound': 1024, 'upper_bound': None, 'known_valid': 5, 'in_class': 0,
                 'out_of_class': 5, 'out_of_class_percent': 100, 'unknown_valid': 0,
                 'actual_median': 2, 'reason': reason},
             'saved_question_budgets': [{'case_id': 'mine', 'profile_cap': 64, 'sent_cap': 256, 'note': budget}],
             'lengths': {'input_tokens': {'median': 2, 'min': 2, 'max': 2},
                 'output_tokens': {'median': 32, 'min': 30, 'max': 34}, 'output_cap': 256},
             'first_answer_p50_ms': 12, 'completion_p50_ms': 34, 'scored': 5, 'correct': 5,
             'completed': 5, 'valid': 5, 'required': 5}
    point = {'id': 'shape', 'type': 'combinations', 'workload': 'long_short', 'shape': 'long_short',
             'pattern': 'concurrent', 'level': 1, 'rate': None, 'bursts': None, 'groups': [group], 'status': 'inconclusive', 'reason': reason}
    from giraffe import load_test
    metrics = {'workload_source': 'saved questions', 'points': [point], 'highest_accepted': [],
               'workloads': [{'id': 'combinations', 'title': 'Input → output combinations', 'status': 'inconclusive',
                              'reason': reason, 'key_results': load_test._accepted_key_results([point], {})}]}
    run_render_checks('const metrics='+json.dumps(metrics)+',budget='+json.dumps(budget)+r''';
const html=renderLoadTestResults(metrics);
assert(html.includes(budget));assert(html.includes('Input shape qualification'));
assert(html.includes('0 / 5 known-length valid responses'));
assert(html.includes('Long input not exercised'));assert(html.includes('12 ms'));assert(html.includes('34 ms'));
assert(html.includes('Highest accepted concurrency (tested): Long input → Short output <strong>unconfirmed</strong>'));
assert(html.includes('data-live-key="qualification:long"'));
const coverage=loadOutputCoverage({output_covered:2,required:2,input_verified:2,threshold_tokens:null,threshold_tokens_by_request:{a:205,b:410}});
assert(coverage.includes('per-request sent-cap thresholds (205, 410 tokens)'));
assert(!coverage.includes('— tokens'));
''')


def test_load_plan_displays_level_one_not_applicable_note_in_execution_order():
    config = RunConfig(targets=[{'name':'local','url':'http://unused.test/v1','model':'test'}], checks=['load'],
        load_test={'workloads': {'interference': {'enabled': True}},
                   'patterns': {'concurrent': {'levels': [1,4]}}})
    plan = request_plan(config)
    note = 'Level 1: not applicable to the short-answer comparison (needs at least 2 concurrent requests)'
    assert note in plan['load_test']['execution_order_notes']
    from giraffe.load_test import test_points as load_points
    assert not any(point['type'] == 'interference' and point['level'] == 1
                   for point in load_points(config.load_test))
    browser_logic('const plan='+json.dumps(plan)+',note='+json.dumps(note)+r''';
const html=renderLoadPlan(config,plan);assert(html.includes(escape(note)));
assert(html.indexOf(escape(note))>html.indexOf('Execution order'));
''', config=config)


def test_stress_drawer_plan_and_results_keep_profile_budget_and_floor_distinct():
    from tests.test_load_test_review2 import saved

    configuration = saved(24)
    configuration.load_test.workloads.combinations.enabled = False
    configuration.load_test.workloads.stress.enabled = True
    configuration.load_test.workloads.stress.cases = ['short_long']
    plan = request_plan(configuration)
    browser_logic('const plan='+json.dumps(plan)+r''';
const editor=renderLoadEditor(config),summary=renderLoadPlan(config,plan);
assert(editor.includes('At least 410 generated tokens per long-output stress response (80% of the 512-token cap)'));
assert(summary.includes('Required long-output stress coverage: 410 tokens (80% of Long output cap 512)'));
const coverage=loadOutputCoverage({output_covered:0,required:1,input_verified:1,threshold_tokens:410,profile_output_cap:512,min_output_percent:80,sent_budgets:[24]});
assert(coverage.includes('at least 410 tokens (80% of Long output cap 512)'));
assert(coverage.includes('actual sent budgets: 24 tokens'));
assert(!coverage.includes('20 tokens'));
''', config=configuration)


@pytest.mark.realtime(reason="runs the Node render harness as a subprocess")
def test_saved_prompt_cache_warmup_table_renders_only_when_reported():
    run_render_checks(r'''
const side=(p50,share,n)=>({requests:n,first_answer_p50_ms:p50,first_answer_p95_ms:p50+10,cached_input_share:share,cache_reported:n});
const base={id:'load_primary_concurrent_c2',type:'concurrent',workload:'combinations',pattern:'concurrent',level:2,groups:[{id:'short',shape:'short_short'}]};
const plain=renderLoadTestResults({points:[base]});
assert.doesNotMatch(plain,/cache warm-up/);
const point={...base,groups:[{id:'short',shape:'short_short',cache_warmup:{early:side(400,0,2),later:side(110,null,5),cached_input_share:0.5,cache_reported:4,valid:7,method:'Earliest dispatch per saved prompt.'}}]};
const html=renderLoadTestResults({points:[point]});
assert.match(html,/aria-label="Saved-prompt cache warm-up"/);
assert.match(html,/data-live-key="cache:short"/);
assert.match(html,/400 ms \/ 410 ms<small>2 valid responses<\/small>/);
assert.match(html,/110 ms \/ 120 ms<small>5 valid responses<\/small>/);
assert.match(html,/0% \/ not reported \/ 50% \(partial\)<small>Responses reporting cached tokens: early 2 \/ 2 · later 5 \/ 5 · all 4 \/ 7<\/small>/);
assert.doesNotMatch(html,/0% \(partial\) \/ not reported \(partial\)/);
assert.doesNotMatch(html,/not reported \(partial\)/);
const partial=renderLoadTestResults({points:[{...base,groups:[{id:'short',shape:'short_short',cache_warmup:{early:{...side(400,0.9,100),cache_reported:10},later:{...side(110,0.9,100),cache_reported:90},cached_input_share:0.9,cache_reported:100,valid:200,method:'m'}}]}]});
assert.match(partial,/90% \(partial\) \/ 90% \(partial\) \/ 90% \(partial\)<small>Responses reporting cached tokens: early 10 \/ 100 · later 90 \/ 100 · all 100 \/ 200<\/small>/);
const full=renderLoadTestResults({points:[{...base,groups:[{id:'short',shape:'short_short',cache_warmup:{early:side(400,0.9,100),later:side(110,0.9,100),cached_input_share:0.9,cache_reported:200,valid:200,method:'m'}}]}]});
assert.match(full,/90% \/ 90% \/ 90%<small>/);
assert.doesNotMatch(full,/partial/);
const cache=html.match(/<div[^>]*aria-label="Saved-prompt cache warm-up">[\s\S]*?<\/table><\/div>/)[0];
assert.match(cache,/Early half of sends[\s\S]*Later half of sends[\s\S]*early \/ later \/ all/);
assert.doesNotMatch(cache,/not reported%/);
assert.match(html,/id="field-load-cache-load_primary_concurrent_c2-help"/);
assert.match(html,/<div class="hint">Saved-prompt cache warm-up <button[^>]*field-load-cache[\s\S]*?<\/div><\/div><div[^>]*aria-label="Saved-prompt cache warm-up">/);
assert.doesNotMatch(html,/<p class="hint">Saved-prompt cache warm-up/);
const strip=text=>text.replace(/\n  [^\n]*Saved-prompt cache warm-up[^\n]*/,'\n  ').replace(/<pre[\s\S]*?<\/pre>/g,'');
assert.equal(strip(html),strip(plain));
''')
