"""Round-one regression coverage for actionable findings and safe navigation."""
import pytest

from tests.test_ux_results import run_render_checks


def test_hashchange_after_tab_navigation_does_not_steal_focus():
    run_render_checks(r"""
(async()=>{
 detail(report([check('access','pass')]));chooseReportTab('performance',{focus:true});
 assert.equal(document.activeElement,$('#tab-performance'));await listeners['window:hashchange']();
 assert.equal(document.activeElement,$('#tab-performance'));
})()
""", dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_user_stop_uses_the_recorded_kind_and_authoritative_finished_count():
    run_render_checks(r"""
const value=report([check('generation','inconclusive')],{overall:'inconclusive',abort_reason:'cancelled by user',
 observations:{stop_cause:{kind:'user',text:'cancelled by user',scope:null}},requests:[{status:'completed'}]});
const html=detail(value,{progress:{completed:16,request_counts:requestCounts({sent:16,budget_counted:16})},request_plan:{planned_total:20}});
assert.match(html,/16 of 20 planned requests counted/);
assert.equal(userStopped({stop_kind:'user',abort_reason:'Reworded stop.'}),true);
for(const stop_kind of ['duration','memory','shutdown',null,undefined])
 assert.equal(userStopped({stop_kind,abort_reason:'cancelled by user',progress:{abort_reason:'cancelled by user'}}),false);
""")


def test_guidance_is_informative_and_keeps_abort_reason_and_sentence_case():
    run_render_checks(r"""
const html=detail(report([check('generation','inconclusive',{summary:'Timing observed; no acceptance limit configured. Set limits.latency_ms to grade responses.'})],{overall:'inconclusive',observations:{summary:'Only 2 requests completed.'},abort_reason:'Maximum duration reached.'}));
assert.doesNotMatch(html,/Inspect the findings and request evidence below/);
assert.match(html.split('report-toolbar')[0],/Maximum duration reached/);
assert.match(html,/\. Set limits.latency_ms/);assert.doesNotMatch(html,/\. set limits/);
""")


def test_live_progress_falls_back_without_unknown_and_uses_bootstrap_plan():
    run_render_checks(r"""
state.detail={id:'live',state:'running',config:{targets:[],max_requests:50},progress:{completed:3,request_counts:requestCounts({sent:3,budget_counted:3}),elapsed_seconds:2},events:[]};
renderLive();assert.match($('#main').textContent,/3 requests counted · 2s · limit 50/);assert.doesNotMatch($('#main').textContent,/of unknown/);
state.bootstrap.config=state.detail.config;state.bootstrap.request_plan={planned_total:12};renderLive();assert.match($('#main').textContent,/3 of ~12 planned requests/);
""", dom=True)


def test_stop_double_click_and_finish_transition_cannot_trigger_other_actions():
    run_render_checks(r"""
(async()=>{
 let now=1000;Date.now=()=>now;let timer;setTimeout=(fn,ms)=>{if(ms===4000)timer=fn;};let cancelled=0,reruns=0;api=async()=>{cancelled++;return {state:'stopping'};};rerun=async()=>reruns++;schedulePoll=()=>{};
 state.detail={id:'live',state:'running',config:{targets:[]},progress:{},events:[]};renderDetail();await confirmStop();now+=100;await confirmStop();assert.equal(cancelled,0);
 timer();assert($('[data-action="stop"] svg'));await confirmStop();now+=301;await confirmStop();assert.equal(cancelled,1);
 state.detail={id:'live',state:'completed',report:report([check('access','pass')])};renderDetail();
 await listeners.click({target:$('[data-action="rerun"]')});assert.equal(reruns,0);
 now+=601;await listeners.click({target:$('[data-action="rerun"]')});assert.equal(reruns,1);
})()
""", dom=True)


def test_passed_disclosure_survives_check_selection_and_compact_table_is_honest():
    run_render_checks(r"""
(async()=>{
 const value=report([check('access','pass',{evidence_ids:['one']}),check('correctness','fail',{evidence_ids:['bad']})],{overall:'fail',requests_compact:true,requests:[{id:'one',target:'local',status:'completed',score:false},{id:'bad',target:'local',status:'completed',score:false}]});detail(value);
 $('.passed-checks').open=true;await listeners.click({target:$('[data-check="local:access"]')});
 assert($('.passed-checks').open);assert.doesNotMatch($('.check-detail').textContent,/Expected: Not retained|Received: Not retained/);assert.match($('.check-detail').textContent,/Open request|Loading expected/);
})()
""", dom=True)


def test_failure_action_filters_request_table_and_saved_baseline_compares_new_run():
    run_render_checks(r"""
(async()=>{
 const requests=[{id:'bad',target:'local',status:'completed',score:false,evaluation:{messages:[{role:'user',content:'What is the capital of France?'}],expected:'Paris',expected_provided:true},output:'Lyon'},{id:'good',target:'local',status:'completed',score:true,output:'Paris'}];
 const value=report([check('correctness','fail',{evidence_ids:['bad','good']})],{overall:'fail',requests});detail(value);
 await listeners.click({target:$('[data-action="show-failing"]')});const table=$('.evidence-table');assert(table);assert(table.querySelector('[data-request="bad"]'));assert.equal(table.querySelector('[data-request="good"]'),null);
 assert.match(table.textContent,/What is the capital of France\?/);
 await listeners['window:hashchange']();assert.equal(document.activeElement,table);assert.equal(table.querySelector('[data-request="good"]'),null);
 state.baselines=[{id:'base',run_id:'saved-run',name:'Before'}];detail(report([check('access','pass')]));assert.match($('.result-heading').textContent,/Compare a new run/);
 detail(report([check('generation','inconclusive')]));assert.equal($('[data-action="show-failing"]'),null);assert.match($('.result-heading').textContent,/Show inconclusive checks/);
})()
""", dom=True)


def test_schema_rubric_and_tool_only_findings_have_meaningful_evidence():
    run_render_checks(r"""
for(const evaluation of [{scorer:'json',schema:{type:'object'},expected_provided:false},{scorer:'judge',rubric:'Explain the calculation',expected_provided:false}]){
 const html=detail(report([check('correctness','fail',{evidence_ids:['bad']})],{overall:'fail',requests:[{id:'bad',target:'local',status:'completed',score:false,evaluation,score_message:'Answer did not satisfy the requirement.',output:'wrong'}]}));
 assert.doesNotMatch(html,/Expected:<\/strong> Not retained/);assert.match(html,/Answer did not satisfy the requirement/);assert.match(html,/Schema:|Rubric:/);
}
""")


def test_baseline_groups_condition_rows_discloses_noise_and_links_to_section():
    run_render_checks(r"""
(async()=>{
 const row=(metric,status,extra={})=>({check:'generation',scenario:'warm',metric,status,baseline:10,current:10,reason:'No material worsening detected in these samples.',...extra});
 const baseline={run_id:'old',status:'pass',targets:[{target:'local',comparisons:[row('latency_ms','pass'),row('first_output_ms','inconclusive',{reason:'Too few samples.'})],load_test:{status:'pass',reason:'Load qualification improved.',points:[{status:'pass',reason:'Current load passes.',baseline:{type:'combinations',shape:'short_short',pattern:'concurrent',level:2,status:'fail'},current:{type:'combinations',shape:'short_short',pattern:'concurrent',level:2,status:'pass'}}]}}]};
 detail(report([check('access','pass')],{baseline}));$('.comparison-summary').innerHTML=renderBaselineSummary({baseline});assert.match($('.baseline-delta').textContent,/2 measurements · 1 with warnings/);
 const html=renderComparison(state.detail.report);assert.equal((html.match(/data-metric=/g)||[]).length,2);assert.match(html,/Too few samples/);assert.doesNotMatch(html,/No material worsening detected in these samples/);assert.match(html,/Load qualification improved/);assert.match(html,/data-comparison-group/);assert.match(html,/Current load passes/);
 const link=$('.baseline-delta a');assert.equal(link.getAttribute('href'),'#runs/saved-run/results/comparison');await listeners.click({target:link,preventDefault(){}});await route();assert($('#report-baseline-reference').open);assert.equal(document.activeElement,$('#report-baseline-reference summary'));
})()
""", dom=True)


def test_live_plan_fetch_retries_after_returning_to_same_run():
    run_render_checks(r"""
(async()=>{
 fetch=()=>{};clearPoll=schedulePoll=updateNav=()=>{};const pending=[];
 const live={id:'A',state:'running',config:{checks:['access'],targets:[],max_requests:100},progress:{completed:4,request_counts:requestCounts({sent:3,budget_counted:3})},events:[]};
 api=async(path,options)=>{
  if(path==='/api/config/plan'){assert.equal(options.method,'POST');assert.equal(JSON.parse(options.body).max_requests,100);return new Promise(resolve=>pending.push(resolve));}
  return path==='/api/runs/A'?structuredClone(live):{id:'B',state:'completed',report:report([check('access','pass')])};
 };
 location.hash='#runs/A/results';await route();assert.equal(pending.length,1);
 location.hash='#runs/B/results';await route();location.hash='#runs/A/results';await route();assert.equal(pending.length,2);
 pending[0]({request_plan:{planned_total:999}});await Promise.resolve();await Promise.resolve();assert.equal(plannedRequests(),null);
 pending[1]({request_plan:{planned_total:42}});await Promise.resolve();await Promise.resolve();await Promise.resolve();
 assert.equal(plannedRequests(),42);assert.match($('#main').textContent,/3 of ~42 planned requests/);assert.doesNotMatch($('#main').textContent,/999/);
})()
""", dom=True)


def test_baseline_94_rows_stay_grouped_and_summary_counts_all_evidence():
    run_render_checks(r"""
const comparisons=Array.from({length:94},(_,index)=>({check:'generation',scenario:'warm',metric:'metric_'+index,status:index<64?'pass':'inconclusive',baseline:10,current:10,reason:index<64?'No material worsening detected in these samples.':'No eligible samples.'}));
const value=report([check('access','pass')],{baseline:{run_id:'before-upgrade',targets:[{target:'local',comparisons}]}});
detail(value);assert.match(renderBaselineSummary({baseline:value.baseline}),/vs baseline before-upgrade: 94 measurements · 30 with warnings/);
const html=renderComparison(value);assert.equal((html.match(/data-comparison-group=/g)||[]).length,1);assert.equal((html.match(/data-metric=/g)||[]).length,94);
assert.equal((html.match(/Median · No material regression/g)||[]).length,64);assert.equal((html.match(/Median · Warning/g)||[]).length,30);assert.match(html,/No eligible samples/);
runViewState.comparisonFilter='with_warnings';const filtered=renderComparison(value);assert.equal((filtered.match(/data-metric=/g)||[]).length,30);
assert.equal((html.match(/Why this warning\?/g)||[]).length,30);assert.doesNotMatch(html,/No material worsening detected in these samples\.|Entry \d/);
""")


@pytest.mark.realtime(reason="renders and clicks the report in a Node subprocess")
def test_clicking_open_check_again_closes_it_and_other_check_switches():
    run_render_checks(r"""
(async()=>{
 const value=report([check('access','fail',{evidence_ids:['one']}),check('correctness','fail',{evidence_ids:['bad']})],{overall:'fail',requests:[{id:'one',target:'local',status:'completed',score:false},{id:'bad',target:'local',status:'completed',score:false}]});detail(value);
 const open=key=>$(`[data-check="${key}"]`);
 await listeners.click({target:open('local:access')});
 assert.equal(runViewState.selectedCheck,'local:access');assert($('.check-detail'));assert.equal(open('local:access').getAttribute('aria-pressed'),'true');
 await listeners.click({target:open('local:correctness')});
 assert.equal(runViewState.selectedCheck,'local:correctness');assert($('[data-finding="local:correctness"] .check-detail'));assert.equal($('[data-finding="local:access"] .check-detail'),null);
 await listeners.click({target:open('local:correctness')});
 assert.equal(runViewState.selectedCheck,null);assert.equal($('.check-detail'),null);assert.equal(open('local:correctness').getAttribute('aria-pressed'),'false');
 assert.equal(document.activeElement,open('local:correctness'));
 await listeners.click({target:$('[data-action="show-failing"]')});assert($('.check-detail'));const shown=runViewState.selectedCheck;
 await listeners.click({target:open(shown)});
 assert.equal(runViewState.selectedCheck,null);assert.equal(runViewState.failingRequestsOnly,false);assert.equal($('.check-detail'),null);
})()
""", dom=True)
