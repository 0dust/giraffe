"""Guarantees the deleted Python HTML report tested, now held by the shared run view (UI and export)."""

import json

import pytest

from giraffe import states
from tests.test_ux_results import run_render_checks


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_current_check_names_show_without_rewriting_saved_titles():
    run_render_checks(r'''
const html=detail(report([check('access','pass',{title:'Network and access'})]));
assert(html.includes('Endpoint response'));
assert(!html.includes('Network and access'));
''')


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_a_selected_check_that_was_skipped_shows_its_recorded_reason():
    run_render_checks(r'''
const value=report([check('correctness','blocked',{summary:'Model unavailable.'}),check('load','skipped',{required:false,summary:'Request budget exhausted.'}),
                    check('json','skipped',{required:false,summary:'Not selected.'})],{overall:'inconclusive'});
value.manifest.config.checks=['correctness','load'];
detail(value);
const html=renderCheck(value.checks[1],value);
assert(html.includes('Request budget exhausted.'));
assert(html.includes('This check was skipped. The recorded reason is shown above; no passing result is inferred.'));
assert(!html.includes('This check was not selected'));
assert(renderCheck(value.checks[2],value).includes('This check was not selected. No result is inferred.'));
''')


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_findings_show_at_most_three_requests_per_check():
    run_render_checks(r'''
const requests=Array.from({length:5},(_,index)=>({id:'bad-'+index,target:'local',scenario:'correctness',status:'completed',score:false,
  output:'<received> '+index,evaluation:{expected:'<expected>',expected_provided:true}}));
const value=report([check('correctness','fail',{summary:'Answers did not match.',evidence_ids:requests.map(r=>r.id)})],{overall:'fail',requests});
const html=detail(value);
assert.equal(inlineAnswerRequests(value.checks[0],value).length,3);
assert(html.includes('&lt;received&gt;'));assert(!html.includes('<received>'));
''')


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_request_evidence_shows_the_tool_result_conversation():
    run_render_checks(r'''
const record={id:'tool-1',target:'local',scenario:'tools',status:'completed',valid:true,
  tool_evaluation:{protocol:{status:'pass',reason:'Valid'}},
  tool_conversation:{session_id:'s-1',calls:[{fingerprint:'abc',result:{observation_id:'OBS-<1>'}}]}};
const value=report([check('tools','pass',{evidence_ids:['tool-1']})],{requests:[record]});
detail(value);
(async()=>{
  await openRequest('tool-1');
  const dialog=document.querySelector('#request-dialog');
  assert(dialog.innerHTML.includes('<h3>Tool-result conversation</h3>'),dialog.innerHTML);
  assert(dialog.textContent.includes('OBS-<1>'));
})()
''', dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_run_configuration_names_the_suite_version():
    run_render_checks(r'''
const value=report([check('access','pass')],{suite_version:'0.1.0a1'});
state.detail={id:'saved-run',state:'completed',report:value};
assert.match(renderConfig(value),/<span class="hint">Suite 0\.1\.0a1<\/span>/);
''')


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_reference_date_is_human_readable():
    run_render_checks(r'''
const value=report([check('access','pass')],{baseline:{run_id:'unique-reference-id',status:'fail',source_started_at:'2026-10-04T15:30:00.123456+05:30',
  targets:[{target:'local',comparisons:[{metric:'correctness_rate',baseline:1,current:0,status:'fail',scenario:'warm'}]}]}});
const text=detail(value).replace(/<[^>]*>/g,' ');
assert(text.includes('Oct 4, 2026'));
assert(!text.includes('2026-10-04T')&&!text.includes('123456'));  // ISO stays only in <time datetime>.
''')


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_partial_load_evidence_without_point_details_has_no_nan():
    run_render_checks(r'''
const value=report([check('load','inconclusive')],{baseline:{run_id:'before',status:'inconclusive',
  targets:[{target:'local',load_test:{status:'inconclusive',reason:'No matched load points'}}]}});
state.detail={id:'current',report:value};const html=renderComparison(value);
assert.match(html,/No matched load points/);
assert(!/NaN/.test(html),html);
''')


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_a_shared_window_precondition_is_said_once_per_table():
    run_render_checks(r'''
const availability={state:'insufficient_evidence',reason:'No valid completions in this window.',action:'Rerun with more requests.'};
const metric=key=>({key,label:key,unit:'ms',source:'client',state:'insufficient_evidence',value:null,reason:availability.reason,action:availability.action});
const summary={availability,distributions:{a:metric('a'),b:metric('b'),c:metric('c')}};
state.detail={id:'saved-run',state:'completed',report:report([check('access','pass')])};
runViewState.reportView.performance={selected_target:'local',targets:[{target:'local',default_window:'w',windows:[{id:'w'}],summaries:{w:summary}}]};
const html=performanceDistributions(summary,['a','b','c'],'All timing percentiles');
assert.equal(html.split('No valid completions in this window.').length-1,1,html);
''')


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_every_metric_state_has_its_own_label():
    """The run view labels each measurement state Python defines, and shows that label."""
    run_render_checks("const states=" + json.dumps(list(states.METRIC_STATES)) + ";" + r'''
assert.deepEqual(Object.keys(metricStateLabels).sort(),[...states].sort());
for(const value of states){
  const label=metricStateLabels[value];
  assert(label&&!label.includes('_'),value+' -> '+label);
  const html=performanceInfo({label:'Metric',state:value,sample_count:0,eligible_count:0},'metric');
  assert(html.includes(`<span>${label}</span>`),html);
}
// The view reads the map, rather than deriving a label from the identifier.
const label=metricStateLabels.not_measured;metricStateLabels.not_measured='Map label';
try{assert(performanceInfo({label:'Metric',state:'not_measured'},'metric').includes('<span>Map label</span>'));}
finally{metricStateLabels.not_measured=label;}
''')
