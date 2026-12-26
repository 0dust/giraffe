"""Exercise saved analytics as read-only dialog operations."""

import pytest

from tests.test_ux_results import run_render_checks


pytestmark = pytest.mark.realtime(reason="renders the saved-run dialogs in a Node subprocess")


DIALOG = r"""
location.hash='#runs/saved-run';
const dialog=document.createElement('dialog');
dialog.id='saved-analysis-dialog';document.body.insertBefore(dialog,null);
const form=()=>$('#saved-analysis-form',dialog);
function set(name,value,root=form()){
  const field=$('[name="'+name+'"]',root);
  field.name=name;field.value=value;
  handleSavedAnalysisEdit({target:field,type:'change'});return field;
}
const submit=()=>submitSavedAnalysis({target:form(),preventDefault(){}});
"""


def test_recheck_selects_targets_preserves_precision_and_ignores_stale_responses():
    run_render_checks(r"""
(async()=>{
""" + DIALOG + r"""
detail(report([
  check('first_output','pass'),check('first_output','fail',{target:'remote'}),
  check('correctness','fail',{target:'remote',metrics:{correctness_reassessment:{version:1}}}),
  check('correctness','pass',{target:'local',metrics:{correctness_reassessment:{version:1}}}),
  check('correctness','pass',{target:'custom'}),
]));
assert($('[data-action="saved-recheck"]'));
openSavedRecheck();
assert.deepEqual($$('[name="check"] option',form()).map(option=>option.getAttribute('value')),['first_output','correctness']);
assert.deepEqual($$('[name="target"] option',form()).map(option=>option.getAttribute('value')),['local','remote']);
set('check','first_output');set('target','remote');set('first_output_ms','500.0004');
let pending,requests=[];
api=(path,options)=>{requests.push([path,JSON.parse(options.body)]);return new Promise(resolve=>{pending=resolve;});};
const first=submit();
assert.equal($('[type="submit"]',form()).disabled,true);
assert.deepEqual(requests[0],['/api/runs/saved-run/recheck',{target:'remote',first_output_ms:500.0004}]);
set('first_output_ms','412.3');
assert.equal($('[type="submit"]',form()).textContent,'Recheck');
pending({run_id:'stale'});await first;
assert.equal($('#analysis-output').textContent,'');
const second=submit();
pending({run_id:'embedded-id',target:'remote',check_id:'first_output',
  original:{limit_ms:500.0004,p95_ms:10.500000000000398,eligible_count:5,status:'pass',reason:'Original reason'},
  revised:{limit_ms:412.3,p95_ms:0,eligible_count:5,status:'inconclusive',reason:'<private>'}});
await second;
assert.match($('#analysis-output').textContent,/embedded-id/);
assert.match($('#analysis-output').textContent,/500\.0004/);
assert.match($('#analysis-output').innerHTML,/<dt>Measured p95 \(ms\)<\/dt><dd>10\.5<\/dd>/);
assert.match($('.analysis-exact-values',form()).textContent,/10\.500000000000398/);
assert.match($('#analysis-output').textContent,/Measured p95 \(ms\)0/);
assert.match($('#analysis-output').textContent,/Inconclusive/);
assert.equal($('#analysis-output private'),null);
const ungated=renderRecheckAnalysis({run_id:'saved',target:'remote',check_id:'first_output',
  original:{limit_ms:null,p95_ms:null,eligible_count:0,status:'inconclusive',reason:'No samples'},
  revised:{limit_ms:529.12345,p95_ms:null,eligible_count:0,status:'inconclusive',reason:'No samples'}});
assert.match(ungated,/<dd>No limit set<\/dd>/);
assert.match(ungated,/<dd>Unavailable<\/dd>/);
assert.match(ungated,/<dd>529\.12345<\/dd>/);
const correctness=renderRecheckAnalysis({run_id:'saved',target:'remote',check_id:'correctness',
  caveat:'<saved sample only>',original:{min_correctness:0.9,status:'pass'},
  revised:{min_correctness:0.9004,status:'fail'}});
assert.match(correctness,/&lt;saved sample only&gt;/);
assert.match(correctness,/<dd>0\.9004<\/dd>/);
set('check','correctness');
assert.deepEqual($$('[name="target"] option',form()).map(option=>option.getAttribute('value')),['remote','local']);
set('target','local');set('check','first_output');
set('target','local');set('check','correctness');
assert.equal($('[name="target"] option[selected]',form()).getAttribute('value'),'local');
set('target','remote');set('min_correctness','0');
assert.equal($('#analysis-output').textContent,'');
const third=submit();assert.deepEqual(requests[2][1],{target:'remote',min_correctness:0});
closeSavedAnalysis();
pending({run_id:'dismissed'});await third;
assert.equal($('#analysis-output').textContent,'');
assert.equal(state.detail.report.overall,'pass');
openSavedRecheck();set('check','first_output');set('target','remote');
const limit=set('first_output_ms','-1');
await submit();
assert.equal(limit.getAttribute('aria-invalid'),'true');
assert.equal(limit.parentNode.querySelector('[role="alert"]').textContent,'Enter a finite positive number of milliseconds.');
assert.equal(requests.length,3);
set('first_output_ms','529.7');
api=async()=>{throw Error('Saved evidence unavailable.');};
await submit();
assert.equal(limit.value,'529.7');
assert.equal(limit.parentNode.querySelector('[role="alert"]').textContent,'Saved evidence unavailable.');
assert.equal($('[type="submit"]',form()).disabled,false);
})()
""", dom=True)


def test_load_pairs_keep_a_and_b_fixed_show_invalid_rows_and_ignore_navigation():
    run_render_checks(r"""
(async()=>{
""" + DIALOG + r"""
const load=(target,id)=>check('load','pass',{target,metrics:{points:[{id,type:'mixed',pattern:'concurrent',level:4}]}});
detail(report([load('local','c4'),load('other','other-c4')]));
assert($('[data-action="saved-experiment"]'));
let pending,call;
api=(path,options)=>{
 if(path==='/api/runs')return Promise.resolve({runs:[
   {id:'saved-run',state:'completed'},{id:'before',state:'completed'},
   {id:'unreadable',state:'error'},{id:'active',state:'running'},
 ]});
 call=[path,JSON.parse(options.body)];
 return new Promise(resolve=>{pending=resolve;});
};
openSavedExperiment();await Promise.resolve();
assert($('[data-analysis-pair]',form()));
assert.match($('[name="point_id"]',form()).textContent,/4 concurrent requests/);
assert.equal($$('[name="a_id"] option',form()).length,4);
assert.equal($('[name="a_id"] [selected]',form()).getAttribute('value'),'saved-run');
set('target','other');assert.equal($('[name="point_id"] option',form()).getAttribute('value'),'other-c4');
set('point_id','other-c4');
addAnalysisPair(form());addAnalysisPair(form());
let rows=$$('[data-analysis-pair]',form());
handleSavedAnalysisClick('analysis-remove-pair',{target:$('[data-action="analysis-remove-pair"]',rows[1])});
rows=$$('[data-analysis-pair]',form());assert.equal(rows.length,2);
assert.equal($('legend',rows[1]).textContent,'Pair 2');
for(const [index,row] of rows.entries()){
  set('a_id','saved-run',row);set('b_id',index?'unreadable':'before',row);set('order',index?'AB':'BA',row);
}
const task=submit();
assert.deepEqual(call,['/api/experiments',{target:'other',point_id:'other-c4',pairs:[
  {a_id:'saved-run',b_id:'before',order:'BA'},{a_id:'saved-run',b_id:'unreadable',order:'AB'},
]}]);
const result={target:'other',point_id:'other-c4',summary:{attempted:2,matched:1,invalid:1},
  interpretation:'Observed differences',delta_direction:'B minus A for rates',
  pairs:[
    {status:'matched',order:'BA',identity_changes:['server_version'],deltas:{correct_work_per_second:0,error_rate:0.00000032},a:{run_id:'embedded-a',acceptance:'pass',
      observation:{status:'pass',reason:'No scores saved.',counts:{scored:0},goodput:{state:'unavailable',reason:'No scores saved.'},
        delivery:{state:'short_delivery'},groups:[{shape:'short_short',reason:'<private>',goodput:{reason:'No scores saved.'}}]},
      serving_telemetry:{attribution:'Server-wide snapshot',metrics:{spec_decode_sglang_acceptance_ratio:{value:[
        {labels:{tp_rank:'0'},acceptance_ratio:0},{labels:{tp_rank:'1'},acceptance_ratio:0.75},
      ]}}},
    },b:{run_id:'embedded-b'}},
    {status:'invalid',order:'AB',reasons:['B: Saved report could not be read.'],a:{run_id:'embedded-a'},b:{}},
  ]};
pending(result);await task;
const output=$('#analysis-output');
assert.match(output.textContent,/Pair 1 · B then A/);assert.match(output.textContent,/Pair 2 · A then B/);
assert.match(output.textContent,/Correct, timely answers\/s0/);assert.match(output.textContent,/No scores saved/);
assert.equal(output.textContent.match(/No scores saved/g).length,1);
assert.match(output.textContent,/Short input → Short output\s+<private>/);
assert.equal($('private',output),null);
assert.match(output.textContent,/SGLang acceptance fraction · TP 00/);
assert.match(output.textContent,/SGLang acceptance fraction · TP 10\.75/);
assert.match(output.textContent,/Server version/);assert.match(output.textContent,/\+3\.2e-7/);
assert.match(output.textContent,/Short delivery/);assert.match(output.textContent,/B: Saved report could not be read/);
assert.match(output.textContent,/embedded-a/);assert.match(output.textContent,/embedded-b/);
assert.equal($('[name="a_id"]',rows[0]).value,'saved-run');
assert.equal($('[name="b_id"]',rows[0]).value,'before');
set('order','AB',rows[0]);assert.equal(output.textContent,'');
const late=submit();location.hash='#runs/another-run';
pending(result);await late;assert.equal(output.textContent,'');
})()
""", dom=True)


def test_refresh_history_retains_pairs_and_cancels_stale_analysis():
    run_render_checks(r"""
(async()=>{
""" + DIALOG + r"""
detail(report([check('load','pass',{metrics:{points:[
  {id:'short',type:'combinations',shape:'short_short',pattern:'constant',rate:2},
  {id:'long',type:'combinations',shape:'long_long',pattern:'constant',rate:4},
]}})]));
const runs=ids=>({runs:ids.map(id=>({id,state:'completed'}))});
api=async()=>runs(['saved-run','before','after']);
openSavedExperiment();await Promise.resolve();
const refresh=$('[data-action="analysis-refresh-history"]',form());
assert(!refresh.hidden);
set('point_id','long');
assert.match($('#analysis-point-description',form()).textContent,/Long input → Long output.*4 requests\/second/);
addAnalysisPair(form());
const [first,second]=$$('[data-analysis-pair]',form());
set('a_id','saved-run',first);set('b_id','before',first);set('order','BA',first);
set('a_id','after',second);set('b_id','saved-run',second);set('order','AB',second);
let historyResponse,analysisResponse;
api=path=>new Promise(resolve=>{if(path==='/api/runs')historyResponse=resolve;else analysisResponse=resolve;});
const analysis=submit(),history=loadAnalysisHistory(form());
assert.equal($('[type="submit"]',form()).disabled,true);
analysisResponse({not_a_result:true});await analysis;
assert.equal($('#analysis-output',form()).textContent,'');
historyResponse(runs(['saved-run','after','new']));await history;
assert.deepEqual($$('[data-analysis-pair]',form()),[first,second]);
assert.deepEqual([first,second].map(row=>['a_id','b_id','order'].map(name=>$('[name="'+name+'"]',row).value)),
  [['saved-run','before','BA'],['after','saved-run','AB']]);
assert.match($('[name="b_id"] option[selected]',first).textContent,/before · unavailable in History/);
assert($('[name="b_id"] option[value="new"]',second));
assert.equal($('[type="submit"]',form()).disabled,false);
const late=loadAnalysisHistory(form());
closeSavedAnalysis();historyResponse(runs(['late']));await late;
assert.equal($('[name="b_id"] option[value="late"]',second),null);
})()
""", dom=True)


def test_only_saved_results_offer_analysis_and_use_wire_finding_with_empty_detail():
    run_render_checks(r"""
const checks=[check('first_output','fail'),check('correctness','fail')];
detail(report(checks,{finding:{headline:'Saved canonical heading',detail:''}}));
assert.equal($('#main h1').textContent,'Saved canonical heading');
assert.doesNotMatch($('#main .result-guidance').textContent,/First answer, Answer correctness/);
assert($('[data-action="saved-recheck"]'));
detail(report([check('correctness','fail')]));
assert.equal($('[data-action="saved-recheck"]'),null);
detail(report(checks),{state:'cancelled'});
assert.equal($('[data-action="saved-recheck"]'),null);
""", dom=True)


def test_load_baseline_keeps_selected_point_reason_with_its_own_status():
    run_render_checks(r"""
const output=document.createElement('div');
output.innerHTML=renderExperimentAnalysis({summary:{},pairs:[{
  status:'matched',baseline:{status:'pass',point:{status:'inconclusive',reason:'<insufficient evidence>'}},
}]},[{}]);
const paragraphs=$$('p',output).map(p=>p.textContent);
assert(paragraphs.some(p=>/Target baseline comparison .*Passed/.test(p)&&!p.includes('insufficient')));
assert(paragraphs.some(p=>/Selected Load point baseline comparison .*Inconclusive.*<insufficient evidence>/.test(p)));
assert.equal($('insufficient',output),null);
""", dom=True)


def test_generation_labels_distinguish_delayed_unknown_and_missing_samples():
    run_render_checks(r"""
const cohort=(status,count=1)=>loadCohortAnalysis({
  counts:{valid:1},generation:{p50:count?23.2:null,count},
  timing:{generation_status:status},coverage:{generation_timing_qualified:status==='qualified'},
});
assert.match(cohort('client_delayed'),/Generation p50 .*raw only.*client scheduling delay.*<\/dt><dd>23\.2<\/dd>/);
assert.match(cohort('unknown'),/Generation p50 .*raw only.*timing evidence unavailable/);
assert.match(cohort('qualified',0),/Generation p50 .*missing samples/);
assert.doesNotMatch(cohort('qualified'),/raw only|missing samples/);
""")


def test_deployment_comparison_preserves_safe_values_and_source_for_each_side():
    run_render_checks(r"""
const output=document.createElement('div');
output.innerHTML=experimentDeployment({
  fields:[{field:'serving.max_num_seqs',change:'changed',baseline:{reported:{value:8}},current:{reported:{value:16}}},
          {field:'serving.context_limit',change:'changed',baseline:{configured:{value:4096,status:'unverified'}},
           current:{configured:{value:4096,status:'stale'}}}],
  launch_comparison:{settings:[
    {flag:'--max-model-len',baseline:'4096',current:'8192',change:'changed'},
    {flag:'--max-num-seqs',source:'configured',baseline:8,current:16,change:'changed',intended:true},
    {flag:'--speculative-config',source:'declared',current:{method:'<draft>',num_speculative_tokens:3},change:'added'},
    {flag:'--speculative-config',source:'reported',baseline:{method:'ngram',num_speculative_tokens:1},change:'removed'},
    {flag:'--enable-prefix-caching',source:'declared',baseline:false,current:true,change:'changed'},
    {flag:'--dtype',source:'declared',current:'auto',change:'unverified'},
  ]},
});
assert.match(output.textContent,/Serving.max num seqs.*reported.*A 8 → B 16/i);
assert.match(output.textContent,/Serving.context limit.*configured.*A 4096 \(unverified\) → B 4096 \(stale\)/i);
assert.match(output.textContent,/--max-model-len.*A 4096 → B 8192/);
assert.match(output.textContent,/--max-num-seqs.*configured.*A 8 → B 16.*intended change/);
assert.match(output.textContent,/--speculative-config.*A not set → B <draft>, 3 speculative tokens/);
assert.match(output.textContent,/--speculative-config.*A ngram, 1 speculative token → B not set/);
assert.match(output.textContent,/--dtype.*A Unavailable → B auto/);
assert.match(output.textContent,/--enable-prefix-caching.*A No → B Yes/);
assert.equal($('draft',output),null);
""", dom=True)
