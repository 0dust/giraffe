"""Answer-change rendering in the browser and standalone run report."""

import json
import subprocess
from pathlib import Path

import pytest

from giraffe.models import EvaluationEvidence, RequestRecord
from giraffe.report_export import render_report_html
from tests.summary_fixtures import check, report
from tests.test_report_export import node
from tests.test_ux_results import run_render_checks

pytestmark = pytest.mark.realtime(reason="renders the run view in a Node subprocess")


FIXTURE = r"""
const pair=(i,repeats=1)=>({baseline_id:'old-'+i,current_id:'new-'+i,repeats});
const record=(item,target='local')=>({id:item.current_id,target,fixture_id:'fixture <'+item.current_id+'>',
  scenario:'warm',check_ids:['correctness'],status:'completed',score_message:'Private scoring message'});
const changes=(worse,better,counts={})=>({counts:{correct_to_incorrect:worse.length,incorrect_to_correct:better.length,
  unchanged_correct:4,unchanged_incorrect:0,unscored:0,...counts},scorable:{baseline:6,current:6},
  unmatched:{baseline:0,current:0,reasons:{}},changes:{correct_to_incorrect:worse,incorrect_to_correct:better},
  method:'Matched by question <and> expected answer.'});
"""


def test_answer_changes_render_counts_and_available_evidence():
    run_render_checks(FIXTURE + r"""
const worse={baseline_id:"old/'<>",current_id:'new-"<>',repeats:3}, better=pair(2);
const value=report([check('correctness','pass')],{requests:[record(worse)],baseline:{run_id:'reference',status:'pass',
  targets:[{target:'local',status:'pass',comparisons:[],answer_changes:changes([worse],[better])}]}});
state.detail={id:'saved-run',state:'completed',report:value};state.runs=[];
let html=renderComparison(value);
assert(html.indexOf('id="results-acceptance"')<html.indexOf('id="results-answer-changes"'));
assert.match(html,/Correct → incorrect: <strong>1<\/strong>/);
assert.match(html,/Incorrect → correct: <strong>1<\/strong>/);
assert.match(html,/Unchanged: <strong>4<\/strong>/);
assert.match(html,/6 matched pairs · 0 unmatched \(baseline 0, current 0\) · 0 unscored/);
assert.match(html,/<summary>Correct → incorrect \(1\)<\/summary>/);
assert.match(html,/<summary>Incorrect → correct \(1\)<\/summary>/);
assert.match(html,/Matched by question &lt;and&gt; expected answer/);
assert.match(html,/data-request="new-&quot;&lt;&gt;"/);
assert.match(html,/Baseline request old\/&#39;&lt;&gt;/);
assert.match(html,/fixture &lt;new-&quot;&lt;&gt;&gt;/);
assert.match(html,/repeated ×3/);
assert.doesNotMatch(html,/#runs\/reference\/requests|data-request="new-2"|Private scoring message|<and>/);
assert.doesNotMatch(html,/answer-change-list"[^>]* open/);
const worseMarkup=html.slice(html.indexOf('<summary>Correct → incorrect'));
assert(worseMarkup.indexOf('>Correct</span>')<worseMarkup.indexOf('>Incorrect</span>'));

state.runs=[{id:"reference folder/'",run_id:'reference',state:'completed'}];
html=renderComparison(value);
const [,href]=html.match(/href="(#[^"]+\/requests\/[^"]+)"/);
assert.match(href,/%2F/);
assert.deepEqual(reportRoute(href.replaceAll('&#39;',"'")),
  {id:"reference folder/'",tab:'results',section:null,requestId:"old/'<>"});
assert(resultsSections().some(([id,label,parent])=>id==='answer-changes'&&label==='Per-question changes'&&parent==='comparison'));
assert.match(renderResultsJump(),/value="answer-changes"/);
assert.deepEqual(reportRoute('#runs/saved-run/results/answer-changes'),{id:'saved-run',tab:'results',section:'answer-changes'});
assert.equal(renderComparison(value,{scope:'performance'}).match(/id="performance-comparison-answer-changes"/g).length,1);
value.baseline.targets[0].answer_changes=changes([worse],[],{correct_to_incorrect:3,incorrect_to_correct:2});
html=renderComparison(value);
assert.match(html,/Correct → incorrect \(3, 2 without request evidence\)/);
assert.match(html,/Incorrect → correct · Request evidence unavailable for 2 changes/);
const plain=report([], {baseline:{run_id:'reference',status:'pass',targets:[{target:'local'}]}});
state.detail.report=plain;
assert.doesNotMatch(renderComparison(plain),/answer-changes/);
assert(!resultsSections().some(([id])=>id==='answer-changes'));
""")


def test_answer_change_pages_stay_bounded_and_independent():
    run_render_checks(FIXTURE + r"""
(async()=>{
const worse=Array.from({length:5000},(_,i)=>pair(i)),better=Array.from({length:26},(_,i)=>pair('better-'+i));
const other=[pair('other')];
const value=report([check('correctness','pass')],{requests:[...worse,...better].map(item=>record(item)).concat(other.map(item=>record(item,'other'))),
  baseline:{run_id:'reference',saved_baseline_id:'first-baseline',status:'pass',targets:[
    {target:'local',comparisons:[],answer_changes:changes(worse,better)},
    {target:'other',comparisons:[],answer_changes:changes(other,[])},
    {target:'gpu <without changes>',comparisons:[],configuration_diff:{fields:[]}}]},
  comparison_summary:{current_acceptance:'pass',comparison_status:'pass',reference:{name:'Before',run_id:'reference'},
    reason:'ok',rows:[],total_rows:0,omitted_rows:0,answer_changes:{text:'Recorded answer changes'}}});
detail(value);chooseReportTab('results');
const summaryLink=$('[data-comparison-summary-section="answer-changes"]');
assert.equal(summaryLink.textContent,'Recorded answer changes');
await listeners.click({target:summaryLink,preventDefault(){}});
assert.equal(location.hash,'#runs/saved-run/results/answer-changes');
const section=$('#results-answer-changes');
assert.equal(document.activeElement,section.querySelector('h3'));
const [first,second,third]=section.querySelectorAll('.answer-change-list');
const rows=list=>list.querySelectorAll('tbody tr');
const control=(list,step)=>list.querySelector('[data-answer-change-step="'+step+'"]');
const click=target=>listeners.click({target,preventDefault(){}});
assert.match(section.textContent,/local/);
assert.match(section.textContent,/other/);
assert.match($('#baseline-content').textContent,/gpu <without changes> · Deployment/);
assert.equal(rows(first).length,25);assert.equal(rows(second).length,25);assert.equal(rows(third).length,1);
first.open=second.open=third.open=true;
const secondNext=control(second,1);
await click(control(first,1));
assert.equal(rows(first).length,25);assert.match(rows(first)[0].textContent,/new-25/);
assert.equal(first.querySelector('[aria-live="polite"]').textContent,'26–50 of 5,000 changes');
assert.equal(control(second,1),secondNext);
assert(first.open&&second.open&&third.open);
await click(secondNext);
assert.equal(rows(second).length,1);assert(control(second,1).hasAttribute('disabled'));
assert.equal(document.activeElement,control(second,-1));
assert.match(rows(first)[0].textContent,/new-25/);
await click(control(first,-1));assert.match(rows(first)[0].textContent,/new-0/);
assert(control(first,-1).hasAttribute('disabled'));
await click(control(first,1));
const previous=first;
value.baseline={...value.baseline,saved_baseline_id:'second-baseline'};
renderDetail();
const replacement=$('#results-answer-changes').querySelector('.answer-change-list');
assert.notEqual(replacement,previous);
assert.equal(replacement.open,false);
assert.match(rows(replacement)[0].textContent,/new-0/);
})()
""", dom=True)


def test_deep_link_gets_baseline_evidence_when_history_arrives():
    run_render_checks(FIXTURE + r"""
(async()=>{
const worse=Array.from({length:26},(_,i)=>pair(i)),better=[pair('better')];
const value=report([check('correctness','pass')],{requests:[...worse,...better].map(item=>record(item)),
  baseline:{run_id:'reference',status:'pass',targets:[{target:'local',answer_changes:changes(worse,better)}]}});
const reference={id:'saved-reference',run_id:'reference',state:'completed'};
const calls=[];
let resolveHistory,history=new Promise(resolve=>{resolveHistory=resolve;});
api=async path=>{
  calls.push(path);
  if(path==='/api/runs/saved-run')return {id:'saved-run',state:'completed',report:value};
  if(path==='/api/runs')return history;
  throw Error('Unexpected request '+path);
};
updateNav=()=>{};enterRoute=()=>{};
const count=document.createElement('span');count.id='run-count';document.body.insertBefore(count,null);
location.hash='#runs/saved-run/results/answer-changes';
await route();
const pending=refreshRuns({includeStorage:false});
const section=$('#results-answer-changes'),[first,second]=section.querySelectorAll('details');
first.open=second.open=true;
await listeners.click({target:first.querySelector('[data-answer-change-step="1"]'),preventDefault(){}});
const nextPage=first.querySelector('tbody tr'),current=nextPage.querySelector('button[data-request]');
assert.match(nextPage.textContent,/old-25/);
assert.equal(nextPage.querySelector('a'),null);
current.focus({preventScroll:true});
resolveHistory({runs:[reference]});await pending;
assert.deepEqual(calls,['/api/runs/saved-run','/api/runs']);
assert.equal(location.hash,'#runs/saved-run/results/answer-changes');
assert.equal(first.querySelector('tbody tr'),nextPage);
assert.equal(document.activeElement,current);
assert(first.open&&second.open);
assert.equal(nextPage.querySelector('a')?.getAttribute('href'),'#runs/saved-reference/requests/old-25');
assert.equal(second.querySelector('a')?.getAttribute('href'),'#runs/saved-reference/requests/old-better');

history=Promise.resolve({runs:[reference,{...reference,id:'reference'}]});
await refreshRuns({includeStorage:false});
assert.equal(section.querySelector('a'),null,'duplicate report identity is ambiguous');
history=Promise.resolve({runs:[reference]});
await refreshRuns({includeStorage:false});
const anchor=nextPage.querySelector('a');
anchor.focus({preventScroll:true});
history=Promise.resolve({runs:[]});
await refreshRuns({includeStorage:false});
assert.equal(section.querySelector('a'),null,'a removed baseline has no evidence links');
assert.equal(document.activeElement,current);
assert(first.open&&second.open);
})()
""", dom=True)


def test_baseline_only_target_adds_coverage_without_a_comparison_verdict():
    run_render_checks(FIXTURE + r"""
const removed=changes([],[],{unchanged_correct:0});
removed.scorable={baseline:3,current:0};
removed.unmatched={baseline:3,current:0,reasons:{only_in_one_run:{baseline:3,current:0}}};
const baseline={run_id:'reference',status:'pass',acceptance:{baseline:'pass',current:'pass'},
  targets:[{target:'local',status:'pass',comparisons:[],answer_changes:changes([],[],{unchanged_correct:3})}],
  baseline_only_answer_changes:[{target:'secondary <test>',answer_changes:removed}]};
const value=report([check('correctness','pass')],{baseline,
  comparison_summary:{current_acceptance:'pass',comparison_status:'pass',reference:{run_id:'reference'},
    rows:[],answer_changes:{text:'3 unchanged · 3 unmatched'}}});
detail(value);
const html=renderComparison(value),section=$('#results-answer-changes'),groups=section.querySelectorAll('.answer-change-target');
assert.equal(groups.length,2);
assert.match(groups[0].textContent,/local/);
assert.match(groups[0].textContent,/3 matched pairs · 0 unmatched/);
assert.match(groups[1].textContent,/secondary <test> · Baseline only/);
assert.match(groups[1].textContent,/0 matched pairs · 3 unmatched \(baseline 3, current 0\)/);
assert.equal(groups[1].querySelector('[data-request], .status, details, a'),null);
assert.match(html,/secondary &lt;test&gt;/);
assert.equal(html.match(/secondary &lt;test&gt;/g).length,1);
assert.equal($('#results-acceptance').querySelectorAll('strong').map(node=>node.textContent).join(','),'Passed,Passed');
assert.match($('[data-comparison-summary-section="answer-changes"]').textContent,/3 unchanged · 3 unmatched/);
assert.match(renderComparison(value,{scope:'performance'}),/id="performance-comparison-answer-changes".*secondary/s);

delete baseline.targets[0].answer_changes;
detail(value);
assert.match(renderResultsJump(),/value="answer-changes"/);
assert.equal($('#results-answer-changes').querySelectorAll('.answer-change-target').length,1);
assert.match($('#results-answer-changes').textContent,/secondary <test> · Baseline only/);
""", dom=True)


def test_standalone_report_opens_consistent_current_evidence_and_keeps_baseline_as_text(tmp_path):
    baseline_id, current_id = "1" * 32, "2" * 32
    correct_id = "3" * 32
    evaluation = EvaluationEvidence(messages=[{"role": "user", "content": "Say OK"}], scorer="exact", expected="OK")
    current = RequestRecord(id=current_id, target="local", fixture_id="example.fixture", scenario="correctness",
                            check_ids=["correctness"], status="completed", valid=True, score=False,
                            started_at="2026-11-29T10:00:01+00:00", evaluation=evaluation, http_status=200,
                            finish_reason="stop", output="No", output_chars=2)
    correct = current.model_copy(update={"id": correct_id, "fixture_id": "second.fixture", "score": True, "output": "OK"})
    value = report([check("correctness", "pass")], requests=[current, correct])
    value.baseline = {"run_id": "reference", "status": "pass", "targets": [{
        "target": "local", "comparisons": [], "answer_changes": {
            "counts": {"correct_to_incorrect": 2, "incorrect_to_correct": 0, "unchanged_correct": 0,
                       "unchanged_incorrect": 0, "unscored": 0},
            "scorable": {"baseline": 2, "current": 2},
            "unmatched": {"baseline": 0, "current": 0, "reasons": {}},
            "method": "Matched by question.",
            "changes": {"correct_to_incorrect": [
                {"fixture_id": "example.fixture", "check": "correctness", "scenario": "correctness", "repeats": 1,
                 "baseline": {"request_id": baseline_id, "score": True, "outcome": "correct"},
                 "current": {"request_id": current_id, "score": False, "outcome": "incorrect"}},
                {"fixture_id": "second.fixture", "check": "correctness", "scenario": "correctness", "repeats": 1,
                 "baseline": {"request_id": "4" * 32, "score": True, "outcome": "correct"},
                 "current": {"request_id": correct_id, "score": False, "outcome": "incorrect"}},
            ], "incorrect_to_correct": []},
        },
    }]}
    value.baseline["baseline_only_answer_changes"] = [{
        "target": "removed",
        "answer_changes": {
            "counts": {"correct_to_incorrect": 0, "incorrect_to_correct": 0, "unchanged_correct": 0,
                       "unchanged_incorrect": 0, "unscored": 0},
            "scorable": {"baseline": 3, "current": 0},
            "unmatched": {"baseline": 3, "current": 0},
            "changes": {"correct_to_incorrect": [], "incorrect_to_correct": []},
        },
    }]
    path = tmp_path / "report.html"
    source = tmp_path / "comparison.json"
    source.write_text(value.model_dump_json(), encoding="utf-8")
    path.write_text(render_report_html(value, tmp_path, source_sha256="0" * 64, report_path=source), encoding="utf-8")
    harness = (Path(__file__).parent / "export_dom.mjs").as_uri()
    script = """
import assert from 'node:assert/strict';
import {mountExport} from %s;
const page=await mountExport(%s,{hash:'#runs/run/results/answer-changes'});
const section=page.$('#results-answer-changes');
assert(section);
assert.match(section.textContent,/Baseline request 1{32}/);
assert.match(section.textContent,/removed · Baseline only/);
assert.match(section.textContent,/0 matched pairs · 3 unmatched \\(baseline 3, current 0\\)/);
assert.equal(section.querySelector('a[href]'),null);
assert.equal(section.querySelector('[data-request="'+'3'.repeat(32)+'"]'),null);
assert.match(section.textContent,/2, 1 without request evidence/);
assert.match(page.$('[data-comparison-summary-section="answer-changes"]').textContent,/2 correct → incorrect/);
const button=section.querySelector('[data-request="'+'2'.repeat(32)+'"]');
assert(button);
button.closest('details').open=true;
await page.fire('click',button);
assert(page.$('#request-dialog').open);
assert.match(page.$('#request-dialog').textContent,/Incorrect answer/);
""" % (json.dumps(harness), json.dumps(str(path)))
    result = subprocess.run([node(), "--input-type=module", "-"], input=script, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
