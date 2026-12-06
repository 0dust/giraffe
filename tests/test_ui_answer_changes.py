"""Per-question changes in the comparison panel (web app and report.html share run-view.mjs)."""

import pytest

from tests.test_ux_results import run_render_checks

pytestmark = pytest.mark.realtime(reason="renders the run view in a Node subprocess")


FIXTURE = r"""
const side=(id,score,message)=>({request_id:id,outcome:score?'correct':'incorrect',score,score_message:message});
const pair=(i,worse=true,repeats=1)=>({check:'correctness',scenario:'warm',fixture_id:'fixture <'+i+'>',question:'What is <'+i+'>?',repeats,
  baseline:side('old-'+i,worse,worse?'Matched':'Mismatch.'),current:side('new-'+i,!worse,worse?'Mismatch.':'Matched')});
const changes=(worse,better)=>({counts:{correct_to_incorrect:worse.length,incorrect_to_correct:better.length,unchanged_correct:3,unchanged_incorrect:1,unscored:2},
  scorable:{baseline:9,current:9},unmatched:{baseline:1,current:2,reasons:{}},changes:{correct_to_incorrect:worse,incorrect_to_correct:better},
  method:'Matched by question <and> expected answer.'});
"""


def test_answer_changes_render_counts_lists_and_request_links():
    run_render_checks(FIXTURE + r"""
const target={target:'local',status:'pass',comparisons:[],answer_changes:changes([pair(1,true,3)],[pair(2,false)])};
const value=report([check('correctness','pass')],{baseline:{run_id:'reference',status:'pass',targets:[target]}});
state.detail={id:'saved-run',state:'completed',report:value};state.runs=[];
let html=renderComparison(value);
assert.match(html,/<section id="results-answer-changes" class="comparison-section comparison-answer-changes"><h3>Per-question changes/);
assert(html.indexOf('id="results-acceptance"')<html.indexOf('id="results-answer-changes"'),'placed after Pass / fail');
assert.match(html,/Correct → incorrect: <strong>1<\/strong>/);assert.match(html,/Incorrect → correct: <strong>1<\/strong>/);
assert.match(html,/Unchanged: <strong>4<\/strong>/);
assert.match(html,/8 matched pairs · 3 unmatched \(baseline 1, current 2\) · 2 unscored/);
assert.match(html,/<summary>Correct → incorrect \(1\)<\/summary>/);assert.match(html,/<summary>Incorrect → correct \(1\)<\/summary>/);
assert.match(html,/Matched by question &lt;and&gt; expected answer/);
assert.match(html,/<button type="button" class="text-button" data-request="new-1">Current request new-1<\/button>/);
assert.match(html,/<span class="mono">Baseline request old-1<\/span>/);assert.doesNotMatch(html,/#runs\/reference\/requests/);
assert.match(html,/fixture &lt;1&gt;/);assert.match(html,/What is &lt;1&gt;\?/);assert.match(html,/repeated ×3/);
assert.doesNotMatch(html,/<1>|<2>|<and>/);
assert.doesNotMatch(html,/answer-change-list"[^>]* open/);
state.runs=[{run_id:'reference'}];html=renderComparison(value);
assert.match(html,/<a href="#runs\/reference\/requests\/old-1">Baseline request old-1<\/a>/);
assert(resultsSections().some(([id,label,parent])=>id==='answer-changes'&&label==='Per-question changes'&&parent==='comparison'));
assert.match(renderResultsJump(),/value="answer-changes"/);
assert.deepEqual(reportRoute('#runs/saved-run/results/answer-changes'),{id:'saved-run',tab:'results',section:'answer-changes'});
assert.equal(renderComparison(value,{scope:'performance'}).match(/id="performance-comparison-answer-changes"/g).length,1);
// Old comparisons without the section render as before.
const plain=report([check('correctness','pass')],{baseline:{run_id:'reference',status:'pass',targets:[{target:'local',comparisons:[]}]}});
state.detail={id:'saved-run',state:'completed',report:plain};
assert.doesNotMatch(renderComparison(plain),/answer-changes/);assert(!resultsSections().some(([id])=>id==='answer-changes'));
""")


def test_answer_changes_page_long_lists_and_label_targets():
    run_render_checks(FIXTURE + r"""
const many=Array.from({length:30},(_,i)=>pair(i));
const value=report([check('correctness','pass')],{manifest:{config:{targets:[{name:'a'},{name:'b'}],checks:['correctness'],limits:{}}},
  baseline:{run_id:'reference',status:'pass',targets:[{target:'gpu <a>',answer_changes:changes(many,[])},{target:'b',comparisons:[]}]}});
state.detail={id:'saved-run',state:'completed',report:value};
let html=renderComparison(value);
assert.match(html,/gpu &lt;a&gt;/);assert.equal((html.match(/data-request=/g)||[]).length,25);
assert.match(html,/data-action="answer-changes-more" data-answer-changes="0:correct_to_incorrect">Show 5 more<\/button>/);
assert.doesNotMatch(html,/<summary>Incorrect → correct/);
runViewState.answerChangePages={'0:correct_to_incorrect':50};html=renderComparison(value);
assert.equal((html.match(/data-request=/g)||[]).length,30);assert.doesNotMatch(html,/answer-changes-more/);
assert.match(html,/answer-change-list" data-answer-list="0:correct_to_incorrect" open/);
""")


def test_show_more_and_summary_link_in_the_rendered_report():
    run_render_checks(FIXTURE + r"""
(async()=>{
const many=Array.from({length:30},(_,i)=>pair(i));
const value=report([check('correctness','pass')],{baseline:{run_id:'reference',status:'pass',targets:[{target:'local',comparisons:[],answer_changes:changes(many,[pair(99,false)])}]},
  comparison_summary:{current_acceptance:'pass',comparison_status:'pass',reference:{name:'Before',run_id:'reference'},reason:'ok',rows:[],total_rows:0,omitted_rows:0,
    answer_changes:{counts:{correct_to_incorrect:30,incorrect_to_correct:1,unchanged_correct:3,unchanged_incorrect:1,unscored:2},unmatched:{baseline:1,current:2},
      text:'Answer changes: 30 correct → incorrect, 1 incorrect → correct, 4 unchanged; 3 unmatched, 2 unscored'}}});
detail(value);chooseReportTab('results');
const summaryLink=$('[data-comparison-summary-section="answer-changes"]');
assert(summaryLink);assert.equal(summaryLink.textContent,'Answer changes: 30 correct → incorrect, 1 incorrect → correct, 4 unchanged; 3 unmatched, 2 unscored');
assert.equal(summaryLink.getAttribute('href'),'#runs/saved-run/results/answer-changes');
const section=$('#results-answer-changes');assert(section);
assert.equal(section.querySelectorAll('[data-request]').length,26);
const links=[...$('#report-sections').querySelectorAll('a')].map(link=>link.dataset.reportSection);
assert(links.includes('answer-changes'));
await listeners.click({target:section.querySelector('[data-action="answer-changes-more"]'),preventDefault(){}});
assert.equal($('#results-answer-changes').querySelectorAll('[data-request]').length,31);
assert.equal($('#results-answer-changes').querySelector('[data-action="answer-changes-more"]'),null);
})()
""", dom=True)
