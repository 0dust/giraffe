"""Content carried over from the old HTML report into the shared run view (UI and export)."""

import pytest

from tests.test_ux_results import run_render_checks


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_coverage_limits_line_lists_each_warning_in_its_popover():
    run_render_checks(r'''
const warnings=['Other traffic on the target is unknown.','Backend/replica identity is unverified.'];
detail(report([check('access','pass')],{warnings}));
const line=document.querySelector('.coverage-limits');assert(line);
assert.match(line.textContent,/^Coverage limits · 2/);
const help=document.querySelector('#field-coverage_limits-help');assert(help);
for(const warning of warnings)assert(help.textContent.includes(warning));
assert.equal(help.querySelectorAll('p').length,2);
// The heading's endpoint line comes first.
const lines=[...document.querySelectorAll('.result-heading .hint')];
assert(lines.findIndex(node=>node===line)>lines.findIndex(node=>node.textContent.includes('http://localhost:8000/v1')));
detail(report([check('access','pass')],{warnings:[]}));
assert.equal(document.querySelector('.coverage-limits'),null);
''', dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_answered_by_is_the_first_row_under_each_target_in_the_deployment_card():
    run_render_checks(r'''
const coverage=[{target:'alpha',observed_models:['m-1','m-2'],observed_backend_ids:['b-7'],other_replicas:'unverified'},
                {target:'beta',observed_models:[],observed_backend_ids:[],other_replicas:'unverified'}];
const targets={alpha:{deployment:{}},beta:{deployment:{}}};
const saved=report([check('access','pass')],{observations:{replica_coverage:coverage,targets}});
saved.manifest.config.targets=[{name:'alpha',model:'m',url:'http://a/v1'},{name:'beta',model:'m',url:'http://b/v1'}];
state.detail={id:'saved-run',state:'completed',report:saved};
const html=renderConfig(saved);document.querySelector('#main').innerHTML=html;
const card=[...document.querySelectorAll('.panel')].find(panel=>panel.textContent.includes('Deployment and serving observations'));
const rows=[...card.querySelectorAll('.deployment-answered-by')];
assert.equal(rows.length,2);
const before=row=>row.parentNode.childNodes[row.parentNode.childNodes.indexOf(row)-1];
for(const row of rows)assert.equal(before(row).tagName,'H3');
assert.equal(before(rows[0]).textContent,'alpha');assert.equal(before(rows[1]).textContent,'beta');
assert.equal(rows[0].textContent,'Answered by m-1, m-2 · backend b-7 · other replicas unverified');
assert.equal(rows[0].querySelectorAll('.mono').length,2);assert.equal(rows[0].querySelector('.hint').textContent,'· other replicas unverified');
assert.equal(rows[1].textContent,'Answered by Not reported by the server');
// Recorded configuration keeps exactly its earlier markup.
assert.match(html,/<h2>Recorded configuration<\/h2><div class="actions"><span class="hint">Suite [^<]*<\/span><a class="text-button" href="[^"]*config.json" download>Download config<\/a><\/div><\/div><pre class="config-display">/);
document.querySelector('#main').innerHTML=renderConfig(report([check('access','pass')],{observations:{targets:{local:{}}}}));
assert.equal(document.querySelector('.deployment-answered-by').textContent,'Answered by Not reported by the server');
''', dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_target_stopped_reasons_appear_in_guidance_details():
    run_render_checks(r'''
const saved=report([check('access','fail')],{overall:'fail',abort_reason:'Run limit reached',
  observations:{target_abort_reasons:{alpha:'Endpoint stopped answering',beta:'Run limit reached'}}});
detail(saved);
const details=document.querySelector('.finding-reason');assert(details);
assert(details.textContent.includes('Target stopped: alpha — Endpoint stopped answering'));
// A target reason equal to the run's stop reason is said once.
assert(!details.textContent.includes('Target stopped: beta'));
detail(report([check('access','fail')],{overall:'fail'}));
assert(!document.querySelector('#main').textContent.includes('Target stopped'));
''', dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_by_scenario_table_uses_the_percentile_table_layout_and_one_column_per_value():
    run_render_checks(r'''
const rows=[{target:'alpha',scenario:'initial',label:'First request',requests:1,valid:1,errors:0,timeouts:0,cancelled:0,latency_p50_ms:112.4,latency_p95_ms:112.4,first_output_p50_ms:70.6,generation_pace_p50:null,generation_pace_samples:0,end_to_end_p50:null,scored_correct:1,scored:1},
            {target:'beta',scenario:'warm',label:'Warm-up',requests:1206,valid:5,errors:1,timeouts:2,cancelled:0,latency_p50_ms:117.1,latency_p95_ms:2207.1,first_output_p50_ms:14.8,generation_pace_p50:112.6,generation_pace_samples:4,end_to_end_p50:100.1,scored_correct:4,scored:6},
            {target:'beta',scenario:'cold',label:'Cold',requests:2,valid:2,errors:0,timeouts:0,cancelled:0,latency_p50_ms:50,latency_p95_ms:60,first_output_p50_ms:null,generation_pace_p50:30,generation_pace_samples:2,end_to_end_p50:20,scored_correct:0,scored:0}];
const saved=report([check('access','pass')],{scenario_measurements:rows});
state.detail={id:'saved-run',state:'completed',report:saved};runViewState.reportView.tab='performance';
document.querySelector('#main').innerHTML=renderPerformance();
const section=document.querySelector('#performance-scenarios');assert(section);
// The explanation is in the heading's info button, not a caption.
assert.equal(section.querySelector('.performance-section-head').childNodes.map(node=>node.tagName).join(),'H2');
// Other sections keep their caption paragraph exactly as before.
assert.equal(document.querySelector('#performance-timing .performance-section-head').childNodes.map(node=>node.tagName).join(),'H2,P');
assert.match(section.querySelector('#field-performance_scenarios-help').textContent,/across the whole run, not the selected window\. Generation pace is estimated from streamed chunks/);
const scroll=section.querySelector('.performance-distribution-scroll.performance-scenario-table');assert(scroll);
const heads=JSON.stringify([...scroll.querySelectorAll('thead th')].map(node=>[node.childNodes[0].textContent,node.querySelector('small')?.textContent||'']));
assert.equal(heads,JSON.stringify([['Scenario',''],['Requests',''],['Valid',''],['Errors',''],['Timeouts',''],['Cancelled',''],['Latency p50','ms'],['Latency p95','ms'],['First output p50','ms'],['Generation pace p50','tok/s · estimate'],['End-to-end p50','tok/s'],['Correct','']]));
const cells=[...scroll.querySelectorAll('tbody tr')].map(row=>JSON.stringify([...row.childNodes].map(node=>node.textContent)));
assert.equal(cells[0],JSON.stringify(['First requestalpha','1','1','0','0','0','112.4','112.4','70.6','—','—','1 / 1']));
assert.equal(cells[1],JSON.stringify(['Warm-upbeta','1,206','5','1','2','0','117.1','2,207.1','14.8','112.6 n=4','100.1','4 / 6']));
assert.equal(JSON.stringify(JSON.parse(cells[2]).slice(8)),JSON.stringify(['—','30','20','—']));
assert.equal(scroll.querySelector('tbody th small').textContent,'alpha');
// One target: no target line.
state.detail.report={...saved,scenario_measurements:[rows[0]]};document.querySelector('#main').innerHTML=renderPerformance();
assert.equal(document.querySelector('#performance-scenarios tbody th').textContent,'First request');
state.detail.report={...saved,scenario_measurements:undefined};document.querySelector('#main').innerHTML=renderPerformance();
assert.match(document.querySelector('#performance-scenarios').textContent,/No measurements available/);
''', dom=True)


def test_by_scenario_table_css_keeps_numbers_unwrapped_and_headers_in_view():
    from pathlib import Path
    css = (Path(__file__).parents[1] / "src/giraffe/static/styles.css").read_text()
    for rule in (".performance-scenario-table td { text-align:right; white-space:nowrap; }",
                 ".performance-scenario-table thead th { position:sticky; top:0;",
                 ".performance-scenario-table tbody th { position:sticky; left:0;"):
        assert rule in css


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_comparison_scope_names_each_part_once_and_targets_only_on_multi_target_runs():
    run_render_checks(r'''
const row=(target,label)=>({target,comparisons:[{metric:'latency_ms',check:'correctness',scenario:'correctness',scenario_label:label,baseline:100,current:130,status:'fail',worsening:30}]});
const summaryRow={label:'Full response time',status:'fail',verdict:'Regression detected',scope:'Answer correctness',other_scopes:2,baseline:'100 ms',current:'130 ms',change:'+30%',reason:'',samples:'',evidence_section:'timing',evidence_id:null};
const single=report([check('correctness','pass')],{baseline:{run_id:'old',status:'fail',targets:[row('local','Answer correctness')]},
  comparison_summary:{current_acceptance:'pass',comparison_status:'fail',reference:{name:'Old'},reason:'',rows:[summaryRow],total_rows:3,omitted_rows:0}});
detail(single);
assert.equal(document.querySelector('.comparison-summary-scope').textContent,'Answer correctness · same result in 2 other scopes');
assert.equal(document.querySelector('.comparison-group-heading').textContent,'Answer correctness');
const multi=report([check('correctness','pass')],{baseline:{run_id:'old',status:'fail',targets:[row('alpha','Warm-up'),row('beta','Warm-up')]}});
multi.manifest.config.targets=[{name:'alpha',model:'m',url:'http://a'},{name:'beta',model:'m',url:'http://b'}];
detail(multi);
assert.deepEqual([...document.querySelectorAll('.comparison-group-heading')].map(node=>node.textContent).join('|'),
  'alpha · Answer correctness · Warm-up|beta · Answer correctness · Warm-up');
''', dom=True)
