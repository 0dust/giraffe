"""Answer-change rendering in the browser and standalone run report."""

import json
import subprocess
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest

from giraffe.baselines import save_named_baseline
from giraffe.caps import MAX_SANITIZE_STRING_CHARS
from giraffe.cli_parser import load_report
from giraffe.report_export import render_report_html
from giraffe.reporting import compare_baseline, project_comparison_answer_change_targets, write_report
from giraffe.run_wire import api_report
from giraffe.summary_text import answer_change_lines
from giraffe.web import create_app
from tests.test_answer_change_trials import LABEL, _multi_user, _saved_run
from tests.test_answer_changes import five_of_six, question_spec, recorded, versioned_report
from tests.test_load_observations import record_request_counts
from tests.test_report_export import node
from tests.test_request_prefill_comparison import timed_report
from tests.test_ux_results import run_render_checks
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.realtime(reason="renders the run view in a Node subprocess")


FIXTURE = r"""
const pair=(i,repeats=1)=>({baseline_id:'old-'+i,current_id:'new-'+i,repeats});
const record=(item,target='local')=>({id:item.current_id,target,fixture_id:'fixture <'+item.current_id+'>',
  scenario:'sustained',check_ids:['correctness'],status:'completed',score_message:'Private scoring message'});
const changes=(worse,better,counts={})=>({counts:{correct_to_incorrect:worse.length,incorrect_to_correct:better.length,
  unchanged_correct:4,unchanged_incorrect:0,unscored:0,...counts},scorable:{baseline:6,current:6},
  unchanged_grades:(counts.unchanged_correct??4)+(counts.unchanged_incorrect??0),
  coverage_text:`${worse.length+better.length+(counts.unchanged_correct??4)} matched pairs · 0 unmatched (baseline 0, current 0) · 0 unscored`,
  context_note:'Serving and sampling may differ between runs.',
  unmatched:{baseline:0,current:0,reasons:{}},changes:{correct_to_incorrect:worse,incorrect_to_correct:better},
  method:'Matched by question <and> expected answer.'});
"""


def test_answer_changes_render_counts_and_available_evidence():
    run_render_checks(FIXTURE + r"""
const worse=pair(1,3), better=pair(2);
const value=report([check('correctness','pass')],{requests:[record(worse)],baseline:{run_id:'reference',status:'pass',
  saved_baseline_id:'named-reference',
  targets:[{target:'local',status:'pass',comparisons:[],answer_changes:changes([worse],[better])}]}});
state.detail={id:'saved-run',state:'completed',report:value};state.runs=[];
let html=renderComparison(value);
assert(html.indexOf('id="results-acceptance"')<html.indexOf('id="results-answer-changes"'));
assert.match(html,/Unchanged \(4\)/);
assert.match(html,/6 matched pairs · 0 unmatched \(baseline 0, current 0\) · 0 unscored/);
assert.match(html,/<summary>Correct → incorrect \(1\)<\/summary>/);
assert.match(html,/<summary>Incorrect → correct \(1\)<\/summary>/);
assert.equal(html.match(/Correct → incorrect/g).length,1);
assert.equal(html.match(/Incorrect → correct/g).length,1);
assert.match(html,/Serving and sampling may differ between runs\./);
assert.match(html,/Matched by question &lt;and&gt; expected answer/);
assert.match(html,/data-request="new-1"/);
assert.match(html,/data-baseline-request="new-1"/);
assert.match(html,/fixture &lt;new-1&gt;/);
assert.match(html,/repeated ×3/);
assert.doesNotMatch(html,/#runs\/reference\/requests|data-request="new-2"|Private scoring message|<and>/);
assert.doesNotMatch(html,/answer-change-list"[^>]* open/);
const worseMarkup=html.slice(html.indexOf('<summary>Correct → incorrect'));
assert(worseMarkup.indexOf('>Correct</span>')<worseMarkup.indexOf('>Incorrect</span>'));

assert(resultsSections().some(([id,label,parent])=>id==='answer-changes'&&label==='Per-question changes'&&parent==='comparison'));
assert.match(renderResultsJump(),/value="answer-changes"/);
assert.deepEqual(reportRoute('#runs/saved-run/results/answer-changes'),{id:'saved-run',tab:'results',section:'answer-changes'});
assert.equal(renderComparison(value,{scope:'performance'}).match(/id="performance-comparison-answer-changes"/g).length,1);
value.baseline.targets[0].answer_changes=changes([worse],[],{correct_to_incorrect:3,incorrect_to_correct:2});
html=renderComparison(value);
assert.match(html,/Correct → incorrect \(3, 2 without request evidence\)/);
assert.match(html,/Incorrect → correct \(2\) · Request evidence unavailable/);
const plain=report([], {baseline:{run_id:'reference',status:'pass',targets:[{target:'local'}]}});
state.detail.report=plain;
assert.doesNotMatch(renderComparison(plain),/answer-changes/);
assert(!resultsSections().some(([id])=>id==='answer-changes'));
""")


def test_answer_changes_use_the_verified_request_id_and_safe_fixture_label():
    run_render_checks(FIXTURE + r"""
const worse={...pair(1),fixture_id:'question-[redacted]'};
const value=report([check('correctness','pass')],{requests:[record(worse,'price-$19')],
  baseline:{run_id:'reference',status:'pass',targets:[
    {target:'price-[redacted]',answer_changes:changes([worse],[])},{target:'other'}]}});
state.detail={id:'saved-run',state:'completed',report:value};
const html=renderComparison(value);
assert.match(html,/price-\[redacted\]/);
assert.match(html,/question-\[redacted\]/);
assert.match(html,/data-request="new-1"/);
assert.doesNotMatch(html,/price-\$19|fixture &lt;new-1&gt;/);
""")


@pytest.mark.usefixtures("local_tokenizer")
def test_repeated_questions_show_numeric_user_and_attempt_order(tmp_path, monkeypatch):
    settings = _multi_user("repeated_requests", levels=[12], duration_seconds=.16, warmup_seconds=0)
    settings["concurrency"] = 12
    baseline = run_virtual(monkeypatch, _saved_run(tmp_path, "before", settings))
    current = run_virtual(monkeypatch, _saved_run(tmp_path, "after", settings, mode="wrong", fault_contains=LABEL))
    compared = compare_baseline(current, baseline)
    wire = api_report(compared)
    changed = wire["baseline"]["targets"][0]["answer_changes"]["changes"]["correct_to_incorrect"]
    positions = [(row["user"], row["attempt"]) for row in changed]
    assert positions == sorted(set(positions))
    assert {user for user, _ in positions} == set(range(1, 13))
    assert sum(user == 1 for user, _ in positions) > 1
    assert all(f"User {user} · Attempt {attempt}" in row["phase_label"]
               for row, (user, attempt) in zip(changed, positions, strict=True))

    targets = list(project_comparison_answer_change_targets(compared))
    text = [line for _, line in answer_change_lines(targets, multi=False)]
    examples = [line for line in text if "→ current" in line]
    assert len(examples) == 10
    assert all(row["phase_label"] in line for row, line in zip(changed[:10], examples, strict=True))
    assert f"{len(changed) - 10} more in the --output-format json result." in text

    run_render_checks(r"""
const value=WIRE;
detail(value);
const labels=$$('#results-answer-changes tbody tr').map(row=>row.querySelector('td').textContent);
assert.deepEqual(labels.map(label=>label.match(/User \d+ · Attempt \d+/)?.[0]),LABELS);
""".replace("WIRE", json.dumps(wire)).replace("LABELS", json.dumps(
        [f"User {user} · Attempt {attempt}" for user, attempt in positions[:25]]
    )), dom=True)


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
assert.equal(section.textContent.match(/Serving and sampling may differ between runs\./g).length,1);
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


@pytest.mark.parametrize("dismiss", ["button", "escape"])
def test_baseline_dialog_preserves_page_and_focus_and_uses_separate_evidence(dismiss):
    run_render_checks(FIXTURE + r"""
(async()=>{
const worse=Array.from({length:26},(_,i)=>pair(i));
const chosen=worse.at(-1), id=chosen.current_id;
const current={...record(chosen),score:false,output:'Current bad answer'};
const reference={...record(chosen),score:true,output:'Historical good answer'};
const calls=[];
const value=report([check('correctness','pass')],{requests_compact:true,requests:worse.map(item=>record(item)),
  baseline:{run_id:'reference',status:'pass',targets:[{target:'local',answer_changes:changes(worse,[])}]}});
detail(value);
location.hash='#runs/saved-run/results/answer-changes';
let available=true;
api=async path=>{
  calls.push(path.split('?')[0]);
  if(path===`/api/runs/saved-run/requests/${id}`)return current;
  if(path.startsWith(`/api/runs/saved-run/requests/${id}/baseline?reference=`)&&available)return {record:reference,retention:'all'};
  throw Error('unexpected detail');
};
const section=$('#results-answer-changes'),list=section.querySelector('.answer-change-list');
list.open=true;
const click=target=>listeners.click({target,preventDefault(){}});
await click(list.querySelector('[data-answer-change-step="1"]'));
const row=list.querySelector('tbody tr'),dialog=$('#request-dialog');
const button=row.querySelector('[data-baseline-request]'),currentButton=row.querySelector('[data-request]');
currentButton.focus({preventScroll:true});
await click(currentButton);
assert.match(dialog.textContent,/Incorrect answer/);
await click(dialog.querySelector('[data-action="close-dialog"]'));
button.focus({preventScroll:true});
await click(button);
assert(dialog.open);
assert.match(dialog.textContent,/Historical good answer/);
assert.match(dialog.textContent,/Correct answer/);
assert.doesNotMatch(dialog.textContent,/Current bad answer/);
assert.deepEqual(calls.map(path=>path.split('/').at(-1)),[id,'baseline']);
if(DISMISS==='escape')listeners.cancel({target:dialog,preventDefault(){}});
else await click(dialog.querySelector('[data-action="close-dialog"]'));
assert.equal(dialog.open,false);
assert.equal(document.activeElement,button);
assert.equal(location.hash,'#runs/saved-run/results/answer-changes');
assert.equal(list.querySelector('tbody tr'),row);
assert(list.open);

available=false;
await click(button);
assert(dialog.open);
assert.match(dialog.textContent,/Baseline request evidence is unavailable/);
assert.doesNotMatch(dialog.textContent,/Historical good answer|unexpected detail/);
})()
""".replace("DISMISS", json.dumps(dismiss)), dom=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["history", "snapshot", "launch-metadata"])
async def test_historical_request_requires_the_saved_reference_and_verified_pair(tmp_path, source):
    runs = tmp_path / "runs"
    current, baseline = five_of_six("current", 1), five_of_six("source", 0)
    for report in (current, baseline):
        report.manifest["config"]["retention"] = "all"
        report.requests[0].id = "shared-id"
        report.requests[1].id = "archived request:25"
    current.requests[1].id = "current request:25"
    original = write_report(baseline, runs / "original")
    comparison = compare_baseline(current, baseline)
    named = source != "history"
    snapshot_id = save_named_baseline(runs, original, "Known")["id"] if named else None
    if source == "snapshot":
        comparison.baseline["saved_baseline_id"] = snapshot_id
    write_report(comparison, runs / "current")
    if source == "launch-metadata":
        (runs / "current" / ".web.json").write_text(json.dumps({"baseline_id": snapshot_id}))
    app = create_app(runs, token="testing")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8787",
                                 headers={"X-Giraffe-Token": "testing"}) as client:
        loss = "/api/runs/current/requests/current%20request%3A25/baseline"
        gain = "/api/runs/current/requests/shared-id/baseline"
        reference = [snapshot_id, baseline.run_id, baseline.started_at,
                     baseline.finished_at, "correct_to_incorrect"]
        response = await client.get(loss, params={"reference": json.dumps(reference)})
        assert response.json()["record"]["id"] == "archived request:25"
        reference[-1] = "incorrect_to_correct"
        assert (await client.get(loss, params={"reference": json.dumps(reference)})).status_code == 404
        assert (await client.get(gain)).json()["record"]["score"] is False
        assert (await client.get("/api/runs/current/requests/shared-id")).json()["score"] is True
        assert (await client.get("/api/runs/current/requests/current-4/baseline")).status_code == 404

        forged = comparison.model_copy(deep=True)
        target = forged.baseline["targets"][0]["answer_changes"]["changes"]
        lost = target["correct_to_incorrect"][0]
        lost["baseline_id"] = baseline.requests[2].id
        write_report(forged, runs / "current")
        assert (await client.get(loss)).status_code == 404
        write_report(comparison, runs / "current")

        write_report(baseline, runs / "duplicate")
        assert (await client.get(loss)).status_code == (200 if named else 404)
        (runs / "duplicate").rename(tmp_path / "duplicate")
        (runs / "original").rename(tmp_path / "removed")
        assert (await client.get(loss)).status_code == (200 if named else 404)
        (tmp_path / "removed").rename(runs / "original")

        changed = baseline.model_copy(deep=True)
        changed.requests.append(changed.requests[1])
        write_report(changed, runs / "original")
        if named:
            save_named_baseline(runs, original, "Known", replace=True)
        assert (await client.get(loss)).status_code == 404
        changed.requests.pop()
        changed.started_at = "2020-01-01T00:00:00Z"
        write_report(changed, runs / "original")
        if named:
            save_named_baseline(runs, original, "Known", replace=True)
        assert (await client.get(loss)).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True])
async def test_retained_links_use_request_ids_when_display_labels_collide(tmp_path, named):
    names = ["shop-$north", "shop-$south"]
    fixtures = ["price-$19", "x" * (MAX_SANITIZE_STRING_CHARS + 1)]
    baseline, current = versioned_report("before"), versioned_report("after")
    for report, output in ((baseline, "OK"), (current, "No")):
        config = report.manifest["config"]
        template = config["targets"][0]
        config.update(checks=["correctness"], retention="all",
                      targets=[{**template, "name": name} for name in names])
        report.requests = [
            recorded(report.run_id, index, question_spec("Say OK", "OK", fixture_id=fixture), output, target=name)
            for index, (name, fixture) in enumerate(zip(names, fixtures, strict=True))
        ]
    current.requests[0].id = "after #1: east?%42"
    source = write_report(baseline, tmp_path / "source")
    directory = tmp_path / "current"
    write_report(current if named else compare_baseline(current, load_report(source)), directory)
    transport = httpx.ASGITransport(app=create_app(tmp_path, token="testing"))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8787",
                                 headers={"X-Giraffe-Token": "testing"}) as client:
        if named:
            snapshot = save_named_baseline(tmp_path, source, "Reference")
            result = await client.post("/api/runs/current/compare", json={"baseline_id": snapshot["id"]})
            assert result.status_code == 200
        saved = load_report(directory / "report.json")
        result = await client.get("/api/runs/current")
        comparison = result.json()["report"]["baseline"]
        targets = comparison["targets"]
        assert [target["target"] for target in targets] == ["shop-[redacted]"] * 2
        rows = [target["answer_changes"]["changes"]["correct_to_incorrect"][0] for target in targets]
        assert [row["fixture_id"] for row in rows] == ["price-[redacted]", fixtures[1][:-1]]
        reference = [comparison.get("saved_baseline_id"), baseline.run_id, baseline.started_at,
                     baseline.finished_at, "correct_to_incorrect"]
        params = {"reference": json.dumps(reference)}
        for index, row in enumerate(rows):
            path = f"/api/runs/current/requests/{quote(row['current_id'], safe='')}"
            assert (await client.get(path)).json()["output"] == "No"
            old = (await client.get(f"{path}/baseline", params=params)).json()["record"]
            assert (old["id"], old["output"]) == (f"before-{index}", "OK")
            assert (old["target"], old["fixture_id"]) == ("shop-[redacted]", row["fixture_id"])

        path = f"/api/runs/current/requests/{quote(rows[0]['current_id'], safe='')}/baseline"
        for damage in ("target", "fixture", "duplicate"):
            forged = saved.model_copy(deep=True)
            left, right = forged.baseline["targets"]
            changes = left["answer_changes"]["changes"]["correct_to_incorrect"]
            if damage == "target":
                forged.baseline["targets"] = [right, left]
            elif damage == "fixture":
                changes[0]["fixture_id"] = "other question"
            else:
                changes.append(changes[0])
            write_report(forged, directory)
            assert (await client.get(path, params=params)).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True])
async def test_redacted_target_preserves_matched_timing_in_request_dialog(tmp_path, named):
    baseline, current = timed_report("before"), timed_report("after", latency=90)
    target = "shop-$north"
    for run in (baseline, current):
        run.manifest["config"]["targets"][0]["name"] = target
        run.requests[0].target = run.checks[0].target = target
        record_request_counts(run)
    current.requests[0].prefill.duration_ms = 8.25
    source = write_report(baseline, tmp_path / "source")
    directory = tmp_path / "current"
    write_report(current if named else compare_baseline(current, load_report(source)), directory)
    transport = httpx.ASGITransport(app=create_app(tmp_path, token="testing"))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8787",
                                 headers={"X-Giraffe-Token": "testing"}) as client:
        if named:
            snapshot = save_named_baseline(tmp_path, source, "Reference")
            result = await client.post("/api/runs/current/compare", json={"baseline_id": snapshot["id"]})
            assert result.status_code == 200
        report = (await client.get("/api/runs/current")).json()["report"]
        response = await client.get("/api/runs/current/requests/after-0")
        request = response.json()

    entry, = report["baseline"]["targets"]
    assert entry["target"] == "shop-[redacted]"
    row, = entry["request_timings"]
    assert row["request_id"] == "after-0"
    run_render_checks(r"""
(async()=>{
const value=WIRE;
detail(value);
api=async()=>(REQUEST);
const button=$('#baseline-content .request-timing-comparison [data-request]');
assert(button);
await listeners.click({target:button,preventDefault(){}});
const dialog=$('#request-dialog');
assert.match(dialog.textContent,/50 ms → 45 ms \(-5 ms\)/);
assert.match(dialog.textContent,/2\.5 ms → 8\.25 ms \(\+5\.75 ms\)/);
})()
""".replace("WIRE", json.dumps(report)).replace("REQUEST", json.dumps(request)), dom=True)


def test_baseline_only_target_adds_coverage_without_a_comparison_verdict():
    run_render_checks(FIXTURE + r"""
const removed=changes([],[],{unchanged_correct:0});
removed.scorable={baseline:3,current:0};
removed.unmatched={baseline:3,current:0,reasons:{only_in_one_run:{baseline:3,current:0}}};
removed.coverage_text='0 matched pairs · 3 unmatched (baseline 3, current 0) · 0 unscored';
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
    current, baseline = versioned_report("current"), versioned_report("baseline")
    repeated = question_spec("Say OK", "OK", fixture_id="example.fixture")
    second = question_spec("Say Yes", "Yes", fixture_id="second.fixture")
    for value, prefix, outputs in [(baseline, "before", ("OK", "OK", "Yes")), (current, "after", ("No", "OK", "No"))]:
        value.manifest["config"].update(checks=["correctness"], retention="all")
        value.requests = [
            recorded(prefix, index, spec, output)
            for index, (spec, output) in enumerate(zip((repeated, repeated, second), outputs, strict=True))
        ]
    for index, request in enumerate(baseline.requests):
        request.id = f"{index:032x}"
    targets = baseline.manifest["config"]["targets"]
    targets.append({**targets[0], "name": "removed"})
    baseline.requests.extend([
        request.model_copy(update={"target": "removed", "id": f"removed-{index}"})
        for index, request in enumerate(baseline.requests[:])
    ])
    value = compare_baseline(current, baseline)
    # Keep aggregate counts when a saved request no longer supports its link.
    value.requests[2].evaluation = None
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
assert.match(section.querySelector('tbody').textContent,/Baseline request 0{31}[01]/);
assert.equal(section.querySelector('[data-baseline-request]'),null);
assert.match(section.textContent,/removed · Baseline only/);
assert.match(section.textContent,/No comparable grades/);
assert.match(section.textContent,/Serving and sampling may differ between runs/);
assert.doesNotMatch(section.textContent,/Delivery differed|local drops|Serving context|Output cap|prepared request/i);
assert.match(section.querySelector('tbody tr').textContent,/Answer correctness/);
assert.match(section.textContent,/representative requests/);
assert.match(section.textContent,/0 matched pairs · 3 unmatched \\(baseline 3, current 0\\)/);
assert.equal(section.querySelector('a[href]'),null);
assert.equal(section.querySelector('[data-request="after-2"]'),null);
assert.match(section.textContent,/2, 1 without request evidence/);
assert.match(page.$('[data-comparison-summary-section="answer-changes"]').textContent,/2 correct → incorrect/);
const button=section.querySelector('[data-request="after-0"]');
assert(button);
button.closest('details').open=true;
await page.fire('click',button);
assert(page.$('#request-dialog').open);
assert.match(page.$('#request-dialog').textContent,/Incorrect answer/);
""" % (json.dumps(harness), json.dumps(str(path)))
    result = subprocess.run([node(), "--input-type=module", "-"], input=script, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
