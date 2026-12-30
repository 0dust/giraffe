"""Answer changes in the terminal, CI summary, browser and portable report."""

import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

import pytest

from giraffe.answer_changes import METHOD
from giraffe.baselines import save_named_baseline
from giraffe.cli import main
from giraffe.report_export import export_payload, render_report_html
from giraffe.reporting import compare_baseline, write_comparison_report, write_report
from giraffe.run_wire import api_report, public_request_record
from tests.answer_change_runs import (
    LABEL, answer, five_of_six, graded, questions, reloaded, saved_pair, unmatched, versioned_report,
)
from tests.test_answer_change_traffic import multi_user
from tests.test_report_export import node
from tests.test_ux_results import run_render_checks
from tests.test_web import browser

CONDITION = {"id": "pack_loaded", "check": "correctness", "label": "Loaded pass", "purpose": "Answer under load.",
             "parameters": {"concurrency": 4, "same_prompt": False}}
PRIVATE = ("Private", "question_version", "response_constraints_sha256", "answer_checked", "answer_occurrence")


def cli(capsys, *args):
    code = main([str(arg) for arg in args])
    return code, capsys.readouterr().out


def add_target(report, name, records=()):
    targets = report.manifest["config"]["targets"]
    targets.append({**targets[0], "name": name})
    report.requests += [record.model_copy(update={"id": f"{name}-{index}", "target": name})
                        for index, record in enumerate(records)]


def test_compare_prints_and_exports_the_changed_questions(tmp_path, capsys):
    current = write_report(graded("current", "11", "00", "10"), tmp_path / "current")
    baseline = write_report(graded("baseline", "00", "11", "01"), tmp_path / "baseline")
    before = {path: path.read_bytes() for path in (current, baseline)}
    code, text = cli(capsys, "compare", current, "--baseline", baseline)
    text = " ".join(text.split())
    assert "Answer changes · 1 question correct → incorrect, 1 incorrect → correct, 0 unchanged, 1 mixed" in text
    assert "Too few changed questions to rule out random variation." in text
    assert "6 paired attempts · 0 unmatched (baseline 0, current 0) · 0 unscored" in text
    assert "answer attempts" not in text
    assert "correct → incorrect · question-1 · 2/2 → 0/2 correct · " in text
    assert "baseline baseline-1-0 → current current-1-0" in text
    assert "Token comparison at temperature 0" in text  # A separate section, shown beside the answer changes.
    assert "Private" not in text

    json_code, payload = cli(capsys, "compare", current, "--baseline", baseline, "--output-format", "json")
    assert json_code == code and not any(name in payload for name in PRIVATE)
    payload = json.loads(payload)
    assert list(payload["token_comparison"]) == ["local"]
    target, = payload["answer_changes"]
    lost, = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert (target["target"], target["baseline_only"], lost["fixture_id"]) == ("local", False, "question-1")
    assert lost["baseline"] == {"correct": 2, "total": 2} and lost["current"] == {"correct": 0, "total": 2}
    assert [attempt["current_id"] for attempt in lost["attempts"]] == ["current-1-0", "current-1-1"]
    assert payload["comparison"]["answer_changes"]["counts"] == target["answer_changes"]["counts"]
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("older", ["baseline", "current"])
def test_every_view_names_the_older_run_to_repeat(tmp_path, capsys, older):
    reports = {"baseline": five_of_six("baseline", 0), "current": five_of_six("current", 1)}
    del reports[older].manifest["grading_versions"]
    for record in reports[older].requests:
        record.question_version = record.response_constraints_sha256 = None
    paths = {side: write_report(report, tmp_path / side) for side, report in reports.items()}
    guidance = f"Rerun the {older} target with this Giraffe version to record question and grading identity."
    _, text = cli(capsys, "compare", paths["current"], "--baseline", paths["baseline"])
    assert "Answer changes · No comparable grades" in text and guidance in " ".join(text.split())
    wire = api_report(compare_baseline(reports["current"], reports["baseline"]))
    for changes in (wire["baseline"]["targets"][0]["answer_changes"], wire["comparison_summary"]["answer_changes"]):
        assert changes["coverage_rerun"] == guidance and changes["comparable"] is False
        assert changes["coverage"] == {"baseline": "known", "current": "known"}


def test_incomplete_evidence_is_shown_as_unavailable_coverage():
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    current.observations["request_counts"] = {"complete": False, "available": False}
    changes = compare_baseline(current, baseline)
    summary = api_report(changes)["comparison_summary"]["answer_changes"]
    assert "0 recorded unmatched" in summary["coverage_text"]
    assert summary["candidate_text"] == "Baseline 6 answer attempts · Current coverage unavailable"
    assert summary["coverage_rerun"].endswith("to record answer-attempt coverage.")


def test_summaries_stay_short_and_compare_lists_ten_questions(tmp_path, capsys):
    before = ["1"] * 100 + ["0"] * 100
    current, baseline = graded("current", *before[::-1]), graded("baseline", *before)
    paths = [write_report(report, tmp_path / report.run_id) for report in (current, baseline)]
    compared = write_report(compare_baseline(current, baseline), tmp_path / "compared")
    markdown = tmp_path / "summary.md"
    headline = "Answer changes · 100 questions correct → incorrect, 100 incorrect → correct, 0 unchanged"
    _, terminal = cli(capsys, "report", compared, "--summary-md", markdown)
    for text in (terminal, markdown.read_text()):
        assert headline in " ".join(text.split()) and "question-" not in text
    assert f"Answer change details: {compared.resolve()}" in markdown.read_text()

    args = ["compare", paths[0], "--baseline", paths[1]]
    _, text = cli(capsys, *args)
    assert text.count("  correct → incorrect · question-") == text.count("  incorrect → correct · question-") == 10
    assert text.count("90 more in the --output-format json result.") == 2
    assert "Random variation could explain this split (100 lost, 100 gained)." in text
    _, payload = cli(capsys, *args, "--output-format", "json")
    changes = json.loads(payload)["answer_changes"][0]["answer_changes"]["changes"]
    assert [len(rows) for rows in changes.values()] == [100, 100, 0]


def test_a_target_only_in_the_baseline_adds_coverage_without_a_verdict(tmp_path, capsys):
    current, baseline = (graded(run_id, *"111") for run_id in ("current", "baseline"))
    control = compare_baseline(current, baseline)
    add_target(baseline, "removed", baseline.requests[:])
    compared = compare_baseline(current, baseline)
    assert (compared.checks, compared.overall) == (control.checks, control.overall)
    assert compared.baseline["targets"] == control.baseline["targets"]

    saved = reloaded(compared, tmp_path / "compared")
    wire = api_report(saved)
    removed, = wire["baseline"]["baseline_only_answer_changes"]
    assert removed["target"] == "removed" and unmatched(removed["answer_changes"]) == (3, 0)
    summary = wire["comparison_summary"]["answer_changes"]
    assert questions(summary) == (0, 0, 0, 3, 0) and unmatched(summary) == (3, 0)
    exported = export_payload(saved, tmp_path / "compared", source_sha256="a" * 64)["detail"]["report"]
    assert exported["baseline"] == wire["baseline"]

    paths = [write_report(report, tmp_path / report.run_id) for report in (current, baseline)]
    _, text = cli(capsys, "compare", paths[0], "--baseline", paths[1])
    assert "No matching attempt in the other run · baseline 3, current 0" in text
    assert "removed · Baseline only · Answer changes · No comparable grades" in text


@pytest.mark.parametrize("web_save", [False, True])
def test_public_payloads_hide_identity_and_sanitize_names(tmp_path, capsys, web_save):
    names = ["shop-$north", "shop-$south"]
    reports = []
    for run_id, correct in (("current", False), ("baseline", True)):
        records = [answer(run_id, 0, correct, fixture_id="line one\nline two\x1b[31m"),
                   answer(run_id, 1, correct, fixture_id="price-$19")]
        report = versioned_report(run_id, records)
        report.manifest["config"]["targets"][0]["name"] = names[0]
        for record in records:
            record.target = names[0]
        add_target(report, names[1], records)
        reports.append(report)
    current, baseline = reports
    add_target(baseline, "shop-$gone", baseline.requests[:1])
    paths = [write_report(report, tmp_path / report.run_id) for report in reports]
    compared = compare_baseline(current, baseline)
    if web_save:
        write_comparison_report(compared, tmp_path / "current", max_run_storage=0)
        saved_path = paths[0]
    else:
        saved_path = write_report(compared, tmp_path / "compared")
    saved = reloaded(compared, tmp_path / "copy")
    markdown, html = tmp_path / "summary.md", tmp_path / "report.html"
    html.write_text(render_report_html(saved, tmp_path, source_sha256="0" * 64, report_path=saved_path))
    wire = json.dumps(api_report(saved)["baseline"], ensure_ascii=False)
    stored = json.dumps(json.loads(saved_path.read_text())["baseline"], ensure_ascii=False)
    _, summary = cli(capsys, "report", saved_path, "--summary-md", markdown)
    _, text = cli(capsys, "compare", paths[0], "--baseline", paths[1])
    # The verdict above and the token comparison below name targets as configured.
    text = text[text.index("shop-[redacted] · Answer changes"):text.index("\nToken comparison at temperature 0")]
    for output in (wire, stored, html.read_text(), text):
        assert not any(raw in output for raw in ("$north", "$south", "$gone", "$19", "\x1b"))
    for output in (summary, markdown.read_text()):
        assert "Answer changes · 4 questions correct → incorrect" in output
        assert not any(raw in output for raw in ("line one", "price-", "$gone", "\x1b"))
    for output in (wire, html.read_text(), json.dumps(public_request_record(saved.requests[0]))):
        assert not any(name in output for name in PRIVATE[1:])
    assert "Private" not in wire + stored + text
    assert text.count("correct → incorrect · price-[redacted]") == 2
    assert text.count("correct → incorrect · line one line two") == 2


@pytest.mark.realtime(reason="runs the in-process web app")
@pytest.mark.parametrize("source", ["history", "snapshot", "launch-metadata"])
async def test_baseline_evidence_comes_only_from_the_compared_run(tmp_path, source):
    current, baseline = five_of_six("current", 1), five_of_six("source", 0)
    baseline.requests[1].id, baseline.requests[1].condition_id = "archived request:25", CONDITION["id"]
    rows = [{"target": "local", "condition": condition, "planned": 12, "started": 12, "reason": "Private reason"}
            for condition in (CONDITION, {**CONDITION, "id": "other"})]
    baseline.observations["targets"] = {"local": {"conditions": rows}, "other": {"conditions": rows}}
    original = write_report(baseline, tmp_path / "original")
    comparison = compare_baseline(current, baseline)
    named = source != "history"
    snapshot = save_named_baseline(tmp_path, original, "Known")["id"] if named else None
    if source == "snapshot":
        comparison.baseline["saved_baseline_id"] = snapshot
    write_report(comparison, tmp_path / "current")
    if source == "launch-metadata":
        (tmp_path / "current" / ".web.json").write_text(json.dumps({"baseline_id": snapshot}))
    async with browser(tmp_path) as client:
        async def fetch(request_id, run="current"):
            return await client.get(f"/api/runs/{run}/baseline-requests/{quote(request_id, safe='')}")

        result = (await fetch("archived request:25")).json()
        assert result["record"]["id"] == "archived request:25" and result["record"]["score"] is True
        assert result["retention"] == "none"
        assert result["conditions"] == [{"condition": CONDITION, "planned": 12, "started": 12}]
        assert not any(name in result["record"] for name in PRIVATE)
        assert (await fetch("unknown")).status_code == 404
        assert (await fetch("current-1-0")).status_code == 404
        assert (await fetch("archived request:25", "original")).status_code == 404

        # Two saved runs with the recorded ID leave no way to tell which was compared.
        write_report(baseline, tmp_path / "duplicate")
        assert (await fetch("archived request:25")).status_code == (200 if named else 404)
        shutil.rmtree(tmp_path / "duplicate")

        replacement = five_of_six("another-run", 0)
        replacement.requests[1].id = "archived request:25"
        other = write_report(replacement, tmp_path / "other")
        if named:
            save_named_baseline(tmp_path, other, "Known", replace=True)
            assert (await fetch("archived request:25")).json()["record"]["score"] is True
            shutil.rmtree(tmp_path / ".baselines" / snapshot)
            assert (await fetch("archived request:25")).status_code == 200
        shutil.rmtree(tmp_path / "original")
        assert (await fetch("archived request:25")).status_code == 404


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_attempts_are_listed_in_user_and_attempt_order(tmp_path, monkeypatch):
    settings = multi_user("repeated_requests", 12, levels=[12], duration_seconds=.16)
    baseline, current = saved_pair(tmp_path, monkeypatch, fault_contains=LABEL, baseline=settings)
    wire = api_report(compare_baseline(current, baseline))
    question, = wire["baseline"]["targets"][0]["answer_changes"]["changes"]["correct_to_incorrect"]
    records = {row.id: row.workload for row in current.requests}
    positions = [(int(records[attempt["current_id"]]["user_id"].rpartition("-")[2]),
                  records[attempt["current_id"]]["request_sequence"]) for attempt in question["attempts"]]
    assert positions == sorted(positions) and positions[-1][0] == 12
    labels = [f"User {user} · Attempt {attempt}" for user, attempt in positions]
    assert all(attempt["label"].endswith(label) for attempt, label in zip(question["attempts"], labels, strict=True))
    run_render_checks("detail(" + json.dumps(wire) + r""");
const cells=$$('#results-answer-changes tbody tr').map(row=>row.querySelector('td').textContent);
assert.deepEqual(cells.map(text=>text.match(/User \d+ · Attempt \d+/)[0]),""" + json.dumps(labels[:25]) + ");", dom=True)


def comparison(before, after, removed=()):
    """What the browser receives for one compared target."""
    current, baseline = graded("new", *after), graded("old", *before)
    if removed:
        add_target(baseline, "secondary <test>", graded("gone", *removed).requests)
    return api_report(compare_baseline(current, baseline))


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_browser_shows_questions_fractions_chance_and_coverage():
    run_render_checks("const value=" + json.dumps(comparison(["11", "0", "10", "1"], ["10", "1", "01", "1"], ["1"] * 3)) + r""";
detail(value);
const html=renderComparison(value),section=$('#results-answer-changes');
assert(html.indexOf('id="results-acceptance"')<html.indexOf('id="results-answer-changes"'));
const [local,removed]=section.querySelectorAll('.answer-change-target');
assert.match(local.textContent,/Unchanged \(1\)/);
assert.match(local.textContent,/Too few changed questions to rule out random variation\./);
assert.match(local.textContent,/6 paired attempts · 0 unmatched \(baseline 0, current 0\) · 0 unscored/);
const lists=local.querySelectorAll('.answer-change-list');
assert.equal(lists.map(list=>list.querySelector('summary').textContent).join(),
  'Correct → incorrect (1),Incorrect → correct (1),Mixed (1)');
assert(lists.every(list=>!list.open));
const [lost]=lists[0].querySelectorAll('tbody tr');
assert.match(lost.textContent,/question-0.*2\/2 → 1\/2 correct/s);
assert.equal(lost.querySelector('[data-baseline-request]').dataset.baselineRequest,'old-0-1');
assert.equal(lost.querySelector('[data-request]').dataset.request,'new-0-1');
assert.equal(lists[2].querySelectorAll('tbody tr').length,2);
assert.match(removed.textContent,/secondary <test> · Baseline only/);
assert.match(removed.textContent,/No comparable grades/);
assert.match(removed.textContent,/0 paired attempts · 3 unmatched \(baseline 3, current 0\)/);
assert.equal(removed.querySelector('[data-request], .status'),null);
assert.doesNotMatch(html,/secondary <test>/);
assert(html.includes(METHOD));
assert.equal(renderComparison(value,{scope:'performance'}).match(/id="performance-comparison-answer-changes"/g).length,1);
assert.match(renderResultsJump(),/value="answer-changes"/);
assert.deepEqual(reportRoute('#runs/saved-run/results/answer-changes'),{id:'saved-run',tab:'results',section:'answer-changes'});
const plain=report([],{baseline:{run_id:'reference',status:'pass',targets:[{target:'local'}]}});
detail(plain);
assert.doesNotMatch(renderComparison(plain),/answer-changes/);
assert(!resultsSections().some(([id])=>id==='answer-changes'));
""".replace("METHOD", json.dumps(METHOD)), dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
@pytest.mark.parametrize("scheduled, counts", [("1", {"not_fully_compared": 1}), ("0", {"correct_to_incorrect": 1})])
def test_unaligned_repeats_are_not_called_unchanged(scheduled, counts):
    def report(run_id, first, repeats):
        value = graded(run_id, first, "1")
        value.requests += [answer(run_id, index, grade == "1", fixture_id="question-0", question="Private question 0")
                           for index, grade in enumerate(repeats)]
        return value

    wire = api_report(compare_baseline(report("new", scheduled, "11010"), report("old", "1", "111")))
    changes = wire["baseline"]["targets"][0]["answer_changes"]
    assert {key: value for key, value in changes["counts"].items() if value} == {"unchanged": 1, **counts}
    unaligned = "not_fully_compared" in counts
    for headline in (changes["headline"], wire["comparison_summary"]["answer_changes"]["headline"]):
        assert (", 1 not fully compared" in headline) is unaligned
    run_render_checks("detail(" + json.dumps(wire) + ");const text=$('#results-answer-changes').textContent;"
                      "assert(text.includes('Unchanged (1)'));"
                      f"assert.equal(text.includes('Not fully compared (1)'),{json.dumps(unaligned)});", dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_browser_pages_each_list_independently():
    run_render_checks("const value=" + json.dumps(comparison(["1"] * 60 + ["0"] * 26, ["0"] * 60 + ["1"] * 26)) + r""";
(async()=>{
detail(value);chooseReportTab('results');
const click=target=>listeners.click({target,preventDefault(){}});
await click($('[data-comparison-summary-section="answer-changes"]'));
assert.equal(location.hash,'#runs/saved-run/results/answer-changes');
const section=$('#results-answer-changes');
assert.equal(document.activeElement,section.querySelector('h3'));
const [lost,gained]=section.querySelectorAll('.answer-change-list');
const rows=list=>list.querySelectorAll('tbody tr');
const control=(list,step)=>list.querySelector('[data-answer-change-step="'+step+'"]');
lost.open=gained.open=true;
assert(control(lost,-1).hasAttribute('disabled'));
const first=rows(lost)[0].textContent,revealed=[];
for(const list of [lost,gained])list.querySelector('summary').scrollIntoView=options=>revealed.push([list,options.block]);
await click(control(lost,1));
assert.equal(rows(lost).length,25);assert.notEqual(rows(lost)[0].textContent,first);
assert.equal(lost.querySelector('[aria-live="polite"]').textContent,'26–50 of 60 changed attempts');
await click(control(gained,1));
assert.equal(rows(gained).length,1);
assert.deepEqual(revealed,[[lost,'nearest'],[gained,'nearest']]);
assert(control(gained,1).hasAttribute('disabled'));
assert.equal(document.activeElement,control(gained,-1));
assert.equal(lost.querySelector('[aria-live="polite"]').textContent,'26–50 of 60 changed attempts');
assert(lost.open&&gained.open);
await click(control(lost,-1));assert.equal(rows(lost)[0].textContent,first);
})()
""", dom=True)


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
@pytest.mark.parametrize("dismiss", ["button", "escape"])
def test_browser_opens_each_side_and_returns_to_the_same_row(dismiss):
    wire = comparison(["1"] * 26, ["0"] * 26)
    records = {side: public_request_record(answer(side, 0, side == "old")) for side in ("old", "new")}
    records["old"]["condition_id"] = CONDITION["id"]
    conditions = [{"condition": CONDITION, "planned": 12, "started": 12}]
    run_render_checks("const value=" + json.dumps(wire) + ",records=" + json.dumps(records)
                      + ",conditions=" + json.dumps(conditions) + r""";
(async()=>{
value.requests_compact=true;
detail(value);
const calls=[];let available=true;
api=async path=>{
  const [kind,id]=path.split('/').slice(-2);calls.push(kind);
  if(kind==='baseline-requests'&&available)return {record:{...records.old,id,output:'Historical good answer'},conditions,retention:'all'};
  if(kind==='requests')return {...records.new,id,output:'Current bad answer'};
  throw Error('unexpected detail');
};
const list=$('#results-answer-changes').querySelector('.answer-change-list'),dialog=$('#request-dialog');
const click=target=>listeners.click({target,preventDefault(){}});
list.open=true;
await click(list.querySelector('[data-answer-change-step="1"]'));
const row=list.querySelector('tbody tr'),button=row.querySelector('[data-baseline-request]');
await click(row.querySelector('[data-request]'));
assert.match(dialog.textContent,/Incorrect answer/);
await click(dialog.querySelector('[data-action="close-dialog"]'));
button.focus({preventScroll:true});
await click(button);
assert(dialog.open);
assert.match(dialog.textContent,/Baseline request evidence/);
assert.match(dialog.textContent,/Historical good answer/);
assert.match(dialog.textContent,/Loaded pass.*4 at once/s);
assert.doesNotMatch(dialog.textContent,/legacy/);
assert.doesNotMatch(dialog.textContent,/Current bad answer/);
assert.deepEqual(calls,['requests','baseline-requests']);
if(DISMISS==='escape')listeners.cancel({target:dialog,preventDefault(){}});
else await click(dialog.querySelector('[data-action="close-dialog"]'));
assert.equal(dialog.open,false);
assert.equal(document.activeElement,button);
assert.equal(list.querySelector('tbody tr'),row);
available=false;
await click(button);
assert.match(dialog.textContent,/Baseline request evidence is unavailable/);
assert.doesNotMatch(dialog.textContent,/Historical good answer|unexpected detail/);
})()
""".replace("DISMISS", json.dumps(dismiss)), dom=True)


@pytest.mark.realtime(reason="renders the portable report in a Node subprocess")
def test_portable_report_opens_current_evidence_and_names_the_baseline_request(tmp_path):
    current, baseline = graded("after", "0", "1"), graded("before", "1", "1")
    for report in (current, baseline):
        report.manifest["config"]["retention"] = "all"
    compared = compare_baseline(current, baseline)
    source, page = write_report(compared, tmp_path), tmp_path / "report.html"
    page.write_text(render_report_html(compared, tmp_path, source_sha256="0" * 64, report_path=source))
    script = """
import assert from 'node:assert/strict';
import {mountExport} from %s;
const page=await mountExport(%s,{hash:'#runs/run/results/answer-changes'});
const section=page.$('#results-answer-changes');
assert.match(section.querySelector('tbody').textContent,/1\\/1 → 0\\/1 correct.*Baseline request before-0-0/s);
assert.equal(section.querySelector('[data-baseline-request], a[href]'),null);
assert.match(page.$('[data-comparison-summary-section="answer-changes"]').textContent,/1 question correct → incorrect/);
const button=section.querySelector('[data-request="after-0-0"]');
button.closest('details').open=true;
await page.fire('click',button);
assert(page.$('#request-dialog').open);
assert.match(page.$('#request-dialog').textContent,/Incorrect answer/);
""" % (json.dumps((Path(__file__).parent / "export_dom.mjs").as_uri()), json.dumps(str(page)))
    result = subprocess.run([node(), "--input-type=module", "-"], input=script, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
