"""Each surface shows a check's finding and its next step together, once."""

import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import pytest

from giraffe import runner, states
from giraffe.ci_output import write_junit, write_summary_md
from giraffe.live_progress import LiveProgress
from giraffe.models import CheckResult, RunReport
from giraffe.report_html import write_report_html
from giraffe.reporting import compare_baseline, comparison_summary, save_failure_summary, write_report
from giraffe.run_wire import api_report
from giraffe.summary_model import build_run_summary, under_headline
from tests.check_text import shown
from tests.summary_fixtures import Stream, check, render_summary, report
from tests.test_live_progress import rendered
from tests.test_report_export import page_payload, rendered_text
from tests.test_reporting import baseline_check, make_report
from tests.test_runner import config
from tests.test_ux_results import run_render_checks

ADVICE = "Sentinel step for this check."


def failed(advice=ADVICE, **extra):
    return report([check("serving", "fail", "Two responses failed.", advice=advice, **extra), check("access", "pass")],
                  overall="fail", selected=["access", "serving"])


def advised_baseline():
    value = report([check("access", "pass")], overall="inconclusive")
    value.checks.append(CheckResult(id="baseline", target="local", title="Baseline comparison", status="inconclusive",
                                    summary="Nothing comparable between the runs.", advice=ADVICE))
    value.baseline = {"run_id": "before", "status": "inconclusive", "targets": [{
        "target": "local", "status": "inconclusive", "summary": "Nothing comparable between the runs.",
        "advice": ADVICE, "reasons": [], "comparisons": []}]}
    return value


def test_saved_check_keeps_the_advice_apart_and_omits_it_when_there_is_none(tmp_path):
    write_report(failed(), tmp_path)
    raw = json.loads((tmp_path / "report.json").read_text())
    serving, access = raw["checks"]
    assert (serving["summary"], serving["advice"]) == ("Two responses failed.", ADVICE) and "advice" not in access
    assert RunReport.model_validate(raw).checks[0].advice == ADVICE


@pytest.mark.parametrize("advice", [ADVICE, None])
def test_terminal_and_ci_show_the_step_once(monkeypatch, tmp_path, advice):
    value, count = failed(advice), 1 if advice else 0
    finding = "Two responses failed." + (f" {advice}" if advice else "")
    assert build_run_summary(value).checks[0].finding == finding
    assert under_headline(value)[0] == finding
    text = " ".join(render_summary(value, monkeypatch=monkeypatch, width=200)[0].split())
    assert finding in text and text.count(ADVICE) == 2 * count  # the line under the headline and the check's own line
    write_junit(value, tmp_path / "junit.xml")
    failure = ET.parse(tmp_path / "junit.xml").getroot().find(".//failure")
    assert failure.text == failure.get("message") == finding
    write_summary_md(value, tmp_path / "summary.md")
    assert (tmp_path / "summary.md").read_text().count(finding) == 2


def test_terminal_and_ci_show_the_baseline_step(tmp_path):
    value, joined = advised_baseline(), f"Nothing comparable between the runs. {ADVICE}"
    assert build_run_summary(value).checks[0].baseline_note == f"Baseline comparison: {joined}"
    assert comparison_summary(value)["reason"] == joined
    write_junit(value, tmp_path / "junit.xml")
    assert ET.parse(tmp_path / "junit.xml").getroot().find(".//testcase[@name='baseline']/skipped").text == joined


def test_live_failure_shows_the_step():
    view = LiveProgress(Stream(tty=True), config(checks=["serving"]))
    view.finish(report([check("serving", "fail", "Two failed.", advice=ADVICE).model_copy(update={"target": "service"})]))
    assert view.first_failure[2] == f"Two failed. {ADVICE}"
    assert ADVICE in " ".join(rendered(view).split())


@pytest.mark.realtime(reason="renders the run page in a Node subprocess")
def test_web_finding_header_and_timing_fallback_show_the_step_once():
    run_render_checks("const value=" + json.dumps(api_report(failed())) + ",advice=" + json.dumps(ADVICE) + r""";
const count=(node,text)=>node.textContent.split(text).length-1;
detail(value);
const main=document.querySelector('#main');
assert.equal(count(main.querySelector('.result-guidance'),advice),1);
const card=main.querySelector('[data-finding="local:serving"]');
assert.equal(card.querySelector('.finding-check-reason').textContent,'Two responses failed. '+advice);
assert.equal(count(card,advice),1);
runViewState.selectedCheck='local:serving';renderDetail();
const head=document.querySelector('[data-finding="local:serving"] .check-detail-head');
assert.equal(count(head,'Two responses failed. '+advice),1);
runViewState.selectedCheck='local:access';renderDetail();
assert.equal(count(document.querySelector('[data-finding="local:access"]'),'undefined'),0);
// A slow request whose own numbers do not name the exceeded limit falls back to the check's text.
assert.equal(timingFailureReason({id:'slow'},value.checks[0],value,new Set(['slow'])),
 'Timing limit exceeded: Two responses failed. '+advice);
""", dom=True)
    module = (Path(__file__).parents[1] / "src/giraffe/static/run-view.mjs").as_uri()
    script = f"""import {{withAdvice}} from {json.dumps(module)};
console.log(JSON.stringify([withAdvice({{summary:'Found.',advice:'Do.'}}),withAdvice({{summary:'Found.'}}),withAdvice(undefined)]));"""
    result = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == ["Found. Do.", "Found.", ""]


@pytest.mark.realtime(reason="renders the run page in a Node subprocess")
def test_summary_only_run_shows_the_step(tmp_path):
    save_failure_summary(failed(), tmp_path, OSError(28, "No space left on device"))
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert [row.get("advice") for row in saved["checks"]] == [ADVICE, None]
    run_render_checks("const summary=" + json.dumps(saved) + ",advice=" + json.dumps(ADVICE) + r""";
state.detail={id:'saved-run',state:'error',error:summary.error,summary,live_requests:[],
 config:{targets:[{name:'local',model:'m',url:'http://localhost/v1'}],checks:['access','serving']}};
renderDetail();
assert.equal(document.querySelector('.finding-check-reason').textContent,'Two responses failed. '+advice);
""", dom=True)


@pytest.mark.realtime(reason="renders the run page in a Node subprocess")
def test_exported_html_shows_the_step(tmp_path):
    write_report(failed(), tmp_path)
    write_report_html(tmp_path)
    for selector in (".result-guidance", ".finding-check-reason"):
        assert rendered_text(tmp_path, checks=False, selector=selector).count(f"Two responses failed. {ADVICE}") == 1
    # Selecting each check in turn adds its expanded header to the card: three page texts, four mentions.
    assert rendered_text(tmp_path, selector=".findings").count(f"Two responses failed. {ADVICE}") == 4


@pytest.mark.realtime(reason="renders the run page in a Node subprocess")
@pytest.mark.usefixtures("local_tokenizer")
async def test_over_admission_header_keeps_the_step_the_card_puts_behind_details(monkeypatch):
    from tests.test_gateway_policy import exercise

    policy, value, _ = await exercise(monkeypatch, full=True, behavior="overadmit")
    assert policy.status == "fail" and "HTTP 429" in policy.summary and policy.advice
    run_render_checks("const value=" + json.dumps(api_report(value)) + ",advice=" + json.dumps(policy.advice) + r""";
detail(value);runViewState.selectedCheck=value.checks[0].target+':gateway_policy';renderDetail();
const card=document.querySelector('.finding-check');
assert(!card.querySelector('.finding-check-reason').textContent.includes(advice));
const details=card.querySelector('details');
assert(!details.hasAttribute('open')&&details.textContent.includes(advice));
const head=card.querySelector('.check-detail-head').textContent;
assert(head.includes('Admitted requests exceeded')&&head.includes('HTTP 429')&&head.split(advice).length===2);
""", dom=True)


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.realtime(reason="renders the run page in a Node subprocess")
@pytest.mark.parametrize("minimum", [5, 3], ids=["extended", "not_extended"])
def test_a_failed_load_card_leads_with_its_step_before_a_window_note(minimum, monkeypatch, tmp_path):
    from giraffe.load_test import execute, result
    from tests import test_load_test_phase_a as phase_a
    from tests.virtual_clock import run_virtual

    monkeypatch.setattr(phase_a, "time", phase_a.seam_time())
    settings = phase_a.config()
    settings.load_test.pass_criteria.min_valid_responses = minimum
    settings.load_test.pass_criteria.max_completion_ms = 200

    async def scenario():
        run = runner._Run(settings, None, None)
        await execute(run, settings.targets[0], phase_a.Client((.3,)))
        return result(run, settings.targets[0])

    load, note = run_virtual(monkeypatch, scenario()), "Sending continued 0.2 s past the 1 s window so 5 requests could start."
    step = "Reduce the offered load or adjust load_test.pass_criteria to the required service target."
    assert load.status == "fail" and load.advice == step
    verdict = f"1 of 1 load conditions fail: response timing limit exceeded. {step}"
    assert shown(load) == verdict and load.detail.endswith(note) == (minimum == 5)
    write_report(report([load], overall="fail"), tmp_path)
    write_report_html(tmp_path)
    assert rendered_text(tmp_path, checks=False, selector=".finding-check-reason") == verdict
    assert (note in rendered_text(tmp_path, checks=False, selector=".finding-check details")) == (minimum == 5)


@pytest.mark.parametrize("samples,status", [(2, "inconclusive"), (5, "pass")])
def test_baseline_with_too_few_samples_keeps_its_step(samples, status, tmp_path):
    compared = compare_baseline(make_report(count=samples), make_report("baseline", count=samples))
    result, target = baseline_check(compared), compared.baseline["targets"][0]
    assert result.status == status and not target["reasons"]
    assert result.advice == target.get("advice")
    reason = comparison_summary(compared)["reason"]
    if status == "pass":
        assert result.advice is None and "measured samples" not in reason
        return
    assert result.advice.startswith("Collect at least 5 measured samples per metric")
    assert result.reasons[0].code == "baseline_nothing_comparable"
    assert reason == shown(result) and "Collect" not in result.summary
    write_report(compared, tmp_path)
    page = page_payload(write_report_html(tmp_path).path.read_text(encoding="utf-8"))
    assert page["detail"]["report"]["comparison_summary"]["reason"] == reason


def finalized(monkeypatch, check, **run_fields):
    """``check`` after the runner's own finalization of a finished run."""
    settings = config(checks=[check.id])
    run = runner._Run(settings, None, None)
    for name, value in run_fields.items():
        setattr(run, name, value)
    if run_fields:
        run.unfinished["service"].add(check.id)
    runner._finalize_target_checks(run, settings.targets[0], [check], run.records)
    return check


def test_a_requested_stop_and_a_client_error_leave_no_earlier_step(monkeypatch):
    from giraffe.check_finalization import apply_client_errors

    stopped = CheckResult(id="load", target="service", title="Load", status="inconclusive", summary="1 of 1 unfinished.",
                          advice="Earlier step.", metrics={"reason_code": "run_stopped"})
    finalized(monkeypatch, stopped, reason=states.STOP_CANCELLED_BY_USER)
    assert stopped.summary.startswith("Stopped by you") and stopped.advice is None

    settings = config(checks=["serving"])
    run = runner._Run(settings, None, None)
    run.observations["service"]["client_error"] = "Client setup failed (OSError)"
    run.client_error_reasons["service"] = runner.rc.reason("client_setup_failed", setup_cause="local_os_error")
    broken = CheckResult(id="serving", target="service", title="Serving", status="inconclusive", summary="Old.",
                         advice="Earlier step.")
    apply_client_errors(run, [broken])
    assert (broken.status, broken.summary, broken.advice) == ("blocked", "Client setup failed (OSError)", None)


def test_a_preparation_blocker_replaces_the_cancellation_step(monkeypatch):
    from giraffe.check_finalization import apply_preparation_blockers
    from tests.test_check_verdicts import record

    unsent = record("a", "x", "", score=None).model_copy(update={"not_dispatched": True, "check_ids": ["cancellation"]})
    cancelled = CheckResult(id="cancellation", target="service", title="Cancellation", status="inconclusive",
                            summary="Not exercised.", advice="Earlier step.", evidence_ids=[unsent.id],
                            metrics={"mechanism_cause": "not_dispatched"})
    apply_preparation_blockers([cancelled], [unsent])
    assert "could not be prepared locally" in cancelled.summary and cancelled.advice is None


def test_journal_recovery_drops_the_step_of_a_finished_check(tmp_path):
    from giraffe.evidence import recover_evidence

    header = {"type": "header", "schema_version": "9", "run_id": "killed", "started_at": "2026-10-01T00:00:00+00:00",
              "manifest": {"config": {"targets": [{"name": "local"}], "checks": ["serving"]}}}
    finished = {"type": "progress", "progress": {"event": "check_finished", "check": check(
        "serving", "fail", "Two failed.", advice=ADVICE).model_dump(mode="json")}}
    (tmp_path / "evidence.jsonl").write_text("".join(json.dumps(line) + "\n" for line in (header, finished)))
    recovered, = recover_evidence(tmp_path, {}).checks
    assert recovered.summary.startswith("Giraffe stopped before") and recovered.advice is None
