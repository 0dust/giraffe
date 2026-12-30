"""report.html is the UI run view plus an embedded payload; no second renderer."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
import yaml

from giraffe.cli import load_report, main
from giraffe import run_wire
from giraffe.report_export import CSP, packed_payload, script_json, unpacked_payload
from giraffe.report_html import SKIPPED, WRITTEN, write_report_html
from giraffe.web import create_app
from tests.fake_endpoint import FakeEndpoint

ROOT = Path(__file__).parents[1]
INJECTION = ['</script><script>alert(1)</script>', '"><img src=x onerror=alert(1)>', 'line separator', '<!-- open']


def node():
    path = shutil.which("node")
    if not path:
        pytest.skip("Node is needed to mount the exported report")
    return path


def run(arguments: list[str]) -> int:
    return main(["run", *arguments])


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """A pass run, a failing load run, a two-target run and a baseline comparison, all real CLI runs."""
    root = tmp_path_factory.mktemp("runs")
    with FakeEndpoint() as healthy, FakeEndpoint(mode="wrong") as wrong:
        assert run(["--url", healthy.url, "--model", "fake-model", "--checks", "access,serving,correctness",
                    "--output", str(root / "pass")]) == 0
        run(["--url", wrong.url, "--model", "fake-model", "--checks", "access,load", "--max-requests", "80",
             "--output", str(root / "load")])
        config = root / "multi.yaml"
        config.write_text(yaml.safe_dump({"targets": [{"name": "alpha", "url": healthy.url, "model": "fake-model"},
                                                      {"name": "beta", "url": healthy.url, "model": "fake-model-b"}],
                                          "checks": ["access", "serving", "correctness"]}))
        run(["--config", str(config), "--output", str(root / "multi")])
        run(["--url", healthy.url, "--model", "fake-model", "--checks", "serving,first_output,correctness",
             "--baseline", str(root / "pass"), "--output", str(root / "baseline")])
    return root


def mount(path: Path, assertions: str, *, edit: str = "") -> None:
    script = """
import assert from 'node:assert/strict';
import {mountExport} from %s;
const page=await mountExport(%s,{edit:payload=>{%s}});
const {$,$$,document,fire,payload,location}=page;
const text=()=>$('#main').textContent;
%s
""" % (json.dumps((ROOT / "tests/export_dom.mjs").as_uri()), json.dumps(str(path)), edit, assertions)
    result = subprocess.run([node(), "--input-type=module", "-"], input=script, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr[:2500]


COMMON = r'''
const report=payload.detail.report;
assert.equal(document.title,`${$('#main h1').textContent} · ${[...new Set(report.manifest.config.targets.map(t=>t.model))].join(', ')} · Giraffe`);
assert.equal($('.export-generated').textContent.startsWith('Exported report · '),true);
assert.equal($('.rail-nav'),null);assert.equal($('.command-trigger'),null);
// Check list: one card per selected check.
const selected=report.checks.filter(c=>c.id!=='baseline'&&c.status!=='skipped');
assert.equal($$('.finding-check').length,selected.length);
// Not selected row and the chooser.
assert($('.checks-not-selected'));
const choose=$('[data-action="choose-next-checks"]');assert(choose);
await fire('click',choose);
const dialog=$('#command-dialog');assert(dialog.open);
assert.equal(dialog.querySelector('h2').textContent,'Choose checks for next run');
const configured=report.manifest.config.checks;
const boxes=$$('#command-dialog input[data-next-check]');
assert.deepEqual(boxes.filter(box=>box.checked).map(box=>box.getAttribute('value')).sort(),[...configured].sort());
assert.match(dialog.querySelector('.command-block').textContent,/^giraffe (run|cold-start --restart=\S+) --from \S+ --checks /);
await fire('click',dialog.querySelector('[data-command-action="close"]'));assert(!dialog.open);
// Downloads: report.json only, no HTML download.
assert.equal($$('a[href="report.json"]').length,1);assert.equal($('a[href$="report.html"]'),null);
assert(!$$('a[href]').some(a=>/^(https?:|\/api\/)/.test(a.getAttribute('href'))));
// Coverage limits and Answered by.
assert.match($('.coverage-limits').textContent,/^Coverage limits · \d+/);
assert.match($('.deployment-answered-by').textContent,/^Answered by /);
// Performance tab, By scenario and the optional measurement card come from the payload.
await fire('click',$('#tab-performance'));
assert.equal(location.hash,`#runs/${payload.detail.id}/performance`);
assert($$('.performance-kpi').length>=4,'performance cards');
assert($('#performance-window'));
const scenarios=$('#performance-scenarios');assert(scenarios);
assert.equal(scenarios.querySelectorAll('tbody tr').length,report.scenario_measurements.length);
'''


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_export_of_a_passing_run_mounts_the_ui_view(runs):
    mount(runs / "pass" / "report.html", COMMON + r'''
assert.equal($('#main h1').textContent,'Selected acceptance checks passed');
assert.match(text(),/Optional measurements unavailable/);
// Every window the select offers is embedded.
for(const option of $$('#performance-window option')){
  const select=$('#performance-window');select.value=option.getAttribute('value');
  await fire('change',select);
  assert.equal($('#performance-overview .empty-state'),null,option.getAttribute('value'));
}
''')


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_export_of_a_failing_load_run(runs):
    mount(runs / "load" / "report.html", COMMON + r'''
await fire('click',$('#tab-results'));
assert.equal($('#main h1').textContent,'Load test failed');
assert($$('.finding-check.fail').length>=1);
// Each Load test workload under its own heading, with the saved verdict, finding and key results (#235).
const load=report.checks.find(c=>c.id==='load'),workloads=load.metrics.workloads;
assert(workloads.length>=1);
await fire('click',$('.finding-check.fail [data-check]'));
const sections=$$('section.load-workload');
assert.deepEqual(sections.map(node=>node.getAttribute('data-load-workload')),workloads.map(w=>w.id));
for(const [index,section] of sections.entries()){
  const entry=workloads[index];
  assert.equal(section.querySelector('h3').textContent,entry.title);
  assert.equal(section.querySelector('.load-workload-head .status').getAttribute('data-state'),entry.status);
  assert.equal(section.querySelector('.load-workload-head > p').textContent,entry.reason);
  assert.equal(section.querySelectorAll('.highest-accepted').length,entry.key_results.length);
  assert.equal(section.querySelectorAll('[data-load-point]').length,load.metrics.points.filter(p=>p.type===entry.id).length);
}
''')


@pytest.mark.realtime(reason="mounts the saved report in a Node subprocess")
def test_saved_load_workload_headings_keep_their_own_counts_and_drain(monkeypatch, tmp_path, local_tokenizer):
    from giraffe import runner
    from giraffe.models import RunConfig
    from giraffe.reporting import write_report
    from tests.test_load_test_phase_a import values
    from tests.test_runner import FakeClient
    from tests.virtual_clock import run_virtual

    class StagedClient(FakeClient):
        delay = .125
        scenarios = []
        closed = []

        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            extra = {"combinations": .25, "mixed": .5}.get((spec.load_point or {}).get("type"), 0)
            if extra:
                await asyncio.sleep(extra)
                record.elapsed_ms += extra * 1000
                record.stream_end_ms = record.elapsed_ms
            return record

    data = values()
    data["checks"] = ["serving", "load"]
    settings = data["load_test"]
    settings["workloads"]["mixed"] = {"enabled": True, "selected": ["short_short", "long_short"]}
    settings["patterns"]["poisson"] = {"seed": 1}
    settings["pass_criteria"]["max_completion_ms"] = 500
    monkeypatch.setattr(runner, "LLMClient", StagedClient)
    directory = tmp_path / "load-stages"
    report = run_virtual(monkeypatch, runner.run_suite(RunConfig.model_validate(data)))
    write_report(report, directory)

    saved = load_report(directory)
    load = next(check for check in saved.checks if check.id == "load")
    serving = next(check for check in saved.checks if check.id == "serving")
    assert serving.status == "pass" and serving.evidence_ids
    assert load.status == "fail"
    combinations, mixed = load.metrics["workloads"]
    assert (combinations["id"], combinations["status"], combinations["reason"]) == (
        "combinations", "pass", "1 of 1 load conditions passed.",
    )
    assert (mixed["id"], mixed["status"], mixed["reason"]) == (
        "mixed", "fail", "1 of 1 load conditions fail: response timing limit exceeded.",
    )
    first, second = load.metrics["points"]
    assert [point["id"] for point in (first, second)] == [
        "load_primary_combinations_short_short_concurrent_c1",
        "load_primary_mixed_mixed_concurrent_c1",
    ]
    cohorts = {}
    for point, completed, drain, group_counts in (
        (first, 3, .125, {"short_short": (3, 1)}),
        (second, 2, .25, {"short_short": (1, 0), "long_short": (1, 1)}),
    ):
        records = [record for record in saved.requests if (record.load_point or {}).get("point_id") == point["id"]]
        assert len(records) == completed
        assert point["request_ids"] == [record.id for record in records]
        assert set(point["request_ids"]).isdisjoint(serving.evidence_ids)
        assert max(record.completed_ms for record in records) == pytest.approx(point["sending_end_ms"] + drain * 1000)
        assert point["delivered_window_seconds"] == pytest.approx(1)
        assert point["drain_seconds"] == pytest.approx(drain)
        assert point["observation_seconds"] == pytest.approx(1 + drain)
        assert {group["shape"]: (group["completed"], group["completed_during_finish"])
                for group in point["groups"]} == group_counts
        for group in point["groups"]:
            assert group["throughput_window_seconds"] == pytest.approx(1 + drain)
            assert group["completed_requests_per_second"] == pytest.approx(group["completed"] / (1 + drain))
            ids = frozenset(record.id for record in records if record.load_point["shape"] == group["shape"])
            assert len(ids) == group["completed"]
            cohorts[ids] = (point, drain)
    assert first["sending_end_ms"] + 125 <= second["sending_start_ms"] + 1e-6

    detail = asyncio.run(api_detail(tmp_path, directory.name))
    api_load = next(check for check in detail["report"]["checks"] if check["id"] == "load")
    assert api_load["metrics"]["points"] == load.metrics["points"]
    target, = saved.performance["targets"]
    windows = target["windows"]
    stages = [window for window in windows if window["kind"] == "stage"]
    assert [window["label"] for window in stages] == ["C1", "C1", "C1"]
    assert detail["report"]["performance"]["targets"][0]["windows"] == windows
    assert write_report_html(directory).status == WRITTEN
    embedded = page_payload((directory / "report.html").read_text())["performance"]
    for stage in stages:
        window_id = stage["id"]
        selection = asyncio.run(api_detail(tmp_path, directory.name, window=window_id))
        selected, = selection["targets"]
        summary = selected["summaries"][window_id]
        series = selected["request_series"]
        ids = frozenset(series[index]["request_id"] for index in summary["request_row_indices"])
        assert ids.isdisjoint(serving.evidence_ids)
        point, drain = cohorts.pop(ids)
        assert summary["window"] == stage
        assert stage["stage_id"] == point["id"]
        assert stage["request_count"] == stage["completion_count"] == len(ids)
        assert stage["sending_end_ms"] == pytest.approx(point["sending_end_ms"])
        assert stage["drain_s"] == pytest.approx(drain)
        assert stage["duration_s"] == pytest.approx(1 + drain)
        assert summary["metrics"]["request_throughput"]["value"] == pytest.approx(len(ids) / (1 + drain))
        key = f"{selected['target']}|{window_id}"
        assert embedded["values"][embedded["keys"][key]]["targets"][0]["summaries"][window_id] == summary
        assert embedded["series"][selected["target"]] == series
    assert not cohorts
    mount(directory / "report.html", r'''
await fire('click',$('#tab-results'));
await fire('click',$('.finding-check [data-check="local:load"]'));
const summaries=payload.detail.report.checks.find(check=>check.id==='load').metrics.workloads;
const sections=$$('section.load-workload');
assert.deepEqual(sections.map(section=>section.getAttribute('data-load-workload')),['combinations','mixed']);
const expectations=[
  ['Input → output combinations','load_primary_combinations_short_short_concurrent_c1','0.1','1.1',
    [['Short input → Short output','3 / 3 / 1','2.67',1,2]]],
  ['Mixed traffic','load_primary_mixed_mixed_concurrent_c1','0.3','1.3',
    [['Short input → Short output','1 / 1 / 1','0.8',0,1],['Long input → Short output','1 / 1 / 1','0.8',1,0]]],
];
for(const [index,section] of sections.entries()){
  const [heading,id,drain,observation,groups]=expectations[index];
  assert.equal(section.querySelector('h3').textContent,heading);
  assert.equal(section.querySelector('.load-workload-head .status').getAttribute('data-state'),summaries[index].status);
  assert.equal(section.querySelector('.load-workload-head > p').textContent,summaries[index].reason);
  const [point,...otherPoints]=section.querySelectorAll('[data-load-point]');
  assert.equal(otherPoints.length,0);
  assert.equal(point.getAttribute('data-load-point'),id);
  assert(point.querySelector('p.hint').textContent.includes(
    `Sending window: 1 seconds delivered · 1 seconds configured per window · finish: ${drain} seconds`));
  const rows=label=>point.querySelectorAll('[aria-label]').find(table=>table.getAttribute('aria-label')===label)
    .querySelectorAll('tbody tr');
  const counts=rows('Load test result groups'),throughput=rows('Token coverage and throughput');
  assert.deepEqual(counts.map(row=>[row.querySelector('th').textContent,row.querySelectorAll('td')[2].textContent]),
    groups.map(([shape,count])=>[shape,count]));
  assert.equal(throughput.length,groups.length);
  for(const [i,row] of throughput.entries()){
    const [shape,,rate,after,during]=groups[i];
    assert.equal(row.querySelector('th').textContent,shape);
    assert.equal(row.querySelectorAll('td')[4].textContent,rate);
    assert(row.querySelectorAll('td')[7].textContent.startsWith(`${observation} s observation / 1 s sending`));
    assert.match(row.querySelectorAll('td')[7].querySelector('small').textContent,
      new RegExp(`^${after} completions after sending stops; ${during} during sending\\.`));
  }
}
''')


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_export_of_a_multi_target_run_names_targets(runs):
    mount(runs / "multi" / "report.html", COMMON + r'''
assert(report.manifest.config.targets.length===2);
assert.equal($$('.deployment-answered-by').length,2);
assert($$('#performance-scenarios tbody th').every(th=>/^(alpha|beta)$/.test(th.querySelector('small').textContent)));
assert($$('#performance-target option').length===2);
await fire('click',$('#tab-results'));await fire('click',$('[data-action="choose-next-checks"]'));
assert.equal($('#command-dialog .mono').textContent,'2 targets');
''')


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_export_of_a_baseline_comparison(runs):
    mount(runs / "baseline" / "report.html", COMMON + r'''
await fire('click',$('#tab-results'));
assert(report.baseline);
assert($('#report-baseline-reference').hasAttribute('open'));
assert($('#baseline-content').textContent.length>50);
''')


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_export_actions_are_copyable_cli_commands(runs):
    from giraffe.report_export import display_path

    directory = (runs / "pass").resolve()
    mount(runs / "pass" / "report.html", r"""
const open=async action=>{await fire('click',$(`[data-action="${action}"]`));return $('#command-dialog');};
const command=dialog=>dialog.querySelector('[data-command-output] .command-block').textContent;
let dialog=await open('rerun');
assert.equal(dialog.querySelector('h2').textContent,'Run again');
assert.equal(command(dialog),`giraffe run --from ${DIR}`);
// Command form: two tabs, this run folder first; the command block is the tab panel.
const tabs=[...dialog.querySelectorAll('.command-form-tabs [role="tab"]')];
assert.equal(tabs.map(tab=>tab.textContent).join('|'),'This run folder|Portable');
assert.equal(dialog.querySelector('.command-form-tabs').getAttribute('role'),'tablist');
assert.equal(tabs[0].getAttribute('aria-selected'),'true');assert.equal(tabs[0].getAttribute('tabindex'),'0');assert.equal(tabs[1].getAttribute('tabindex'),'-1');
const panel=dialog.querySelector('[data-command-output]');
assert.equal(panel.getAttribute('role'),'tabpanel');assert.equal(panel.getAttribute('aria-labelledby'),'command-form-folder');
assert.match(dialog.querySelector('#field-command_form-help').textContent,/This run folder: reuses the saved settings in pass\. Portable: the full configuration inline, for use on another machine\. Secrets stay as environment variable names\./);
await fire('keydown',tabs[0],{key:'ArrowRight'});
assert.equal(dialog.querySelector('#command-form-portable').getAttribute('aria-selected'),'true');
assert.equal(panel.getAttribute('aria-labelledby'),'command-form-portable');
assert.match(command(dialog),/^giraffe run --url \S+ --model fake-model .*--checks /);
await fire('keydown',dialog.querySelector('#command-form-portable'),{key:'ArrowLeft'});
assert.equal(command(dialog),`giraffe run --from ${DIR}`);
await fire('click',dialog.querySelector('#command-form-portable'));
await fire('click',dialog.querySelector('[data-command-action="copy"]'));
assert.equal(page.copied.at(-1),command(dialog));
assert.match(dialog.querySelector('[data-command-action="copy"]').textContent,/Copied/);
assert.equal($('#command-announcement').textContent,'Command copied');
await fire('click',dialog.querySelector('[data-command-action="close"]'));
dialog=await open('baseline-dialog');
assert.equal(dialog.querySelector('.dialog-body > p').textContent,'Saves this report to the named baseline store.');
assert.equal(command(dialog),`giraffe baseline save ${DIR} --name before-upgrade`);
assert.equal(dialog.querySelector('[data-command-form]'),null);
await fire('click',dialog.querySelector('[data-command-action="close"]'));
dialog=await open('compare-saved');
assert.equal(command(dialog),`giraffe compare ${DIR} --baseline before-upgrade`);
assert.equal(dialog.querySelector('[data-command-form]'),null);
await fire('click',dialog.querySelector('[data-command-action="close"]'));
// The export carries no keep state: the dialog offers keeping and releasing.
assert.equal(payload.detail.kept,undefined);
dialog=await open('keep-run');
assert.equal(dialog.querySelector('h2').textContent,'Keep or release this run');
assert.equal(dialog.querySelector('.dialog-body > p').textContent,'Kept runs are skipped by automatic cleanup.');
assert.equal(command(dialog),`giraffe runs keep ${DIR}`);
const also=dialog.querySelector('[data-command-also]');
assert.equal(also.textContent,`giraffe runs keep ${DIR} --off`);
assert.equal(also.parentNode.childNodes[also.parentNode.childNodes.indexOf(also)-1].textContent,'To release it');
assert.equal(dialog.querySelector('[data-command-form]'),null);
await fire('click',dialog.querySelector('[data-command-action="copy"]'));assert.equal(page.copied.at(-1),`giraffe runs keep ${DIR}`);
await fire('click',dialog.querySelector('[data-command-action="close"]'));
// The chooser follows every change; an empty selection has no command.
await fire('click',$('[data-action="choose-next-checks"]'));
dialog=$('#command-dialog');
assert(dialog.querySelector('.dialog-body > .export-check-list .export-check-groups'),'the list scrolls by itself');
assert(dialog.querySelector('.dialog-body > .export-command-region [data-command-output]'),'the command stays outside the list');
for(const box of $$('#command-dialog input[data-next-check]')){box.checked=false;await fire('change',box);}
assert.equal(dialog.querySelector('[data-command-output] .command-block'),null);
assert.equal(dialog.querySelector('[data-command-empty]').textContent,'Select at least one check.');
assert(dialog.querySelector('[data-command-action="copy"]').hasAttribute('disabled'));
const json=$$('#command-dialog input[data-next-check]').find(box=>box.getAttribute('value')==='json');json.checked=true;await fire('change',json);
assert.equal(command(dialog),`giraffe run --from ${DIR} --checks json`);
""".replace("${DIR}", display_path(directory)))


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_a_named_report_file_is_the_only_authority_for_its_export(runs, tmp_path):
    """F3: the selected file alone decides the page, its rerun command, its form label and its JSON link,
    whether it is on its own or beside another run's files; `--from FILE` reruns it."""
    from giraffe.cli import configuration, parser
    from giraffe.report_export import display_path

    passing = runs / "pass" / "report.json"
    alone = tmp_path / "alone"
    alone.mkdir()
    shutil.copy(passing, alone / "backup.json")
    beside = tmp_path / "beside"
    shutil.copytree(runs / "load", beside, ignore=shutil.ignore_patterns("report.html", ".report.lock"))
    (beside / "summary.json").write_text(json.dumps({"run_id": "other-run", "overall": "fail", "state": "error",
                                                     "error": "Another run could not finish", "checks": []}))
    (beside / ".web.json").write_text(json.dumps({"id": "beside", "state": "error",
                                                  "error": "Another run could not finish"}))
    shutil.copy(passing, beside / "backup.json")
    passing_id = load_report(passing).run_id
    other_id = load_report(runs / "load").run_id
    for folder in (alone, beside):
        assert main(["report", str(folder / "backup.json"), "--html"]) == 0
        page = folder / "backup.json.report.html"
        payload = page_payload(page.read_text())
        detail, next_value = payload["detail"], payload["next_run"]
        assert detail["state"] == "completed" and detail["summary"] is None and detail.get("error") is None
        assert detail["id"] == detail["report"]["run_id"] == passing_id and detail["report"]["overall"] == "pass"
        text = json.dumps(payload)
        assert "Another run could not finish" not in text and other_id not in text
        source = folder / "backup.json"
        assert next_value["from"] == f"giraffe run --from {display_path(source)}"
        assert (next_value["source_kind"], next_value["run_dir_name"], payload["meta"]["report_file"]) == (
            "file", "backup.json", "backup.json")
        rebuilt = configuration(parser().parse_args(shlex.split(next_value["from"])[1:]))
        assert rebuilt.model_dump(mode="json")["checks"] == load_report(passing).manifest["config"]["checks"]
        mount(page, r"""
assert.equal($('#main h1').textContent,'Selected acceptance checks passed');
assert.equal($$('a[href="backup.json"]').length,1);assert.equal($$('a[href="report.json"]').length,0);
assert.equal($('.export-json-note').textContent,'Keep backup.json next to this file.');
// Keeping applies to run folders: a report file on its own offers no Keep run and no keep command.
assert.equal($('[data-action="keep-run"]'),null);assert(!document.body.innerHTML.includes('giraffe runs keep'));
await fire('click',$('[data-action="rerun"]'));
const dialog=$('#command-dialog');
assert.equal(dialog.querySelector('[data-command-output] .command-block').textContent,payload.next_run.from);
assert.equal([...dialog.querySelectorAll('.command-form-tabs [role="tab"]')].map(tab=>tab.textContent).join('|'),'This report file|Portable');
assert.match(dialog.querySelector('#field-command_form-help').textContent,/This report file: reuses the saved settings in backup\.json\./);
""")
    with FakeEndpoint() as endpoint:
        raw = json.loads((alone / "backup.json").read_text())
        raw["manifest"]["config"]["targets"][0]["url"] = endpoint.url
        # Untimed checks only: a runner stall must not turn the rerun inconclusive.
        raw["manifest"]["config"]["checks"] = ["access", "serving", "correctness"]
        (alone / "backup.json").write_text(json.dumps(raw))
        assert run(["--from", str(alone / "backup.json"), "--output", str(tmp_path / "again")]) == 0
    assert load_report(tmp_path / "again").manifest["config"]["checks"] == raw["manifest"]["config"]["checks"]


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_chooser_disables_checks_the_saved_run_cannot_add(runs):
    """U6: a check whose settings the saved configuration lacks is listed, disabled and explained."""
    mount(runs / "pass" / "report.html", r"""
const blocked=Object.entries(payload.next_run.needs_settings).filter(([,reason])=>reason).map(([id])=>id);
assert(blocked.includes('scale_down'),JSON.stringify(payload.next_run.needs_settings));
assert.equal(payload.next_run.needs_settings.scale_down,'Scale-down continuity requires its scenario configuration.');
await fire('click',$('[data-action="choose-next-checks"]'));
for(const id of blocked){
  const box=$$('#command-dialog input[data-next-check]').find(input=>input.getAttribute('value')===id);
  assert(box.hasAttribute('disabled'),id);
  const row=box.closest('.export-check-row');assert(row.classList.contains('is-disabled'));
  assert.match(row.textContent,/Needs settings/);
  // The reason names checks as the catalogue does, never by their ids.
  for(const check of payload.catalog.checks){
    if(check.id.includes('_'))assert(!payload.next_run.needs_settings[id].includes(check.id),payload.next_run.needs_settings[id]);
  }
  const help=row.querySelector('.field-help');
  assert.equal(help.querySelector('p').textContent,payload.next_run.needs_settings[id]);
  assert.match(help.textContent,/Add it in giraffe ui → Choose checks, or in a config file\./);
}
// Focus starts on the first unchecked check that can be added.
const focused=document.activeElement;
assert.equal(focused.hasAttribute('disabled'),false);assert.equal(focused.checked,false);
""")


def test_every_enabled_chooser_check_yields_a_valid_command_and_every_disabled_one_does_not(runs):
    """The U6 parity test: what the chooser offers is exactly what --from accepts."""
    import contextlib
    import io

    from giraffe.cli_parser import configuration, parser

    payload = page_payload((runs / "pass" / "report.html").read_text())
    checks = list(payload["detail"]["report"]["manifest"]["config"]["checks"])
    assert any(payload["next_run"]["needs_settings"].values()) and not all(payload["next_run"]["needs_settings"].values())
    for check, reason in payload["next_run"]["needs_settings"].items():
        args = parser().parse_args(["run", "--from", str(runs / "pass"), "--checks",
                                    ",".join(dict.fromkeys([*checks, check]))])
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                configuration(args)
        except Exception:
            assert reason, check
        else:
            assert reason is None, (check, reason)


def test_command_blocks_break_lines_between_words_not_inside_flags():
    """U7: a long path may still wrap, but `--checks` or `access,serving` never split at the line end."""
    css = (ROOT / "src/giraffe/static/styles.css").read_text()
    rules = re.findall(r"([^{}]*\.command-block[^{}]*)\{([^}]*)\}", css)
    wraps = [re.search(r"overflow-wrap:\s*([\w-]+)", body) for _, body in rules]
    assert [match.group(1) for match in wraps if match] == ["break-word"]
    assert re.search(r"(^|\n)pre \{[^}]*overflow-wrap: anywhere", css)  # Other blocks keep their wrapping.


def test_check_ids_in_validator_reasons_become_catalogue_titles():
    from giraffe.report_export import _with_check_titles

    assert _with_check_titles("scale_down requires its scenario configuration.") == (
        "Scale-down continuity requires its scenario configuration.")
    assert _with_check_titles("load needs more requests than the run allows.") == (
        "Load test needs more requests than the run allows.")
    # Ordinary words that are also short check ids stay words.
    assert _with_check_titles("The request budget cannot cover the load windows.") == (
        "The request budget cannot cover the load windows.")


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
@pytest.mark.parametrize("retention", ["all", "failures", "none"])
def test_context_export_uses_the_measured_miss_for_inline_evidence(tmp_path, retention):
    from giraffe import reason_codes
    from giraffe.caps import DEFAULT_HTML_REQUEST_DETAILS
    from giraffe.models import RequestRecord
    from giraffe.reporting import write_report
    from tests.summary_fixtures import check, report

    earlier_miss = RequestRecord(id="smaller-0", target="local", fixture_id="context.long.beginning.v2",
        scenario="context", check_ids=["context"], started_at="now", status="completed", valid=True, score=False,
        output="000000", output_chars=6, input_tokens=3276,
        evaluation={"messages": [], "scorer": "exact", "expected": "CC17C4", "expected_provided": True})
    earlier = [earlier_miss.model_copy(update={"id": f"smaller-{i}"}) for i in range(DEFAULT_HTML_REQUEST_DETAILS)]
    measured = earlier_miss.model_copy(update={
        "id": "measured", "input_tokens": 3277, "output": "CC17C4. Extra text.", "output_chars": 19,
        "recall_diagnostic": "extra_text", "score_message": "Format failure: expected label with extra text.",
    })
    failures = earlier + [measured]
    context = check("context", "fail",
        "Near-limit exact answer failed at position(s): long/12000 chars/beginning (format failure: expected label with extra text).",
        reasons=[reason_codes.reason("near_limit_recall_missed", positions=["beginning"])],
        evidence_ids=[record.id for record in failures],
        metrics={"near_limit_miss_example": {"request_id": measured.id, "label": "long/12000 chars/beginning"}})
    result = report([context], overall="fail", requests=failures)
    result.manifest["config"]["retention"] = retention

    write_report(result, tmp_path)
    assert write_report_html(tmp_path).status == WRITTEN
    mount(tmp_path / "report.html", r'''
await fire('click',$('#tab-results'));
const card=$('[data-finding="local:context"]');
assert.match(card.textContent,/Near-limit exact answer failed/);
assert.deepEqual(card.querySelectorAll('.finding-question [data-request]').map(button=>button.dataset.request),['measured']);
const inline=card.querySelector('.finding-requests').textContent;
const retained=payload.detail.report.manifest.config.retention!=='none';
assert.match(inline,/expected label with extra text/i);
if(retained)assert.match(inline,/CC17C4\. Extra text\./);
else assert.doesNotMatch(inline,/CC17C4\. Extra text\./);
await fire('click',card.querySelector('[data-check="local:context"]'));
const smaller=$('[data-finding="local:context"] .finding-expanded [data-request="smaller-0"]');
assert(smaller,'the below-threshold failure remains in the full evidence list');
await fire('click',smaller);
const request=$('#request-dialog').textContent;
if(retained)assert.match(request,/000000/);
else assert.match(request,/Body not retained \(retention: none\)/);
''')


def test_print_hides_only_controls_of_the_exported_page():
    css = (ROOT / "src/giraffe/static/styles.css").read_text()
    rule = re.search(r"@media print \{ \.exported-report :is\(([^)]*)\) \{ display: none !important; \} \}", css)
    assert rule, "print rule scoped to the exported report"
    hidden = [part.strip() for part in rule.group(1).split(",")]
    assert hidden == [".export-topbar", ".export-json-note", "main .actions", ".report-toolbar", "[data-action]",
                      ".field-info", ".field-help", "dialog"]
    # Content buttons (check titles, request links) and disclosure summaries are never hidden.
    assert "button" not in hidden and not any(name in part for part in hidden
                                              for name in ("data-check", "summary", "data-request"))
    assert css.count("@media print") == 1


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_a_link_naming_another_run_keeps_only_its_tab_and_section(runs):
    """A8: the export shows one run; a hash with another run id still opens the tab and section."""
    script = """
import assert from 'node:assert/strict';
import {mountExport} from %s;
const page=await mountExport(%s,{hash:'#runs/some-other-run/performance'});
assert(page.$('#main h1'),'the run is shown');
assert.equal(page.location.hash,`#runs/${encodeURIComponent(page.payload.detail.id)}/performance`);
assert.equal(page.$('#tab-performance').getAttribute('aria-selected'),'true');
""" % (json.dumps((ROOT / "tests/export_dom.mjs").as_uri()), json.dumps(str(runs / "pass" / "report.html")))
    result = subprocess.run([node(), "--input-type=module", "-"], input=script, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr[-3000:]


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_export_clipboard_failure_selects_the_command(runs):
    script = r'''
import assert from 'node:assert/strict';
import {mountExport} from %s;
const page=await mountExport(%s,{clipboard:false});
await page.fire('click',page.$('[data-action="keep-run"]'));
await page.fire('click',page.$('[data-command-action="copy"]'));
assert.equal(page.$('[data-copy-fallback]').hasAttribute('hidden'),false);
assert.equal(page.$('[data-copy-fallback]').textContent,'Press ⌘C / Ctrl+C to copy');
''' % (json.dumps((ROOT / "tests/export_dom.mjs").as_uri()), json.dumps(str(runs / "pass" / "report.html")))
    result = subprocess.run([node(), "--input-type=module", "-"], input=script, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr[-3000:]


async def api_detail(root: Path, identifier: str, *, window: str | None = None) -> dict:
    app = create_app(root)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8787") as client:
            path = f"/api/runs/{identifier}"
            response = await client.get(path) if window is None else await client.get(
                f"{path}/performance", params={"window": window},
            )
            assert response.status_code == 200
            return response.json()


@pytest.mark.parametrize("name", ["pass", "multi", "baseline"])
def test_payload_detail_is_the_api_run_detail_without_state_written_after_the_report(runs, tmp_path, name):
    root = tmp_path / "runs"
    shutil.copytree(runs / name, root / name)
    directory = root / name
    (directory / ".keep").write_text("")
    # The same wire function serves the API and the export.
    assert run_wire.saved_run_detail(directory, load_report(directory)) == asyncio.run(api_detail(root, name))
    # The export leaves out what can change after report.json is final: keep, size, cleanup, later warnings.
    meta = json.loads((directory / ".web.json").read_text())
    assert "resources" in meta
    meta.update(error="Later warning", error_id="later-id", auto_cleanup={"deleted": []})
    (directory / ".web.json").write_text(json.dumps(meta))
    assert write_report_html(directory).status == WRITTEN
    page = (directory / "report.html").read_text()
    detail = page_payload(page)["detail"]
    for key in run_wire.VOLATILE_METADATA:
        meta.pop(key, None)
    (directory / ".web.json").write_text(json.dumps(meta))
    (directory / ".keep").unlink()
    expected = asyncio.run(api_detail(root, name))
    left_out = {"kept", "bytes", *run_wire.VOLATILE_METADATA}
    assert detail == {key: value for key, value in expected.items() if key not in left_out}
    assert not left_out & set(detail)
    assert "Later warning" not in page and "later-id" not in page


def test_export_has_a_strict_csp_and_loads_nothing_from_the_network(runs):
    html = (runs / "pass" / "report.html").read_text()
    assert f'<meta http-equiv="Content-Security-Policy" content="{CSP.replace(chr(39), "&#x27;")}">' in html
    assert "default-src 'none'" in CSP and "connect-src" not in CSP
    assert not re.search(r"<link\b", html) and not re.search(r"\ssrc=", html)
    imports = json.loads(re.search(r'<script type="importmap">(.*?)</script>', html, re.S).group(1))["imports"]
    assert set(imports) == {"giraffe:run-view", "giraffe:report-view"}
    assert all(url.startswith("data:text/javascript;base64,") for url in imports.values())
    css = re.search(r"<style>(.*?)</style>", html, re.S).group(1)
    assert all(url.startswith(("data:", "'data:", '"data:')) for url in re.findall(r"url\(([^)]*)\)", css))
    # Outside the payload, the only http(s) strings are the SVG namespace inside data: URLs.
    outside = re.sub(r'<script type="application/json" id="giraffe-report">.*?</script>', "", html, flags=re.S)
    assert set(re.findall(r"https?://[^\s'\")]+", outside)) <= {"http://www.w3.org/2000/svg"}
    assert "fetch(" not in (ROOT / "src/giraffe/static/report-view.mjs").read_text()


def injected_run(source: Path, target: Path) -> Path:
    shutil.copytree(source, target)
    report = json.loads((target / "report.json").read_text())
    record = next(r for r in report["requests"] if r.get("check_ids"))
    text = " ".join(INJECTION)
    record["output"] = text
    for message in (record.get("evaluation") or {}).get("messages") or []:
        message["content"] = text
    report["checks"][0]["summary"] = text
    report["checks"][0]["status"] = "fail"
    report["checks"][0]["evidence_ids"] = [record["id"]]
    report["warnings"] = [text]
    (target / "report.json").write_text(json.dumps(report))
    assert write_report_html(target).status == WRITTEN
    return target


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_untrusted_text_stays_inert_in_the_export_and_its_payload(runs, tmp_path):
    directory = injected_run(runs / "pass", tmp_path / "evil")
    html = (directory / "report.html").read_text()
    assert "</script><script>alert" not in html and "onerror=alert" not in html and "<!-- open" not in html
    # The payload element is one JSON string of base64; plain JSON payloads escape too.
    plain = script_json({"text": " ".join(INJECTION)})
    assert "<" not in plain and ">" not in plain and " " not in plain and "&" not in plain
    assert json.loads(plain)["text"] == " ".join(INJECTION)
    assert unpacked_payload(packed_payload({"text": INJECTION}))["text"] == INJECTION
    mount(directory / "report.html", r'''
const all=node=>[node,...node.childNodes.flatMap(all)];
const dangerous=()=>all(document.body).filter(node=>node.nodeType===1&&(['SCRIPT','IMG'].includes(node.tagName)||node.attributes.some(({name})=>name.startsWith('on'))));
assert(text().includes('</script><script>alert(1)</script>'));
assert.deepEqual(dangerous(),[]);
const request=$('[data-request]');assert(request,'inline evidence request');
await fire('click',request);
assert($('#request-dialog').open);
assert($('#request-dialog').textContent.includes('"><img src=x onerror=alert(1)>'));
assert.deepEqual(dangerous(),[]);
''')


def test_html_report_respects_the_per_run_storage_limit(runs, tmp_path):
    directory = tmp_path / "limited"
    shutil.copytree(runs / "pass", directory)
    result = write_report_html(directory, max_run_storage=(directory / "report.json").stat().st_size + 10)
    assert result.status == SKIPPED and result.path is None
    assert not (directory / "report.html").exists()  # The older page described the same report but no longer fits.
    assert result.warning.startswith("HTML report skipped: report.html (")
    assert "report.json is complete" in result.warning


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_cli_report_recovers_an_interrupted_run_and_writes_its_html(tmp_path, monkeypatch):
    from tests.test_ci_cli import interrupted_cli_run

    directory = interrupted_cli_run.__wrapped__(tmp_path, monkeypatch)
    assert main(["report", str(directory)]) == 0
    assert (directory / "report.json").is_file() and (directory / "report.html").is_file()
    mount(directory / "report.html", r'''
assert.match(text(),/Requests: 2 sent \(recovered; may be incomplete\)/);
assert.match(text(),/1\s*counted toward Maximum requests/);
''')


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
async def test_ui_started_run_writes_report_html_and_download_serves_it(tmp_path, monkeypatch):
    from tests.test_web import browser, finished, start, successful_runner

    monkeypatch.setattr("giraffe.web.run_suite", successful_runner)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        assert (await finished(client, identifier))["state"] == "completed"
        path = tmp_path / identifier / "report.html"
        for _ in range(200):
            if path.is_file():
                break
            await asyncio.sleep(0.01)
        assert path.is_file()
        download = await client.get(f"/api/runs/{identifier}/report.html")
        assert download.status_code == 200 and download.content == path.read_bytes()
        # A changed report.json (for example after a comparison) is never served a stale page.
        report_path = tmp_path / identifier / "report.json"
        report_path.write_bytes(report_path.read_bytes() + b"\n")
        fresh = await client.get(f"/api/runs/{identifier}/report.html")
        assert fresh.status_code == 200 and b'id="giraffe-report"' in fresh.content and fresh.content != download.content


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
@pytest.mark.parametrize("with_html", [True, False], ids=["existing-html", "json-only"])
async def test_saved_compare_and_html_download_without_recovery_control_ids(tmp_path, with_html):
    from giraffe.reporting import write_report
    from tests.test_baseline_comparability import _recovery_report
    from tests.test_web import browser

    def recovery_users(report):
        return report["checks"][0]["metrics"]["multi_user"]["windows"][-1]["recovery"]["users"]

    for name in ("before", "after"):
        run = _recovery_report()
        run.run_id = name
        write_report(run, tmp_path / name)
    current = tmp_path / "after"
    if with_html:
        assert write_report_html(current).status == WRITTEN
    path = current / "report.json"
    original = json.loads(path.read_bytes())
    users = recovery_users(original)
    del users[0]["control_request_ids"]
    path.write_text(json.dumps(original), encoding="utf-8")

    async with browser(tmp_path) as client:
        baseline = await client.post("/api/baselines", json={"run_id": "before", "name": "Before"})
        assert baseline.status_code == 201, baseline.text
        baseline_id = baseline.json()["id"]
        compared = await client.post("/api/runs/after/compare", json={"baseline_id": baseline_id})
        assert compared.status_code == 200, compared.text
        assert compared.json()["warning"] is None
        saved = json.loads(path.read_bytes())
        assert recovery_users(saved) == users
        comparison = saved["baseline"]
        assert comparison["saved_baseline_id"] == baseline_id
        assert comparison["status"] == "inconclusive" and comparison["comparability"] == "unknown"
        reason, = comparison["targets"][0]["reason_details"]
        assert (reason["code"], reason["side"]) == ("user_delivery_incomplete", "current")

        page = current / "report.html"
        assert page_payload(page.read_text(encoding="utf-8"))["detail"]["baseline_id"] == baseline_id
        if not with_html:
            # Compare writes a page in both cases. Exercise on-demand rendering as well as reuse.
            page.unlink()
        download = await client.get("/api/runs/after/report.html")
        assert download.status_code == 200, download.text
    detail = page_payload(download.text)["detail"]
    assert detail["baseline_id"] == baseline_id
    assert recovery_users(detail["report"]) == users
    downloaded = tmp_path / "download.html"
    downloaded.write_bytes(download.content)
    mount(downloaded, r'''
await fire('click',$('[data-check="local:multi_user"]'));
const table=$$('[aria-label]').find(el=>el.getAttribute('aria-label')==='Per-user recovery');
const users=payload.detail.report.checks[0].metrics.multi_user.windows.at(-1).recovery.users;
const links=row=>row.querySelectorAll('[data-request]').map(button=>button.dataset.request);
assert.deepEqual(table.querySelectorAll('tbody tr').map(links),
  users.map(u=>[...(u.control_request_ids||[]),...u.sustained_request_ids,...u.lighter_request_ids]));
''')


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_cli_storage_limit_skips_html_with_one_warning(tmp_path, capsys):
    with FakeEndpoint() as endpoint:
        output = tmp_path / "limited"
        code = run(["--url", endpoint.url, "--model", "fake-model", "--checks", "access",
                    "--max-run-storage", "200000", "--output", str(output)])
    assert code == 0
    assert (output / "report.json").is_file() and not (output / "report.html").exists()
    err = capsys.readouterr().err
    text = " ".join(err.split())  # warnings wrap to the terminal width
    assert text.count("Warning: HTML report skipped") == 1 and text.count("report.json is complete") == 1
    # One user-facing warning: no log record repeats it on the terminal. The stage line comes first.
    assert re.findall(r"^ +\S+  Writing report\.html$", err, re.M) and text.count("report.html") == 2
    assert err.index("Writing report.html") < err.index("Warning: HTML report skipped")
    assert "report.json is complete" in json.loads((output / ".web.json").read_text())["error"]


def test_max_run_storage_help_names_both_report_files(capsys):
    with pytest.raises(SystemExit):
        main(["run", "--help-all"])
    assert "Limit for report.json and report.html per run on disk" in " ".join(capsys.readouterr().out.split())


def export_text(directory: Path) -> str:
    """report.html with its payload decompressed: everything the exported page can show."""
    html = (Path(directory) / "report.html").read_text()
    embedded = re.search(r'<script type="application/json" id="giraffe-report">(.*?)</script>', html, re.S).group(1)
    return html + json.dumps(unpacked_payload(json.loads(embedded)), ensure_ascii=False)


def page_payload(html: str) -> dict:
    """The payload of an exported page's text."""
    embedded = re.search(r'<script type="application/json" id="giraffe-report">(.*?)</script>', html, re.S).group(1)
    return unpacked_payload(json.loads(embedded))


def rendered_text(directory: Path, *, hash: str = "", checks: bool = True, selector: str = "#main") -> str:
    """The text of the exported page as the browser shows it (run-view rendered from the embedded payload).

    The text after selecting each check in turn is included (check details show for the selected
    check), and every <details> is opened, as a reader expanding the page would.
    """
    script = """
import {mountExport} from %s;
const page=await mountExport(%s,{hash:%s});
const main=page.document.querySelector('#main'),texts=[];
const read=()=>{for(const details of main.querySelectorAll('details'))details.setAttribute('open','');texts.push(page.document.querySelector(%s).textContent);};
read();
const ids=%s?[...new Set(main.querySelectorAll('[data-check]').map(node=>node.dataset.check))]:[];
for(const id of ids){await page.fire('click',main.querySelectorAll('[data-check]').find(node=>node.dataset.check===id));read();}
console.log(JSON.stringify(texts.join('\\n')));
""" % (json.dumps((ROOT / "tests/export_dom.mjs").as_uri()), json.dumps(str(Path(directory) / "report.html")),
       json.dumps(hash), json.dumps(selector), json.dumps(checks))
    result = subprocess.run([node(), "--input-type=module", "-"], input=script, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("outcome", ["pass", "fail", "stopped"])
def test_the_page_without_javascript_leads_with_the_cli_and_run_page_headline(tmp_path, capsys, outcome):
    """A7: the noscript fallback uses run_headline, the Python port of the run page's mainFinding."""
    from giraffe.reporting import write_report
    from giraffe.summary_model import run_headline
    from tests.summary_fixtures import check, report

    value = report([check("access", "pass"), check("correctness", "fail" if outcome == "fail" else "pass")],
                   overall="fail" if outcome == "fail" else "pass",
                   **({"abort_reason": "cancelled by user"} if outcome == "stopped" else {}))
    value.checks[1].metrics = {"scored": 4, "correct": 1} if outcome == "fail" else {}
    directory = tmp_path / "run"
    write_report(value, directory)
    assert write_report_html(directory).status == WRITTEN
    page = (directory / "report.html").read_text()
    headline = re.search(r'<noscript><main class="export-noscript"><h1>([^<]*)</h1>', page).group(1)
    assert headline == run_headline(value) == {"pass": "Selected acceptance checks passed",
                                               "fail": "Answer correctness: 1 of 4 correct",
                                               "stopped": "Stopped by you"}[outcome]
    assert main(["report", str(directory)]) == 0
    assert capsys.readouterr().out.splitlines()[0].split("  ", 1)[1] == headline


def _report_rows(out: str) -> dict[str, str]:
    lines = out.splitlines()
    section = lines[lines.index("Report") + 1:]
    return dict(line.strip().split(None, 1) for line in section if line.startswith("  ") and line.strip())


@pytest.mark.realtime(reason="renders the export in a child process and mounts it in a Node subprocess")
def test_the_report_section_names_report_html_whenever_it_was_written(tmp_path, monkeypatch, capsys):
    """A9: the HTML row is the page written (or the run's current page); otherwise the command that writes it."""
    from tests.test_ci_cli import interrupted_cli_run

    with FakeEndpoint() as endpoint:
        common = ["run", "--url", endpoint.url, "--model", "fake-model", "--checks", "access"]
        for name, extra in (("written", []), ("no-html", ["--no-html"]), ("limited", ["--max-run-storage", "200000"])):
            capsys.readouterr()
            assert main([*common, "--output", str(tmp_path / name), *extra]) == 0
            rows = _report_rows(capsys.readouterr().out)
            assert rows["JSON"] == str((tmp_path / name / "report.json").resolve())
            if name == "written":
                assert rows["HTML"] == str((tmp_path / name / "report.html").resolve())
            else:
                assert not (tmp_path / name / "report.html").exists()
                assert rows["HTML"] == f"giraffe report {(tmp_path / name).resolve()} --html"
    directory = interrupted_cli_run.__wrapped__(tmp_path / "recovered", monkeypatch)
    capsys.readouterr()
    assert main(["report", str(directory)]) == 0  # recovers the run and writes its page once
    assert _report_rows(capsys.readouterr().out)["HTML"] == str((directory / "report.html").resolve())


def test_recovery_never_replaces_a_file_at_report_html_that_is_not_a_giraffe_page(tmp_path, monkeypatch, capsys):
    """The recovery's page write runs the write guard like every other; a refusal is a not-written warning."""
    from tests.test_ci_cli import interrupted_cli_run

    plain = interrupted_cli_run.__wrapped__(tmp_path / "plain", monkeypatch)
    assert main(["report", str(plain)]) == 0
    expected = capsys.readouterr()
    directory = interrupted_cli_run.__wrapped__(tmp_path / "guarded", monkeypatch)
    stranger = b'{"not": "a Giraffe page"}\n'
    (directory / "report.html").write_bytes(stranger)
    assert main(["report", str(directory)]) == 0  # the same exit code as a recovery that writes its page
    out, err = capsys.readouterr()
    assert (directory / "report.html").read_bytes() == stranger and (directory / "report.json").is_file()
    warning = f"report.html not written: {directory / 'report.html'} exists and is not a Giraffe HTML report"
    assert " ".join(err.split()).count("Warning: " + warning) == 1
    assert warning in json.loads((directory / ".web.json").read_text())["error"]
    assert _report_rows(out)["HTML"] == f"giraffe report {directory.resolve()} --html"
    assert out.splitlines()[0] == expected.out.splitlines()[0]


@pytest.mark.realtime(reason="opens a standalone report in the Node export renderer")
def test_export_of_incompatible_saved_runs_shows_what_blocked_measurements(tmp_path):
    from giraffe.reporting import compare_baseline, write_report
    from tests.test_reporting import make_report

    before, after = make_report("before"), make_report("after")
    after.manifest["config"]["targets"][0]["url"] += "?api-version=2024-02-01"
    write_report(compare_baseline(after, before), tmp_path)
    assert write_report_html(tmp_path).status == WRITTEN
    page = tmp_path / "report.html"
    fallback = page.read_text().partition("<noscript>")[2].partition("</noscript>")[0]
    assert "Baseline comparison: Inconclusive" in fallback
    assert "Current acceptance: Passed · Reference acceptance: Passed" in fallback
    assert "The current run added ?api-version=2024-02-01." in fallback
    mount(page, r"""
const summary=$('.comparison-summary'),reason=summary.querySelector('.comparison-summary-reason');
assert.equal($('#main h1').textContent,'Selected acceptance checks passed');
assert.match(summary.textContent,/Baseline comparison: Inconclusive/);
assert.match(summary.textContent,/Current acceptance: Passed/);
assert.match(summary.textContent,/Reference acceptance: Passed/);
assert.match(reason.textContent,/The current run added \?api-version=2024-02-01\./);
assert.equal(reason.closest('details,[popover],[hidden]'),null);
assert.equal(summary.querySelectorAll('a').length,2);
assert.match(summary.querySelector('[data-comparison-summary-section="answer-changes"]').textContent,/No comparable grades/);
assert.equal(summary.querySelector('.comparison-summary-values'),null);
await fire('click',summary.querySelector('[data-comparison-summary-section="comparison"]'));
assert($('#report-baseline-reference').open);
assert.match($('#baseline-content').textContent,/No measurements were compared/);
assert.doesNotMatch($('#baseline-content').textContent,/0 with warnings/);
""")
