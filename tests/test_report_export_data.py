"""The data the exported page embeds: each piece is the UI wire's own value, bounded."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from giraffe import report_export, resources, run_wire
from giraffe.caps import DEFAULT_HTML_REQUEST_DETAILS
from giraffe.cli_parser import load_report
from giraffe.conditions import ConditionRequestIndex
from giraffe.models import CheckResult, RequestRecord, RunReport
from giraffe.reporting import compare_baseline, scenario_measurements, write_report
from tests.performance_fixture import synthetic_report_1000

ROOT = Path(__file__).parents[1]


def record(rid, scenario="warm", **values):
    base = dict(id=rid, target="local", fixture_id="f", scenario=scenario, check_ids=["correctness"],
                started_at="2026-10-20T00:00:00Z", status="completed", valid=True, elapsed_ms=100)
    return RequestRecord(**(base | values))


def test_scenario_measurements_count_every_outcome_and_use_valid_completions_for_latency():
    report = RunReport(run_id="r", started_at="2026-10-20T00:00:00Z", finished_at="2026-10-20T00:00:10Z",
                       overall="fail", manifest={"config": {"targets": [{"name": "local", "model": "m", "url": "http://x"}]}},
                       requests=[record("a", elapsed_ms=100, first_output_ms=10, score=True),
                                 record("b", elapsed_ms=300, first_output_ms=30, score=False),
                                 record("c", status="failed", valid=False, elapsed_ms=5),
                                 record("d", status="timeout", valid=False, elapsed_ms=9000),
                                 record("e", status="cancelled", valid=False, elapsed_ms=1),
                                 record("f", scenario="cold", elapsed_ms=50)])
    rows = {row["scenario"]: row for row in scenario_measurements(report)}
    warm = rows["warm"]
    assert (warm["requests"], warm["valid"], warm["errors"], warm["timeouts"], warm["cancelled"]) == (5, 2, 1, 1, 1)
    assert warm["latency_p50_ms"] == pytest.approx(200) and warm["first_output_p50_ms"] == pytest.approx(20)
    assert rows["cold"]["requests"] == 1 and rows["cold"]["first_output_p50_ms"] is None
    assert [row["scenario"] for row in scenario_measurements(report)] == ["warm", "cold"]  # first-seen order
    # The run detail wire carries the same rows.
    assert run_wire.api_report(report)["scenario_measurements"] == scenario_measurements(report)


def test_embedded_requests_keep_every_failing_check_first_and_are_bounded_by_checks_not_requests():
    requests = [record(f"ok-{index}") for index in range(400)]
    failing = [record(f"bad-{index}", score=False) for index in range(15)]
    checks = [CheckResult(id="correctness", target="local", title="c", status="fail", summary="s",
                          evidence_ids=[r.id for r in failing] + ["ok-1", "ok-2"]),
              CheckResult(id="serving", target="local", title="s", status="pass", summary="s", evidence_ids=["ok-3"])]
    report = RunReport(run_id="r", started_at="2026-10-20T00:00:00Z", finished_at="2026-10-20T00:00:10Z",
                       overall="fail", manifest={}, checks=checks, requests=requests + failing)
    ids = report_export.embedded_request_ids(report)
    assert ids[:report_export.FINDING_RECORDS_PER_CHECK] == [r.id for r in failing][:report_export.FINDING_RECORDS_PER_CHECK]
    assert "ok-3" not in ids[:report_export.FINDING_RECORDS_PER_CHECK]  # A passing check adds no inline evidence.
    bound = report_export.FINDING_RECORDS_PER_CHECK * len(checks) + report_export.DEFAULT_HTML_REQUEST_DETAILS
    assert len(ids) <= bound and len(set(ids)) == len(ids)
    bigger = report.model_copy(update={"requests": [record(f"more-{i}") for i in range(4000)] + requests + failing})
    assert len(report_export.embedded_request_ids(bigger)) == len(ids)


def test_each_failing_check_embeds_its_own_first_failures_beyond_the_shared_list():
    """More failing evidence than the run-wide list holds: every failing check still gets its own records."""
    per_check = report_export.FINDING_RECORDS_PER_CHECK + 5
    names = ("correctness", "json", "serving")
    failing = {name: [record(f"{name}-bad-{index}", score=False, check_ids=[name]) for index in range(per_check)]
               for name in names}
    passing = [record(f"ok-{index}") for index in range(50)]
    checks = [CheckResult(id=name, target="local", title=name, status="fail", summary="s",
                          evidence_ids=["ok-0", *(r.id for r in failing[name])]) for name in names]
    report = RunReport(run_id="r", started_at="2026-10-20T00:00:00Z", finished_at="2026-10-20T00:00:10Z",
                       overall="fail", manifest={}, checks=checks,
                       requests=passing + [r for name in names for r in failing[name]])
    assert len(names) * per_check > DEFAULT_HTML_REQUEST_DETAILS
    ids = report_export.embedded_request_ids(report)
    for name in names:
        # Each check's failures come before its passing evidence, up to its own limit.
        assert set(r.id for r in failing[name][:report_export.FINDING_RECORDS_PER_CHECK]) <= set(ids), name
    assert len(ids) <= report_export.FINDING_RECORDS_PER_CHECK * len(names) + DEFAULT_HTML_REQUEST_DETAILS


def many_windows() -> RunReport:
    report = synthetic_report_1000()
    for index, row in enumerate(report.requests):
        row.scenario = row.condition_id = f"stage_{index % 55}"
    return report


def test_performance_selections_are_the_wire_values_stored_once_with_shared_series():
    report = many_windows()
    selections = report_export.performance_selections(report)
    default = run_wire.saved_performance(report)
    target = default["selected_target"]
    stored = selections["values"][selections["keys"]["|"]]
    series = default["targets"][0].pop("request_series")
    assert stored == default and selections["series"][target] == series
    windows = default["targets"][0]["windows"]
    assert len(windows) > report_export.EMBEDDED_WINDOWS_PER_TARGET
    embedded = [item["id"] for item in windows if f"{target}|{item['id']}" in selections["keys"]]
    assert embedded[:report_export.EMBEDDED_WINDOWS_PER_TARGET] == [item["id"] for item in windows][:report_export.EMBEDDED_WINDOWS_PER_TARGET]
    assert default["targets"][0]["default_window"] in embedded
    beyond = [item["id"] for item in windows if item["id"] not in embedded]
    assert beyond and all(selections["errors"][f"{target}|{window}"] == report_export.WINDOW_NOT_EMBEDDED for window in beyond)
    # Identical selections are stored once; each embedded selection equals its wire value.
    assert len(selections["values"]) == len({json.dumps(v, sort_keys=True) for v in selections["values"]})
    for window in embedded[:5]:
        wire = run_wire.saved_performance(report, target=target, window=window)
        wire["targets"][0].pop("request_series")
        assert selections["values"][selections["keys"][f"{target}|{window}"]] == wire


def test_an_unknown_selection_is_recorded_as_its_wire_error(monkeypatch):
    report = synthetic_report_1000()

    def failing(report, target=None, window=None):
        if window == "broken":
            raise ValueError("Unknown measurement window")
        return original(report, target=target, window=window)

    original = run_wire.saved_performance
    monkeypatch.setattr(run_wire, "saved_performance", failing)
    value = original(report)
    value["targets"][0]["windows"].append({"id": "broken"})
    monkeypatch.setattr(run_wire, "saved_performance", lambda report, target=None, window=None, **_:
                        value if window is None else failing(report, target, window))
    selections = report_export.performance_selections(report)
    assert selections["errors"][f"{value['selected_target']}|broken"] == "Unknown measurement window"


def condition_run(tmp_path) -> tuple[RunReport, dict]:
    report = synthetic_report_1000()
    statuses = ["failed", "timeout", "cancelled"]
    for index, row in enumerate(report.requests[:60]):
        if index % 4 == 3:
            row.status, row.valid = statuses[index % 3], False
        row.score = None if index % 5 == 0 else index % 2 == 0
    report.observations["targets"]["SYNTHETIC"]["conditions"][0]["planned"] = 95  # placeholders for unsent work
    write_report(report, tmp_path / "run")
    saved = load_report(tmp_path / "run")
    return saved, run_wire.saved_run_detail(tmp_path / "run", saved, stable=True)


def test_condition_pages_use_the_detail_rows_and_every_request(tmp_path):
    report, detail = condition_run(tmp_path)
    pages = report_export.condition_pages(report, detail)
    assert pages["status_aliases"]["timeout"] == "timed_out" and "unscored" in pages["status_filters"]
    first = next(page for page in pages["pages"] if page["condition_id"] == "synthetic_stage_0")
    assert len(first["rows"]) == 95 and first["placeholder_rows"] is True
    assert sum(row["status"] == "not_started" for row in first["rows"]) == 15
    # The summaries are the detail's merged rows, not a second read of .web.json.
    index = ConditionRequestIndex.from_report(report)
    for summary in detail["report"]["conditions"]:
        index.summary({**summary, "status": summary["lifecycle_status"]})
    assert first["totals"] == index.page("synthetic_stage_0", target="SYNTHETIC")["totals"]


def test_condition_pages_raise_instead_of_skipping_a_broken_condition(tmp_path, monkeypatch):
    report, detail = condition_run(tmp_path)

    def broken(self, condition_id, *, target=None):
        raise ValueError("Condition IDs are target-local; select a target with ?target=.")

    monkeypatch.setattr(ConditionRequestIndex, "all_rows", broken)
    with pytest.raises(ValueError):
        report_export.condition_pages(report, detail)


@pytest.mark.realtime(reason="renders the export in a Node subprocess")
def test_export_condition_paging_matches_the_server_index(tmp_path):
    """report-view's conditionPage applies the same status and page rules as ConditionRequestIndex.page."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to page conditions in the export")
    report, detail = condition_run(tmp_path)
    pages = report_export.condition_pages(report, detail)
    index = ConditionRequestIndex.from_report(report)
    for summary in detail["report"]["conditions"]:
        index.summary({**summary, "status": summary["lifecycle_status"]})
    statuses = [None, "all", "running", "passed", "failed", "timed_out", "not_started", "cancelled", "unscored",
                "timeout", "pass", "fail", "not-started", "bogus"]
    cases, expected = [], []
    for page in pages["pages"][:3]:
        for status in statuses:
            for page_size in (10, 25, 50):
                for number in (1, 2, 9, 99):
                    cases.append({"conditionId": page["condition_id"], "target": page["target"], "status": status,
                                  "page": number, "pageSize": page_size})
                    try:
                        expected.append(index.page(page["condition_id"], target=page["target"], status=status,
                                                   page=number, page_size=page_size))
                    except ValueError as error:
                        expected.append({"error": str(error)})
    cases.append({"conditionId": "missing", "target": None, "status": None, "page": 1, "pageSize": 10})
    expected.append({"error": "Unknown condition"})
    script = r"""
import {registerHooks} from 'node:module';
registerHooks({resolve(specifier,context,next){return specifier==='giraffe:run-view'?{url:RUN_VIEW,shortCircuit:true}:next(specifier,context);}});
const {conditionPage}=await import(REPORT_VIEW);
const conditions=CONDITIONS,cases=CASES;
console.log(JSON.stringify(cases.map(query=>{try{return conditionPage(conditions,query);}catch(error){return {error:error.message};}})));
""".replace("RUN_VIEW", json.dumps((ROOT / "src/giraffe/static/run-view.mjs").as_uri())).replace(
        "REPORT_VIEW", json.dumps((ROOT / "src/giraffe/static/report-view.mjs").as_uri())).replace(
        "CONDITIONS", json.dumps(pages)).replace("CASES", json.dumps(cases))
    result = subprocess.run([node, "--input-type=module", "-"], input=script, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == json.loads(json.dumps(expected))


def test_export_meta_carries_no_absolute_home_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    report, _ = condition_run(tmp_path)
    payload = report_export.export_payload(report, tmp_path / "run", source_sha256="0" * 64,
                                           generated_at="2026-11-29T00:00:00+00:00")
    assert payload["meta"]["source"] == {"report_sha256": "0" * 64, "run_dir": "~/run"}
    assert str(tmp_path) not in json.dumps({key: payload[key] for key in ("next_run", "meta")})


def test_host_memory_comparison_and_export_keep_only_public_evidence(tmp_path, capsys):
    from giraffe.cli import main

    gib = 1024**3
    sentinel = "PRIVATE-HOST-ROUTE"
    baseline = synthetic_report_1000()
    current = baseline.model_copy(deep=True, update={"run_id": "current"})
    target = "SYNTHETIC"
    swap = {"state": "not_measured", "reason": "The host exporter returned no fresh matching swap samples."}

    for report, peak in ((baseline, 20), (current, 15)):
        report.observations["targets"][target]["host_memory"] = {
            "scope": "host-wide", "source": "node_exporter", "private_route": sentinel,
            "host": {"label": "gpu node", "os": "Linux", "reported_node": sentinel},
            "window": {"definition": "node_exporter scrapes while this target's requests ran",
                       "interval_seconds": 5.0, "elapsed_seconds": 10.0,
                       "started_at": "2026-10-20T00:00:00Z", "finished_at": "2026-10-20T00:00:10Z",
                       "requests": 1000, "cut_requests": 0, "overlapping_targets": False,
                       "workload": {"load": 1000, sentinel: 1}, "routing": {"via": sentinel}},
            "ram": {"definition": "linux-memtotal-minus-memavailable", "unit": "bytes",
                    "start_used_bytes": 10 * gib, "peak_used_bytes": peak * gib,
                    "peak_total_bytes": 64 * gib, "end_used_bytes": 12 * gib,
                    "samples": 3, "attempted": 3, "coverage_complete": True, "metadata": [sentinel]},
            "swap": {**swap, "raw_sample": sentinel},
        }

    compared = compare_baseline(current, baseline)
    entry = compared.baseline["targets"][0]["host_memory"]
    assert sentinel not in json.dumps(entry)
    assert compared.overall == current.overall
    assert entry["metrics"]["ram"]["difference_bytes"] == -5 * gib
    assert (entry["metrics"]["ram"]["baseline"]["peak_used_bytes"],
            entry["metrics"]["ram"]["current"]["peak_used_bytes"]) == (20 * gib, 15 * gib)
    assert entry["metrics"]["swap"]["reason"] == (
        "Not measured in either run: the host exporter returned no fresh matching swap samples")

    # A saved comparison can contain unrelated fields even if new comparisons project them.
    entry["private_route"] = sentinel
    entry["metrics"]["ram"]["private_route"] = sentinel
    entry["metrics"]["ram"]["current"]["private_route"] = sentinel
    entry["metrics"]["swap"]["difference_bytes"] = sentinel
    entry["baseline"]["window"]["elapsed_seconds"] = {"raw": sentinel}
    entry["metrics"]["ram"]["current"]["end_used_bytes"] = 2**1024
    write_report(baseline, tmp_path / "before")
    write_report(compared, tmp_path / "after")
    saved = load_report(tmp_path / "after")
    api = run_wire.api_report(saved)
    payload = report_export.export_payload(saved, tmp_path / "after", source_sha256="0" * 64)
    assert sentinel not in json.dumps(api)
    assert sentinel not in json.dumps(payload)
    assert payload["detail"]["report"]["baseline"] == api["baseline"]
    memory = api["observations"]["targets"][target]["host_memory"]
    assert memory["source"] == "node_exporter" and memory["host"] == {"label": "gpu node", "os": "Linux"}
    assert memory["window"] == {
        "definition": "node_exporter scrapes while this target's requests ran",
        "interval_seconds": 5.0, "elapsed_seconds": 10.0,
        "started_at": "2026-10-20T00:00:00Z", "finished_at": "2026-10-20T00:00:10Z",
        "requests": 1000, "cut_requests": 0, "overlapping_targets": False,
    }
    assert memory["ram"] == {
        "definition": "linux-memtotal-minus-memavailable", "unit": "bytes",
        "start_used_bytes": 10 * gib, "peak_used_bytes": 15 * gib,
        "peak_total_bytes": 64 * gib, "end_used_bytes": 12 * gib,
        "samples": 3, "attempted": 3, "coverage_complete": True,
    }
    assert memory["swap"] == swap
    public_comparison = api["baseline"]["targets"][0]["host_memory"]
    assert public_comparison["metrics"]["ram"]["difference_bytes"] == -5 * gib
    assert "end_used_bytes" not in public_comparison["metrics"]["ram"]["current"]
    assert saved.observations["targets"][target]["host_memory"]["window"]["workload"]["load"] == 1000

    main(["compare", str(tmp_path / "after" / "report.json"), "--baseline",
          str(tmp_path / "before" / "report.json"), "--output-format", "json"])
    output = capsys.readouterr().out
    assert sentinel not in output
    assert json.loads(output)["host_memory"][target]["metrics"]["ram"]["difference_bytes"] == -5 * gib


@pytest.mark.parametrize(("missing", "reason"), [
    ("workload", "request coverage"),
    ("interval_seconds", "Sampling source, window, or interval is missing"),
    ("samples", "Host-reading counts are missing"),
])
def test_host_memory_cannot_compare_runs_with_missing_evidence(missing, reason):
    ram = {"definition": "linux-memtotal-minus-memavailable", "unit": "bytes",
           "start_used_bytes": 1, "peak_used_bytes": 2, "peak_total_bytes": 4,
           "samples": 2, "attempted": 2, "coverage_complete": True}
    window = {"definition": "test window", "interval_seconds": 5, "requests": 3, "cut_requests": 0,
              "workload": {"serving": 3}}
    (ram if missing == "samples" else window).pop(missing)
    record = {"source": "node_exporter", "window": window, "ram": ram}
    comparison = resources.host_memory_comparison(record, record)
    metric = comparison["metrics"]["ram"]
    assert metric["baseline"]["peak_used_bytes"] == metric["current"]["peak_used_bytes"] == 2
    assert metric["difference_bytes"] is None
    assert reason in metric["reason"] and "Rerun" in metric["reason"]
