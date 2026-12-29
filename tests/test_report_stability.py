"""Stored default summaries survive upgrades; alternate selections use evidence."""
import json
import re
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from giraffe import __version__
from giraffe.capabilities import capabilities
from giraffe.models import (CURRENT_SCHEMA, RunConfig, RunReport,
                            is_supported_schema)
from giraffe.performance import build_performance, refresh_performance
from giraffe.reporting import _portable_json_chunks, _report_json_chunks, compare_baseline
from tests.check_text import shown
from tests.test_reporting import baseline_check, make_report

FIXTURES = Path(__file__).parent / "fixtures"


def without_series(performance):
    return {**performance, "targets": [{key: value for key, value in target.items() if key != "request_series"}
                                       for target in performance.get("targets", [])]}


@pytest.mark.parametrize("chunks", [_report_json_chunks, _portable_json_chunks])
def test_saved_default_derived_values_are_used_without_recomputation(chunks, monkeypatch):
    from giraffe import conditions
    report = make_report(count=5)
    raw = json.loads("".join(chunks(report)))
    assert raw["schema_version"] == CURRENT_SCHEMA
    assert raw["performance"] == without_series(report.performance)
    assert all("request_series" not in target for target in raw["performance"]["targets"])
    # Distinct values prove loading does not silently regenerate a plausible copy.
    raw["conditions"][0]["saved_marker"] = "original aggregate"
    target = raw["performance"]["targets"][0]
    target["summaries"][target["default_window"]]["metrics"]["response_latency"]["value"] = 987654
    expected = deepcopy(raw["performance"])
    monkeypatch.setattr(conditions, "aggregate_conditions", lambda _: pytest.fail("stored conditions recomputed"))
    saved = RunReport.model_validate(raw)
    assert without_series(saved.performance) == expected
    assert saved.conditions == raw["conditions"]
    assert "derived_recomputed" not in saved.observations
    assert without_series(build_performance(saved)) == expected
    assert refresh_performance(saved).performance == saved.performance
    # Explicit selections intentionally use the retained measurement evidence.
    assert build_performance(saved, target="local")["targets"][0]["summaries"][target["default_window"]]["metrics"]["response_latency"]["value"] != 987654


@pytest.mark.parametrize("version", [9, "9"])
def test_supported_saved_schema_forms_load_as_current_string(version):
    raw = json.loads("".join(_report_json_chunks(make_report())))
    raw["schema_version"] = version
    assert is_supported_schema(version)
    assert RunReport.model_validate(raw).schema_version == "9"


@pytest.mark.parametrize("version", [2, 3, 4, 5, "5", 6, "6", 7, "7", 8, "8"])
def test_older_saved_schemas_ask_for_a_rerun(version):
    raw = json.loads("".join(_report_json_chunks(make_report())))
    raw["schema_version"] = version
    assert not is_supported_schema(version)
    with pytest.raises(ValidationError, match=rf"saved by an older Giraffe \(report schema {version}\); rerun it"):
        RunReport.model_validate(raw)


def test_older_saved_schema_is_rejected_by_cli_and_listed_unsupported_by_web(tmp_path):
    from fastapi.testclient import TestClient
    from giraffe.cli import load_report
    from giraffe.web import create_app
    raw = json.loads("".join(_report_json_chunks(make_report())))
    raw["schema_version"] = "5"
    directory = tmp_path / "old-run"
    directory.mkdir()
    (directory / "report.json").write_text(json.dumps(raw))
    message = "This run was saved by an older Giraffe (report schema 5); rerun it."
    with pytest.raises(Exception, match=re.escape(message)):
        load_report(directory / "report.json")
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        rows = client.get("/api/runs").json()["runs"]
    row = next(row for row in rows if row["id"] == "old-run")
    assert message in json.dumps(row)


@pytest.mark.parametrize("version", [True, None, "unknown", "10", 10])
def test_unsupported_saved_schemas_are_rejected(version):
    raw = json.loads("".join(_report_json_chunks(make_report())))
    raw["schema_version"] = version
    assert not is_supported_schema(version)
    with pytest.raises(ValidationError, match="Unsupported report schema"):
        RunReport.model_validate(raw)


def test_unknown_saved_fields_are_ignored_but_user_config_stays_strict():
    raw = json.loads("".join(_report_json_chunks(make_report())))
    raw["future_report_field"] = 1
    raw["requests"][0]["future_request_field"] = 1
    raw["checks"][0]["future_check_field"] = 1
    raw["requests"][0]["evaluation"] = {"messages": [], "scorer": "none", "future_evidence_field": 1}
    saved = RunReport.model_validate(raw)
    assert saved.requests and saved.checks
    with pytest.raises(ValidationError, match="Extra inputs"):
        RunConfig.model_validate({"targets": [{"name": "t", "url": "http://localhost", "model": "t"}], "future_config_field": 1})


def test_fixture_and_measurement_versions_gate_comparison_not_package_version():
    current, previous = make_report(count=5), make_report("baseline", count=5)
    current.suite_version, previous.suite_version = "new-package", "old-package"
    assert baseline_check(compare_baseline(current, previous)).status == "pass"
    current.manifest["timing_measurement_version"] = 3
    previous.manifest["timing_measurement_version"] = 2
    assert baseline_check(compare_baseline(current, previous)).status == "inconclusive"
    assert capabilities()["version"] == __version__


def test_identical_five_sample_reports_pass_with_sparse_secondary_metrics():
    current, previous = make_report(count=5), make_report("baseline", count=5)
    current.requests[0].max_stream_gap_ms = None
    comparison = compare_baseline(current, previous)
    assert baseline_check(comparison).status == "pass"
    assert any(row["status"] == "inconclusive" for row in comparison.baseline["targets"][0]["comparisons"])
    assert "not comparable" in baseline_check(comparison).summary


def test_missing_selected_timing_check_names_its_required_samples():
    current, previous = make_report(count=5), make_report("baseline", count=5)
    for report in (current, previous):
        report.checks[0].id = "first_output"
        for record in report.requests:
            record.check_ids = ["first_output"]
            record.first_output_ms = None
    check = baseline_check(compare_baseline(current, previous))
    assert check.status == "inconclusive"
    assert "first_output" in check.summary and "at least 5 measured samples" in check.advice


def test_streamed_export_preserves_stored_default_summary(tmp_path):
    from giraffe.report_stream import expanded_report_chunks
    raw = json.loads("".join(_report_json_chunks(make_report(count=5))))
    raw["conditions"][0]["saved_marker"] = "original aggregate"
    target = raw["performance"]["targets"][0]
    target["summaries"][target["default_window"]]["metrics"]["response_latency"]["value"] = 987654
    path = tmp_path / "report.json"
    path.write_text(json.dumps(raw))
    exported = json.loads("".join(expanded_report_chunks(path)))
    assert without_series(exported["performance"]) == raw["performance"]
    assert exported["conditions"] == raw["conditions"]
    assert "derived_recomputed" not in exported["observations"]


@pytest.mark.parametrize("source_schema", [9, None])
def test_baseline_save_canonicalizes_integer_and_unversioned_sources(tmp_path, source_schema):
    from giraffe.reporting import save_baseline_report
    raw = json.loads("".join(_report_json_chunks(make_report(count=5))))
    if source_schema is None:
        raw.pop("schema_version")
    else:
        raw["schema_version"] = source_schema
    source = tmp_path / "report.json"
    source.write_text(json.dumps(raw))
    destination = tmp_path / "baseline.json"
    save_baseline_report(source, destination)
    assert json.loads(destination.read_text())["schema_version"] == "9"
    assert destination.stat().st_ino != source.stat().st_ino


@pytest.mark.parametrize("matched,regression,expected", [(True, False, "pass"), (False, False, "inconclusive"), (True, True, "fail")])
def test_scenario_coverage_is_per_selected_check(matched, regression, expected):
    current, previous = make_report(count=10), make_report("baseline", count=10)
    for report in (current, previous):
        for index, record in enumerate(report.requests):
            record.scenario = "matched" if matched and index < 5 else "changed_shape"
            if report is current and record.scenario == "changed_shape":
                record.fixture_id = "different-fixture"
            if report is current and record.scenario == "matched" and regression:
                record.elapsed_ms = 500
    result = compare_baseline(current, previous)
    check = baseline_check(result)
    assert check.status == expected, check.summary
    rows = result.baseline["targets"][0]["comparisons"]
    assert any(row["metric"] == "request_shapes" and row["status"] == "inconclusive" for row in rows)
    if expected == "inconclusive":
        assert "correctness" in check.summary


@pytest.mark.parametrize("identifier", ["gpu", "restart", "cold_start", "telemetry", "custom_telemetry"])
def test_checks_without_request_paths_do_not_require_baseline_samples(identifier):
    from giraffe.models import CheckResult
    current, previous = make_report(count=5), make_report("baseline", count=5)
    for report in (current, previous):
        report.manifest["config"]["checks"].append(identifier)
        report.checks.append(CheckResult(id=identifier, target="local", title="Observation",
                                        status="inconclusive", summary="No inference metric."))
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "pass"
    assert "No comparable verdict metric" not in baseline_check(result).summary


def test_optional_request_check_does_not_create_a_baseline_regression():
    current, previous = make_report(count=5), make_report("baseline", count=5)
    for report in (current, previous):
        report.checks[0].required = False
    for record in current.requests:
        record.score = False
        record.elapsed_ms = 500
    # This synthetic fixture has serving cohorts without a corresponding check;
    # those genuine request metrics retain their legacy comparison path.
    for report in (current, previous):
        for record in report.requests:
            record.check_ids = ["correctness"]
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert baseline_check(result).summary == "Nothing comparable between the runs."
    assert result.baseline["targets"][0]["comparisons"] == []
    assert "collect at least" not in shown(baseline_check(result)).lower()


def test_unknown_required_check_with_requests_retains_comparison_path():
    current, previous = make_report(count=5), make_report("baseline", count=5)
    for report in (current, previous):
        report.checks[0].id = "custom_request"
        report.manifest["config"]["checks"] = ["custom_request"]
        for record in report.requests:
            record.check_ids = ["custom_request"]
    assert baseline_check(compare_baseline(current, previous)).status == "pass"


def test_optional_acceptance_points_do_not_create_a_baseline_regression():
    from tests.test_load_test_baseline import arrival_report
    previous = arrival_report()
    current = previous.model_copy(deep=True)
    for report in (current, previous):
        report.checks[0].required = False
    current.checks[0].metrics["points"][-1]["status"] = "fail"
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "inconclusive"
    assert baseline_check(result).summary == "Nothing comparable between the runs."
    assert "load_test" not in result.baseline["targets"][0]
    assert "collect at least" not in shown(baseline_check(result)).lower()



def test_telemetry_only_comparability_gate_does_not_suggest_request_samples():
    from giraffe.models import CheckResult
    current, previous = make_report(count=5), make_report("baseline", count=5)
    for report in (current, previous):
        report.manifest["config"]["checks"] = ["gpu"]
        report.requests = []
        report.checks = [CheckResult(id="gpu", target="local", title="GPU", status="pass", summary="Observed")]
    current.manifest["timing_measurement_version"] = 3
    previous.manifest["timing_measurement_version"] = 2
    result = baseline_check(compare_baseline(current, previous))
    assert result.status == "inconclusive"
    assert result.summary.startswith("Nothing comparable between the runs")
    assert "measurement methods differ" in result.summary
    assert "collect at least" not in shown(result).lower()


def test_identical_gpu_only_runs_have_nothing_comparable():
    from giraffe.models import CheckResult
    current, previous = make_report(count=5), make_report("baseline", count=5)
    for report in (current, previous):
        report.manifest["config"]["checks"] = ["gpu"]
        report.requests = []
        report.checks = [CheckResult(id="gpu", target="local", title="GPU", status="pass", summary="Observed")]
    check = baseline_check(compare_baseline(current, previous))
    assert check.status == "inconclusive"
    assert check.summary == "Nothing comparable between the runs."
    assert "collect at least" not in shown(check).lower()


def test_unknown_check_name_is_not_treated_as_telemetry_without_evidence():
    current, previous = make_report(count=5), make_report("baseline", count=5)
    for report in (current, previous):
        report.checks[0].id = "restart"
        report.manifest["config"]["checks"] = ["restart"]
        for record in report.requests:
            record.check_ids = ["restart"]
    result = compare_baseline(current, previous)
    assert baseline_check(result).status == "pass"
    assert result.baseline["targets"][0]["comparisons"]


def test_required_check_without_any_samples_reports_nothing_comparable():
    check = baseline_check(compare_baseline(make_report(count=0), make_report("baseline", count=0)))
    assert check.status == "inconclusive"
    assert check.summary.startswith("Nothing comparable between the runs")
    assert "correctness" in check.summary and "Collect at least" in check.advice


def test_empty_comparison_summary_separates_excluded_metrics_with_a_period():
    current, previous = make_report(count=1), make_report("baseline", count=1)
    for report in (current, previous):
        report.checks[0].required = False
    result = compare_baseline(current, previous)
    check = baseline_check(result)
    assert check.status == "inconclusive"
    assert check.summary.startswith("Nothing comparable between the runs. ")
    assert "metric(s) not comparable" in check.summary
    assert result.baseline["targets"][0]["comparisons"]




@pytest.mark.parametrize(("version", "older"), [
    (5, True), ("5", True), (1, True), ("1", True), (6, True), ("6", True), (7, True), ("7", True), (8, True), ("8", True), (9, None), ("9", None),
    ("0", False), ("05", False), (" 5", False), ("5 ", False), pytest.param("9" * 5000, False, id="5000-digit-str"), pytest.param(10 ** 5000, False, id="5000-digit-int"),
    ("²", False), ("٣", False), ("-1", False), (-1, False), ("10", False), (10, False), ("", False),
    (True, False), (False, False), (None, False), (5.0, False), ("5.0", False), (["5"], False), ({}, False),
])
def test_report_schema_error_is_total(version, older):
    from giraffe.models import report_schema_error
    error = report_schema_error(version)
    if older is None:
        assert error is None
    elif older:
        assert error == f"This run was saved by an older Giraffe (report schema {version}); rerun it."
    else:
        assert error.startswith("Unsupported report schema version")
        assert len(error) < 100


def _write_run(directory, raw):
    directory.mkdir()
    (directory / "report.json").write_text(json.dumps(raw))


@pytest.mark.parametrize("bad", [
    {"schema_version": "²"}, pytest.param({"schema_version": "9" * 5000}, id="5000-digit-schema"),
    {"schema_version": [[[]]]}, "{not json", "[1, 2]", pytest.param("[" * 100000 + "]" * 100000, id="deep-nesting"),
])
def test_one_bad_report_does_not_break_listings_or_run_start(tmp_path, bad):
    from fastapi.testclient import TestClient
    from giraffe import storage
    from giraffe.web import create_app
    raw = json.loads("".join(_report_json_chunks(make_report())))
    _write_run(tmp_path / "good-run", raw)
    if isinstance(bad, dict):
        _write_run(tmp_path / "bad-run", {**raw, "run_id": "bad", **bad})
    else:
        (tmp_path / "bad-run").mkdir()
        (tmp_path / "bad-run" / "report.json").write_text(bad)
    storage.check_start(tmp_path, {"max_total_storage": 10 ** 12})
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        runs = client.get("/api/runs")
        disk = client.get("/api/storage")
    assert runs.status_code == 200 and disk.status_code == 200
    rows = {row["id"]: row for row in runs.json()["runs"]}
    assert rows["bad-run"]["state"] == "error" and len(rows["bad-run"]["error"]) < 100
    if bad == {"schema_version": "²"}:
        assert rows["bad-run"]["error"] == "Unsupported report schema version: ²"
    assert rows["good-run"]["state"] != "error"
    assert {"good-run", "bad-run"} <= {row["id"] for row in disk.json()["runs"]}


def test_one_run_failing_to_read_does_not_break_listings_or_run_start(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from giraffe import storage
    from giraffe.web import create_app
    raw = json.loads("".join(_report_json_chunks(make_report())))
    _write_run(tmp_path / "good-run", raw)
    _write_run(tmp_path / "bad-run", {**raw, "run_id": "bad"})
    real_run, real_open = storage._run, Path.open

    def failing_run(directory, *args):
        if directory.name == "bad-run":
            raise RecursionError("nested")
        return real_run(directory, *args)

    def failing_open(self, *args, **kwargs):
        if self.parent.name == "bad-run" and self.name == "report.json":
            raise RecursionError("unreadable")
        return real_open(self, *args, **kwargs)

    from giraffe import web
    real_open_run_file = web.open_run_file  # the one opener of run-folder files

    def failing_open_run_file(path, *args, **kwargs):
        if Path(path).parent.name == "bad-run" and Path(path).name == "report.json":
            raise RecursionError("unreadable")
        return real_open_run_file(path, *args, **kwargs)

    monkeypatch.setattr(storage, "_run", failing_run)
    storage.check_start(tmp_path, {"max_total_storage": 10 ** 12})
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        monkeypatch.setattr(Path, "open", failing_open)
        monkeypatch.setattr(web, "open_run_file", failing_open_run_file)
        runs = client.get("/api/runs")
        disk = client.get("/api/storage")
    assert runs.status_code == 200 and disk.status_code == 200
    rows = {row["id"]: row for row in runs.json()["runs"]}
    assert rows["bad-run"]["error"] == "Saved run files are unreadable."
    assert rows["good-run"]["state"] != "error"
    disk_rows = {row["id"]: row for row in disk.json()["runs"]}
    assert disk_rows["bad-run"]["protected_reason"] == "run files are unreadable"
    assert "good-run" in disk_rows


def test_complete_older_schema_report_is_never_recovered_by_web_startup(tmp_path):
    from fastapi.testclient import TestClient
    from giraffe.web import create_app
    raw = json.loads("".join(_report_json_chunks(make_report())))
    raw["schema_version"] = "5"
    directory = tmp_path / "old-run"
    _write_run(directory, raw)
    (directory / "evidence.jsonl").write_text(json.dumps({"type": "header", "run_id": raw["run_id"], "started_at": raw["started_at"]}) + "\n")
    (directory / ".web.json").write_text(json.dumps({"id": "old-run", "state": "running", "run_id": raw["run_id"],
                                                     "started_at": raw["started_at"],
                                                     "heartbeat_at": "2000-01-01T00:00:00+00:00"}))
    before = {name: (directory / name).read_bytes() for name in ("report.json", "evidence.jsonl")}
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        row = next(row for row in client.get("/api/runs").json()["runs"] if row["id"] == "old-run")
    assert {name: (directory / name).read_bytes() for name in before} == before
    assert "This run was saved by an older Giraffe (report schema 5); rerun it." in json.dumps(row)
    assert not row.get("recoverable")


def test_interrupted_older_schema_report_is_not_offered_for_recovery(tmp_path):
    from fastapi.testclient import TestClient
    from giraffe.web import create_app
    raw = json.loads("".join(_report_json_chunks(make_report())))
    raw["schema_version"] = "5"
    directory = tmp_path / "old-run"
    _write_run(directory, raw)
    (directory / "evidence.jsonl").write_text("{}\n")
    (directory / ".web.json").write_text(json.dumps({"id": "old-run", "state": "interrupted", "run_id": raw["run_id"],
                                                     "started_at": raw["started_at"]}))
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        detail = client.get("/api/runs/old-run").json()
    assert detail["recoverable"] is False
