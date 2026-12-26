"""Offline Answer correctness through the saved-run command."""

import json

import httpx
import pytest

from giraffe import runner, states
from giraffe.answer_evaluation import CORRECTNESS_REASSESSMENT_KEY, recheck_correctness
from giraffe.cli import main
from giraffe.cli_parser import load_report
from giraffe.models import Limits
from giraffe.reporting import write_report
from tests.test_runner import client as client, config
from tests.virtual_clock import run_virtual


@pytest.fixture
def saved_correctness(tmp_path, monkeypatch, client):
    execute = client.execute

    async def wrong_arithmetic(transport, spec, *, first_output_event=None):
        record = await execute(transport, spec, first_output_event=first_output_event)
        if spec.fixture_id == "correctness.arithmetic.v1":
            record.output = "25 cards"
            record.output_chars = len(record.output)
        return record

    monkeypatch.setattr(client, "execute", wrong_arithmetic)

    def save(**options):
        settings = config(**({"checks": ["correctness"], "concurrency": 1, "retention": "none",
                              "limits": Limits(min_samples=2, min_correctness=1)} | options))
        report = run_virtual(monkeypatch, runner.run_suite(settings))
        return write_report(report, tmp_path)

    return save


def test_correctness_cli_reuses_evidence_and_preserves_saved_artifacts(saved_correctness, capsys, monkeypatch, client):
    path = saved_correctness()
    before = {file: file.read_bytes() for file in path.parent.rglob("*") if file.is_file()}
    saved = load_report(path)
    assert saved.overall == "fail"
    assert all(not record.output for record in saved.requests)
    calls = list(client.scenarios)

    def no_http(*args, **kwargs):
        pytest.fail("Offline recheck tried to send an HTTP request")

    monkeypatch.setattr(httpx.Client, "send", no_http)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_http)
    assert main(["recheck", str(path.parent), "--min-correctness", "0.65"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"Answer correctness for service (run {saved.run_id})"
    assert lines[1].split() == ["Original", "Revised"]
    assert [line.split() for line in lines[4:10]] == [
        ["Attempted", "3", "3"], ["Completed", "3", "3"], ["Scored", "3", "3"],
        ["Correct", "2", "2"], ["Scored", "/", "completed", "3/3", "3/3"], ["Verdict", "fail", "pass"],
    ]

    assert main(["recheck", str(path), "--target", "service", "--min-correctness", "0", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {
        "kind": "recheck", "outcome": "success", "exit_code": 0,
        **recheck_correctness(saved, target="service", min_correctness=0),
    }
    assert result["revised"]["min_correctness"] == 0
    assert result["revised"]["status"] == "pass"
    assert result["revised"]["evidence_ids"] == result["original"]["evidence_ids"]

    assert main(["recheck", str(path), "--min-correctness", "1", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["revised"]["status"] == "fail"
    assert client.scenarios == calls
    assert {file: file.read_bytes() for file in path.parent.rglob("*") if file.is_file()} == before


@pytest.mark.parametrize("limits", [[], ["--min-correctness", "0", "--first-output-ms", "500"]])
def test_recheck_cli_requires_exactly_one_limit(limits, tmp_path, capsys):
    assert main(["recheck", str(tmp_path), *limits, "--json"]) == states.EXIT_CODE_USAGE
    result = json.loads(capsys.readouterr().out)
    assert (result["kind"], result["outcome"]) == ("recheck", "error")
    assert "--min-correctness" in result["errors"][0]["message"]


@pytest.mark.parametrize("value", ["nan", "inf", "-0.1", "1.01"])
def test_correctness_cli_rejects_limits_outside_finite_fraction(saved_correctness, capsys, value):
    path = saved_correctness()
    assert main(["recheck", str(path), "--min-correctness", value, "--json"]) == states.EXIT_CODE_USAGE
    result = json.loads(capsys.readouterr().out)
    assert result["errors"][0]["message"] == "Minimum correctness must be a finite fraction from 0 to 1."


def test_correctness_cli_reports_missing_compatible_facts(saved_correctness, tmp_path, capsys):
    report = load_report(saved_correctness())
    check = next(check for check in report.checks if check.id == "correctness")
    del check.metrics[CORRECTNESS_REASSESSMENT_KEY]
    legacy = tmp_path / "legacy.json"
    legacy.write_text(report.model_dump_json())
    assert main(["recheck", str(legacy), "--min-correctness", "0.5"]) == states.EXIT_CODE_USAGE
    assert "Report lacks compatible Answer correctness reassessment facts." in capsys.readouterr().err


def test_correctness_cli_requires_a_target_for_multi_target_reports(saved_correctness, capsys):
    path = saved_correctness(targets=[
        {"name": name, "url": "http://test.invalid", "model": "local"}
        for name in ("primary", "secondary")
    ])
    args = ["recheck", str(path), "--min-correctness", "0.5", "--json"]
    assert main(args) == states.EXIT_CODE_USAGE
    error = json.loads(capsys.readouterr().out)
    assert "Select a target with --target" in error["errors"][0]["message"]

    assert main([*args, "--target", "secondary"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["target"] == "secondary"
    assert result["original"]["attempted"] == 3


@pytest.mark.parametrize(("limit_flag", "limit"), [("--min-correctness", "0"), ("--first-output-ms", "500")])
def test_recheck_cli_rejects_malformed_report(limit_flag, limit, tmp_path, capsys):
    path = tmp_path / "malformed.json"
    path.write_text(json.dumps({"schema_version": "8", "observations": None}))

    assert main(["recheck", str(path), limit_flag, limit, "--json"]) == states.EXIT_CODE_USAGE
    result = json.loads(capsys.readouterr().out)
    assert (result["kind"], result["outcome"]) == ("recheck", "error")
    assert "is not a supported run report. Choose an original report.json." in result["errors"][0]["message"]


def test_recheck_cli_rejects_malformed_saved_aggregates(saved_correctness, capsys):
    path = saved_correctness()
    report = json.loads(path.read_text())
    report["performance"]["targets"] = [None]
    path.write_text(json.dumps(report))

    assert main(["recheck", str(path), "--min-correctness", "0", "--json"]) == states.EXIT_CODE_USAGE
    result = json.loads(capsys.readouterr().out)
    assert (result["kind"], result["outcome"]) == ("recheck", "error")
    assert "is not a supported run report. Choose an original report.json." in result["errors"][0]["message"]
