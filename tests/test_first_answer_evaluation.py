"""The original verdict can agree even when required replay inputs were changed."""

import pytest

from giraffe import runner
from giraffe.first_answer import REASSESSMENT_KEY, recheck_first_answer
from giraffe.models import Limits, RunReport
from tests.test_check_intent_core import DONE, cfg, check, ev, install
from tests.virtual_clock import run_virtual


def first_answer_run(monkeypatch, *, elapsed, maximum, limit=500):
    install(monkeypatch, lambda _: [elapsed, ev("answer"), ev(finish="stop"), DONE])
    config = cfg(checks=["first_output"], samples=4, max_requests=maximum,
                 limits=Limits(min_samples=2, first_output_ms=limit))
    live = run_virtual(monkeypatch, runner.run_suite(config))
    return RunReport.model_validate_json(live.model_dump_json())


def reassess(report, limit):
    return recheck_first_answer(report, target=None, first_output_ms=limit)


def test_reproduces_original_published_budget_reason(monkeypatch):
    report = first_answer_run(monkeypatch, elapsed=.25, maximum=2)
    result = reassess(report, 500)
    assert result["original"] == result["revised"]
    assert result["original"]["reason"] == check(report, "first_output").finding_summary
    assert result["original"]["reason"] == "Request budget reached before this check finished."


@pytest.mark.parametrize("elapsed,expected", [(.25, "pass"), (.9, "fail")])
def test_changed_limits_can_keep_the_original_status(monkeypatch, elapsed, expected):
    report = first_answer_run(monkeypatch, elapsed=elapsed, maximum=20)
    result = reassess(report, 800)
    assert result["original"]["status"] == result["revised"]["status"] == expected
    assert result["original"]["limit_ms"] == 500
    assert result["revised"]["limit_ms"] == 800
    if expected == "pass":
        assert "500 ms limit" in result["original"]["reason"]
        assert "800 ms limit" in result["revised"]["reason"]


@pytest.mark.parametrize("damaged", ["unfinished", "min_samples", "limit", "timing_health", "elapsed"])
def test_refuses_changed_replay_facts_even_when_original_failed(monkeypatch, damaged):
    report = first_answer_run(monkeypatch, elapsed=.6, maximum=3)
    selected = check(report, "first_output")
    assert reassess(report, 800)["revised"]["status"] == "inconclusive"
    if damaged == "unfinished":
        selected.metrics[REASSESSMENT_KEY]["completion"]["unfinished"] = False
    elif damaged == "min_samples":
        report.manifest["effective_checks"]["first_output"]["limits"]["min_samples"] = 3
    elif damaged == "limit":
        report.manifest["effective_checks"]["first_output"]["limits"]["first_output_ms"] = 501
    elif damaged == "timing_health":
        report.observations["client_timing_health"]["windows"].append({"start_ms": 0, "end_ms": 100, "lag_ms": 5})
    elif damaged == "elapsed":
        next(r for r in report.requests if r.id in selected.evidence_ids).elapsed_ms += .1
    with pytest.raises(ValueError, match="evaluation inputs are missing or incompatible"):
        reassess(report, 800)


def test_recheck_can_set_an_originally_disabled_limit(monkeypatch):
    report = first_answer_run(monkeypatch, elapsed=.25, maximum=20, limit=None)
    result = reassess(report, 800)
    assert result["original"]["limit_ms"] is None
    assert result["original"]["status"] == "inconclusive"
    assert result["revised"]["status"] == "pass"
