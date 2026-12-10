"""Verdict reasons of the workload checks (``workloads.results``) through the production ladder."""
from __future__ import annotations

import pytest

from giraffe import runner, timing
from giraffe.models import Limits, RequestRecord
from tests.reasons import assert_reasons
from tests.test_runner import config


def workload(check_id, records=(), *, run_setup=None, **settings):
    """The check ``_checks`` returns for ``records`` (the overlays after the ladder included)."""
    run = runner._Run(config(checks=[check_id], **settings), None, None)
    run.records = list(records)
    if run_setup:
        run_setup(run)
    return next(check for check in runner._checks(run, run.config.targets[0]) if check.id == check_id)


# --- prefix -------------------------------------------------------------------------------------

def cached(index, scenario, tokens, *, input_tokens=1024, **fields):
    values = dict(id=f"{scenario}-{index}", target="service", fixture_id="prefix", scenario=scenario,
                  check_ids=["prefix"], started_at="now", status="completed", valid=True, score=True,
                  input_chars=4096, input_tokens=input_tokens, cached_prompt_tokens=tokens, elapsed_ms=10.0,
                  workload={"shared_prefix_chars": 4096})
    return RequestRecord(**(values | fields))


def prefix_records(shared, independent, **fields):
    return ([cached(index, "prefix_shared", tokens, **fields) for index, tokens in enumerate(shared)]
            + [cached(index, "prefix_independent", tokens, **fields) for index, tokens in enumerate(independent)])


REUSED, MISSED = [1024] * 3, [0] * 3


def prefix(records, **settings):
    return workload("prefix", records, prefix={"repeats": 3}, context_limit=16384, **settings)


def test_prefix_controls_that_report_reuse():
    check = prefix(prefix_records(REUSED, REUSED))
    assert_reasons(check, "cache_reporting_not_discriminative",
                   sentence="cache reporting not discriminative: independent controls also report reuse; 0 of 2",
                   misses=0, observed=2)


def test_prefix_missing_control_or_repeat_evidence():
    check = prefix(prefix_records(REUSED, [None] * 3))
    assert_reasons(check, "cache_evidence_missing", sentence="missing independent-control cache evidence",
                   side="controls", controls=0, required=2, misses=0, observed=2)
    check = prefix(prefix_records([1024, 1024, None], MISSED))
    assert_reasons(check, "cache_evidence_missing", sentence="missing repeated cache/token evidence; 0 of 1",
                   side="repeats", misses=0, observed=1)
    assert "controls" not in check.reasons[0].params


def test_prefix_misses_below_a_cache_block_and_without_reuse_are_inconclusive_live():
    check = prefix(prefix_records(MISSED, MISSED, input_tokens=256))
    assert check.status == "inconclusive"
    assert_reasons(check, "prefix_below_cache_block",
                   sentence="Prefix caching not active; Prefix is estimated below 512 tokens; cache misses",
                   max_prefix_tokens=256.0, misses=2, observed=2)
    # The ladder writes fail; the generated check turns it into inconclusive (no ``required``).
    check = prefix(prefix_records(MISSED, MISSED))
    assert check.status == "inconclusive" and check.required is False
    assert_reasons(check, "prefix_reuse_not_observed", sentence="Prefix caching not active; 2 of 2 repeat misses.",
                   misses=2, observed=2, planned=2)


def test_prefix_with_too_few_reused_repeats():
    check = prefix(prefix_records([1024, 1024, 0], MISSED))
    assert_reasons(check, "insufficient_cache_reuse",
                   sentence="cache reuse unverified: insufficient repeats with substantial reuse; 1 of 2",
                   verified=1, required=2)


def test_prefix_context_rejection():
    rejected = cached(9, "prefix_probe", None, status="failed", valid=False, http_status=400,
                      error="context length", error_code="context_length_rejected")
    check = prefix([*prefix_records(REUSED, MISSED), rejected])
    assert_reasons(check, "context_length_rejected",
                   sentence="Server rejected a Giraffe-built prefix prompt for context length", rejected=1)


# --- Shared tail (prefix leads with it as inconclusive on the live path) ----------------------

def test_too_few_successful_workload_samples():
    check = prefix(prefix_records([1024], []))
    assert_reasons(check, "too_few_samples", sentence="Too few successful samples for workload acceptance.",
                   completed=1, required=2)


@pytest.mark.parametrize(("change", "violated", "params"), [
    ({"completion_tokens": 40, "requested_max_tokens": 24}, ["output_cap"], {"cap_violations": 1, "failed_tasks": 0}),
    ({"score": False}, ["task_check"], {"cap_violations": 0, "failed_tasks": 1}),
    ({"status": "failed", "valid": False, "error": "request failed", "error_code": "request_failed"},
     ["error_rate"], {"cap_violations": 0, "failed_tasks": 0}),
])
def test_workload_limits_violated_names_each_limit(change, violated, params):
    records = prefix_records(REUSED, MISSED)
    records[0] = records[0].model_copy(update=change)
    check = prefix(records)
    assert check.status == "inconclusive"
    assert_reasons(check, "workload_limits_violated",
                   sentence="Workload task checks or request errors violated configured limits",
                   violated=violated, max_error_rate=0.0, **params)
    assert (check.reasons[0].params["error_rate"] > 0) is (violated == ["error_rate"])


def test_workload_timing_unmeasured():
    check = prefix(prefix_records(REUSED, MISSED), limits=Limits(min_samples=2, first_output_ms=100))
    assert_reasons(check, "missing_timing",
                   sentence="Configured workload timing limits cannot be checked with available measurements.",
                   missing_metrics=["first_output_ms"])


def test_workload_timing_violations_qualified_or_not(monkeypatch):
    slow = Limits(min_samples=2, latency_ms=5)
    check = prefix(prefix_records(REUSED, MISSED), limits=slow)
    assert_reasons(check, "timing_limit_exceeded",
                   sentence="Workload exceeded configured timing limits without overlapping client scheduling delay.",
                   violations=6, qualified=True)
    ids = [record.id for record in prefix_records(REUSED, MISSED)]
    # Stub: the client-delay windows that cover every violation (no real clock in this test).
    monkeypatch.setattr(timing, "run_quality", lambda *args, **kwargs: {
        "status": "qualified", "affected_metrics": {"latency_ms": ids}})
    check = prefix(prefix_records(REUSED, MISSED), limits=slow)
    assert_reasons(check, "timing_limit_exceeded", sentence="Workload exceeded configured timing limits.",
                   violations=6, qualified=False)
    monkeypatch.setattr(timing, "run_quality", lambda *args, **kwargs: {
        "status": "client_delayed", "affected_metrics": {"latency_ms": ids}})
    # Outside tools the later delay branch rewrites the attributing sentence, and its code with it.
    for limits in (slow, Limits(min_samples=2, latency_ms=1000)):
        check = prefix(prefix_records(REUSED, MISSED), limits=limits)
        assert_reasons(check, "client_delayed",
                       sentence="Client scheduling delay prevents qualifying configured workload timing limits.")
        assert check.reasons[0].params == {}


def test_workload_coverage_unfinished():
    check = prefix(prefix_records(REUSED, MISSED), run_setup=lambda run: run.unfinished["service"].add("prefix"))
    assert_reasons(check, "unfinished", sentence="Requested workload coverage unfinished within shared budgets.",
                   no_records=False)
