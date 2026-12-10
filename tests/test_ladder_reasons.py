"""Verdict reasons of the runner ladder (``runner._checks``): each branch through the production ladder."""
from __future__ import annotations

import pytest

from giraffe import runner
from giraffe.models import RequestRecord, Target
from tests.reasons import assert_reasons
from tests.test_runner import client as client, config


def record(index, check="serving", scenario="warm", **fields):
    values = dict(id=f"r{index}", target="service", fixture_id="f", scenario=scenario, check_ids=[check],
                  started_at="now", status="completed", valid=True, elapsed_ms=10.0)
    return RequestRecord(**(values | fields))


def failed(index, check="serving", **fields):
    return record(index, check, status="failed", valid=False, error="request failed",
                  error_code="request_failed", **fields)


def budget_spent(index, check="serving", scenario="warm", **fields):
    return record(index, check, scenario, valid=False, finish_reason="length", output="",
                  error_code="reasoning_budget_exhausted", **fields)


def ladder(check_id, records=(), *, run_setup=None, **settings):
    """The check ``_checks`` returns for ``records`` (the overlays after the ladder included)."""
    run = runner._Run(config(checks=[check_id], **settings), None, None)
    run.records = list(records)
    if run_setup:
        run_setup(run)
    return next(check for check in runner._checks(run, run.config.targets[0]) if check.id == check_id)


# --- Ladder head --------------------------------------------------------------------------------

def test_unselected_checks_are_labelled():
    check = ladder("serving")
    run = runner._Run(config(checks=["serving"]), None, None)
    results = {item.id: item for item in runner._checks(run, run.config.targets[0])}
    assert_reasons(results["access"], "not_selected", sentence="Not selected for this run.")
    assert_reasons(results["load"], "not_selected", sentence="Not selected.")
    assert check.status == "inconclusive"


def _restart_blocked(monkeypatch, *, status=0, spend=False, start_error=None):
    """``_restart`` with its hook on the test's clock, then the access check ``_checks`` returns."""
    from tests.test_gateway_attribution_review import restart_hook
    from tests.virtual_clock import run_virtual
    command = restart_hook(monkeypatch, status=status)
    if start_error:
        async def cannot_start(*command, **kwargs):
            raise start_error
        monkeypatch.setattr("asyncio.create_subprocess_exec", cannot_start)
    target = Target(name="service", model="local", url="http://localhost:1234",
                    restart_command=None if status is None else command)
    run = runner._Run(config(targets=[target], checks=["access"], restart_target="service"), None, None)
    if spend:
        run.budget_used = run.config.max_requests
    assert not run_virtual(monkeypatch, runner._restart(run, target))
    return next(check for check in runner._checks(run, target) if check.id == "access")


def test_restart_without_a_command_blocks_with_its_code(monkeypatch):
    assert_reasons(_restart_blocked(monkeypatch, status=None), "restart_command_missing",
                   sentence="Explicit restart requires a configured restart_command")


def test_restart_without_budget_blocks_with_the_budget_code(monkeypatch):
    check = _restart_blocked(monkeypatch, spend=True)
    assert check.status == "blocked"
    assert_reasons(check, "budget_limited", sentence="No remaining run budget for restart and readiness")


def test_restart_hook_exit_status_is_its_param(monkeypatch):
    assert_reasons(_restart_blocked(monkeypatch, status=3), "restart_hook_failed",
                   sentence="Restart hook exited with status 3", exit_status=3)


def test_restart_hook_that_cannot_start_is_a_hook_failure_without_status(monkeypatch):
    check = _restart_blocked(monkeypatch, start_error=FileNotFoundError("missing-hook"))
    assert_reasons(check, "restart_hook_failed", sentence="Restart hook did not complete (FileNotFoundError)")
    assert check.reasons[0].params == {}


def test_blocked_restart_without_a_recorded_cause_is_not_ready():
    def setup(run):
        run.observations["service"]["restart"] = {"status": "blocked"}
    check = ladder("serving", run_setup=setup)
    assert_reasons(check, "restart_not_ready", sentence="Restart readiness unavailable")


# --- No records, access -------------------------------------------------------------------------

def test_no_records_outside_and_inside_the_unfinished_set():
    assert_reasons(ladder("serving"), "no_applicable_requests_completed",
                   sentence="No applicable requests completed within the run budget.")
    check = ladder("serving", run_setup=lambda run: run.unfinished["service"].add("serving"),
                   max_requests=None, max_duration_seconds=5)
    assert check.status == "inconclusive"
    # The stop overlays need a stop kind; with none latched the ladder's own code stays.
    assert check.metrics["reason_code"] == "unfinished"
    assert_reasons(check, "unfinished", sentence="No applicable requests completed within the run budget.")


@pytest.mark.parametrize(("records", "status", "failed_causes", "denied", "disconnected"), [
    ([failed(1, "access", http_status=401), failed(2, "access", http_status=403)], "blocked", ["auth_denied"], 2, 0),
    ([record(1, "access"), failed(2, "access", exception_class="httpx.ConnectError")], "fail",
     ["transport_failed"], 0, 1),
])
def test_access_auth_or_transport_failure_names_what_failed(records, status, failed_causes, denied, disconnected):
    check = ladder("access", records)
    assert check.status == status
    assert_reasons(check, "auth_or_transport_failed",
                   sentence="Authentication or transport continuity failed on the configured route.",
                   failed=failed_causes, denied=denied, disconnected=disconnected)


def test_access_without_a_valid_response():
    check = ladder("access", [record(1, "access", status="timeout", valid=False)])
    assert_reasons(check, "no_valid_access_response",
                   sentence="No valid access response; timeout or inference failure observed.")


# --- Serving ------------------------------------------------------------------------------------

def test_serving_error_rate_with_and_without_rate_limits():
    check = ladder("serving", [failed(1, http_status=500), failed(2, http_status=500)])
    assert_reasons(check, "error_rate_exceeded",
                   sentence="Invalid completions, errors or timeouts exceeded the configured allowance.",
                   error_rate=1.0, rate_limited=0)
    check = ladder("serving", [failed(1, http_status=500), failed(2, http_status=429)])
    assert_reasons(check, "error_rate_exceeded", sentence="1 requests were also rate limited (HTTP 429).",
                   error_rate=1.0, rate_limited=1)


def test_serving_rate_limited():
    check = ladder("serving", [record(1), failed(2, http_status=429), failed(3, http_status=429)])
    assert check.metrics["reason_code"] == "rate_limited"
    assert_reasons(check, "rate_limited", sentence="2 requests were rate limited (HTTP 429).", rate_limited=2)


def test_serving_reasoning_budget():
    check = ladder("serving", [record(1), budget_spent(2)])
    assert_reasons(check, "reasoning_budget_exhausted",
                   sentence="Reasoning exhausted the output budget before an answer.", count=1)


def test_serving_nothing_evaluated():
    check = ladder("serving", [record(1, status="cancelled", valid=False)])
    assert_reasons(check, "no_evaluated_requests",
                   sentence="No request reached an evaluated outcome; every request was stopped or not sent.")


def test_a_passing_check_left_unfinished_is_labelled():
    check = ladder("serving", [record(1), record(2)], run_setup=lambda run: run.unfinished["service"].add("serving"))
    assert_reasons(check, "unfinished",
                   sentence="This check was unfinished when a run budget or stop condition was reached.")


# --- first_output, generation -------------------------------------------------------------------

@pytest.fixture
def timing(local_tokenizer):
    from tests.test_timing_evidence_classification import answer, assess
    return answer, assess


def test_first_output_qualified_violation_and_client_delay():
    from tests.test_first_output_p95 import assess
    assert_reasons(assess(2, 0), "timing_limit_exceeded",
                   sentence="Observed request timing exceeded a configured limit without overlapping client scheduling delay.",
                   violations=2, qualified=True)
    assert_reasons(assess(1, 1), "client_delayed",
                   sentence="Client scheduling delay prevents attributing observed timing violations to the endpoint.",
                   request_ids=["19", "20"])


def test_timing_without_an_acceptance_limit(timing):
    answer, assess = timing
    check = assess("first_output", [answer(str(index), "first_output") for index in range(2)], first_output_ms=None)
    assert check.metrics["reason_code"] == "missing_acceptance_limit"
    assert_reasons(check, "missing_acceptance_limit", sentence=check.finding_summary)


def test_timing_with_too_few_samples_or_client_delay(timing, monkeypatch):
    answer, assess = timing
    check = assess("first_output", [answer("1", "first_output")], first_output_ms=100)
    assert check.metrics["reason_code"] == "insufficient_timing_samples"
    assert_reasons(check, "too_few_samples",
                   sentence="Timing has too few successful samples or overlapping client scheduling delay.",
                   completed=1, required=2)
    monkeypatch.setattr(runner, "run_quality", lambda *args: {"status": "client_delayed", "affected_metrics": {}})
    check = assess("first_output", [answer(str(index), "first_output") for index in range(2)], first_output_ms=100)
    assert check.metrics["reason_code"] == "client_delayed"
    assert_reasons(check, "client_delayed",
                   sentence="Timing has too few successful samples or overlapping client scheduling delay.")
    assert check.reasons[0].params == {}


@pytest.mark.parametrize("check_id", ["first_output", "generation"])
def test_timing_reasoning_budget(timing, check_id):
    answer, assess = timing
    records = [answer(str(index), check_id) for index in range(2)] + [answer(
        "spent", check_id, valid=False, output="", output_chars=0, answer_chars=0, reasoning="reasoning only",
        finish_reason="length", error_code="reasoning_budget_exhausted")]
    assert_reasons(assess(check_id, records, first_output_ms=100, latency_ms=100), "reasoning_budget_exhausted",
                   sentence="Reasoning exhausted the output budget before an answer.", count=1)


def test_missing_first_output_and_generation_timing(timing):
    answer, assess = timing
    check = assess("first_output", [answer("1", "first_output"), answer("2", "first_output", first_output_ms=None)],
                   first_output_ms=100)
    assert_reasons(check, "missing_timing", sentence="Useful first-output timing unavailable for some responses.")
    check = assess("generation", [answer(str(index), "generation", max_stream_gap_ms=None, answer_reads=1)
                                  for index in range(2)], stream_gap_ms=500)
    assert_reasons(check, "missing_timing", missing_metrics=["stream_gap_ms"],
                   sentence="Configured generation limits cannot be checked with available stream or token measurements.")


def test_unseparated_reasoning_tokens_rewrites_the_sentence_and_its_reason(timing):
    answer, assess = timing
    records = [answer(str(index), "generation", reasoning="thinking", output_tokens=None, completion_tokens=11)
               for index in range(2)]
    check = assess("generation", records, min_output_tokens_per_second=1)
    assert_reasons(check, "unseparated_reasoning_tokens", missing_metrics=["generation_tokens_per_second"],
                   sentence="Reasoning output has no usable reasoning-token usage breakdown; "
                            "answer generation pace cannot be measured.")
    assert len(check.reasons) == 1


def test_too_few_streamed_samples_names_the_measure(timing):
    answer, assess = timing
    records = [answer("measured", "generation", first_read_output_tokens=1, last_read_output_tokens=4),
               answer("single", "generation", output="a", output_chars=1, answer_chars=1, output_tokens=1,
                      completion_tokens=1, answer_reads=1, answer_chunks=1, first_read_answer_chars=1)]
    assert_reasons(assess("generation", records, min_output_tokens_per_second=1), "too_few_streamed_samples",
                   sentence="Too few measurable streamed answers to assess generation pace.",
                   measure="generation_rate", samples=1, min_samples=2)
    records = [answer("streamed", "generation", max_stream_gap_ms=5),
               answer("one-read", "generation", answer_reads=1, output_tokens=1, completion_tokens=1)]
    assert_reasons(assess("generation", records, stream_gap_ms=500), "too_few_streamed_samples",
                   sentence="Too few answers streamed over separate network reads to assess pauses.",
                   measure="stream_gaps", samples=1, min_samples=2)


# --- context, correctness, json -----------------------------------------------------------------

def context(*, limit=1000, tokens=900, wrong=(), reject=(), fail=(), drop=(), **settings):
    """The context check for the built-in recall fixtures, answered as given."""
    from giraffe.fixtures import builtin_fixtures, score_response
    from tests.test_execution_reliability import config as run_config
    from tests.test_fixtures import record as answered
    configured = run_config(checks=["context"], context_limit=limit, **settings)
    run = runner._Run(configured, None, None)
    for index, spec in enumerate(builtin_fixtures(configured)["context"]):
        if index in drop:
            continue
        failure = (dict(status="failed", valid=False, http_status=400, error_code="context_length_rejected")
                   if index in reject else dict(status="failed", valid=False, http_status=500,
                                                error_code="http_error_status") if index in fail else {})
        result = answered(spec, "wrong" if index in wrong else spec.expected, target="t", input_tokens=tokens,
                          workload=spec.workload, **failure)
        run.records.append(result if failure else score_response(spec, result))
    return next(check for check in runner._checks(run, configured.targets[0]) if check.id == "context")


def test_context_preparation_unavailable():
    def setup(run):
        run.observations["service"]["context_calibration"] = {"status": "unavailable", "reason": "no tokenizer"}
    assert_reasons(ladder("context", run_setup=setup), "context_preparation_unavailable",
                   sentence="Context preparation unavailable: no tokenizer")


def test_context_request_failures():
    assert_reasons(context(fail=(0,)), "requests_failed", phase="context",
                   sentence="Context prompts encountered HTTP or protocol failures.")


def test_context_rejection_below_and_without_size_evidence():
    assert_reasons(context(reject=(0,), tokens=100), "context_rejected_below_limit",
                   sentence="Server rejected a prompt sized at 100 tokens", rejected_tokens=100, context_limit=1000)
    assert_reasons(context(reject=(0,)), "context_rejection_unverified", rejected=1,
                   sentence="server rejected a context prompt without calibrated size evidence below the safety margin")


def test_context_correctness_and_near_limit_recall():
    from giraffe.models import Limits
    assert_reasons(context(wrong=(0,)), "correctness_below_limit", sentence="5 of 6 answers correct",
                   correct=5, scored=6, min_correctness=1.0)
    check = context(wrong=(5,), limits=Limits(min_correctness=.5, min_samples=2))
    assert_reasons(check, "near_limit_recall_missed", positions=["long/0 chars/end"],
                   sentence="Near-limit recall missed the fact at position(s): long/0 chars/end.")


def test_context_coverage_limits():
    assert_reasons(context(tokens=100, max_output_tokens=300), "context_output_reservation",
                   sentence="The configured output allowance (300 tokens) leaves 700 input tokens",
                   max_output_tokens=300, available_input_tokens=700, required_input_tokens=800)
    assert_reasons(context(limit=128, tokens=120), "reduced_position_coverage",
                   sentence="reduced fact-position coverage (context_limit too small)")
    assert_reasons(context(tokens=100), "near_limit_unverified", context_limit=1000,
                   sentence="Recall fixtures passed at observed lengths; near-limit token context was not verified.")
    check = context(drop=(5,))
    assert_reasons(check, "near_limit_unverified", positions=["long/0 chars/end"], context_limit=1000,
                   sentence="Near-limit recall was not verified at position(s): long/0 chars/end.")


@pytest.mark.parametrize("check_id", ["correctness", "json"])
def test_unscored_or_cancelled_answers(check_id):
    unscored = [record(1, check_id, scenario=check_id, score=None), record(2, check_id, scenario=check_id, score=True)]
    assert_reasons(ladder(check_id, unscored), "missing_judgments",
                   sentence="Some fixtures have no complete, locally scored answer.", scored=1, attempted=2, completed=2)
    cancelled = [record(1, check_id, scenario=check_id, status="cancelled", valid=False),
                 record(2, check_id, scenario=check_id, score=True)]
    check = ladder(check_id, cancelled)
    assert check.metrics["reason_code"] == "cancelled"
    assert_reasons(check, "cancelled", sentence="Some fixtures have no complete, locally scored answer.", cancelled=1)


# --- Request-pack overrides (correctness) -------------------------------------------------------

def _pack(monkeypatch, client=None, wrong_scenario=None, **settings):
    from tests.test_runner import _pack_config, check
    from tests.virtual_clock import run_virtual
    if wrong_scenario:
        execute = client.execute

        async def wrong(self, spec, **kwargs):
            result = await execute(self, spec, **kwargs)
            if spec.scenario == wrong_scenario:
                result.output = "wrong"
            return result
        monkeypatch.setattr(client, "execute", wrong)
    return check(run_virtual(monkeypatch, runner.run_suite(_pack_config(**settings))), "correctness")


def test_pack_serial_coverage_incomplete(monkeypatch, client):
    check = _pack(monkeypatch, client, checks=["correctness"], concurrency=1, max_requests=1)
    assert_reasons(check, "pack_coverage_incomplete", phase="serial",
                   sentence="One request at a time: request-pack coverage is incomplete or includes unscored cases.")


def test_pack_repeat_coverage_incomplete(monkeypatch, client):
    check = _pack(monkeypatch, client, checks=["correctness"], concurrency=1, max_requests=3)
    assert_reasons(check, "pack_coverage_incomplete", phase="repeat",
                   sentence="some cases lack complete scored evidence.")


def test_pack_repeat_answers_failed(monkeypatch, client):
    check = _pack(monkeypatch, client, "pack_loaded", checks=["correctness"], concurrency=1)
    assert_reasons(check, "correctness_below_limit", phase="pack_repeat",
                   sentence="answers failed the per-case correctness limit.")
