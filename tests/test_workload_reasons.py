"""Verdict reasons for bounded workloads through shared evaluation and finalization."""
from __future__ import annotations

import asyncio

import pytest

from giraffe import runner, states, timing
from giraffe.cli_parser import load_report
from giraffe.models import Limits, RequestRecord
from giraffe.reporting import write_report
from tests.fake_endpoint import FakeEndpoint
from tests.reasons import assert_reasons
from tests.test_runner import config
from tests.test_workloads import config as endpoint_config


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
                   side="controls", controls=0, required=3, misses=0, observed=2)
    check = prefix(prefix_records([1024, 1024, None], MISSED))
    assert_reasons(check, "cache_evidence_missing", sentence="missing repeated cache/token evidence; 0 of 1",
                   side="repeats", misses=0, observed=1)
    assert "controls" not in check.reasons[0].params


def test_prefix_missing_one_planned_control_names_the_count_the_branch_demands():
    # Five of six planned controls carry cache evidence: more than ``minimum`` but not every planned one.
    check = workload("prefix", prefix_records([1024] * 6, [0] * 5 + [None]), prefix={"repeats": 6},
                     context_limit=16384)
    assert_reasons(check, "cache_evidence_missing", sentence="missing independent-control cache evidence; 0 of 5",
                   side="controls", controls=5, required=6, misses=0, observed=5)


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


def test_workload_limits_violated_without_an_error_rate():
    # Every request exhausted its reasoning budget (none is evaluated, so no error rate) and one overran its cap.
    records = prefix_records(REUSED, MISSED, valid=False, finish_reason="length", output="",
                             error_code="reasoning_budget_exhausted", completion_tokens=24, requested_max_tokens=24)
    records[0] = records[0].model_copy(update={"completion_tokens": 40})
    check = prefix(records)
    assert_reasons(check, "workload_limits_violated",
                   sentence="Workload task checks or request errors violated configured limits",
                   violated=["output_cap"], cap_violations=1, failed_tasks=0, max_error_rate=0.0)
    assert "error_rate" not in check.reasons[0].params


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


# --- sessions and consistency: the workload runs against a scripted client ----------------------

TARGET = {"name": "local", "url": "http://unused.test/v1", "model": "test"}


class Client:
    """Answers each request correctly (with overlapping streamed output) unless ``change`` says otherwise."""

    def __init__(self, change=None, *, delay=0):
        self.count, self.change, self.delay = 0, change or (lambda count, spec: {}), delay

    async def execute(self, spec, first_output_event=None):
        import hashlib
        import re
        self.count += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        named = re.search(r"Session_\d+_\w+", "\n".join(str(message["content"]) for message in spec.messages))
        fields = dict(id=f"r{self.count}", target="local", fixture_id=spec.fixture_id, scenario=spec.scenario,
                      check_ids=spec.check_ids, started_at="now", status="completed", valid=True,
                      output=named[0] if named else str(spec.expected or "K7P4"), requested_max_tokens=spec.max_tokens,
                      finish_reason="stop", completion_tokens=1, output_tokens=1, input_tokens=1, stream=True,
                      first_output_ms=10, last_output_ms=20, stream_end_ms=20, elapsed_ms=20, answer_chunks=2)
        fields.update(self.change(self.count, spec))
        # As LLMClient does for a valid completed answer.
        fields["answer_hash"] = hashlib.sha256(fields["output"].encode()).hexdigest()
        return RequestRecord(**fields)


def executed(monkeypatch, check_id, change=None, *, delay=0, sessions=None, consistency=None, **values):
    """The check ``_checks`` returns after the workload itself ran against ``Client(change)`` (virtual clock)."""
    from giraffe import workloads
    from giraffe.fixtures import builtin_fixtures
    from giraffe.models import RunConfig
    from tests.virtual_clock import run_virtual

    configured = RunConfig.model_validate({
        "targets": [TARGET], "checks": [check_id], "samples": 2, "max_output_tokens": 32,
        "request_timeout_seconds": 1, "context_limit": 8192, "limits": {"min_samples": 2},
        "sessions": {"sessions": 3, "concurrency": 3, "modes": ["fixed"], "delay_seconds": 0,
                     "turns": ["Remember the name.", "Repeat the name."], **(sessions or {})},
        "consistency": {"levels": [1], "repetitions": 2, "shapes": ["short"], **(consistency or {})}, **values})

    async def body():
        run = runner._Run(configured, None, None)
        target, client = configured.targets[0], Client(change, delay=delay)
        if check_id == "sessions":
            await workloads.sessions(run, target, client)
        else:
            await workloads.consistency(run, target, client, builtin_fixtures(configured))
        return run, next(check for check in runner._checks(run, target) if check.id == check_id)
    return run_virtual(monkeypatch, body())


def third_session_second_turn(**fields):
    return lambda count, spec: fields if (spec.workload.get("turn_id") == 1
                                          and spec.workload["session_id"].endswith(":2")) else {}


@pytest.mark.parametrize(("change", "values", "stop"), [
    (third_session_second_turn(valid=False, finish_reason="length", output="",
                               error_code="reasoning_budget_exhausted"), {}, "reasoning_budget_exhausted"),
    (third_session_second_turn(finish_reason="length"), {}, "turn_failed"),
    (third_session_second_turn(input_tokens=9000), {}, "context_budget_reached"),
    (None, {"max_requests": 5}, "run_limit"),
])
def test_sessions_stopped_early_names_each_stop(change, values, stop, monkeypatch):
    _, check = executed(monkeypatch, "sessions", change, **values)
    assert_reasons(check, "sessions_stopped_early",
                   sentence="Sessions stopped at a failure or budget; complete conversation coverage not established.",
                   session_stops=[stop], sessions_stopped=1)


def test_sessions_stopped_when_live_history_outgrows_the_context(monkeypatch):
    def long_first_answer(count, spec):
        if spec.workload.get("turn_id") == 0 and spec.workload["session_id"].endswith(":2"):
            return {"output": f"Session_0002_live{' ' * 400}"}
        return {}
    _, check = executed(monkeypatch, "sessions", long_first_answer, context_limit=500, sessions={"modes": ["live"]})
    assert_reasons(check, "sessions_stopped_early",
                   sentence="Sessions stopped at a failure or budget; complete conversation coverage not established.",
                   session_stops=["history_over_context"], sessions_stopped=1)


@pytest.mark.parametrize("during_send", [False, True], ids=["turn-pause", "final-send"])
def test_sessions_stopped_when_the_workload_is_cancelled_mid_session(monkeypatch, during_send):
    from giraffe import workloads
    from giraffe.models import RunConfig
    from tests.virtual_clock import run_virtual

    configured = RunConfig.model_validate({
        "targets": [TARGET], "checks": ["sessions"], "samples": 2, "max_output_tokens": 32,
        "request_timeout_seconds": 1, "context_limit": 8192, "limits": {"min_samples": 2},
        "sessions": {"sessions": 3, "concurrency": 2, "modes": ["fixed"], "delay_seconds": 10,
                     "turns": ["Remember the name.", "Repeat the name."]}})

    async def body():
        sending_last_turn = asyncio.Event()

        class InterruptedClient(Client):
            async def execute(self, spec, first_output_event=None):
                if during_send and spec.workload["turn_id"] == 1 and spec.workload["session_id"].endswith(":2"):
                    sending_last_turn.set()
                    await asyncio.Future()
                return await super().execute(spec, first_output_event=first_output_event)

        run = runner._Run(configured, None, None)
        target = configured.targets[0]
        task = asyncio.create_task(workloads.sessions(run, target, InterruptedClient()))
        if during_send:
            await sending_last_turn.wait()
        else:
            await asyncio.sleep(15)  # the third conversation is in its turn pause
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return run, next(check for check in runner._checks(run, target) if check.id == "sessions")

    run, check = run_virtual(monkeypatch, body())
    if during_send:
        assert [record.status for record in run.records] == ["completed"] * 5 + ["cancelled"]
        final_session = check.metrics["sessions"]["sessions"][-1]
        assert final_session["completed_turns"] == final_session["planned_turns"] == 2
        assert final_session["stop_reason"] is None
        assert_reasons(check, "unfinished", sentence="Requested workload coverage unfinished within shared budgets.",
                       no_records=False)
    else:
        assert [record.status for record in run.records] == ["completed"] * 5
        assert_reasons(check, "sessions_stopped_early",
                       sentence="Sessions stopped at a failure or budget; complete conversation coverage not established.",
                       session_stops=["interrupted"], sessions_stopped=1)


def test_sessions_stopped_when_a_sampled_input_cannot_be_prepared(monkeypatch):
    from giraffe import session_sampling

    async def prepare(run, target, prompt, tokens):
        # Stub: the local tokenizer sizes 100-token inputs and cannot size 200-token ones.
        if tokens == 200:
            return {"status": "unavailable", "reason": "requested input length could not be prepared"}
        return {"status": "calibrated", "messages": [{"role": "user", "content": prompt}], "input_tokens": tokens}
    monkeypatch.setattr(session_sampling, "prepare_session_input", prepare)
    _, check = executed(monkeypatch, "sessions", sessions={
        "profile": "performance", "modes": ["live"], "sessions": 3, "concurrency": 3,
        "workloads": [{"name": "chat", "turns": ["Say hello", "Say goodbye"]}],
        # Seed 3 samples one 200-token input, in the third conversation only.
        "sampling": {"seed": 3, "input_tokens": {"values": [100, 200], "weights": [5, 1]}}})
    assert_reasons(check, "sessions_stopped_early",
                   sentence="Sessions stopped at a failure or budget; complete conversation coverage not established.",
                   session_stops=["input_not_prepared"], sessions_stopped=1)


def test_sessions_with_too_few_completed_conversations_per_mode(monkeypatch):
    # Every conversation stops at its second turn: the per-mode count rewrites the stop sentence.
    _, check = executed(monkeypatch, "sessions", context_limit=230)
    assert_reasons(check, "too_few_samples", sentence="Insufficient completed independent sessions per mode.",
                   mode="fixed", completed=0, required=2)
    _, check = executed(monkeypatch, "sessions", lambda count, spec: {"finish_reason": "length"} if (
        spec.workload["mode"] == "live" and spec.workload["turn_id"] == 1) else {}, sessions={"modes": ["fixed", "live"]})
    assert_reasons(check, "too_few_samples", sentence="Insufficient completed independent sessions per mode.",
                   mode="live", completed=0, required=2)


def test_sessions_not_observed_concurrently(monkeypatch):
    _, check = executed(monkeypatch, "sessions", sessions={"concurrency": 1})
    assert_reasons(check, "session_concurrency_below_two",
                   sentence="Conversations were not observed concurrently: session concurrency is below two.",
                   concurrency=1)
    _, check = executed(monkeypatch, "sessions", lambda count, spec: {"stream": False})
    assert_reasons(check, "missing_concurrent_answers",
                   sentence="Conversations were not observed concurrently: no session turn's output overlapped",
                   stream=False, configured_concurrency=3, evidenced_overlap=0)
    _, check = executed(monkeypatch, "sessions", lambda count, spec: {
        "first_output_ms": 100 * count, "last_output_ms": 100 * count + 10, "stream_end_ms": 100 * count + 10,
        "elapsed_ms": 100 * count + 10})
    assert_reasons(check, "missing_concurrent_answers",
                   sentence="client overlap alone does not show server concurrency.",
                   stream=True, configured_concurrency=3, evidenced_overlap=1)


def test_sessions_task_failure_fails_the_shared_limits(monkeypatch):
    _, check = executed(monkeypatch, "sessions", third_session_second_turn(output="nope"))
    assert check.status == "fail"
    assert_reasons(check, "workload_limits_violated",
                   sentence="Workload task checks or request errors violated configured limits",
                   violated=["task_check"], cap_violations=0, failed_tasks=1, error_rate=0.0, max_error_rate=0.0)


def odd_answers_vary(count, spec):
    return {"output": "A different answer."} if count % 2 else {}


def test_consistency_within_a_level(monkeypatch):
    _, check = executed(monkeypatch, "consistency", odd_answers_vary, consistency={"strict": True})
    assert_reasons(check, "strict_consistency_violated",
                   sentence="Configured strict consistency violated; correctness is reported independently.",
                   scope="within_level", distinct_answers=2, level=1, agreement_rate=0.5,
                   scenario="consistency_c1_short_p2")
    _, check = executed(monkeypatch, "consistency", odd_answers_vary)
    assert_reasons(check, "answer_variation_not_enforced", sentence="Answer variation observed; enable strict to enforce.",
                   scope="within_level", distinct_answers=2, level=1, agreement_rate=0.5)


def level_two(**fields):
    return lambda count, spec: fields if spec.workload.get("level") == 2 else {}


def test_consistency_across_levels(monkeypatch):
    _, check = executed(monkeypatch, "consistency", level_two(output="other"), consistency={"levels": [1, 2], "strict": True})
    assert_reasons(check, "strict_consistency_violated",
                   sentence="Strict cross-level answer consistency violated against level-1 modal answer.",
                   scope="cross_level", level=2, agreement_rate=0.0, scenario="consistency_c2_short_p2")
    # Level-2 answers that overlap on the server qualify, so only the variation is left.
    _, check = executed(monkeypatch, "consistency", level_two(output="other"), delay=.02, consistency={"levels": [1, 2]})
    assert_reasons(check, "answer_variation_not_enforced",
                   sentence="Cross-level answer variation observed; enable strict to enforce.",
                   scope="cross_level", level=2, agreement_rate=0.0)
    _, check = executed(monkeypatch, "consistency", level_two(output=""), consistency={"levels": [1, 2]})
    assert_reasons(check, "cross_level_comparison_unavailable", sentence="Missing comparable level-1 answer baseline.",
                   level=2, scenario="consistency_c2_short_p2", baseline_found=True)


def test_consistency_repetition_coverage(monkeypatch):
    # Level-2 answers with no server-evidenced overlap do not qualify.
    _, check = executed(monkeypatch, "consistency", consistency={"levels": [1, 2]})
    assert_reasons(check, "repetition_coverage_insufficient",
                   sentence="Repetition/load coverage lacks sufficient samples or server-evidenced overlap",
                   issued=2, expected=2, answers=2, qualified=0, required=2)


# --- consistency token probabilities ------------------------------------------------------------

def logprobs(*, diverge=False, drift=False, missing=False):
    """Answers that carry token probabilities; every second one diverges, drifts or carries none."""
    import re
    from giraffe.logprobs import collect_logprobs

    def change(count, spec):
        output = str(spec.expected)
        if diverge and count % 2:
            output = "Diverged" + output[output.index(" "):]
        tokens = [{"token": text, "bytes": list(text.encode()), "logprob": -.5 if drift and count % 2 else -.05,
                   "top_logprobs": []} for text in re.findall(r"\S+\s*", output)]
        raw = None if missing and count % 2 else {"content": tokens}
        return {"output": output, "logprob_evidence": collect_logprobs(raw, output, 0)}
    return change


@pytest.mark.parametrize(("change", "options", "code", "params"), [
    (logprobs(diverge=True), {"strict": True}, "logprob_consistency_failed", {"fail_causes": ["token_divergence"]}),
    (logprobs(drift=True), {"strict": True}, "logprob_consistency_failed",
     {"fail_causes": ["delta_exceeds_tolerance"]}),
    (logprobs(missing=True), {"strict": True, "support": "required"}, "logprob_consistency_failed",
     {"fail_causes": ["logprobs_missing"]}),
    (logprobs(drift=True), {"strict": False}, "logprob_comparison_incomplete", {}),
])
def test_logprob_consistency_outcomes(change, options, code, params, monkeypatch):
    _, check = executed(monkeypatch, "consistency", change, consistency={
        "logprobs": {"tolerance": .01, "top_logprobs": 0, "priming_rounds": 0, **options}})
    # The two codes share one sentence: the status tells them apart.
    assert check.status == ("fail" if code == "logprob_consistency_failed" else "inconclusive")
    assert_reasons(check, code, sentence="Token probability consistency or capability expectation is not satisfied",
                   **params)
    assert check.reasons[0].params == params


def short_logprob_answers(count, spec):
    import re
    from giraffe.logprobs import collect_logprobs
    output = "Short stable answer."
    tokens = [{"token": text, "bytes": list(text.encode()), "logprob": -.05, "top_logprobs": []}
              for text in re.findall(r"\S+\s*", output)]
    return {"output": output, "logprob_evidence": collect_logprobs({"content": tokens}, output, 0)}


def truncated_priming(count, spec):
    fields = logprobs()(count, spec)
    return fields | {"finish_reason": "length"} if spec.workload.get("phase") == "priming" else fields


@pytest.mark.parametrize(("change", "priming", "gaps", "sentence"), [
    (truncated_priming, 1, ["output_budget_exhausted"], "The output budget (32 tokens) was exhausted"),
    (short_logprob_answers, 0, ["too_few_positions"], "Fewer than 32 token positions were compared."),
])
def test_logprob_comparison_incomplete_names_its_coverage_gaps(change, priming, gaps, sentence, monkeypatch):
    _, check = executed(monkeypatch, "consistency", change, consistency={
        "logprobs": {"tolerance": .01, "top_logprobs": 0, "priming_rounds": priming, "strict": False}})
    assert check.status == "inconclusive" and sentence in check.summary
    assert_reasons(check, "logprob_comparison_incomplete",
                   sentence="Token probability consistency or capability expectation is not satisfied",
                   coverage_gaps=gaps)


@pytest.mark.parametrize(("stream", "gap", "sentence"), [
    (False, "streaming_off", "Server-side concurrency needs streamed output timing."),
    (True, "overlap_not_evidenced", "Requested concurrency was not evidenced by overlapping server output."),
])
def test_logprob_coverage_gaps_follow_the_sample_count_branch(stream, gap, sentence, monkeypatch):
    # Here the repetition coverage code leads; the gap labels still follow the coverage sentence's branch.
    from giraffe.logprob_workload import assess_logprobs
    run, check = executed(monkeypatch, "consistency", lambda count, spec: logprobs()(count, spec) | {"stream": stream},
                          consistency={"levels": [1, 2], "logprobs": {"tolerance": .01, "top_logprobs": 0,
                                                                     "priming_rounds": 0, "strict": False}})
    assert sentence in check.summary and check.reasons[0].code == "repetition_coverage_insufficient"
    _, comparison_reason = assess_logprobs(run.records, run.config.consistency, min_samples=2)
    assert comparison_reason.params["coverage_gaps"] == [gap, "too_few_positions"]
    # The gap picks the step whatever reason leads: this lead alone would always ask for parallel serving.
    assert check.advice.startswith("Enable parallel serving")


def test_logprob_budget_stop_does_not_infer_delivery_from_zero_samples(monkeypatch):
    run, check = executed(
        monkeypatch,
        "consistency",
        logprobs(),
        max_requests=4,
        consistency={"levels": [1, 2], "logprobs": {"response_mode": "stream", "top_logprobs": 0}},
    )
    assert [record.workload["level"] for record in run.records] == [1] * 4
    assert check.status == "inconclusive"
    assert_reasons(
        check,
        "logprob_comparison_incomplete",
        sentence="Token probability consistency or capability expectation is not satisfied",
        coverage_gaps=["too_few_positions"],
    )
    assert "no_samples_sent" in check.metrics["logprobs"]["conditions"][-1]["coverage_codes"]
    assert check.advice.startswith("Enable streaming (stream: true")


# --- tools ---------------------------------------------------------------------------------------

class ToolClient:
    """Answers each tool request with its declared calls unless ``change`` says otherwise."""

    def __init__(self, change=None):
        self.count, self.change = 0, change or (lambda spec: {})

    async def execute(self, spec, first_output_event=None):
        import json
        self.count += 1
        output = str(spec.expected or "K7P4")
        if spec.workload.get("selection") == "conversation" and spec.workload.get("turn_id"):
            output = spec.messages[-1]["content"]
        calls = [{"id": f"call_{index}", "type": "function", "function": {
            "name": call.name, "arguments": json.dumps(call.arguments)}}
            for index, call in enumerate(spec.tool_expectation.expected_calls or [])] if spec.tool_expectation else []
        fields = dict(id=f"r{self.count}", target="local", fixture_id=spec.fixture_id, scenario=spec.scenario,
                      check_ids=spec.check_ids, started_at="now", status="completed", valid=True, output=output,
                      requested_max_tokens=spec.max_tokens, first_output_ms=1, elapsed_ms=10, finish_reason="stop",
                      completion_tokens=1, input_tokens=1, tool_calls=calls,
                      assistant_message={"role": "assistant", "content": output, "tool_calls": calls})
        return RequestRecord(**(fields | self.change(spec)))


CONVERSATION = {
    "fixture_id": "weather", "messages": [{"role": "user", "content": "Check weather."}],
    "tools": [{"type": "function", "function": {"name": "weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
    "steps": [{"expected_calls": [{"name": "weather", "arguments": {"city": "Warsaw"},
                                    "result": {"weather": "sunny", "observation_id": "{{observation_id}}"}}]}],
    "final_content": [{"mode": "contains", "value": "sunny"}, {"mode": "contains", "value": "{{observation_id}}"}]}
FAILED = {"status": "failed", "valid": False, "error": "request failed", "error_code": "request_failed"}
# Errors within the allowance leave the tools ladder's own verdict as the last one written.
LENIENT = {"min_samples": 2, "max_error_rate": 1}


def tool_check(monkeypatch, change=None, evaluated=None, **values):
    """The finalized check; ``evaluated`` collects the verdict before a run stop replaces its headline."""
    from giraffe import interaction_evaluation, workloads
    from giraffe.models import CheckResult, RunConfig
    from tests.virtual_clock import run_virtual

    configured = RunConfig.model_validate({
        "targets": [TARGET], "checks": ["tools"], "samples": 1, "max_output_tokens": 96,
        "request_timeout_seconds": .5, "context_limit": 8192, "limits": {"min_samples": 2}, **values})

    async def body():
        run = runner._Run(configured, None, None)
        await workloads.tools(run, configured.targets[0], ToolClient(change))
        if evaluated is not None:
            status, summary, reason = interaction_evaluation._evaluate_tools(
                run.records, run.observations["local"].get("tool_conversations", []), configured, {})
            evaluated.append(CheckResult(id="tools", target="local", title="Tools", status=status, summary=summary,
                                         reasons=[reason]))
        return next(check for check in runner._checks(run, configured.targets[0]) if check.id == "tools")
    return run_virtual(monkeypatch, body())


def test_tool_components_match_the_evaluation_model():
    from giraffe import interaction_evaluation, reason_codes as rc
    from giraffe.models import ToolEvaluation
    assert set(interaction_evaluation.TOOL_EVALUATION_COMPONENTS) == {
        name for name, field in ToolEvaluation.model_fields.items() if name != "support"}
    assert rc._allowed(rc.VERDICT_REASONS["tool_fixture_failed"].values["failed_components"]) == frozenset(
        {*interaction_evaluation.TOOL_EVALUATION_COMPONENTS, "request_error", "conversation"})


def test_tool_fixture_failed_names_the_failed_components(monkeypatch):
    check = tool_check(monkeypatch, lambda spec: FAILED, limits=LENIENT)
    assert check.status == "fail"
    assert_reasons(check, "tool_fixture_failed", sentence="Required tool fixture failed; declared choice, text and calls",
                   failed_components=["protocol", "request_error"], count=2)
    assert "conversation_reasons" not in check.reasons[0].params


def test_tool_fixture_failed_names_semantic_components_and_conversation_reasons(monkeypatch):
    """The shared limits supersede the tool finding when its request scores False."""
    import json
    from giraffe import interaction_evaluation, workloads
    from giraffe.models import CheckResult, RunConfig
    from tests.virtual_clock import run_virtual

    from tests.test_tool_choice import fixture

    def change(spec):
        if spec.workload.get("selection") == "conversation":
            return {} if spec.workload.get("turn_id") else {"tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "other", "arguments": "{}"}}]}
        if spec.workload.get("tool_fixture_id") == "required":  # no call where one is required: choice fails
            return {"tool_calls": [], "assistant_message": {"role": "assistant", "content": "x"}}
        return {"tool_calls": [{"id": "call_0", "type": "function", "function": {  # schema-invalid arguments
            "name": "get_weather", "arguments": json.dumps({"town": 1})}}]}
    configured = RunConfig.model_validate({
        "targets": [TARGET], "checks": ["tools"], "samples": 2, "max_output_tokens": 96,
        "request_timeout_seconds": .5, "context_limit": 8192, "limits": LENIENT,
        "tool_checks": {"fixtures": [fixture("required").model_dump(mode="json"),
                                     fixture("named", name="get_weather").model_dump(mode="json")],
                        "conversations": [CONVERSATION], "modes": ["complete"]}})

    async def body():
        run = runner._Run(configured, None, None)
        await workloads.tools(run, configured.targets[0], ToolClient(change))
        return run, next(check for check in runner._checks(run, configured.targets[0]) if check.id == "tools")
    run, live = run_virtual(monkeypatch, body())
    assert live.reasons[0].code == "workload_limits_violated"
    status, summary, reason = interaction_evaluation._evaluate_tools(
        run.records, run.observations["local"]["tool_conversations"], configured, {}
    )
    check = CheckResult(id="tools", target="local", title="Tools", status=status, summary=summary, reasons=[reason])
    assert_reasons(check, "tool_fixture_failed", sentence="Required tool fixture failed;",
                   count=3, conversation_reasons=["invalid_call"])
    assert {"choice", "arguments", "conversation"} <= set(reason.params["failed_components"])


def test_tool_task_failure_is_rewritten_by_the_shared_limits(monkeypatch):
    def wrong_function(spec):
        return {"tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "other", "arguments": "{}"}}]}
    check = tool_check(monkeypatch, wrong_function)
    assert_reasons(check, "workload_limits_violated",
                   sentence="Workload task checks or request errors violated configured limits",
                   violated=["task_check"], failed_tasks=2)


def test_tool_evaluation_unverified_names_the_conversation_reason(monkeypatch):
    check = tool_check(monkeypatch, lambda spec: {"finish_reason": "length"} if (
        spec.workload.get("selection") == "conversation") else {}, limits=LENIENT,
        tool_checks={"conversations": [CONVERSATION], "modes": ["complete"]})
    assert_reasons(check, "tool_evaluation_unverified",
                   sentence="Tool fixture evaluation could not establish correctness. See component outcomes.",
                   conversation_reasons=["truncated"])


def test_a_conversation_the_run_refused_is_named_as_refused_not_as_a_spent_budget(monkeypatch):
    """The session keeps its persisted value; the reason states only that the run refused the next turn."""
    evaluated = []
    check = tool_check(monkeypatch, evaluated=evaluated, max_requests=1, limits=LENIENT,
                       tool_checks={"conversations": [CONVERSATION], "modes": ["complete"]})
    assert [(session["status"], session["reason"]) for session in check.metrics["conversations"]] == [
        ("inconclusive", "budget_exhausted")]
    assert_reasons(check, "budget_limited", sentence="Request budget reached before this check finished.")
    assert_reasons(evaluated[0], "tool_evaluation_unverified",
                   sentence="Tool fixture evaluation could not establish correctness. See component outcomes.",
                   conversation_reasons=["run_refused"])


def test_tool_coverage_incomplete_names_the_missing_cases(monkeypatch):
    evaluated = []
    check = tool_check(monkeypatch, evaluated=evaluated, max_requests=1)
    assert_reasons(check, "budget_limited", sentence="Request budget reached before this check finished.")
    assert check.metrics["missing_cases"] == [{"fixture_id": "weather", "mode": "stream"}]
    assert_reasons(evaluated[0], "tool_coverage_incomplete",
                   sentence="Tool fixture coverage unfinished. Legacy forced selection is separate diagnostic evidence.",
                   count=1)


def test_tool_timing_violations_under_client_delay(monkeypatch):
    # Stub: client-delay windows that cover every violation (no real scheduler lag here). The later
    # delay branch skips tools, so the attributing sentence and its code stand.
    monkeypatch.setattr(timing, "run_quality", lambda *args, **kwargs: {
        "status": "client_delayed", "affected_metrics": {"latency_ms": ["r1", "r2"]}})
    check = tool_check(monkeypatch, limits={"min_samples": 2, "latency_ms": 5})
    assert_reasons(check, "client_delayed",
                   sentence="Client scheduling delay prevents attributing timing violations to the endpoint.",
                   violations=2)


@pytest.mark.realtime(reason="The workload sends actual HTTP requests to a loopback fake endpoint.")
@pytest.mark.parametrize("mode", ["variable_correct", "healthy"])
async def test_mixed_workload_reasons_survive_report_round_trip(mode, tmp_path, local_tokenizer):
    stop = asyncio.Event()

    def progress(event):
        if event["event"] == "request_completed" and "tools" in event["request"]["check_ids"]:
            stop.set()

    with FakeEndpoint(mode=mode) as endpoint:
        report = await runner.run_suite(
            endpoint_config(
                endpoint,
                checks=["serving", "consistency", "tools"],
                consistency={"strict": True, "levels": [1], "repetitions": 2, "shapes": ["short"]},
                tool_calling=True,
                tool_checks={"modes": ["complete", "stream"]},
                test_options={"tools": {"samples": 1}},
                retention="none",
            ),
            stop_event=stop,
            progress=progress,
        )
        sent = len(endpoint.requests)

    write_report(report, tmp_path)
    saved = load_report(tmp_path)
    assert len(report.requests) == len(saved.requests) == sent == 11
    selected = {result.id: result for result in report.checks}
    restored = {result.id: result for result in saved.checks}
    for check_id in ("serving", "consistency", "tools"):
        live, stored = selected[check_id], restored[check_id]
        assert stored.status == live.status
        assert stored.reasons == live.reasons
        assert stored.evidence_ids == live.evidence_ids
        assert live.evidence_ids == [r.id for r in report.requests if check_id in r.check_ids]
    assert restored["serving"].status == "pass"
    assert restored["serving"].reasons == []
    assert [len(restored[check_id].evidence_ids) for check_id in ("serving", "consistency", "tools")] == [3, 6, 1]
    assert [record.scenario for record in saved.requests] == [
        "initial", "performance_evidence_probe", "warm", "warm",
        "consistency_c1_short_p0", "consistency_c1_short_p0",
        "consistency_c1_short_p1", "consistency_c1_short_p1",
        "consistency_c1_short_p2", "consistency_c1_short_p2",
        "tools_auto_complete",
    ]
    assert restored["tools"].status == "inconclusive"
    assert_reasons(
        restored["tools"],
        "run_stopped_by_user",
        sentence="Stopped by you after 11 of 11 planned requests.",
    )
    assert [(row["mode"], row["passed"], row["unfinished"]) for row in restored["tools"].metrics["attempts"]] == [
        ("stream", 0, 1), ("complete", 1, 0)]
    assert runner.stop_kind_of(saved) == states.STOP_KIND_USER
    assert saved.observations["request_counts"]["sent"] == sent
    if mode == "variable_correct":
        assert restored["consistency"].status == "fail"
        assert_reasons(
            restored["consistency"],
            "strict_consistency_violated",
            sentence="Configured strict consistency violated; correctness is reported independently.",
            scope="within_level",
            scenario="consistency_c1_short_p2",
            distinct_answers=2,
            level=1,
            agreement_rate=0.5,
        )
    else:
        assert restored["consistency"].status == "pass"
        assert restored["consistency"].reasons == []

    assert all(not record.output for record in saved.requests)


def test_session_stop_reason_survives_without_private_bookkeeping(monkeypatch, tmp_path, local_tokenizer):
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual

    async def body():
        stop = asyncio.Event()
        completed_by_turn = {"session_fixed_turn0": 0, "session_fixed_turn1": 0}

        def progress(event):
            if event["event"] != "request_completed" or event["scenario"] not in completed_by_turn:
                return
            completed_by_turn[event["scenario"]] += 1
            if list(completed_by_turn.values()) == [3, 2]:
                asyncio.get_running_loop().call_soon(stop.set)

        with SimEndpoint() as endpoint:
            report = await runner.run_suite(
                endpoint_config(
                    endpoint,
                    checks=["sessions"],
                    sessions={"sessions": 3, "concurrency": 2, "modes": ["fixed"], "delay_seconds": .1},
                    retention="none",
                ),
                progress=progress,
                stop_event=stop,
            )
            return report, len(endpoint.requests)

    report, sent = run_virtual(monkeypatch, body())
    path = write_report(report, tmp_path)
    saved = load_report(tmp_path)
    sessions = next(check for check in saved.checks if check.id == "sessions")
    assert sessions.status == "inconclusive"
    assert_reasons(
        sessions,
        "sessions_stopped_early",
        sentence="Sessions stopped at a failure or budget; complete conversation coverage not established.",
        session_stops=["interrupted"],
        sessions_stopped=1,
    )
    assert sessions.evidence_ids == [record.id for record in saved.requests if "sessions" in record.check_ids]
    assert len(sessions.evidence_ids) == 5
    assert saved.observations["request_counts"]["sent"] == sent == 6
    assert runner.stop_kind_of(saved) == states.STOP_KIND_USER
    assert "session_stop_codes" not in path.read_text()
    assert all(not record.output for record in saved.requests)
