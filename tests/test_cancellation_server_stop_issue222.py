"""Issue #222: selecting Cancellation always checks server stop, and never passes without it."""
import asyncio
import itertools

import pytest
from pydantic import ValidationError

from giraffe import clock, reason_codes as rc, runner
from giraffe.backend_cancellation import exercise
from giraffe.check_verdicts import _CAUSE_STEPS, mechanism_remedy
from giraffe.models import CheckOptions, CheckResult, RunConfig, Target
from tests.reasons import assert_reasons
from tests.test_runner import FakeClient, check, config, stopped_evidence
from tests.virtual_clock import run_virtual

SECTIONS = ("client_cancelled", "output_limits", "followup", "server_stopped", "answer")


@pytest.fixture(autouse=True)
def client(monkeypatch):
    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    return FakeClient


def run_cancellation(monkeypatch, *, settings=None, change=None, evidence=None):
    """One Cancellation run on the fake endpoint; ``evidence`` replaces the server-stop probes."""
    if evidence is not None:
        import giraffe.backend_cancellation

        async def recorded(run, target, client, fixtures):
            run.observations[target.name]["backend_cancellation"] = evidence

        monkeypatch.setattr(giraffe.backend_cancellation, "exercise", recorded)
    if change is not None:
        original = FakeClient.execute

        async def changed(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            change(spec, record)
            return record

        monkeypatch.setattr(FakeClient, "execute", changed)

    async def scenario():
        return await runner.run_suite(settings or config(checks=["cancellation"]))
    report = run_virtual(monkeypatch, scenario())
    return report, check(report, "cancellation")


def test_issue_repro_default_cancellation_without_trace_is_inconclusive_not_pass(monkeypatch):
    # On main this was PASS with "Server stopped: Unverified": the server was never checked.
    target = Target(name="service", model="local", url="http://localhost:1234", metrics_profile="vllm-v1")
    report, result = run_cancellation(monkeypatch, settings=config(targets=[target], checks=["cancellation"]))
    stopped = result.metrics["cancellation_results"]["server_stopped"]
    assert (stopped["status"], stopped["reason"], stopped["attempted"]) == ("inconclusive", "no_trace_configured", 0)
    assert result.status == "inconclusive" and report.overall == "inconclusive"
    assert result.metrics["mechanism_cause"] == "server_no_trace_configured"
    # Every other part passed, and each is reported on its own.
    assert {key: result.metrics["cancellation_results"][key]["status"] for key in SECTIONS} == {
        "client_cancelled": "pass", "output_limits": "pass", "followup": "pass",
        "server_stopped": "inconclusive", "answer": "pass"}
    # The CLI summary carries every part, the server reason and the vLLM trace setup to conclude.
    assert result.summary.startswith("Client cancelled: pass; follow-up: pass; output limits: pass; "
                                     "server stopped: inconclusive; answer check: pass. ")
    assert_reasons(result, "backend_unverified", backend_cause="trace_not_configured",
                   sentence="server-side stop inconclusive (no vLLM trace_file is configured")
    assert "To conclude, start vLLM with --scheduler-cls giraffe.vllm_cancellation_hooks.CancellationScheduler" in result.summary
    # No trace: nothing extra is sent for server stop.
    assert not any(r.scenario.startswith("backend_cancel") for r in report.requests)


def _client(kind):
    def change(spec, record):
        if spec.scenario == "client_cancel" and kind != "ok":
            record.status, record.valid, record.client_cancelled_at_ns = "completed", True, None
            record.finish_reason = "length" if kind == "reply_finished_at_cap" else "stop"
            # Coalescing evidence: every chunk arrived in one read, past the trigger, before the client could cut.
            record.answer_chunks = record.generation_chunks = 100 if kind == "reply_finished_unstreamed" else 3
            record.final_read_generation_chunks = 100 if kind == "reply_finished_unstreamed" else 1
            # Multi-token events (8 tokens in 3 chunks) are normal streaming: usage is no buffering evidence.
            record.completion_tokens = 100 if kind == "reply_finished_unstreamed" else 8
    return change


def _followup(kind):
    def change(spec, record):
        if kind == "fail" and spec.scenario == "cancellation_probe":
            record.status, record.valid = "failed", False
        if kind == "delayed" and spec.scenario == "cancellation_probe":
            record.first_output_ms = 5000
    return change


def _wrong_after_correct_baseline(spec, record):
    if spec.scenario == "cancellation_probe" and spec.fixture_id == "short.code.v2":
        record.output = "Wrong answer"


SERVER = {
    "pass": stopped_evidence(),
    "fail": {"status": "fail", "attempted": 1, "planned": 1, "probes": [{"status": "fail", "followup_id": "f", "server_stop": {
        "status": "fail", "reason": "kept_running", "summary": "Kept running."}}]},
    "no_trace_configured": {"status": "inconclusive", "reason": "no_trace_configured", "runtime": "sglang",
                            "attempted": 0, "probes": []},
    "reply_finished_at_cap": {"status": "inconclusive", "attempted": 1, "planned": 1, "probes": [
        {"status": "inconclusive", "followup_id": "f", "followup_valid": True,
         "server_stop": {"status": "inconclusive", "reason": "reply_finished_at_cap",
                                                    "summary": "Reply finished."}}]},
}


def expected(client, followup, server, wrong):
    if followup == "fail" or server == "fail":
        return "fail", "server_failed" if server == "fail" else "followup_failed"
    status, cause = (("inconclusive", client) if client != "ok" else
                     ("inconclusive", "followup_delayed") if followup == "delayed" else
                     ("inconclusive", "server_" + server) if server != "pass" else ("pass", None))
    return ("fail" if wrong else status), cause


@pytest.mark.parametrize("client_kind,followup,server,wrong", list(itertools.product(
    ["ok", "reply_finished_at_cap", "reply_finished_unstreamed", "reply_finished_early"], ["ok", "fail", "delayed"],
    list(SERVER), [False, True])))
def test_verdict_matrix_never_contradicts_its_sections(monkeypatch, client_kind, followup, server, wrong):
    changes = [_client(client_kind), _followup(followup)] + ([_wrong_after_correct_baseline] if wrong else [])

    def change(spec, record):
        for item in changes:
            item(spec, record)
        if spec.scenario == "cancellation_baseline":
            record.first_output_ms = 2
    _, result = run_cancellation(monkeypatch, change=change, evidence=SERVER[server])
    sections = {key: result.metrics["cancellation_results"][key] for key in SECTIONS}
    statuses = {key: section["status"] for key, section in sections.items()}
    # Server stop is only ever pass, fail or inconclusive, with a reason.
    assert set(statuses.values()) <= {"pass", "fail", "inconclusive"}
    assert sections["server_stopped"]["reason"]
    # The invariant: an overall verdict always has a section that explains it, and none that contradicts it.
    values = set(statuses.values())
    if result.status == "fail":
        assert "fail" in values, statuses
    elif result.status == "inconclusive":
        assert "inconclusive" in values and "fail" not in values, statuses
    else:
        assert values == {"pass"}, statuses
    status, cause = expected(client_kind, followup, server, wrong)
    assert result.status == status, (result.summary, statuses)
    mechanism = result.metrics.get("answer_verdict", {}).get("mechanism", {}).get("cause", result.metrics["mechanism_cause"])
    assert mechanism == cause
    if client_kind != "ok":
        assert sections["client_cancelled"]["reason"] == client_kind
        assert sections["client_cancelled"]["summary"] == "Reply finished before cancellation could be exercised."
    # Failed follow-ups have no answer to score, so their wrong text cannot fail the answer part.
    assert (statuses["answer"] == "fail") == (wrong and followup != "fail")
    if wrong:
        assert result.status == "fail"


def test_model_copy_miss_does_not_mask_unconfirmed_server_stop(monkeypatch):
    def wrong_everywhere(spec, record):
        if spec.fixture_id == "short.code.v2":
            record.output = "I can't fulfill this request."

    _, result = run_cancellation(monkeypatch, change=wrong_everywhere)
    assert result.status == "inconclusive"
    assert result.metrics["mechanism_cause"] == "server_runtime_undeclared"
    sections = result.metrics["cancellation_results"]
    assert sections["followup"]["status"] == "pass"
    assert sections["server_stopped"]["status"] == "inconclusive"
    answer = sections["answer"]
    assert answer["status"] == "pass"
    assert answer["copy_cause"] == "model"
    assert answer["label"] == "Reply received, copy score failed"
    assert (answer["copy_correct"], answer["copy_scored"]) == (1, 2)
    assert "short.code.v2" in answer["summary"]
    assert result.summary.startswith("Client cancelled: pass; follow-up: pass; output limits: pass; "
                                     "server stopped: inconclusive; answer check: pass. ")
    assert "reply received, copy score failed" in result.summary
    assert "checks passed" not in result.summary
    assert_reasons(result, "backend_unverified", backend_cause="runtime_unconfirmed",
                   sentence="the serving engine is not declared")


# The visible "To conclude" step for each reason server stop or client cancellation stayed inconclusive.
REMEDIES = {
    "server_no_stream": "enable streaming",
    "server_runtime_unsupported": "accept server stop as unconfirmed: this engine writes no per-request termination trace",
    "server_runtime_undeclared": "declare the engine (metrics_profile or deployment runtime)",
    "server_remote_target": "rerun Giraffe on the server's machine against a localhost URL",
    "server_trace_unavailable": "check that the trace or log path exists and Giraffe can read it",
    "server_trace_prerequisite": "fix the reported prerequisite: Ollama must run with OLLAMA_NUM_PARALLEL=1",
    "server_reply_finished_at_cap": "raise test_options.cancellation.max_output_tokens so the reply is still streaming",
    "server_reply_finished_unstreamed": "disable response buffering or event coalescing",
    "server_natural_completion_race": "rerun, and if it repeats, check that the server aborts a request",
    "server_exporter_delay": "raise cleanup_seconds or reduce the trace exporter's batching delay",
    "server_trace_timing_unavailable": "collect SGLang traces through `giraffe sglang-traces --output FILE`",
    "server_no_matching_trace": "check the trace file is the one this server writes now, and raise trace_wait_seconds",
    "server_request_id_missing": "check that the server's streamed responses carry a request id",
    "server_reply_finished_early": "lower test_options.cancellation.cancel_after_chunks",
    "reply_finished_early": "lower test_options.cancellation.cancel_after_chunks",
    "server_capacity_only": "accept server stop as unconfirmed on Ollama, which reports only capacity release",
    "server_incomplete": "give the run enough request budget and time for every server-stop probe",
    "server_not_run": "give the run enough request budget and time for every server-stop probe",
    "reply_finished_at_cap": "raise test_options.cancellation.max_output_tokens so the reply is still streaming",
    "reply_finished_unstreamed": "disable response buffering or event coalescing",
}
TRACE_SETUP = {
    "vllm": "start vLLM with --scheduler-cls giraffe.vllm_cancellation_hooks.CancellationScheduler, with Giraffe "
            "installed in the vLLM server's Python environment",
    "sglang": "run `giraffe sglang-traces --output FILE` (sglang-tracing extra) with SGLang exporting OTLP traces",
    "ollama": "accept server stop as unconfirmed on Ollama",
}


def _concluded(cause, runtime=None):
    settings = config(checks=["cancellation"])
    stopped = {"status": "inconclusive", "reason": cause.removeprefix("server_"), "runtime": runtime,
               "summary": "Server stop was not confirmed.",
               "prerequisite": "Ollama must run with OLLAMA_NUM_PARALLEL=1."}
    result = CheckResult(id="cancellation", title="Cancellation", target="service", status="inconclusive",
                         summary="Client cancelled: pass; follow-up: pass; output limits: pass; "
                                 "server stopped: inconclusive; answer check: pass. Measured.",
                         metrics={"mechanism_cause": cause, "cancellation_results": {"server_stopped": stopped}})
    return runner._verdict_summary(result, settings, [], "", None)


@pytest.mark.parametrize("cause", sorted(REMEDIES))
def test_inconclusive_cancellation_names_the_step_for_its_reason(cause):
    summary = _concluded(cause)
    assert "To conclude, " + REMEDIES[cause] in summary
    rerun = cause not in {"server_runtime_unsupported", "server_capacity_only", "server_natural_completion_race",
                          "server_remote_target"}
    assert summary.endswith(", then rerun.") == rerun


@pytest.mark.parametrize("cause", sorted(REMEDIES))
def test_only_buffering_evidence_gets_buffering_advice(cause):
    assert ("buffering" in _concluded(cause)) == cause.endswith("reply_finished_unstreamed")


@pytest.mark.parametrize("runtime,step", [
    ("vllm", "GIRAFFE_TRACE_MODEL equals the served model"),
    ("sglang", "`giraffe sglang-traces --output FILE` writes for this server now, that SGLang exports OTLP traces"),
    ("ollama", "check server_log is the log this Ollama server writes now"),
])
def test_unmatched_trace_step_is_engine_specific(runtime, step):
    summary = _concluded("server_no_matching_trace", runtime)
    assert "To conclude, check" in summary and step in summary
    # vLLM's scheduler hook is the only reader of GIRAFFE_TRACE_MODEL.
    assert ("GIRAFFE_TRACE_MODEL" in summary) == (runtime == "vllm")


@pytest.mark.parametrize("runtime", sorted(TRACE_SETUP))
def test_missing_trace_step_names_the_engine_setup(runtime):
    assert "To conclude, " + TRACE_SETUP[runtime] in _concluded("server_no_trace_configured", runtime)


def test_every_server_stop_reason_has_a_step():
    from giraffe.backend_cancellation import PROBE_PRECEDENCE, SUMMARIES
    reasons = set(PROBE_PRECEDENCE) | set(SUMMARIES) | {
        "runtime_unsupported", "no_trace_configured", "trace_prerequisite", "no_matching_trace"}
    assert {"server_" + reason for reason in reasons} <= set(_CAUSE_STEPS["cancellation"])
    assert not {"backend_unverified", "backend_failed"} & set(_CAUSE_STEPS["cancellation"])
    assert mechanism_remedy("cancellation", "server_failed", []).startswith("check that the server aborts")


class _NoRequests:
    observations = {"local": {}}

    def __init__(self, settings):
        self.config = settings

    def emit(self, *args, **kwargs):
        pass

    async def request(self, *args, **kwargs):
        raise AssertionError("server-stop early exit sent a request")


@pytest.mark.parametrize("target,options,stream,reason", [
    ({}, {"trace_file": "traces.jsonl"}, True, "runtime_undeclared"),
    ({"metrics_profile": "tgi"}, {"trace_file": "traces.jsonl"}, True, "runtime_unsupported"),
    ({"metrics_profile": "vllm-v1", "url": "http://10.0.0.5:8000/v1"}, {"trace_file": "traces.jsonl"}, True,
     "remote_target"),
    ({"url": "https://api.example.com/v1"}, {}, True, "remote_target"),
    ({"metrics_profile": "tgi", "url": "https://api.example.com/v1"}, {}, True, "runtime_unsupported"),
    ({"metrics_profile": "vllm-v1"}, {}, True, "no_trace_configured"),
    ({"metrics_profile": "ollama"}, {"trace_file": "traces.jsonl"}, True, "no_trace_configured"),
    ({"metrics_profile": "vllm-v1"}, {"trace_file": "/missing/traces.jsonl"}, True, "trace_unavailable"),
    ({"metrics_profile": "vllm-v1"}, {"trace_file": "traces.jsonl"}, False, "no_stream"),
])
async def test_server_stop_early_exits_send_no_requests(target, options, stream, reason):
    settings = RunConfig(targets=[{"name": "local", "url": "http://127.0.0.1:8000/v1", "model": "tiny"} | target],
                         checks=["cancellation"], stream=stream, test_options={"cancellation": options})
    run = _NoRequests(settings)
    run.observations = {"local": {}}
    from giraffe.backend_cancellation import backend_summary
    await exercise(run, settings.targets[0], None, {})
    evidence = run.observations["local"]["backend_cancellation"]
    assert (backend_summary(evidence)["status"], evidence["reason"], evidence["attempted"]) == ("inconclusive", reason, 0)


async def test_unmet_ollama_prerequisite_is_named_and_sends_no_requests(tmp_path):
    path = tmp_path / "server.log"
    path.write_text("Listening on 127.0.0.1:11435\n")
    settings = RunConfig(targets=[{"name": "local", "url": "http://127.0.0.1:11435/v1", "model": "tiny",
                                   "metrics_profile": "ollama"}],
                         checks=["cancellation"], test_options={"cancellation": {"server_log": str(path)}})
    run = _NoRequests(settings)
    run.observations = {"local": {}}
    await exercise(run, settings.targets[0], None, {})
    evidence = run.observations["local"]["backend_cancellation"]
    assert (evidence["reason"], evidence["attempted"]) == ("trace_prerequisite", 0)
    from giraffe.backend_cancellation import backend_summary
    assert evidence["prerequisite"] and evidence["prerequisite"].rstrip(".") in backend_summary(evidence)["summary"]


# PR 332 review round 2: a valid native log cannot stand in for the config's isolation declarations;
# the shared blocker stops the run (and its plan) before any request or log read.
async def test_undeclared_ollama_isolation_is_a_config_prerequisite(tmp_path):
    from giraffe import planning
    from giraffe.ollama_cancellation import ISOLATION_PREREQUISITE
    path = tmp_path / "server.log"
    path.write_text('Listening on 127.0.0.1:11435\nmsg=load request="{Operation:commit Parallel:1 KvSize:1024}"\n')
    settings = RunConfig(targets=[{"name": "local", "url": "http://127.0.0.1:11435/v1", "model": "tiny",
                                   "metrics_profile": "ollama"}], checks=["cancellation"], max_requests=100,
                         test_options={"cancellation": {"server_log": str(path)}})
    run = _NoRequests(settings)
    run.observations = {"local": {}}
    await exercise(run, settings.targets[0], None, {})
    evidence = run.observations["local"]["backend_cancellation"]
    assert (evidence["reason"], evidence["prerequisite"], evidence["attempted"]) == (
        "trace_prerequisite", ISOLATION_PREREQUISITE, 0)
    plan = planning.request_plan(settings)
    assert "backend_cancellation" not in {row["id"] for row in plan["rows"]}
    assert "cancellation_wait" not in {item["id"] for item in plan["time_components"] + plan["unknown_time_components"]}


@pytest.mark.parametrize("make", [
    lambda: CheckOptions(backend_verification="off"),
    lambda: RunConfig(targets=[{"name": "t", "url": "http://localhost", "model": "m"}],
                      test_options={"cancellation": {"backend_verification": "required"}}),
])
def test_backend_verification_setting_is_gone(make):
    with pytest.raises(ValidationError, match="backend_verification"):
        make()


def test_reasoning_model_without_a_trace_gets_the_trace_step_not_budget_advice(monkeypatch):
    # The output-cap fixture ends as a reasoning-budget record; the cap held, so only server stop is open.
    from giraffe.client import REASONING_BUDGET_ERROR

    def reasoning_cap(spec, record):
        if spec.fixture_id.startswith("limits.output_cap"):
            record.status, record.valid, record.finish_reason = "completed", False, "length"
            record.output, record.reasoning, record.error = "", "thinking...", REASONING_BUDGET_ERROR
            record.error_code = rc.REASONING_BUDGET_EXHAUSTED
            record.completion_tokens = record.requested_max_tokens
    target = Target(name="service", model="local", url="http://localhost:1234", metrics_profile="vllm-v1")
    _, result = run_cancellation(monkeypatch, settings=config(targets=[target], checks=["cancellation"]),
                                 change=reasoning_cap)
    assert result.metrics["reasoning_budget_exhausted"]
    assert result.metrics["cancellation_results"]["output_limits"]["status"] == "pass"
    assert result.metrics["mechanism_cause"] == "server_no_trace_configured"
    assert "To conclude, start vLLM with --scheduler-cls giraffe.vllm_cancellation_hooks.CancellationScheduler" in result.summary
    assert "tokens" not in result.summary.split("To conclude, ", 1)[1]
    assert_reasons(result, "backend_unverified", backend_cause="trace_not_configured",
                   sentence="server-side stop inconclusive (no vLLM trace_file is configured")


@pytest.mark.parametrize("fault,status,cause", [
    (None, "inconclusive", "no_stream"),
    ("cap", "fail", "output_cap"),
    ("followup", "fail", "followup_failed"),
])
def test_streaming_off_still_fails_a_failing_section(monkeypatch, fault, status, cause):
    def change(spec, record):
        if fault == "cap" and spec.fixture_id.startswith("limits.output_cap"):
            record.completion_tokens = record.output_tokens = (record.requested_max_tokens or 8) + 5
        if fault == "followup" and spec.scenario == "cancellation_probe":
            record.status, record.valid = "failed", False
    _, result = run_cancellation(monkeypatch, settings=config(checks=["cancellation"], stream=False), change=change)
    statuses = {key: result.metrics["cancellation_results"][key]["status"] for key in SECTIONS}
    assert (result.status, result.metrics["mechanism_cause"]) == (status, cause), statuses
    assert statuses["client_cancelled"] == "inconclusive"
    assert result.metrics["cancellation_results"]["server_stopped"]["reason"] == "no_stream"
    # Same invariant as streaming runs (answers are exempt without streaming: F5).
    others = {key: value for key, value in statuses.items() if key != "answer"}
    assert ("fail" in others.values()) == (status == "fail")


def test_cut_short_run_keeps_every_part_in_front_of_the_unfinished_sentence(monkeypatch):
    # A stop with no budget or deadline rewrite leaves cancellation unfinished: everything that ran
    # passed and server stop alone is open, so the check is unfinished with every part still named.
    import giraffe.backend_cancellation
    real = giraffe.backend_cancellation.exercise

    async def cut_short(run, target, client, fixtures):
        await real(run, target, client, fixtures)
        run.mark_unfinished(target.name, ["cancellation"])
    monkeypatch.setattr(giraffe.backend_cancellation, "exercise", cut_short)
    _, result = run_cancellation(monkeypatch)
    assert result.metrics["mechanism_cause"] == "server_runtime_undeclared"
    assert (result.status, result.metrics["reason_code"]) == ("inconclusive", "unfinished")
    assert result.summary.startswith("Client cancelled: pass; follow-up: pass; output limits: pass; "
                                     "server stopped: inconclusive; answer check: pass. "
                                     "This check was unfinished when a run budget or stop condition was reached.")
    assert_reasons(result, "unfinished", sentence="This check was unfinished when a run budget or stop condition was reached.")
    assert result.reasons[1:] == [rc.reason("backend_unverified", backend_cause="runtime_unconfirmed")]


def _record(**changes):
    from giraffe.models import RequestRecord
    values = {"id": "r", "target": "t", "fixture_id": "f", "scenario": "client_cancel", "check_ids": ["cancellation"],
              "started_at": "now", "status": "cancelled", "valid": False, "finish_reason": None,
              "client_cancelled_at_ns": 1, "client_cancelled_ms": 10, "first_output_ms": 2, "answer_chunks": 5}
    return RequestRecord(**(values | changes))


@pytest.mark.parametrize("chunks,status", [(4, "inconclusive"), (5, "pass"), (6, "pass")])
def test_client_cut_needs_the_five_chunk_trigger(chunks, status):
    from giraffe.cancellation_results import client_cancelled
    section = client_cancelled([_record(answer_chunks=chunks)], 5, True)
    assert (section["status"], section["cancelled"]) == (status, int(status == "pass"))
    if status != "pass":
        assert section["reason"] == "not_exercised"


def test_no_follow_up_means_cancellation_was_not_exercised():
    from giraffe.cancellation_results import NOT_EXERCISED, cancellation_verdict
    sections = {key: {"status": "pass", "reason": "ok", "summary": "ok"} for key in SECTIONS}
    sections["followup"] = {"status": "inconclusive", "reason": "not_run", "summary": "No follow-up request ran."}
    assert cancellation_verdict(sections, {}, True) == (
        "inconclusive", NOT_EXERCISED, "not_exercised",
        [rc.reason("client_disconnect_not_exercised", unexercised=["followup"])],
    )


@pytest.mark.parametrize("spent", [True, False])
def test_reasoning_budget_answers_cannot_fail_the_answer_part(monkeypatch, spent):
    def change(spec, record):
        if spec.scenario != "cancellation_probe" or spec.fixture_id != "short.code.v2":
            return
        if spent:
            record.valid = False
            record.output = ""
            record.reasoning = "still thinking"
            record.finish_reason = "length"
            record.error_code = "reasoning_budget_exhausted"
        else:
            _wrong_after_correct_baseline(spec, record)

    report, result = run_cancellation(monkeypatch, change=change, evidence=stopped_evidence())
    probe, = (r for r in report.requests if r.scenario == "cancellation_probe" and r.fixture_id == "short.code.v2")
    baseline, = (r for r in report.requests if r.scenario == "cancellation_baseline" and r.fixture_id == "short.code.v2")
    assert baseline.score is True
    sections = result.metrics["cancellation_results"]
    answer = sections["answer"]
    assert probe.id in answer["evidence_ids"]
    assert sections["server_stopped"]["status"] == "pass"
    if spent:
        assert probe.score is None
        assert result.metrics["reasoning_budget_request_ids"] == [probe.id]
        assert result.status == answer["status"] == "inconclusive"
        assert sections["followup"]["reason"] == "reasoning_budget"
        assert (answer["copy_correct"], answer["copy_scored"], answer["copy_cause"]) == (1, 1, None)
        assert_reasons(result, "reasoning_budget_exhausted", fixture="followup",
                       sentence="Reasoning exhausted the follow-up output budget before an answer")
    else:
        assert probe.score is False
        assert result.status == answer["status"] == "fail"
        assert sections["followup"]["status"] == "pass"
        assert (answer["copy_correct"], answer["copy_scored"], answer["copy_cause"]) == (1, 2, "condition")
        assert_reasons(result, "correctness_below_limit", answer_kind="condition", phase="after_cancellation",
                       sentence="short.code.v2 wrong in 1 of 1, but right before it (1 of 1)")


# Issue #222 review (PR 332): no section passes without positive evidence.
def test_follow_up_is_unverified_when_a_server_stop_probe_follow_up_never_ran(monkeypatch):
    evidence = stopped_evidence()
    evidence["probes"][0].update(followup_id=None, followup_valid=False,
                                 status="inconclusive", reason="Follow-up did not fit within the run budget.")
    _, result = run_cancellation(monkeypatch, evidence=evidence)
    followup = result.metrics["cancellation_results"]["followup"]
    assert (followup["status"], followup["reason"], followup["not_run"]) == ("inconclusive", "followup_not_run", 1)
    assert result.metrics["cancellation_results"]["server_stopped"]["status"] == "pass"
    assert (result.status, result.metrics["mechanism_cause"]) == ("inconclusive", "followup_not_run")
    assert "follow-up: inconclusive" in result.summary
    assert_reasons(result, "followup_not_run", sentence="A server-stop probe's follow-up did not complete")


def test_output_cap_never_passes_without_a_cap_request():
    from giraffe.cancellation_results import output_limits
    section = output_limits(caps=[], bad_caps=[], unverified_caps=[], failed_limits=[], stop_status="pass",
                            stop_spent=False)
    assert (section["output_cap"], section["status"], section["reason"]) == ("inconclusive", "inconclusive", "cap_not_run")
    held = output_limits(caps=["cap"], bad_caps=[], unverified_caps=[], failed_limits=[], stop_status="pass",
                         stop_spent=False)
    assert (held["output_cap"], held["status"]) == ("pass", "pass")


def test_one_request_budget_leaves_output_limits_unverified(monkeypatch):
    _, result = run_cancellation(monkeypatch, settings=config(checks=["cancellation"], max_requests=1))
    limits = result.metrics["cancellation_results"]["output_limits"]
    assert limits["output_cap"] == "inconclusive" and limits["status"] != "pass"


# Issue #222 review: buffering advice only with evidence of coalescing.
@pytest.mark.parametrize("finish,tokens,chunks,final,reason", [
    ("length", 3, 3, 3, "reply_finished_at_cap"),
    ("stop", 100, 100, 100, "reply_finished_unstreamed"),  # A buffering proxy delivered every chunk in one read.
    ("stop", None, 5, 5, "reply_finished_unstreamed"),     # The finishing read carried the trigger count at once.
    ("stop", 4, 4, 1, "reply_finished_early"),           # A short reply streamed in four chunks.
    ("stop", 8, 4, 1, "reply_finished_early"),           # Four multi-token events are normal streaming, not buffering.
    ("stop", 40, 1, 1, "reply_finished_early"),          # Usage alone is no stream evidence.
    ("stop", None, 4, 4, "reply_finished_early"),        # Below the trigger: no evidence of buffering.
])
def test_reply_finished_before_the_trigger_names_buffering_only_with_coalescing(finish, tokens, chunks, final, reason):
    from giraffe.backend_cancellation import REPLY_FINISHED, _probe_stop
    from giraffe.cancellation_results import client_cancelled
    finished = _record(status="completed", finish_reason=finish, completion_tokens=tokens, answer_chunks=chunks,
                       final_read_generation_chunks=final, client_cancelled_at_ns=None)
    section = client_cancelled([finished], 5, True)
    assert (section["status"], section["reason"], section["summary"]) == ("inconclusive", reason, REPLY_FINISHED)
    assert _probe_stop(finished, 5)["reason"] == reason
    assert ("buffering" in mechanism_remedy("cancellation", reason, [])) == (reason == "reply_finished_unstreamed")


# Issue #222 review: a response without a request ID cannot be matched, and nothing is waited for.
def test_missing_request_id_is_its_own_reason():
    from giraffe.backend_cancellation import _probe_stop, server_stop_result
    stop = _probe_stop(_record(scenario="backend_cancel", server_request_id=None), 5)
    assert stop["reason"] == "request_id_missing"
    result = server_stop_result({"runtime": "sglang", "planned": 1, "attempted": 1, "trace_wait_seconds": 10,
                                 "probes": [{"server_stop": stop}]})
    assert result["reason"] == "request_id_missing" and "arrived within" not in result["summary"]
    assert "GIRAFFE_TRACE_MODEL" not in mechanism_remedy("cancellation", "server_request_id_missing", [], result)


# Issue #222 review: the plan uses the run's own server-stop eligibility, per target.
@pytest.mark.parametrize("url,engine,evidence,probed", [
    ("http://localhost:8000/v1", "vllm-v1", {"trace_file": "t.jsonl"}, True),
    ("http://gpu-box:8000/v1", "vllm-v1", {"trace_file": "t.jsonl"}, False),    # Remote: runtime sends nothing.
    ("http://localhost:8000/v1", "unknown", {"trace_file": "t.jsonl"}, False),   # Engine undeclared.
    ("http://localhost:8000/v1", "tgi", {"trace_file": "t.jsonl"}, False),       # Unsupported engine.
    ("http://localhost:8000/v1", "ollama", {"trace_file": "t.jsonl"}, False),    # Ollama reads server_log.
    ("http://localhost:11434/v1", "ollama", {"server_log": "o.log"}, True),
    # Ollama without its exclusive single-slot declarations: the run raises a prerequisite before any probe.
    ("http://localhost:11434/v1", "ollama-undeclared", {"server_log": "o.log"}, False),
    ("http://localhost:8000/v1", "vllm-v1", {}, False),
])
def test_plan_sends_server_stop_probes_only_where_the_run_would(url, engine, evidence, probed):
    from giraffe import planning
    from giraffe.backend_cancellation import server_stop_blocker
    isolated = {"deployment": {"serving": {"parallelism": 1, "exclusive": True}}} if engine == "ollama" else {}
    engine = engine.removesuffix("-undeclared")
    settings = RunConfig(targets=[Target(name="local", model="m", url=url, metrics_profile=engine, **isolated)],
                         checks=["cancellation"], max_requests=100,
                         test_options={"cancellation": {"samples": 2} | evidence})
    assert (server_stop_blocker(settings, settings.targets[0])[0] is None) == probed
    plan = planning.request_plan(settings)
    components = {item["id"] for item in plan["time_components"] + plan["unknown_time_components"]}
    assert ("backend_cancellation" in {row["id"] for row in plan["rows"]}) == probed
    assert ("backend_cancellation" in components) == probed
    assert ("cancellation_wait" in components) == probed
    if not probed:
        assert plan["count_kind"] == "exact" and not plan["warnings"]


def test_plan_probes_only_the_eligible_target():
    from giraffe import planning
    settings = RunConfig(targets=[Target(name="here", model="m", url="http://localhost:8000/v1", metrics_profile="vllm-v1"),
                                  Target(name="there", model="m", url="http://gpu-box:8000/v1", metrics_profile="vllm-v1")],
                         checks=["cancellation"], max_requests=100,
                         test_options={"cancellation": {"samples": 2, "trace_file": "t.jsonl"}})
    plan = planning.request_plan(settings)
    probed = {(item["id"], item.get("target")) for item in plan["time_components"] + plan["unknown_time_components"]
              if item["id"] in {"backend_cancellation", "cancellation_wait"}}
    assert probed == {("backend_cancellation", "here"), ("cancellation_wait", "here")}
    # The eligible target needs four more requests. Neither target has adaptive traffic.
    tight = planning.request_plan(settings.model_copy(update={"max_requests": 22}))
    warning, = tight["request_warnings"]
    assert warning["msg"].startswith("here: incomplete coverage")
    assert warning["actions"][0]["value"] == 23
    assert not any("there:" in warning for warning in tight["warnings"]), tight["warnings"]


# PR 332 review rounds 2-3: an eligible target's server-stop count is the recipe's bound ("up to"),
# an ineligible one an exact zero, in every consumer.
@pytest.mark.realtime(reason="Renders the plan summary in a Node subprocess")
def test_mixed_targets_bound_the_eligible_server_stop_count():
    import json

    from giraffe import planning
    from tests.test_ux_catalogue import browser_logic
    settings = RunConfig(targets=[Target(name="here", model="m", url="http://localhost:8000/v1", metrics_profile="vllm-v1"),
                                  Target(name="there", model="m", url="http://gpu-box:8000/v1", metrics_profile="vllm-v1")],
                         checks=["cancellation"], max_requests=100,
                         test_options={"cancellation": {"samples": 2, "trace_file": "t.jsonl"}})
    bound = 4  # Two vLLM probe/follow-up pairs.
    plan = planning.request_plan(settings)
    backend, = [row for row in plan["rows"] if row["id"] == "backend_cancellation"]
    assert backend["target_request_counts"] == {"here": bound, "there": 0}
    assert backend["target_kinds"] == {"here": "bounded", "there": "exact"}
    exact = planning.count_plan(settings)["known_per_target"]
    assert plan["planned_target_counts"] == {"here": exact + bound, "there": exact}
    assert planning.count_plan(settings)["planned_total"] == 2 * exact + bound
    expected = {"group": f"here: up to {exact + bound} requests · there: {exact} requests",
                "row": f"here: up to {bound} requests · there: 0 requests"}
    browser_logic('const plan=' + json.dumps(plan) + ',expected=' + json.dumps(expected) + r''';
const group=selectedCheckPlan(config,plan).find(group=>group.id==='cancellation');
assert.equal(checkPlanCount(group,config,plan),expected.group);
assert.equal(planRowCount(group.rows.find(row=>row.id==='backend_cancellation')),expected.row);
''', settings)


# PR 332 review round 2: the documented exception to "any failing part fails the verdict".
def test_without_streaming_a_wrong_answer_leaves_the_verdict_inconclusive_as_documented(monkeypatch):
    from pathlib import Path
    _, result = run_cancellation(monkeypatch, settings=config(checks=["cancellation"], stream=False),
                                 change=_wrong_after_correct_baseline)
    assert result.metrics["cancellation_results"]["answer"]["status"] == "fail"
    assert (result.status, result.metrics["mechanism_cause"]) == ("inconclusive", "no_stream")
    docs = " ".join((Path(__file__).parents[1] / "docs" / "workloads.md").read_text().split())
    assert ("without streaming (`stream: false` or `--no-stream`) nothing can be cancelled, so a failed "
            "answer part leaves the overall verdict inconclusive") in docs


# PR 332 round 3, class A: one owner (``server_stop_blocker``) decides where server stop is active, so a
# setting no target reads changes nothing a user or a later run can see.
_REMOTE_VLLM = Target(name="remote", model="m", url="http://gpu-box:8000/v1", metrics_profile="vllm-v1")
_LOCAL_SGLANG = Target(name="local", model="m", url="http://localhost:30000/v1", metrics_profile="sglang")
_LOCAL_VLLM = Target(name="local", model="m", url="http://localhost:8000/v1", metrics_profile="vllm-v1")
_ISOLATED = {"deployment": {"serving": {"parallelism": 1, "exclusive": True}}}
_LOCAL_OLLAMA = Target(name="local", model="m", url="http://localhost:11434/v1", metrics_profile="ollama", **_ISOLATED)


@pytest.mark.parametrize(
    "reference, expected, followup, server_stop",
    [
        ("exhausted", "inconclusive", "reasoning_budget", ("inconclusive", "incomplete")),
        ("exhausted_with_override", "inconclusive", "reasoning_budget", ("inconclusive", "incomplete")),
        ("failed", "fail", "followup_failed", ("inconclusive", "incomplete")),
        ("capped", "fail", "completed", ("fail", "kept_running")),
        ("exhausted_after_failed_stop", "fail", "reasoning_budget", ("fail", "kept_running")),
        ("exhausted_with_cap_violation", "fail", "reasoning_budget", ("inconclusive", "incomplete")),
    ],
)
def test_ollama_reference_and_server_stop_survive_saved_run(
    monkeypatch, tmp_path, reference, expected, followup, server_stop,
):
    import re
    from datetime import datetime, timezone

    from giraffe.cli_parser import load_report
    from giraffe.reporting import write_report

    path = tmp_path / "server.log"
    path.write_text('Listening on 127.0.0.1:11434\nmsg=load request="{Operation:commit Parallel:1 KvSize:1024}"\n')
    override = reference == "exhausted_with_override"
    reference_cap = 72 if override else 128
    options = {"samples": 2, "server_log": str(path)}
    if override:
        options["max_output_tokens"] = reference_cap
    checks = ["cancellation"] if reference == "failed" else ["serving", "cancellation"]
    settings = config(targets=[_LOCAL_OLLAMA], checks=checks, max_output_tokens=128,
                      test_options={"cancellation": options})
    backend_sends = []
    original = FakeClient.execute
    reference_tokens = None

    def admission(when, *, cache):
        stamp = datetime.fromtimestamp(when / 1e9, timezone.utc).isoformat()
        with path.open("a") as sink:
            sink.write(f'time={stamp} msg="loading cache slot" id=0 cache={cache} prompt=100\n')

    async def execute(self, spec, **kwargs):
        nonlocal reference_tokens
        started = clock.time_ns()
        if spec.scenario.startswith("backend_cancel"):
            backend_sends.append(spec.scenario)
        record = await original(self, spec, **kwargs)
        if spec.scenario == "backend_cancel_control":
            if followup == "reasoning_budget" and (reference != "exhausted_after_failed_stop"
                                                   or reference_tokens is not None):
                return record.model_copy(update={
                    "valid": False, "output": "", "finish_reason": "length",
                    "output_chars": 0, "first_read_answer_chars": 0, "answer_reads": 0, "answer_chunks": 0,
                    "first_output_ms": None, "last_output_ms": None,
                    "first_read_output_tokens": None, "last_read_output_tokens": None,
                    "output_tokens": 0, "reasoning_tokens": spec.max_tokens, "completion_tokens": spec.max_tokens,
                    "error_code": rc.REASONING_BUDGET_EXHAUSTED,
                })
            elif reference == "failed":
                record.status, record.valid, record.http_status = "failed", False, 500
            else:
                reference_tokens = record.requested_max_tokens
                record.completion_tokens = reference_tokens
                record.output, record.finish_reason, record.observed_model = "1 2 3", "length", "m"
        elif spec.scenario == "backend_cancel":
            record.client_cancelled_at_ns = clock.time_ns()
            record.server_request_id, record.observed_model = "native-probe", "m"
            admission(started, cache=0)
        elif spec.scenario == "backend_cancel_followup":
            admission(clock.time_ns(), cache=100 + reference_tokens)
        elif reference == "exhausted_with_cap_violation" and spec.fixture_id.startswith("limits.output_cap"):
            record.completion_tokens = spec.max_tokens + 1
        return record

    monkeypatch.setattr(FakeClient, "execute", execute)
    report = run_virtual(monkeypatch, runner.run_suite(settings))
    result = check(report, "cancellation", "local")
    assert result.status == report.overall == expected
    if "serving" in checks:
        assert check(report, "serving", "local").status == "pass"
    sections = result.metrics["cancellation_results"]
    assert sections["followup"]["reason"] == followup
    stopped = sections["server_stopped"]
    assert (stopped["status"], stopped["reason"]) == server_stop
    backend_requests = [r for r in report.requests if r.scenario.startswith("backend_cancel")]
    assert [r.scenario for r in backend_requests] == backend_sends
    backend = result.metrics["backend_cancellation"]
    assert len(backend["probes"]) == backend_sends.count("backend_cancel_control")
    trial = ["backend_cancel_control", "backend_cancel", "backend_cancel_followup"]
    if server_stop == ("fail", "kept_running"):
        assert_reasons(result, "server_stop_failed", sentence="the server kept generating a cancelled request")
    if reference == "capped":
        assert backend_sends == trial * 2
    else:
        prior = trial if reference == "exhausted_after_failed_stop" else []
        assert backend_sends == prior + ["backend_cancel_control"]
        record = backend_requests[-1]
        assert record.sent and record.id in result.evidence_ids
        assert record.requested_max_tokens == reference_cap
        probe = backend["probes"][-1]
        outcome = "budget" if followup == "reasoning_budget" else "failure"
        assert (probe["control_id"], probe["stage"], probe[outcome]) == (record.id, "reference", "reference")
        if prior:
            assert backend["probes"][0]["server_stop"]["reason"] == "kept_running"
        diagnosis = ("uncancelled Ollama reference exhausted its output budget" if outcome == "budget"
                     else "uncancelled Ollama reference failed")
        assert diagnosis in backend["followup_summary"] and "before the server-stop probe could run" in backend["followup_summary"]
        assert sections["followup"]["backend_stage"] == "reference"
        assert diagnosis in sections["followup"]["summary"]
        if expected == "inconclusive":
            assert_reasons(result, "reasoning_budget_exhausted", fixture="reference",
                           sentence="uncancelled Ollama reference exhausted its output budget")
            assert result.metrics["mechanism_cause"] == "reasoning_budget"
            setting = ("test_options.cancellation.max_output_tokens" if override
                       else "max_output_tokens (--max-output-tokens, or in the web UI: Launch step > "
                            "Edit advanced configuration > Advanced editor)")
            assert f"To conclude, raise {setting} above {reference_cap} " in result.summary
            assert "follow-up output budget" not in result.summary
            assert "inspect runtime evidence" not in result.summary
            assert not re.search(r"\b0 tokens\b", result.summary)
        elif reference == "failed":
            assert_reasons(result, "followup_failed", sentence="uncancelled Ollama reference failed")
            assert "inspect the failed uncancelled Ollama reference request" in result.summary
        elif reference == "exhausted_with_cap_violation":
            assert_reasons(result, "output_cap_exceeded", sentence="the server exceeded the requested output cap")

    saved = load_report(write_report(report, tmp_path / "run"))
    restored = check(saved, "cancellation", "local")
    assert restored.status == saved.overall == expected
    assert restored.summary == result.summary
    assert restored.reasons == result.reasons
    assert restored.evidence_ids == result.evidence_ids
    assert restored.metrics["cancellation_results"] == result.model_dump(mode="json")["metrics"]["cancellation_results"]
    assert restored.metrics["backend_cancellation"] == result.metrics["backend_cancellation"]
    assert restored.metrics["mechanism_cause"] == result.metrics["mechanism_cause"]
    if followup == "reasoning_budget":
        saved_reference = next(r for r in saved.requests if r.id == record.id)
        assert saved_reference.outcome == "budget_exhausted"
        assert saved_reference.requested_max_tokens == reference_cap


_OLLAMA_UNDECLARED = Target(name="local", model="m", url="http://localhost:11434/v1", metrics_profile="ollama")
_OLLAMA_NO_RUNTIME = Target(name="local", model="m", url="http://localhost:11434/v1", **_ISOLATED)
# (targets, settings X has, stream, unused settings with two values each).
_UNUSED_CORPUS = {
    "remote_vllm": ([_REMOTE_VLLM], {}, True, {"trace_file": ("a.jsonl", "b.jsonl"), "server_log": ("a.log", "b.log"),
                                                "trace_wait_seconds": (3, 7)}),
    "sglang_server_log": ([_LOCAL_SGLANG], {}, True, {"server_log": ("a.log", "b.log"), "trace_wait_seconds": (3, 7)}),
    "vllm_server_log": ([_LOCAL_VLLM], {}, True, {"server_log": ("a.log", "b.log"), "trace_wait_seconds": (3, 7)}),
    "ollama_undeclared": ([_OLLAMA_UNDECLARED], {}, True, {"server_log": ("a.log", "b.log"), "trace_wait_seconds": (3, 7)}),
    "ollama_no_runtime": ([_OLLAMA_NO_RUNTIME], {}, True, {"server_log": ("a.log", "b.log"), "trace_file": ("a.jsonl", "b.jsonl")}),
    "ollama_trace_file": ([_LOCAL_OLLAMA], {}, True, {"trace_file": ("a.jsonl", "b.jsonl"), "trace_wait_seconds": (3, 7)}),
    "no_stream": ([_LOCAL_SGLANG], {}, False, {"trace_file": ("a.jsonl", "b.jsonl"), "trace_wait_seconds": (3, 7)}),
    "mixed": ([_LOCAL_SGLANG, _REMOTE_VLLM], {"trace_file": "t.jsonl"}, True, {"server_log": ("a.log", "b.log")}),
}


def _settings(targets, options, stream, recovery):
    return RunConfig(targets=targets, checks=["cancellation"] + (["recovery"] if recovery else []), max_requests=60,
                     stream=stream, test_options={"cancellation": {"samples": 2} | options})


def _visible(settings):
    """Everything a user or a later run sees that server-stop activity could change."""
    from giraffe import planning
    from tests.test_reporting import make_report
    plan = planning.request_plan(settings)
    plan.pop("request_settings")  # Echoes the configured values themselves.
    fixtures = runner.builtin_fixtures(runner._check_config(settings, "cancellation"))
    report = make_report()
    report.manifest["config"] = settings.model_dump(mode="json")
    report.manifest["effective_checks"] = {name: settings.effective_check(name) for name in settings.checks}
    return {"count_plan": planning.count_plan(settings), "request_plan": plan,
            "fixtures": {group: [spec.fixture_id for spec in specs] for group, specs in fixtures.items()}}, report


def _comparable(first, second):
    from giraffe.reporting import compare_baseline
    return all("Recorded effective_checks differs." not in target["reasons"]
               for target in compare_baseline(first, second).baseline["targets"])


@pytest.mark.parametrize("recovery", [False, True])
@pytest.mark.parametrize("case", sorted(_UNUSED_CORPUS))
def test_unused_evidence_settings_are_invisible(case, recovery):
    targets, options, stream, unused = _UNUSED_CORPUS[case]
    base, base_report = _visible(_settings(targets, options, stream, recovery))
    for name, values in unused.items():
        for value in values:
            visible, report = _visible(_settings(targets, options | {name: value}, stream, recovery))
            assert visible == base, (name, value)
            assert _comparable(report, base_report), (name, value)
    if case == "mixed":
        # The remote target is never probed: every per-target count and kind equals its remote-only plan.
        from giraffe import planning
        mixed = planning.request_plan(_settings(targets, options, stream, recovery))
        alone = planning.request_plan(_settings([_REMOTE_VLLM], options, stream, recovery))
        alone_rows = {row["id"]: row for row in alone["rows"]}
        for row in mixed["rows"]:
            count, kind = planning._target_count(row, "remote"), planning._target_kind(row, "remote")
            if row["id"] == "backend_cancellation":
                assert (count, kind) == (0, "exact")
            else:
                other = alone_rows[row["id"]]
                assert (count, kind) == (planning._target_count(other, "remote"), planning._target_kind(other, "remote")), row
        assert not any(warning.startswith("remote:") for warning in mixed["warnings"]), mixed["warnings"]


@pytest.mark.parametrize("recovery", [False, True])
@pytest.mark.parametrize("targets,used", [
    ([_LOCAL_SGLANG], {"trace_file": "t.jsonl"}), ([_LOCAL_OLLAMA], {"server_log": "o.log"}),
])
def test_a_used_evidence_setting_is_visible(targets, used, recovery):
    base, base_report = _visible(_settings(targets, {}, True, recovery))
    probed, report = _visible(_settings(targets, used, True, recovery))
    assert probed["count_plan"]["rows"] != base["count_plan"]["rows"]
    assert "backend_cancellation" in probed["fixtures"] and "backend_cancellation" not in base["fixtures"]
    waited, waited_report = _visible(_settings(targets, used | {"trace_wait_seconds": 3}, True, recovery))
    assert waited["request_plan"]["time_components"] != probed["request_plan"]["time_components"]
    assert not _comparable(waited_report, report)


@pytest.mark.realtime(reason="Renders the plan summary in a Node subprocess")
@pytest.mark.parametrize("case", sorted(_UNUSED_CORPUS))
def test_unused_evidence_settings_leave_the_browser_plan_text_unchanged(case):
    import json

    from giraffe import planning
    from tests.test_ux_catalogue import browser_logic
    targets, options, stream, unused = _UNUSED_CORPUS[case]
    variants = [_settings(targets, options, stream, recovery) for recovery in (False, True)]
    plans = [[planning.request_plan(settings)] + [
        planning.request_plan(_settings(targets, options | {name: value}, stream, "recovery" in settings.checks))
        for name, values in unused.items() for value in values] for settings in variants]
    configs = [settings.model_dump(mode="json") for settings in variants]
    rendered = browser_logic('const sets=' + json.dumps(plans) + ',configs=' + json.dumps(configs) + r''';
const text=(plan,config)=>selectedCheckPlan(config,plan).map(group=>checkPlanCount(group,config,plan)+' | '+group.rows.map(planRowCount).join(' / ')).join('\n');
sets.forEach((plans,index)=>{const base=text(plans[0],configs[index]);plans.forEach(plan=>assert.equal(text(plan,configs[index]),base));});
console.log(JSON.stringify(text(sets[1][0],configs[1])));
''', variants[1])
    if case == "mixed":  # The remote target is not probed, so its warm-up count is exact.
        assert "local: up to 1 request · remote: 1 request" in rendered, rendered


# PR 332 round 3, class B: a run that ends a server-stop request (signal × stage × how it ends) never becomes
# a Fail or a Pass; genuine failures still Fail. ``exercise`` runs against a scripted run and trace.
_SIGNALS = {  # How each run-end signal shows in run state; the text is what ``run.stop_reason`` returns.
    "user_stop": "Stopped by user.", "run_deadline": "maximum duration reached",
    "endpoint_abort": "Endpoint local unresponsive", "memory_limit": "memory limit reached",
}


def _scripted(kind, scenario, **changes):
    from giraffe.models import RequestRecord
    values = {"id": scenario, "target": "local", "fixture_id": scenario, "scenario": scenario,
              "check_ids": ["cancellation"], "started_at": "now", "observed_model": "m"}
    if kind == "ok":
        values |= ({"status": "cancelled", "intentional": True, "client_cancelled_at_ns": 10, "server_request_id": "rid",
                    "output": "1 2", "generation_chunks": 5} if scenario == "backend_cancel" else
                   {"status": "completed", "valid": True, "output": "1 2 3", "finish_reason": "length",
                    "completion_tokens": 3, "requested_max_tokens": 3})
    elif kind == "interrupted":  # The run's own cancel, not the probe's client cut.
        values |= {"status": "cancelled"}
    elif kind == "budget_exhausted":
        values |= {"status": "completed", "finish_reason": "length", "error_code": rc.REASONING_BUDGET_EXHAUSTED}
    elif kind == "intentional_stop":
        values |= {"status": "cancelled", "intentional": True}
    else:
        values |= {"status": kind}
    return RequestRecord(**(values | changes))


class _ScriptedRun:
    def __init__(self, settings, signal=None, stage=None, variant=None, outcomes=None, budget_at=None):
        self.config, self.observations, self.stop = settings, {"local": {}}, asyncio.Event()
        self.deadline = clock.monotonic() + 1000
        self.signal, self.stage, self.variant = signal, stage, variant
        self.outcomes, self.budget_at = outcomes or {}, budget_at
        self.ended, self.reason, self.wait_reads = False, None, 0
        self.before_wait = "probe"  # The last request before the trace wait; Ollama's is the follow-up.

    def emit(self, *args, **kwargs):
        pass

    def stop_reason(self, target=None):
        return self.reason

    def end(self):
        """Apply the run-end signal to run state; a raised variant is the monitor cancelling the task."""
        self.ended, self.reason = True, _SIGNALS.get(self.signal, "maximum request budget reached")
        if self.signal == "user_stop":
            self.stop.set()
        elif self.signal == "run_deadline":
            self.deadline = clock.monotonic()
        if self.variant == "raised":
            raise asyncio.CancelledError

    async def request(self, target, client, spec):
        step = {"backend_cancel_control": "control", "backend_cancel": "probe", "backend_cancel_followup": "followup"}[spec.scenario]
        if self.ended or clock.monotonic() >= self.deadline or self.budget_at == step:
            self.reason = self.reason or "maximum request budget reached"
            return None
        if self.stage == step:
            self.end()
            return _scripted("interrupted", spec.scenario)
        record = _scripted(self.outcomes.get(step, "ok"), spec.scenario)
        if step == self.before_wait and self.stage == "wait_before_read":
            self.end()
        if step == self.before_wait and self.stage == "wait_after_read" and self.signal == "run_deadline" and self.variant == "returned":
            # The run's fixed deadline falls inside the trace wait, after its first read.
            self.deadline, self.reason = clock.monotonic() + .15, _SIGNALS["run_deadline"]
        return record

    def read(self):
        self.wait_reads += 1
        if self.stage == "wait_after_read" and self.wait_reads == 1 and not (
                self.signal == "run_deadline" and self.variant == "returned"):
            self.end()
        return []


def _scripted_exercise(monkeypatch, runtime, *, trace_wait=0.5, **script):
    import giraffe.backend_cancellation as backend
    import giraffe.ollama_cancellation as ollama
    from giraffe.fixtures import builtin_fixtures
    target = {"sglang": _LOCAL_SGLANG, "ollama": _LOCAL_OLLAMA}[runtime]
    settings = RunConfig(targets=[target], checks=["cancellation"], test_options={"cancellation": {
        "samples": 1, "trace_wait_seconds": trace_wait, "trace_file": "t.jsonl", "server_log": "o.log"}})
    run = _ScriptedRun(settings, **script)
    run.before_wait = "followup" if runtime == "ollama" else "probe"

    class Tail:  # Ollama's first read discards the reference's admission; only probe-wait reads count.
        has_more = False

        def __init__(self, *args):
            self.reads = 0

        def read(self):
            self.reads += 1
            return [] if runtime == "ollama" and self.reads == 1 else run.read()

    monkeypatch.setattr(backend, "TraceTail", Tail)
    monkeypatch.setattr(ollama, "OllamaLogTail", Tail)

    async def scenario():
        try:
            await exercise(run, target, None, builtin_fixtures(settings))
        except asyncio.CancelledError:
            return "raised"
        return "returned"
    ended = run_virtual(monkeypatch, scenario())
    return run, ended, run.observations["local"]["backend_cancellation"]


def _check_cell(evidence, genuine):
    """Every cell: sections and aggregates agree with what the evidence shows."""
    import re

    from giraffe.backend_cancellation import backend_summary, server_stop_result
    from giraffe.cancellation_results import followup
    regular = _scripted("ok", "cancellation_probe")
    stopped = server_stop_result(evidence)
    after = followup(probes=[regular], planned=1, budget=set(), baseline=None, delayed=False, compared=True, backend=evidence)
    summary = backend_summary(evidence)
    assert (after["status"] == "fail") == genuine, after
    assert stopped["status"] != "fail" and summary["status"] != "fail"
    assert stopped["status"] != "pass" and summary["status"] != "pass"  # No probe matched a trace.
    assert summary["verified"] == stopped["verified"] == 0
    assert after["status"] != "pass" or all(probe.get("followup_valid") for probe in evidence["probes"])
    if not genuine:
        remedy = mechanism_remedy("cancellation", after["reason"], [])
        assert "server error" not in remedy and "failed" not in after["summary"], after
    for probe in evidence["probes"]:
        if "trace_wait" in probe and (cut := re.search(r"after ([\d.]+) s", probe["server_stop"]["summary"])):
            assert float(cut[1]) <= probe["trace_wait"]["seconds"]
    return stopped, after, summary


_STAGES = {"sglang": ("probe", "wait_before_read", "wait_after_read", "followup"),
           "ollama": ("control", "probe", "followup", "wait_before_read", "wait_after_read")}


@pytest.mark.parametrize("variant", ["returned", "raised"])
@pytest.mark.parametrize("signal", sorted(_SIGNALS))
@pytest.mark.parametrize("runtime,stage", [(runtime, stage) for runtime, stages in _STAGES.items() for stage in stages])
def test_a_run_end_at_any_server_stop_stage_is_never_fail_or_pass(monkeypatch, runtime, stage, signal, variant):
    if stage == "wait_before_read" and variant == "raised":
        pytest.skip("No await precedes the first trace read, so the task cannot be cancelled there")
    run, ended, evidence = _scripted_exercise(monkeypatch, runtime, signal=signal, stage=stage, variant=variant)
    assert ended == variant  # A cancelled task still re-raises after recording its evidence.
    stopped, after, summary = _check_cell(evidence, genuine=False)
    if stage == "control" or stage == "probe" and variant == "raised":
        # No probe record exists: server stop is incomplete against planned.
        assert evidence["probes"] == [] and stopped["reason"] == "incomplete"
        return
    probe, = evidence["probes"]
    if stage in {"probe", "followup"} or runtime == "sglang" and stage.startswith("wait"):
        # The follow-up never completed: inconclusive, naming why the run ended.
        assert (after["status"], after["reason"]) == ("inconclusive", "followup_not_run"), after
        assert "why the run ended" in mechanism_remedy("cancellation", after["reason"], [])
        assert _SIGNALS[signal].rstrip(".") in after["summary"] and _SIGNALS[signal].rstrip(".") in summary["followup_summary"]
    if stage.startswith("wait"):
        wait = probe["trace_wait"]
        # Memory limit and endpoint abort end a wait only through the monitor's cancel (the raised variant).
        expected = {"user_stop": "stopped", "run_deadline": "run_deadline", "memory_limit": "expired",
                    "endpoint_abort": "expired"}[signal]
        if variant == "raised":  # The monitor's cancel: the clock says whether the deadline had passed.
            expected = "run_deadline" if signal == "run_deadline" else "stopped"
        assert wait["ended"] == expected and wait["seconds"] <= 0.5 + 1e-9
        assert probe["server_stop"]["reason"] == ("incomplete" if stage == "wait_before_read" and expected != "expired"
                                                  else "no_matching_trace")
        assert "within" not in probe["server_stop"]["summary"] or expected == "expired"
    elif stage == "probe":  # The run ended the probe's generation: nothing was waited for.
        assert "trace_wait" not in probe and probe["server_stop"]["reason"] == "incomplete"
        assert probe["server_stop"]["summary"] == "The run ended before this probe's generation completed."
    elif runtime == "ollama":  # The follow-up's admission is the evidence: without it, no trace wait.
        assert "trace_wait" not in probe and probe["server_stop"]["reason"] == "incomplete"
        assert probe["server_stop"]["summary"] == "The run ended before this probe's follow-up could show capacity release."
    else:  # SGLang waits before its follow-up: that wait really ran to its end.
        assert probe["trace_wait"]["ended"] == "expired" and probe["trace_wait"]["seconds"] >= 0.5
        assert probe["server_stop"]["reason"] == "no_matching_trace"
    # The verdict's server-stop text is the probe's own, in every cell.
    assert (stopped["reason"], stopped["summary"]) == (probe["server_stop"]["reason"], probe["server_stop"]["summary"])


@pytest.mark.parametrize("runtime", ["sglang", "ollama"])
@pytest.mark.parametrize("step", ["control", "probe", "followup"])
def test_an_exhausted_request_budget_at_a_dispatch_point_is_never_fail_or_pass(monkeypatch, runtime, step):
    if step == "control" and runtime != "ollama":
        pytest.skip("Only Ollama sends an uncancelled reference")
    run, ended, evidence = _scripted_exercise(monkeypatch, runtime, budget_at=step)
    stopped, after, summary = _check_cell(evidence, genuine=False)
    if step == "followup":
        assert (after["reason"], evidence["probes"][0]["interrupted_by"]) == ("followup_not_run", "maximum request budget reached")
        if runtime == "ollama":  # The follow-up's admission is the evidence: without it, no trace wait.
            assert "trace_wait" not in evidence["probes"][0]
            assert (stopped["reason"], stopped["summary"]) == (
                "incomplete", "The run ended before this probe's follow-up could show capacity release.")
        assert "maximum request budget reached" in summary["followup_summary"]
    else:
        assert evidence["probes"] == [] and stopped["reason"] == "incomplete"


@pytest.mark.parametrize("runtime", ["sglang", "ollama"])
@pytest.mark.parametrize("step", ["control", "probe", "followup"])
@pytest.mark.parametrize("outcome", ["budget_exhausted", "failed", "timeout", "intentional_stop"])
def test_each_request_outcome_keeps_its_own_meaning(monkeypatch, runtime, step, outcome):
    if step == "control" and runtime != "ollama":
        pytest.skip("Only Ollama sends an uncancelled reference")
    run, ended, evidence = _scripted_exercise(monkeypatch, runtime, outcomes={step: outcome})
    genuine = outcome in {"failed", "timeout"}
    stopped, after, summary = _check_cell(evidence, genuine=genuine)
    if genuine:  # Controls: a genuine failure still fails the follow-up section.
        diagnosis = "timed out" if outcome == "timeout" and step == "probe" else "failed"
        assert after["reason"] == "followup_failed" and diagnosis in summary["followup_summary"]
    elif outcome == "budget_exhausted":
        assert after["reason"] == "reasoning_budget" and "budget" in summary["followup_summary"]
    elif step == "control":  # Not the reference's own end: no probe runs, nothing failed.
        assert evidence["probes"] == [] and stopped["reason"] == "incomplete"
    else:  # Stopped without the probe's own client cut: the run ended it, so what follows is unverified.
        assert after["reason"] == "followup_not_run"


@pytest.mark.parametrize("runtime", ["sglang", "ollama"])
def test_a_natural_trace_wait_expiry_is_labelled_expired(monkeypatch, runtime):
    run, ended, evidence = _scripted_exercise(monkeypatch, runtime, trace_wait=1)
    probe, = evidence["probes"]
    assert probe["trace_wait"]["ended"] == "expired" and probe["trace_wait"]["seconds"] >= 1
    stopped, after, summary = _check_cell(evidence, genuine=False)
    assert stopped["summary"] == "No matching server trace arrived within the 1 s trace wait."
    assert after["status"] == "pass"


@pytest.mark.parametrize("raised", [True, False])
def test_retained_undispatched_followup_does_not_count_as_attempted(monkeypatch, raised):
    original = _ScriptedRun.request

    async def request(self, target, client, spec):
        if spec.scenario != "backend_cancel_followup":
            return await original(self, target, client, spec)
        record = _scripted("interrupted", spec.scenario, sent=False)
        if raised:
            exc = asyncio.CancelledError()
            exc.giraffe_record = record
            raise exc
        return record

    monkeypatch.setattr(_ScriptedRun, "request", request)
    _, ended, evidence = _scripted_exercise(monkeypatch, "sglang")
    assert ended == ("raised" if raised else "returned")
    assert evidence["probes"][0]["followup_id"] is None
    _, after, _ = _check_cell(evidence, genuine=False)
    assert (after["status"], after["attempted"], after["not_run"]) == ("inconclusive", 1, 1)


@pytest.mark.parametrize("runtime", ["sglang", "vllm-v1"])
@pytest.mark.parametrize("receipt_ms", [10, 20, 21])
def test_final_poll_respects_the_trace_window_even_when_the_loop_wakes_late(monkeypatch, tmp_path, runtime, receipt_ms):
    import json

    from tests.test_sglang_cancellation import trace, trace_client

    path = tmp_path / "trace.jsonl"
    path.touch()

    class Client(trace_client(path, "missing")):
        async def execute(self, spec, **kwargs):
            started = clock.time_ns()
            record = await super().execute(spec, **kwargs)
            if spec.scenario == "backend_cancel":
                record.client_cancelled_at_ns = clock.time_ns()
                record.client_cancelled_monotonic_ns = clock.monotonic_ns()
                delay = receipt_ms * 1_000_000
                row = trace(started_at_ns=started, finished_at_ns=clock.time_ns(),
                            received_at_ns=clock.time_ns() + delay,
                            received_monotonic_ns=clock.monotonic_ns() + delay)
                if runtime == "vllm-v1":
                    row["source"] = "vllm::scheduler"
                    del row["received_monotonic_ns"]
                loop = asyncio.get_running_loop()

                def publish():
                    # A stalled reader wakes at 25 ms, after the writer publishes its row.
                    loop.now += (receipt_ms - 10) / 1000
                    # A single export can span multiple 64 KiB reads. Split the matching
                    # line across a read boundary behind unrelated requests.
                    other = json.dumps(row | {"request_id": "unrelated"}) + "\n"
                    prefix = other * (65536 // len(other) - 1)
                    path.write_bytes((prefix.ljust(65536 - 8, " ") + json.dumps(row) + "\n").encode())
                    loop.now += (25 - receipt_ms) / 1000

                loop.call_later(.01, publish)
            return record

    monkeypatch.setattr(runner, "LLMClient", Client)
    settings = RunConfig(targets=[Target(name="local", url="http://localhost", model="tiny", metrics_profile=runtime)],
                         checks=["cancellation"], test_options={"cancellation": {
                             "samples": 1, "trace_file": str(path), "trace_wait_seconds": .02}})
    result = check(run_virtual(monkeypatch, runner.run_suite(settings)), "cancellation", "local")
    probe, = result.metrics["backend_cancellation"]["probes"]
    assert probe["trace_wait"]["seconds"] >= .02
    assert probe["trace_wait"]["ended"] == ("matched" if receipt_ms <= 20 else "expired")
    assert probe["server_stop"]["reason"] == ("stopped" if receipt_ms <= 20 else "no_matching_trace")


def _sweep_run(monkeypatch, tmp_path, *, max_requests=None, stop_at=None, deadline_at=None):
    """The whole cancellation recipe on a fake same-host SGLang that writes matching aborts."""
    import re

    from tests.test_sglang_cancellation import trace_client
    path = tmp_path / f"traces-{max_requests}-{stop_at}-{deadline_at}.jsonl"
    path.touch()
    Client = trace_client(path, "abort")
    stop = asyncio.Event()
    sent = []
    original = Client.execute

    async def execute(self, spec, **kwargs):
        sent.append(spec.scenario)
        if deadline_at is not None:
            await asyncio.sleep(1)  # One virtual second per request: the deadline falls at a request index.
        record = await original(self, spec, **kwargs)
        if stop_at is not None and len(sent) == stop_at:
            stop.set()
        return record

    Client.execute = execute
    monkeypatch.setattr(runner, "LLMClient", Client)
    settings = RunConfig(targets=[Target(name="local", url="http://localhost:30000/v1", model="tiny", metrics_profile="sglang")],
                         checks=["cancellation"], max_requests=max_requests,
                         max_duration_seconds=deadline_at + .5 if deadline_at is not None else 60,
                         test_options={"cancellation": {"samples": 1, "trace_file": str(path), "trace_wait_seconds": 2}})
    report = run_virtual(monkeypatch, runner.run_suite(settings, stop_event=stop))
    result = check(report, "cancellation", "local")
    sections = result.metrics.get("cancellation_results")
    if sections is None:  # Nothing of the check ran.
        assert result.status != "pass"
        return result, sent
    statuses = {key: sections[key]["status"] for key in SECTIONS}
    backend = result.metrics["backend_cancellation"]
    # Nothing genuinely fails on this endpoint: no section and no verdict may say Fail.
    assert "fail" not in statuses.values() and result.status != "fail", (statuses, result.summary)
    assert (result.status != "pass") == any(value != "pass" for value in statuses.values()), (statuses, result.summary)
    # No section passes without positive evidence.
    if statuses["server_stopped"] == "pass":
        assert sections["server_stopped"]["verified"] == backend["planned"] == len(backend["probes"])
    if statuses["followup"] == "pass":
        assert all(probe.get("followup_valid") for probe in backend.get("probes", []))
    if statuses["client_cancelled"] == "pass":
        assert sections["client_cancelled"]["cancelled"] == sections["client_cancelled"]["attempted"] > 0
    if statuses["output_limits"] == "pass":
        assert sections["output_limits"]["output_cap"] == "pass"
    assert backend["verified"] == sections["server_stopped"]["verified"]
    assert "server error" not in result.summary
    for probe in backend.get("probes", []):
        if "trace_wait" in probe and (cut := re.search(r"after ([\d.]+) s", probe["server_stop"]["summary"])):
            assert float(cut[1]) <= probe["trace_wait"]["seconds"]
    return result, sent


@pytest.mark.parametrize("scenario", ["cancellation_probe", "backend_cancel", "backend_cancel_followup"])
@pytest.mark.parametrize("user_stop", [True, False])
def test_interrupted_followup_counts_every_sent_request(monkeypatch, tmp_path, scenario, user_stop):
    from tests.test_sglang_cancellation import trace_client

    path = tmp_path / "trace.jsonl"
    path.touch()
    stop = asyncio.Event()

    class Client(trace_client(path, "abort")):
        ordinary = 0

        async def execute(self, spec, **kwargs):
            self.ordinary += spec.scenario == "cancellation_probe"
            if spec.scenario == scenario and (scenario != "cancellation_probe" or self.ordinary == 2):
                if user_stop:
                    stop.set()
                await asyncio.sleep(10)
            return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", Client)
    settings = RunConfig(targets=[Target(name="local", url="http://localhost", model="tiny", metrics_profile="sglang")],
                         checks=["cancellation"], max_duration_seconds=1, test_options={"cancellation": {
                             "samples": 2 if scenario == "cancellation_probe" else 1, "trace_file": str(path)}})
    report = run_virtual(monkeypatch, runner.run_suite(settings, stop_event=stop))
    result = check(report, "cancellation", "local")
    requests = [r for r in report.requests if r.scenario in {"cancellation_probe", scenario}]
    assert [r.status for r in requests if r.sent] == ["completed", "cancelled"]
    sections = result.metrics["cancellation_results"]
    followup = sections["followup"]
    assert followup["status"] == result.status == "inconclusive"
    if scenario == "backend_cancel":
        assert (followup["completed"], followup["attempted"], followup["not_run"]) == (1, 1, 1)
        assert sections["server_stopped"]["attempted"] == 1
        probe, = result.metrics["backend_cancellation"]["probes"]
        assert probe["request_id"] == requests[-1].id and "trace_wait" not in probe
        assert probe["interrupted_by"] == report.abort_reason
        assert not any(r.scenario == "backend_cancel_followup" for r in report.requests)
    else:
        assert (followup["completed"], followup["attempted"], followup["not_run"]) == (1, 2, 0)
    if scenario == "backend_cancel_followup":
        assert result.metrics["backend_cancellation"]["probes"][0]["followup_id"] == requests[-1].id
        assert sections["server_stopped"]["status"] == "pass"
    if user_stop:
        assert_reasons(result, "run_stopped_by_user", sentence="Stopped by you")
    else:
        assert_reasons(result, "time_limited", sentence="Run deadline reached")
    assert rc.reason("followup_not_run") in result.reasons[1:]
    assert "request budget" not in result.summary


@pytest.mark.parametrize("limit,summary", [("stop_at", "Stopped by you"), ("max_requests", "Request budget reached")])
def test_run_ended_after_client_cancel_before_first_followup(monkeypatch, tmp_path, limit, summary):
    result, _ = _sweep_run(monkeypatch, tmp_path, **{limit: 5})
    sections = result.metrics["cancellation_results"]
    assert sections["client_cancelled"]["status"] == "pass"
    assert sections["followup"]["reason"] == "not_run" and sections["followup"]["attempted"] == 0
    assert result.summary.startswith(summary)
    assert_reasons(result, "run_stopped_by_user" if limit == "stop_at" else "budget_limited", sentence=summary)
    assert rc.reason("client_disconnect_not_exercised", unexercised=["followup"]) in result.reasons[1:]


def _panel_agrees(results):
    """The run view's backend panel shows the same verified count and summary as the report (partial ones too)."""
    import json
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to render the run view")
    checks = [item.model_dump(mode="json") for item in results if "cancellation_results" in item.metrics]
    script = r"""
import assert from 'node:assert/strict';
const {loadApp}=await import(process.env.GIRAFFE_TEST_APP_VM);
const context={assert,structuredClone,document:{addEventListener(){}},window:{addEventListener(){}}};
(await loadApp(context)).run(`
const checks=CHECKS;
for(const check of checks){
  const backend=check.metrics.backend_cancellation,stopped=check.metrics.cancellation_results.server_stopped;
  const markup=renderCheck(check,{manifest:{config:{}},requests:[]});
  assert.ok(markup.includes(stopped.verified+' / '),check.summary);
  if(backend.attempted>0){
    assert.ok(markup.includes((backend.verified??0)+' / '+backend.attempted+' probes verified'),check.summary);
    assert.ok(markup.includes(backend.summary.replace(/&/g,'&amp;').replace(/'/g,'&#39;')),backend.summary);
  }
}
`);
""".replace("CHECKS", json.dumps(checks).replace("\\", "\\\\").replace("`", "\\`").replace("${", "\\${"))
    # The full sweep exceeds Linux's single-argument limit when passed to node -e.
    result = subprocess.run([node, "--input-type=module", "-"], input=script,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


@pytest.mark.realtime(reason="Renders the run view in a Node subprocess")
def test_every_request_budget_and_run_end_index_keeps_the_sections_consistent(monkeypatch, tmp_path):
    full, sent = _sweep_run(monkeypatch, tmp_path)
    assert full.status == "pass", full.summary
    total = len(sent)
    results = [full]
    for index in range(1, total + 1):
        results.append(_sweep_run(monkeypatch, tmp_path, max_requests=index)[0])
        results.append(_sweep_run(monkeypatch, tmp_path, stop_at=index)[0])
        results.append(_sweep_run(monkeypatch, tmp_path, deadline_at=index)[0])
    # A cut-short run whose server-stop follow-up never ran names it (not a failure, not a pass).
    followups = [item.metrics["cancellation_results"]["followup"] for item in results if "cancellation_results" in item.metrics]
    assert any(section["reason"] == "followup_not_run" for section in followups)
    _panel_agrees(results)


# PR 332 round 3, class A: probing server stop plans its known bound, so a user stop keeps main's
# "of N planned requests" text instead of calling the recipe duration-based.
def test_a_user_stop_counts_the_server_stop_bound_as_planned(monkeypatch, tmp_path):
    from giraffe import planning
    result, sent = _sweep_run(monkeypatch, tmp_path, stop_at=6)
    settings = RunConfig(targets=[_LOCAL_SGLANG], checks=["cancellation"],
                         test_options={"cancellation": {"samples": 1, "trace_file": "t.jsonl"}})
    planned = planning.count_plan(settings)["planned_total"]
    assert planned is not None and planned > len(sent)
    assert result.summary.startswith(f"Stopped by you after 6 of {planned} planned requests."), result.summary
    assert "duration-based" not in result.summary


# PR 332 round 3, class C: buffering is diagnosed only from the recorded per-read count of the read that
# carried finish_reason (the client checks the cancellation trigger only at read ends).
_DONE = b"data: [DONE]\n\n"


def _reads(*groups, finish_alone=False):
    """One transport read per group of answer chunks; the last group carries finish_reason."""
    from tests.test_client import event
    reads = [b"".join(event(f"{index}{part} ") for part in range(size)) for index, size in enumerate(groups)]
    if finish_alone:  # finish_reason in its own read, after every chunk.
        return [*reads, event(finish="stop"), _DONE]
    reads[-1] += event(finish="stop")
    return [*reads, _DONE]  # [DONE] in a later, empty read.


@pytest.mark.parametrize("reads,final,reason", [
    (_reads(1, 1, 1, 1, 1), 1, "reply_finished_early"),           # Five reads of one chunk, finishing in the fifth.
    (_reads(100), 100, "reply_finished_unstreamed"),              # Every chunk coalesced into one read.
    (_reads(1, 1, 3), 3, "reply_finished_unstreamed"),            # The finishing read crossed the trigger with 3.
    (_reads(1, 1, 1), 1, "reply_finished_early"),                 # Below the trigger.
    (_reads(1, 1, 1, 1, finish_alone=True), 0, "reply_finished_early"),  # The finish read carried no chunk.
])
def test_buffering_needs_the_finishing_read_to_carry_several_chunks(monkeypatch, reads, final, reason):
    from giraffe.backend_cancellation import reply_finished
    from tests.test_client import setup_client, spec
    client, _, _ = setup_client(monkeypatch, reads)

    async def scenario():
        async with client:
            return await client.execute(spec(cancel_after_chunks=5))
    record = run_virtual(monkeypatch, scenario())
    assert (record.status, record.finish_reason, record.final_read_generation_chunks) == ("completed", "stop", final)
    assert reply_finished(record, 5) == reason


def test_without_a_per_read_count_a_finished_reply_is_early():
    from giraffe.backend_cancellation import reply_finished
    assert _record(status="completed", finish_reason="stop", answer_chunks=100, generation_chunks=100,
                   final_read_generation_chunks=None).final_read_generation_chunks is None
    assert reply_finished(_record(status="completed", finish_reason="stop", generation_chunks=100,
                                  final_read_generation_chunks=None), 5) == "reply_finished_early"


def test_reasoning_chunks_count_in_the_finishing_read(monkeypatch):
    from tests.test_client import event, setup_client, spec
    client, _, _ = setup_client(monkeypatch, [event(reasoning="think "), event(reasoning="a ") + event("b ") + event("c ", finish="stop"), _DONE])

    async def scenario():
        async with client:
            return await client.execute(spec(cancel_after_chunks=5))
    record = run_virtual(monkeypatch, scenario())
    assert record.final_read_generation_chunks == 3


# PR 332 round 3, class D: verdict, summary and remedy text agree with the sections and the runtime.
def _all_causes():
    from giraffe.backend_cancellation import PROBE_PRECEDENCE, SUMMARIES
    server = {"server_" + reason for reason in set(PROBE_PRECEDENCE) | set(SUMMARIES)
              | {"runtime_unsupported", "no_trace_configured", "trace_prerequisite", "no_matching_trace"}}
    return sorted(set(_CAUSE_STEPS["cancellation"]) | server)


# Settings only some engines read: a remedy may name one only for those engines.
_ENGINE_SETTINGS = {"trace_file": {"sglang", "vllm"}, "server_log": {"ollama"}, "GIRAFFE_TRACE_MODEL": {"vllm"},
                    "with a SGLang or vLLM trace": {"sglang", "vllm"}, "server's SGLang or vLLM trace": {"sglang", "vllm"}}
_PREFIX = ("Client cancelled: pass; follow-up: pass; output limits: pass; server stopped: inconclusive; "
           "answer check: pass. ")


@pytest.mark.parametrize("variant", ["plain", "answers_wrong", "unfinished", "no_stream"])
@pytest.mark.parametrize("runtime", ["sglang", "vllm", "ollama", None])
@pytest.mark.parametrize("cause", _all_causes())
def test_verdict_text_matches_its_sections_and_runtime(cause, runtime, variant):
    sections = {key: {"status": "pass", "reason": "ok", "summary": "ok."} for key in SECTIONS}
    section = "server_stopped" if cause.startswith("server_") else "followup"
    sections[section] = {"status": "inconclusive", "reason": cause.removeprefix("server_"), "runtime": runtime,
                         "summary": "Not confirmed.", "prerequisite": "Declare the isolation."}
    metrics = {"mechanism_cause": cause, "cancellation_results": sections}
    status = "inconclusive"
    if variant == "unfinished":
        metrics["reason_code"] = "unfinished"
    if variant == "answers_wrong":
        status = "fail"
        metrics["answer_verdict"] = {"kind": "mechanism", "problems": [],
                                     "mechanism": {"status": "inconclusive", "summary": "Not confirmed.", "cause": cause}}
    result = CheckResult(id="cancellation", title="Cancellation", target="service", status=status,
                         summary=_PREFIX + "Measured.", metrics=metrics)
    summary = runner._verdict_summary(result, config(checks=["cancellation"], stream=variant != "no_stream"), [], "", None)
    # Every part stays in front, and nothing says the mechanism worked while a section is open.
    assert summary.startswith(_PREFIX)
    assert not any(word in summary.removeprefix(_PREFIX).lower() for word in ("worked", "passed", "checks passed"))
    remedy = mechanism_remedy("cancellation", cause, [], sections["server_stopped"])
    for setting, engines in _ENGINE_SETTINGS.items():
        assert setting not in remedy or runtime in engines, (setting, remedy)
    if cause in {"server_remote_target", "server_runtime_unsupported", "server_capacity_only"}:
        # Server stop cannot be confirmed there, so the step says how to accept that in CI.
        assert "in CI, run with `--fail-on fail`" in remedy
