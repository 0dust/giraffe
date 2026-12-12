"""Issue #222: selecting Cancellation always checks server stop, and never passes without it."""
import itertools

import pytest
from pydantic import ValidationError

from giraffe import runner
from giraffe.backend_cancellation import exercise
from giraffe.check_verdicts import _CAUSE_STEPS, mechanism_remedy
from giraffe.models import CheckOptions, CheckResult, RunConfig, Target
from tests.test_runner import FakeClient, after_parts, check, config, stopped_evidence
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
    assert "server-side stop inconclusive (no vLLM trace_file is configured" in result.summary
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


def _wrong(spec, record):
    if spec.fixture_id == "short.copy.v2":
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
    changes = [_client(client_kind), _followup(followup)] + ([_wrong] if wrong else [])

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


def test_wrong_answers_without_a_trace_keep_their_own_attribution(monkeypatch):
    def wrong_everywhere(spec, record):  # Wrong before cancellation (baseline) and after it (follow-up).
        if spec.fixture_id == "short.code.v2":
            record.output = "I can't fulfill this request."
    _, result = run_cancellation(monkeypatch, change=wrong_everywhere)
    assert result.status == "fail"
    verdict = result.metrics["answer_verdict"]
    assert verdict["mechanism"]["cause"] == "server_runtime_undeclared"
    # An unconfirmed server stop alone does not take the blame from the answers.
    assert verdict["kind"] == "model"
    # Issue #222 review: the five statuses lead, and nothing claims the checks passed while server stop is open.
    assert result.summary.startswith("Client cancelled: pass; follow-up: pass; output limits: pass; "
                                     "server stopped: inconclusive; answer check: fail. ")
    assert after_parts(result.summary).startswith(
        "Cancellation not fully verified (server stop inconclusive); the model refused short.code.v2")
    assert "checks passed" not in result.summary
    assert "Not verified: server-side stop (the serving engine is not declared" in result.detail
    assert "worked" not in result.detail
    assert "To conclude, check the model's chat template and system prompt for short.code.v2" in result.summary


# The visible "To conclude" step for each reason server stop or client cancellation stayed inconclusive.
REMEDIES = {
    "server_no_stream": "enable streaming",
    "server_runtime_unsupported": "accept server stop as unconfirmed: this engine writes no per-request termination trace",
    "server_runtime_undeclared": "declare the engine (metrics_profile or deployment runtime)",
    "server_remote_target": "run Giraffe on the server's machine against a localhost URL",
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
    rerun = cause not in {"server_runtime_unsupported", "server_capacity_only", "server_natural_completion_race"}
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
    await exercise(run, settings.targets[0], None, {})
    evidence = run.observations["local"]["backend_cancellation"]
    assert (evidence["status"], evidence["reason"], evidence["attempted"]) == ("inconclusive", reason, 0)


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
    assert evidence["prerequisite"] and evidence["prerequisite"].rstrip(".") in evidence["summary"]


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
    from giraffe import reason_codes as rc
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
    assert cancellation_verdict(sections, {}, True) == ("inconclusive", NOT_EXERCISED, "not_exercised")


def test_reasoning_budget_answers_cannot_fail_the_answer_part():
    from giraffe.cancellation_results import answer
    spent = _record(id="spent", scenario="cancellation_probe", status="completed", score=False)
    right = _record(id="right", scenario="cancellation_probe", status="completed", score=True)
    assert answer([spent, right], {"spent"})["status"] != "fail"
    assert answer([spent, right], set())["status"] == "fail"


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
@pytest.mark.parametrize("finish,tokens,chunks,reason", [
    ("length", 3, 3, "reply_finished_at_cap"),
    ("stop", 100, 100, "reply_finished_unstreamed"),  # A buffering proxy delivered every chunk in one read.
    ("stop", None, 5, "reply_finished_unstreamed"),   # The trigger count arrived, yet the reply had already ended.
    ("stop", 4, 4, "reply_finished_early"),         # A short reply streamed in four chunks.
    ("stop", 8, 4, "reply_finished_early"),         # Four multi-token events are normal streaming, not buffering.
    ("stop", 40, 1, "reply_finished_early"),        # Usage alone is no stream evidence.
    ("stop", None, 4, "reply_finished_early"),      # No usage: no evidence of buffering.
])
def test_reply_finished_before_the_trigger_names_buffering_only_with_coalescing(finish, tokens, chunks, reason):
    from giraffe.backend_cancellation import REPLY_FINISHED, _probe_stop
    from giraffe.cancellation_results import client_cancelled
    finished = _record(status="completed", finish_reason=finish, completion_tokens=tokens, answer_chunks=chunks,
                       client_cancelled_at_ns=None)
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
    # Only the eligible target's budget is open-ended, so only it gets the adaptive-budget warning.
    tight = planning.request_plan(settings.model_copy(update={"max_requests": 30}))
    assert any(warning.startswith("here: duration-based") for warning in tight["warnings"])
    assert not any("there:" in warning for warning in tight["warnings"]), tight["warnings"]


# PR 332 review round 2: an eligible target's server-stop count is adaptive (None), never zero, in every consumer.
@pytest.mark.realtime(reason="Renders the plan summary in a Node subprocess")
def test_mixed_targets_keep_the_eligible_server_stop_count_adaptive():
    import json

    from giraffe import planning
    from tests.test_ux_catalogue import browser_logic
    settings = RunConfig(targets=[Target(name="here", model="m", url="http://localhost:8000/v1", metrics_profile="vllm-v1"),
                                  Target(name="there", model="m", url="http://gpu-box:8000/v1", metrics_profile="vllm-v1")],
                         checks=["cancellation"], max_requests=100,
                         test_options={"cancellation": {"samples": 2, "trace_file": "t.jsonl"}})
    plan = planning.request_plan(settings)
    backend, = [row for row in plan["rows"] if row["id"] == "backend_cancellation"]
    assert backend["target_request_counts"] == {"here": None, "there": 0}
    assert planning._target_count(backend, "here") is None and planning._target_count(backend, "there") == 0
    browser_logic('const plan=' + json.dumps(plan) + r''';
const group=selectedCheckPlan(config,plan).find(group=>group.id==='cancellation');
assert.equal(checkPlanCount(group,config,plan),'Request count is adaptive per endpoint');
assert.equal(planRowCount(group.rows.find(row=>row.id==='backend_cancellation')),'here: adaptive · there: 0 requests');
''', settings)


# PR 332 review round 2: the documented exception to "any failing part fails the verdict".
def test_without_streaming_a_wrong_answer_leaves_the_verdict_inconclusive_as_documented(monkeypatch):
    from pathlib import Path
    _, result = run_cancellation(monkeypatch, settings=config(checks=["cancellation"], stream=False), change=_wrong)
    assert result.metrics["cancellation_results"]["answer"]["status"] == "fail"
    assert (result.status, result.metrics["mechanism_cause"]) == ("inconclusive", "no_stream")
    docs = " ".join((Path(__file__).parents[1] / "docs" / "workloads.md").read_text().split())
    assert ("without streaming (`stream: false` or `--no-stream`) nothing can be cancelled, so a failed "
            "answer part leaves the overall verdict inconclusive") in docs
