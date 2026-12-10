"""Issue #222: selecting Cancellation always checks server stop, and never passes without it."""
import itertools

import pytest
from pydantic import ValidationError

from giraffe import runner
from giraffe.backend_cancellation import exercise
from giraffe.check_verdicts import _CAUSE_STEPS, mechanism_remedy
from giraffe.models import CheckOptions, CheckResult, RunConfig, Target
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
    assert "server-side stop inconclusive (no vLLM trace_file is configured" in result.summary
    assert "To conclude, start vLLM with --scheduler-cls giraffe.vllm_cancellation_hooks.CancellationScheduler" in result.summary
    # No trace: nothing extra is sent for server stop.
    assert not any(r.scenario.startswith("backend_cancel") for r in report.requests)


def _client(kind):
    def change(spec, record):
        if spec.scenario == "client_cancel" and kind != "ok":
            record.status, record.valid, record.client_cancelled_at_ns = "completed", True, None
            record.finish_reason = "length" if kind == "reply_finished_at_cap" else "stop"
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
    "fail": {"status": "fail", "attempted": 1, "planned": 1, "probes": [{"status": "fail", "server_stop": {
        "status": "fail", "reason": "kept_running", "summary": "Kept running."}}]},
    "no_trace_configured": {"status": "inconclusive", "reason": "no_trace_configured", "runtime": "sglang",
                            "attempted": 0, "probes": []},
    "reply_finished_at_cap": {"status": "inconclusive", "attempted": 1, "planned": 1, "probes": [
        {"status": "inconclusive", "server_stop": {"status": "inconclusive", "reason": "reply_finished_at_cap",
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
    ["ok", "reply_finished_at_cap", "reply_finished_unstreamed"], ["ok", "fail", "delayed"], list(SERVER), [False, True])))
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
    assert result.summary.startswith("Cancellation checks passed; the model refused short.code.v2")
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
    "server_no_matching_trace": "check the trace file is the one this server writes now, GIRAFFE_TRACE_MODEL",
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


@pytest.mark.parametrize("make", [
    lambda: CheckOptions(backend_verification="off"),
    lambda: RunConfig(targets=[{"name": "t", "url": "http://localhost", "model": "m"}],
                      test_options={"cancellation": {"backend_verification": "required"}}),
])
def test_backend_verification_setting_is_gone(make):
    with pytest.raises(ValidationError, match="backend_verification"):
        make()
