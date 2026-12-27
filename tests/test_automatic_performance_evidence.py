"""Automatic capability negotiation is setup traffic, never a timed retry."""

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from giraffe import telemetry
from giraffe.caps import MAX_TOKEN_EVIDENCE_PROBE_ATTEMPTS
from giraffe.client import LLMClient
from giraffe.models import RequestSpec, RunConfig, Target
from tests.test_performance import summary
from tests.virtual_clock import run_virtual


def completion(*, tokens=True, usage=True, content="1", finish_reason="length"):
    choice = {"delta": {"content": content}, "finish_reason": finish_reason}
    if tokens:
        choice["logprobs"] = {"content": [{"token": "1", "logprob": -0.1}]}
    body = {"choices": [choice]}
    payloads = [body]
    if usage:
        payloads.append({"choices": [], "usage": {"completion_tokens": 1, "prompt_tokens": 8} if usage is True else usage})
    stream = "".join(f"data: {json.dumps(payload)}\n\n" for payload in payloads)
    return httpx.Response(200, text=f"{stream}data: [DONE]\n\n",
                          headers={"content-type": "text/event-stream"})


def mock_http(monkeypatch, handler):
    actual = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: actual(**kw, transport=httpx.MockTransport(handler)))


def workload():
    return RequestSpec(fixture_id="answer", scenario="load", check_ids=["load"],
                       messages=[{"role": "user", "content": "Reply with 1."}])


async def test_proven_streamed_fields_are_requested_on_measured_requests(monkeypatch):
    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        return completion()
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        probe = client.token_evidence_probe()
        assert probe.max_tokens == 16 and probe.request_timeout_seconds == client.config.request_timeout_seconds
        assert probe.check_ids == [] and probe.workload["role"] == "setup"
        evidence = client.observe_token_evidence_probe(await client.execute(probe))
        assert evidence["logprobs"] == evidence["usage"] == "supported"
        assert client.token_evidence_probe() is None
        result = await client.execute(workload())
    assert result.valid and len(calls) == 2
    assert calls[1]["logprobs"] is True and calls[1]["top_logprobs"] == 0
    assert calls[1]["stream_options"] == {"include_usage": True}
    assert result.workload["token_evidence"]["logprobs"] == "supported"


async def test_rejected_logprobs_are_removed_in_setup_and_never_retried_in_workload(monkeypatch):
    calls = []
    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if body.get("logprobs"):
            return httpx.Response(400, json={"error": {"param": "logprobs", "message": "SECRET"}})
        return completion(tokens=False)
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        while (probe := client.token_evidence_probe()) is not None:
            result = await client.execute(probe)
            evidence = client.observe_token_evidence_probe(result)
            assert "SECRET" not in json.dumps(result.model_dump())
        assert evidence["logprobs"] == "rejected" and evidence["usage"] == "supported"
        assert (await client.execute(workload())).valid
    assert len(calls) == 3
    assert all("logprobs" not in body for body in calls[1:])
    assert all(body["stream_options"]["include_usage"] for body in calls)


async def test_rejected_usage_option_is_not_sent_to_measured_requests(monkeypatch):
    calls = []
    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if "stream_options" in body:
            return httpx.Response(422, json={"detail": [{"loc": ["body", "stream_options"], "type": "extra_forbidden"}]})
        return completion(usage=False)
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        while (probe := client.token_evidence_probe()) is not None:
            evidence = client.observe_token_evidence_probe(await client.execute(probe))
        assert evidence["usage"] == "rejected" and evidence["logprobs"] == "supported"
        assert (await client.execute(workload())).valid
    assert len(calls) == 3 and "stream_options" not in calls[-1]


async def test_unclassified_probe_failure_does_not_retry_or_enable_optional_fields(monkeypatch):
    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(500, json={"error": {"message": "SECRET"}})
        return completion(tokens=False, usage=False)
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        evidence = client.observe_token_evidence_probe(await client.execute(client.token_evidence_probe()))
        assert evidence["status"] == "unavailable" and client.token_evidence_probe() is None
        assert (await client.execute(workload())).valid
    assert "logprobs" not in calls[-1] and "stream_options" not in calls[-1]


UNNAMED_REFUSAL = {"error": {"message": "n, logprobs and top_logprobs are not currently supported",
                             "type": "invalid_request_error", "code": "invalid_request_error"}}


def probe_then_measure(monkeypatch, respond, *, request_options=None, records=None):
    """Probe until finished, then send one measured request. Returns the evidence and every request body.

    Probe records are appended to `records` when given.
    """
    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        return respond(calls[-1], len(calls))
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")

    async def scenario():
        config = RunConfig(targets=[target], request_options=request_options or {})
        async with LLMClient(target, config) as client:
            while (probe := client.token_evidence_probe()) is not None:
                record = await client.execute(probe)
                if records is not None:
                    records.append(record)
                evidence = client.observe_token_evidence_probe(record)
            await client.execute(workload())
        return evidence

    return run_virtual(monkeypatch, scenario()), calls


def sent_options(calls):
    return [{"logprobs", "stream_options"} & body.keys() for body in calls]


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("body", [
    {"json": UNNAMED_REFUSAL},
    {"json": {"error": {"message": "invalid request SECRET"}}},
    {"json": {"detail": "SECRET"}},
    {"text": "<html>SECRET</html>"},
])
def test_unnamed_refusal_recovers_usage_for_measured_requests(monkeypatch, status, body):
    evidence, calls = probe_then_measure(monkeypatch, lambda sent, _: (
        httpx.Response(status, **body) if "logprobs" in sent else completion(tokens=False)))
    assert sent_options(calls) == [{"logprobs", "stream_options"}, {"stream_options"}, {"stream_options"}]
    assert evidence["status"] == "observed"
    assert evidence["logprobs"] == "rejected" and evidence["usage"] == "supported"
    assert evidence["reason"] == "Endpoint rejected the logprobs options."


def test_unnamed_usage_refusal_is_not_hidden_by_usage_returned_unasked(monkeypatch):
    evidence, calls = probe_then_measure(monkeypatch, lambda sent, _: (
        httpx.Response(400, text="invalid request") if "stream_options" in sent else completion()))
    assert sent_options(calls) == [{"logprobs", "stream_options"}, {"stream_options"}, {"logprobs"}, {"logprobs"}]
    assert evidence["status"] == "observed"
    assert evidence["logprobs"] == "supported" and evidence["usage"] == "rejected"
    assert evidence["reason"] == "Endpoint rejected stream_options for requesting usage counts."


def test_refusal_naming_an_unsent_option_is_treated_as_unnamed(monkeypatch):
    def respond(sent, count):
        if count == 1:
            return httpx.Response(400, text="invalid request")
        if "stream_options" in sent:
            return httpx.Response(400, json={"error": {"param": "top_logprobs"}})
        return completion()
    records = []
    evidence, calls = probe_then_measure(monkeypatch, respond, records=records)
    assert sent_options(calls) == [{"logprobs", "stream_options"}, {"stream_options"}, {"logprobs"}, {"logprobs"}]
    assert "top_logprobs" not in calls[1]
    assert "rejected_evidence_field" not in records[1].workload
    assert evidence["logprobs"] == "supported" and evidence["usage"] == "rejected"


def test_refusing_configured_top_logprobs_without_logprobs_does_not_rule_out_logprobs(monkeypatch):
    def respond(sent, _):
        if "stream_options" not in sent:
            return completion()
        if "logprobs" in sent:
            return httpx.Response(400, text="invalid request")
        return httpx.Response(400, json={"error": {"param": "top_logprobs"}})
    records = []
    evidence, calls = probe_then_measure(monkeypatch, respond, request_options={"top_logprobs": 5}, records=records)
    assert sent_options(calls) == [{"logprobs", "stream_options"}, {"stream_options"}, {"logprobs"}, {"logprobs"}]
    assert calls[1]["top_logprobs"] == 5
    assert records[1].workload["rejected_evidence_field"] == "top_logprobs"
    assert evidence["logprobs"] == "supported" and evidence["usage"] == "rejected"


@pytest.mark.parametrize("request_options,refused,sent,logprobs,usage", [
    ({"logprobs": True, "top_logprobs": 0}, "stream_options",
     [{"logprobs", "stream_options"}, {"logprobs"}, {"logprobs"}], "supported", "rejected"),
    ({"stream_options": {"include_usage": True}}, "stream_options",
     [{"logprobs", "stream_options"}, {"stream_options"}, {"stream_options"}], "unverified", "unverified"),
    ({"stream_options": {"continuous_usage_stats": True}}, "stream_options",
     [{"logprobs", "stream_options"}, {"stream_options"}, {"stream_options"}], "unverified", "unverified"),
    ({"logprobs": True, "stream_options": {"include_usage": True}}, "logprobs",
     [{"logprobs", "stream_options"}, {"logprobs", "stream_options"}], "unverified", "unverified"),
])
def test_probes_never_claim_to_leave_out_configured_options(
        monkeypatch, request_options, refused, sent, logprobs, usage):
    records = []
    evidence, calls = probe_then_measure(monkeypatch, lambda body, _: (
        httpx.Response(400, text="invalid request") if refused in body else completion()),
        request_options=request_options, records=records)
    assert sent_options(calls) == sent
    assert [set(record.workload["evidence_fields"]) for record in records] == sent[:-1]
    assert evidence["logprobs"] == logprobs and evidence["usage"] == usage


@pytest.mark.parametrize("refusal,refused_probes", [
    ({"json": {"error": {"param": "stream_options"}}}, 1), ({"text": "invalid request"}, 2),
])
def test_refused_usage_keeps_logprobs_when_the_caller_disabled_usage(monkeypatch, refusal, refused_probes):
    disabled = {"include_usage": False}
    evidence, calls = probe_then_measure(monkeypatch, lambda sent, _: (
        httpx.Response(400, **refusal) if sent["stream_options"]["include_usage"] else completion(usage=False)),
        request_options={"stream_options": disabled})
    assert [body["stream_options"] for body in calls] == [{"include_usage": True}] * refused_probes + [disabled] * 2
    assert evidence["logprobs"] == "supported" and evidence["usage"] == "rejected"
    assert calls[-1]["logprobs"] is True


def test_configured_stream_options_that_are_not_a_mapping_do_not_stop_the_probe(monkeypatch):
    evidence, calls = probe_then_measure(monkeypatch, lambda *_: completion(), request_options={"stream_options": True})
    assert [body["stream_options"] for body in calls] == [{"include_usage": True}, True]
    assert evidence["status"] == "observed"


@pytest.mark.parametrize("refusal", [{"json": {"error": {"param": "top_logprobs"}}}, {"text": "invalid request"}])
def test_probe_does_not_add_top_logprobs_to_configured_logprobs(monkeypatch, refusal):
    evidence, calls = probe_then_measure(monkeypatch, lambda sent, _: (
        httpx.Response(400, **refusal) if "top_logprobs" in sent else completion()),
        request_options={"logprobs": True})
    assert sent_options(calls) == [{"logprobs", "stream_options"}] * 2
    assert all("top_logprobs" not in body for body in calls)
    assert evidence["logprobs"] == evidence["usage"] == "supported"


@pytest.mark.parametrize("second", [{"text": "invalid request"}, {"json": {"error": {"param": "logprobs"}}}])
def test_refused_usage_probe_after_named_logprobs_is_not_resent(monkeypatch, second):
    evidence, calls = probe_then_measure(monkeypatch, lambda sent, count: (
        httpx.Response(400, json={"error": {"param": "logprobs"}}) if count == 1
        else httpx.Response(400, **second) if count == 2 else completion()))
    assert sent_options(calls) == [{"logprobs", "stream_options"}, {"stream_options"}, set()]
    assert evidence["status"] == "unavailable"
    assert evidence["logprobs"] == "rejected" and evidence["usage"] == "unverified"
    assert evidence["reason"] == ("Endpoint rejected logprobs (HTTP 400). "
                                  "Endpoint refused a probe with stream_options (HTTP 400).")


def test_refusing_every_probe_proves_nothing_about_either_option(monkeypatch):
    evidence, calls = probe_then_measure(monkeypatch, lambda sent, count: (
        httpx.Response(400, text="invalid request") if count <= MAX_TOKEN_EVIDENCE_PROBE_ATTEMPTS else completion()))
    assert sent_options(calls) == [{"logprobs", "stream_options"}, {"stream_options"}, {"logprobs"}, set()]
    assert evidence["status"] == "unavailable" and evidence["probe_requests"] == MAX_TOKEN_EVIDENCE_PROBE_ATTEMPTS
    assert evidence["logprobs"] == evidence["usage"] == "unverified"
    assert evidence["reason"] == ("Endpoint refused a probe with logprobs and stream_options (HTTP 400). "
                                  "Endpoint refused a probe with stream_options (HTTP 400). "
                                  "Endpoint refused a probe with logprobs (HTTP 400).")


@pytest.mark.parametrize("incomplete", [
    {"status_code": 500}, {"status_code": 429},
    {"status_code": 200, "text": 'data: {"choices":[{"delta":{"content":"1"}}]}\n\n',
     "headers": {"content-type": "text/event-stream"}},
])
def test_incomplete_probe_after_unnamed_refusal_stops_without_blaming_an_option(monkeypatch, incomplete):
    evidence, calls = probe_then_measure(monkeypatch, lambda sent, count: (
        httpx.Response(400, text="invalid request") if count == 1
        else httpx.Response(**incomplete) if count == 2 else completion()))
    assert sent_options(calls) == [{"logprobs", "stream_options"}, {"stream_options"}, set()]
    assert evidence["status"] == "unavailable"
    assert evidence["logprobs"] == evidence["usage"] == "unverified"
    assert evidence["reason"].startswith("Endpoint refused a probe with logprobs and stream_options (HTTP 400). "
                                         "Compatibility probe did not complete (")


@pytest.mark.parametrize("stream", [
    completion().text.removesuffix("data: [DONE]\n\n"),
    completion(finish_reason=None).text,
], ids=["no_done", "no_finish_reason"])
@pytest.mark.parametrize("refused,probed", [
    (None, [{"logprobs", "stream_options"}]),
    ("logprobs", [{"logprobs", "stream_options"}, {"stream_options"}]),
    ("stream_options", [{"logprobs", "stream_options"}, {"stream_options"}, {"logprobs"}]),
])
def test_evidence_from_an_unfinished_stream_does_not_enable_options(monkeypatch, refused, probed, stream):
    evidence, calls = probe_then_measure(monkeypatch, lambda sent, _: (
        httpx.Response(400, text="invalid request") if refused in sent
        else httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})))
    assert sent_options(calls) == [*probed, set()]
    assert evidence["status"] == "unavailable"
    assert evidence["logprobs"] == evidence["usage"] == "unverified"


@pytest.mark.parametrize("finish_reason", ["length", "stop"])
def test_probe_without_visible_output_still_proves_usage(monkeypatch, finish_reason):
    evidence, calls = probe_then_measure(monkeypatch, lambda *_: (
        completion(tokens=False, content="", finish_reason=finish_reason)))
    assert sent_options(calls) == [{"logprobs", "stream_options"}, {"stream_options"}]
    assert calls[-1]["stream_options"] == {"include_usage": True}
    assert evidence["status"] == "observed" and evidence["usage"] == "supported"


def test_unnamed_logprobs_refusal_still_measures_output_throughput(monkeypatch):
    from giraffe.runner import run_suite

    async def handler(request):
        if request.method == "GET":
            return httpx.Response(404)
        body = json.loads(request.content)
        if "logprobs" in body:
            return httpx.Response(400, json=UNNAMED_REFUSAL)
        await asyncio.sleep(.1)
        return completion(tokens=False, usage="stream_options" in body)
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    config = RunConfig(targets=[target], checks=["serving"], samples=2, stop_after_errors=1,
                       max_duration_seconds=5, metrics=False)
    report = run_virtual(monkeypatch, run_suite(config))
    serving = next(check for check in report.checks if check.id == "serving")
    assert serving.status != "fail"
    assert summary(report)["metrics"]["output_throughput"]["value"] is not None


@pytest.mark.parametrize("options,state", [({"response_format": {"type": "json_object"}}, "shape_unverified"),
                                           ({"logprobs": False}, "disabled_by_request")])
async def test_auto_logprobs_respect_explicit_options_and_unprobed_request_shapes(monkeypatch, options, state):
    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        return completion()
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        client.observe_token_evidence_probe(await client.execute(client.token_evidence_probe()))
        result = await client.execute(workload().model_copy(update={"options": options}))
    assert not calls[-1].get("logprobs") and result.workload["token_evidence"]["logprobs"] == state


async def test_runtime_discovery_uses_one_route_and_caches_unavailable_result(monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(404)
    mock_http(monkeypatch, handler)
    monkeypatch.setenv("INFERENCE_TOKEN", "secret")
    target = Target(name="test", url="http://runtime/v1", model="model", api_key_env="INFERENCE_TOKEN")
    config = RunConfig(targets=[target], checks=["serving"], metrics=False)
    run = SimpleNamespace(config=config, start=time.monotonic(), deadline=time.monotonic()+5,
                          stop=asyncio.Event(), observations={target.name: {}})
    first = await telemetry.scrape(run, target, "start")
    last = await telemetry.scrape(run, target, "end")
    assert len(calls) == 1 and str(calls[0].url) == "http://runtime/metrics"
    assert "authorization" not in calls[0].headers
    assert first["status"] == last["status"] == "endpoint_absent"
    assert last["attempted"] is False
    row = telemetry.derive_server_metrics({"snapshots": [first, last]})["server_ttft_mean_ms"]
    assert row["value"] is None and "HTTP 404" in row["reason"]
    assert row["details"]["endpoint"] == "http://runtime/metrics"


def test_unknown_runtime_is_detected_only_from_unambiguous_exact_metric_names():
    target = Target(name="test", url="http://runtime", model="model")
    config = RunConfig(targets=[target])
    result = telemetry.parse("vllm:num_requests_running 2\n", target, config)
    assert result["profile"] == "vllm-v1" and result["profile_source"] == "observed exact metric names"
    assert result["samples"][0]["family"] == "running"
    for body in ("my_vllm_num_requests_running 2\n", "vllm:num_requests_running 2\nsglang:num_running_reqs 3\n"):
        result = telemetry.parse(body, target, config)
        assert result["profile"] == "unknown" and result["samples"] == []


async def test_runner_negotiation_is_budgeted_setup_and_optional_failure_does_not_fail_serving(monkeypatch):
    from giraffe.runner import run_suite

    calls = []
    def handler(request):
        calls.append(request)
        if request.method == "GET":
            return httpx.Response(404)
        body = json.loads(request.content)
        if body.get("logprobs"):
            return httpx.Response(400, json={"error": {"param": "logprobs"}})
        return completion(tokens=False)
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    config = RunConfig(targets=[target], checks=["serving"], samples=1, max_requests=6,
                       stop_after_errors=1, max_duration_seconds=5, metrics=False)
    report = await run_suite(config)
    probes = [r for r in report.requests if r.scenario == "performance_evidence_probe"]
    measured = [r for r in report.requests if r.scenario != "performance_evidence_probe"]
    assert len(probes) == 2 and all(not r.check_ids for r in probes)
    assert measured and all(r.valid for r in measured)
    assert len(report.requests) <= config.max_requests
    assert next(check for check in report.checks if check.id == "serving").status != "fail"
    assert report.observations["targets"][target.name]["token_evidence"]["logprobs"] == "rejected"
    probe = next(row for row in report.conditions if row["condition_id"] == "performance_evidence_probe")
    assert probe["status"] == "inconclusive"
    assert "rejected" in probe["reason"] and "logprobs" in probe["reason"]
    assert len([r for r in calls if r.method == "GET" and r.url.path == "/metrics"]) == 1


async def test_saved_probe_is_unavailable_when_rejection_has_no_retry_budget(monkeypatch, tmp_path):
    from giraffe import states
    from giraffe.reporting import write_report
    from giraffe.runner import run_suite

    def handler(request):
        if request.method == "GET":
            return httpx.Response(404)
        if json.loads(request.content).get("logprobs"):
            return httpx.Response(400, json={"error": {"param": "logprobs"}})
        return completion(tokens=False)

    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    config = RunConfig(targets=[target], checks=["serving"], samples=1, max_requests=3,
                       max_duration_seconds=5, metrics=False)
    report = await run_suite(config)
    path = write_report(report, tmp_path)
    saved = json.loads(path.read_text())
    probes = [row for row in saved["requests"] if row["scenario"] == "performance_evidence_probe"]
    assert len(probes) == 1
    assert probes[0]["workload"]["rejected_evidence_field"] == "logprobs"
    evidence = saved["observations"]["targets"][target.name]["token_evidence"]
    assert evidence["status"] == states.TOKEN_EVIDENCE_UNAVAILABLE
    assert evidence["logprobs"] == states.TOKEN_EVIDENCE_REJECTED
    assert evidence["usage"] == states.TOKEN_EVIDENCE_UNVERIFIED
    assert evidence["probe_requests"] == 1
    assert "Endpoint rejected logprobs (HTTP 400)." in evidence["reason"]
    assert "No request budget or preparation time remained" in evidence["reason"]
    assert "retry" in evidence["reason"]
    assert states.TOKEN_EVIDENCE_UNAVAILABLE in states.TOKEN_EVIDENCE_TRANSITIONS[states.TOKEN_EVIDENCE_PROBING]
    measured_evidence = [row["workload"]["token_evidence"] for row in saved["requests"]
                         if "token_evidence" in row["workload"]]
    assert measured_evidence
    assert all(row["status"] == states.TOKEN_EVIDENCE_UNAVAILABLE for row in measured_evidence)
    assert all(row["reason"] == evidence["reason"] for row in measured_evidence)


@pytest.mark.parametrize("exit_path", ["cancelled", "exception", "no_record", "stopped", "deadline", "stopped_response"])
async def test_probe_finalizes_every_interrupted_request_exit(monkeypatch, exit_path):
    from giraffe import states
    from giraffe.runner import _Run, _target

    def endpoint(request):
        if request.method == "GET":
            return httpx.Response(404)
        body = json.loads(request.content)
        if body.get("logprobs"):
            return httpx.Response(400, json={"error": {"param": "logprobs"}})
        if exit_path == "stopped_response" and body.get("max_tokens") == 16:
            return httpx.Response(500)
        return completion()

    mock_http(monkeypatch, endpoint)
    target = Target(name="test", url="http://runtime/v1", model="model")
    config = RunConfig(targets=[target], checks=["serving"], samples=1, max_requests=100,
                       max_duration_seconds=10, metrics=False)
    run = _Run(config, None, None)
    original = run.request
    cancellation = asyncio.CancelledError("probe cancellation")
    clients = []

    async def request(target, client, spec, **kwargs):
        if spec.scenario == "performance_evidence_probe" and "logprobs" not in spec.options:
            clients.append(client)
            if exit_path == "stopped_response":
                record = await original(target, client, spec, **kwargs)
                run.stop.set()
                return record
            if exit_path == "cancelled":
                raise cancellation
            if exit_path == "exception":
                raise RuntimeError("private exception details")
            if exit_path == "stopped":
                run.stop.set()
            if exit_path == "deadline":
                run.deadline = time.monotonic()
            return None
        return await original(target, client, spec, **kwargs)

    monkeypatch.setattr(run, "request", request)
    if exit_path == "cancelled":
        with pytest.raises(asyncio.CancelledError) as caught:
            await _target(run, target, {})
        assert caught.value is cancellation
    else:
        await _target(run, target, {})
    evidence = run.observations[target.name]["token_evidence"]
    assert evidence == clients[0].token_evidence
    assert evidence["status"] == states.TOKEN_EVIDENCE_UNAVAILABLE
    assert evidence["probe_requests"] == clients[0]._evidence_probe_attempts == (2 if exit_path == "stopped_response" else 1)
    assert evidence["logprobs"] == states.TOKEN_EVIDENCE_REJECTED
    assert evidence["usage"] == states.TOKEN_EVIDENCE_UNVERIFIED
    assert "Endpoint rejected logprobs (HTTP 400)." in evidence["reason"]
    assert "budget" not in evidence["reason"].lower()
    expected = {"cancelled": states.STOP_RUN_CANCELLED, "exception": "RuntimeError",
                "no_record": "did not complete", "stopped": states.STOP_CANCELLED_BY_USER,
                "deadline": states.STOP_MAX_DURATION, "stopped_response": states.STOP_CANCELLED_BY_USER}[exit_path]
    assert expected in evidence["reason"]
    assert "private exception details" not in evidence["reason"]
    condition = run.conditions[target.name, "performance_evidence_probe"]
    assert condition["status"] == "finished" and condition["condition_verdict"] == "inconclusive"
    assert condition["reason"] == evidence["reason"]
    preparation = run.observations[target.name]["preparations"]["performance_evidence_probe"]
    assert preparation["status"] == "unavailable" and preparation["reason"] == evidence["reason"]
    assert clients[0].token_evidence_probe() is None


def test_building_probe_does_not_count_an_unsent_request():
    target = Target(name="test", url="http://runtime/v1", model="model")
    client = LLMClient(target, RunConfig(targets=[target]))
    assert client.token_evidence_probe() is not None
    assert client._evidence_probe_attempts == 0
    evidence = client.finish_token_evidence_probe("Stopped before dispatch.")
    assert evidence["status"] == "unavailable" and evidence["probe_requests"] == 0


@pytest.mark.parametrize(("tokens", "usage", "status", "diagnostic"), [
    (False, False, "inconclusive", "usage.prompt_tokens and usage.completion_tokens"),
    (True, {"prompt_tokens": 8}, "inconclusive", "usage.completion_tokens"),
    (False, True, "inconclusive", "logprobs.content"),
    (True, True, "passed", "Returned streamed token boundaries and both usage counts"),
])
async def test_saved_probe_condition_explains_streamed_evidence(monkeypatch, tmp_path, capsys, tokens, usage, status, diagnostic):
    from giraffe.reporting import write_report
    from giraffe.runner import run_suite

    mock_http(monkeypatch, lambda request: httpx.Response(404) if request.method == "GET"
              else completion(tokens=tokens, usage=usage))
    target = Target(name="test", url="http://runtime/v1", model="model")
    config = RunConfig(targets=[target], checks=["serving"], samples=1, max_requests=6,
                       max_duration_seconds=5, metrics=False)
    events = []
    report = await run_suite(config, progress=events.append)
    path = write_report(report, tmp_path)
    saved = json.loads(path.read_text())
    probe = next(row for row in saved["conditions"] if row["condition_id"] == "performance_evidence_probe")
    warm = next(row for row in saved["conditions"] if row["condition_id"] == "warm")
    assert probe["status"] == status
    assert probe["reason"] and diagnostic in probe["reason"]
    assert probe["reasons"] == [probe["reason"]]
    assert "streamed" in probe["condition"]["purpose"]
    assert warm["condition"]["purpose"] != probe["condition"]["purpose"]
    assert probe["started"] == probe["completed"] == 1
    assert probe["request_statuses"] == {"unscored": 1}

    finished = next(event["condition_summary"] for event in events
                    if event["event"] == "condition_finished" and event["scenario"] == "performance_evidence_probe")
    assert finished["aggregate_status"] == status and finished["reason"] == probe["reason"]
    preparation = saved["observations"]["targets"]["test"]["preparations"]["performance_evidence_probe"]
    assert preparation["status"] == ("completed" if status == "passed" else "unavailable")
    assert preparation["step"] == "Streamed token and usage support"
    assert probe["condition"]["label"] == "Streamed token and usage support"
    assert probe["condition"]["parameters"]["concurrency"] == 1
    assert probe["condition"]["parameters"]["same_prompt"] is True
    assert probe["concurrency_description"] == "1 at once"
    running = next(event["preparation"] for event in events if event.get("preparation", {}).get("status") == "running"
                   and event.get("scenario") == "performance_evidence_probe")
    assert running["step"] == "Checking streamed token and usage support"
    from giraffe.cli import _print_result
    _print_result(report, path, None, {})
    printed = " ".join(capsys.readouterr().out.split())
    # The terminal shows the measurement only when it is unavailable, as the run page does.
    assert ("Optional measurements unavailable" in printed) == (status != "passed")
    assert (f'Streamed token and usage support: {probe["reason"]}' in printed) == (status != "passed")
    _print_result(report, path, None, {}, quiet=True)
    assert "streamed token and usage support" not in capsys.readouterr().out


@pytest.mark.parametrize("timeout", [.04, 8])
def test_probe_uses_configured_request_timeout(timeout):
    target = Target(name="test", url="http://runtime/v1", model="model")
    client = LLMClient(target, RunConfig(targets=[target], request_timeout_seconds=timeout))
    assert client.token_evidence_probe().request_timeout_seconds == timeout


async def test_runner_accepts_probe_content_after_five_seconds(monkeypatch):
    from giraffe.runner import run_suite

    class SlowContent(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(5.2)
            yield completion().content

    def handler(request):
        if request.method == "GET":
            return httpx.Response(404)
        if json.loads(request.content).get("max_tokens") == 16:
            return httpx.Response(200, stream=SlowContent(), headers={"content-type": "text/event-stream"})
        return completion()

    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    config = RunConfig(targets=[target], checks=["serving"], samples=1, max_requests=6,
                       request_timeout_seconds=8, max_duration_seconds=12, metrics=False)
    report = await run_suite(config)
    probes = [r for r in report.requests if r.scenario == "performance_evidence_probe"]
    assert len(probes) == 1
    assert probes[0].status == "completed" and probes[0].first_token_ms >= 5000
    assert probes[0].check_ids == [] and probes[0].workload["role"] == "setup"
    evidence = report.observations["targets"][target.name]["token_evidence"]
    assert evidence["status"] == "observed"
    assert evidence["logprobs"] == evidence["usage"] == "supported"
    assert all(r.valid for r in report.requests if r not in probes)


async def test_probe_rejection_retries_share_one_timeout_budget(monkeypatch):
    from giraffe.runner import run_suite

    probes = []

    async def handler(request):
        if request.method == "GET":
            return httpx.Response(404)
        body = json.loads(request.content)
        if body.get("max_tokens") == 16:
            probes.append(body)
            if body.get("logprobs"):
                await asyncio.sleep(.1)
                return httpx.Response(400, json={"error": {"param": "logprobs"}})
            await asyncio.sleep(.3)
        return completion()

    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    config = RunConfig(targets=[target], checks=["serving"], samples=1, max_requests=6,
                       request_timeout_seconds=.3, max_duration_seconds=5, metrics=False)
    report = await run_suite(config)
    records = [r for r in report.requests if r.scenario == "performance_evidence_probe"]
    assert len(probes) == len(records) == 2
    assert records[1].request_timeout_seconds < .25
    assert records[1].status == "timeout"
    evidence = report.observations["targets"][target.name]["token_evidence"]
    assert evidence["status"] == "unavailable" and evidence["usage"] == "unverified"
    probe = next(row for row in report.conditions if row["condition_id"] == "performance_evidence_probe")
    assert probe["status"] == "inconclusive" and "did not complete" in probe["reason"]
    assert all(r.valid for r in report.requests if r not in records)


async def test_probe_cannot_exceed_overall_run_deadline(monkeypatch):
    from giraffe.runner import run_suite

    async def handler(request):
        if request.method == "GET":
            return httpx.Response(404)
        if json.loads(request.content).get("max_tokens") == 16:
            await asyncio.sleep(2)
        return completion()

    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    config = RunConfig(targets=[target], checks=["serving"], samples=1, max_requests=6,
                       request_timeout_seconds=8, max_duration_seconds=.5, metrics=False)
    started = time.monotonic()
    report = await run_suite(config)
    assert time.monotonic() - started < 2
    probes = [r for r in report.requests if r.scenario == "performance_evidence_probe"]
    assert len(probes) == 1 and not probes[0].valid
    assert probes[0].request_timeout_seconds <= .5
    assert report.observations["targets"][target.name]["token_evidence"]["status"] == "unavailable"


async def test_effective_request_deadline_is_recorded_and_cancel_payload_is_not_persisted(monkeypatch):
    async def handler(request):
        await asyncio.sleep(.2)
        return completion()
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime", model="model")
    async with LLMClient(target, RunConfig(targets=[target], request_timeout_seconds=1)) as client:
        result = await client.execute(workload().model_copy(update={"request_timeout_seconds": .02}))
        assert result.termination_reason == "request_deadline"
        assert result.request_timeout_seconds == result.termination_limit_seconds == .02
        task = asyncio.create_task(client.execute(workload()))
        await asyncio.sleep(.01)
        task.cancel("SECRET")
        cancelled = await task
        assert cancelled.termination_reason == "external_cancellation"
        assert "SECRET" not in json.dumps(cancelled.model_dump())


async def test_runner_outer_deadline_preserves_effective_request_timeout(monkeypatch):
    from giraffe.conditions import request_result_text
    from giraffe.runner import _Run

    async def handler(request):
        await asyncio.sleep(.2)
        return completion()
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime", model="model")
    config = RunConfig(targets=[target], checks=["serving"], request_timeout_seconds=.02,
                       max_duration_seconds=2)
    run = _Run(config, None, None)
    request = workload().model_copy(update={"scenario": "warm", "check_ids": ["serving"]})
    async with LLMClient(target, config) as client:
        record = await run.request(target, client, request)
    assert record.status == "timeout"
    assert record.termination_reason in {"request_timeout", "request_deadline"}
    assert record.termination_limit_seconds == record.request_timeout_seconds == .02
    assert request_result_text(record.model_dump()) == "Request timeout (0.02 s)"


@pytest.mark.parametrize("timer", ["readiness", "transport_read"])
async def test_longer_phase_deadline_does_not_replace_actual_timeout_reason(monkeypatch, timer):
    from giraffe.conditions import request_result_text
    from giraffe.runner import _Run

    async def handler(request):
        if timer == "transport_read":
            raise httpx.ReadTimeout("private transport details")
        await asyncio.sleep(.2)
        return completion()
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime", model="model")
    config = RunConfig(targets=[target], checks=["serving"], request_timeout_seconds=.02,
                       max_duration_seconds=2)
    run = _Run(config, None, None)
    request = workload().model_copy(update={"scenario": "readiness", "check_ids": ["serving"]})
    async with LLMClient(target, config) as client:
        record = await run.request(target, client, request, deadline_override=time.monotonic() + .5)
    assert record.status == "timeout"
    if timer == "transport_read":
        assert record.termination_reason == "read_timeout"
        assert request_result_text(record.model_dump()) == "Response read timeout"
    else:
        assert record.termination_reason in {"request_timeout", "request_deadline"}
        assert request_result_text(record.model_dump()) == "Request timeout (0.02 s)"


async def test_optional_probes_preserve_exact_planned_workload_budget(monkeypatch):
    from giraffe.planning import request_plan
    from giraffe.runner import run_suite

    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(404) if request.method == "GET" else completion()
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime", model="model")
    config = RunConfig(targets=[target], checks=["first_output"], samples=6, max_requests=7)
    assert request_plan(config)["required_request_limit"] == 7
    report = await run_suite(config)
    assert len(report.requests) == report.observations["request_counts"]["budget_counted"] == 7
    assert [r.scenario for r in report.requests] == ["initial", *(["warm"] * 6)]
    assert all(r.valid for r in report.requests)
    assert len([r for r in calls if r.method == "POST"]) == 7


def test_connection_timeout_retains_transport_failure_accounting_and_exact_label():
    from giraffe.conditions import request_result_text, request_status

    record = {"status": "failed", "termination_reason": "connect_timeout", "termination_limit_seconds": 10}
    assert request_status(record) == "failed"
    assert request_result_text(record) == "Connection timeout (10 s)"


async def test_probe_reaches_reasoning_after_hidden_first_token_and_enables_logprobs(monkeypatch):
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) > 1:
            return completion()
        delta = {} if body["max_tokens"] == 1 else {"reasoning_content": "Thinking"}
        choice = {"delta": delta, "finish_reason": "length"}
        if delta:
            choice["logprobs"] = {"content": [{"token": "Thinking", "logprob": -0.1}]}
        data = {"choices": [choice], "usage": {"completion_tokens": body["max_tokens"]}}
        return httpx.Response(200, text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n",
                              headers={"content-type": "text/event-stream"})

    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        probe = client.token_evidence_probe()
        record = await client.execute(probe)
        evidence = client.observe_token_evidence_probe(record)
        assert evidence["logprobs"] == "supported"
        assert 1 < probe.max_tokens <= 16
        assert not record.valid and record.output_tokens is None
        assert client.token_evidence_probe() is None
        await client.execute(workload())
    assert len(calls) == 2 and calls[-1]["logprobs"] is True


@pytest.mark.parametrize("usage", [{"prompt_tokens": 8}, {"completion_tokens": 1}])
async def test_partial_usage_remains_requested_for_measured_traffic(monkeypatch, usage):
    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        return completion(usage=usage)
    mock_http(monkeypatch, handler)
    target = Target(name="test", url="http://runtime/v1", model="model")
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        evidence = client.observe_token_evidence_probe(await client.execute(client.token_evidence_probe()))
        assert evidence["usage"] == "partial"
        result = await client.execute(workload())
    assert result.workload["token_evidence"]["usage"] == "partial"
    assert calls[-1]["stream_options"] == {"include_usage": True}


async def test_nonstreamed_run_has_no_probe_summary(monkeypatch, tmp_path, capsys):
    from giraffe.cli import _print_result
    from giraffe.reporting import write_report
    from giraffe.runner import run_suite
    mock_http(monkeypatch, lambda request: httpx.Response(404) if request.method == "GET" else httpx.Response(
        200, json={"choices": [{"message": {"content": "1"}, "finish_reason": "stop"}]}))
    target = Target(name="test", url="http://runtime/v1", model="model")
    report = await run_suite(RunConfig(targets=[target], checks=["serving"], samples=1,
                                      max_requests=6, max_duration_seconds=5, metrics=False, stream=False))
    path = write_report(report, tmp_path)
    _print_result(report, path, None, {})
    output = capsys.readouterr().out
    assert output.startswith(report.overall.upper())  # The block was printed.
    assert "treamed token and usage support" not in output
    saved = json.loads(path.read_text())
    assert not [row for row in saved["conditions"] if row["condition_id"] == "performance_evidence_probe"]
