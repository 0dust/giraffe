"""Qualified prompt processing timing survives ordinary saved-question requests."""

import json

import httpx
import pytest

from giraffe import states
from giraffe.cli import load_report
from giraffe.client import LLMClient
from giraffe.reporting import write_report
from giraffe.runner import _Run, record_sink, run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_client import event, setup_client, spec
from tests.test_prefill import LLAMACPP, OLLAMA, lengths, plan, runs
from tests.test_workloads import config
from tests.virtual_clock import run_virtual


TIMINGS = {"prompt_ms": 2.5, "prompt_n": 45, "cache_n": 15}
MEASUREMENTS = {
    "source": "llamacpp.timings",
    "scope": "per_request",
    "duration_ms": 2.5,
    "processed_tokens": 45,
    "cached_tokens": 15,
}
PACK = {"version": 1, "cases": [{
    "fixture_id": "one", "messages": [{"role": "user", "content": "Copy exactly: OK"}],
    "scorer": "exact", "expected": "OK",
}]}


@pytest.mark.parametrize("stream", [True, False])
def test_saved_question_records_qualified_prefill(monkeypatch, tmp_path, stream):
    progress, journal = [], []

    async def replay():
        with SimEndpoint(completion_metadata={"system_fingerprint": "b123-abc", "timings": TIMINGS}) as endpoint:
            token = record_sink.set(lambda request: journal.append(request.model_dump(mode="json")))
            try:
                return await run_suite(config(
                    endpoint, checks=["correctness"], request_source="request_pack",
                    request_pack=PACK, default_concurrency=2, retention="none", stream=stream,
                ), progress=progress.append)
            finally:
                record_sink.reset(token)

    report_path = write_report(run_virtual(monkeypatch, replay()), tmp_path)
    report = load_report(report_path)
    record, = [r for r in report.requests if r.scenario == "pack_control"]
    assert record.score is True
    assert record.model_dump().get("prefill") == MEASUREMENTS
    live = {e["request"]["id"]: e["request"] for e in progress if e["event"] == "request_completed"}
    saved = {r["id"]: r for r in journal}
    for request in report.requests:
        if request.scenario in states.SETUP_PROBE_SCENARIOS:
            assert "prefill" not in live[request.id] and "prefill" not in saved[request.id]
        else:
            assert live[request.id]["prefill"] == saved[request.id]["prefill"] == MEASUREMENTS
    assert sorted((r.workload["request_index"], r.workload["concurrency"])
                  for r in report.requests if r.scenario == "pack_loaded") == [(0, 2), (1, 2)]
    assert "b123-abc" not in report_path.read_text()
    assert "b123-abc" not in json.dumps(progress + journal)


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_prefill_trailer_preserves_generation_finishing_read(monkeypatch, status):
    trailer = ("data: " + json.dumps({
        "choices": [], "system_fingerprint": "b123-abc", "timings": TIMINGS,
    }) + "\n\n").encode()
    if status == "cancelled":
        reads = [trailer, event("42")]
        cancel_after_chunks = 1
    else:
        # The read containing finish_reason has two generated chunks. The
        # subsequent timing trailer and sentinel each have their own read.
        reads = [event("4"), event("2") + event("!", finish="stop"), trailer]
        if status == "completed":
            reads.append(b"data: [DONE]\n\n")
        cancel_after_chunks = 5

    async def replay():
        client, _, calls = setup_client(monkeypatch, reads)
        run = _Run(client.config, None, None)
        async with client:
            request = await run.request(client.target, client, spec(cancel_after_chunks=cancel_after_chunks))
        assert len(calls) == 1
        return request

    request = run_virtual(monkeypatch, replay())
    assert request.status == status and request.http_status == 200
    if status == "completed":
        assert request.generation_chunks == 3 and request.final_read_generation_chunks == 2
        assert request.prefill.measurements() == MEASUREMENTS
    else:
        assert request.prefill is None


@pytest.mark.parametrize(("build", "profile", "engine", "initial", "qualified"), [
    ("b123-abc", "unknown", None, None, True),
    (None, "llamacpp", None, None, True),
    ("fp_other", "llamacpp", None, None, True),
    ("b123-abc", "vllm", None, None, False),
    ("b123-abc", "llamacpp", "vllm", None, False),
    ("b123-abc", "llamacpp", None, "b321-def", False),
    ("b123-abc", "llamacpp", None, "fp_ollama", False),
    ("fp_ollama", "llamacpp", None, None, False),
    ("fp_ollama", "ollama", None, None, False),
    ("fp_other", "unknown", None, None, False),
    ("b123-abc!", "unknown", None, None, False),
])
def test_only_qualified_engine_metadata_is_kept(monkeypatch, build, profile, engine, initial, qualified):
    async def replay():
        with SimEndpoint(
            completion_metadata={"system_fingerprint": build, "timings": TIMINGS},
            initial_completion_metadata={"system_fingerprint": initial},
        ) as endpoint:
            cfg = config(endpoint)
            cfg.targets[0].metrics_profile = profile
            if engine is not None:
                cfg.targets[0].deployment.runtime["engine"] = engine
            return await run_suite(cfg)

    report = run_virtual(monkeypatch, replay())
    assert report.requests and all(r.valid for r in report.requests)
    ordinary = [r for r in report.requests if r.scenario not in states.SETUP_PROBE_SCENARIOS]
    assert ordinary and all((r.prefill is not None) is qualified for r in ordinary)


@pytest.mark.parametrize(("timings", "profile", "measured"), [
    (OLLAMA, "ollama", 3), (OLLAMA, "llamacpp", 0), (LLAMACPP, "ollama", 0),
])
def test_dedicated_rate_requires_the_declared_engine(monkeypatch, local_tokenizer, timings, profile, measured):
    report, = runs(monkeypatch, plan(timings=timings, settings={"input_tokens": [1024]},
                                     target={"metrics_profile": profile}, stream=True))
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert (cold["n"], cold["first_output_n"]) == (measured, 3)
    assert cold["excluded"] == ({} if measured else {"no_engine_timing": 3})


@pytest.mark.parametrize("duration", [False, "2.5", 0, -2, 10**400, float("inf"), float("nan")])
def test_bad_duration_keeps_correct_answers_and_omits_timing(monkeypatch, duration):
    async def replay():
        with SimEndpoint(completion_metadata={
            "system_fingerprint": "b123-abc", "timings": TIMINGS | {"prompt_ms": duration},
        }) as endpoint:
            return await run_suite(config(endpoint, checks=["correctness"],
                                          request_source="request_pack", request_pack=PACK))

    report = run_virtual(monkeypatch, replay())
    requests = [r for r in report.requests if r.fixture_id == "pack:one"]
    assert requests and all(r.score is True and r.prefill is None for r in requests)


@pytest.mark.parametrize("malformed", [
    {"duration_ms": False}, {"duration_ms": "2.5"}, {"duration_ms": -2},
    {"source": "unsupported"}, {"scope": "window"}, {"scope": None},
])
def test_malformed_saved_optional_timing_keeps_the_report_readable(tmp_path, malformed):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({
        "schema_version": "8", "run_id": "run", "started_at": "now", "finished_at": "now",
        "overall": "pass", "manifest": {}, "requests": [{
            "id": "one", "target": "local", "fixture_id": "pack:one", "scenario": "pack_control",
            "started_at": "now", "status": "completed", "http_status": 200, "check_ids": ["correctness"],
            "score": True, "prefill": MEASUREMENTS | malformed,
        }],
    }))
    request, = load_report(path).requests
    assert request.score is True
    assert request.prefill is None


@pytest.mark.parametrize("counts", [
    {"prompt_n": None, "cache_n": False},
    {"prompt_n": 2**53, "cache_n": 10**400},
    {"prompt_n": "45", "cache_n": 15.0},
])
def test_untrusted_optional_counts_do_not_remove_valid_duration(monkeypatch, counts):
    async def replay():
        with SimEndpoint(completion_metadata={
            "system_fingerprint": "b123-abc", "timings": TIMINGS | counts,
        }) as endpoint:
            return await run_suite(config(endpoint))

    report = run_virtual(monkeypatch, replay())
    ordinary = [r for r in report.requests if r.scenario not in states.SETUP_PROBE_SCENARIOS]
    assert ordinary
    for request in ordinary:
        assert request.prefill.measurements() == MEASUREMENTS | {"processed_tokens": None, "cached_tokens": None}


def test_mixed_checks_send_and_score_the_same_requests(monkeypatch):
    async def replay(metadata):
        with SimEndpoint(completion_metadata=metadata) as endpoint:
            cfg = config(endpoint, checks=["access", "serving", "first_output", "correctness"], samples=2,
                         retention="none", default_concurrency=2, request_source="request_pack", request_pack=PACK)
            report = await run_suite(cfg)
            return report, endpoint.requests

    async def pair():
        return await replay({}), await replay({"system_fingerprint": "b123-abc", "timings": TIMINGS})

    (before, previous_calls), (after, current_calls) = run_virtual(monkeypatch, pair())
    assert current_calls == previous_calls
    assert before.overall == after.overall
    assert before.observations["request_counts"] == after.observations["request_counts"]

    def evidence(report):
        ids = {r.id: index for index, r in enumerate(report.requests)}
        return [(c.id, c.status, c.reasons, [ids[record_id] for record_id in c.evidence_ids])
                for c in report.checks]

    assert evidence(after) == evidence(before)
    assert [(r.status, r.score) for r in after.requests] == [(r.status, r.score) for r in before.requests]
    assert all((r.prefill is not None) == (r.scenario not in states.SETUP_PROBE_SCENARIOS)
               for r in after.requests)


def test_identity_request_does_not_collect_prefill_metadata(monkeypatch):
    monkeypatch.setattr("giraffe.identities.identity_headers",
                        lambda target, identity: {"Authorization": "Bearer test-identity"})

    async def replay():
        with SimEndpoint(completion_metadata={"system_fingerprint": "b123-abc", "timings": TIMINGS}) as endpoint:
            cfg = config(endpoint, stream=False)
            async with LLMClient(cfg.targets[0], cfg) as client:
                return await client.execute(spec(identity="test"))

    record = run_virtual(monkeypatch, replay())
    assert record.status == "completed" and record.valid
    assert record._prefill_candidate is None


@pytest.mark.parametrize("changes", [
    {"status": "failed"}, {"http_status": 503}, {"http_status": None},
    {"identity": "probe"}, {"scenario": states.SETUP_PROBE_READINESS},
])
def test_saved_timing_on_an_ineligible_request_is_unavailable(tmp_path, changes):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({
        "schema_version": "8", "run_id": "run", "started_at": "now", "finished_at": "now",
        "overall": "pass", "manifest": {}, "requests": [{
            "id": "one", "target": "local", "fixture_id": "pack:one", "scenario": "pack_control",
            "started_at": "now", "status": "completed", "http_status": 200, "check_ids": ["correctness"],
            "prefill": MEASUREMENTS,
        } | changes],
    }))
    request, = load_report(path).requests
    assert request.prefill is None


@pytest.mark.parametrize(("profile", "fingerprints", "qualified"), [
    ("unknown", ("fp_ollama", "b123-abc"), (False, True)),
    ("unknown", ("b123-abc", "fp_ollama"), (True, False)),
    ("llamacpp", ("fp_ollama", "b123-abc"), (False, True)),
    ("llamacpp", ("fp_ollama", None), (False, False)),
])
def test_multiplexed_targets_qualify_the_current_response(monkeypatch, profile, fingerprints, qualified):
    pack = {"version": 1, "cases": [{
        "fixture_id": f"q{index}", "messages": [{"role": "user", "content": f"Reply {index}"}],
        "scorer": "exact", "expected": str(index),
    } for index in range(len(fingerprints))]}

    def respond(request):
        if request.method != "POST":
            return httpx.Response(404)
        prompt = json.loads(request.content)["messages"][-1]["content"]
        index = int(prompt.rsplit(maxsplit=1)[-1])
        return httpx.Response(200, json={
            "system_fingerprint": fingerprints[index], "timings": TIMINGS,
            "choices": [{"message": {"content": str(index)}, "finish_reason": "stop"}],
        })

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        transport=httpx.MockTransport(respond), **kw))

    async def replay():
        with SimEndpoint() as endpoint:
            cfg = config(endpoint, checks=["correctness"], request_source="request_pack",
                         request_pack=pack, stream=False, default_concurrency=1)
            cfg.targets[0].metrics_profile = profile
            return await run_suite(cfg)

    report = run_virtual(monkeypatch, replay())
    controls = [r for r in report.requests if r.scenario == "pack_control"]
    assert [r.fixture_id for r in controls] == ["pack:q0", "pack:q1"]
    assert [r.score for r in controls] == [True, True]
    assert tuple(r.prefill is not None for r in controls) == qualified
