"""Generated question versions preserve stable task content and size targets."""

import asyncio
import json

import httpx
import pytest

from giraffe import concurrent_load, question_identity, workloads
from giraffe.baselines import baseline_directory, save_named_baseline
from giraffe.client import LLMClient
from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.fixtures import score_response
from giraffe.models import EvaluationEvidence, LoadTestSettings, RequestRecord, RunConfig, RunReport
from giraffe.question_identity import finalize_question_version, validated_question_version
from giraffe.reporting import write_report
from giraffe.runner import record_sink, run_suite
from tests.test_client import event
from tests.virtual_clock import run_virtual


def _scored_record(spec):
    record = RequestRecord(
        id="generated", target="local", fixture_id=spec.fixture_id, scenario=spec.scenario,
        check_ids=spec.check_ids, started_at="2026-10-04T10:00:00Z",
        status="completed", valid=True, output=spec.expected,
    )
    return score_response(spec, record)


def _version(spec):
    return validated_question_version(finalize_question_version(_scored_record(spec)))


def test_generated_load_versions_exclude_nonce_and_padding_but_keep_task_and_target(monkeypatch):
    settings = LoadTestSettings()

    def build(filler, nonce, shape="short_short"):
        return concurrent_load.make_spec(settings, shape, "load", {}, filler, nonce=nonce)

    original = build(200, "a" * 32)
    reprepared = build(250, "b" * 32)
    assert original.messages != reprepared.messages
    version = _version(original)
    assert version
    assert _version(reprepared) == version
    assert _version(build(200, "a" * 32, shape="short_long")) != version

    settings.profile.short.input_tokens += 1
    assert _version(build(200, "a" * 32)) != version
    settings.profile.short.input_tokens -= 1

    monkeypatch.setattr(concurrent_load, "_LOAD_SHORT", "What is the box label? Reply with the label only.")
    assert _version(build(200, "a" * 32)) != version


@pytest.mark.parametrize("fragment, replacement", [
    ("_NONCE", "Other {nonce}\n"),
    ("_LOAD_FILLER", "The team reviewed the revised delivery notes. "),
    ("_PREFIX_NONCE", "{nonce} "),
])
def test_generated_versions_include_static_prompt_templates(monkeypatch, fragment, replacement):
    module = workloads if fragment == "_PREFIX_NONCE" else concurrent_load
    config = RunConfig(
        targets=[{"name": "local", "url": "http://localhost", "model": "test"}],
        checks=["prefix"], prefix={"prefix_chars": 128, "repeats": 2},
    )

    def versions():
        if module is workloads:
            return [_version(spec) for spec in workloads.prefix_requests(config, nonce=lambda: "a" * 32)
                    if spec.scenario in {"prefix_shared", "prefix_independent"}]
        return [_version(concurrent_load.make_spec(config.load_test, "short_short", "load", {}, 200,
                                                   nonce="a" * 32))]

    baseline = versions()
    monkeypatch.setattr(module, fragment, replacement)
    changed = versions()
    assert baseline and all(baseline) and all(changed)
    assert all(before != after for before, after in zip(baseline, changed, strict=True))


@pytest.mark.parametrize("truncation", ["absent", "active", "removed"])
@pytest.mark.parametrize("stream", [False, True])
def test_generated_padding_requires_exact_messages_with_effective_truncation(monkeypatch, truncation, stream):
    payloads = []

    def reply(request):
        payloads.append(json.loads(request.content))
        if stream:
            return httpx.Response(200, content=event("K7P4", finish="stop") + b"data: [DONE]\n\n")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "K7P4"}, "finish_reason": "stop"}],
        })

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(
        transport=httpx.MockTransport(reply), **kwargs,
    ))
    config = RunConfig(
        targets=[{"name": "local", "url": "http://localhost", "model": "test"}],
        stream=stream, request_options={} if truncation == "absent" else {"truncate_prompt_tokens": 4},
    )
    async def scenario():
        versions = []
        async with LLMClient(config.targets[0], config) as client:
            for filler_chars in (200, 250):
                spec = concurrent_load.make_spec(
                    config.load_test, "short_short", "load", {}, filler_chars, nonce="a" * 32,
                )
                if truncation == "removed":
                    spec.options["truncate_prompt_tokens"] = None
                record = score_response(spec, await client.execute(spec))
                assert record.valid and record.score is True
                versions.append(validated_question_version(finalize_question_version(record)))
        return versions

    versions = run_virtual(monkeypatch, scenario())
    before, after = payloads
    assert before["messages"] != after["messages"]
    for payload in payloads:
        if truncation == "active":
            assert payload["truncate_prompt_tokens"] == 4
        else:
            assert "truncate_prompt_tokens" not in payload
    assert all(versions)
    assert (versions[0] == versions[1]) is (truncation != "active")


def test_generated_prefix_versions_keep_trials_roles_and_prefix_size():
    config = RunConfig(
        targets=[{"name": "local", "url": "http://localhost", "model": "test"}],
        checks=["prefix"], prefix={"prefix_chars": 128, "repeats": 2, "history_turns": 2},
    )
    before = list(workloads.prefix_requests(config, nonce=lambda: "a" * 32))[:4]
    repeated = list(workloads.prefix_requests(config, nonce=lambda: "b" * 32))[:4]
    versions = [_version(spec) for spec in before]
    assert all(versions)
    assert len(set(versions)) == 4
    assert [spec.messages for spec in before] != [spec.messages for spec in repeated]
    assert [_version(spec) for spec in repeated] == versions

    config.prefix.prefix_chars = 256
    resized = list(workloads.prefix_requests(config, nonce=lambda: "a" * 32))[:4]
    assert all(_version(spec) != version for spec, version in zip(resized, versions))


@pytest.mark.parametrize("damage", ["question_input", "question_version", "messages", "expected"])
def test_saved_generated_identity_rejects_changed_evidence(damage):
    settings = LoadTestSettings()
    first = concurrent_load.make_spec(settings, "short_short", "load", {}, 200)
    second = concurrent_load.make_spec(settings, "short_long", "load", {}, 200)
    original = finalize_question_version(_scored_record(first))
    replacement = finalize_question_version(_scored_record(second))
    assert validated_question_version(original) and validated_question_version(replacement)

    if damage == "messages":
        original.evaluation.messages[0]["content"] += " Revised instruction."
    elif damage == "expected":
        original.evaluation.expected = "different answer"
    else:
        setattr(original, damage, getattr(replacement, damage))
    assert validated_question_version(original) is None


def test_generated_binding_rejects_changed_input():
    spec = concurrent_load.make_spec(LoadTestSettings(), "short_short", "load", {}, 200)
    version = _version(spec)
    spec.messages[0]["content"] += " Revised instruction."
    assert _version(spec) != version
    record = finalize_question_version(_scored_record(spec))
    assert record.question_version and record.question_input is None


@pytest.mark.parametrize("cancel", [False, True])
def test_suite_finalizes_question_identity_after_last_measured_request(monkeypatch, cancel):
    active = 0
    digest_calls = []
    scored = []
    digest = question_identity._digest
    original_enter, original_exit = LLMClient.__aenter__, LLMClient.__aexit__

    async def client_enter(client):
        nonlocal active
        active += 1
        return await original_enter(client)

    async def client_exit(client, *args):
        nonlocal active
        try:
            return await original_exit(client, *args)
        finally:
            active -= 1

    def guarded_digest(version, payload):
        digest_calls.append((version, active))
        assert active == 0
        return digest(version, payload)

    def reply(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "K7P4"}, "finish_reason": "stop"}],
        })

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(
        transport=httpx.MockTransport(reply), **kwargs,
    ))
    monkeypatch.setattr(LLMClient, "__aenter__", client_enter)
    monkeypatch.setattr(LLMClient, "__aexit__", client_exit)
    monkeypatch.setattr(question_identity, "_digest", guarded_digest)
    config = RunConfig(
        targets=[{"name": "local", "url": "http://localhost", "model": "test"}],
        checks=["prefix"], stream=False, context_limit=32768,
        prefix={"prefix_chars": 65536, "repeats": 2, "history_turns": 2},
    )

    async def scenario():
        def finished(record):
            if record.scenario == "prefix_shared":
                scored.append(record.question_version)
                if cancel:
                    task.cancel()

        token = record_sink.set(finished)
        try:
            task = asyncio.create_task(run_suite(config))
            if cancel:
                with pytest.raises(asyncio.CancelledError) as interrupted:
                    await task
                return interrupted.value.giraffe_report
            return await task
        finally:
            record_sink.reset(token)

    report = run_virtual(monkeypatch, scenario())
    assert scored and all(version is None for version in scored)
    assert digest_calls and all(open_clients == 0 for _, open_clients in digest_calls)
    prefix = [record for record in report.requests if record.scenario == "prefix_shared"]
    assert prefix and all(validated_question_version(record) for record in prefix)


def test_journal_recovers_generated_observation_without_a_finalized_question_version(tmp_path, monkeypatch):
    spec = concurrent_load.make_spec(LoadTestSettings(), "short_short", "load", {}, 65536)
    original = _scored_record(spec)
    assert _version(spec)

    def unexpected_digest(*args):
        pytest.fail("Journal recovery must not finalize an unfinished question identity")

    monkeypatch.setattr(question_identity, "_digest", unexpected_digest)
    writer = EvidenceWriter(tmp_path)
    writer.record_finished(original)
    writer.close()

    recovered = recover_evidence(tmp_path, {})
    [record] = recovered.requests
    assert recovered.observations["interrupted"] is True
    assert recovered.observations["request_counts"]["saved_observations"] == 1
    assert "grading_versions" not in recovered.manifest
    assert recovered.checks and all(check.status == "inconclusive" for check in recovered.checks)
    assert record.id == original.id
    assert record.valid and record.score is True
    assert validated_question_version(record) is None


@pytest.mark.parametrize("policy", ["none", "failures", "all"])
@pytest.mark.parametrize(("check_ids", "scenario", "workload", "live"), [
    (["multi_user"], "multi_user_1_measurement", {"mode": "live", "session_id": "one"}, True),
    (["multi_user"], "session_live_turn1", {"mode": "live", "session_id": "one"}, True),
    ([], "session_live_turn1", {"mode": "live", "session_id": "one"}, True),
    ([], "multi_user_1_measurement", {"profile": "conversation:default"}, True),
    (["multi_user"], "multi_user_1_measurement", {"mode": "fixed", "session_id": "one"}, False),
    (["sessions"], "session_live_turn1", {"mode": "live", "session_id": "one"}, False),
    (["correctness"], "custom", {"mode": "live", "session_id": "one"}, False),
])
def test_live_user_replies_follow_retention_in_journal_report_and_snapshot(
    tmp_path, policy, check_ids, scenario, workload, live,
):
    marker = "PRIVATE_LIVE_REPLY"
    messages = [{"role": "user", "content": "First prompt"}, {
        "role": "assistant", "content": marker, "reasoning_content": marker, "tool_calls": [{"arguments": marker}],
    }, {"role": "user", "content": "Next prompt"}]
    record = RequestRecord(
        id="conversation-turn", target="local", fixture_id="session_live_turn1", scenario=scenario,
        check_ids=check_ids, workload=workload, started_at="2026-10-04T10:00:00Z",
        status="completed", valid=True, output="current answer", score=False,
        evaluation=EvaluationEvidence(messages=messages, scorer="exact", expected="expected answer"),
    )
    report = RunReport(
        run_id="live-run", started_at=record.started_at, finished_at=record.started_at, overall="fail",
        manifest={"config": {"retention": policy}}, requests=[record],
    )
    directory = tmp_path / "live-run"
    directory.mkdir()
    writer = EvidenceWriter(directory, report.manifest)
    writer.record_finished(record)
    writer.close()
    journal = (directory / "evidence.jsonl").read_text()
    saved = write_report(report, directory, preserve_evidence=True).read_text()
    imported = tmp_path / "import.json"
    imported.write_text(report.model_dump_json())
    reference = save_named_baseline(tmp_path, imported, "Imported baseline")
    snapshot = (baseline_directory(tmp_path) / reference["id"] / "report.json").read_text()

    for payload in (journal, saved, snapshot):
        assert (marker in payload) is (policy == "all" or not live)
        assert ("current answer" in payload) is (policy != "none")
        assert "Next prompt" in payload
    assert report.requests[0].evaluation.messages == messages


@pytest.mark.parametrize("unattributed", [False, True])
def test_resaving_partial_report_preserves_observation_shortfall(tmp_path, unattributed):
    record = RequestRecord(
        id="recorded", target="local", fixture_id="answer", scenario="correctness",
        check_ids=["correctness"], started_at="2026-10-04T10:00:00Z", status="completed",
    )
    counts = {"sent": 2, "budget_counted": 2, "budget_exempt": 0, "budget_counted_unsent": 0,
              "saved_observations": 2, "budget_exempt_by_reason": {}}
    accounting = {**counts, "complete": True, "available": True, "targets": {"local": dict(counts)}}
    if unattributed:
        accounting = {"complete": False, "available": False, "saved_observations": 2}
    report = RunReport(
        run_id="partial-run", started_at=record.started_at, finished_at=record.started_at, overall="pass",
        manifest={}, requests=[record], observations={"request_counts": accounting},
    )
    for copy in ("first", "second"):
        path = write_report(report, tmp_path / copy)
        report = RunReport.model_validate_json(path.read_bytes())
        counts = report.observations["request_counts"]
        assert counts["saved_observations"] == 1
        assert counts["complete"] is not unattributed
        if not unattributed:
            assert counts["targets"]["local"]["saved_observations"] == 1
            assert counts["sent"] == counts["budget_counted"] == 2
        assert report.observations["saved_observation_shortfall"] == {
            "targets": [] if unattributed else ["local"], "unattributed": unattributed,
        }
