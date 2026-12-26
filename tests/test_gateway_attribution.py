"""Read-only attribution uses marked requests, never shared token counters."""
import hashlib
import json
import asyncio
from types import SimpleNamespace

import httpx
import pytest

from giraffe.caps import MAX_GATEWAY_USAGE_TOKENS
from giraffe.client import LLMClient
from giraffe.models import RunConfig
from giraffe.runner import _Run
from tests.reasons import assert_reason_codes, assert_reasons


def config(**changes):
    return RunConfig(targets=[{"name": "proxy", "url": "http://proxy/v1", "model": "test",
        "test_identities": {"alice": {"api_key_env": "ALICE"}, "bob": {"api_key_env": "BOB"}},
        "gateway": {"profile": "litellm", "url": "http://proxy/spend/logs/v2", "api_key_env": "OBSERVER"}}],
        checks=["gateway_attribution"], max_requests=10, max_duration_seconds=10, max_memory_mb=0,
        gateway_attribution={"identities": ["alice", "bob"], "samples": 1, "settle_seconds": .05}, **changes)


def immediate_spend_polls(monkeypatch, cfg):
    # Synthetic rows change by poll index. Real timing tests keep the production schedule.
    monkeypatch.setattr("giraffe.gateway_attribution.POLL_FRACTIONS", (0, 0, 0))
    cfg.gateway_attribution.settle_seconds = 1


def spend_page(request, rows, *, total=None, **overrides):
    page = int(request.url.params["page"])
    size = int(request.url.params["page_size"])
    total = len(rows) if total is None else total
    return httpx.Response(200, json={"data": rows, "page": page, "page_size": size,
        "total": total, "total_pages": (total + size - 1) // size, **overrides})


async def exercise(monkeypatch, mode="match", *, stream=True, full=False, missing_shared=False,
                   bob_header=None, bob_authorization=None, usage_overrides=None,
                   stream_delta=None, delta_placement=None):
    from giraffe.gateway_attribution import execute, result
    for ref in ("ALICE", "BOB", "OBSERVER"):
        monkeypatch.setenv(ref, "secret-" + ref)
    cfg = config(stream=stream)
    immediate_spend_polls(monkeypatch, cfg)
    bob_key = "secret-ALICE" if mode == "duplicate_key" else "secret-BOB"
    monkeypatch.setenv("BOB", bob_key)
    if bob_header:
        from giraffe.models import TestIdentity
        name, prefix = bob_header
        monkeypatch.setenv("BOB", prefix + bob_key)
        cfg.targets[0].test_identities["bob"] = TestIdentity(
            api_key_env=bob_authorization, headers_env={name: "BOB"})
    if missing_shared:
        monkeypatch.delenv("MISSING_SHARED_KEY", raising=False)
        cfg.targets[0].api_key_env = "MISSING_SHARED_KEY"
    run = _Run(cfg, None, None)
    rows, requests, reads = [], [], []

    def handler(req):
        if req.method == "GET":
            if req.url.path != "/spend/logs/v2":
                return httpx.Response(404)
            reads.append(req)
            assert req.headers["authorization"] == "Bearer secret-OBSERVER"
            if mode == "unavailable":
                return httpx.Response(403, text="secret-OBSERVER")
            if mode == "missing" or (mode == "lag" and len(reads) == 1):
                return spend_page(req, [])
            if mode == "malformed":
                return httpx.Response(200, json={"data": [{"api_key": "secret-ALICE"}]})
            if mode == "reset":
                snapshot = rows[:1] if len(reads) == 1 else rows[1:] if len(reads) == 2 else rows
                return spend_page(req, snapshot)
            if mode == "duplicate":
                return spend_page(req, [*rows, {**rows[0], "request_id": "retry"}])
            if mode == "truncated":
                return spend_page(req, rows, total_is_capped=True)
            if mode == "one_missing":
                return spend_page(req, rows[:1])
            if mode == "missing_advertised_row":
                return spend_page(req, rows, total=3)
            return spend_page(req, [*rows, {"request_id": "other"}])
        requests.append(req)
        marker = json.loads(req.headers["x-litellm-spend-logs-metadata"])
        key = req.headers.get("x-litellm-api-key", req.headers.get("authorization", ""))
        key = key[7:] if key[:7].lower() == "bearer " else key
        row = {"request_id": "gateway-" + str(len(rows)), "session_id": req.headers["x-litellm-trace-id"],
               "metadata": {"spend_logs_metadata": marker, "user_api_key": key},
               "api_key": hashlib.sha256(key.encode()).hexdigest(), "prompt_tokens": 3, "completion_tokens": 5,
               "total_tokens": 8, "status": "success"}
        if mode == "wrong_identity":
            row["api_key"] = "0" * 64
        if mode == "wrong_tokens":
            row.update(completion_tokens=7, total_tokens=10)
        if mode == "missing_usage":
            row.pop("completion_tokens")
        if mode == "early_usage_matches":
            row.update(completion_tokens=2, total_tokens=5)
        rows.append(row)
        usage = {"prompt_tokens": 3, "completion_tokens": 5, **(usage_overrides or {})}
        if mode == "consistent_total":
            usage["total_tokens"] = 8
        if mode == "inconsistent_total":
            usage["total_tokens"] = 99
        if not stream:
            return httpx.Response(200, json={"choices": [{"message": {"content": key}, "finish_reason": "stop"}],
                "usage": usage})
        if mode in {"early_usage_matches", "early_usage_differs", "partial_terminal_usage"}:
            partial = ('data: {"choices":[],"usage":{"prompt_tokens":3}}\n\n'
                       if mode == "partial_terminal_usage" else "")
            return httpx.Response(200, text=(
                'data: {"choices":[{"delta":{"content":"OK"}}],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
                'data: {"choices":[{"delta":{"content":" again"},"finish_reason":"stop"}]}\n\n'
                + partial + 'data: [DONE]\n\n'))
        terminal_usage = '"usage":' + json.dumps(usage)
        finish = '"choices":[{"delta":{},"finish_reason":"stop"}]'
        if mode != "usage_after_finish":
            finish += ',' + terminal_usage
        if mode == "split_inconsistent_total":
            after_finish = 'data: {"choices":[],"usage":{"total_tokens":99}}\n\ndata: {"choices":[],' + terminal_usage + '}\n\n'
        else:
            after_finish = '' if mode == "usage_on_finish" else 'data: {"choices":[],' + terminal_usage + '}\n\n'
        if delta_placement == "finish":
            finish = json.dumps({"choices": [{"delta": stream_delta, "finish_reason": "stop"}], "usage": usage})[1:-1]
        elif delta_placement == "usage":
            finish = '"choices":[{"delta":{},"finish_reason":"stop"}]'
            after_finish = "data: " + json.dumps({"choices": [{"delta": stream_delta}], "usage": usage}) + "\n\n"
        elif delta_placement == "late":
            after_finish += "data: " + json.dumps({"choices": [{"delta": stream_delta}]}) + "\n\n"
        return httpx.Response(200, text=(
            'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":null}],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
            'data: {' + finish + '}\n\n' + after_finish + 'data: [DONE]\n\n'))

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    if full:
        from giraffe.runner import run_suite
        report = await run_suite(cfg)
        check = next(check for check in report.checks if check.id == "gateway_attribution")
        return cfg, report, check, requests, reads
    async with LLMClient(cfg.targets[0], cfg) as client:
        await execute(run, cfg.targets[0], client)
    check = result(run, cfg.targets[0])
    return cfg, run, check, requests, reads


@pytest.mark.parametrize("stream", [True, False])
async def test_marked_usage_matches_and_stream_cumulative_counts_once(monkeypatch, stream):
    cfg, run, check, requests, reads = await exercise(monkeypatch, stream=stream)
    assert check.status == "pass" and check.metrics["state"] == "verified"
    assert check.metrics["matched_requests"] == 2
    assert check.metrics["completion_tokens"] == 10
    assert len(requests) == 2 and all(req.method == "GET" for req in reads)
    assert len(run.records) == 2
    serialized = json.dumps(check.model_dump()) + json.dumps(run.observations) + json.dumps([r.model_dump() for r in run.records])
    for ref in ("ALICE", "BOB", "OBSERVER"):
        assert "secret-" + ref not in serialized
        assert hashlib.sha256(("secret-" + ref).encode()).hexdigest() not in serialized


@pytest.mark.parametrize("counts,reasoning,boundaries,output", [
    ((2, 5, 5), (None, None, None), (2, 5), 5),
    ((4, 3, 5), (None, None, None), (None, None), 5),
    ((2, 10, 9), (None, None, None), (None, None), 9),
    ((14, 20, 21), (10, 12, 12), (4, 8), 9),
    ((14, 20, 21), (10, 9, 12), (None, None), 9),
    ((14, 20, 21), (10, 19, 20), (None, None), 1),
    ((14, 20, 21), (10, None, None), (None, None), None),
])
async def test_marked_terminal_usage_preserves_cumulative_pace_consistency(
        monkeypatch, caplog, counts, reasoning, boundaries, output):
    from tests.test_client import setup_client
    from giraffe.models import RequestSpec

    secret = "marked-cumulative-secret"
    monkeypatch.setenv("ALICE", secret)

    def frame(count, reason, *, text=None, finish=None, usage_only=False):
        usage = {"prompt_tokens": 3, "completion_tokens": count, "total_tokens": 3 + count}
        if reason is not None:
            usage["completion_tokens_details"] = {"reasoning_tokens": reason}
        return ("data: " + json.dumps({"id": secret, "model": secret, "backend_id": secret,
            "choices": [] if usage_only else [{"delta": {"content": text} if text else {},
                                               "finish_reason": finish}], "usage": usage}) + "\n\n").encode()

    reads = [frame(counts[0], reasoning[0], text=secret),
             frame(counts[1], reasoning[1], text=secret),
             frame(counts[2], reasoning[2], finish="stop"),
             frame(counts[2], reasoning[2], usage_only=True), b"data: [DONE]\n\n"]
    client, _, _ = setup_client(monkeypatch, reads, test_identities={"alice": {"api_key_env": "ALICE"}})
    request = RequestSpec(fixture_id="marked", scenario="gateway", check_ids=["gateway_attribution"],
                          messages=[{"role": "user", "content": "Say OK"}], identity="alice",
                          workload={"gateway_run": "cumulative-test"})
    with caplog.at_level("DEBUG"):
        async with client:
            record = await client.execute(request)
    assert record.valid and record._gateway_terminal_usage
    assert record.completion_tokens == counts[-1] and record.output_tokens == output
    assert (record.first_read_output_tokens, record.last_read_output_tokens) == boundaries
    assert record.read_output_tokens_source == ("usage" if boundaries[0] is not None else None)
    assert (record.generation_tokens_per_second is not None) == (boundaries[0] is not None)
    assert secret not in record.model_dump_json() and secret not in caplog.text


@pytest.mark.parametrize("stream,mode,expected", [
    (False, "consistent_total", "verified"),
    (True, "consistent_total", "verified"),
    (False, "inconsistent_total", "unverified"),
    (True, "inconsistent_total", "unverified"),
    (True, "split_inconsistent_total", "unverified"),
])
async def test_explicit_marked_total_must_agree_with_final_counts(monkeypatch, stream, mode, expected):
    _, run, check, _, _ = await exercise(monkeypatch, mode, stream=stream)
    assert check.metrics["state"] == expected
    if expected == "unverified":
        assert check.metrics["matched_requests"] == 0
        assert all("inconsistent total usage" in record.error for record in run.records)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("usage", [
    {"prompt_tokens": MAX_GATEWAY_USAGE_TOKENS + 1},
    {"completion_tokens": 10**309, "total_tokens": 10**309 + 3},
    {"total_tokens": MAX_GATEWAY_USAGE_TOKENS + 1},
    {"prompt_tokens_details": {"cached_tokens": MAX_GATEWAY_USAGE_TOKENS + 1}},
    {"completion_tokens_details": {"reasoning_tokens": MAX_GATEWAY_USAGE_TOKENS + 1}},
])
async def test_out_of_range_gateway_usage_never_reaches_request_counters(monkeypatch, stream, usage):
    _, run, check, _, _ = await exercise(monkeypatch, stream=stream, usage_overrides=usage)
    assert check.status == "inconclusive" and check.metrics["matched_requests"] == 0
    assert len(run.records) == 2
    for record in run.records:
        assert record.status == "failed" and "gateway evidence limit" in record.error
        assert record.error_code == "invalid_gateway_usage"
        assert record.cached_prompt_tokens is None and record.reasoning_tokens is None
        assert (record.input_tokens, record.completion_tokens) == ((3, 2) if stream else (None, None))


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_reasoning_after_terminal_usage_invalidates_marked_stream(monkeypatch, field):
    _, run, check, _, _ = await exercise(monkeypatch,
        stream_delta={field: "reasoned after usage"}, delta_placement="late")
    assert check.status == "inconclusive" and check.metrics["matched_requests"] == 0
    assert len(run.records) == 2
    for record in run.records:
        assert record.status == "failed" and "reasoning content arrived after" in record.error
        assert record.reasoning == "" and not record._gateway_terminal_usage


@pytest.mark.parametrize("delta", [
    {"refusal": "I cannot comply"},
    {"function_call": {"name": "lookup"}},
    {"function_call": {"arguments": '{"n":1}'}},
    {"audio": {"data": "dGVzdA=="}},
    {"audio": {"transcript": "spoken answer"}},
    {"audio": {"provider_audio_delta": "new samples"}},
    {"thinking_blocks": [{"type": "thinking", "thinking": "late reasoning", "index": 0}]},
    {"reasoning_items": [{"type": "reasoning", "summary": [{"text": "late reasoning"}]}]},
    {"images": [{"type": "image_url", "image_url": {"url": "https://example.com/image"}}]},
    {"compaction_blocks": [{"type": "compaction", "content": "late summary"}]},
    {"provider_specific_fields": {"compaction_blocks": [{"type": "compaction", "content": "late summary"}]}},
    {"provider_output": "unknown generated output"},
    {"provider_output": False},
])
@pytest.mark.parametrize("placement", ["usage", "late"])
async def test_generated_delta_after_finish_invalidates_marked_usage(monkeypatch, delta, placement):
    _, run, check, _, _ = await exercise(monkeypatch, stream_delta=delta, delta_placement=placement)
    assert check.status == "inconclusive" and check.metrics["matched_requests"] == 0
    assert len(run.records) == 2
    for record in run.records:
        assert record.status == "failed" and "content arrived after the finish reason" in record.error
        assert not record._gateway_terminal_usage


@pytest.mark.parametrize("delta,placement", [
    ({"refusal": "I cannot comply"}, "finish"),
    ({"function_call": {"name": "lookup", "arguments": '{"n":1}'}}, "finish"),
    ({"audio": {"data": "dGVzdA==", "transcript": "spoken answer"}}, "finish"),
    ({"audio": {"id": "audio_1", "expires_at": 2_000_000_000}}, "usage"),
    ({"audio": {"expires_at": 2_000_000_000}}, "late"),
    ({"thinking_blocks": [{"type": "thinking", "thinking": "final reasoning", "index": 0}]}, "finish"),
    ({"role": "assistant", "content": None, "thinking_blocks": [], "reasoning_items": None}, "usage"),
    ({"content": "", "provider_output": None, "images": [], "function_call": {"name": "", "arguments": None}}, "late"),
    ({"annotations": [{"type": "url_citation", "url_citation": {"url": "https://example.com/source"}}]}, "usage"),
    ({"provider_specific_fields": {"citations": [{"url": "https://example.com/source"}]}}, "late"),
])
async def test_final_generation_and_metadata_preserve_marked_usage(monkeypatch, delta, placement):
    _, _, check, _, _ = await exercise(monkeypatch, stream_delta=delta, delta_placement=placement)
    assert check.status == "pass" and check.metrics["matched_requests"] == 2


@pytest.mark.parametrize("mode,state,status", [
    ("wrong_identity", "mismatch", "fail"), ("wrong_tokens", "mismatch", "fail"),
    ("missing_usage", "unverified", "inconclusive"), ("missing", "unverified", "inconclusive"),
    ("malformed", "unverified", "inconclusive"), ("unavailable", "unavailable", "inconclusive"),
    ("lag", "verified", "pass"),
    ("reset", "unverified", "inconclusive"), ("duplicate", "unverified", "inconclusive"),
    ("truncated", "unverified", "inconclusive"),
    ("early_usage_matches", "unverified", "inconclusive"),
    ("early_usage_differs", "unverified", "inconclusive"),
    ("partial_terminal_usage", "unverified", "inconclusive"),
    ("missing_advertised_row", "unverified", "inconclusive"),
])
async def test_observed_mismatch_is_distinct_from_incomplete_evidence(monkeypatch, mode, state, status):
    _, _, check, _, reads = await exercise(monkeypatch, mode)
    assert check.status == status and check.metrics["state"] == state
    assert len(reads) <= 24
    if state in {"verified", "unavailable"}:
        assert not check.reasons if state == "verified" else check.reasons[0].code == "spend_logs_unavailable"
        return
    if state == "mismatch":
        assert_reasons(check, "attribution_mismatch", mismatched_requests=check.metrics["mismatched_requests"],
                       sentence="Marked requests have different gateway identity or token attribution.")
    else:
        assert_reasons(check, "attribution_evidence_incomplete", planned=2, observed=2,
                       unverified_requests=check.metrics["unverified_requests"],
                       sentence="Some marked requests lack complete attribution evidence.")
    assert len(check.reasons) == 1


@pytest.mark.parametrize("bob_header", [
    None,
    ("aUtHoRiZaTiOn", "bearer "),
    ("X-LiteLLM-API-Key", "Bearer "),
    ("x-litellm-api-key", ""),
])
async def test_same_resolved_key_cannot_exercise_two_identities(monkeypatch, bob_header):
    _, run, check, requests, reads = await exercise(monkeypatch, "duplicate_key", bob_header=bob_header)
    assert not requests and not reads and not run.records
    assert check.status == "inconclusive" and check.metrics["state"] == "unverified"
    assert "distinct" in check.summary
    assert_reasons(check, "credentials_not_distinct", sentence="Selected aliases must resolve to distinct LiteLLM keys.")
    assert_reason_codes(check, ["credentials_not_distinct"])
    assert "secret-ALICE" not in check.model_dump_json()


@pytest.mark.parametrize("mode,bob_header", [
    ("usage_on_finish", ("aUtHoRiZaTiOn", "bearer ")),
    ("usage_after_finish", ("x-litellm-api-key", "")),
])
async def test_terminal_usage_verifies_distinct_keys_across_supported_headers(monkeypatch, mode, bob_header):
    _, _, check, _, _ = await exercise(monkeypatch, mode, bob_header=bob_header)
    assert check.metrics["state"] == "verified"
    assert check.metrics["completion_tokens"] == 10


async def test_litellm_key_header_takes_precedence_over_authorization(monkeypatch):
    _, _, check, requests, _ = await exercise(monkeypatch, stream=False,
        bob_header=("X-LiteLLM-API-Key", "Bearer "), bob_authorization="ALICE")
    assert check.metrics["state"] == "verified"
    assert len(requests) == 2


def test_attribution_selection_is_independent_and_uses_existing_planning():
    from giraffe.planning import request_plan
    ordinary = RunConfig(targets=[{"name": "local", "url": "http://local", "model": "test"}])
    assert "gateway_attribution" not in ordinary.checks
    assert "gateway_attribution" not in ordinary.model_dump()
    planned = request_plan(config())
    assert any(row["id"] == "gateway_attribution" and row["requests_per_target"] == 2 for row in planned["rows"])


@pytest.mark.usefixtures("local_tokenizer")
async def test_complete_runner_reports_and_exports_safe_identity_samples(monkeypatch, tmp_path, capsys):
    from giraffe.reporting import reproduction_export, write_report, compare_baseline
    cfg, report, check, requests, reads = await exercise(monkeypatch, full=True)
    assert check.status == "pass" and len(requests) == 2
    assert all(r.identity in {"alice", "bob"} for r in report.requests)
    from giraffe.performance import build_performance
    from giraffe.reporting import _groups
    performance = build_performance(report)
    assert not performance["targets"][0]["request_series"]
    assert not _groups(report.requests, "proxy")
    json_path = write_report(report, tmp_path)
    from giraffe.cli import _print_result
    _print_result(report, json_path, None, {}, directory=tmp_path)
    exported = reproduction_export(report)
    assert exported["gateway_attribution"]["proxy"]["matched_requests"] == 2
    assert exported["config"]["targets"][0]["test_identities"]["alice"]["api_key_env"] == "ALICE"
    assert RunConfig.model_validate(exported["config"]).gateway_attribution == cfg.gateway_attribution
    cli = capsys.readouterr().out
    assert "alice" in cli and "matched" in cli
    from giraffe.report_html import write_report_html
    from tests.test_report_export import export_text
    write_report_html(tmp_path)
    for text in (json_path.read_text(), export_text(tmp_path), json.dumps(exported), cli):
        assert "secret-" not in text
    altered = report.model_copy(deep=True)
    altered.manifest["config"]["targets"][0]["test_identities"]["alice"]["api_key_env"] = "NEW_ALICE"
    baseline = compare_baseline(altered, report)
    assert baseline.baseline["status"] == "inconclusive"
    rows = {row["scenario"]: row for row in baseline.baseline["targets"][0]["comparisons"]}
    assert rows["alice"]["status"] == "inconclusive" and "identity references" in rows["alice"]["reason"]
    assert rows["bob"]["status"] == "pass"


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("mode,expected_status,expected_outcomes", [
    ("match", "pass", {"alice": ("verified", "pass"), "bob": ("verified", "pass")}),
    ("wrong_tokens", "fail", {"alice": ("mismatch", "fail"), "bob": ("mismatch", "fail")}),
    ("one_missing", "inconclusive", {"alice": ("verified", "pass"), "bob": ("unverified", "inconclusive")}),
])
async def test_attribution_baseline_compares_qualified_aliases(monkeypatch, mode, expected_status, expected_outcomes):
    from giraffe.reporting import compare_baseline
    with monkeypatch.context() as env:
        _, baseline, _, _, _ = await exercise(env, full=True)
    with monkeypatch.context() as env:
        _, report, _, _, _ = await exercise(env, mode, full=True)
    compared = compare_baseline(report, baseline)
    assert compared.baseline["status"] == expected_status
    target = compared.baseline["targets"][0]
    rows = target["comparisons"]
    assert {row["scenario"]: (row["current"], row["status"]) for row in rows} == expected_outcomes
    assert all(row["baseline"] == "verified" and row["baseline_samples"] == 1 for row in rows)
    assert "collect at least" not in target["summary"]
    serialized = json.dumps(compared.baseline)
    assert "secret-" not in serialized and hashlib.sha256(b"secret-ALICE").hexdigest() not in serialized


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("version", [None, 2, 3, 6, 8])
async def test_legacy_attribution_baseline_requires_a_fresh_collection(monkeypatch, version):
    from giraffe.reporting import compare_baseline
    _, report, _, _, _ = await exercise(monkeypatch, full=True)
    legacy = report.model_copy(deep=True)
    legacy.manifest["fixture_pack"].pop("shared_workload_fixture_sha256")
    check = next(check for check in legacy.checks if check.id == "gateway_attribution")
    if version is None:
        check.metrics.pop("collection_version", None)
    else:
        check.metrics["collection_version"] = version
    comparison = compare_baseline(report, legacy).baseline
    assert comparison["status"] == "inconclusive"
    rows = comparison["targets"][0]["comparisons"]
    assert len(rows) == 2 and all("Rerun" in row["reason"] for row in rows)


@pytest.mark.parametrize("profile,state", [(None, "unavailable"), ("other", "unsupported")])
async def test_missing_gateway_never_sends_inference(profile, state):
    from giraffe.gateway_attribution import execute, result
    cfg = config()
    if profile is None:
        cfg.targets[0].gateway = None
    else:
        cfg.targets[0].gateway.profile = profile
    run = _Run(cfg, None, None)
    await execute(run, cfg.targets[0], None)
    check = result(run, cfg.targets[0])
    assert not run.records and check.metrics["state"] == state
    if profile is None:
        assert_reasons(check, "gateway_not_configured", sentence="Gateway evidence endpoint and credentials are not configured.")
    else:
        assert_reasons(check, "gateway_profile_unsupported",
                       sentence="No supported attribution adapter selected for this gateway profile.")
    assert len(check.reasons) == 1
    cfg.checks = []
    assert result(run, cfg.targets[0]).metrics["state"] == "not_selected"
    assert_reason_codes(result(run, cfg.targets[0]), ["not_selected"])


async def test_budget_cutoff_preserves_inconclusive_partial_attribution(monkeypatch):
    from giraffe import gateway_attribution
    real = config
    monkeypatch.setattr(__import__(__name__, fromlist=["config"]), "config", lambda **kwargs: real(**kwargs).model_copy(update={"max_requests": 1}))
    _, run, check, requests, reads = await exercise(monkeypatch)
    assert len(requests) == 1 and len(run.records) == 1
    assert check.status == "inconclusive"
    assert check.metrics["planned_requests"] == 2
    assert check.metrics["matched_requests"] == 1
    assert len(reads) <= gateway_attribution.MAX_PAGES * 3
    assert_reasons(check, "budget_limited",
                   sentence="The request limit left too few slots for the configured attribution probes.")
    assert_reason_codes(check, ["budget_limited"])


@pytest.mark.usefixtures("local_tokenizer")
async def test_gateway_only_runner_does_not_resolve_unused_shared_credential(monkeypatch):
    _, report, check, requests, _ = await exercise(monkeypatch, full=True, missing_shared=True)
    assert check.status == "pass" and len(requests) == 2
    assert not report.abort_reason


async def test_reader_pages_individually_and_never_follows_redirects(monkeypatch):
    from giraffe import gateway_attribution
    monkeypatch.setattr(gateway_attribution, "PAGE_SIZE", 1)
    _pages = gateway_attribution._pages
    seen = []

    def handler(req):
        seen.append(req)
        page = int(req.url.params["page"])
        return spend_page(req, [{"request_id": str(page)}], total=2)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False) as client:
        rows, complete = await _pages(client, "http://proxy/spend/logs/v2", "marker", max_rows=4, stop=asyncio.Event(),
                                     start_date="2026-11-06 00:00:00", end_date="2026-11-06 00:00:10")
    assert rows == [{"request_id": "1"}, {"request_id": "2"}] and complete
    assert [req.url.params["page"] for req in seen] == ["1", "2"]
    assert all(req.url.params["session_id"] == "marker" and req.method == "GET" for req in seen)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(302,
        headers={"location": "http://elsewhere/secret"})), follow_redirects=False) as client:
        rows, complete = await _pages(client, "http://proxy/spend/logs/v2", "marker", max_rows=4, stop=asyncio.Event(),
                                     start_date="2026-11-06 00:00:00", end_date="2026-11-06 00:00:10")
    assert rows == "unavailable" and not complete


@pytest.mark.parametrize("overrides", [
    {"total": 3},
    {"total": True},
    {"total_pages": True},
    {"data": "unexpected"},
    {"page": 2},
    {"page_size": 1},
    {"total_pages": 2},
])
async def test_reader_limits_and_malformed_pages_are_incomplete(overrides):
    from giraffe.gateway_attribution import _pages
    transport = httpx.MockTransport(lambda req: spend_page(req, [{"request_id": "one"}], **overrides))
    async with httpx.AsyncClient(transport=transport) as client:
        _, complete = await _pages(client, "http://proxy/spend/logs/v2", "marker", max_rows=2, stop=asyncio.Event(),
                                  start_date="2026-11-06 00:00:00", end_date="2026-11-06 00:00:10")
    assert not complete


async def test_missing_observer_reference_sends_no_requests(monkeypatch):
    from giraffe.gateway_attribution import execute, result
    cfg = config()
    monkeypatch.delenv("OBSERVER", raising=False)
    run = _Run(cfg, None, None)
    await execute(run, cfg.targets[0], None)
    check = result(run, cfg.targets[0])
    assert not run.records and check.metrics["state"] == "unavailable"
    assert_reasons(check, "identity_credentials_unavailable",
                   sentence="Gateway reader or selected identity credentials are unavailable.")
    assert_reason_codes(check, ["identity_credentials_unavailable"])


def test_conflicting_repeated_row_and_anonymous_attribution_are_unverified():
    from giraffe.gateway_attribution import _normalize, _assess
    record = SimpleNamespace(id="local", identity="alice", _gateway_key_hash="a"*64,
                             input_tokens=2, completion_tokens=3, status="completed", valid=True, stream=False)
    row = {"request_id": "server", "session_id": "run", "metadata": {"spend_logs_metadata": {
        "giraffe_run": "run", "giraffe_request": "local"}}, "api_key": "a"*64,
        "prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5, "status": "success"}
    rows = [row, {**row, "prompt_tokens": 4, "total_tokens": 7}]
    matched, _, _ = _normalize(rows, "run", {"local": record})
    assert _assess([record], matched, 1, complete=True)["state"] == "unverified"
    matched, _, _ = _normalize([row], "run", {"local": record})
    record._gateway_key_hash = None
    assert _assess([record], matched, 1, complete=True)["state"] == "unverified"


async def test_unconfigured_selection_is_unavailable_without_traffic():
    from giraffe.runner import run_suite
    from giraffe.planning import request_plan
    cfg = RunConfig(targets=[{"name": "proxy", "url": "http://127.0.0.1:1", "model": "test"}],
                    checks=["gateway_attribution"], max_memory_mb=0)
    report = await run_suite(cfg)
    check = next(c for c in report.checks if c.id == "gateway_attribution")
    assert check.metrics["state"] == "unavailable" and not report.requests
    row = next(row for row in request_plan(cfg)["rows"] if row["id"] == "gateway_attribution")
    assert row["requests_per_target"] == 0 and "unavailable" in json.dumps(row)


@pytest.mark.parametrize("malformed", [False, True])
async def test_observer_transport_echo_is_suppressed_but_shared_logs_remain(monkeypatch, caplog, malformed):
    import logging
    from giraffe.gateway_attribution import execute, result
    from giraffe.models import RequestRecord
    secret = "observer-credential-echo"
    monkeypatch.setenv("ALICE", "alice-key")
    monkeypatch.setenv("BOB", "bob-key")
    monkeypatch.setenv("OBSERVER", secret)
    cfg = config()
    cfg.gateway_attribution.settle_seconds = .2
    run = _Run(cfg, None, None)
    reading = asyncio.Event()

    async def serve(reader, writer):
        request = await reader.readuntil(b"\r\n\r\n")
        if b"/shared " in request:
            writer.write(b"HTTP/1.1 200 SharedVisible\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK")
        else:
            reading.set()
            writer.write(f"HTTP/1.1 200 {secret}\r\nX-Echo: {secret}\r\n".encode())
            if malformed:
                writer.write(f"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n{secret}\r\n".encode())
            else:
                body = json.dumps({"data": [], "total": 0, "page": 1, "page_size": 128,
                                   "total_pages": 0, "echo": secret}).encode()
                writer.write(f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def fake_request(target, client, spec, **_):
        return RequestRecord(id=spec.identity, target=target.name, identity=spec.identity,
            fixture_id=spec.fixture_id, scenario=spec.scenario, check_ids=spec.check_ids,
            started_at="2026-11-06T00:00:00Z", status="completed", valid=True,
            input_tokens=3, completion_tokens=5)

    monkeypatch.setattr(run, "request", fake_request)
    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    cfg.targets[0].gateway.url = url + "/logs"
    caplog.set_level(logging.DEBUG)
    async def shared():
        await reading.wait()
        async with httpx.AsyncClient() as client:
            await client.get(url + "/shared")
    try:
        async with LLMClient(cfg.targets[0], cfg) as client:
            await asyncio.gather(execute(run, cfg.targets[0], client), shared())
    finally:
        server.close()
        await server.wait_closed()
    assert secret not in caplog.text
    assert "SharedVisible" in caplog.text
    assert secret not in result(run, cfg.targets[0]).model_dump_json()
    assert result(run, cfg.targets[0]).metrics["state"] == "unverified"


@pytest.mark.parametrize("source", ["target", "settings"])
def test_unselected_attribution_is_reported_as_skipped_when_configured(source):
    from giraffe import runner, workloads

    cfg = config()
    cfg.checks = ["correctness"]
    cfg.targets[0].gateway = cfg.targets[0].gateway if source == "target" else None
    cfg.gateway_attribution = cfg.gateway_attribution if source == "settings" else None
    run = _Run(cfg, None, None)

    attribution, = workloads.results(run, cfg.targets[0], runner._stats,
                                     runner._timing_violations, runner._missing_timing)
    assert attribution.id == "gateway_attribution"
    assert attribution.status == "skipped"
    assert not attribution.required
    assert attribution.evidence_ids == []
