"""Gateway policy conclusions require attributed evidence and bounded peer work."""
import asyncio
import hashlib
import json
import sys

import httpx
import pytest

from giraffe.client import LLMClient
from giraffe.models import RunConfig, Target
from giraffe import runner


LIMITED_KEY_HASH = hashlib.sha256(b"limited-secret").hexdigest()
PEER_KEY_HASH = hashlib.sha256(b"peer-secret").hexdigest()
MODEL_POOL = "routed-test-pool"
CACHE_KEY = "opaque-cache-value-must-not-be-retained"
_OMITTED = object()


def configuration(mode="key_rpm", **changes):
    policy = dict(capability=mode, affected_identity="limited", duration_seconds=2,
                  interval_seconds=.005, window_state="isolated_fresh_single_counter", gateway_version="1.109.0",
                  users=[dict(identity="limited", requests=5, rpm=2, priority="low"),
                         dict(identity="peer", requests=8, rpm=8, priority="high")])
    if mode == "priority_rpm":
        policy.update(model_rpm=10, saturation_threshold=0, saturation_cache_seconds=0, named_reservations_confirmed=True)
    policy.update(changes)
    return RunConfig(targets=[Target(name="proxy", url="http://proxy", model="test",
        test_identities={"limited": {"api_key_env": "LIMITED"}, "peer": {"api_key_env": "PEER"}})],
        checks=["gateway_policy"], gateway_policy=policy, concurrency=2,
        max_duration_seconds=5, request_timeout_seconds=1)


async def exercise(monkeypatch, mode="key_rpm", *, behavior="enforce", full=False,
                   admitted_affected=None, rejection_saturation=None, saturation_header=None, peer_delay=.01,
                   early_peer_admissions=None, restart=False, model_tpm="not configured",
                   rejection_unit=None, key_reset="2026-01-01 00:00:00 UTC", max_requests=None,
                   peer_completion_details=_OMITTED, progress=None, **settings):
    monkeypatch.setenv("LIMITED", "limited-secret")
    monkeypatch.setenv("PEER", "peer-secret")
    if behavior == "duplicate_credentials":
        monkeypatch.setenv("PEER", "limited-secret")
    seen = []
    admitted = 0
    counts = {"limited": 0, "peer": 0}
    early_peers_completed = asyncio.Event()

    async def handle(request):
        nonlocal admitted
        if request.method != "POST":
            if restart and request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": []})
            return httpx.Response(404)
        who = {"Bearer limited-secret": "limited", "Bearer peer-secret": "peer"}.get(request.headers.get("authorization"))
        if who is None:
            return httpx.Response(401, json={"error": {"type": "authentication_error"}})
        cache = json.loads(request.content).get("cache")
        if restart and not seen:
            assert cache is None and who == "limited"
        else:
            assert cache == {"no-cache": True, "no-store": True}
        counts[who] += 1
        seen.append(who)
        await asyncio.sleep(.01 if who == "limited" else peer_delay)
        user = next(user for user in cfg.gateway_policy.users if user.identity == who)
        priority = user.priority or "default"
        headers = {"x-ratelimit-limit-requests": "2" if who == "limited" else "8",
                   "x-litellm-priority": priority, "retry-after": "1" if behavior == "short_bucket_reset" else "60",
                   "x-litellm-rate-limiter-version": "v3",
                   "x-ratelimit-priority_model-limit-requests": str(user.rpm)}
        threshold = admitted_affected if admitted_affected is not None else {
            "overadmit": 3, "malformed_affected_admission": 3, "early": 1,
        }.get(behavior, 2)
        bucket_reset = behavior == "short_bucket_reset" and counts[who] == 5
        if early_peer_admissions is not None:
            if who == "limited" and counts[who] == threshold:
                await early_peers_completed.wait()
            if who == "peer" and counts[who] == early_peer_admissions:
                early_peers_completed.set()
        if who == "limited" and counts[who] > threshold and behavior != "ignore" and not bucket_reset:
            subject = PEER_KEY_HASH if behavior == "wrong_subject" else LIMITED_KEY_HASH
            model_rpm = cfg.gateway_policy.model_rpm
            saturation = (f"{admitted / model_rpm:.1%}" if rejection_saturation is None else f"{rejection_saturation}%") if model_rpm else ""
            tier_field = "low, Priority: high" if behavior == "contradictory_priority" else priority
            tpm_field = "80" if behavior == "conflicting_model_tpm" and counts[who] == threshold + 2 else model_tpm
            message = (f"Priority-based rate limit exceeded. Model: {MODEL_POOL}, Priority: {tier_field}, Rate limit type: requests, "
                       f"Model TPM: {tpm_field}, Model RPM: {cfg.gateway_policy.model_rpm}, Remaining: 0, "
                       f"Model saturation: {saturation}"
                       if mode == "priority_rpm" else
                       f"Rate limit exceeded for api_key: {subject}. Limit type: requests. Current limit: 2, Remaining: 0. Limit resets at: {key_reset}")
            if behavior == "unknown" or (behavior == "mixed_rejections" and counts[who] > threshold + 1):
                message = "OpenAIException: provider rate limit"
            if behavior == "contradictory_pool":
                headers["x-litellm-model-group"] = "other-pool"
            if saturation_header is not None:
                headers["x-litellm-saturation"] = saturation_header
            if rejection_unit is not None:
                headers["rate_limit_type"] = rejection_unit
            return httpx.Response(429, headers=headers, json={"error": {
                "type": "throttling_error", "code": "429", "message": message}})
        admitted += 1
        if behavior == "malformed_affected_admission" and who == "limited" and counts[who] == 3:
            return httpx.Response(200, headers=headers, json={"error": {"type": "proxy_local_failure"}})
        usage = {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}
        if behavior == "missing_usage":
            usage = {}
        if who == "peer" and behavior == "peer_conflicting_total":
            usage["total_tokens"] = 99
        if who == "peer" and behavior == "peer_omitted_total":
            del usage["total_tokens"]
        if who == "peer":
            if peer_completion_details is not _OMITTED:
                usage["completion_tokens_details"] = peer_completion_details
            huge = 10**309
            if behavior == "peer_unbounded_completion":
                usage.update(completion_tokens=huge, total_tokens=huge + 8)
            elif behavior == "peer_unbounded_reasoning":
                del usage["total_tokens"]
                usage["completion_tokens_details"] = {"reasoning_tokens": huge}
            elif behavior == "peer_unbounded_cached":
                del usage["total_tokens"]
                usage["prompt_tokens_details"] = {"cached_tokens": huge}
            elif behavior == "peer_unbounded_total":
                usage["total_tokens"] = huge
        if behavior == "reasoning_work" and who == "limited":
            usage = {"prompt_tokens": 8, "completion_tokens": 128,
                     "completion_tokens_details": {"reasoning_tokens": 126}}
        if who == "peer" and behavior in {"peer_inconsistent_reasoning", "peer_zero_answer_tokens", "peer_consistent_reasoning"}:
            usage["completion_tokens_details"] = {"reasoning_tokens": {
                "peer_inconsistent_reasoning": 128, "peer_zero_answer_tokens": 2,
                "peer_consistent_reasoning": 1}[behavior]}
        group = "other-pool" if behavior == "different_pool" and who == "peer" else MODEL_POOL
        if behavior != "missing_pool":
            headers["x-litellm-model-group"] = group
        if behavior == "fallback_pool" and who == "peer":
            headers["x-litellm-attempted-fallbacks"] = "1"
        if behavior == "cached_response":
            headers["x-litellm-cache-key"] = CACHE_KEY
        message = {"role": "assistant", "content": "OK"}
        if who == "peer":
            message.update({"malformed_peer": {"role": "user"}, "peer_tool_call": {"tool_calls": [{}]},
                            "peer_function_call": {"function_call": {}},
                            "peer_invalid_refusal": {"refusal": []}}.get(behavior, {}))
        payload = {"model": "test", "choices": [{"message": message, "finish_reason": "stop"}], "usage": usage}
        if who == "peer" and behavior in {"peer_duplicate_error", "peer_duplicate_role", "peer_duplicate_usage"}:
            body = json.dumps(payload)
            if behavior == "peer_duplicate_error":
                body = '{"error":{"type":"upstream_failure"},"error":null,' + body[1:]
            elif behavior == "peer_duplicate_role":
                body = body.replace('"role": "assistant"', '"role": "user", "role": "assistant"', 1)
            else:
                body = body.replace('"prompt_tokens": 8', '"prompt_tokens": null, "prompt_tokens": 8', 1)
            return httpx.Response(200, headers={**headers, "content-type": "application/json"}, content=body)
        return httpx.Response(200, headers=headers, json=payload)

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
    from giraffe.gateway_policy import execute, result
    cfg = configuration(mode, **settings)
    if max_requests is not None:
        cfg.max_requests = max_requests
    if behavior == "cached_response":
        cfg.request_options = {"cache": {"no-cache": False, "no-store": False, "use-cache": True}}
    if full:
        target = cfg.targets[0]
        if restart:
            cfg.restart_target = target.name
            cfg.stream = False
            target.restart_command = [sys.executable, "-c", "pass"]
            target.api_key_env = "LIMITED"
        else:
            target.api_key_env = "UNUSED_SHARED_CREDENTIAL"
            monkeypatch.delenv("UNUSED_SHARED_CREDENTIAL", raising=False)
        report = await runner.run_suite(cfg, progress=progress)
        return next(check for check in report.checks if check.id == "gateway_policy"), report, seen
    state = runner._Run(cfg, None, None)
    async with LLMClient(cfg.targets[0], cfg, max_connections=2) as client:
        await execute(state, cfg.targets[0], client)
    return result(state, cfg.targets[0]), state, seen


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("mode", ["key_rpm", "priority_rpm"])
@pytest.mark.parametrize("behavior,expected", [("enforce", "pass"), ("overadmit", "fail"), ("unknown", "inconclusive")])
async def test_full_runner_keeps_policy_verdict_and_does_not_send_shared_setup(monkeypatch, mode, behavior, expected):
    events = []
    check, report, seen = await exercise(monkeypatch, mode, behavior=behavior, full=True, progress=events.append)
    assert check.status == expected, check.summary
    status = {"pass": "passed", "fail": "failed", "inconclusive": "inconclusive"}[expected]
    condition = next(row for row in report.conditions if row["condition_id"] == "gateway_policy")
    assert condition["status"] == status
    assert condition["started"] == condition["completed"] == 13

    terminal = [event for event in events if event.get("scenario") == "gateway_policy"
                and event["event"] in {"condition_scoring", "condition_finished"}]
    assert [event["event"] for event in terminal] == ["condition_scoring", "condition_finished"]
    assert terminal[0]["condition_summary"]["aggregate_status"] == "inconclusive"
    assert terminal[1]["condition_summary"]["aggregate_status"] == status
    assert terminal[1]["condition_summary"]["condition_verdict"] == expected
    assert len(seen) == 13
    assert all(record.identity in {"limited", "peer"} for record in report.requests)
    assert len(report.requests) == 13
    assert "limited-secret" not in report.model_dump_json()
    assert LIMITED_KEY_HASH not in report.model_dump_json()
    assert MODEL_POOL not in report.model_dump_json()


@pytest.mark.parametrize("mode", ["key_rpm", "priority_rpm"])
async def test_policy_enforcement_preserves_rejections_and_peer_continuation(monkeypatch, mode):
    check, state, seen = await exercise(monkeypatch, mode)
    summary = check.metrics["gateway_policy"]
    assert check.status == "pass", summary
    assert summary["qualification"] == "observed"
    assert summary["users"][0]["rejected"] == 3
    assert summary["users"][1]["completed"] == 8
    assert summary["peer_continuation"]
    assert len(seen) == 13 == len(state.records)
    assert state.slots.qsize() == 2
    assert "limited-secret" not in check.model_dump_json()
    assert LIMITED_KEY_HASH not in check.model_dump_json()


async def test_wrong_key_subject_cannot_verify_quota(monkeypatch):
    check, state, _ = await exercise(monkeypatch, behavior="wrong_subject")
    summary = check.metrics["gateway_policy"]
    assert check.status == "inconclusive"
    assert summary["qualification"] == "unverified"
    assert summary["users"][0]["rejected"] == 3
    assert not summary["peer_continuation"]
    assert PEER_KEY_HASH not in check.model_dump_json()
    assert all(PEER_KEY_HASH not in record.model_dump_json() for record in state.records)


async def test_one_second_bucket_can_reset_during_subsecond_observation(monkeypatch):
    check, state, _ = await exercise(monkeypatch, behavior="short_bucket_reset")
    summary = check.metrics["gateway_policy"]
    assert [record.http_status for record in state.records if record.identity == "limited"] == [200, 200, 429, 429, 200]
    assert summary["peer_continuation"]
    assert check.status == "inconclusive"
    assert summary["qualification"] == "unverified"


@pytest.mark.parametrize("mode", ["key_rpm", "priority_rpm"])
async def test_unknown_429_is_not_policy_enforcement_or_failure(monkeypatch, mode):
    check, _, _ = await exercise(monkeypatch, mode, behavior="unknown")
    assert check.status == "inconclusive"
    assert check.metrics["gateway_policy"]["qualification"] == "unverified"


@pytest.mark.parametrize("mode,attributed", [("key_rpm", "key_rpm"), ("priority_rpm", "priority_pool")])
async def test_mixed_affected_rejections_leave_admissions_unverified(monkeypatch, mode, attributed):
    check, _, _ = await exercise(monkeypatch, mode, behavior="mixed_rejections")
    summary = check.metrics["gateway_policy"]
    affected = summary["users"][0]
    assert affected["admitted"] == 2 and affected["rejected"] == 3
    assert [row["policy"]["policy_rejection"] for row in affected["evidence"] if row["http_status"] == 429] == [
        attributed, "unknown", "unknown"]
    assert summary["peer_continuation"]
    assert check.status == "inconclusive"
    assert summary["qualification"] == "unverified"


async def test_unknown_window_cannot_certify_priority(monkeypatch):
    check, _, _ = await exercise(monkeypatch, "priority_rpm", window_state="unknown")
    assert check.status == "inconclusive"


async def test_two_aliases_with_one_credential_are_unverified(monkeypatch):
    check, state, seen = await exercise(monkeypatch, behavior="duplicate_credentials")
    assert check.status == "inconclusive"
    assert check.metrics["gateway_policy"]["qualification"] == "unverified"
    assert not check.metrics["gateway_policy"]["identities_distinct"]
    assert not state.records and not seen


async def test_priority_cached_saturation_is_unverified(monkeypatch):
    check, _, _ = await exercise(monkeypatch, "priority_rpm", saturation_cache_seconds=5)
    assert check.status == "inconclusive"


async def test_priority_without_actual_overlap_is_unverified(monkeypatch):
    from giraffe.gateway_policy import summarize
    check, state, _ = await exercise(monkeypatch, "priority_rpm")
    for index, record in enumerate(state.records):
        record.dispatch_ms, record.completed_ms = index*100, index*100+10
    summary = summarize(state.config.gateway_policy, state.observations["proxy"]["gateway_policy"], state.records)
    assert summary["status"] == "inconclusive"
    assert not summary["overlap_observed"]


async def test_priority_missing_actual_work_is_unverified(monkeypatch):
    check, _, _ = await exercise(monkeypatch, "priority_rpm", behavior="missing_usage")
    assert check.status == "inconclusive"


@pytest.mark.parametrize("mode", ["key_rpm", "priority_rpm"])
@pytest.mark.parametrize("behavior", ["overadmit", "early"])
async def test_attributed_policy_violation_is_not_missing_evidence(monkeypatch, mode, behavior):
    check, _, _ = await exercise(monkeypatch, mode, behavior=behavior)
    assert check.status == "fail"
    assert check.metrics["gateway_policy"]["qualification"] == "observed_failure"


async def test_no_rejection_is_unexercised_not_pass(monkeypatch):
    check, _, _ = await exercise(monkeypatch, behavior="ignore")
    assert check.status == "inconclusive"
    assert check.metrics["gateway_policy"]["qualification"] == "unexercised"


async def test_duration_cancels_work_and_releases_every_slot(monkeypatch):
    check, state, seen = await exercise(monkeypatch, duration_seconds=.025)
    assert check.status == "inconclusive"
    assert len(seen) < 13
    assert len(seen) == len(state.records)
    assert state.slots.qsize() == 2


async def test_request_budget_bounds_all_identities(monkeypatch):
    from giraffe.gateway_policy import execute, result
    from tests.test_runner import FakeClient

    monkeypatch.setenv("LIMITED", "limited-secret")
    monkeypatch.setenv("PEER", "peer-secret")
    cfg = configuration().model_copy(update={"max_requests": 2})
    state = runner._Run(cfg, None, None)
    await execute(state, cfg.targets[0], FakeClient(cfg.targets[0], cfg))
    assert len(state.records) == 2
    assert result(state, cfg.targets[0]).status == "inconclusive"
    assert state.slots.qsize() == 2


async def test_unsupported_gateway_dispatches_nothing(monkeypatch):
    check, _, seen = await exercise(monkeypatch, gateway="unsupported")
    assert seen == []
    assert check.metrics["gateway_policy"]["qualification"] == "unavailable"


@pytest.mark.usefixtures("local_tokenizer")
def test_policy_reports_exports_ui_and_baseline(tmp_path, capsys, monkeypatch):
    from giraffe.reporting import write_report, reproduction_export, compare_baseline
    from tests.test_ux_catalogue import browser_logic
    check, report, _ = asyncio.run(exercise(monkeypatch, "priority_rpm", full=True))
    json_path = write_report(report, tmp_path)
    from giraffe.cli import _print_result
    _print_result(report, json_path, None, {}, directory=tmp_path)
    saved_policy = next(item for item in json.loads(json_path.read_text())["checks"]
                        if item["id"] == "gateway_policy")
    assert saved_policy["metrics"]["gateway_policy"]["users"][0]["rejected"] == 3
    assert saved_policy["metrics"]["gateway_policy"]["settings"]["window_state"] == "isolated_fresh_single_counter"
    exported = reproduction_export(report)
    assert exported["gateway_policy"]["proxy"]["settings"]["capability"] == "priority_rpm"
    assert exported["gateway_policy"]["proxy"]["settings"]["window_state"] == "isolated_fresh_single_counter"
    assert "limited-secret" not in json.dumps(exported)
    assert "limited: 2 admitted, 3 rejected" in capsys.readouterr().out
    matched = compare_baseline(report, report.model_copy(deep=True))
    assert matched.baseline["status"] == "pass", matched.baseline
    rows = matched.baseline["targets"][0]["comparisons"]
    assert len([row for row in rows if row["metric"] == "policy_acceptance"]) == 1
    different = report.model_copy(deep=True)
    different.manifest["config"]["gateway_policy"]["duration_seconds"] = 1
    assert compare_baseline(report, different).baseline["status"] == "inconclusive"
    different = report.model_copy(deep=True)
    different.manifest["config"]["targets"][0]["test_identities"]["peer"]["api_key_env"] = "OTHER_PEER"
    assert compare_baseline(report, different).baseline["status"] == "inconclusive"
    browser_logic('const policy='+json.dumps(check.metrics["gateway_policy"])+r''';
const check=bootstrap.checks.find(c=>c.id==='gateway_policy');
const markup=renderTestCard(check,config);
assert.match(markup,/gateway_policy_users/);
assert.match(markup,/value="isolated_fresh_single_counter" selected/);
assert.match(markup,/name="gateway_policy_named_reservations_confirmed"/);
const values=new FormData();values.set('gateway_policy_rendered','1');
values.set('gateway_policy_users','limited, 6, 2, low\npeer, 8, 8, high');
values.set('gateway_policy_window_state','isolated_fresh_single_counter');
values.set('gateway_policy_named_reservations_confirmed','false');
const changed=configureGatewayPolicy(config,values);
assert.equal(changed.gateway_policy.users[0].requests,6);
assert.equal(changed.gateway_policy.model_rpm,10);
assert.equal(changed.gateway_policy.window_state,'isolated_fresh_single_counter');
assert.equal(changed.gateway_policy.named_reservations_confirmed,false);
const result=renderGatewayPolicyResults(policy);
assert.match(result,/limited/);assert.match(result,/observed/);
assert.match(result,/Actual input tokens/);assert.doesNotMatch(result,/limited-secret/);
const comparison=comparisonTable([{metric:'policy_acceptance',aggregation:'observed',status:'pass',current:'observed',baseline:'observed',current_samples:5,baseline_samples:5}]);
assert.match(comparison,/Policy evidence/);assert.doesNotMatch(comparison,/Median|No material regression/);
''', RunConfig.model_validate(report.manifest["config"]))


def test_parser_never_persists_raw_rate_limit_identity():
    from giraffe.gateway_response import response_evidence
    body = json.dumps({"error": {"type": "throttling_error", "code": "429", "message":
        f"Rate limit exceeded for api_key: {LIMITED_KEY_HASH}. Limit type: requests. Current limit: 2, Remaining: 0. Limit resets at: 2026-01-01 00:00:00 UTC"}}).encode()
    assert response_evidence(429, body).policy_rejection == "unknown"
    evidence = response_evidence(429, body, expected_key_hash=LIMITED_KEY_HASH)
    assert evidence.policy_rejection == "key_rpm"
    assert evidence.request_limit == 2
    assert LIMITED_KEY_HASH not in evidence.model_dump_json()


@pytest.mark.parametrize("body", [b'[]', b'{"error":[]}', b'{"error":{"type":[],"code":[]}}', b'['*1200+b']'*1200])
def test_malformed_policy_evidence_is_unknown(body):
    from giraffe.gateway_response import response_evidence
    assert response_evidence(429, body).policy_rejection == "unknown"


@pytest.mark.parametrize("excluded", ["not_dispatched", "budget_exhausted"])
def test_excluded_local_outcomes_do_not_count_as_gateway_failures_or_pass(monkeypatch, excluded):
    from giraffe.gateway_policy import summarize
    from giraffe.request_outcome import preparation_failure_reason
    from tests.virtual_clock import run_virtual

    _, state, _ = run_virtual(monkeypatch, exercise(monkeypatch))
    record = next(record for record in state.records if record.identity == "peer" and record.valid)
    if excluded == "not_dispatched":
        extra = record.model_copy(update=dict(
            id="excluded", status="failed", valid=False, not_dispatched=True, dispatch_ms=None))
    else:
        extra = record.model_copy(update=dict(
            id="excluded", status="failed", valid=False, finish_reason="length",
            output="", reasoning="thinking", error="response contained no useful answer output", error_code="no_answer_output"))
    records = [*state.records, extra]
    why = []
    summary = summarize(state.config.gateway_policy, state.observations["proxy"]["gateway_policy"], records, why)
    # Hand-built record: the excluded sentence's label leads, in summary["reasons"] order.
    assert [item.code for item in why] == (["not_dispatched", "policy_timing_unavailable"]
                                           if excluded == "not_dispatched" else ["reasoning_budget_exhausted"])
    peer = next(user for user in summary["users"] if user["identity"] == "peer")
    assert peer["other_failures"] == 0
    original = summarize(state.config.gateway_policy, state.observations["proxy"]["gateway_policy"], state.records)
    sent = next(user for user in original["users"] if user["identity"] == "peer")["dispatched"]
    assert peer["dispatched"] == sent + (excluded != "not_dispatched")
    assert summary["status"] == "inconclusive"
    if excluded == "not_dispatched":
        assert preparation_failure_reason(records) in summary["reasons"]


@pytest.mark.parametrize("behavior", ["overadmit", "early"])
def test_local_preparation_failure_does_not_hide_proven_gateway_violation(monkeypatch, behavior):
    from giraffe.gateway_policy import summarize
    from tests.virtual_clock import run_virtual

    _, state, _ = run_virtual(monkeypatch, exercise(monkeypatch, behavior=behavior))
    original = next(record for record in state.records if record.identity == "limited")
    extra = original.model_copy(update=dict(
        id="not-sent", status="failed", valid=False, not_dispatched=True, dispatch_ms=None))
    why = []
    summary = summarize(state.config.gateway_policy, state.observations["proxy"]["gateway_policy"],
                        [*state.records, extra], why)
    assert summary["status"] == "fail"
    assert [item.code for item in why] == [
        "policy_limit_exceeded" if behavior == "overadmit" else "rejected_before_allowance"]
    assert summary["qualification"] == "observed_failure"
    original_summary = summarize(state.config.gateway_policy, state.observations["proxy"]["gateway_policy"],
                                 state.records)
    assert summary["reasons"] == original_summary["reasons"]
