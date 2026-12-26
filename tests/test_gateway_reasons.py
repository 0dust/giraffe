"""PR 7: the gateway verdicts' reasons (access, policy, attribution), from real runs where one exists."""
import asyncio
import json

import httpx
import pytest

from giraffe import reason_codes as rc, states
from giraffe.client import LLMClient
from giraffe.models import RequestRecord, RunConfig
from giraffe.runner import _Run, run_suite
from tests.reasons import assert_reason_codes, assert_reasons
from tests.test_gateway_access import config as access_config
from tests.virtual_clock import run_virtual

ACCESS_UNVERIFIED = ("Access policy unverified: configure a supported profile and complete allow/deny cases "
                     "with available test identities.")
OK = {"choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]}


def _transport(monkeypatch, handler):
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))


def _edit_replies(monkeypatch, edit):
    """Wrap the fake gateway a test fixture installs: ``edit(request, reply)`` returns a replacement or None."""
    original = httpx.MockTransport

    class Edited(original):
        def __init__(self, handler):
            async def edited(request):
                reply = handler(request)
                if asyncio.iscoroutine(reply):
                    reply = await reply
                return edit(request, reply) or reply
            super().__init__(edited)

    monkeypatch.setattr(httpx, "MockTransport", Edited)


def _nth_post(identity, nth, replace):
    """An ``edit`` that replaces the ``nth`` reply the gateway sends to ``identity`` (counted from 1)."""
    seen = []

    def edit(request, reply):
        if request.method == "POST" and request.headers.get("authorization") == f"Bearer {identity}-secret":
            seen.append(reply)
            if len(seen) == nth:
                return replace(reply)
        return None
    return edit


def _budget_exhausted(reply):
    """The same reply, ended by Giraffe's output budget with reasoning and no answer."""
    body = json.loads(reply.content)
    body["choices"] = [{"message": {"role": "assistant", "content": "", "reasoning_content": "thinking"},
                        "finish_reason": "length"}]
    headers = {name: value for name, value in reply.headers.items()
               if name.lower() not in {"content-length", "content-type"}}
    return httpx.Response(200, headers=headers, json=body)


def _access_handler(deny):
    def handler(request):
        if request.method != "POST":
            return httpx.Response(404)
        if request.headers.get("authorization") == "Bearer deny-secret":
            return deny(request)
        return httpx.Response(200, json=OK)
    return handler


def _keys(monkeypatch, allow="allow-secret", deny="deny-secret"):
    for name, value in (("ALLOW_KEY", allow), ("DENY_KEY", deny)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def _suite_check(monkeypatch, cfg, check_id, **kwargs):
    """The check of a full ``run_suite`` on virtual time (the runtime gate G1 runs inside)."""
    found = []

    async def scenario():
        report = await run_suite(cfg, **kwargs)
        found.append((report, next(check for check in report.checks if check.id == check_id)))

    run_virtual(monkeypatch, scenario())
    return found[0]


def _executed_access(monkeypatch, cfg, prepare=None):
    """gateway_access.execute then result, on virtual time (result is called directly: no G1)."""
    from giraffe.gateway_access import execute, result
    state = _Run(cfg, None, None)

    async def scenario():
        async with LLMClient(cfg.targets[0], cfg) as client:
            if prepare is not None:
                prepare(client)
            await execute(state, cfg.targets[0], client)

    run_virtual(monkeypatch, scenario())
    return result(state, cfg.targets[0])


# --- gateway_access ------------------------------------------------------------------------------

def test_access_granted_to_a_denied_case_is_a_policy_mismatch(monkeypatch):
    _keys(monkeypatch)
    _transport(monkeypatch, _access_handler(lambda request: httpx.Response(200, json=OK)))
    _, check = _suite_check(monkeypatch, access_config(retention="all"), "gateway_access")
    assert check.status == "fail"
    assert_reasons(check, "access_policy_mismatch", sentence="Observed access differs from the declared policy.",
                   count=1, evidence=["valid_completion"])
    assert len(check.reasons) == 1


ONE_ALLOW_CASE = {"profile": "litellm", "cases": [{"name": "only", "identity": "allowed", "expected": "allow"}]}


@pytest.mark.parametrize(("change", "code", "params"), [
    ({"gateway_access": None}, "gateway_not_configured", {}),
    ({"gateway_access": {"profile": "other-gateway", "cases": []}}, "gateway_not_configured", {}),
    ({"max_requests": 1}, "budget_limited", {}),
    ({"gateway_access": ONE_ALLOW_CASE}, "access_matrix_incomplete", {"expected_values": ["allow"]}),
])
def test_one_generic_access_sentence_names_its_cause(monkeypatch, change, code, params):
    """E11: the same summary for no configuration, a spent budget and a one-sided matrix."""
    _keys(monkeypatch)
    _transport(monkeypatch, _access_handler(lambda request: httpx.Response(401, json={
        "error": {"type": "token_not_found_in_db"}})))
    check = _executed_access(monkeypatch, RunConfig.model_validate({**access_config().model_dump(), **change}))
    assert check.status == "inconclusive" and check.summary == ACCESS_UNVERIFIED
    assert_reasons(check, code, sentence="Access policy unverified: configure a supported profile", **params)
    assert len(check.reasons) == 1


def test_a_one_sided_matrix_leads_and_lists_its_unverified_cases(monkeypatch):
    _keys(monkeypatch, allow=None)
    check = _executed_access(monkeypatch, RunConfig.model_validate({**access_config().model_dump(),
                                                             "gateway_access": ONE_ALLOW_CASE}))
    assert_reason_codes(check, [("access_matrix_incomplete", {"expected_values": ["allow"]}),
                                ("identity_credentials_unavailable", {"identity": "allowed"})])


def test_missing_identities_name_the_first_unavailable_one(monkeypatch):
    _keys(monkeypatch, allow=None, deny=None)
    check = _executed_access(monkeypatch, access_config())
    # undecided: owner's list
    assert_reasons(check, "identity_credentials_unavailable", sentence="Access policy unverified: configure a supported profile", identity="allowed")
    assert_reason_codes(check, [("identity_credentials_unavailable", {"identity": "allowed"})])


def test_an_unsupported_access_profile_is_named(monkeypatch):
    _keys(monkeypatch)
    check = _executed_access(monkeypatch, RunConfig.model_validate({**access_config().model_dump(), "gateway_access": {
        **access_config().gateway_access.model_dump(), "profile": "other-gateway"}}))
    assert_reasons(check, "gateway_profile_unsupported", sentence="Access policy unverified: configure a supported profile")
    assert len(check.reasons) == 1


@pytest.mark.parametrize(("status", "code"), [(500, "incomplete_or_unsupported_response"),
                                               (None, "incomplete_or_unsupported_response")])
def test_an_unusable_denial_names_the_request(monkeypatch, status, code):
    _keys(monkeypatch)

    def deny(request):
        if status is None:
            raise httpx.ConnectError("refused")
        return httpx.Response(status, json={"error": {"type": "internal"}})

    _transport(monkeypatch, _access_handler(deny))
    report, check = _suite_check(monkeypatch, access_config(retention="all"), "gateway_access")
    denied = check.metrics["gateway_access"]["cases"][1]
    assert check.status == "inconclusive"
    if status is None:
        assert_reasons(check, code, sentence="Access policy unverified: configure a supported profile", request_id=denied["request_id"])
        assert "http_status" not in check.reasons[0].params
    else:
        assert_reasons(check, code, sentence="Access policy unverified: configure a supported profile", request_id=denied["request_id"], http_status=500)


@pytest.mark.parametrize(("count", "group", "code"), [("1", None, "fallback_reported"),
                                                       ("0", "internal-backup", "model_group_mismatch")])
def test_routing_evidence_names_the_request(monkeypatch, count, group, code):
    _keys(monkeypatch)

    def handler(request):
        if request.method != "POST":
            return httpx.Response(404)
        if request.headers["authorization"] == "Bearer deny-secret":
            return httpx.Response(401, json={"error": {"type": "token_not_found_in_db"}})
        headers = {key: value for key, value in {"x-litellm-attempted-fallbacks": count,
                                                 "x-litellm-model-group": group}.items() if value is not None}
        return httpx.Response(200, headers=headers, json=OK)

    _transport(monkeypatch, handler)
    _, check = _suite_check(monkeypatch, access_config(retention="all"), "gateway_access")
    assert_reasons(check, code, sentence="Access policy unverified: configure a supported profile",
                   request_id=check.metrics["gateway_access"]["cases"][0]["request_id"])
    assert len(check.reasons) == 1


def test_a_credential_changed_after_preflight_names_its_identity(monkeypatch):
    _keys(monkeypatch)
    _transport(monkeypatch, _access_handler(lambda request: httpx.Response(401, json={
        "error": {"type": "token_not_found_in_db"}})))

    def progress(event):
        if event["event"] == "request_completed" and event["request"]["fixture_id"] == "gateway-access-valid":
            monkeypatch.setenv("DENY_KEY", "allow-secret")

    _, check = _suite_check(monkeypatch, access_config(retention="all"), "gateway_access", progress=progress)
    assert_reasons(check, "identity_changed", sentence="Access policy unverified: configure a supported profile", identity="denied")
    assert len(check.reasons) == 1


@pytest.mark.parametrize(("auth_header", "code", "params"), [
    ("X-Proxy-Key", "credentials_not_distinct", {}),
    (None, "auth_header_unverified", {"identity": "allowed"}),
])
def test_unqualified_identity_headers_are_named(monkeypatch, auth_header, code, params):
    monkeypatch.setenv("ALLOW_KEY", "front-allow-secret")
    monkeypatch.setenv("DENY_KEY", "front-deny-secret")
    monkeypatch.setenv("SHARED_GATEWAY", "Bearer gateway-secret")
    value = access_config().model_dump()
    value["gateway_access"]["auth_header"] = auth_header
    for alias in ("allowed", "denied"):
        value["targets"][0]["test_identities"][alias]["headers_env"] = {"X-Proxy-Key": "SHARED_GATEWAY"}
    _transport(monkeypatch, lambda request: httpx.Response(404))
    _, check = _suite_check(monkeypatch, RunConfig.model_validate(value), "gateway_access")
    assert_reasons(check, code, sentence="Access policy unverified: configure a supported profile", **params)
    assert len(check.reasons) == 1


def test_a_cancelled_probe_leads_and_the_unsent_case_follows(monkeypatch):
    async def scenario():
        from giraffe.gateway_access import execute, result
        cfg = access_config(retention="all")
        cfg.targets[0].test_identities["allowed"].api_key_env = None
        monkeypatch.setenv("DENY_KEY", "deny-secret")
        entered = asyncio.Event()

        async def handler(request):
            entered.set()
            await asyncio.Event().wait()

        _transport(monkeypatch, handler)
        run = _Run(cfg, None, None)
        async with LLMClient(cfg.targets[0], cfg) as client:
            task = asyncio.create_task(execute(run, cfg.targets[0], client))
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        check = result(run, cfg.targets[0])
        assert_reasons(check, "cancelled", sentence="Access policy unverified: configure a supported profile")
        assert_reason_codes(check, ["cancelled", "unfinished"])

    run_virtual(monkeypatch, scenario())


def test_an_unprepared_probe_leads_and_the_stopped_case_names_the_stop(monkeypatch):
    _keys(monkeypatch)

    def invalid_request(*args, **kwargs):
        raise ValueError("invalid request inputs")

    check = _executed_access(monkeypatch, access_config(stop_after_errors=1), lambda client: monkeypatch.setattr(
        client._client, "build_request", invalid_request))
    assert_reasons(check, "not_dispatched", sentence="Access policy unverified: configure a supported profile")
    assert_reason_codes(check, ["not_dispatched", ("error_threshold_reached", {"max_errors": 1})])


def test_a_passed_matrix_with_an_unprepared_access_request_is_not_dispatched():
    """Hand-built (enum D37: likely unreachable): every case observed, yet a gateway_access request was
    not prepared. A real not-dispatched probe always leaves its own case unverified."""
    from giraffe.gateway_access import result
    cfg = access_config()
    run = _Run(cfg, None, None)
    run.observations["proxy"]["gateway_access"] = {"cases": [
        {"name": "valid", "identity": "allowed", "expected": "allow", "observed": "allow", "status": "pass",
         "reason": "valid_completion", "http_status": 200, "request_id": "a"},
        {"name": "invalid", "identity": "denied", "expected": "deny", "observed": "deny", "status": "pass",
         "reason": "gateway_authentication", "http_status": 401, "request_id": "b"}]}
    run.records = [RequestRecord(id="c", target="proxy", fixture_id="f", scenario="gateway_access",
                                 check_ids=["gateway_access"], started_at="now", status="failed", valid=False,
                                 not_dispatched=True)]
    check = result(run, cfg.targets[0])
    assert_reasons(check, "not_dispatched", sentence="1 request(s) could not be prepared locally and were not sent")
    assert len(check.reasons) == 1


def test_the_access_case_table_covers_every_unverified_case_reason():
    """Every reason an unverified case row can hold is mapped (table B2); evidence literals never are."""
    assert rc.GATEWAY_ACCESS_EVIDENCE < set(states.GATEWAY_ACCESS_REASONS)
    assert set(rc.GATEWAY_ACCESS_CASE_REASONS) == (
        set(states.GATEWAY_ACCESS_REASONS) - rc.GATEWAY_ACCESS_EVIDENCE - {"run_stopped"})


# --- gateway_policy ---------------------------------------------------------------------------------

def _policy(monkeypatch, mode="key_rpm", **kwargs):
    from tests.test_gateway_policy import exercise
    found = []

    async def scenario():
        found.append(await exercise(monkeypatch, mode, **kwargs))

    run_virtual(monkeypatch, scenario())
    return found[0]


_USERS = [dict(identity="limited", requests=5, rpm=2, priority="low"), dict(identity="peer", requests=8, rpm=8,
                                                                            priority="high")]
POLICY_CASES = [
    ("key_rpm", {"behavior": "overadmit"}, "policy_limit_exceeded", {"limit": "rpm_allowance", "admitted": 3, "allowance": 2},
     "Admitted requests exceeded the declared RPM allowance in the isolated window."),
    ("priority_rpm", {"behavior": "overadmit"}, "policy_limit_exceeded", {"limit": "model_rpm", "admitted": 11,
                                                                          "allowance": 10},
     "Total admitted requests exceeded the declared model RPM in the isolated window."),
    ("key_rpm", {"behavior": "early"}, "rejected_before_allowance", {"prior_admissions": 1, "declared_rpm": 2},
     "Attributed rejection occurred before the declared RPM allowance was served."),
    ("key_rpm", {"behavior": "unknown"}, "rejection_not_attributed_to_policy", {"unattributed": 3, "some_attributed": False},
     "Rejection does not identify the declared gateway policy."),
    ("priority_rpm", {"behavior": "mixed_rejections"}, "rejection_not_attributed_to_policy",
     {"unattributed": 2, "some_attributed": True},
     "Affected identity received 429 responses that do not identify the declared gateway policy."),
    ("key_rpm", {"behavior": "short_bucket_reset"}, "policy_window_not_established", {},
     "Cannot establish a single policy window from Retry-After and the observation duration."),
    ("priority_rpm", {"window_state": "unknown"}, "policy_window_not_established",
     {"window_state": "unknown", "gateway_version_missing": False},
     "Gateway version or isolated fresh single-target policy window is unknown."),
    ("key_rpm", {"gateway_version": None}, "policy_window_not_established",
     {"window_state": "isolated_fresh_single_counter", "gateway_version_missing": True},
     "Gateway version or isolated fresh single-target policy window is unknown."),
    ("key_rpm", {"window_state": "isolated_fresh"}, "operator_confirmation_missing", {"confirmation": "limiter_counter"},
     "Policy qualification requires an operator-confirmed authoritative limiter counter."),
    ("priority_rpm", {"named_reservations_confirmed": False}, "operator_confirmation_missing",
     {"confirmation": "named_reservations"},
     "Operator confirmation of distinct configured named reservations is required."),
    ("key_rpm", {"behavior": "duplicate_credentials"}, "credentials_not_distinct", {},
     "Distinct authenticated test credentials could not be established locally."),
    ("priority_rpm", {"saturation_cache_seconds": 5}, "saturation_cache_nonzero", {"saturation_cache_seconds": 5.0},
     "Cached saturation can differ between gateway nodes; this check requires zero cache delay."),
    ("priority_rpm", {"behavior": "missing_usage"}, "priority_evidence_incomplete", {"missing": "comparable_work"},
     "Comparable actual token work and overlapping requests are required for priority observations."),
    ("priority_rpm", {"behavior": "different_pool"}, "priority_evidence_incomplete", {"missing": "model_pool"},
     "A common resolved model pool is not established by the priority evidence."),
    ("priority_rpm", {"behavior": "conflicting_model_tpm"}, "declared_limits_contradicted", {"limit": "model_tpm"},
     "Model TPM configuration differs between rejections in the isolated window."),
    ("key_rpm", {"users": [{**_USERS[0], "rpm": 3}, _USERS[1]]}, "declared_limits_contradicted",
     {"limit": "key_rpm", "declared_rpm": 3}, "Gateway key limit differs from the declared RPM."),
    ("key_rpm", {"behavior": "cached_response"}, "gateway_cache_hit_reported", {"cached_requests": 10},
     "Gateway reported a cached completion, so this policy probe could not verify fresh work."),
    ("key_rpm", {"behavior": "ignore"}, "no_policy_rejection_observed", {},
     "No attributed policy rejection was observed within offered work."),
    ("key_rpm", {"behavior": "malformed_affected_admission"}, "traffic_interrupted_or_failed",
     {"cancelled": 0, "other_failures": 1, "complete": True},
     "Traffic was interrupted or non-policy failures left incomplete evidence."),
    ("key_rpm", {"duration_seconds": .05}, "traffic_interrupted_or_failed",
     {"cancelled": 2, "other_failures": 0, "complete": False},
     "Traffic was interrupted or non-policy failures left incomplete evidence."),
    ("priority_rpm", {"early_peer_admissions": 8}, "peer_continuation_not_observed", {},
     "Peer service after policy rejection was not observed within the same window."),
    ("tpm_rpm", {}, "gateway_capability_unsupported", {}, "Selected gateway capability is unsupported."),
    ("priority_rpm", {"full": True, "users": [_USERS[0], {**_USERS[1], "priority": "default_pool"}]},
     "priority_default_pool_declared", {},
     "LiteLLM reserves default_pool for unreserved traffic. Use distinct named reservations."),
    ("key_rpm", {"full": True, "restart": True}, "policy_run_not_isolated", {},
     "Policy qualification requires one target and only policy traffic, with no restart readiness probes."),
]


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize(("mode", "kwargs", "code", "params", "sentence"), POLICY_CASES)
def test_policy_branch_leads_with_its_code(monkeypatch, mode, kwargs, code, params, sentence):
    check, *_ = _policy(monkeypatch, mode, **kwargs)
    assert_reasons(check, code, sentence=sentence, **params)
    assert_reason_codes(check, [(code, params)])


BUDGET_SENTENCE = "Some responses exhausted Giraffe's output budget before an answer; policy evidence is incomplete."
PREPARATION_SENTENCE = "1 request(s) could not be prepared locally and were not sent"


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize(("mode", "kwargs", "code", "params", "sentence"), [
    ("key_rpm", {"behavior": "overadmit"}, "policy_limit_exceeded", {"limit": "rpm_allowance", "admitted": 3, "allowance": 2},
     "Admitted requests exceeded the declared RPM allowance in the isolated window."),
    # One limited admission more than POLICY_CASES: the peer reply ended by the budget is no admission.
    ("priority_rpm", {"behavior": "overadmit", "admitted_affected": 4}, "policy_limit_exceeded",
     {"limit": "model_rpm", "admitted": 11, "allowance": 10},
     "Total admitted requests exceeded the declared model RPM in the isolated window."),
    ("key_rpm", {"behavior": "early"}, "rejected_before_allowance", {"prior_admissions": 1, "declared_rpm": 2},
     "Attributed rejection occurred before the declared RPM allowance was served."),
])
def test_a_policy_fail_labels_its_budget_sentence_after_the_lead(monkeypatch, mode, kwargs, code, params, sentence):
    """Row A17: a fail states [reason, budget?]; the first peer reply ends at Giraffe's output budget."""
    _edit_replies(monkeypatch, _nth_post("peer", 1, _budget_exhausted))
    check, run, _ = _policy(monkeypatch, mode, **kwargs)
    assert any(record.error_code == "reasoning_budget_exhausted" for record in run.records)
    assert check.status == "fail"
    assert check.summary == f"{sentence} {BUDGET_SENTENCE}"
    assert_reasons(check, code, sentence=sentence, **params)
    assert_reason_codes(check, [(code, params), "reasoning_budget_exhausted"])


@pytest.mark.usefixtures("local_tokenizer")
def test_both_excluded_policy_sentences_are_labelled_in_order(monkeypatch):
    """A request that could not be prepared and a reply ended by the output budget each keep their label."""
    _edit_replies(monkeypatch, _nth_post("peer", 1, _budget_exhausted))
    build_request, built = httpx.AsyncClient.build_request, []

    def unprepared_fourth(self, method, url, *args, **kwargs):
        if method == "POST":
            built.append(url)
            if len(built) == 4:
                raise ValueError("invalid request inputs")
        return build_request(self, method, url, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "build_request", unprepared_fourth)
    check, run, _ = _policy(monkeypatch)
    assert sum(record.not_dispatched for record in run.records) == 1
    assert check.status == "inconclusive"
    assert check.summary.index(PREPARATION_SENTENCE) < check.summary.index(BUDGET_SENTENCE)
    assert_reasons(check, "not_dispatched", sentence="1 request(s) could not be prepared locally and were not sent")
    assert_reason_codes(check, ["not_dispatched", "reasoning_budget_exhausted",
                                ("policy_timing_unavailable", {"records_outside_window": 1})])


@pytest.mark.usefixtures("local_tokenizer")
def test_peer_rejection_names_the_rejected_peer_alias(monkeypatch):
    """The gateway sends one 429 to the peer; later peer replies still show continued service."""
    _edit_replies(monkeypatch, _nth_post("peer", 1, lambda reply: httpx.Response(
        429, json={"error": {"type": "throttling_error", "code": "429", "message": "busy"}})))
    check, run, _ = _policy(monkeypatch)
    assert [record.http_status for record in run.records if record.identity == "peer"].count(429) == 1
    assert_reasons(check, "peer_rejected",
                   sentence="Peer rejections prevent establishing continued service within declared limits.",
                   count=1)
    assert_reason_codes(check, [("peer_rejected", {"count": 1})])


@pytest.mark.usefixtures("local_tokenizer")
def test_a_failed_first_limited_request_leaves_prior_admissions_uncertain(monkeypatch):
    """The gateway answers the first limited request with a 500: it may still have been charged."""
    _edit_replies(monkeypatch, _nth_post("limited", 1, lambda reply: httpx.Response(
        500, json={"error": {"type": "internal_error"}})))
    check, run, _ = _policy(monkeypatch)
    assert [record.http_status for record in run.records if record.identity == "limited"][0] == 500
    assert_reasons(check, "prior_admissions_uncertain",
                   sentence="Prior requests with unknown admission could have consumed the declared RPM allowance.",
                   prior_admissions=1, uncertain_prior=1)
    assert_reason_codes(check, [("prior_admissions_uncertain", {"prior_admissions": 1, "uncertain_prior": 1})])


def _unprepared_nth_post(monkeypatch, nth):
    """The ``nth`` policy request (counted from 1) cannot be prepared locally and is never sent."""
    build_request, built = httpx.AsyncClient.build_request, []

    def unprepared(self, method, url, *args, **kwargs):
        if method == "POST":
            built.append(url)
            if len(built) == nth:
                raise ValueError("invalid request inputs")
        return build_request(self, method, url, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "build_request", unprepared)


def _with_header(name, value=None):
    """A ``replace`` that drops header ``name`` from the reply, or sets it to ``value``."""
    def replace(reply):
        headers = {key: item for key, item in reply.headers.items() if key.lower() not in {"content-length", name}}
        if value is not None:
            headers[name] = value
        return httpx.Response(reply.status_code, headers=headers, content=reply.content)
    return replace


def _priority_admission(priority, reservation):
    """A ``replace``: the gateway admits the request with complete v3 priority evidence."""
    def replace(reply):
        from tests.test_gateway_policy import MODEL_POOL
        return httpx.Response(200, headers={
            "x-litellm-priority": priority, "x-litellm-rate-limiter-version": "v3",
            "x-ratelimit-priority_model-limit-requests": str(reservation), "x-litellm-model-group": MODEL_POOL,
        }, json={"model": "test", "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}})
    return replace


@pytest.mark.usefixtures("local_tokenizer")
def test_timing_outside_the_window_without_a_recognised_rejection(monkeypatch):
    """The early timing branch: the gateway never rejects, and one request is never sent (no timing)."""
    _unprepared_nth_post(monkeypatch, 4)
    check, run, _ = _policy(monkeypatch, behavior="ignore")
    assert not any(record.http_status == 429 for record in run.records)
    assert sum(record.not_dispatched for record in run.records) == 1
    assert check.status == "inconclusive"
    assert check.summary.endswith("Policy request timing could not be established within the observation window.")
    assert_reasons(check, "not_dispatched", sentence="1 request(s) could not be prepared locally and were not sent")
    assert_reason_codes(check, ["not_dispatched", ("policy_timing_unavailable", {"records_outside_window": 1})])


@pytest.mark.usefixtures("local_tokenizer")
def test_configured_model_tpm_leaves_borrowing_unproven(monkeypatch):
    """Model TPM is configured; the limited identity is admitted once beyond its reservation (2), below
    the saturation crossing (3), so request counts alone cannot prove borrowing."""
    check, run, _ = _policy(monkeypatch, "priority_rpm", model_tpm="80", saturation_threshold=.3,
                            rejection_saturation=30.0, saturation_header="30.00%", peer_delay=.2, admitted_affected=3,
                            users=[dict(identity="limited", requests=4, rpm=2, priority="low"),
                                   dict(identity="peer", requests=5, rpm=8, priority="high")])
    assert [record.http_status for record in run.records if record.identity == "limited"] == [200, 200, 200, 429]
    assert check.status == "inconclusive"
    assert_reasons(check, "model_tpm_confounds_rpm", context="borrowing",
                   sentence="Model TPM is configured or unknown, so request counts cannot establish borrowing below saturation.")
    assert_reason_codes(check, [("model_tpm_confounds_rpm", {"context": "borrowing"})])


@pytest.mark.usefixtures("local_tokenizer")
def test_admission_after_the_priority_pool_rejection_fails(monkeypatch):
    """The gateway admits the limited identity's next request after its first recognised 429, while its
    admissions (3) are still within the allowance (the saturation crossing, 3)."""
    _edit_replies(monkeypatch, _nth_post("limited", 4, _priority_admission("low", 2)))
    check, run, _ = _policy(monkeypatch, "priority_rpm", saturation_threshold=.3,
                            users=[dict(identity="limited", requests=4, rpm=2, priority="low"),
                                   dict(identity="peer", requests=5, rpm=8, priority="high")])
    assert [record.http_status for record in run.records if record.identity == "limited"] == [200, 200, 429, 200]
    assert check.status == "fail"
    assert_reasons(check, "policy_limit_exceeded", limit="priority_pool",
                   sentence="A request dispatched after strict priority pool exhaustion was admitted in the same window.")
    assert_reason_codes(check, [("policy_limit_exceeded", {"limit": "priority_pool"})])


@pytest.mark.usefixtures("local_tokenizer")
def test_a_scoped_priority_limit_that_differs_from_the_reservation(monkeypatch):
    """The first peer admission reports a v3 priority limit of 5 against its declared reservation of 8."""
    _edit_replies(monkeypatch, _nth_post("peer", 1, _with_header("x-ratelimit-priority_model-limit-requests", "5")))
    check, _, _ = _policy(monkeypatch, "priority_rpm")
    assert check.status == "inconclusive"
    assert_reasons(check, "declared_limits_contradicted", limit="priority_limits_v3",
                   sentence="Scoped v3 priority RPM limits are missing or differ from the declared reservations.")
    assert_reason_codes(check, [("declared_limits_contradicted", {"limit": "priority_limits_v3"})])


@pytest.mark.usefixtures("local_tokenizer")
def test_an_admission_without_the_v3_limiter_header_has_no_resolved_pool(monkeypatch):
    """Without the v3 header an admission carries no resolved model pool, so the model-pool branch,
    earlier than the v3 one, names it."""
    _edit_replies(monkeypatch, _nth_post("peer", 1, _with_header("x-litellm-rate-limiter-version")))
    check, _, _ = _policy(monkeypatch, "priority_rpm")
    assert_reasons(check, "priority_evidence_incomplete", missing="model_pool",
                   sentence="A common resolved model pool is not established by the priority evidence.")
    assert_reason_codes(check, [("priority_evidence_incomplete", {"missing": "model_pool"})])


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("priority", [None, "high"])
def test_an_admission_that_does_not_confirm_its_priority_tier(monkeypatch, priority):
    """The first limited admission omits x-litellm-priority, or reports another tier than its declared one."""
    _edit_replies(monkeypatch, _nth_post("limited", 1, _with_header("x-litellm-priority", priority)))
    check, run, _ = _policy(monkeypatch, "priority_rpm")
    assert [record.http_status for record in run.records if record.identity == "limited"][0] == 200
    assert check.status == "inconclusive"
    assert_reasons(check, "priority_evidence_incomplete", missing="tier_confirmation",
                   sentence="Successful responses do not confirm each declared priority tier.")
    assert_reason_codes(check, [("priority_evidence_incomplete", {"missing": "tier_confirmation"})])


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("stop", ["duration", "endpoints_unresponsive"])
def test_a_run_stopped_before_the_deferred_policy_phase(monkeypatch, stop):
    """Two targets defer policy after shared traffic. The run stops during shared traffic (deadline, or
    both endpoints silent), so runner._deferred_policy marks each policy check unfinished, unsent."""
    from tests.test_gateway_policy import configuration
    raw = configuration(duration_seconds=.8).model_dump(mode="json")
    raw.update(checks=["serving", "gateway_policy"], stream=False, samples=2, max_memory_mb=0, max_duration_seconds=2,
               retention="all", max_requests=None, limits={"min_samples": 2})
    if stop == "endpoints_unresponsive":
        raw.update(unresponsive_after_failures=1, unresponsive_for_seconds=.3, request_timeout_seconds=.4)
    raw["targets"][0]["api_key_env"] = "SHARED"
    raw["targets"].append(dict(raw["targets"][0], name="second", url="http://second"))
    for name in ("SHARED", "LIMITED", "PEER"):
        monkeypatch.setenv(name, name.lower() + "-secret")
    sent = []

    async def handler(request):
        if request.method != "POST":
            return httpx.Response(404)
        sent.append(request.headers["authorization"])
        # Shared requests outlast the run deadline, or the request timeout (no response at all).
        await asyncio.sleep(.9 if stop == "duration" else 5)
        return httpx.Response(200, json=OK)

    _transport(monkeypatch, handler)
    report = run_virtual(monkeypatch, run_suite(RunConfig.model_validate(raw)))
    assert report.observations["stop_cause"]["kind"] == stop
    assert set(sent) == {"Bearer shared-secret"}
    policies = [check for check in report.checks if check.id == "gateway_policy"]
    assert [check.target for check in policies] == ["proxy", "second"]
    for check in policies:
        assert check.status == "inconclusive" and not check.evidence_ids
        assert_reasons(check, "gateway_not_exercised", sentence="No policy traffic was dispatched.", stopped_by=stop)
        assert_reason_codes(check, [("gateway_not_exercised", {"stopped_by": stop})])


def test_unconfigured_policy_is_gateway_not_configured(monkeypatch):
    from tests.test_gateway_policy import configuration
    cfg = configuration()
    cfg.gateway_policy = None
    report = run_virtual(monkeypatch, run_suite(cfg))
    check = next(check for check in report.checks if check.id == "gateway_policy")
    assert_reasons(check, "gateway_not_configured",
                   sentence="Gateway policy is not configured; declare identities, policy and offered work.")
    assert_reason_codes(check, ["gateway_not_configured"])


def test_deferred_policy_execution_error_is_internal_error(monkeypatch):
    """The deferred phase (runner._deferred_policy) records the error; the probes are made to raise."""
    from giraffe import gateway_policy, runner
    from tests.test_gateway_policy import configuration

    async def broken(run, target, client):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(gateway_policy, "execute", broken)
    monkeypatch.setenv("LIMITED", "limited-secret")
    monkeypatch.setenv("PEER", "peer-secret")
    cfg = configuration()
    run = _Run(cfg, None, None)
    run_virtual(monkeypatch, runner._deferred_policy(run, cfg.targets[0]))
    check = gateway_policy.result(run, cfg.targets[0])
    assert check.status == "inconclusive"
    assert_reasons(check, "internal_error", sentence="Gateway policy could not complete.")
    assert_reason_codes(check, ["internal_error"])


def test_missing_policy_credential_is_carried_from_execute(monkeypatch):
    monkeypatch.delenv("PEER", raising=False)
    from tests.test_gateway_policy import configuration
    cfg = configuration()
    _transport(monkeypatch, lambda request: httpx.Response(404))
    from giraffe.gateway_policy import execute, result

    async def scenario():
        run = _Run(cfg, None, None)
        async with LLMClient(cfg.targets[0], cfg, max_connections=2) as client:
            await execute(run, cfg.targets[0], client)
        return result(run, cfg.targets[0])

    monkeypatch.setenv("LIMITED", "limited-secret")
    check = run_virtual(monkeypatch, scenario())
    assert_reasons(check, "identity_credentials_unavailable",
                   sentence="Required policy identity credentials are unavailable.")
    assert_reason_codes(check, ["identity_credentials_unavailable"])


# --- gateway_attribution ----------------------------------------------------------------------------

def test_deferred_attribution_error_is_internal_error(monkeypatch):
    """The deferred phase (runner._deferred_attribution) records the error; the probes are made to raise."""
    from giraffe import gateway_attribution, runner
    from tests.test_gateway_attribution import config as attribution_config

    async def broken(run, target, client, *, deferred=False):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(gateway_attribution, "execute", broken)
    for name in ("ALICE", "BOB", "OBSERVER"):
        monkeypatch.setenv(name, "secret-" + name)
    cfg = attribution_config()
    run = _Run(cfg, None, None)
    run_virtual(monkeypatch, runner._deferred_attribution(run, cfg.targets[0]))
    check = gateway_attribution.result(run, cfg.targets[0])
    assert_reasons(check, "internal_error", sentence="Gateway attribution could not complete.")
    assert_reason_codes(check, ["internal_error"])


def test_attribution_without_an_observation_is_not_exercised():
    """A selected check whose phase never ran (a run stopped before it) has no observation."""
    from giraffe.gateway_attribution import result
    from tests.test_gateway_attribution import config as attribution_config
    cfg = attribution_config()
    check = result(_Run(cfg, None, None), cfg.targets[0])
    # undecided: owner's list
    assert_reasons(check, "gateway_not_exercised", sentence="Gateway attribution was not exercised.", stopped_by="none")
    assert_reason_codes(check, [("gateway_not_exercised", {"stopped_by": "none"})])


# --- A per-target stop label states this target's stop (_Run.halt_kind), not the run-wide kind ----------------

def _abort_endpoint(run, target):
    """Hand-set: this target's endpoint watchdog recorded an abort (run.endpoint_health)."""
    run.endpoint_health[target.name]["abort_reason"] = f"Endpoint {target.name} unresponsive"


@pytest.mark.parametrize("aborted", [False, True])
def test_attribution_not_exercised_names_this_targets_endpoint_abort(aborted):
    from giraffe.gateway_attribution import _run_stopped, result
    from tests.test_gateway_attribution import config as attribution_config
    cfg = attribution_config()
    run, target = _Run(cfg, None, None), cfg.targets[0]
    if aborted:
        _abort_endpoint(run, target)
    expected = "endpoints_unresponsive" if aborted else "none"
    check = result(run, target)
    assert_reasons(check, "gateway_not_exercised", sentence="Gateway attribution was not exercised.", stopped_by=expected)
    assert _run_stopped(run, target) == rc.reason("run_stopped", stop_kind=expected)


@pytest.mark.parametrize("aborted", [False, True])
def test_policy_not_exercised_names_this_targets_endpoint_abort(aborted):
    from giraffe.gateway_policy import result
    from tests.test_gateway_policy import configuration
    cfg = configuration()
    run, target = _Run(cfg, None, None), cfg.targets[0]
    if aborted:
        _abort_endpoint(run, target)
    expected = "endpoints_unresponsive" if aborted else "none"
    check = result(run, target)
    assert_reasons(check, "gateway_not_exercised", sentence="No policy traffic was dispatched.", stopped_by=expected)


@pytest.mark.parametrize("aborted", [False, True])
def test_access_run_stopped_case_names_this_targets_endpoint_abort(monkeypatch, aborted):
    """The error threshold is latched run-wide; with this target's endpoint aborted too, the case states that."""
    from giraffe.gateway_access import execute, result
    monkeypatch.setenv("ALLOW_KEY", "allow-secret")
    monkeypatch.setenv("DENY_KEY", "deny-secret")
    cfg = access_config(stop_after_errors=1)
    target = cfg.targets[0]

    async def body():
        run = _Run(cfg, None, None)
        async with LLMClient(target, cfg) as client:
            def invalid_request(*args, **kwargs):
                raise ValueError("invalid request inputs")
            monkeypatch.setattr(client._client, "build_request", invalid_request)
            await execute(run, target, client)
        return run
    run = run_virtual(monkeypatch, body())
    assert run.stop_cause.kind == "error_threshold"
    if aborted:
        _abort_endpoint(run, target)
    check = result(run, target)
    assert check.summary.startswith("Access policy unverified:")
    # The hand-set abort records no reason, so only that case falls back to the stop kind.
    assert (("run_stopped", {"stop_kind": "endpoints_unresponsive"}) if aborted
            else ("error_threshold_reached", {"max_errors": 1})) in [
        (reason.code, reason.params) for reason in check.reasons]


# --- A failed restart skips every deferred gateway probe: the restart is the cause ---------------------------

@pytest.mark.parametrize("later_stop", [False, True])
def test_a_failed_restart_is_the_cause_of_every_skipped_gateway_check(monkeypatch, later_stop):
    from giraffe import gateway_access, gateway_attribution, gateway_policy
    from tests.test_gateway_attribution import config as attribution_config
    from tests.test_gateway_policy import configuration
    for module, cfg, name in ((gateway_access, access_config(), "access"), (gateway_policy, configuration(), "policy"),
                              (gateway_attribution, attribution_config(), "attribution")):
        run, target = _Run(cfg, None, None), cfg.targets[0]
        run.restart_reasons[target.name] = rc.reason("restart_hook_failed", exit_status=1)
        if later_stop:  # Another target's traffic reached the deadline after this target was skipped.
            run.deadline = run.start - 1
            assert run.stop_reason(target.name) == states.STOP_MAX_DURATION
        if name == "access":
            monkeypatch.setenv("ALLOW_KEY", "allow-secret")
            monkeypatch.setenv("DENY_KEY", "deny-secret")
            gateway_access.record_unstarted(run, target)
        check = module.result(run, target)
        assert check.status == "inconclusive"
        assert_reason_codes(check, ["restart_not_ready", ("restart_hook_failed", {"exit_status": 1})])


def test_a_failed_restart_keeps_the_causes_found_before_any_probe(monkeypatch):
    """An unavailable credential is found locally, so the restart does not explain that case."""
    from giraffe import gateway_access
    monkeypatch.setenv("ALLOW_KEY", "allow-secret")
    monkeypatch.delenv("DENY_KEY", raising=False)
    cfg = access_config()
    run, target = _Run(cfg, None, None), cfg.targets[0]
    run.restart_reasons[target.name] = rc.reason("restart_hook_failed", exit_status=1)
    gateway_access.record_unstarted(run, target)
    assert_reason_codes(gateway_access.result(run, target), [
        "restart_not_ready", ("restart_hook_failed", {"exit_status": 1}),
        ("identity_credentials_unavailable", {"identity": "denied"})])


def test_a_configuration_problem_leads_a_failed_restart(monkeypatch):
    """The summary states the configuration problem, which a working restart would not remove; the restart follows."""
    from giraffe import gateway_access, gateway_policy
    from tests.test_gateway_policy import configuration
    monkeypatch.setenv("ALLOW_KEY", "allow-secret")
    one_sided, default_pool = access_config(), configuration("priority_rpm")
    del one_sided.gateway_access.cases[1]
    default_pool.gateway_policy.users[1].priority = "default_pool"
    for module, cfg, code in ((gateway_access, one_sided, ("access_matrix_incomplete", {"expected_values": ["allow"]})),
                              (gateway_policy, default_pool, "priority_default_pool_declared")):
        run, target = _Run(cfg, None, None), cfg.targets[0]
        run.restart_reasons[target.name] = rc.reason("restart_hook_failed", exit_status=1)
        if module is gateway_access:
            gateway_access.record_unstarted(run, target)
        assert_reason_codes(module.result(run, target), [
            code, "restart_not_ready", ("restart_hook_failed", {"exit_status": 1})])
