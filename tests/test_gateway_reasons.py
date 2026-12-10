"""PR 7: the gateway verdicts' reasons (access, policy, attribution), from real runs where one exists."""
import asyncio

import httpx
import pytest

from giraffe import reason_codes as rc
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
                   failed_cases=["invalid"], evidence=["valid_completion"])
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
    assert_reason_codes(check, ["not_dispatched", ("run_stopped", {"stop_kind": "error_threshold"})])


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
    import ast
    from pathlib import Path
    import giraffe
    source = (Path(giraffe.__file__).parent / "gateway_access.py").read_text(encoding="utf-8")
    literals = {node.value for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    unverified = {"not_run", "request_cancelled", "fallback_reported", "model_group_mismatch",
                  "incomplete_or_unsupported_response", "auth_header_unverified", "identity_conflict",
                  "unsupported_profile", "run_deadline", "run_stopped", "request_budget_exhausted",
                  "request_not_dispatched"}
    assert unverified <= literals
    assert set(rc.GATEWAY_ACCESS_CASE_REASONS) == unverified | {rc.IDENTITY_CHANGED, rc.IDENTITY_UNAVAILABLE}
    assert not set(rc.GATEWAY_ACCESS_CASE_REASONS) & rc.GATEWAY_ACCESS_EVIDENCE
