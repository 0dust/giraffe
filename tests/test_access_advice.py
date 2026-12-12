"""Access and connection-test advice follows the observed failure: 5xx to server logs, slow failures to loading."""

import asyncio

import httpx
import pytest

from giraffe import runner
from giraffe.check_verdicts import access_failure_cause, access_remedy, may_be_loading
from giraffe.models import CheckResult, RequestRecord, RunConfig, Target
from giraffe.preflight import PreflightError, check_target
from tests.test_connection import endpoint
from tests.test_runner import config, mock_inference_transport
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")

SUMMARY = "No valid access response; timeout or inference failure observed."
ACCESS = "verify server availability, target URL, credentials, proxy and TLS trust, then rerun"
LOGS = "check the model server's logs"
LOADING = "the model may still have been loading"


def record(index=0, *, status="failed", http=None, elapsed=50.0, **fields):
    return RequestRecord(id=f"r{index}", target="service", fixture_id="access", scenario="initial",
                         check_ids=["access"], started_at="now", status=status, valid=False, workload={},
                         http_status=http, elapsed_ms=elapsed, **fields)


def timed_out(index=0, **fields):
    return record(index, status="timeout", termination_reason="request_deadline", elapsed=300_000.0, **fields)


def summary(records, status="inconclusive", text=SUMMARY):
    check = CheckResult(id="access", target="service", title="Access", status=status, summary=text)
    return runner._verdict_summary(check, config(checks=["access"]), records, "")


def remedy(records):
    return summary(records).removeprefix(SUMMARY[:-1] + ". To conclude, ")


@pytest.mark.parametrize("http", [500, 501, 599])
def test_fast_5xx_points_to_server_logs_without_access_causes(http):
    text = remedy([record(http=http)])
    assert text == "check the model server's logs: it returned an internal error, then rerun."
    assert not any(word in text for word in ("credentials", "proxy", "TLS", "loading"))


def test_reported_case_500_after_61_seconds_mentions_loading():
    assert summary([record(http=500, elapsed=61_000.0)]) == (
        SUMMARY[:-1] + ". To conclude, check the model server's logs: it returned an internal error; "
        "the model may still have been loading, so wait until it is ready, then rerun.")


def test_503_reports_unavailable_and_loading_even_when_fast():
    text = remedy([record(http=503)])
    assert "it reported itself unavailable" in text and LOADING in text


def test_all_503_evidence_gives_one_logs_and_one_loading_clause():
    text = remedy([record(index, http=503) for index in range(6)])
    assert text.count(LOGS) == 1 and text.count(LOADING) == 1


def test_mixed_log_causes_collapse_to_one_logs_clause():
    text = remedy([record(0, http=500), record(1, http=503), timed_out(index=2)])
    assert text.count(LOGS) == 1 and "internal error" in text and text.count(LOADING) == 1


@pytest.mark.parametrize("http", [None, 200])
def test_timeout_before_any_output_mentions_loading_and_names_run_setting(http):
    text = remedy([timed_out(http=http)])
    assert "did not finish responding within the request timeout" in text and LOADING in text
    assert "or raise --request-timeout (request_timeout_seconds) if loading takes longer" in text


def test_timeout_names_the_check_setting_that_applied():
    text = remedy([timed_out(deadline_source="check", timeout_check="access")])
    assert "raise test_options.access.request_timeout_seconds if loading takes longer" in text


@pytest.mark.parametrize("fields", [{"first_output_ms": 400.0, "answer_chars": 5}, {"reasoning": "hmm"},
                                    {"first_reasoning_ms": 10.0}, {"reasoning_tokens": 3}])
def test_timeout_after_output_started_has_logs_clause_without_loading(fields):
    text = remedy([timed_out(http=200, **fields)])
    assert LOGS in text and "loading" not in text and "raise" not in text


def test_fast_502_gets_gateway_wording_without_loading():
    text = remedy([record(http=502)])
    assert text == ("check that the model server behind the gateway is running, then check its logs and "
                    "the gateway's upstream timeout, then rerun.")
    assert "proxy" not in text


def test_slow_504_gets_gateway_wording_and_loading():
    text = remedy([record(http=504, elapsed=60_000.0)])
    assert "behind the gateway" in text and LOADING in text
    assert not may_be_loading(record(http=502, elapsed=60_000.0))


def test_connection_closed_mid_response():
    text = remedy([record(http=200, exception_class="RemoteProtocolError")])
    assert "it closed the connection mid-response" in text and "loading" not in text


@pytest.mark.parametrize("error", ["RemoteProtocolError", "ReadError"])
def test_reset_before_any_response_keeps_access_wording(error):
    reset = record(exception_class=error)
    assert access_failure_cause(reset) is None
    assert remedy([reset]) == ACCESS + "."


def test_404_and_429_rows():
    assert remedy([record(http=404)]) == "check the target URL path and the model name, then rerun."
    assert remedy([record(http=429)]) == "verify the endpoint or gateway request quota, then rerun."


@pytest.mark.parametrize("reason", ["run_duration_limit", "error_threshold", "endpoint_unresponsive", "user_stop"])
@pytest.mark.parametrize("http", [None, 429])
def test_run_imposed_timeout_gets_no_loading_or_timeout_advice(reason, http):
    stopped = record(status="timeout", http=http, termination_reason=reason, elapsed=300_000.0)
    assert access_failure_cause(stopped) is None
    text = remedy([stopped])
    assert "loading" not in text and "request timeout" not in text and "credentials" not in text


def test_unrecognised_inconclusive_cause_gets_the_neutral_serving_remedy():
    invalid = record(status="completed", http=200)
    assert access_remedy([invalid]) is None
    assert remedy([invalid]) == ("inspect the failed request's HTTP/protocol error, fix the server response "
                                 "or timeout cause, then rerun.")


@pytest.mark.parametrize("records", [
    [record(http=401)], [record(http=403)], [record(0, http=401), record(1, http=500)],
    [record(exception_class="ConnectError")]])
def test_denied_and_transport_wording_is_unchanged(records):
    text = "Authentication or transport continuity failed on the configured route."
    assert summary(records, "blocked", text) == text[:-1] + ". To conclude, " + ACCESS + "."


def test_end_to_end_500_after_61_seconds(monkeypatch):
    async def scenario():
        async def handler(request):
            await asyncio.sleep(61)
            return httpx.Response(500, json={"error": "runner failed to start"})
        mock_inference_transport(monkeypatch, handler)
        report = await runner.run_suite(config(checks=["access"], stream=False, request_timeout_seconds=120,
                                               max_duration_seconds=600))
        check = next(check for check in report.checks if check.id == "access")
        assert check.status == "inconclusive"
        assert check.summary == (SUMMARY[:-1] + ". To conclude, check the model server's logs: it returned an "
                                 "internal error; the model may still have been loading, so wait until it is "
                                 "ready, then rerun.")
    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("http_status,advice", [
    (404, "check the target URL path and the model name"),
    (429, "verify the endpoint or gateway request quota"),
])
@pytest.mark.parametrize("stall_body", [True, False], ids=["timeout", "drop"])
def test_access_preserves_rejection_when_error_body_read_fails(monkeypatch, http_status, advice, stall_body):
    class ErrorBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            if not stall_body:
                raise httpx.RemoteProtocolError("incomplete error body")
            await asyncio.sleep(3)
            yield b"{}"

    async def scenario():
        async def handler(request):
            return httpx.Response(http_status, stream=ErrorBody())

        mock_inference_transport(monkeypatch, handler)
        report = await runner.run_suite(config(checks=["access"], stream=False, request_timeout_seconds=2))
        (request,) = [request for request in report.requests if "access" in request.check_ids]
        assert request.http_status == http_status
        if stall_body:
            assert (request.status, request.termination_reason) == ("timeout", "request_timeout")
        else:
            assert (request.status, request.exception_class) == ("failed", "RemoteProtocolError")
        check = next(check for check in report.checks if check.id == "access")
        assert check.summary == f"{SUMMARY} To conclude, {advice}, then rerun."

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("status,expected", [
    (500, "The server returned HTTP 500. Check the model server's logs: it returned an internal error."),
    (502, "The server returned HTTP 502. Check that the model server behind the gateway is running, then check "
          "its logs and the gateway's upstream timeout."),
    (503, "The server returned HTTP 503. Check the model server's logs: it reported itself unavailable. "
          "The model may still have been loading, so wait until it is ready, then try again."),
    (504, "The server returned HTTP 504. Check that the model server behind the gateway is running, then check "
          "its logs and the gateway's upstream timeout."),
    (599, "The server returned HTTP 599. Check the model server's logs: it returned an internal error."),
    (600, "The server returned HTTP 600. Check the logs for the model server and any gateway."),
    (429, "The server returned HTTP 429. Verify the endpoint or gateway request quota, then try again."),
])
def test_preflight_status_messages(monkeypatch, status, expected):
    async def scenario():
        endpoint(monkeypatch, lambda request: httpx.Response(status, text="private detail"))
        target = Target(name="local", url="http://server", model="tiny")
        with pytest.raises(PreflightError) as error:
            await check_target(target, RunConfig(targets=[target]))
        assert str(error.value) == expected
        assert "model name" not in str(error.value) and not error.value.blocking
        assert error.value.inference_requests_sent == 1
    run_virtual(monkeypatch, scenario())


def test_preflight_slow_500_mentions_loading(monkeypatch):
    async def slow(request):
        await asyncio.sleep(12)
        return httpx.Response(500, text="private detail")

    async def scenario():
        endpoint(monkeypatch, slow)
        target = Target(name="local", url="http://server", model="tiny")
        with pytest.raises(PreflightError) as error:
            await check_target(target, RunConfig(targets=[target]))
        assert str(error.value) == (
            "The server returned HTTP 500. Check the model server's logs: it returned an internal error. "
            "The model may still have been loading, so wait until it is ready, then try again.")
    run_virtual(monkeypatch, scenario())
