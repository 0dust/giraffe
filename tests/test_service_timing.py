"""One completed response must supply both service measurements."""

import json
import os
import socket
from datetime import datetime, timezone

import httpx
import pytest

from giraffe import states
from giraffe.cli import load_report
from giraffe.evidence import recover_evidence
from giraffe.gateway_response import service_timing
from giraffe.models import CURRENT_SCHEMA, RequestRecord
from giraffe.reporting import write_report
from giraffe.run_wire import api_report, public_request_record
from giraffe.runner import run_suite
from giraffe.storage import write_metadata
from tests.fake_endpoint import FakeEndpoint, _Scenario
from tests.journal_lines import header
from tests.test_ux_results import run_render_checks
from tests.test_web import browser
from tests.test_workloads import config


GATEWAY = "x-litellm-overhead-duration-ms"
PROVIDER = "llm_provider-openai-processing-ms"
TOTAL = "x-litellm-response-duration-ms"
RECOVERED = "x-litellm-recovered-provider-errors"
PAIR = {"source": "litellm.openai_headers", "scope": "non_streaming_response",
        "gateway_overhead_ms": 2.5, "provider_processing_ms": 9}


@pytest.mark.realtime(reason="checks header correlation and retention over loopback HTTP")
@pytest.mark.parametrize("settings", [{}, {"stream": False}], ids=["default-stream", "non-streaming"])
async def test_only_headers_on_the_same_completion_are_paired(monkeypatch, tmp_path, settings):
    original = _Scenario._completion
    both = [(GATEWAY, "2.5"), (PROVIDER, "9"), (TOTAL, "14"), ("X-Private", "private-value")]
    # The proxy total includes transport and cannot replace the missing provider measurement.
    responses = iter([both, [(GATEWAY, "4"), (TOTAL, "14")], [(PROVIDER, "8")]])

    def completion(self, payload):
        headers = both if payload["stream"] else next(responses)
        for event in original(self, payload):
            if event[0] == "head":
                event[2].extend(headers)
            yield event

    monkeypatch.setattr(_Scenario, "_completion", completion)
    progress = []
    with FakeEndpoint(response_delay=lambda payload: .02) as endpoint:
        report = await run_suite(config(endpoint, retention="none", **settings), progress=progress.append)
        streaming = settings.get("stream", True)
        assert len(endpoint.requests) >= 3 and all(r["stream"] is streaming for r in endpoint.requests)
        expected = [None] * len(endpoint.requests) if streaming else [PAIR, None, None]

    assert report.overall == "pass"
    path = write_report(report, tmp_path)
    saved = load_report(path)
    live = [event["request"] for event in progress if event["event"] == "request_completed"]
    for rows in (live, api_report(saved)["requests"], [public_request_record(r) for r in saved.requests]):
        assert [row.get("service_timing") for row in rows] == expected
    if not streaming:
        assert live[0]["missing_reasons"]["generation_pace"] == "not_streamed"
        assert saved.requests[0].missing_reasons == live[0]["missing_reasons"]
    assert "private-value" not in path.read_text() + json.dumps(live)


@pytest.mark.parametrize("extra", [
    [(GATEWAY, "2.5")], [(PROVIDER, "10")], [(TOTAL, "11")], [(TOTAL, "20.1")],
    [(TOTAL, "invalid")], [("x-litellm-cache-key", "hit")], [("x-litellm-attempted-retries", "1")],
    [("x-litellm-attempted-fallbacks", "1")], [("x-litellm-max-retries", "2")],
    [("x-litellm-fallback-reason", "rate_limit")],
    [("x-litellm-attempted-retries", "0"), (RECOVERED, "1")],
    [(RECOVERED, "invalid")], [(RECOVERED, "0"), (RECOVERED, "0")],
])
def test_ambiguous_response_does_not_supply_a_pair(extra):
    headers = httpx.Headers([(GATEWAY, "2.5"), (PROVIDER, "9"), *extra])
    assert service_timing(headers, 20) is None


def test_unprefixed_time_does_not_identify_the_upstream_provider():
    headers = httpx.Headers({GATEWAY: "2.5", TOTAL: "14", "openai-processing-ms": "9"})
    assert service_timing(headers, 20) is None


@pytest.mark.parametrize("value", ["", "-1", "NaN", "inf", "2 ms", "1e400", "1, 2", "9" * 100])
def test_invalid_latency_is_not_zero(value):
    assert service_timing(httpx.Headers({GATEWAY: value, PROVIDER: "9"}), 20) is None


def test_zero_overhead_is_measured_without_a_gateway_total():
    headers = httpx.Headers({GATEWAY.upper(): "0", PROVIDER: "9", "x-litellm-attempted-retries": "0", RECOVERED: "0"})
    assert service_timing(headers, 20).model_dump() == PAIR | {"gateway_overhead_ms": 0}


REQUEST = dict(id="one", target="local", fixture_id="sample", scenario="warm", started_at="now",
               check_ids=["serving"], status="completed", http_status=200, valid=True, stream=False,
               sent=True, stream_end_ms=18, elapsed_ms=20, service_timing=PAIR)


def test_decimal_measurements_can_exactly_fill_the_response():
    headers = httpx.Headers({GATEWAY: "0.14", PROVIDER: "1", TOTAL: "1.14"})
    pair = service_timing(headers, 1.14)
    record = RequestRecord.model_validate(REQUEST | {"stream_end_ms": 1.14, "service_timing": pair})
    assert record.service_timing.gateway_overhead_ms == .14


@pytest.mark.parametrize("changes", [
    {"status": "cancelled"}, {"status": "timeout"}, {"http_status": 503}, {"valid": False},
    {"sent": False}, {"stream": True}, {"scenario": states.SETUP_PROBE_READINESS},
    {"stream_end_ms": 10}, {"elapsed_ms": 10}, {"stream_end_ms": None},
    {"service_timing": {"gateway_overhead_ms": 2}}, {"service_timing": PAIR | {"scope": "first_token"}},
    {"service_timing": PAIR | {"provider_processing_ms": False}},
    {"service_timing": PAIR | {"gateway_overhead_ms": "2.5"}},
    {"service_timing": PAIR | {"gateway_overhead_ms": 10**400}},
])
def test_ineligible_saved_timing_preserves_the_request(changes):
    record = RequestRecord.model_validate(REQUEST | changes)
    assert record.id == "one" and "service_timing" not in public_request_record(record)


def test_recovery_qualifies_timing_with_the_journal_send_flag(tmp_path):
    lines = [
        {"type": "header", "schema_version": CURRENT_SCHEMA},
        {"type": "record", "sent": False, "record": REQUEST},
        {"type": "record", "sent": True, "record": REQUEST | {"id": "two", "sent": False}},
        {"type": "record", "record": REQUEST | {"id": "three"}},
        {"type": "record", "sent": True, "record": REQUEST | {"id": "invalid", "sent": "yes"}},
    ]
    (tmp_path / "evidence.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    path = write_report(recover_evidence(tmp_path, {}), tmp_path)
    # Reloading alone would hide a stale pair written to report.json.
    for rows in (json.loads(path.read_text())["requests"], api_report(load_report(path))["requests"]):
        assert [(r["id"], r.get("service_timing")) for r in rows] == [
            ("one", None), ("two", PAIR), ("three", PAIR)]


@pytest.mark.realtime(reason="reads CLI journal measurements through the live ASGI API")
async def test_journal_projects_only_qualified_measurements(tmp_path):
    directory = tmp_path / "cli"
    stamp = datetime.now(timezone.utc).isoformat()
    write_metadata(directory, {
        "id": "cli", "state": "running", "started_at": stamp, "heartbeat_at": stamp,
        "owner_pid": os.getpid(), "owner_host": socket.gethostname(),
    })
    with (directory / "evidence.jsonl").open("w") as journal:
        journal.write(header())
        for index, sent in enumerate((True, False, True, True, True)):
            row = REQUEST | {"id": str(index), "service_timing": PAIR | {"private": "hidden"}}
            if index == 2:
                row["sent"] = False
            elif index == 3:
                row["scenario"] = states.SETUP_PROBE_READINESS
            elif index == 4:
                row.pop("scenario")
            journal.write(json.dumps({"type": "record", "budget_request_slot": index, "request_slot": index,
                                      "sent": sent, "record": row}) + "\n")
    async with browser(tmp_path) as client:
        response = await client.get("/api/runs/cli")
    assert [(row["id"], row.get("service_timing")) for row in response.json()["live_requests"]] == [
        ("0", PAIR), ("1", None), ("2", PAIR), ("3", None)]
    assert "hidden" not in response.text


@pytest.mark.realtime(reason="renders the live and saved request dialogs in Node")
def test_service_timings_in_request_details():
    run_render_checks(r"""
(async()=>{
  const request=REQUEST;
  state.detail={id:'live',state:'running',live_requests:[{...request,slot:0}]};
  openLiveRequest(0);
  const verify=()=>{
    const text=$('#request-dialog').textContent;
    assert.match(text,/Gateway overhead\s*2\.5 ms/);
    assert.match(text,/Model server processing\s*9 ms/);
    assert.match(text,/remaining wait is unattributed/);
  };
  verify();
  $('#request-dialog').close();
  detail(report([check('serving','pass')],{requests:[request,{...request,id:'two',service_timing:null}]}));
  await openRequest('one');
  verify();
  closeRequestEvidence();
  await openRequest('two');
  assert.doesNotMatch($('#request-dialog').textContent,/Gateway overhead|Model server processing/);
})()
""".replace("REQUEST", json.dumps(REQUEST)), dom=True)
