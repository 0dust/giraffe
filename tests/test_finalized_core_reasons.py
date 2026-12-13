"""Stable reason codes on mixed-check reports after live finalization."""

import asyncio

from giraffe import runner
from giraffe.models import Limits, Reason, RunReport, Target
from giraffe.reporting import write_report
from tests.reasons import assert_reasons
from tests.test_runner import check, client as client, config
from tests.virtual_clock import run_virtual


def test_mixed_checks_keep_failure_and_stop_reasons_after_save(client, monkeypatch, tmp_path):
    original = client.execute
    sent = []

    async def scenario():
        stop = asyncio.Event()

        async def execute(endpoint, spec, **kwargs):
            request = (endpoint.target.name, spec.scenario)
            fail_request = request == ("service", "warm") and request not in sent
            sent.append(request)
            if request == ("service", "generation"):
                client.delay = 1
                stop.set()
            record = await original(endpoint, spec, **kwargs)
            if fail_request:
                record.status, record.valid, record.http_status = "failed", False, 500
            return record

        monkeypatch.setattr(client, "execute", execute)
        return await runner.run_suite(config(
            targets=[Target(name=name, model="local", url="http://localhost:1234")
                     for name in ("control", "service")],
            checks=["access", "serving", "generation"], concurrency=1,
            limits=Limits(min_samples=2, latency_ms=1000),
        ), stop_event=stop)

    live = run_virtual(monkeypatch, scenario())
    saved = RunReport.model_validate_json(write_report(live, tmp_path).read_bytes())
    scenarios = ["initial", "warm", "warm", "generation"]
    assert sent == [("control", name) for name in scenarios + ["generation"]] + [
        ("service", name) for name in scenarios]

    for report in (live, saved):
        assert report.abort_reason == "cancelled by user"
        assert [(record.target, record.scenario) for record in report.requests] == sent
        assert report.observations["request_counts"]["sent"] == 9
        access, serving, generation = (check(report, name) for name in ("access", "serving", "generation"))
        evidence = [record.id for record in live.requests if record.target == "service"]
        assert access.evidence_ids == serving.evidence_ids == evidence
        assert generation.evidence_ids == evidence[-1:]
        control = check(report, "access", "control")
        assert control.status == "pass" and control.reasons == []
        assert control.evidence_ids == [record.id for record in live.requests if record.target == "control"]
        assert serving.status == "fail"
        assert generation.status == "inconclusive"
        assert_reasons(serving, "error_rate_exceeded", sentence="exceeded the configured allowance",
                       error_rate=1 / 3, max_error_rate=0, rate_limited=0)
        assert_reasons(generation, "run_stopped_by_user", sentence="Stopped by you after",
                       sent=9, planned=10)
        assert generation.reasons[1:] == [Reason(code="too_few_samples", params={"completed": 0, "required": 2})]
