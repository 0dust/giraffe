"""Issue 223 S8: the token-evidence probe never persists ``probing``, whatever stops the run.

Checked in report.json and in a report recovered from the evidence journal.
"""

import asyncio
import json

import httpx
import pytest

from giraffe import states
from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.models import RunConfig, Target
from giraffe.reporting import write_report
from giraffe.runner import record_sink, run_suite
from tests.test_automatic_performance_evidence import completion
from tests.virtual_clock import run_virtual

EXITS = ["request_budget", "max_duration", "cancel_mid_retry", "cancel_before_dispatch"]


def evidence_statuses(value, inside=False):
    """Every token_evidence status anywhere in a saved report."""
    if isinstance(value, dict):
        for key, child in value.items():
            if inside and key == "status":
                yield child
            yield from evidence_statuses(child, key == "token_evidence")
    elif isinstance(value, list):
        for child in value:
            yield from evidence_statuses(child)


@pytest.mark.parametrize("exit_reason", EXITS)
def test_probe_status_is_never_probing_on_any_exit(monkeypatch, tmp_path, exit_reason):
    run_virtual(monkeypatch, probe_exit(monkeypatch, tmp_path, exit_reason))


async def probe_exit(monkeypatch, tmp_path, exit_reason):
    stop = asyncio.Event()
    probes = []

    async def handler(request):
        if request.method == "GET":
            return httpx.Response(404)
        body = json.loads(request.content)
        if body.get("logprobs"):
            probes.append(request)
            return httpx.Response(400, json={"error": {"param": "logprobs"}})
        if probes and len(probes) == 1 and body.get("max_tokens") == 16:
            probes.append(request)  # the retry without logprobs
            if exit_reason == "cancel_mid_retry":
                stop.set()
                await asyncio.sleep(0.2)
            elif exit_reason == "max_duration":
                await asyncio.sleep(3)
        return completion(tokens=False)

    actual = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: actual(**kw, transport=httpx.MockTransport(handler)))
    target = Target(name="test", url="http://runtime/v1", model="model")
    config = RunConfig(targets=[target], checks=["serving"], samples=1,
                       max_requests=3 if exit_reason == "request_budget" else 20,
                       max_duration_seconds=1 if exit_reason == "max_duration" else 10, metrics=False)
    if exit_reason == "cancel_before_dispatch":
        stop.set()
    directory = tmp_path / "run"
    writer = EvidenceWriter(directory, manifest={"config": config.model_dump(mode="json")})
    token = record_sink.set(writer.record_finished)
    try:
        report = await run_suite(config, progress=writer.progress, stop_event=stop)
    finally:
        record_sink.reset(token)
        writer.close()
    if exit_reason != "cancel_before_dispatch":
        assert len(probes) == (1 if exit_reason == "request_budget" else 2), "probe and its retry dispatched"
    recovered = recover_evidence(directory, {"id": directory.name})
    path, _ = write_report(report, directory, preserve_evidence=True)
    saved = json.loads(path.read_text())
    statuses = set(evidence_statuses(saved))
    assert states.TOKEN_EVIDENCE_PROBING not in statuses, statuses
    assert statuses or not probes  # a dispatched probe always leaves a final status
    target_evidence = saved["observations"]["targets"][target.name].get("token_evidence")
    if target_evidence is not None:
        assert target_evidence["status"] != states.TOKEN_EVIDENCE_PROBING
    if recovered is not None:
        restored = json.loads(recovered.model_dump_json())
        assert states.TOKEN_EVIDENCE_PROBING not in set(evidence_statuses(restored))
