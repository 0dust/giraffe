
import httpx
import pytest

from giraffe.client import LLMClient
from giraffe.models import RunConfig, Target
from tests.test_client import setup_client, spec
from tests.clock_helpers import patch_clock
from tests.virtual_clock import run_virtual


async def test_readiness_deadline_at_zero_is_expired(monkeypatch):
    client, _, calls = setup_client(monkeypatch)
    patch_clock(monkeypatch, monotonic=lambda: 10.0)

    async with client:
        ready = await client.ready(deadline=10.0)

    assert ready is False
    assert calls == []


def evidence_probe():
    return spec(workload={"performance_evidence_probe": True},
                options={"logprobs": True, "top_logprobs": 0, "stream_options": {"include_usage": True}})


@pytest.mark.parametrize(("field", "message", "nested"), [
    ("logprobs", "Unsupported logprobs; echoed secret-request-token", True),
    ("top_logprobs", "Unknown field top_logprobs; echoed secret-request-token", False),
    ("stream_options", "Does not support stream_options; echoed secret-request-token", True),
])
async def test_free_text_rejection_retains_only_known_field(monkeypatch, field, message, nested):
    target = Target(name="local", url="http://local", model="test")
    original = httpx.AsyncClient
    body = {"error": {"message": message} if nested else message}
    monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original(
        transport=httpx.MockTransport(lambda _: httpx.Response(400, json=body)), **kwargs,
    ))

    async with LLMClient(target, RunConfig(targets=[target])) as client:
        result = await client.execute(evidence_probe())

    assert result.status == "failed" and result.http_status == 400
    assert result.error == "HTTP 400"
    assert result.workload == {
        "performance_evidence_probe": True, "rejected_evidence_field": field,
    }
    assert "secret-request-token" not in result.model_dump_json()


@pytest.mark.parametrize("message", [
    "stream_options is not supported. Allowed: logprobs, top_logprobs",
    "logprobs is not supported when stream_options is set",
])
def test_free_text_naming_both_options_attributes_neither(monkeypatch, message):
    target = Target(name="local", url="http://local", model="test")
    original = httpx.AsyncClient
    monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original(
        transport=httpx.MockTransport(lambda _: httpx.Response(400, json={"error": {"message": message}})), **kwargs,
    ))

    async def scenario():
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            return await client.execute(evidence_probe())

    result = run_virtual(monkeypatch, scenario())
    assert result.workload == {"performance_evidence_probe": True}
    assert message not in result.model_dump_json()
