"""Check diagnostic excerpts at the same boundary that sent credentials."""

import httpx
import pytest

from giraffe.client import LLMClient, server_error_message
from giraffe.models import RequestSpec, RunConfig, Target
from tests.virtual_clock import run_virtual


def execute(monkeypatch, target, responses, *, attempts=1):
    actual_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: actual_client(
        **kwargs, transport=httpx.MockTransport(responses)))

    async def scenario():
        async with LLMClient(target, RunConfig(targets=[target], stream=False)) as client:
            return [await client.execute(RequestSpec(
                fixture_id="short", scenario="initial", check_ids=["access"],
                messages=[{"role": "user", "content": "Say OK"}],
            )) for _ in range(attempts)]

    return run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("credential,echo", [
    ("t0k123", "t0k123"),
    ("A1b2c3/4=", "A1b2c3%2f4%3D"),
    ("123456789", " " * 8183 + "123456789"),
])
def test_sent_bearer_values_are_redacted_before_truncation(monkeypatch, credential, echo):
    monkeypatch.setenv("EXCERPT_KEY", credential)

    def respond(request):
        assert request.headers["authorization"] == f"Bearer {credential}"
        monkeypatch.setenv("EXCERPT_KEY", "new-value-not-sent")
        return httpx.Response(403, json={"error": "denied " + echo})

    target = Target(name="local", url="http://server", model="m", api_key_env="EXCERPT_KEY")
    result, = execute(monkeypatch, target, respond)
    assert result.server_message == "denied [redacted]"
    assert credential not in result.model_dump_json()


def test_basic_auth_and_implicit_cookie_are_redacted(monkeypatch):
    monkeypatch.setenv("EXCERPT_AUTH", "Basic dXNlcjpwYXNz")
    received = []

    def respond(request):
        received.append(request)
        assert request.headers["authorization"] == "Basic dXNlcjpwYXNz"
        if len(received) == 1:
            return httpx.Response(500, json={"error": "startup timed out"},
                                  headers={"Set-Cookie": "session=kk99; Path=/"})
        assert request.headers["cookie"] == "session=kk99"
        return httpx.Response(403, json={
            "error": "denied Basic dXNlcjpwYXNz (user:pass) and session token kk99",
        })

    target = Target(name="local", url="http://server", model="m", headers_env={"Authorization": "EXCERPT_AUTH"})
    first, second = execute(monkeypatch, target, respond, attempts=2)
    assert first.server_message == "startup timed out"
    assert second.server_message == "denied [redacted] ([redacted]) and session token [redacted]"


@pytest.mark.parametrize("content_type", [None, "text/event-stream"])
def test_sse_keep_alive_and_multiline_data_excludes_echo(content_type):
    body = (b': keep-alive\r\n\r\ndata: {"detail":[\r\n'
            b'data: {"msg":"Field required","input":"PROMPT","ctx":{"secret":"KEY"}}]}\r\n\r\n')
    assert server_error_message(body, content_type) == "Field required"


@pytest.mark.parametrize("body,content_type", [
    (b'{"error": "hidden"}', "application/octet-stream"),
    (b'invalid JSON\n{"input":"PROMPT"}', "application/problem+json"),
    (b'Error 422: {"detail":[{"msg":"bad","input":"PROMPT"}]}', "text/plain"),
    (b'printable prefix\x00binary suffix', "text/plain"),
])
def test_ambiguous_or_binary_body_is_skipped(body, content_type):
    assert server_error_message(body, content_type) is None


@pytest.mark.parametrize("body", [
    b"failed: Authorization: Basic dXNlcjpwYXNz",
    b"failed: Cookie: session=abcxyz",
])
def test_labelled_credentials_are_redacted_even_without_a_sent_value(body):
    assert server_error_message(body, "text/plain") == "failed: [redacted]"
