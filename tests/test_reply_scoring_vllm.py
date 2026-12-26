"""vLLM echo-only response fixtures, including the v0.30 discarded-token shape."""

import asyncio
import json

import httpx
import pytest

from giraffe import reason_codes as rc
from giraffe.identities import credential_headers
from giraffe.reply_scoring import ScoreConfig, score_reply
from giraffe.reply_scoring_vllm import Evidence, ScoreTarget, collect
from tests.virtual_clock import run_virtual


PREFIX = {"count": 2, "tokens": [1, 2], "token_strs": ["Capital", "Ġof"]}
JOINED = {"count": 4, "tokens": [1, 2, 3, 4], "token_strs": ["Capital", "Ġof", "ĠParis", "."]}


def completion(**override):
    choice = {
        "text": "", "index": 0, "finish_reason": "length", "token_ids": [99],
        "prompt_token_ids": JOINED["tokens"],
        "prompt_logprobs": [None, {"2": {"logprob": -10}},
                            {"5": {"logprob": -0.05}, "3": {"logprob": -0.14, "rank": 2}},
                            {"4": {"logprob": 0}}],
        **override,
    }
    return {"model": "lora", "choices": [choice], "usage": {"prompt_tokens": 4, "completion_tokens": 1}}


def replay(monkeypatch, *responses, url="http://server/proxy/v1/", repeats=2, target=None):
    requests = []
    replies = iter(responses)

    async def handle(request):
        requests.append(request)
        item = next(replies)
        if item == "stall":
            await asyncio.sleep(3)
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json=item, headers={"Set-Cookie": "route=sticky"})

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
    monkeypatch.setenv("TOKEN", "private")
    target = target or ScoreTarget(url=url, model="lora", api_key_env="TOKEN")
    result = run_virtual(monkeypatch, collect(target, "Capital of", " Paris.", repeats, 2, credential_headers(target)))
    return requests, result


def test_supplied_token_ids_select_scores_with_no_generation_or_cookie_replay(monkeypatch):
    requests, evidence = replay(monkeypatch, PREFIX, JOINED, completion(), completion(token_ids=[]))
    assert evidence == Evidence((1, 2, 3, 4), tuple(JOINED["token_strs"]), 2, ((-.14, 0), (-.14, 0)))
    assert [r.url.path for r in requests] == ["/proxy/tokenize"] * 2 + ["/proxy/v1/completions"] * 2
    assert all(r.method == "POST" and r.headers["Authorization"] == "Bearer private"
               and r.headers["Accept-Encoding"] == "identity" and r.headers["Accept"] == "application/json"
               and "cookie" not in r.headers for r in requests)
    common = {"model": "lora", "add_special_tokens": False}
    assert [json.loads(r.content) for r in requests] == [
        {**common, "prompt": text, "return_token_strs": True}
        for text in ("Capital of", "Capital of Paris.")
    ] + [{**common, "prompt": "Capital of Paris.", "echo": True, "max_tokens": 0,
          "stream": False, "return_token_ids": True, "prompt_logprobs": 1}] * 2


@pytest.mark.parametrize("piece", ["hello", "Ġworld"])
def test_one_token_id_cannot_represent_different_pieces(monkeypatch, piece):
    prefix = {"count": 1, "tokens": [1], "token_strs": ["hello"]}
    joined = {"count": 2, "tokens": [1, 1], "token_strs": ["hello", piece]}
    response = completion(prompt_token_ids=[1, 1], prompt_logprobs=[None, {"1": {"logprob": -.1}}])
    requests, evidence = replay(monkeypatch, prefix, joined, response, response)
    if piece == "hello":
        assert evidence.error is None and evidence.samples == ((-.1,), (-.1,))
    else:
        assert evidence.error and not evidence.samples
        assert len(requests) == 2


@pytest.mark.parametrize("joined", [
    PREFIX, {**JOINED, "tokens": [1, 12, 3, 4]}, {**JOINED, "token_strs": ["A", "B", "C", "D"]},
    {**JOINED, "tokens": [True, 2, 3, 4]}, {**JOINED, "tokens": [1, 2, 3, 2**31]},
    {**JOINED, "count": 3}, {**JOINED, "token_strs": None},
])
def test_incompatible_tokenization_stops_before_scoring(monkeypatch, joined):
    requests, evidence = replay(monkeypatch, PREFIX, joined, url="http://v1")
    assert str(requests[0].url) == "http://v1/tokenize"
    assert evidence.error and not evidence.samples and not evidence.ids


@pytest.mark.parametrize("row", [
    None, {"99": {"logprob": -.1}}, {"3": {}},
    *({"3": {"logprob": value}} for value in (True, .01, -9999.0, "-1", None)),
])
def test_missing_actual_token_is_a_gap_not_a_score_or_alignment_shift(monkeypatch, row):
    data = completion()
    data["choices"][0]["prompt_logprobs"][2] = row
    _, evidence = replay(monkeypatch, PREFIX, JOINED, data, completion())
    assert evidence.samples == ((None, 0), (-.14, 0))


@pytest.mark.parametrize("response", [
    {**completion(), "model": "private"}, completion(text="private"),
    completion(prompt_token_ids=[0, 2, 3, 4]), completion(prompt_token_ids=[True, 2, 3, 4]),
    completion(prompt_logprobs=[None, {}, {}]), completion(prompt_logprobs=[{}, {}, {}, None]),
    completion(prompt_logprobs=None), completion(finish_reason="error"),
    httpx.Response(200, content=b'{"choices":[],"choices":"private"}'),
    httpx.Response(200, json={"error": "private"}),
    httpx.Response(200, content=b"x" * (4 * 1024 * 1024 + 1)),
    httpx.Response(307, headers={"Location": "http://elsewhere"}),
    httpx.Response(404, text="private"), "stall",
])
def test_invalid_replay_preserves_only_earlier_evidence_and_safe_diagnostics(monkeypatch, response):
    requests, evidence = replay(monkeypatch, PREFIX, JOINED, completion(), response, repeats=3)
    assert len(requests) == 4
    assert evidence.error and "private" not in evidence.error and evidence.error_code
    assert evidence.samples == ((-.14, 0),)
    if response == "stall":
        assert "timed out" in evidence.error and evidence.error_code == rc.TRANSPORT_TIMEOUT


def test_empty_credential_reference_cannot_silently_disable_authentication():
    with pytest.raises(ValueError):
        ScoreTarget(url="https://server", model="lora", api_key_env="")


@pytest.mark.parametrize("url", [
    "http://server/v1/completions", "http://server/v1?api-version=2026-01-01",
    "http://user:pass@server", "https://server:65536", "https://server/other",
])
def test_invalid_scoring_url(url):
    with pytest.raises(ValueError):
        ScoreTarget(url=url, model="lora")


def test_authorization_override_uses_shared_bindings_for_every_request(monkeypatch):
    monkeypatch.delenv("ABSENT", raising=False)
    monkeypatch.setenv("CUSTOM", "Custom private")
    target = ScoreTarget(url="http://server", model="lora", api_key_env="ABSENT",
                         headers_env={"aUtHoRiZaTiOn": "CUSTOM"})
    requests, evidence = replay(monkeypatch, PREFIX, JOINED, completion(), completion(), target=target)
    assert evidence.error is None and len(requests) == 4
    assert all(r.headers.get_list("authorization") == ["Custom private"] for r in requests)


@pytest.mark.parametrize("headers", [
    {"Authorization": "FIRST", "authorization": "SECOND"},
    {"X-Routing": "FIRST", "x-routing": "SECOND"},
    {"authorization": ""}, {"AcCePt-EnCoDiNg": "ENCODING"},
])
def test_header_overrides_cannot_hide_invalid_bindings(headers):
    with pytest.raises(ValueError):
        ScoreTarget(url="http://server", model="lora", api_key_env="KEY", headers_env=headers)


def test_reject_compressed_response_before_reading_body(monkeypatch):
    response = httpx.Response(200, headers={"Content-Encoding": "gzip"},
                              stream=httpx.ByteStream(b"private"))
    requests, evidence = replay(monkeypatch, response)
    assert len(requests) == 1 and response.is_closed and not response.is_stream_consumed
    assert evidence.error_code == rc.UNEXPECTED_CONTENT_ENCODING


@pytest.mark.parametrize("phase,close_error", [
    ("send", False), ("body", False), ("cleanup", False), ("client", False),
    ("send", True), ("body", True), ("cleanup", True), ("client", True), ("timeout", False),
])
def test_cancellation_stops_both_targets_but_timeout_only_stops_one(monkeypatch, phase, close_error):
    reached = asyncio.Event()
    closed, sent = [], []
    replies = iter([PREFIX, JOINED, completion(), completion()])

    async def pause(stage):
        if phase == stage:
            reached.set()
            await asyncio.sleep(1)

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await pause("body")
            await pause("timeout")
            yield json.dumps(PREFIX).encode()

        async def aclose(self):
            await pause("cleanup")
            closed.append("response")
            if close_error:
                raise httpx.ReadError("stream cleanup failed")

    async def handle(request):
        sent.append(request.url.host)
        if request.url.host == "candidate":
            return httpx.Response(200, json=next(replies))
        if phase == "client":
            return httpx.Response(404)
        await pause("send")
        return httpx.Response(200, stream=Stream())

    class Transport(httpx.MockTransport):
        async def aclose(self):
            await pause("client")
            closed.append("client")
            if close_error and phase in ("send", "client"):
                raise httpx.ReadError("client cleanup failed")

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=Transport(handle), **kw))
    config = ScoreConfig(prompt="Capital of", continuation=" Paris.", repeats=2,
                         baseline=ScoreTarget(url="http://baseline", model="lora"),
                         candidate=ScoreTarget(url="http://candidate", model="lora"),
                         request_timeout_seconds=.5 if phase == "timeout" else 10)

    async def interrupt():
        task = asyncio.create_task(score_reply(config))
        await reached.wait()
        if phase == "timeout":
            result = await task
            assert sent == ["baseline"] + ["candidate"] * 4
            assert result["baseline"]["reason_code"] == rc.TRANSPORT_TIMEOUT
            assert result["candidate"]["status"] == "measured"
            assert closed == ["response", "client", "client"]
            return
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert sent == ["baseline"]
        assert closed == (["client"] if phase in ("send", "client") else ["response", "client"])

    run_virtual(monkeypatch, interrupt())
