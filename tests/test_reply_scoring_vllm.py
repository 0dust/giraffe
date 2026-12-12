"""vLLM echo-only response fixtures, including the v0.30 discarded-token shape."""

import asyncio
import json

import httpx
import pytest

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


def replay(monkeypatch, *responses, url="http://server/proxy/v1/", repeats=2):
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
    target = ScoreTarget(url=url, model="lora", api_key_env="TOKEN")
    result = run_virtual(monkeypatch, collect(target, "Capital of", " Paris.", repeats, 2))
    return requests, result


def test_supplied_token_ids_select_scores_with_no_generation_or_cookie_replay(monkeypatch):
    requests, evidence = replay(monkeypatch, PREFIX, JOINED, completion(), completion(token_ids=[]))
    assert evidence == Evidence((1, 2, 3, 4), tuple(JOINED["token_strs"]), 2, ((-.14, 0), (-.14, 0)))
    assert [r.url.path for r in requests] == ["/proxy/tokenize"] * 2 + ["/proxy/v1/completions"] * 2
    assert all(r.method == "POST" and r.headers["Authorization"] == "Bearer private"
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
    assert evidence.error and "private" not in evidence.error
    assert evidence.samples == ((-.14, 0),)
    if response == "stall":
        assert "timed out" in evidence.error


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
