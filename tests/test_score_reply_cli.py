"""Exercise score-reply from CLI parsing through vLLM requests and final output."""

import asyncio
import io
import json
from pathlib import Path

import httpx
import pytest

from giraffe.cli import main
from tests.virtual_clock import run_virtual


def mock_vllm(monkeypatch, handler):
    monkeypatch.setattr(asyncio, "run", lambda coro: run_virtual(monkeypatch, coro))
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))


def test_documented_reply_scores_compare_served_adapters(tmp_path, monkeypatch, capsys):
    guide = (Path(__file__).resolve().parents[1] / "docs/workloads.md").read_text(encoding="utf-8")
    example = guide.split("## Fixed reply token scores\n")[1].split("```json\n")[1].split("```")[0]
    config = json.loads(example)
    config["baseline"]["api_key_env"] = "GIRAFFE_TEST_TOKEN"
    monkeypatch.setenv("GIRAFFE_TEST_TOKEN", "private-token")
    path = tmp_path / "reply.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    scores = {"adapter-v1": iter([-.1, -.14, -.1]), "adapter-v2": iter([-.3] * 3)}
    calls = []

    def handle(request):
        body = json.loads(request.content)
        model = body["model"]
        assert request.headers.get("authorization") == ("Bearer private-token" if model == "adapter-v1" else None)
        calls.append((model, request.url.path))
        if request.url.path == "/tokenize":
            count = 1 if body["prompt"] == config["prompt"] else 3
            return httpx.Response(200, json={
                "count": count, "tokens": [1, 2, 3][:count],
                "token_strs": [config["prompt"], " Paris", "."][:count],
            })
        assert request.url.path == "/v1/completions"
        assert body["prompt"] == "The capital of France is Paris."
        assert body["max_tokens"] == 0 and body["echo"] is True
        return httpx.Response(200, json={"model": model, "choices": [{
            "index": 0, "text": "", "finish_reason": "length", "prompt_token_ids": [1, 2, 3],
            "prompt_logprobs": [None, {"2": {"logprob": next(scores[model])}}, {"3": {"logprob": -.2}}],
        }]})

    mock_vllm(monkeypatch, handle)
    assert main(["score-reply", "--config", str(path), "--output-format", "json"]) == 0
    output = capsys.readouterr()
    assert all(value not in output.out + output.err for value in ("private-token", config["prompt"], "Paris"))
    result = json.loads(output.out)
    assert (result["kind"], result["outcome"], result["exit_code"]) == ("score-reply", "measured", 0)
    report = result["report"]
    assert report["baseline"]["max_absolute_delta"] == pytest.approx(.04)
    assert report["candidate"]["max_absolute_delta"] == 0
    assert report["between"]["comparable_positions"] == 2
    assert report["between"]["max_absolute_delta"] == pytest.approx(.2)
    assert calls == [(model, route) for model in scores
                     for route in ["/tokenize"] * 2 + ["/v1/completions"] * 3]


def test_unsupported_scoring_from_stdin_is_inconclusive(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(
        "prompt: private-prompt\ncontinuation: ' reply'\nbaseline: {url: 'http://localhost', model: example}\n"
    ))
    mock_vllm(monkeypatch, lambda request: httpx.Response(404, text="private-response"))
    assert main(["score-reply", "--config", "-"]) == 2
    output = capsys.readouterr()
    assert "inconclusive" in output.out and "404" in output.out
    assert "private-" not in output.out + output.err


@pytest.mark.parametrize("config", [
    "prompt: [private-prompt",
    "prompt: private-prompt\ncontinuation: reply\nbaseline: {url: 'http://localhost:private-value', model: m}",
    "prompt: private-prompt\ncontinuation: reply\nbaseline: {url: 'http://localhost', model: m}\nrepeats: 1",
])
def test_invalid_reply_config_is_private_and_sends_no_traffic(config, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(config))
    mock_vllm(monkeypatch, lambda request: pytest.fail("invalid configuration sent traffic"))
    assert main(["score-reply", "--config", "-", "--output-format=json"]) == 4
    output = capsys.readouterr()
    assert "private-" not in output.out + output.err
    assert json.loads(output.out)["outcome"] == "error"


@pytest.mark.parametrize("ensure_ascii", [True, False])
def test_json_string_escapes_and_line_breaks_are_preserved(ensure_ascii, monkeypatch, capsys):
    prompt = "test \U0001f600\u0085value"
    config = {"prompt": prompt, "continuation": " reply", "baseline": {"url": "http://localhost", "model": "m"}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(config, ensure_ascii=ensure_ascii)))

    def handle(request):
        assert json.loads(request.content)["prompt"] == prompt
        return httpx.Response(404)

    mock_vllm(monkeypatch, handle)
    assert main(["score-reply", "--config", "-"]) == 2
    assert "404" in capsys.readouterr().out
