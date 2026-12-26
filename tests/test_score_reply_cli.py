"""Exercise score-reply from CLI parsing through vLLM requests and final output."""

import asyncio
import io
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from giraffe.cli import main
from giraffe.cli_parser import load_configuration
from tests.virtual_clock import run_virtual


def mock_vllm(monkeypatch, handler):
    monkeypatch.setattr(asyncio, "run", lambda coro: run_virtual(monkeypatch, coro))
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))


@pytest.mark.parametrize("baseline_unavailable", [False, True])
def test_documented_reply_scores_compare_served_adapters(tmp_path, monkeypatch, capsys, baseline_unavailable):
    guide = (Path(__file__).resolve().parents[1] / "docs/workloads.md").read_text(encoding="utf-8")
    example = guide.split("## Fixed reply token scores\n")[1].split("```json\n")[1].split("```")[0]
    config = json.loads(example)
    config["baseline"]["api_key_env"] = "GIRAFFE_TEST_TOKEN"
    monkeypatch.delenv("GIRAFFE_TEST_TOKEN", raising=False)
    path = tmp_path / "reply.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    scores = {"adapter-v1": iter([-.1, -.14, -.1]), "adapter-v2": iter([-.3] * 3)}
    calls = []

    def handle(request):
        body = json.loads(request.content)
        model = body["model"]
        assert request.headers.get("authorization") == ("Bearer private-token" if model == "adapter-v1" else None)
        calls.append((model, request.url.path))
        if baseline_unavailable and model == "adapter-v1":
            return httpx.Response(404, text="private-response")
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
    command = ["score-reply", "--config", str(path)]
    assert main([*command, "--preview", "--json"]) == 0
    output = capsys.readouterr()
    assert not calls
    private = ("GIRAFFE_TEST_TOKEN", "private-", config["prompt"], "Paris", "127.0.0.1")
    assert all(value not in output.out + output.err for value in private)
    preview = json.loads(output.out)
    assert preview["outcome"] == "preview" and "report" not in preview
    plan = preview["request_plan"]
    assert plan["target_order"] == ["baseline", "candidate"]
    assert plan["steps_per_target"] == ["tokenize_prompt", "tokenize_joined", "score", "score", "score"]
    assert plan["planned_total"] == 10

    monkeypatch.setenv("GIRAFFE_TEST_TOKEN", "private-token")
    code = 2 if baseline_unavailable else 0
    assert main([*command, "--output-format", "json"]) == code
    output = capsys.readouterr()
    assert all(value not in output.out + output.err for value in private)
    result = json.loads(output.out)
    assert result["kind"] == "score-reply" and result["exit_code"] == code
    report = result["report"]
    assert report["request_plan"] == plan
    assert report["candidate"]["max_absolute_delta"] == 0
    if baseline_unavailable:
        assert result["outcome"] == "inconclusive"
        assert report["baseline"]["reason_code"] == "http_error_status"
        assert report["between"]["max_absolute_delta"] is None
        assert calls == [("adapter-v1", "/tokenize")] + [
            ("adapter-v2", route) for route in ["/tokenize"] * 2 + ["/v1/completions"] * 3
        ]
        return
    assert result["outcome"] == "measured"
    assert report["baseline"]["max_absolute_delta"] == pytest.approx(.04)
    assert report["between"]["comparable_positions"] == 2
    assert report["between"]["max_absolute_delta"] == pytest.approx(.2)
    assert calls == [(model, route) for model in scores
                     for route in ["/tokenize"] * 2 + ["/v1/completions"] * 3]


def test_text_preview_uses_configured_repeats_and_deadline(monkeypatch, capsys):
    config = {"prompt": "private-prompt", "continuation": " reply", "repeats": 4,
              "request_timeout_seconds": 12, "baseline": {"url": "http://localhost", "model": "m"}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(config)))
    mock_vllm(monkeypatch, lambda request: pytest.fail("preview sent traffic"))
    assert main(["score-reply", "--config", "-", "--preview"]) == 0
    text = capsys.readouterr().out
    assert "6 requests" in text and "4 replays" in text and "12 seconds" in text
    assert "baseline" in text and "candidate" not in text and "private-" not in text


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


def test_reply_preview_hides_json_recursion_error(monkeypatch, capsys):
    # The nesting depth that triggers a decode error varies across Python builds.
    monkeypatch.setattr("sys.stdin", io.StringIO('{"prompt":"private-text"}'))
    with patch("giraffe.cli_parser.json") as decoder:
        decoder.JSONDecodeError = json.JSONDecodeError
        decoder.loads.side_effect = RecursionError("private-text")
        assert main(["score-reply", "--config", "-", "--preview", "--json"]) == 4
        decoder.loads.assert_called_once()
    output = capsys.readouterr()
    assert "private-text" not in output.out + output.err
    assert json.loads(output.out)["errors"][0]["type"] == "parse_error"


def test_reply_preview_rejects_json_list_prompt_privately(monkeypatch, capsys):
    config = {"prompt": ["private-text"], "continuation": " reply",
              "baseline": {"url": "http://localhost", "model": "m"}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(config)))
    assert main(["score-reply", "--config", "-", "--preview", "--json"]) == 4
    output = capsys.readouterr()
    assert "private-text" not in output.out + output.err
    error, = json.loads(output.out)["errors"]
    assert error["loc"] == ["prompt"] and error["type"] == "string_type"


@pytest.mark.parametrize("raw", [
    *(f"prompt: !!{tag} private-text\ncontinuation: reply\nbaseline: {{url: 'http://localhost', model: m}}"
      for tag in ("int", "bool", "timestamp")),
    "prompt: !!int ''",
    b'{"prompt":"private-text\xff"}',
], ids=["int", "bool", "timestamp", "empty-int", "invalid-utf8"])
def test_reply_preview_hides_constructor_and_decode_errors(raw, tmp_path, monkeypatch, capsys):
    if isinstance(raw, bytes):
        path = tmp_path / "reply.json"
        path.write_bytes(raw)
    else:
        path = "-"
        monkeypatch.setattr("sys.stdin", io.StringIO(raw))
    assert main(["score-reply", "--config", str(path), "--preview", "--json"]) == 4
    output = capsys.readouterr()
    assert "private-text" not in output.out + output.err
    assert json.loads(output.out)["errors"][0]["type"] == "parse_error"


@pytest.mark.parametrize("raw", [
    '{"prompt":"private-text","continuation":" reply","baseline":{"model":"m","url":"http://localhost",'
    '"headers_env":{"X-Route":"A","X-Route":"B"}}}',
    "prompt: private-text\ncontinuation: ' reply'\nbaseline: {model: m, url: 'http://localhost', "
    "headers_env: {X-Route: A, X-Route: B}}",
], ids=["json", "yaml"])
def test_duplicate_reply_routes_are_rejected_before_request(raw, tmp_path, monkeypatch, capsys):
    path = tmp_path / "reply.config"
    path.write_text(raw, encoding="utf-8")
    monkeypatch.setenv("A", "private-first")
    monkeypatch.setenv("B", "private-second")
    mock_vllm(monkeypatch, lambda request: pytest.fail("ambiguous configuration sent traffic"))
    assert main(["score-reply", "--config", str(path), "--json"]) == 4
    output = capsys.readouterr()
    assert "private-" not in output.out + output.err
    assert json.loads(output.out)["errors"][0]["type"] == "parse_error"
    assert load_configuration(path)["baseline"]["headers_env"] == {"X-Route": "B"}


def test_reply_yaml_explicit_override_of_inherited_route(tmp_path):
    path = tmp_path / "reply.yaml"
    path.write_text("baseline: {headers_env: &defaults {X-Route: A, X-Key: C}}\n"
                    "candidate: {headers_env: {<<: *defaults, X-Route: B}}", encoding="utf-8")
    parsed = load_configuration(path, preserve_json_text=True)
    assert parsed["candidate"]["headers_env"] == {"X-Route": "B", "X-Key": "C"}
