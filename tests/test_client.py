import json

import httpx
import pytest

from giraffe.client import LLMClient
from giraffe.models import RequestSpec, RunConfig, Target
from tests.clock_helpers import patch_clock
from tests.virtual_clock import run_virtual
from tests.sim_endpoint import SimEndpoint
from giraffe import clock


def spec(**changes):
    return RequestSpec(
        fixture_id="answer", scenario="serving", check_ids=["serving"],
        messages=[{"role": "user", "content": "Return 42"}], **changes,
    )


@pytest.mark.parametrize("option_source", ["config", "request"])
@pytest.mark.parametrize("config_stream,request_stream", [(False, True), (True, False), (True, True)])
def test_stream_options_follow_effective_stream_mode(monkeypatch, option_source, config_stream, request_stream):
    async def scenario():
        calls = []

        def respond(request):
            payload = json.loads(request.content)
            calls.append(payload)
            if payload.get("stream_options") and not payload["stream"]:
                return httpx.Response(400, json={"error": {
                    "message": "Stream options can only be defined when `stream=True`.",
                    "param": "stream_options",
                }})
            if payload["stream"]:
                chunk = {"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]}
                return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                                      headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
            })

        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
            transport=httpx.MockTransport(respond), **kw))
        options = {"temperature": 0, "stream_options": {
            "include_usage": True, "continuous_usage_stats": True,
        }}
        target = Target(name="local", url="http://local", model="test")
        config = RunConfig(targets=[target], stream=config_stream,
                           request_options=options if option_source == "config" else {})
        request = spec(stream=request_stream, options=options if option_source == "request" else {})
        async with LLMClient(target, config) as client:
            record = await client.execute(request)

        assert record.valid and record.http_status == 200 and record.output == "42"
        assert len(calls) == 1 and calls[0]["temperature"] == 0
        assert calls[0]["stream"] is (config_stream and request_stream)
        if calls[0]["stream"]:
            assert calls[0]["stream_options"] == options["stream_options"]
        else:
            assert "stream_options" not in calls[0]
        assert options == {"temperature": 0, "stream_options": {
            "include_usage": True, "continuous_usage_stats": True,
        }}
        assert config.request_options == (options if option_source == "config" else {})
        assert request.options == (options if option_source == "request" else {})

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("stream", [False, True])
def test_ordinary_request_payload_preserves_reasoning_options(monkeypatch, stream):
    async def scenario():
        calls = []

        def respond(request):
            calls.append(json.loads(request.content))
            if stream:
                chunk = {"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]}
                return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                                      headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
            })

        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
            transport=httpx.MockTransport(respond), **kw))
        target = Target(name="local", url="http://local", model="test")
        config = RunConfig(targets=[target], stream=stream, request_options={
            "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": False},
        })
        async with LLMClient(target, config) as client:
            record = await client.execute(spec(stream=stream))

        assert record.valid and record.output == "42"
        assert len(calls) == 1
        assert calls[0]["reasoning_effort"] == "low"
        assert calls[0]["chat_template_kwargs"] == {"enable_thinking": False}

    run_virtual(monkeypatch, scenario())


def test_ordinary_nonstream_json_keeps_existing_duplicate_member_handling(monkeypatch):
    async def scenario():
        body = (b'{"error":{"type":"upstream_failure"},"error":null,'
                b'"choices":[{"message":{"role":"assistant","content":"42"},"finish_reason":"stop"}]}')
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=body)), **kw))
        target = Target(name="local", url="http://local", model="test")
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            record = await client.execute(spec(stream=False))
        assert record.valid and record.output == "42"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("route", ["direct", "configured_proxy", "environment_proxy"])
async def test_noisy_neighbor_upload_evidence_requires_origin_form(route, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            paths.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"choices":[{"message":{"content":"42"},"finish_reason":"stop"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            local_url = f"http://127.0.0.1:{server.server_port}"
            target = Target(name="local", url=local_url if route == "direct" else "http://origin.invalid", model="test")
            if route == "environment_proxy":
                monkeypatch.setenv("HTTP_PROXY", local_url)
            config = RunConfig(targets=[target], proxy=local_url if route == "configured_proxy" else None)
            async with LLMClient(target, config) as client:
                record = await client.execute(spec(stream=False, workload={"scenario": "noisy_neighbors", "role": "probe"}))
        finally:
            server.shutdown()
            thread.join()

    assert record.valid
    assert paths == ["/v1/chat/completions" if route == "direct" else "http://origin.invalid/v1/chat/completions"]
    assert (record._request_body_sent_monotonic is not None) == (route == "direct")


def test_client_setup_keeps_event_loop_responsive(monkeypatch):
    async def scenario():
        import asyncio
        import threading

        started, release = threading.Event(), threading.Event()
        actual = httpx.AsyncClient

        def slow_client(**kwargs):
            started.set()
            if not release.wait(timeout=1):
                raise AssertionError("Inference client setup blocked the event loop")
            return actual(**kwargs, transport=httpx.MockTransport(lambda _: httpx.Response(200)))

        monkeypatch.setattr(httpx, "AsyncClient", slow_client)
        target = Target(name="local", url="http://local", model="test")

        async def setup():
            async with LLMClient(target, RunConfig(targets=[target])) as client:
                assert client._client is not None
            assert client._client is None

        async def heartbeat():
            while not started.is_set():
                await asyncio.sleep(0)
            release.set()

        await asyncio.gather(setup(), heartbeat())

    run_virtual(monkeypatch, scenario())


def test_answer_stream_counts_usage_and_preserves_finish(monkeypatch):
    async def scenario():
        target = Target(name="local", url="http://local/v1", model="test")
        config = RunConfig(targets=[target], max_output_tokens=20)
        received = []

        def handler(request):
            received.append(json.loads(request.content))
            return httpx.Response(200, text=(
                'data: {"model":"actual","system_fingerprint":"fp_ollama","choices":[{"delta":{"content":"42"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":1,"prompt_tokens":8}}\n\n'
                'data: [DONE]\n\n'
            ))

        original = httpx.AsyncClient
        monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(handler), **kwargs,
        ))
        async with LLMClient(target, config) as client:
            record = await client.execute(spec(max_tokens=7))

        assert record.valid and record.status == "completed"
        assert record.output == "42"
        assert record.output_tokens == 1 and record.input_tokens == 8
        assert record.observed_model == "actual"
        assert record._system_fingerprint == "fp_ollama"
        assert "fp_ollama" not in record.model_dump_json()
        assert record.finish_reason == "stop" and record.stream_terminated
        assert record.first_output_ms is not None
        assert received[0]["max_tokens"] == 7

    run_virtual(monkeypatch, scenario())


def test_lifecycle_observer_reports_immutable_identity_and_real_stream_answer(monkeypatch):
    async def scenario():
        from dataclasses import FrozenInstanceError

        target = Target(name="local", url="http://local", model="test")
        received = []
        original = httpx.AsyncClient
        chunks = [
            b'data: {"id":"server-1","backend_id":"replica-B","choices":[{"delta":{"content":"42"},"finish_reason":null}]}\n\n',
            event(" more"), event(finish="stop"), b"data: [DONE]\n\n",
        ]
        monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(lambda _: httpx.Response(200,
                headers={"x-replica-id": "replica-header", "content-type": "text/event-stream"},
                stream=Chunks(chunks))), **kwargs))
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            record = await client.execute(spec(), lifecycle_observer=received.append)
        assert [item.kind for item in received] == ["started", "attribution", "attribution", "answer", "terminal"]
        assert {item.request_id for item in received} == {record.id}
        assert {item.target for item in received} == {"local"}
        assert [item.monotonic_seconds for item in received] == sorted(item.monotonic_seconds for item in received)
        assert received[1].backend_id == "replica-header"
        assert received[2].server_request_id == "server-1"
        assert received[2].backend_id == "replica-B"
        assert received[-1].status == "completed" and received[-1].valid
        assert received[-1].finish_reason == "stop" and received[-1].stream_terminated
        with pytest.raises(FrozenInstanceError):
            received[0].request_id = "changed"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("content", ["empty", "split_reasoning", "open_reasoning", "tools"])
def test_lifecycle_observer_does_not_arm_without_streamed_answer(monkeypatch, content):
    async def scenario():
        parts = {
            "empty": [event(""), event(" "), event(reasoning="thinking")],
            "split_reasoning": [event("<thi"), event("nk>private reasoning"), event("</think>")],
            "open_reasoning": [event("<think>private reasoning")],
            "tools": [tool_event({"tool_calls": [tool_call()]})],
        }[content]
        received = []
        client, _, _ = setup_client(monkeypatch, [*parts, event(finish="stop"), b"data: [DONE]\n\n"])
        async with client:
            await client.execute(spec(), lifecycle_observer=received.append)
        assert [item.kind for item in received] == ["started", "terminal"]

    run_virtual(monkeypatch, scenario())


def test_lifecycle_observer_waits_for_answer_after_split_inline_reasoning(monkeypatch):
    async def scenario():
        import asyncio

        received = []
        client, _, _ = setup_client(monkeypatch, [event("<thi"), event("nk>secret"), .02,
            event("</think>"), .02, event("42"), event(finish="stop"), b"data: [DONE]\n\n"])
        async with client:
            task = asyncio.create_task(client.execute(spec(), lifecycle_observer=received.append))
            await asyncio.sleep(.01)
            assert [item.kind for item in received] == ["started"]
            await task
        assert [item.kind for item in received] == ["started", "answer", "terminal"]
        assert received[1].monotonic_seconds - received[0].monotonic_seconds >= .03

    run_virtual(monkeypatch, scenario())


def test_lifecycle_observer_does_not_arm_for_nonstream_answer(monkeypatch):
    async def scenario():
        received = []
        client, _, _ = setup_client(monkeypatch, stream=False, body={
            "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}]})
        async with client:
            record = await client.execute(spec(), lifecycle_observer=received.append)
        assert record.valid
        assert [item.kind for item in received] == ["started", "terminal"]
        assert all(not item.stream for item in received)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("termination", ["cancel", "timeout", "eof", "sse_error"])
def test_lifecycle_observer_preserves_partial_answer_and_one_terminal(monkeypatch, termination):
    async def scenario():
        import asyncio

        received = []
        end = {"cancel": [.2], "timeout": [.2], "eof": [],
               "sse_error": [b'event: error\ndata: {"error":"failed"}\n\n']}[termination]
        client, response, _ = setup_client(monkeypatch, [event("42"), *end], timeout=.05)
        signal = asyncio.Event()
        async with client:
            task = asyncio.create_task(client.execute(spec(), first_output_event=signal,
                                                      lifecycle_observer=received.append))
            await signal.wait()
            if termination == "cancel":
                task.cancel()
            record = await task
        assert [item.kind for item in received] == ["started", "answer", "terminal"]
        assert received[-1].request_id == record.id and received[-1].status == record.status
        assert received[-1].error == record.error and not received[-1].valid
        assert record.output == "42" and response.closed

    run_virtual(monkeypatch, scenario())


def test_lifecycle_observer_over_real_http_stream(monkeypatch):
    async def scenario():

        received = []
        with SimEndpoint() as endpoint:
            target = Target(name="local", url=endpoint.url, model="fake-model")
            async with LLMClient(target, RunConfig(targets=[target])) as client:
                record = await client.execute(spec(), lifecycle_observer=received.append)
        assert record.valid
        assert received[0].kind == "started" and received[-1].kind == "terminal"
        assert len([item for item in received if item.kind == "answer"]) == 1
        assert {item.request_id for item in received} == {record.id}

    run_virtual(monkeypatch, scenario())


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.parts = chunks
        self.closed = False

    async def __aiter__(self):
        import asyncio

        for item in self.parts:
            if isinstance(item, float):
                await asyncio.sleep(item)
            else:
                yield item

    async def aclose(self):
        self.closed = True


def setup_client(monkeypatch, chunks=None, *, body=None, timeout=1, stream=True, **kwargs):
    target = Target(name="local", url="http://local", model="test", **kwargs)
    config = RunConfig(targets=[target], request_timeout_seconds=timeout, stream=stream)
    transport_stream = Chunks(chunks or [])
    calls = []

    def handler(request):
        calls.append(request)
        if body is not None:
            return httpx.Response(200, json=body)
        return httpx.Response(200, stream=transport_stream,
                              headers={"content-type": "text/event-stream"})

    original = httpx.AsyncClient
    monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **options: original(
        transport=httpx.MockTransport(handler), **options,
    ))
    return LLMClient(target, config), transport_stream, calls


@pytest.mark.parametrize(("header", "expected"), [
    (" 2 ", 2), ("0", 0), ("0.25", .25),
    ("Wed, 01 Jan 2025 00:00:07 GMT", 7),
    ("Wed, 01 Jan 2025 00:00:00 GMT", 0),
    ("Tuesday, 31-Dec-24 23:59:59 GMT", 0),
    ("Wed Jan  1 00:00:07 2025", 7),
    (None, None), ("-1", None), ("NaN", None), ("inf", None), ("bad", None),
])
def test_retry_after_parses_seconds_and_http_dates(monkeypatch, header, expected):
    from datetime import datetime, timezone
    from giraffe import client

    class FrozenDate(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2025, 1, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(client, "datetime", FrozenDate)
    assert client._retry_after_seconds(header) == expected


def event(content=None, *, reasoning=None, finish=None, usage=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    data = {"choices": [{"delta": delta, "finish_reason": finish}]}
    if usage is not None:
        data["usage"] = usage
    return ("data: " + json.dumps(data) + "\n\n").encode()


@pytest.mark.parametrize("prefix", [
    b'data: {"choices":[],"usage":null}\n\n',
    event(finish=""),
    b'event: ping\ndata: {}\n\n',
    b'event: ping\ndata:\n\n',
])
@pytest.mark.parametrize("ending", [b'data: [DONE]\n\n', b'data: [DONE]\n', b'data: [DONE]'])
def test_stream_metadata_and_terminal_sentinel_compatibility(monkeypatch, prefix, ending):
    async def scenario():
        client, response, _ = setup_client(monkeypatch, [prefix, event("42"), event(finish="stop"), ending])
        async with client:
            result = await client.execute(spec())
        assert result.valid and result.output == "42" and result.finish_reason == "stop"
        assert response.closed

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("check_ids", [["load"], ["correctness"]])
def test_load_retains_structured_refusal_as_a_scored_response(monkeypatch, stream, check_ids):
    async def scenario():
        from giraffe.fixtures import score_response

        refusal = "Declined by the model."
        if stream:
            chunks = [
                b'data: {"choices":[{"delta":{"refusal":"Declined "},"finish_reason":null}]}\n\n',
                b'data: {"choices":[{"delta":{"refusal":"by the model."},"finish_reason":"stop"}]}\n\n',
                b"data: [DONE]\n\n",
            ]
            client, _, _ = setup_client(monkeypatch, chunks)
        else:
            client, _, _ = setup_client(monkeypatch, stream=False, body={
                "choices": [{"message": {"content": None, "refusal": refusal}, "finish_reason": "stop"}],
            })
        request = spec(scorer="label", expected="K7P4").model_copy(update={"check_ids": check_ids})
        async with client:
            response = score_response(request, await client.execute(request))

        assert response.valid and response.status == "completed"
        assert response.output == refusal
        assert response.refused is True
        assert response.score is False
        assert response.score_message == "Model refused the request."

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("finish", ["abort", "made_up_reason", "error", "content_filter"])
def test_unusable_terminal_reason_cannot_complete_validly(monkeypatch, stream, finish):
    async def scenario():
        client, _, _ = setup_client(monkeypatch,
            [event("42"), event(finish=finish), b'data: [DONE]\n\n'] if stream else None,
            stream=stream, body=None if stream else {
                "choices": [{"message": {"content": "42"}, "finish_reason": finish}]})
        async with client:
            result = await client.execute(spec())
        assert not result.valid and result.status == "failed"
        assert "usable answer" in result.error
        assert f"finish_reason={finish!r}" in result.error

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("stream", [False, True])
def test_unusable_terminal_reason_diagnostic_is_bounded_and_escaped(monkeypatch, stream):
    async def scenario():
        finish = "abort\n\x1b\u202e" + "x" * 1000
        client, _, _ = setup_client(monkeypatch,
            [event("42"), event(finish=finish), b'data: [DONE]\n\n'] if stream else None,
            stream=stream, body=None if stream else {
                "choices": [{"message": {"content": "42"}, "finish_reason": finish}]})
        async with client:
            result = await client.execute(spec())
        assert not result.valid and result.status == "failed"
        assert "abort\\n\\x1b\\u202e" in result.error
        assert not any(character in result.error for character in ("\n", "\x1b", "\u202e"))
        assert len(result.error) < 200 and result.error.endswith("...)")

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("chunks", [
    [b'data: {"choices":[]}\n\n', b'data: [DONE]'],
    [event("42", finish=""), b'data: [DONE]'],
    [b'event: ping\ndata: {"error":{"message":"SECRET"}}\n\n'],
])
def test_compatible_metadata_cannot_hide_incomplete_or_error_response(monkeypatch, chunks):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, chunks)
        async with client:
            result = await client.execute(spec())
        assert not result.valid and result.status == "failed"
        assert "SECRET" not in result.error

    run_virtual(monkeypatch, scenario())


def test_sse_handles_fragmented_utf8_crlf_and_multiline_json(monkeypatch):
    async def scenario():
        raw = ('data: {"choices":\r\n'
               'data: [{"delta":{"content":"🦒42"},"finish_reason":"stop"}]}\r\n\r\n'
               'data: [DONE]\r\n\r\n').encode()
        client, response, calls = setup_client(monkeypatch, [bytes([byte]) for byte in raw])
        async with client:
            result = await client.execute(spec())
        assert result.valid and result.output == "🦒42"
        assert result.output_tokens is None  # A chunk or character is not a token.
        assert len(calls) == 1 and response.closed
        assert str(calls[0].url) == "http://local/v1/chat/completions"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("tail,final_chunks", [
    ([event("<th"), event("ing", finish="stop")], 1),
    ([event("<th") + event("ing", finish="stop")], 2),
    ([event("<"), event("th"), event(finish="stop")], 0),
    ([event("<th"), event("ing", reasoning="hm", finish="stop")], 1),
    ([event("<th", reasoning="hm"), event("ing", finish="stop")], 1),
    ([event("<th"), event("ink>hm</th"), event("ink>ok", finish="stop")], 1),
])
def test_finishing_read_counts_generated_chunks_where_they_arrived(monkeypatch, tail, final_chunks):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            event("1 "), event("2 "), event("3 "), *tail, b"data: [DONE]\n\n",
        ])
        async with client:
            return await client.execute(spec(cancel_after_chunks=5))

    record = run_virtual(monkeypatch, scenario())
    assert record.status == "completed" and record.generation_chunks == 5
    assert record.final_read_generation_chunks == final_chunks


def test_first_answer_waits_for_reasoning_and_excludes_trailing_stall(monkeypatch):
    async def scenario():
        import asyncio

        client, _, _ = setup_client(monkeypatch, [
            event(reasoning="thinking"), 0.04, event("42"), 0.06,
            event(finish="stop"), b"data: [DONE]\n\n",
        ])
        signal = asyncio.Event()
        async with client:
            task = asyncio.create_task(client.execute(spec(), first_output_event=signal))
            await asyncio.sleep(0.02)
            assert not signal.is_set()
            result = await task
        assert signal.is_set()
        assert result.first_output_ms >= 35
        assert result.first_reasoning_ms < result.first_output_ms
        assert result.max_stream_gap_ms is None
        assert result.output == "42" and result.reasoning == "thinking"

    run_virtual(monkeypatch, scenario())


def test_ordinary_stream_preserves_reasoning_after_finish(monkeypatch):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            event("42"), event(finish="stop"),
            b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":5}}\n\n',
            event(reasoning="late reasoning"), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec())
        assert result.valid and result.reasoning == "late reasoning"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("completion", [0, 3])
def test_reasoning_without_breakdown_preserves_zero_completion_usage(monkeypatch, inline, completion):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            event("<think>thinking</think>42" if inline else "42",
                  reasoning=None if inline else "thinking"),
            event(finish="stop", usage={"completion_tokens": completion}), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec())
        assert result.valid and result.completion_tokens == completion
        assert result.output_tokens == (0 if completion == 0 else None)

    run_virtual(monkeypatch, scenario())


async def test_generation_timing_ends_at_answer_not_finish_or_usage(monkeypatch):

    client, _, _ = setup_client(monkeypatch, [
        event("33", usage={"completion_tokens": 2}), event("692F", usage={"completion_tokens": 4}),
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
        b'"usage":{"completion_tokens":4}}\n\n',
        b'data: [DONE]\n\n',
    ])
    timestamps = iter([0, 0, 39, 39.25, 44, 44.5, 45])
    patch_clock(monkeypatch, perf_counter=lambda: next(timestamps))
    async with client:
        result = await client.execute(spec())
    assert result.valid and result.output == "33692F"
    assert result.first_output_ms == 39000
    assert result.last_output_ms == 39250
    assert result.elapsed_ms == 45000
    assert result.answer_chunks == 2
    assert result.generation_tokens_per_second == 8


async def test_first_output_timestamp_precedes_json_processing(monkeypatch):
    from giraffe import client as module

    clock = [0.0]
    client, _, _ = setup_client(monkeypatch, [event("42"), event(finish="stop"),
                                           b"data: [DONE]\n\n"])
    original = module._object

    def slow_parse(payload):
        clock[0] += .2
        return original(payload)

    patch_clock(monkeypatch, perf_counter=lambda: clock[0])
    monkeypatch.setattr(module, "_object", slow_parse)
    async with client:
        result = await client.execute(spec())
    assert result.valid and result.first_output_ms == 0
    assert result.elapsed_ms == 400  # Processing remains in client completion time.


async def test_payload_hash_preparation_is_outside_inference_timer(monkeypatch):
    from giraffe import client as module

    clock = [0.0]
    client, _, _ = setup_client(monkeypatch, [event("42", finish="stop"), b"data: [DONE]\n\n"])
    original = module.hashlib.sha256

    def slow_hash(*args, **kwargs):
        clock[0] += .25
        return original(*args, **kwargs)

    patch_clock(monkeypatch, perf_counter=lambda: clock[0])
    monkeypatch.setattr(module.hashlib, "sha256", slow_hash)
    async with client:
        result = await client.execute(spec())
    assert result.valid and result.client_preparation_ms == 500
    assert result.first_output_ms == result.elapsed_ms == 0


@pytest.mark.parametrize("trailer", [[], [event("   ")]])
def test_single_answer_chunk_is_not_a_generation_speed_measurement(monkeypatch, trailer):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            event("a complete answer"), *trailer,
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            b'"usage":{"completion_tokens":4}}\n\n',
            b'data: [DONE]\n\n',
        ])
        async with client:
            result = await client.execute(spec())
        assert result.valid and result.answer_chunks == 1
        if not trailer:
            assert result.last_output_ms == result.first_output_ms
        assert result.generation_tokens_per_second is None

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize(("chunks", "error"), [
    ([event("42"), event(finish="stop")], "without [DONE]"),
    ([event("42"), b"data: [DONE]\n\n"], "without a completion finish"),
    ([b"data: {oops}\n\n"], "malformed JSON"),
    ([b"data: {}"], "unterminated SSE"),
    ([event(reasoning="42"), event(finish="stop"), b"data: [DONE]\n\n"], "no useful answer"),
    ([event("  "), event(finish="stop"), b"data: [DONE]\n\n"], "no useful answer"),
    ([b'data: {"error":{"message":"SECRET"}}\n\n'], "API error"),
    ([b'event: error\ndata: {"message":"SECRET"}\n\n'], "SSE error"),
])
def test_incomplete_or_invalid_stream_cannot_pass(monkeypatch, chunks, error):
    async def scenario():
        client, response, calls = setup_client(monkeypatch, chunks)
        async with client:
            result = await client.execute(spec())
        assert result.status == "failed" and not result.valid
        assert error in result.error
        assert "SECRET" not in result.error
        assert response.closed and len(calls) == 1

    run_virtual(monkeypatch, scenario())


def test_entire_request_deadline_closes_stalled_stream_with_partial_output(monkeypatch):
    async def scenario():
        client, response, _ = setup_client(monkeypatch, [event("42"), 0.2], timeout=0.04)
        async with client:
            result = await client.execute(spec())
        assert result.status == "timeout" and not result.valid
        assert result.output == "42"
        assert 30 <= result.elapsed_ms < 150
        assert result.max_stream_gap_ms is None
        assert response.closed

    run_virtual(monkeypatch, scenario())


def test_deadline_includes_wait_for_http_headers(monkeypatch):
    async def scenario():
        import asyncio

        async def handler(request):
            await asyncio.sleep(0.2)
            return httpx.Response(200)

        original = httpx.AsyncClient
        monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(handler), **kwargs,
        ))
        target = Target(name="local", url="http://local", model="test")
        async with LLMClient(target, RunConfig(targets=[target], request_timeout_seconds=0.03)) as client:
            result = await client.execute(spec())
        assert result.status == "timeout" and result.http_status is None
        assert result.elapsed_ms < 150

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("delayed", ["finish", "usage", "done", "close"])
def test_stream_gap_measures_only_inter_answer_intervals(monkeypatch, delayed):
    async def scenario():
        import asyncio

        tail = [
            ("finish", event(finish="stop")),
            ("usage", b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'),
            ("done", b"data: [DONE]\n\n"),
        ]
        chunks = [event("4"), event("2")]
        for name, chunk in tail:
            if delayed == name:
                chunks.append(0.04)
            chunks.append(chunk)
        client, response, _ = setup_client(monkeypatch, chunks)
        if delayed == "close":
            async def close():
                await asyncio.sleep(0.04)
                response.closed = True
            response.aclose = close
        async with client:
            result = await client.execute(spec())
        assert result.valid and result.answer_chunks == 2
        if delayed == "close":
            # Transport cleanup follows [DONE] and is excluded from response timing.
            assert result.elapsed_ms - result.last_output_ms < 35
            assert response.closed  # Client shutdown still joins response cleanup.
        else:
            assert result.elapsed_ms - result.last_output_ms >= 35
        assert result.max_stream_gap_ms == pytest.approx(result.last_output_ms - result.first_output_ms)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("tail", [b"\xff", b"data: unfinished"])
def test_malformed_transport_tail_after_done_preserves_completed_response(monkeypatch, tail):
    async def scenario():
        client, response, _ = setup_client(monkeypatch, [
            event("42", finish="stop"), b"data: [DONE]\n\n", tail,
        ])
        async with client:
            result = await client.execute(spec())
            body_bytes = result.response_body_bytes
        assert result.status == "completed" and result.valid and result.output == "42"
        assert result.response_body_bytes == body_bytes
        assert response.closed and not client._stream_drains

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("repeat_cancel", [False, True])
def test_cancelled_shutdown_joins_stream_drain_before_propagating(monkeypatch, repeat_cancel):
    async def scenario():
        import asyncio
        from giraffe import client as module

        close_release, second_cancel = asyncio.Event(), asyncio.Event()
        responses, parsers, records, clients = [], [], [], []
        owner = None

        class PendingTail(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield event("42", finish="stop")
                # Reproduce a ready monitor cancelling the owner before the newly
                # scheduled drain has entered its response/parser cleanup scopes.
                asyncio.get_running_loop().call_soon(owner.cancel)
                yield b"data: [DONE]\n\n"
                await asyncio.Event().wait()

            async def aclose(self):
                if repeat_cancel:
                    def cancel_again():
                        owner.cancel()
                        second_cancel.set()

                    asyncio.get_running_loop().call_soon(cancel_again)
                    await close_release.wait()
                self.closed = True

        body = PendingTail()

        def respond(request):
            response = httpx.Response(200, stream=body, request=request,
                headers={"content-type": "text/event-stream"},
                extensions={"http_version": b"HTTP/1.1"})
            responses.append(response)
            return response

        actual_client, actual_events = httpx.AsyncClient, module._sse_events
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: actual_client(
            **kwargs, transport=httpx.MockTransport(respond)))

        def capture_events(*args, **kwargs):
            parser = actual_events(*args, **kwargs)
            parsers.append(parser)
            return parser

        monkeypatch.setattr(module, "_sse_events", capture_events)
        monkeypatch.setattr(module, "_STREAM_DRAIN_SECONDS", .01)
        target = Target(name="local", url="http://local", model="test")

        async def run():
            nonlocal owner
            owner = asyncio.current_task()
            async with LLMClient(target, RunConfig(targets=[target])) as client:
                clients.append(client)
                records.append(await client.execute(spec()))

        pending = asyncio.create_task(run())
        repeated = None
        try:
            async with asyncio.timeout(1):
                if repeat_cancel:
                    repeated = asyncio.create_task(second_cancel.wait())
                    await asyncio.wait((pending, repeated), return_when=asyncio.FIRST_COMPLETED)
                    if repeated.done():
                        assert pending.cancelling() == 2
                        assert not pending.done() and clients[0]._client is not None
                        assert not body.closed
                        close_release.set()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            assert records[0].valid and records[0].status == "completed"
            assert pending.cancelling() == (2 if repeat_cancel else 1)
            assert responses[0].is_closed and body.closed
            assert parsers[0].ag_frame is None
            assert not clients[0]._stream_drains and clients[0]._client is None
        finally:
            close_release.set()
            if repeated is not None:
                repeated.cancel()
                await asyncio.gather(repeated, return_exceptions=True)
            await asyncio.gather(pending, return_exceptions=True)
            for parser in parsers:
                await parser.aclose()
            for response in responses:
                await response.aclose()
            for client in clients:
                await client.__aexit__()

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("error_type,status", [(httpx.ConnectTimeout, "failed"),
    (httpx.ReadTimeout, "timeout"), (httpx.PoolTimeout, "timeout")])
def test_httpx_timeouts_before_headers_have_transport_aware_status(monkeypatch, error_type, status):
    async def scenario():
        def handler(request):
            raise error_type("SECRET", request=request)

        original = httpx.AsyncClient
        monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(handler), **kwargs,
        ))
        target = Target(name="local", url="http://local", model="test")
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            result = await client.execute(spec())
        assert result.status == status and result.http_status is None
        category = "request failed" if status == "failed" else "request timeout"
        assert result.error == f"{category} ({error_type.__name__})"
        assert (result.error_code, result.exception_class) == (
            "request_failed" if status == "failed" else "transport_timeout", error_type.__name__)
        assert "SECRET" not in result.error

    run_virtual(monkeypatch, scenario())


def test_connection_failure_remains_distinct_from_timeout_and_sanitized(monkeypatch):
    async def scenario():
        def handler(request):
            raise httpx.ConnectError("SECRET TLS connection failed", request=request)

        original = httpx.AsyncClient
        monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(handler), **kwargs,
        ))
        target = Target(name="local", url="http://local", model="test")
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            result = await client.execute(spec())
        assert result.status == "failed" and result.http_status is None
        assert result.error == "request failed (ConnectError)"
        assert (result.error_code, result.exception_class) == ("request_failed", "ConnectError")

    run_virtual(monkeypatch, scenario())


def test_intentional_disconnect_differs_from_timeout(monkeypatch):
    async def scenario():
        client, response, _ = setup_client(monkeypatch, [event("42"), 0.2])
        async with client:
            result = await client.execute(spec(cancel_after_ms=30))
        assert result.status == "cancelled" and result.error == "intentional cancellation"
        assert (result.error_code, result.exception_class) == ("intentional_cancellation", None)
        assert not result.valid and result.output == "42" and response.closed

    run_virtual(monkeypatch, scenario())


def test_run_cancellation_returns_partial_record_and_closes_connection(monkeypatch):
    async def scenario():
        import asyncio

        client, response, _ = setup_client(monkeypatch, [event("42"), 0.2])
        signal = asyncio.Event()
        async with client:
            task = asyncio.create_task(client.execute(spec(), first_output_event=signal))
            await asyncio.wait_for(signal.wait(), timeout=1)
            task.cancel()
            result = await task
        assert result.status == "cancelled" and result.error == "run cancelled"
        assert (result.error_code, result.exception_class) == ("external_cancellation", None)
        assert result.output == "42" and response.closed

    run_virtual(monkeypatch, scenario())


def test_normal_length_cap_is_a_valid_but_distinct_completion(monkeypatch):
    async def scenario():
        client, _, calls = setup_client(monkeypatch, [
            event("42", finish="length"), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec(max_tokens=999, options={
                "model": "wrong", "max_tokens": 10000, "max_completion_tokens": 10000, "n": 5,
            }))
        assert result.valid and result.finish_reason == "length"
        request = json.loads(calls[0].content)
        assert request["max_tokens"] == result.requested_max_tokens == 999
        assert request["model"] == "test" and request["n"] == 1
        assert "max_completion_tokens" not in request

    run_virtual(monkeypatch, scenario())


def test_nonstream_completion_uses_only_server_counts_and_identity(monkeypatch):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, stream=False, body={
            "model": "observed", "backend_id": "worker-3",
            "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 6, "completion_tokens": 21,
                      "completion_tokens_details": {"reasoning_tokens": 20}},
        })
        async with client:
            result = await client.execute(spec())
        assert result.valid and not result.stream
        assert result.output_tokens == 1 and result.input_tokens == 6
        assert result.completion_tokens == 21  # The token cap applies to all generated tokens.
        assert result.observed_model == "observed" and result.backend_id == "worker-3"
        assert result.max_stream_gap_ms is None

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("body", [
    {"error": {"message": "secret-value"}},
    {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
    {"choices": [{"message": {"content": "42"}, "finish_reason": None}]},
])
def test_http_200_nonstream_errors_and_empty_results_fail(monkeypatch, body):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, body=body, stream=False)
        async with client:
            result = await client.execute(spec())
        assert not result.valid and result.status == "failed"
        assert "secret-value" not in result.error

    run_virtual(monkeypatch, scenario())


def test_missing_credentials_fail_before_request(monkeypatch):
    async def scenario():
        monkeypatch.delenv("GIRAFFE_MISSING_TEST_KEY", raising=False)
        target = Target(name="local", url="http://local", model="test",
                        api_key_env="GIRAFFE_MISSING_TEST_KEY")
        with pytest.raises(ValueError, match="GIRAFFE_MISSING_TEST_KEY"):
            async with LLMClient(target, RunConfig(targets=[target])):
                pass

    run_virtual(monkeypatch, scenario())


def test_unbounded_response_without_newline_is_capped(monkeypatch):
    async def scenario():
        monkeypatch.setattr("giraffe.client._MAX_RESPONSE_BYTES", 100)
        client, response, _ = setup_client(monkeypatch, [b"data: " + b"x" * 60, b"x" * 60])
        async with client:
            result = await client.execute(spec())
        assert result.status == "failed" and "safety limit" in result.error
        assert response.closed

    run_virtual(monkeypatch, scenario())


def test_sse_allows_bare_carriage_return_line_endings(monkeypatch):
    async def scenario():
        raw = (event("42", finish="stop") + b"data: [DONE]\n\n").replace(b"\n", b"\r")
        client, _, _ = setup_client(monkeypatch, [raw])
        async with client:
            result = await client.execute(spec())
        assert result.valid and result.output == "42"

    run_virtual(monkeypatch, scenario())


def test_stream_request_json_error_is_not_misclassified_as_empty_sse(monkeypatch):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, body={"error": {"message": "secret-value"}})
        async with client:
            result = await client.execute(spec())
        assert result.status == "failed" and "API error" in result.error
        assert "secret-value" not in result.error

    run_virtual(monkeypatch, scenario())


def tool_event(delta, finish=None, **choice_fields):
    return ("data: " + json.dumps({"choices": [{
        "delta": delta, "finish_reason": finish, **choice_fields,
    }]}, ensure_ascii=False) + "\n\n").encode()


def tool_call(index=0, *, call_id="call-secret", name="get_weather", arguments='{"city":"Delhi"}'):
    return {"index": index, "id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


@pytest.mark.parametrize("stream", [True, False])
def test_mixed_content_and_interleaved_calls_reconstruct_identically(monkeypatch, stream):
    async def scenario():
        expected_calls = [tool_call(), tool_call(1, call_id="second-secret", name="get_time",
                                              arguments='{"zone":"Asia/Kolkata"}')]
        if stream:
            raw = b"".join([
                tool_event({"content": "Before 🦒. "}),
                tool_event({"content": "Between. ", "tool_calls": [
                    tool_call(1, call_id="second-secret", name="get_", arguments='{"zone":'),
                    tool_call(name="get_", arguments='{"city":'),
                ]}),
                tool_event({"tool_calls": [{"index": 0, "function": {
                    "name": "weather", "arguments": '"Delhi"}'}}]}),
                tool_event({"tool_calls": [{"index": 1, "function": {
                    "name": "time", "arguments": '"Asia/Kolkata"}'}}]}),
                tool_event({"content": "After."}, "tool_calls"), b"data: [DONE]\n\n",
            ])
            # Split every UTF-8 byte, SSE frame, function name, and JSON argument boundary.
            client, _, _ = setup_client(monkeypatch, [bytes([byte]) for byte in raw])
        else:
            client, _, _ = setup_client(monkeypatch, stream=False, body={"choices": [{
                "message": {"content": "Before 🦒. Between. After.", "tool_calls": expected_calls},
                "finish_reason": "tool_calls", "index": 0,
            }]})
        async with client:
            result = await client.execute(spec(scorer="tool"))
        assert result.valid and result.output == "Before 🦒. Between. After."
        assert result.tool_calls == [{k: v for k, v in call.items() if k != "index"}
                                     for call in expected_calls]
        assert result.finish_reason == "tool_calls" and result.stream_terminated
        assert result.response_events
        trace = json.dumps(result.response_events)
        for secret in ("Before", "Between", "After", "Delhi", "Kolkata", "get_", "secret"):
            assert secret not in trace
        content_events = [item for item in result.response_events if item["kind"] == "content"]
        assert sum(item["length"] for item in content_events) == len(result.output)
        if stream:
            assert [(item["offset"], item["length"]) for item in content_events] == [(0, 10), (10, 9), (19, 6)]
            assert [item["sequence"] for item in content_events] == [0, 1, 4]
            tool_events = [item for item in result.response_events if item["kind"] == "tool_call"]
            assert [item["index"] for item in tool_events] == [1, 0, 0, 1]
            assert tool_events[0]["sequence"] == content_events[1]["sequence"]
            assert tool_events[0]["id_present"] and not tool_events[2]["id_present"]

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("suffixes,expected", [
    ([" trailing", " trailing"], "prefix trailing trailing"),
    ([], "prefix"),
])
def test_transport_preserves_missing_and_duplicate_content_for_scoring(monkeypatch, suffixes, expected):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            tool_event({"content": "prefix", "tool_calls": [tool_call()]}),
            *[tool_event({"content": suffix}) for suffix in suffixes],
            tool_event({}, "tool_calls"), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec(scorer="tool"))
        assert result.valid and result.output == expected
        assert sum(item["length"] for item in result.response_events if item["kind"] == "content") == len(expected)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("terminal", ["length", "tool_calls"])
def test_repeated_terminal_reason_cannot_erase_truncation(monkeypatch, terminal):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            tool_event({"tool_calls": [tool_call()]}, "length"),
            tool_event({}, terminal), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec(scorer="tool"))
        assert not result.valid and result.finish_reason == "length"
        assert "repeated completion finish reason" in result.error
        assert result.tool_calls[0]["function"]["name"] == "get_weather"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("index", [None, True, -1, 16, "0"])
def test_stream_tool_index_is_required_and_bounded(monkeypatch, index):
    async def scenario():
        call = tool_call(index)
        if index is None:
            del call["index"]
        client, _, _ = setup_client(monkeypatch, [
            tool_event({"tool_calls": [call]}, "tool_calls"), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec(scorer="tool"))
        assert not result.valid and "invalid tool-call index" in result.error

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("index", [1, -1, True, "0", None])
def test_explicit_choice_index_must_be_zero(monkeypatch, index):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            tool_event({"content": "42"}, "stop", index=index), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec())
        assert not result.valid and "invalid completion choice index" in result.error

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("calls", [
    [tool_call(call_id="")],
    [tool_call(), tool_call(1)],
    [{k: v for k, v in tool_call().items() if k != "type"}],
])
def test_incomplete_or_duplicate_call_identity_fails_with_content(monkeypatch, calls):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            tool_event({"content": "visible", "tool_calls": calls}, "tool_calls"), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec(scorer="tool"))
        assert not result.valid and "incomplete tool-call" in result.error
        assert result.output == "visible" and result.tool_calls

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("trailer,error", [
    ([tool_event({}, "tool_calls")], "without [DONE]"),
    ([b"data: [DONE]\n\n"], "without a completion finish"),
    ([tool_event({}, "tool_calls"), tool_event({"content": "late"})], "after the finish reason"),
    ([tool_event({"tool_calls": [{"index": 0, "id": "conflicting"}]})], "conflicting tool-call"),
])
def test_invalid_mixed_stream_preserves_partial_evidence(monkeypatch, trailer, error):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            tool_event({"content": "before", "tool_calls": [tool_call()]}), *trailer,
        ])
        async with client:
            result = await client.execute(spec(scorer="tool"))
        assert not result.valid and error in result.error
        assert result.output == "before" and result.tool_calls[0]["id"] == "call-secret"
        assert result.response_events

    run_virtual(monkeypatch, scenario())


def test_response_event_trace_is_bounded_without_truncating_answer(monkeypatch):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            *[tool_event({"content": "x"}) for _ in range(300)],
            tool_event({"tool_calls": [tool_call()]}, "tool_calls"), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec(scorer="tool"))
        assert result.valid and result.output == "x" * 300
        assert len(result.response_events) == 256 and result.response_events_truncated
        assert result.tool_calls[0]["function"]["name"] == "get_weather"

    run_virtual(monkeypatch, scenario())


def test_response_event_trace_is_absent_for_non_tool_scorers(monkeypatch):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [event("42", finish="stop"), b"data: [DONE]\n\n"])
        async with client:
            result = await client.execute(spec())
        assert result.valid and not result.response_events and not result.response_events_truncated

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("arguments,expected", [
    ([], '{"city":'),
    (['"Delhi"}', '"Delhi"}'], '{"city":"Delhi"}"Delhi"}'),
])
def test_transport_preserves_missing_and_duplicate_tool_fragments(monkeypatch, arguments, expected):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            tool_event({"tool_calls": [tool_call(arguments='{"city":')]}),
            *[tool_event({"tool_calls": [{"index": 0, "function": {"arguments": part}}]})
              for part in arguments],
            tool_event({}, "tool_calls"), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec(scorer="tool"))
        # Structural transport validity does not pretend to establish semantic validity.
        assert result.valid and result.tool_calls[0]["function"]["arguments"] == expected
        assert sum(item["arguments_length"] for item in result.response_events) == len(expected)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("stream", [True, False])
def test_null_content_remains_valid_for_tool_only_responses(monkeypatch, stream):
    async def scenario():
        content = {"content": None, "tool_calls": [tool_call()]}
        if stream:
            client, _, _ = setup_client(monkeypatch, [
                tool_event(content, "tool_calls"), b"data: [DONE]\n\n",
            ])
        else:
            client, _, _ = setup_client(monkeypatch, stream=False, body={"choices": [{
                "message": content, "finish_reason": "tool_calls",
            }]})
        async with client:
            result = await client.execute(spec(scorer="tool"))
        assert result.valid and not result.output
        assert [item["kind"] for item in result.response_events] == ["tool_call"]

    run_virtual(monkeypatch, scenario())


def test_response_trace_limit_is_not_truncation_without_an_omitted_event(monkeypatch):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [
            *[tool_event({"content": "x"}) for _ in range(255)],
            tool_event({"tool_calls": [tool_call()]}, "tool_calls"), b"data: [DONE]\n\n",
        ])
        async with client:
            result = await client.execute(spec(scorer="tool"))
        assert result.valid and len(result.response_events) == 256
        assert not result.response_events_truncated

    run_virtual(monkeypatch, scenario())


def test_response_activity_requires_body_including_comments_and_partial_sse_bytes(monkeypatch):
    import asyncio

    from giraffe.client import no_response_failure
    from tests.virtual_clock import run_virtual

    client, transport, _ = setup_client(monkeypatch, [
        b": heartbeat\n\n", .005, b"data: {", .005, b'"incomplete"', .1], timeout=.03)
    activity = []
    client.on_response = lambda: activity.append(asyncio.get_running_loop().time())

    async def scenario():
        async with client:
            return await client.execute(spec())

    # Virtual time: the 30 ms read timeout can't fire before the 10 ms of chunks under load.
    record = run_virtual(monkeypatch, scenario())
    assert record.status == "timeout" and record.http_status == 200
    assert record.output == "" and record.chunks == 0
    assert len(activity) == 3  # Only raw body reads, before SSE parsing.
    # Each body read (comment, then partial bytes) counts as activity when it arrives.
    assert [b - a for a, b in zip(activity, activity[1:])] == pytest.approx([.005, .005])
    assert record.response_body_bytes > 0
    assert not record.workload
    assert not no_response_failure(record)
    assert transport.closed


@pytest.mark.parametrize("status", [200, 503])
def test_readiness_uses_headers_without_updating_watchdog(monkeypatch, status):
    async def scenario():

        target = Target(name="local", url="http://local", model="test")
        transport = Chunks([1.0, b"body"])
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(**kwargs,
            transport=httpx.MockTransport(lambda _: httpx.Response(status, stream=transport))))
        responses = []
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            client.on_response = lambda: responses.append(True)
            assert await client.ready(clock.monotonic() + .02) == (status == 200)
        assert responses == [] and transport.closed

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("kind", [httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError,
                                  httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout,
                                  httpx.PoolTimeout, ValueError])
def test_only_network_no_response_failures_qualify(monkeypatch, kind):
    async def scenario():
        from giraffe.client import no_response_failure

        target = Target(name="local", url="http://local", model="test")
        original = httpx.AsyncClient

        def failed(_):
            raise kind("unavailable")

        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(**kwargs,
            transport=httpx.MockTransport(failed)))
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            record = await client.execute(spec())
        assert no_response_failure(record) == (kind not in {httpx.PoolTimeout, ValueError})

    run_virtual(monkeypatch, scenario())


def test_cancelled_setup_closes_client_created_in_background(monkeypatch):
    async def scenario():
        import asyncio
        import threading

        started, release = threading.Event(), threading.Event()
        actual = httpx.AsyncClient
        created = []

        def slow_client(**kwargs):
            started.set()
            assert release.wait(timeout=1)
            client = actual(**kwargs, transport=httpx.MockTransport(lambda _: httpx.Response(200)))
            created.append(client)
            return client

        monkeypatch.setattr(httpx, 'AsyncClient', slow_client)
        target = Target(name='local', url='http://local', model='test')
        client = LLMClient(target, RunConfig(targets=[target]))
        setup = asyncio.create_task(client.__aenter__())
        async with asyncio.timeout(1):
            while not started.is_set():
                await asyncio.sleep(0)
            setup.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await setup
        assert created and all(item.is_closed for item in created)
        assert client._client is None

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("consumer", ["sse", "limited_body"])
def test_response_consumers_close_their_byte_iterator_on_early_exit(monkeypatch, consumer):
    async def scenario():
        import asyncio
        from types import SimpleNamespace
        from giraffe import client as module

        closed = asyncio.Event()

        async def chunks():
            try:
                yield b"data: {}\n\n"
                await asyncio.Event().wait()
            finally:
                closed.set()

        stream = chunks()
        response = SimpleNamespace(aiter_bytes=lambda: stream)
        events = None
        try:
            if consumer == "sse":
                events = module._sse_events(response)
                assert (await anext(events))[:2] == ("message", "{}")
                await events.aclose()
            else:
                monkeypatch.setattr(module, "_MAX_RESPONSE_BYTES", 2)
                with pytest.raises(module._ProtocolError, match="safety limit"):
                    await module._limited_body(response)
            assert closed.is_set()
        finally:
            if events is not None:
                await events.aclose()
            await stream.aclose()

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("failure", ["protocol", "cancellation"])
def test_execute_closes_untransferred_sse_iterator_before_return(monkeypatch, failure):
    async def scenario():
        import asyncio
        import time
        from giraffe import client as module

        closed = asyncio.Event()

        async def events(*args, **kwargs):
            try:
                payload = "{" if failure == "protocol" else json.dumps(
                    {"choices": [{"delta": {"content": "42"}, "finish_reason": None}]})
                yield "message", payload, time.perf_counter()
                if kwargs.get("mark_read_end"):
                    yield None, "", time.perf_counter()
                await asyncio.Event().wait()
            finally:
                closed.set()

        client, response, _ = setup_client(monkeypatch, [event("42")])
        monkeypatch.setattr(module, "_sse_events", events)
        async with client:
            record = await client.execute(spec(cancel_after_chunks=1 if failure == "cancellation" else None))
            assert record.status == ("failed" if failure == "protocol" else "cancelled")
            assert closed.is_set() and response.closed

    run_virtual(monkeypatch, scenario())


def test_completed_body_with_cancelled_close_is_not_valid(monkeypatch):
    async def scenario():
        import asyncio

        class CancelledClose(Chunks):
            async def aclose(self):
                self.closed = True
                raise asyncio.CancelledError

        transport = CancelledClose([event("42", finish="stop"), b"data: [DONE]\n\n"])
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(lambda _: httpx.Response(
                200, stream=transport, headers={"content-type": "text/event-stream"},
                extensions={"http_version": b"HTTP/2"},
            )), **kwargs,
        ))
        target = Target(name="local", url="http://local", model="test")
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            record = await client.execute(spec())

        assert record.output == "42" and record.stream_terminated and transport.closed
        assert record.status == "cancelled"
        assert record.valid is False

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("base,path", [
    ("http://server", "/v1"),
    ("http://server/", "/v1"),
    ("http://server/v1/", "/v1"),
    ("http://server/v1/chat/completions", "/v1"),
    ("http://server/v1/chat/completions/", "/v1"),
    ("http://server/openai/deployments/a%2Fb", "/openai/deployments/a%2Fb"),
])
def test_completion_url_keeps_api_version_after_the_complete_path(base, path):
    from giraffe.client import completion_url

    query = "?api-version=2024-02-01"
    assert completion_url(base + query) == "http://server" + path + "/chat/completions" + query


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("health_fallback", [False, True])
def test_inference_and_readiness_preserve_api_version(monkeypatch, stream, health_fallback):
    async def scenario():

        requests = []

        def respond(request):
            requests.append(request)
            if request.method == "GET":
                return httpx.Response(404 if health_fallback and request.url.path.endswith("/models") else 200)
            if stream:
                return httpx.Response(200, text=(
                    'data: {"choices":[{"delta":{"content":"42"},"finish_reason":"stop"}]}\n\n'
                    'data: [DONE]\n\n'), headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"choices": [
                {"message": {"content": "42"}, "finish_reason": "stop"}]})

        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(respond), **kwargs))
        monkeypatch.setenv("AZURE_TEST_KEY", "private-header-key")
        target = Target(name="local", model="test",
            url="http://server/openai/deployments/example?api-version=2024-02-01",
            headers_env={"api-key": "AZURE_TEST_KEY"})
        async with LLMClient(target, RunConfig(targets=[target], stream=stream)) as client:
            assert await client.ready(clock.monotonic() + 5)
            record = await client.execute(spec(stream=stream))
        assert record.valid and record.output == "42"
        paths = ["/openai/deployments/example/models"]
        if health_fallback:
            paths.append("/health")
        paths.append("/openai/deployments/example/chat/completions")
        assert [request.url.path for request in requests] == paths
        assert all(request.url.query == b"api-version=2024-02-01" for request in requests)
        assert all(request.headers["api-key"] == "private-header-key" for request in requests)

    run_virtual(monkeypatch, scenario())
