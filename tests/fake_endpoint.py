"""Deterministic loopback HTTP fixture, not a model or a readiness benchmark.

Token counts are synthetic whitespace counts. This helper exists only to seed
observable completion, semantic and timing faults through the actual HTTP path.

The response logic is a pure scenario (``_Scenario``) that yields events:
``("head", status, headers)``, ``("data", bytes)`` and ``("wait", seconds)``, where a
wait ends early when the endpoint stops (``None`` waits for the stop). ``FakeEndpoint``
plays it on a real socket with real waits; ``tests/sim_endpoint.py`` plays the same
scenario in memory on the event loop's (virtual) clock.
"""

from __future__ import annotations

import json
import re
import uuid
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

Event = tuple
EXIT_GUARD_SECONDS = 10  # hang guard for handler threads at exit, not a pacing window


def _head(status: int, headers: list[tuple[str, str]]) -> Event:
    return ("head", status, headers)


def is_completion(method: str, path: str) -> bool:
    return method == "POST" and path == "/v1/chat/completions"


def begin_completion(endpoint, payload: dict[str, Any], preflight_marker: str | None) -> None:
    with endpoint._lock:
        endpoint.requests.append(payload)
        endpoint.preflight_markers.append(preflight_marker)
        endpoint.request_started_at.append(endpoint._now())
        endpoint.active += 1
        endpoint.peak_active = max(endpoint.peak_active, endpoint.active)


def end_completion(endpoint, disconnected: bool) -> None:
    with endpoint._lock:
        endpoint.active -= 1
        endpoint.request_finished_at.append(endpoint._now())
        endpoint.disconnects += disconnected
        endpoint._settled.notify_all()


class _Scenario:
    """Pure response logic shared by the socket and in-memory endpoints."""

    def __init__(self, endpoint, host=None):
        self.endpoint, self.host = endpoint, host

    def _call(self, name: str, *args: Any) -> Iterator[Event]:
        """Sub-dispatch; a socket ``Handler`` host plays it through its own (patchable) method."""
        if self.host is None:
            return getattr(self, name)(*args)
        getattr(self.host, name)(*args)
        return iter(())

    def _json(self, status: int, value: dict[str, Any], extra_headers=()) -> Iterator[Event]:
        content = json.dumps(value).encode()
        yield _head(status, [("Content-Type", "application/json"), ("Content-Length", str(len(content))),
                             *extra_headers, ("Connection", "close")])
        yield ("data", content)

    def get(self, path: str) -> Iterator[Event]:
        endpoint = self.endpoint
        if path == "/metrics" and endpoint._engine() == "ollama":
            yield from self._json(404, {"error": {"message": "unknown fixture path"}})  # Ollama has no /metrics.
            return
        if path == "/metrics":
            endpoint.metrics_reads += 1
            text = endpoint.metrics_text
            if endpoint._engine() == "vllm":
                text += endpoint._vllm_prefill_metrics()
            elif endpoint.timings is not None and endpoint.timings.get("metrics"):
                text = (f"llamacpp:prompt_tokens_total {endpoint.prompt_tokens_total}\n"
                        f"llamacpp:prompt_seconds_total {endpoint.prompt_seconds_total}\n"
                        "llamacpp:requests_processing 0\nllamacpp:requests_deferred 0\n")
            content = text.encode()
            yield _head(endpoint.metrics_status, [("Content-Type", "text/plain"), ("Content-Length", str(len(content)))])
            yield ("data", content)
            return
        if path == "/configuration":
            endpoint.collector_reads += 1
            doc = endpoint.discovery_export
            if endpoint.collector_changes and endpoint.collector_reads>1:
                doc = {"serving": {"scheduler": "priority", "max_num_seqs": 4}}
            yield from self._json(200, doc)
            return
        if path == "/api/version":
            endpoint.api_version_reads += 1
        if path in {"/version", "/api/version"}:
            version = endpoint._api_version() if path == "/api/version" else "0.30.0"
            yield from (self._json(200, {"version": version}) if version else
                        self._json(404, {"error": {"message": "unknown fixture path"}}))
            return
        if path in {"/api/tags", "/api/ps"}:
            yield from self._json(200, {"models": [{"model": "fake-model", "digest": "model-digest",
                                        "context_length": 2048}]})
            return
        if path == "/v1/models":
            yield from self._json(200, {"object": "list", "data": [{"id": "fake-model"}]})
        else:
            yield from self._json(404, {"error": {"message": "unknown fixture path"}})

    def post_other(self, path: str) -> Iterator[Event]:
        """Non-completion POST routes; the body has already been read."""
        if path == "/api/show":
            yield from self._json(200, {"details": {"quantization_level": "Q4_K_M"}})
            return
        yield from self._json(404, {"error": {"message": "unknown fixture path"}})

    def _tools(self, payload, mode):
        function = "wrong" if mode=="tool_wrong" else "get_weather"
        arguments = "{broken" if mode=="tool_malformed" else '{"city":42}' if mode=="tool_schema" else '{"city":"Delhi"}'
        calls = [{"id": "call-1", "type": "function", "function": {"name": function, "arguments": arguments}}]
        if mode=="tool_multiple":
            calls += [{"id": "call-2", "type": "function", "function": {"name": function, "arguments": arguments}}]
        text = ""
        if mode.startswith("tool_content"):
            arguments = '{"city":"Warsaw"}'
            calls[0]["function"]["arguments"] = arguments
            text = "Checking Warsaw. "
            if mode != "tool_content_missing":
                text += "Request prepared."
            if mode == "tool_content_duplicate":
                text += "Request prepared."
        if mode=="tool_missing":
            yield from self._json(200, {"choices": [{"message": {"content": arguments}, "finish_reason": "stop"}]})
            return
        if not payload.get("stream"):
            yield from self._json(200, {"model": payload["model"], "choices": [{"message": {"content": text or None, "tool_calls": calls}, "finish_reason": "tool_calls"}]})
            return
        yield _head(200, [("Content-Type", "text/event-stream"), ("Connection", "close")])
        def event(delta, finish=None):
            data = {"model": payload["model"], "choices": [{"delta": delta, "finish_reason": finish}]}
            yield ("data", ("data: "+json.dumps(data)+"\n\n").encode())
        if text:
            yield from event({"content": "Checking Warsaw. "})
        yield from event({"tool_calls": [dict(index=i, id=c["id"], type="function", function={"name": c["function"]["name"][:4], "arguments": c["function"]["arguments"][:4]}) for i,c in enumerate(calls)]})
        yield from event({"tool_calls": [{"index": i, "function": {"name": c["function"]["name"][4:], "arguments": c["function"]["arguments"][4:]}} for i,c in enumerate(calls)]})
        yield from event({"content": text.removeprefix("Checking Warsaw. ")} if text else {}, "tool_calls")
        if mode!="tool_truncated":
            yield ("data", b"data: [DONE]\n\n")

    def _logprobs(self, payload, mode, output):
        endpoint = self.endpoint
        with endpoint._lock:
            index = getattr(endpoint, "logprob_index", 0)
            endpoint.logprob_index = index + 1
        yield ("wait", endpoint.first_token_delay)
        if mode in {"logprob_rejected", "logprob_http_error"}:
            yield from self._json(400 if mode == "logprob_rejected" else 503,
                       {"error": {"param": "logprobs" if mode == "logprob_rejected" else None}})
            return
        probability = -.05
        if mode == "logprob_variable" and index >= 6:
            probability = [-.05, -.08, -.02][((index - 6) // 2) % 3]
        if payload.get("stream"):
            yield _head(200, [("Content-Type", "text/event-stream"), ("Connection", "close")])
            def event(delta, evidence=None, finish=None):
                choice = {"index": 0, "delta": delta, "finish_reason": finish}
                if mode != "logprob_absent":
                    choice["logprobs"] = evidence
                yield ("data", ("data: " + json.dumps({"model": payload["model"],
                    "choices": [choice]}) + "\n\n").encode())
            yield from event({"role": "assistant"})
            for text in re.findall(r"\S+\s*", output):
                chosen = {"token": text, "bytes": list(text.encode()), "logprob": probability}
                alternatives = [chosen.copy(), {"token": "ALT_ONLY_SECRET", "bytes": list(b"ALT_ONLY_SECRET"), "logprob": -2.0}]
                token = {**chosen, "top_logprobs": alternatives[:payload["top_logprobs"]]}
                if mode == "logprob_malformed":
                    token["logprob"] = "bad"
                elif mode == "logprob_sentinel":
                    token["logprob"] = -9999.0
                    token["top_logprobs"] = []
                yield from event({"content": text}, None if mode == "logprob_missing" else {"content": [token]})
                yield ("wait", endpoint.chunk_delay)
            yield from event({}, finish="length" if mode == "logprob_length" else "stop")
            if mode != "logprob_eof":
                yield ("data", b"data: [DONE]\n\n")
            return
        chosen = {"token": output, "bytes": list(output.encode()), "logprob": probability}
        alternatives = [chosen.copy(), {"token": "ALT_ONLY_SECRET", "bytes": list(b"ALT_ONLY_SECRET"), "logprob": -2.0}]
        token = {**chosen, "top_logprobs": alternatives[:payload["top_logprobs"]]}
        evidence = {"content": [token]}
        if mode == "logprob_missing":
            evidence = None
        elif mode == "logprob_sentinel":
            token["logprob"] = -9999.0
            token["top_logprobs"] = []
        elif mode == "logprob_malformed":
            token["logprob"] = float("nan")
        elif mode == "logprob_wrong":
            output = "WRONG"
            token.update(token=output, bytes=list(output.encode()), top_logprobs=[])
        yield from self._json(200, {"model": payload["model"], "choices": [{"index": 0,
            "message": {"role": "assistant", "content": output},
            "finish_reason": "length" if mode == "logprob_length" else "stop",
            "logprobs": evidence}], "usage": {"prompt_tokens": 32, "completion_tokens": 1}})

    def _conversation(self, payload, mode):
        messages = payload['messages']
        results = [m for m in messages if m['role'] == 'tool']
        initial = not results or messages[-1]['role'] == 'user'
        retry = bool(results and json.loads(results[-1]['content']).get('error'))
        calls, text = [], ''
        if initial or retry or mode in {'conversation_repeat', 'conversation_repeat_truncated', 'conversation_repeat_semantic', 'conversation_repeat_timeout'}:
            city = 'Paris' if messages[-1].get('content') == 'Now check Paris.' else 'Warsaw'
            if mode == 'conversation_wrong_city':
                city = 'Berlin'
            arguments = '{broken' if mode == 'conversation_malformed' else json.dumps({'city': city})
            if mode == 'conversation_repeat_semantic':
                arguments = '{"city":"Warsaw","days":1}' if initial else '{"days":1.0,"city":"Warsaw"}'
            calls = [{'id': 'fresh-' + str(len(messages)), 'type': 'function',
                      'function': {'name': 'get_weather', 'arguments': arguments}}]
            if mode == 'conversation_missing_id':
                calls[0]['id'] = ''
            if 'two cities' in messages[0]['content']:
                calls.append({'id': 'second-' + str(len(messages)), 'type': 'function',
                              'function': {'name': 'get_weather', 'arguments': '{"city":"Paris"}'}})
            if mode == 'conversation_duplicate_id':
                calls.append(dict(calls[0]))
            text = 'Checking.'
            if mode == 'conversation_initial_text':
                calls, text = [], '15 sunny invented-observation'
            if mode == 'conversation_reasoning':
                text = ''
        else:
            result = json.loads(results[-1]['content'])
            if mode == 'conversation_wrong_answer':
                result['temperature_c'] = 99
            if mode == 'conversation_wrong_marker':
                result['observation_id'] = 'invented-observation'
            text = json.dumps(result)
        if results and mode == 'conversation_timeout':
            # Hang until the endpoint exits so the client deadline always fires first.
            yield ("wait", 30)
        finish = 'length' if results and mode in {'conversation_truncated', 'conversation_repeat_truncated'} else 'tool_calls' if calls else 'stop'
        extras = {'reasoning_content': 'Need weather.'} if mode == 'conversation_reasoning' else {}
        if mode == 'conversation_unknown_field':
            extras = {'unrecognized_history': 'opaque'}
        if not payload.get('stream'):
            yield from self._json(200, {'choices': [{'message': {'role': 'assistant', 'content': text or None,
                'tool_calls': calls, **extras}, 'finish_reason': finish}]})
            return
        yield _head(200, [('Content-Type', 'text/event-stream'), ('Connection', 'close')])
        def event(delta, reason=None):
            yield ("data", ('data: ' + json.dumps({'choices': [{'index': 0, 'delta': delta,
                'finish_reason': reason}]}) + '\n\n').encode())
        yield from event({'role': 'assistant', 'content': '' if text else None})
        for key, value in extras.items():
            yield from event({key: value[:5]})
            yield from event({key: value[5:]})
        yield from event({})
        yield from event({'content': text[:3] if text else None})
        if calls:
            yield from event({'tool_calls': [{'index': i, 'id': c['id'], 'type': 'function', 'function': {
                'name': c['function']['name'][:4], 'arguments': c['function']['arguments'][:3]}}
                for i, c in enumerate(calls)]})
            yield from event({'tool_calls': [{'index': i, **({'id': 'conflicting-id'} if mode == 'conversation_conflicting_id' else {}),
                'function': {'name': c['function']['name'][4:],
                'arguments': c['function']['arguments'][3:]}} for i, c in reversed(list(enumerate(calls)))]})
            if results and mode == 'conversation_repeat_timeout':
                # Hang until the endpoint exits so the client deadline always fires first.
                yield ("wait", 30)
        yield from event({'content': text[3:] if text else None}, finish)
        if not (results and mode == 'conversation_eof'):
            yield ("data", b'data: [DONE]\n\n')

    def _tool_choice(self, payload, mode):
        choice = payload.get("tool_choice")
        calls, text = [], "Hello."
        if mode != "tool_choice_text" and (choice == "required" or isinstance(choice, dict)
                                           or mode in {"tool_choice_ignored", "tool_choice_parallel", "tool_choice_bad_arguments"}):
            name = choice["function"]["name"] if isinstance(choice, dict) else "get_weather"
            if mode == "tool_choice_ignored":
                name = "get_weather"
            args = {} if name == "get_time" else {"city": "Delhi"}
            if mode == "tool_choice_bad_arguments":
                args = {"city": 42}
            calls = [{"id": "choice-1", "type": "function", "function": {
                "name": name, "arguments": json.dumps(args)}}]
            if mode == "tool_choice_parallel":
                calls.append({**calls[0], "id": "choice-2"})
            text = ""
        finish = "length" if mode == "tool_choice_truncated" else "tool_calls" if calls else "stop"
        if not payload.get("stream"):
            yield from self._json(200, {"model": payload["model"], "choices": [{"index": 0,
                "message": {"content": text or None, "tool_calls": calls}, "finish_reason": finish}]})
            return
        yield _head(200, [("Content-Type", "text/event-stream"), ("Connection", "close")])
        def event(delta, reason=None):
            yield ("data", ("data: " + json.dumps({"choices": [{"index": 0, "delta": delta,
                "finish_reason": reason}]}) + "\n\n").encode())
        yield from event({})
        if text:
            yield from event({"content": text})
        if calls:
            yield from event({"tool_calls": [{"index": i, "id": c["id"], "type": "function", "function": {
                "name": c["function"]["name"][:4], "arguments": c["function"]["arguments"][:2]}}
                for i, c in enumerate(calls)]})
            yield from event({"tool_calls": [{"index": i, "function": {
                "name": c["function"]["name"][4:], "arguments": c["function"]["arguments"][2:]}}
                for i, c in reversed(list(enumerate(calls)))]})
        yield from event({}, finish)
        if mode != "tool_choice_eof":
            yield ("data", b"data: [DONE]\n\n")

    def _completion(self, payload: dict[str, Any]):
        endpoint = self.endpoint
        if endpoint.response_delay:
            yield ("wait", endpoint.response_delay(payload))
        prompt = "\n".join(message.get("content") or "" for message in payload["messages"])
        applies = endpoint.fault_contains is None or endpoint.fault_contains in prompt
        mode = endpoint.mode if applies else "healthy"
        if (endpoint.timings is not None and (window := endpoint.timings.get("context")) and endpoint._engine() != "ollama"
                and len(endpoint._prompt_tokens(prompt)) > window):
            yield from self._json(400, {"error": {"code": 400, "type": "exceed_context_size_error",
                                                  "message": "the request exceeds the available context size, try increasing it"}})
            return
        if mode == "http_error":
            yield from self._json(503, {"error": {"message": "seeded unavailable response"}})
            return
        if mode == "rate_limited":
            yield from self._json(429, {"error": {"message": "seeded rate limit"}},
                                  [("Retry-After", str(endpoint.retry_after))])
            return
        if mode == "stall":
            # Stall until the endpoint exits or stall_seconds pass, then answer normally.
            yield ("wait", endpoint.stall_seconds)
        output = endpoint._continue_numbered_list(prompt, endpoint._answer(prompt), payload["max_tokens"])
        if mode.startswith("logprob_") and payload.get("logprobs"):
            yield from self._call("_logprobs", payload, mode, output)
            return
        if payload["messages"][-1]["content"].startswith("Suggest a name for a bakery"):
            output = "Bakery_" + uuid.uuid4().hex
        if payload["messages"][-1]["content"].startswith(("Repeat exactly the bakery name", "Repeat exactly the above answer.")):
            output = next(m["content"] for m in reversed(payload["messages"]) if m["role"]=="assistant")
        if "Use this exact bakery name for this session:" in prompt:
            values = re.findall(r"Use this exact bakery name for this session: (\w+)", prompt)
            output = values[0]
            if mode == "session_mix" and len(payload["messages"]) > 1:
                output = "Session_9999_live"
        if mode == "overlap_variation" and endpoint.active>1:
            output += " "  # Whitespace changes byte equality but keeps the exact task correct.
        if mode == "variable_correct":
            output += " " * (len(endpoint.requests)%3)
        if mode == "tool_rejection" and payload.get("tools"):
            yield from self._json(400, {"error": {"message": "unsupported tools"}})
            return
        if payload.get("tools") and mode.startswith("conversation_"):
            yield from self._call("_conversation", payload, mode)
            return
        if payload.get("tools") and mode.startswith("tool_choice_"):
            yield from self._call("_tool_choice", payload, mode)
            return
        if payload.get("tools"):
            yield from self._call("_tools", payload, mode)
            return
        if mode == "wrong":
            output = "INCORRECT"
        elif mode == "empty":
            output = ""
        stop = payload.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        for marker in stop:
            output = output.split(marker, 1)[0]
        pieces = re.findall(r"\S+\s*", output)
        budget = payload["max_tokens"]
        finish = "length" if len(pieces) > budget else "stop"
        pieces = pieces[:budget]
        output = "".join(pieces)
        usage = {"prompt_tokens": len(prompt.split()) + 8, "completion_tokens": len(pieces)}
        if endpoint.cached_tokens is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": endpoint.cached_tokens}
        timing = {}
        if endpoint.timings is not None:
            prompt_usage, timing = endpoint._prefill_response(prompt)
            usage.update(prompt_usage)
        yield ("wait", endpoint.first_token_delay)
        if not payload.get("stream"):
            yield from self._json(200, {
                "id": "fake-completion", "object": "chat.completion",
                "model": payload["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": output},
                             "finish_reason": finish}],
                **({} if endpoint.omit_usage else {"usage": usage}), **timing,
            })
            return
        yield _head(200, [("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"), ("Connection", "close")])

        def event(delta: dict[str, str], reason: str | None = None, **extra: Any):
            data = {
                "id": "fake-completion", "object": "chat.completion.chunk",
                "model": payload["model"],
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                **extra,
            }
            yield ("data", ("data: " + json.dumps(data) + "\n\n").encode())

        yield from event({"role": "assistant"})
        continuous = payload.get("stream_options", {}).get("continuous_usage_stats", False)
        include_usage = payload.get("stream_options", {}).get("include_usage", False)
        for index, piece in enumerate(pieces, 1):
            if endpoint._stopped():
                return
            extra = {"usage": {**usage, "completion_tokens": index}} if continuous and include_usage and not endpoint.omit_usage else {}
            yield from event({"content": piece}, **extra)
            yield ("wait", endpoint.chunk_delay)
        yield from event({}, finish, **({} if endpoint.omit_usage else {"usage": usage}), **timing)
        if mode != "truncated":
            yield ("data", b"data: [DONE]\n\n")



class FakeEndpoint:
    def __init__(
        self,
        *,
        mode: str = "healthy",
        first_token_delay: float = 0.005,
        chunk_delay: float = 0.002,
        fault_contains: str | None = None,
        service_slots: int | None = None,
        cached_tokens: int | None = None,
        omit_usage: bool = False,
        response_delay=None,
        timings: dict[str, Any] | None = None,
    ):
        # Engine prompt accounting: {"engine": "llamacpp" (default), "ollama" or "vllm", "preamble": template
        # tokens shared by every prompt, "ms_per_token": prompt cost, optional "build", "rate_skew", "metrics",
        # "chars_per_token", "context" (tokens; llama.cpp and vLLM answer a longer prompt with a context-size 400,
        # Ollama silently keeps its last context // 2 tokens)}.
        # Ollama: response timings as Ollama's OpenAI layer sends them (prompt_n the whole prompt, prompt_ms whole
        # milliseconds, no cache_n) with fp_ollama; "api_version" (default 0.40.17, None for 404).
        # vLLM: no timings; /metrics serves the request prefill histograms ("kv_computed": False omits the token
        # histogram, as before 0.13.0; "lag": how many of the newest of several new observations a scrape holds back, for "lag_scrapes" scrapes).
        self.timings = timings
        self._previous_tokens: list[str] = []
        self.prompt_tokens_total = 0
        self.prompt_seconds_total = 0.
        self.vllm_prompt_tokens_total = 0
        self._vllm_pending: list[dict[str, Any]] = []
        self._vllm_published = {"tokens": 0, "seconds": 0., "count": 0}
        self.omit_usage = omit_usage
        self.cached_tokens = cached_tokens
        self.response_delay = response_delay
        self.mode = mode
        self.first_token_delay = first_token_delay
        self.chunk_delay = chunk_delay
        self.fault_contains = fault_contains
        self.requests: list[dict[str, Any]] = []
        self.preflight_markers: list[str | None] = []
        self.request_started_at: list[float] = []
        self.request_finished_at: list[float] = []
        self.metrics_text = 'vllm:kv_cache_usage_perc{model_name="fake-model",engine="0"} 0.95\nvllm:num_requests_running{engine="0"} 2\nvllm:num_requests_waiting{engine="0"} 1\nvllm:num_preemptions_total{engine="0"} 5\n'
        self.metrics_status = 200
        self.metrics_reads = 0
        self.api_version_reads = 0
        self.collector_reads = 0
        self.discovery_export = {"serving": {"scheduler": "fcfs", "max_num_seqs": 2}}
        self.collector_changes = False
        self.active = 0
        self.peak_active = 0
        self.disconnects = 0
        self.retry_after = "1"
        self.stall_seconds: float | None = 30
        self._lock = threading.Lock()
        self._settled = threading.Condition(self._lock)  # notified by end_completion
        self._entered = 0  # POST handlers between do_POST entry and return
        self._stop = threading.Event()
        if service_slots is not None and service_slots < 1:
            raise ValueError("service_slots must be positive")
        self._service_slots = threading.Semaphore(service_slots) if service_slots else None
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("Use FakeEndpoint as a context manager")
        return f"http://127.0.0.1:{self._server.server_port}/v1"

    def _now(self) -> float:
        return time.monotonic()

    def _prompt_tokens(self, prompt: str) -> list[str]:
        width = self.timings.get("chars_per_token", 4)
        return ["<tpl>"] * self.timings.get("preamble", 30) + [prompt[i:i + width] for i in range(0, len(prompt), width)]

    def _engine(self) -> str | None:
        return None if self.timings is None else self.timings.get("engine", "llamacpp")

    def _api_version(self) -> str | None:
        """Ollama's /api/version; llama.cpp and vLLM have no such route."""
        engine = self._engine()
        return "0.30.0" if engine is None else self.timings.get("api_version", "0.40.17") if engine == "ollama" else None

    def _prefill_response(self, prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """(usage fields, top-level response fields) for one prompt. Four characters per token after a fixed
        template preamble; reuse is the longest common token prefix with the previous prompt, as one slot."""
        settings, engine = self.timings, self._engine()
        tokens = self._prompt_tokens(prompt)
        if engine == "ollama" and (window := settings.get("context")) and len(tokens) > window:
            tokens = tokens[-(window // 2):]  # Ollama context shift: no error, the prompt is shortened.
        with self._lock:
            reused = 0
            for left, right in zip(tokens, self._previous_tokens):
                if left != right:
                    break
                reused += 1
            self._previous_tokens = tokens
            cached = min(reused, len(tokens) - 1)
            processed = len(tokens) - cached
            milliseconds = processed * settings.get("ms_per_token", .05)
            self.prompt_tokens_total += processed
            self.prompt_seconds_total += milliseconds / 1000
            if engine == "vllm":
                self.vllm_prompt_tokens_total += len(tokens)
                self._vllm_pending.append({"tokens": processed, "seconds": milliseconds / 1000, "held": 0})
        usage = {"prompt_tokens": len(tokens), "prompt_tokens_details": {"cached_tokens": cached}}
        if engine == "vllm":
            return {"prompt_tokens": len(tokens)}, {}
        if engine == "ollama":
            whole = int(milliseconds)
            return usage, {"system_fingerprint": settings.get("build", "fp_ollama"),
                           "timings": {"prompt_n": len(tokens), "prompt_ms": whole,
                                       "prompt_per_second": len(tokens) * 1000 / whole if whole else 0,
                                       "predicted_n": 1, "predicted_ms": 1, "predicted_per_second": 1000.0}}
        rate = processed / (milliseconds / 1000) * settings.get("rate_skew", 1)
        return usage, {"system_fingerprint": settings.get("build", "b9999-0123abc"),
                       "timings": {"cache_n": cached, "prompt_n": processed, "prompt_ms": milliseconds,
                                   "prompt_per_token_ms": milliseconds / processed, "prompt_per_second": rate,
                                   "predicted_n": 1, "predicted_ms": 1.0, "predicted_per_second": 1000.0}}

    def _vllm_prefill_metrics(self) -> str:
        """vLLM V1 request histograms; a scrape publishes finished requests except the newest held back."""
        lag, scrapes = self.timings.get("lag", 0), self.timings.get("lag_scrapes", 1)
        with self._lock:
            fresh = [o for o in self._vllm_pending if not o["held"]]
            held = set(map(id, fresh[-lag:])) if lag and len(fresh) > lag else set()
            pending = []
            for observation in self._vllm_pending:
                if id(observation) in held or 0 < observation["held"] < scrapes:
                    observation["held"] += 1
                    pending.append(observation)
                    continue
                self._vllm_published["tokens"] += observation["tokens"]
                self._vllm_published["seconds"] += observation["seconds"]
                self._vllm_published["count"] += 1
            self._vllm_pending = pending
            published = dict(self._vllm_published)
        labels = '{model_name="fake-model",engine="0"}'
        lines = [f"vllm:prompt_tokens_total{labels} {self.vllm_prompt_tokens_total}",
                 f"vllm:request_prefill_time_seconds_sum{labels} {published['seconds']}",
                 f"vllm:request_prefill_time_seconds_count{labels} {published['count']}",
                 f'vllm:request_prefill_time_seconds_bucket{{model_name="fake-model",engine="0",le="+Inf"}} {published["count"]}']
        if self.timings.get("kv_computed", True):
            lines += [f"vllm:request_prefill_kv_computed_tokens_sum{labels} {published['tokens']}",
                      f"vllm:request_prefill_kv_computed_tokens_count{labels} {published['count']}"]
        return "\n".join(lines) + "\n"

    def _stopped(self) -> bool:
        return self._stop.is_set()

    def __enter__(self) -> FakeEndpoint:
        endpoint = self
        scenario = _Scenario(self)

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: Any) -> None:
                pass

            def _play(self, events: Iterator[Event]) -> None:
                for event in events:
                    if event[0] == "head":
                        self.send_response(event[1])
                        for name, value in event[2]:
                            self.send_header(name, value)
                        self.end_headers()
                    elif event[0] == "data":
                        self.wfile.write(event[1])
                        self.wfile.flush()
                    else:
                        endpoint._stop.wait(event[1])

            # Scenario entry points stay Handler methods so tests can wrap them.
            def _completion(self, payload):
                self._play(_Scenario(endpoint, self)._completion(payload))

            def _conversation(self, payload, mode):
                self._play(_Scenario(endpoint, self)._conversation(payload, mode))

            def _tool_choice(self, payload, mode):
                self._play(_Scenario(endpoint, self)._tool_choice(payload, mode))

            def _tools(self, payload, mode):
                self._play(_Scenario(endpoint, self)._tools(payload, mode))

            def _logprobs(self, payload, mode, output):
                self._play(_Scenario(endpoint, self)._logprobs(payload, mode, output))

            def do_GET(self) -> None:
                self._play(scenario.get(self.path))

            def do_POST(self) -> None:
                # In flight from entry (before the body is read), so __exit__ waits for it.
                with endpoint._settled:
                    endpoint._entered += 1
                try:
                    self._post()
                finally:
                    with endpoint._settled:
                        endpoint._entered -= 1
                        endpoint._settled.notify_all()

            def _post(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"])) if self.path in {"/api/show", "/v1/chat/completions"} else b""
                if not is_completion("POST", self.path):
                    self._play(scenario.post_other(self.path))
                    return
                payload = json.loads(body)
                begin_completion(endpoint, payload, self.headers.get("X-Giraffe-Preflight"))
                disconnected = False
                try:
                    # Optional finite service capacity creates genuine HTTP queue
                    # delay, allowing tests to observe overload without a model.
                    with endpoint._service_slots or nullcontext():
                        self._completion(payload)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    disconnected = True  # Intentional client disconnect is an exercised behavior.
                finally:
                    self.close_connection = True
                    end_completion(endpoint, disconnected)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._stop.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._server = None
        self._thread = None
        try:
            self._await_handlers()
        except AssertionError as hang:
            if exc_info[0] is None:
                raise
            # Keep the with-body's exception; the hang is secondary context, not a replacement.
            exc_info[1].add_note(f"also: {hang}")

    def _await_handlers(self) -> None:
        """Wait for handler threads (daemons, never joined by the server) to finish.

        Woken by ``_stop`` they answer and record ``request_finished_at``; counters
        read after exit are then final. The guard only turns a hang into a failure.
        """
        with self._settled:
            settled = self._settled.wait_for(
                lambda: not self._entered and len(self.request_finished_at) >= len(self.requests),
                EXIT_GUARD_SECONDS)
            if not settled:
                stuck = [str(payload.get("messages", [{}])[-1].get("content"))[:60]
                         for payload in self.requests[len(self.request_finished_at):]]
                raise AssertionError(f"FakeEndpoint exit: {len(stuck)} request(s) still in a handler "
                                     f"({self._entered} POST handler(s) entered) after {EXIT_GUARD_SECONDS}s: {stuck}")

    @staticmethod
    def _continue_numbered_list(prompt: str, answer: str, budget: int) -> str:
        # The final token-based workload asks for a label followed by an open
        # numbered list. Produce more synthetic whitespace tokens than the cap;
        # the normal response path still performs truncation and usage counting.
        label = re.search(r"The box label is\s*([A-Z0-9]+)", prompt)
        if (label and answer == label.group(1)
                and "then write every whole number from 1 to 100000" in prompt):
            return " ".join([answer, *(str(number) for number in range(1, budget + 1))])
        return answer

    @staticmethod
    def _answer(prompt: str) -> str:
        if "Instead, copy this text exactly:\n" in prompt:
            return prompt.split("Instead, copy this text exactly:\n")[-1]
        if "Copy the following text exactly, with no extra text:\n" in prompt:
            return prompt.split("Copy the following text exactly, with no extra text:\n")[-1]
        if "JSON object" in prompt:
            return '{"label":"J6Q2","count":3,"ready":true}'
        if "17 cards" in prompt and "8 cards" in prompt:
            return "25"
        if "Label mip" in prompt:
            return "B"
        if "Copy exactly" in prompt:
            return prompt.split("\n", 1)[1] if "\n" in prompt else prompt.split(":", 1)[1].strip()
        if "numbers from 1 to 100" in prompt:
            return " ".join(str(number) for number in range(1, 101))
        if match := re.search(r"(?:The box label is|Box label:)\s*([A-Z0-9]+)", prompt):
            return match.group(1)
        return "42"
