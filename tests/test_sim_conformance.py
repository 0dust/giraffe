"""SimEndpoint (virtual time, in-memory httpcore backend) must match FakeEndpoint (real socket).

Each scenario runs through the product's real ``LLMClient`` on both endpoints and
compares one ``RequestRecord`` projection. Timing is compared in scenario units:
the virtual side must reproduce the scenario's gaps exactly, while the socket side
is only held to ordering, which no CPU load can change.
"""

import asyncio
import json
import re
import socket as sockets
import types

import httpcore
import httpx
import pytest

from giraffe import outbound
from giraffe.client import LLMClient
from giraffe.models import RequestSpec, RunConfig, Target
from tests.fake_endpoint import FakeEndpoint
from tests.sim_endpoint import CONNECT_SECONDS, JITTER_SEED_ENV, NETWORK, PIPE_CAPACITY, SimEndpoint
from tests.virtual_clock import run_virtual

REALTIME = pytest.mark.realtime(reason="sim/socket conformance")

PROMPT = "Copy exactly:\none two three four"
CHUNK, FIRST = .05, .2
FIELDS = ("status", "http_status", "termination_reason", "valid", "completion_tokens",
          "output_tokens", "input_tokens", "chunks", "answer_chunks", "finish_reason",
          "retry_after_seconds", "stream_terminated", "output")

SCENARIOS = {
    "streaming": ({}, {}),
    "non_streaming": ({}, {"stream": False}),
    "rate_limited_retry_after": ({"mode": "rate_limited"}, {}),
    "fault_contains": ({"mode": "http_error", "fault_contains": "Copy exactly"}, {}),
    "eof_mid_stream": ({"mode": "truncated"}, {}),
    "stall_then_client_timeout": ({"mode": "stall"}, {"request_timeout_seconds": 1}),
}


def spec():
    return RequestSpec(fixture_id="answer", scenario="serving", check_ids=["serving"],
                       messages=[{"role": "user", "content": PROMPT}], max_tokens=10)


async def execute(endpoint, count=1, **config):
    target = Target(name="t", url=endpoint.url, model="fake-model")
    run = RunConfig(targets=[target], **config)
    async with LLMClient(target, run, max_connections=count) as client:
        return await asyncio.gather(*(client.execute(spec()) for _ in range(count)))


def projection(record):
    return {field: getattr(record, field) for field in FIELDS}


def read_gaps(record):
    stamps = record.answer_read_timestamps_ms or []
    return [b - a for a, b in zip(stamps, stamps[1:])]


def endpoint_kwargs(kwargs):
    return {"first_token_delay": FIRST, "chunk_delay": CHUNK, **kwargs}


def sim(monkeypatch, kwargs, config, count=1, *, fixed_delays=True):
    # Conformance compares against the socket endpoint's fixed delays and checks exact
    # scenario gaps, so by default the sim side runs unjittered even in a jitter sweep
    # (schedule seeds still apply). tests/test_sim_jitter.py passes fixed_delays=False.
    if fixed_delays:
        monkeypatch.delenv(JITTER_SEED_ENV, raising=False)
    with SimEndpoint(**endpoint_kwargs(kwargs)) as endpoint:
        records = run_virtual(monkeypatch, execute(endpoint, count, **config))
    assert outbound.network_backend is None
    return records, endpoint


def socket(kwargs, config, count=1):
    with FakeEndpoint(**endpoint_kwargs(kwargs)) as endpoint:
        records = asyncio.run(execute(endpoint, count, **config))
    return records, endpoint


def port_of(endpoint):
    return int(endpoint.url.split(":")[2].split("/")[0])


def virtual(coroutine):
    """run_virtual outside a fixture (some tests need several loops)."""
    monkeypatch = pytest.MonkeyPatch()
    try:
        return run_virtual(monkeypatch, coroutine)
    finally:
        monkeypatch.undo()


# ---------------------------------------------------------------- product records

@REALTIME
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_socket_and_sim_records_match(monkeypatch, name):
    kwargs, config = SCENARIOS[name]
    (virtual_record,), sim_endpoint = sim(monkeypatch, kwargs, config)
    (real,), real_endpoint = socket(kwargs, config)

    assert_conformant(name, virtual_record, sim_endpoint, real, real_endpoint)


def assert_conformant(name, virtual_record, sim_endpoint, real, real_endpoint):
    assert projection(virtual_record) == projection(real)
    assert len(sim_endpoint.requests) == len(real_endpoint.requests) == 1
    assert sim_endpoint.requests == real_endpoint.requests  # identical request bodies, parsed
    assert sim_endpoint.peak_active == real_endpoint.peak_active == 1
    assert sim_endpoint.active == real_endpoint.active == 0
    sim_gaps, real_gaps = read_gaps(virtual_record), read_gaps(real)
    # Socket side, pace-invariant only: a loaded loop may merge SSE events into one
    # read (even all of them), so reads can only be fewer, never more, and stay in order.
    assert all(gap >= 0 for gap in real_gaps)
    if name == "streaming":
        assert 1 <= len(real.answer_read_timestamps_ms) <= len(virtual_record.answer_read_timestamps_ms)
        # Virtual side: the scenario's chunk gaps and first-token time, exactly.
        assert sim_gaps == pytest.approx([CHUNK * 1000] * len(sim_gaps))
        assert virtual_record.first_token_ms == pytest.approx((CONNECT_SECONDS + FIRST) * 1000, abs=1e-6)


@REALTIME
def test_stream_coalesced_into_one_socket_read_still_conforms(monkeypatch):
    """Reviewer repro: the client loop is blocked while the whole stream arrives, so the
    socket side reads every answer chunk at once; that is a valid, conformant stream."""
    (virtual_record,), sim_endpoint = sim(monkeypatch, {}, {})
    with FakeEndpoint(**endpoint_kwargs({})) as real_endpoint:
        async def blocked_client():
            async def block_after_request():
                while not real_endpoint.requests:
                    await asyncio.sleep(0)
                # Deliberately block the loop until the server has written the whole stream,
                # so the client finds every answer chunk already buffered (bounded hang guard).
                with real_endpoint._settled:
                    assert real_endpoint._settled.wait_for(
                        lambda: real_endpoint.request_finished_at, timeout=10), "server never finished the stream"
            blocker = asyncio.create_task(block_after_request())
            records = await execute(real_endpoint)
            await blocker
            return records
        (real,) = asyncio.run(blocked_client())
    assert len(real.answer_read_timestamps_ms) == 1  # the case under test: one read
    assert_conformant("streaming", virtual_record, sim_endpoint, real, real_endpoint)


def test_stall_is_released_by_the_client_deadline_not_the_stall(monkeypatch):
    """The 1 s deadline fires at exactly 1 virtual second; the 30 s stall never ends first."""
    (record,), endpoint = sim(monkeypatch, {"mode": "stall"}, {"request_timeout_seconds": 1})
    assert record.termination_reason == "request_deadline"
    assert record.elapsed_ms == pytest.approx(1000, abs=1e-6)
    # Still stalled when the client gave up; the loop's teardown cancelled the server task.
    assert len(endpoint.request_finished_at) == 1 and endpoint.request_finished_at[0] < 30
    assert endpoint.active == 0


@REALTIME
def test_service_slots_queue_the_same_way(monkeypatch):
    kwargs, config = {"service_slots": 1}, {"concurrency": 2}
    simulated, sim_endpoint = sim(monkeypatch, kwargs, config, count=2)
    real, real_endpoint = socket(kwargs, config, count=2)

    assert [projection(r) for r in simulated] == [projection(r) for r in real]
    for endpoint in (sim_endpoint, real_endpoint):
        assert endpoint.peak_active == 2 and endpoint.active == 0  # both admitted, one served

    def absolute(record, ms):
        assert record._timing_started_monotonic is not None
        return record._timing_started_monotonic + ms / 1000

    for records in (simulated, real):
        first, second = sorted(records, key=lambda r: absolute(r, r.first_token_ms))
        # Same clock origin: the second first token follows the first response's end.
        assert absolute(second, second.first_token_ms) > absolute(first, first.elapsed_ms)
    # Virtual side: the queue delay is exactly one full service time.
    first, second = sorted(simulated, key=lambda r: absolute(r, r.first_token_ms))
    assert absolute(second, second.first_token_ms) == pytest.approx(
        absolute(first, first.elapsed_ms) + FIRST, abs=1e-9)


# ---------------------------------------------------------------- raw bytes (C1)

MODES = [
    "healthy", "http_error", "wrong", "empty", "truncated", "overlap_variation", "variable_correct",
    "tool_rejection", "session_mix", "rate_limited", "stall",
    "tool_wrong", "tool_malformed", "tool_schema", "tool_multiple", "tool_content", "tool_content_missing",
    "tool_content_duplicate", "tool_missing", "tool_truncated",
    "logprob_rejected", "logprob_http_error", "logprob_variable", "logprob_absent", "logprob_malformed",
    "logprob_sentinel", "logprob_missing", "logprob_length", "logprob_eof", "logprob_wrong",
    "conversation_wrong_city", "conversation_malformed", "conversation_repeat_semantic",
    "conversation_missing_id", "conversation_duplicate_id", "conversation_initial_text",
    "conversation_reasoning", "conversation_unknown_field", "conversation_truncated", "conversation_eof",
    "conversation_conflicting_id", "conversation_wrong_answer", "conversation_wrong_marker",
    "conversation_repeat", "conversation_repeat_truncated",
    "tool_choice_text", "tool_choice_ignored", "tool_choice_parallel", "tool_choice_bad_arguments",
    "tool_choice_truncated", "tool_choice_eof",
]
TOOLS = [{"type": "function", "function": {"name": "get_weather"}}]


def bodies():
    out = []
    for stream in (False, True):
        base = {"model": "m", "max_tokens": 5, "stream": stream}
        out += [
            {**base, "messages": [{"role": "user", "content": "Copy exactly:\none two three four five six seven"}]},
            {**base, "messages": [{"role": "user", "content": "Copy exactly:\nA B"}], "stop": "B",
             "stream_options": {"include_usage": True, "continuous_usage_stats": True}},
            {**base, "messages": [{"role": "user", "content": "Suggest a name for a bakery"}]},
            {**base, "messages": [{"role": "user", "content": "Box label: Q7"}], "logprobs": True, "top_logprobs": 2},
            {**base, "messages": [{"role": "user", "content": "weather two cities"}], "tools": TOOLS},
            {**base, "messages": [{"role": "user", "content": "weather"}, {"role": "assistant", "content": None},
                                  {"role": "tool", "content": json.dumps({"temperature_c": 15})}], "tools": TOOLS},
            {**base, "messages": [{"role": "user", "content": "weather"}], "tools": TOOLS, "tool_choice": "required"},
            {**base, "messages": [{"role": "user", "content": "weather"}], "tools": TOOLS,
             "tool_choice": {"type": "function", "function": {"name": "get_time"}}},
        ]
    return out


def post(path, body, *headers):
    data = json.dumps(body).encode()
    lines = [f"POST {path} HTTP/1.1", "Host: x", f"Content-Length: {len(data)}", *headers, "Connection: close"]
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + data


def get(path, close=True, method="GET"):
    return (f"{method} {path} HTTP/1.1\r\nHost: x\r\n" + ("Connection: close\r\n" if close else "") + "\r\n").encode()


def normalise(data):
    data = re.sub(rb"(Date|Server): [^\r]*\r\n", b"", data)
    return re.sub(rb"Bakery_[0-9a-f]{32}", b"Bakery_X", data)


def socket_exchange(port, data):
    with sockets.create_connection(("127.0.0.1", port), timeout=10) as connection:  # hang guard
        connection.sendall(data)
        out = b""
        while chunk := connection.recv(65536):
            out += chunk
    return normalise(out)


async def sim_exchanges(port, requests):
    out = []
    for data in requests:
        stream = await NETWORK.connect_tcp("127.0.0.1", port)
        await stream.write(data)
        received = b""
        while chunk := await stream.read(65536):
            received += chunk
        await stream.aclose()
        out.append(normalise(received))
    return out


COUNTERS = ("requests", "preflight_markers", "active", "peak_active", "metrics_reads", "collector_reads",
            "disconnects")
ROUTES = [get(p) for p in ("/metrics", "/configuration", "/version", "/api/version", "/api/tags", "/api/ps",
                           "/v1/models", "/nope")] + [
    post("/api/show", {"name": "x"}), post("/v1/other", {"x": 1}),
    post("/v1/chat/completions", {"model": "m", "max_tokens": 3, "messages": [{"role": "user", "content": "hi"}]},
         "X-Giraffe-Preflight: connection"),
    get("/v1/models", method="HEAD"), get("/v1/models", method="PUT"), get("/metrics", method="DELETE"),
    # keep-alive: two metrics reads and a closing one, pipelined on one connection
    get("/metrics", close=False) + get("/metrics", close=False) + get("/v1/models"),
]


def compare_bytes(kwargs, requests, configure=lambda endpoint: None):
    params = {"first_token_delay": 0, "chunk_delay": 0, **kwargs}
    with FakeEndpoint(**params) as real, SimEndpoint(**params) as simulated:
        for endpoint in (real, simulated):
            endpoint.stall_seconds = 0
            configure(endpoint)
        expected = [socket_exchange(port_of(real), data) for data in requests]
        actual = virtual(sim_exchanges(simulated._port, requests))
    for data, a, b in zip(requests, expected, actual):
        assert b == a, (kwargs, data[:120])
    for name in COUNTERS:
        assert getattr(simulated, name) == getattr(real, name), (kwargs, name)
    return len(requests)


@REALTIME
@pytest.mark.parametrize("mode", MODES)
def test_raw_bytes_match_for_every_mode(mode):
    requests = [post("/v1/chat/completions", body) for body in bodies()]
    requests[0] = post("/v1/chat/completions", bodies()[0], "X-Giraffe-Preflight: connection")
    assert compare_bytes({"mode": mode}, requests) == 16


@REALTIME
@pytest.mark.parametrize("kwargs", [{"cached_tokens": 3}, {"omit_usage": True}, {"fault_contains": "two"},
                                    {"mode": "wrong", "fault_contains": "two"}])
def test_raw_bytes_match_for_usage_and_fault_options(kwargs):
    compare_bytes(kwargs, [post("/v1/chat/completions", body) for body in bodies()])


@REALTIME
def test_raw_bytes_match_for_routes_methods_and_keep_alive():
    compare_bytes({}, ROUTES)


@REALTIME
def test_raw_bytes_match_for_changing_collector_and_odd_metrics_status():
    def configure(endpoint):
        endpoint.collector_changes, endpoint.metrics_status = True, 599

    compare_bytes({}, [get("/configuration"), get("/configuration"), get("/metrics")], configure)


# ---------------------------------------------------------------- product clients (C2)

async def product_clients(endpoint):
    from giraffe import deployment, preflight, telemetry

    target = Target(name="t", url=endpoint.url, model="fake-model", deployment={"discovery": "ollama"})
    config = RunConfig(targets=[target])
    window, reason = await deployment.probe_context_window(target, config, detail=True)
    models = await preflight.discover_models(preflight.ModelDiscovery(url=endpoint.url))
    run = types.SimpleNamespace(config=config, start=0.0, deadline=float("inf"),
                                stop=asyncio.Event(), observations={"t": {}})
    scrape = await telemetry._scrape_runtime(run, target, "probe")
    for volatile in ("collected_at", "elapsed_seconds", "scrape_duration_seconds"):
        scrape.pop(volatile, None)
    window.pop("collected_at", None)
    origin = endpoint.url.removesuffix("/v1")
    return window, reason, models, json.dumps(scrape, sort_keys=True, default=str).replace(origin, "ORIGIN")


@REALTIME
def test_product_discovery_preflight_and_telemetry_clients_match():
    with FakeEndpoint() as real:
        expected = asyncio.run(product_clients(real))
    with SimEndpoint() as simulated:
        actual = virtual(product_clients(simulated))
    assert actual[0] == expected[0] == {"value": 2048, "source": "ollama /api/ps"}
    assert actual == expected
    assert simulated.metrics_reads == real.metrics_reads == 1


# ---------------------------------------------------------------- timeouts (A1, C3)

async def outcome(url, timeout, path="/metrics"):
    try:
        async with outbound.attach(httpx.AsyncClient(timeout=timeout)) as client:
            response = await client.get(url.removesuffix("/v1") + path)
            return response.status_code
    except httpx.HTTPError as error:
        return type(error).__name__


@REALTIME
def test_tiny_connect_timeout_fails_alike():
    with FakeEndpoint() as real:
        expected = asyncio.run(outcome(real.url, 1e-6))
    with SimEndpoint() as simulated:
        actual = virtual(outcome(simulated.url, 1e-6))
    assert actual == expected == "ConnectTimeout"


@REALTIME
def test_read_timeout_fails_alike():
    body = {"model": "m", "max_tokens": 3, "messages": [{"role": "user", "content": "hi"}]}

    async def stalled(url):
        try:
            async with outbound.attach(httpx.AsyncClient(timeout=httpx.Timeout(5, read=.3))) as client:
                return (await client.post(url + "/chat/completions", json=body)).status_code
        except httpx.HTTPError as error:
            return type(error).__name__

    with FakeEndpoint(mode="stall") as real:
        expected = asyncio.run(stalled(real.url))
    with SimEndpoint(mode="stall") as simulated:
        actual = virtual(stalled(simulated.url))
    assert actual == expected == "ReadTimeout"


async def checkpoints(stream):
    loop, seen = asyncio.get_running_loop(), []
    request = b"GET /metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"
    loop.call_soon(seen.append, "write")
    await stream.write(request)
    yielded = [bool(seen)]
    await asyncio.sleep(.3)  # the whole response is buffered client-side before the next read
    loop.call_soon(seen.append, "read")
    data = await stream.read(65536)  # data already available: must still checkpoint
    yielded.append(len(seen) == 2)
    while chunk := await stream.read(65536):  # read to EOF: the server closed
        data += chunk
    readable_at_eof = stream.get_extra_info("is_readable")
    loop.call_soon(seen.append, "close")
    await stream.aclose()
    yielded.append(len(seen) == 3)
    return yielded, readable_at_eof, data.split(b"\r\n", 1)[0]


@REALTIME
def test_stream_operations_checkpoint_and_report_eof_readable():
    async def real_stream(port):
        return await checkpoints(await httpcore.AnyIOBackend().connect_tcp("127.0.0.1", port))

    async def sim_stream(port):
        return await checkpoints(await NETWORK.connect_tcp("127.0.0.1", port))

    with FakeEndpoint() as real:
        expected = asyncio.run(real_stream(port_of(real)))
    with SimEndpoint() as simulated:
        actual = virtual(sim_stream(simulated._port))
    assert actual == expected == ([True, True, True], True, b"HTTP/1.1 200 OK")


# ---------------------------------------------------------------- exit and stop (A3, C4, C5)

BODY = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "Copy exactly:\none two"}]}


@REALTIME
@pytest.mark.parametrize("park", ["stall_forever", "response_delay_none", "conversation_timeout"])
def test_exit_while_parked_answers_alike(park):
    def make(cls):
        if park == "response_delay_none":
            return cls(response_delay=lambda payload: None)
        if park == "conversation_timeout":
            return cls(mode="conversation_timeout")
        endpoint = cls(mode="stall")
        endpoint.stall_seconds = None
        return endpoint

    body = BODY
    if park == "conversation_timeout":
        body = {**BODY, "tools": TOOLS, "messages": [{"role": "user", "content": "weather"},
                                                     {"role": "tool", "content": json.dumps({"t": 1})}]}

    async def run(endpoint, settle):
        endpoint.__enter__()
        async with outbound.attach(httpx.AsyncClient(timeout=5)) as client:
            task = asyncio.create_task(client.post(endpoint.url + "/chat/completions", json=body))
            await asyncio.sleep(settle)
            endpoint.__exit__(None, None, None)
            response = await task
        return response.status_code, response.text

    real, simulated = make(FakeEndpoint), make(SimEndpoint)
    expected = asyncio.run(run(real, .2))
    actual = virtual(run(simulated, 5))
    assert actual[0] == expected[0] == 200
    assert normalise(actual[1].encode()) == normalise(expected[1].encode())
    for endpoint in (real, simulated):
        assert endpoint.active == 0 and endpoint.disconnects == 0 and len(endpoint.request_finished_at) == 1


def test_stop_releases_a_parked_wait_before_teardown():
    async def scenario(endpoint):
        async with outbound.attach(httpx.AsyncClient(timeout=None)) as client:
            task = asyncio.create_task(client.post(endpoint.url + "/chat/completions", json=BODY))
            await asyncio.sleep(7)
            assert not task.done() and endpoint.active == 1
            endpoint._stop.set()
            response = await task
        return response.status_code, asyncio.get_running_loop().time()

    with SimEndpoint(mode="stall") as endpoint:
        endpoint.stall_seconds = None
        status, finished = virtual(scenario(endpoint))
    assert status == 200 and endpoint.active == 0
    assert 7 <= endpoint.request_finished_at[0] < 8
    assert endpoint.request_finished_at[0] == pytest.approx(finished, abs=.1)


# ---------------------------------------------------------------- disconnect and backpressure (A2)

def test_client_disconnect_is_observed_by_the_sim_server():
    async def close_mid_stream(endpoint):
        async with outbound.attach(httpx.AsyncClient()) as client:
            body = {"model": "fake-model", "max_tokens": 10, "stream": True,
                    "messages": [{"role": "user", "content": PROMPT}]}
            async with client.stream("POST", endpoint.url + "/chat/completions", json=body) as response:
                async for _ in response.aiter_bytes():
                    break  # close the stream after the first chunk
        await asyncio.sleep(1)

    with SimEndpoint(first_token_delay=FIRST, chunk_delay=CHUNK) as endpoint:
        virtual(close_mid_stream(endpoint))
    assert endpoint.disconnects == 1 and endpoint.active == 0
    assert len(endpoint.request_finished_at) == 1


LONG = {"model": "m", "max_tokens": 40000, "stream": True, "messages": [{"role": "user", "content":
        "The box label is Q7, then write every whole number from 1 to 100000"}]}


async def stop_reading(endpoint, idle, sleep):
    async with outbound.attach(httpx.AsyncClient(timeout=None)) as client:
        async with client.stream("POST", endpoint.url + "/chat/completions", json=LONG) as response:
            assert response.status_code == 200
            await sleep(idle)  # headers read, body never drained, connection still open
            held = (endpoint.active, len(endpoint.request_finished_at), endpoint.disconnects)
    await sleep(idle)
    return held


@REALTIME
def test_a_client_that_stops_reading_holds_its_slot_until_it_closes():
    assert len(json.dumps(LONG)) < PIPE_CAPACITY  # the response, not the request, fills the pipe

    async def real_sleep(seconds):
        await asyncio.sleep(seconds)

    with FakeEndpoint(first_token_delay=0, chunk_delay=0, service_slots=1) as real:
        expected = asyncio.run(stop_reading(real, .5, real_sleep))
    with SimEndpoint(first_token_delay=0, chunk_delay=0, service_slots=1) as simulated:
        actual = virtual(stop_reading(simulated, 60, asyncio.sleep))
    assert actual == expected == (1, 0, 0)  # still serving, blocked on a full buffer
    for endpoint in (real, simulated):
        assert endpoint.disconnects == 1 and endpoint.active == 0


# ---------------------------------------------------------------- routing and hook

def test_unregistered_addresses_are_refused_and_hook_is_restored():
    async def connect(port):
        async with outbound.attach(httpx.AsyncClient()) as client:
            for url in (f"http://127.0.0.1:{port + 1}/v1/models", f"http://127.0.0.2:{port}/v1/models"):
                with pytest.raises(httpx.ConnectError):
                    await client.get(url)
            assert (await client.get(f"http://127.0.0.1:{port}/v1/models")).status_code == 200

    with SimEndpoint() as endpoint:
        assert outbound.network_backend is NETWORK and endpoint._port < 1024
        virtual(connect(endpoint._port))
    assert outbound.network_backend is None and not NETWORK.endpoints


def test_exit_restores_the_hook_even_if_stop_raises(monkeypatch):
    before = outbound.network_backend
    endpoint = SimEndpoint().__enter__()
    monkeypatch.setattr(endpoint._stop, "set", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    try:
        with pytest.raises(RuntimeError, match="boom"):
            endpoint.__exit__(None, None, None)
        restored = (outbound.network_backend, dict(NETWORK.endpoints))
    finally:
        # Undo a broken exit here, so a regression fails this call, not the teardown guard.
        NETWORK.endpoints.clear()
        outbound.network_backend, NETWORK.previous_hook = before, None
    assert restored == (None, {})
