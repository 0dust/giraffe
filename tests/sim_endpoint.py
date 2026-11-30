"""In-memory twin of ``FakeEndpoint`` for virtual time (design amendment A1).

``SimEndpoint`` plays the same ``fake_endpoint._Scenario`` as the socket server,
but over an httpcore ``AsyncNetworkBackend`` instead of a socket:

- ``connect_tcp`` returns an in-memory ``AsyncNetworkStream`` and starts a server
  task on the running loop. The product's real ``httpx.AsyncHTTPTransport`` and
  httpcore pool, limits, timeouts and error mapping run unmodified on top of it.
- The server parses HTTP/1.1 requests with h11 and writes the scenario's response
  bytes as ``BaseHTTPRequestHandler`` does (no chunking; a stream ends at EOF).
- Scenario waits are loop timers, so under ``run_virtual`` they cost no real time.
  ``service_slots`` is an ``asyncio.Semaphore``.
- A client ``aclose`` makes the next server write raise ``BrokenPipeError``, which
  the shared completion wrapper counts in ``disconnects``.

Entering a SimEndpoint installs the shared backend as ``giraffe.outbound.network_backend``
(restored when the last one exits). Traffic to any other address is refused, so a
simulated test never touches the real network. See "SimEndpoint divergences" in
``docs/debug/deflake-design-2026-11-29.md`` for what cannot match the socket path.
"""

from __future__ import annotations

import asyncio
import html
import json
import os
import random
import threading
from contextlib import nullcontext
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler
from typing import Any

import h11
import httpcore

from giraffe import outbound
from tests.fake_endpoint import FakeEndpoint, _Scenario, begin_completion, end_completion, is_completion

HOST = "127.0.0.1"
# Privileged ports: a non-root FakeEndpoint (or any OS ephemeral port) can never be
# bound there, so a client that bypasses the hook gets a deterministic refusal.
PORTS = range(1, 1024)
JITTER_SEED_ENV = "GIRAFFE_SIM_JITTER_SEED"  # design section 5 "jitter run"; off when unset
PIPE_CAPACITY = 64 * 1024  # bytes buffered per direction before a writer waits
# A loopback connect is never free: anyio's connect (address resolution, socket
# setup, a checkpoint) takes a fraction of a millisecond. Charging it in virtual
# time makes tiny connect timeouts fail as on a socket (see the divergence table).
CONNECT_SECONDS = .0005


def _expire(timeout):
    """``asyncio.timeout`` for an httpcore timeout argument (``None`` means no limit)."""
    return asyncio.timeout(timeout)


class _Pipe:
    """One direction of an in-memory connection, with bounded buffering."""

    def __init__(self):
        self.data, self.eof, self.reader_gone = bytearray(), False, False
        self._readers, self._writers = [], []

    @staticmethod
    def _release(waiters):
        while waiters:
            future = waiters.pop()
            if not future.done():
                future.set_result(None)

    def _wake(self):
        self._release(self._readers)
        self._release(self._writers)

    async def _park(self, waiters):
        future = asyncio.get_running_loop().create_future()
        waiters.append(future)
        await future

    async def write(self, data: bytes) -> None:
        """Wait while the buffer is full, as a socket send blocks on a full window."""
        while not self.reader_gone and len(self.data) >= PIPE_CAPACITY:
            await self._park(self._writers)
        if self.reader_gone:
            raise BrokenPipeError("client closed the connection")
        self.data += data
        self._wake()

    def close(self) -> None:
        self.eof = True
        self._wake()

    def readable(self) -> bool:
        return bool(self.data) or self.eof

    async def read(self, max_bytes: int = 65536) -> bytes:
        while not self.data and not self.eof:
            await self._park(self._readers)
        chunk = bytes(self.data[:max_bytes])
        del self.data[:max_bytes]
        self._wake()  # space for a parked writer
        return chunk


class _ClientStream(httpcore.AsyncNetworkStream):
    def __init__(self, to_server: _Pipe, from_server: _Pipe):
        self._to_server, self._from_server = to_server, from_server

    # Every operation checkpoints (yields to the loop) as anyio socket streams do.
    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        try:
            async with asyncio.timeout(timeout):
                await asyncio.sleep(0)
                return await self._from_server.read(max_bytes)
        except TimeoutError:
            raise httpcore.ReadTimeout("timed out") from None

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        try:
            async with _expire(timeout):
                await asyncio.sleep(0)
                if buffer and not self._to_server.eof:
                    await self._to_server.write(buffer)
        except TimeoutError:
            raise httpcore.WriteTimeout("timed out") from None
        except BrokenPipeError as error:
            raise httpcore.WriteError(str(error)) from None

    async def aclose(self) -> None:
        self._to_server.close()
        self._from_server.reader_gone = True
        self._from_server._wake()  # a server parked on a full buffer sees the close
        await asyncio.sleep(0)

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        raise httpcore.ConnectError("SimEndpoint serves plain HTTP only")

    def get_extra_info(self, info: str) -> Any:
        if info == "is_readable":
            return self._from_server.readable()
        return None


class SimNetwork(httpcore.AsyncNetworkBackend):
    """Routes (host, port) to registered SimEndpoints; everything else is refused."""

    def __init__(self):
        self.endpoints: dict[tuple[str, int], SimEndpoint] = {}
        self.previous_hook = None

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            async with _expire(timeout):
                await asyncio.sleep(CONNECT_SECONDS)
        except TimeoutError:
            raise httpcore.ConnectTimeout("timed out") from None
        endpoint = self.endpoints.get((host, port))
        if endpoint is None:
            raise httpcore.ConnectError("[Errno 61] Connection refused")
        return endpoint._accept()

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise httpcore.ConnectError("[Errno 2] No such file or directory")

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


NETWORK = SimNetwork()
_ENDPOINTS: dict[str, int] = {}  # current test id -> SimEndpoints created so far


def _endpoint_index() -> int:
    test = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0]
    index = _ENDPOINTS.get(test, 0)
    _ENDPOINTS.clear()  # only the current test's count matters
    _ENDPOINTS[test] = index + 1
    return index


class _SimStop(threading.Event):
    """``FakeEndpoint._stop`` that also wakes scenario waits parked on event loops."""

    def __init__(self):
        super().__init__()
        self.waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = set()

    def set(self) -> None:
        super().set()
        for loop, future in list(self.waiters):
            if not loop.is_closed():
                loop.call_soon_threadsafe(lambda f=future: f.done() or f.set_result(None))


class SimEndpoint(FakeEndpoint):
    """Same constructor kwargs, counters and scenario as FakeEndpoint, on the loop clock."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._stop = _SimStop()
        slots = kwargs.get("service_slots")
        self._service_slots = asyncio.Semaphore(slots) if slots else None
        self._port: int | None = None
        self._tasks: set[asyncio.Task] = set()
        self.connections = 0
        seed = os.environ.get(JITTER_SEED_ENV, "")
        # One independent stream per endpoint: seeded from (seed, index of this endpoint
        # within the current test), so a test's endpoints never share a jitter sequence
        # and a test's draws do not depend on which tests ran before it.
        self._jitter = random.Random(f"{int(seed)}:{_endpoint_index()}") if seed != "" else None

    def _scaled(self, seconds: float | None) -> float | None:
        """Jitter run: every scenario delay scaled by a seeded factor in [0.5, 1.5]."""
        if self._jitter is None or seconds is None:
            return seconds
        return seconds * self._jitter.uniform(0.5, 1.5)

    @property
    def url(self) -> str:
        if self._port is None:
            raise RuntimeError("Use SimEndpoint as a context manager")
        return f"http://{HOST}:{self._port}/v1"

    def _now(self) -> float:
        return asyncio.get_running_loop().time()

    def __enter__(self) -> SimEndpoint:
        hook = outbound.network_backend
        if hook is not NETWORK:
            if hook is not None:
                raise RuntimeError(f"outbound.network_backend is already set to {hook!r}")
            NETWORK.previous_hook, outbound.network_backend = hook, NETWORK
        used = {port for _, port in NETWORK.endpoints}
        self._port = next(port for port in PORTS if port not in used)
        NETWORK.endpoints[(HOST, self._port)] = self
        return self

    def __exit__(self, *_: Any) -> None:
        # As on the socket server, stopping wakes parked scenario waits and lets the
        # woken requests answer; in-flight server tasks are not cancelled here. The
        # loop's own teardown (asyncio.Runner / asyncio.run) cancels and awaits any
        # task still running when the loop closes.
        try:
            self._stop.set()
        finally:
            NETWORK.endpoints.pop((HOST, self._port), None)
            self._port = None
            if not NETWORK.endpoints:
                outbound.network_backend = NETWORK.previous_hook
                NETWORK.previous_hook = None

    def _accept(self) -> _ClientStream:
        to_server, from_server = _Pipe(), _Pipe()
        self.connections += 1
        task = asyncio.get_running_loop().create_task(self._serve(to_server, from_server))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return _ClientStream(to_server, from_server)

    async def _wait(self, seconds: float | None) -> None:
        """``threading.Event.wait`` semantics on the loop clock: ends early on stop."""
        if self._stop.is_set() or (seconds is not None and seconds <= 0):
            return
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        timer = None if seconds is None else loop.call_later(
            seconds, lambda: future.done() or future.set_result(None))
        entry = (loop, future)
        self._stop.waiters.add(entry)
        try:
            await future
        finally:
            self._stop.waiters.discard(entry)
            if timer is not None:
                timer.cancel()

    async def _play(self, events, to_client: _Pipe) -> bool:
        """Run scenario events; returns whether the response asked to close."""
        close = False
        for event in events:
            if event[0] == "head":
                _, status, headers = event
                close = close or any(n.lower() == "connection" and v.lower() == "close" for n, v in headers)
                await to_client.write(_status_head(status, None, headers))
            elif event[0] == "data":
                await to_client.write(event[1])
            else:
                await self._wait(self._scaled(event[1]))
        return close

    async def _serve(self, from_client: _Pipe, to_client: _Pipe) -> None:
        scenario, pending = _Scenario(self), b""
        try:
            while True:
                connection = h11.Connection(h11.SERVER)
                if pending:  # receive_data(b"") would mean EOF
                    connection.receive_data(pending)
                request, body = None, bytearray()
                while True:
                    event = connection.next_event()
                    if event is h11.NEED_DATA:
                        connection.receive_data(await from_client.read())
                    elif isinstance(event, h11.Request):
                        request = event
                    elif isinstance(event, h11.Data):
                        body += event.data
                    elif isinstance(event, h11.EndOfMessage):
                        break
                    else:  # ConnectionClosed before a full request
                        return
                pending = connection.trailing_data[0]
                method, path = request.method.decode(), request.target.decode()
                headers = {n.decode().lower(): v.decode() for n, v in request.headers}
                client_close = headers.get("connection", "").lower() == "close"
                if method not in {"GET", "POST"}:
                    await to_client.write(_unsupported(method))
                    return
                if method == "GET":
                    close = await self._play(scenario.get(path), to_client)
                elif not is_completion(method, path):
                    close = await self._play(scenario.post_other(path), to_client)
                else:
                    close = True
                    payload = json.loads(bytes(body))
                    begin_completion(self, payload, headers.get("x-giraffe-preflight"))
                    disconnected = False
                    try:
                        async with self._service_slots or nullcontext():
                            await self._play(scenario._completion(payload), to_client)
                    except BrokenPipeError:
                        disconnected = True
                    finally:
                        end_completion(self, disconnected)
                if close or client_close:
                    return
        except (BrokenPipeError, h11.RemoteProtocolError):
            return
        finally:
            to_client.close()


def _status_head(status: int, phrase: str | None, headers) -> bytes:
    """Status line and headers as ``BaseHTTPRequestHandler.send_response`` writes them."""
    if phrase is None:
        phrase = BaseHTTPRequestHandler.responses.get(status, ("",))[0]
    lines = [f"HTTP/1.1 {status} {phrase}", "Server: SimEndpoint", f"Date: {formatdate(usegmt=True)}",
             *(f"{n}: {v}" for n, v in headers)]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1", "strict")


def _unsupported(method: str) -> bytes:
    """``BaseHTTPRequestHandler.send_error(501, ...)`` for a method without a ``do_`` handler."""
    message = f"Unsupported method ({method!r})"
    body = (BaseHTTPRequestHandler.error_message_format % {
        "code": 501, "message": html.escape(message, quote=False),
        "explain": BaseHTTPRequestHandler.responses[501][1]}).encode("UTF-8", "replace")
    head = _status_head(501, message, [("Connection", "close"), ("Content-Type", BaseHTTPRequestHandler.error_content_type),
                                       ("Content-Length", str(len(body)))])
    return head if method == "HEAD" else head + body
