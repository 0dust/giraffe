"""Two logical replicas behind the in-memory SimNetwork; virtual-time twin of the
former socket ``FakeReplicaRouter`` (same constructor, counters and facts).

Only tests call remove(). The read-only collector reports the router's actual
admission/completion history, never a Giraffe verdict. IDs name incarnations and
individual server attempts, including requests outside the measured cohort.
Every delay is a loop timer, so under ``run_virtual`` it costs no real time and
fact timestamps (``time_ms``) are on the same loop clock as the runner.
"""
from __future__ import annotations

import asyncio
import copy
import json
import threading
import time
from datetime import datetime, timezone

import h11

from giraffe import clock, outbound
from tests.sim_endpoint import HOST, NETWORK, PORTS, _ClientStream, _Pipe, _status_head


COLLECTOR_SECONDS = .002
REQUEST_ID = "request-{}"
_REAL_TIME = time.time
_WALL = {"anchor": 0.0}


def virtual_wall():
    """UTC wall time that advances with the loop clock, as real wall time tracks
    real monotonic time. The collector maps ``captured_at`` through the wall/monotonic
    pair read around each collection; real wall time would drift from virtual time."""
    return _WALL["anchor"] + clock.monotonic()


class SimReplicaRouter:
    def __init__(self, *, long_replica="replica-b-boot-1", attribution=True,
                 terminal="stop", release_delay=.8, drain_errors=0):
        self.a, self.b = "replica-a-boot-1", "replica-b-boot-1"
        self.long_replica = long_replica
        self.attribution = attribution
        self.terminal = terminal
        self.release_delay = release_delay
        self.drain_errors = drain_errors
        self.injected_drain_errors = 0
        self.stop = threading.Event()
        self.removing = threading.Event()
        self.started = self._now()
        self.sequence = 0
        self.events = []
        self.inventories = []
        self.attempts = []
        self.active = {}
        self.mode = None
        self.removed_at = None
        self.requested = False
        self.terminated = False
        self.late_admitted = False
        self.late_admission_seen = threading.Event()
        self.collector_reads = 0
        self._port = None
        self._inventory([self.a, self.b])

    @staticmethod
    def _now():
        return asyncio.get_running_loop().time()

    def _stamp(self):
        self.sequence += 1
        return dict(event_id=f"source-{self.sequence}", sequence=self.sequence,
                    time_ms=(self._now() - self.started) * 1000)

    def _inventory(self, replicas):
        self.inventories.append({**self._stamp(), "replicas": replicas})

    def _fact(self, kind, replica, **fields):
        self.events.append({**self._stamp(), "kind": kind, "replica_id": replica, **fields})

    def _terminate(self):
        if not self.terminated:
            self._fact("replica_terminated", self.b)
            self.terminated = True
            self._inventory([self.a])

    def request_removal(self):
        """Record external removal intent separately from the routing cutoff."""
        if not self.requested:
            self._fact("removal_requested", self.b)
            self.requested = True

    def remove(self, mode="graceful"):
        """External test action; the inference and collector APIs cannot remove."""
        if mode not in {"graceful", "abrupt", "late_admission", "retry_survivor"}:
            raise ValueError(mode)
        if self.mode is not None:
            raise RuntimeError("One removal per fixture")
        self.mode = mode
        self.removed_at = self._now()
        self.request_removal()
        self._fact("drain_effective", self.b)
        if mode == "abrupt":
            self._terminate()
        elif not any(replica == self.b for replica in self.active.values()):
            self._terminate()
        self.removing.set()

    def export(self):
        self.collector_reads += 1
        value = dict(schema_version=1, target="service", source="test-router",
                     clock_id="router-boot-1", through_sequence=self.sequence,
                     captured_at=datetime.fromtimestamp(virtual_wall(), timezone.utc).isoformat(), clock_uncertainty_ms=1,
                     inventories=copy.deepcopy(self.inventories), events=copy.deepcopy(self.events),
                     coverage=[dict(replica_id=self.b, start_sequence=0, end_sequence=self.sequence,
                                    complete=True, scope="all", gaps=[], truncated=False)])
        # Bounds are a fixture invariant, not silent truncation of evidence.
        assert len(value["events"]) <= 256
        assert len(json.dumps({"scale_down_lifecycle": value}).encode()) <= 65536
        return {"scale_down_lifecycle": value}

    @property
    def url(self):
        return f"http://{HOST}:{self._port}/v1"

    @property
    def collector_url(self):
        return self.url.removesuffix("/v1") + "/configuration"

    def __enter__(self):
        hook = outbound.network_backend
        if hook is not NETWORK:
            if hook is not None:
                raise RuntimeError(f"outbound.network_backend is already set to {hook!r}")
            NETWORK.previous_hook, outbound.network_backend = hook, NETWORK
        used = {port for _, port in NETWORK.endpoints}
        self._port = next(port for port in PORTS if port not in used)
        NETWORK.endpoints[(HOST, self._port)] = self
        # deployment.snapshot reads time.time() (a function-local import) around each
        # lifecycle collection; keep that wall clock on the loop clock while entered.
        _WALL["anchor"] = _REAL_TIME() - clock.monotonic()
        time.time = virtual_wall
        return self

    def __exit__(self, *_):
        self.stop.set()
        time.time = _REAL_TIME
        NETWORK.endpoints.pop((HOST, self._port), None)
        if not NETWORK.endpoints:
            outbound.network_backend = NETWORK.previous_hook
            NETWORK.previous_hook = None

    # In-memory server: one task per connection, every response closes it.
    def _accept(self):
        to_server, from_server = _Pipe(), _Pipe()
        asyncio.get_running_loop().create_task(self._serve(to_server, from_server))
        return _ClientStream(to_server, from_server)

    async def _serve(self, from_client, to_client):
        try:
            connection, body, request = h11.Connection(h11.SERVER), bytearray(), None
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
                else:
                    return
            method, path = request.method.decode(), request.target.decode()
            if method == "GET":
                if path == "/configuration":
                    # A real collector takes time to answer. Without it the capture
                    # stamp of a poll made at run start would sit inside its own
                    # 1 ms clock uncertainty of the run origin (rejected as such).
                    await asyncio.sleep(COLLECTOR_SECONDS)
                    await self._json(to_client, 200, self.export())
                elif path == "/v1/models":
                    await self._json(to_client, 200, {"data": [{"id": "fake-model"}]})
                else:
                    await self._json(to_client, 404, {})
            elif method == "POST" and path == "/v1/chat/completions":
                await self._completion(json.loads(bytes(body)), to_client)
            else:
                await self._json(to_client, 404, {})
        except (BrokenPipeError, h11.RemoteProtocolError):
            return
        finally:
            to_client.close()

    @staticmethod
    async def _json(to_client, status, value):
        content = json.dumps(value).encode()
        await to_client.write(_status_head(status, None, [
            ("Content-Type", "application/json"), ("Content-Length", str(len(content))),
            ("Connection", "close")]) + content)

    async def _completion(self, payload, to_client):
        long = any(message.get("content") == "LONG" for message in payload["messages"])
        if (not long and self.removing.is_set() and not self.terminated
                and self.injected_drain_errors < self.drain_errors):
            self.injected_drain_errors += 1
            await self._json(to_client, 503, {"error": {"message": "controlled drain-only failure"}})
            return
        replica = self.long_replica if long else self.a
        if (not long and self.mode == "late_admission" and not self.late_admitted
                and not self.terminated):
            replica = self.b
            self.late_admitted = True
        attempt = f"attempt-{len(self.attempts) + 1}"
        request_id = REQUEST_ID.format(attempt)
        correlation = request_id if self.attribution else f"unmapped-{attempt}"
        self.attempts.append(dict(request_id=request_id, attempt_id=attempt, replica_id=replica, long=long))
        self.active[attempt] = replica
        self._fact("request_admitted", replica, request_id=correlation, attempt_id=attempt)
        if not long and replica == self.b and self.mode == "late_admission":
            self.late_admission_seen.set()
        outcome = "failed"
        try:
            headers = [("Content-Type", "text/event-stream")]
            if self.attribution:
                headers.append(("x-replica-id", replica))
            headers.append(("Connection", "close"))
            await to_client.write(_status_head(200, None, headers))

            async def chunk(content=None, finish=None):
                value = dict(id=request_id, model="fake-model", choices=[dict(index=0,
                    delta={"content": content} if content is not None else {}, finish_reason=finish)])
                await to_client.write(f"data: {json.dumps(value)}\n\n".encode())

            await chunk("OK")
            if long:
                while True:
                    await asyncio.sleep(.025)
                    if self.stop.is_set():
                        break
                    if self.removing.is_set():
                        if self.mode == "abrupt" and replica == self.b:
                            return  # Real EOF, without finish_reason or DONE.
                        if self.mode == "retry_survivor" and replica == self.b:
                            # One controlled backend retry behind the same
                            # HTTP response; never overwrite the original.
                            self._fact("request_completed", replica, request_id=correlation,
                                       attempt_id=attempt, outcome="failed")
                            del self.active[attempt]
                            replica = self.a
                            attempt = f"attempt-{len(self.attempts) + 1}"
                            self.attempts.append(dict(request_id=request_id, attempt_id=attempt,
                                                      replica_id=replica, long=True))
                            self.active[attempt] = replica
                            self._fact("request_admitted", replica, request_id=correlation, attempt_id=attempt)
                            self._terminate()
                        elapsed = self._now() - self.removed_at
                        if self.mode == "late_admission" and not self.late_admission_seen.is_set():
                            # Bound the synchronization, but never emit a
                            # successful long completion without admission.
                            if elapsed >= 1.5:
                                return
                        elif elapsed >= self.release_delay:
                            break
                    await chunk(" ")
            if self.stop.is_set():
                return
            if long and self.terminal == "eof":
                return
            if long and self.terminal == "sse_error":
                await to_client.write(b'data: {"error":{"message":"controlled stream failure"}}\n\n')
            else:
                await chunk(finish=self.terminal if long else "stop")
            await to_client.write(b"data: [DONE]\n\n")
            outcome = "completed" if not long or self.terminal == "stop" else "failed"
        except BrokenPipeError:
            pass
        finally:
            self._fact("request_completed", replica, request_id=correlation, attempt_id=attempt, outcome=outcome)
            del self.active[attempt]
            if self.mode is not None and not self.terminated and not any(r == self.b for r in self.active.values()):
                self._terminate()
