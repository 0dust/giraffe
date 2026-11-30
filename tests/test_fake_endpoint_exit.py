"""FakeEndpoint.__exit__ waits for requests from do_POST entry and never masks the body's error."""

import json
import socket
import threading

import pytest

from tests import fake_endpoint
from tests.fake_endpoint import FakeEndpoint


@pytest.mark.realtime(reason="real socket: a POST whose body arrives after exit starts")
def test_exit_waits_for_a_post_whose_body_is_still_arriving():
    body = json.dumps({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}).encode()
    endpoint = FakeEndpoint()
    endpoint.__enter__()
    port = int(endpoint.url.rsplit(":", 1)[1].split("/")[0])
    conn = socket.create_connection(("127.0.0.1", port))
    try:
        conn.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n" % len(body) + body[:5])
        entered = threading.Event()
        with endpoint._settled:
            assert endpoint._settled.wait_for(lambda: endpoint._entered == 1, 5)
        sender = threading.Timer(.2, lambda: (entered.set(), conn.sendall(body[5:])))
        sender.start()
        endpoint.__exit__(None, None, None)
        sender.join()
        assert entered.is_set() and len(endpoint.requests) == len(endpoint.request_finished_at) == 1
    finally:
        conn.close()


@pytest.mark.realtime(reason="FakeEndpoint is a real socket server")
def test_hang_guard_does_not_replace_the_with_body_exception(monkeypatch):
    monkeypatch.setattr(fake_endpoint, "EXIT_GUARD_SECONDS", .01)
    with pytest.raises(ValueError, match="body failed") as raised:
        with FakeEndpoint() as endpoint:
            endpoint._entered = 1  # a handler that never returns
            raise ValueError("body failed")
    assert any("still in a handler" in note for note in raised.value.__notes__)
    endpoint._entered = 0
    with pytest.raises(AssertionError, match="still in a handler"):
        endpoint._entered = 1
        endpoint._await_handlers()
