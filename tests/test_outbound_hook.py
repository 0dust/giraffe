"""``giraffe.outbound.network_backend`` is inert by default (design A9)."""

import httpx
import httpcore
import pytest

from giraffe import outbound


def pools(client):
    return [t._pool for t in (client._transport, *client._mounts.values()) if t is not None]


@pytest.mark.parametrize("kwargs", [
    {},
    {"proxy": "http://proxy.invalid:3128", "trust_env": True, "verify": False},
    {"limits": httpx.Limits(max_connections=1, max_keepalive_connections=1), "http2": False},
])
async def test_default_hook_leaves_client_exactly_as_built(monkeypatch, kwargs):
    monkeypatch.setenv("HTTPS_PROXY", "http://env-proxy.invalid:3128")
    assert outbound.network_backend is None
    plain, attached = httpx.AsyncClient(**kwargs), outbound.attach(httpx.AsyncClient(**kwargs))
    assert type(attached._transport) is type(plain._transport)
    assert {k.pattern: type(v) for k, v in attached._mounts.items()} == {k.pattern: type(v) for k, v in plain._mounts.items()}
    for before, after in zip(pools(plain), pools(attached), strict=True):
        assert type(after) is type(before)
        assert type(after._network_backend) is type(before._network_backend)
        assert after._max_connections == before._max_connections
        assert after._ssl_context.verify_mode == before._ssl_context.verify_mode
    await plain.aclose()
    await attached.aclose()


async def test_set_hook_only_replaces_the_socket_layer(monkeypatch):
    backend = httpcore.AsyncNetworkBackend()
    kwargs = {"proxy": "http://proxy.invalid:3128", "limits": httpx.Limits(max_connections=3)}
    with monkeypatch.context() as patch:  # undone before the autouse hook-leak guard checks
        patch.setattr(outbound, "network_backend", backend)
        plain, attached = httpx.AsyncClient(**kwargs), outbound.attach(httpx.AsyncClient(**kwargs))
    for before, after in zip(pools(plain), pools(attached), strict=True):
        assert after._network_backend is backend and before._network_backend is not backend
        assert type(after) is type(before) and after._max_connections == before._max_connections
    await plain.aclose()
    await attached.aclose()
