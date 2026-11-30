"""Test hook for outbound HTTP to the endpoint under test.

``network_backend`` is ``None`` in product use, and every client is built exactly
as the caller wrote it. Tests may set it to an httpcore ``AsyncNetworkBackend``
(for example ``tests/sim_endpoint.py``); the client is still built with the same
kwargs (proxy, trust_env, verify, limits, timeouts), and only the socket layer
under each of its connection pools is replaced.
"""

network_backend = None


def attach(client):
    """Return ``client``; with a hook set, its pools open streams through the hook."""
    backend = network_backend
    if backend is not None:
        for transport in (client._transport, *client._mounts.values()):
            pool = getattr(transport, "_pool", None)
            if pool is not None:
                pool._network_backend = backend
    return client
