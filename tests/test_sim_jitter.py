"""SimEndpoint jitter switch (design section 5 "jitter run")."""

import pytest

from tests import sim_endpoint
from tests.sim_endpoint import JITTER_SEED_ENV, SimEndpoint
from tests.test_sim_conformance import CHUNK, FIRST, read_gaps, sim


def streaming(monkeypatch, seed):
    if seed is None:
        monkeypatch.delenv(JITTER_SEED_ENV, raising=False)
    else:
        monkeypatch.setenv(JITTER_SEED_ENV, str(seed))
    monkeypatch.setattr(sim_endpoint, "_ENDPOINTS", {})  # each call is endpoint 0 of a fresh test
    (record,), _ = sim(monkeypatch, {}, {}, fixed_delays=False)
    return record.first_token_ms, read_gaps(record)


def test_default_is_unjittered_and_deterministic(monkeypatch):
    first, gaps = streaming(monkeypatch, None)
    assert (first, gaps) == streaming(monkeypatch, None)
    assert gaps and all(gap == pytest.approx(CHUNK * 1000) for gap in gaps)
    assert first >= FIRST * 1000


def test_seeded_jitter_scales_every_delay_within_half_to_one_and_a_half(monkeypatch):
    _, plain = streaming(monkeypatch, None)
    first, gaps = streaming(monkeypatch, 7)
    assert (first, gaps) == streaming(monkeypatch, 7)  # same seed, same delays
    assert gaps != plain and streaming(monkeypatch, 8)[1] != gaps
    assert len(gaps) == len(plain)
    assert all(CHUNK * 500 <= gap <= CHUNK * 1500 for gap in gaps), gaps


def test_endpoints_in_one_test_draw_independent_jitter_streams(monkeypatch):
    monkeypatch.setenv(JITTER_SEED_ENV, "7")
    monkeypatch.setattr(sim_endpoint, "_ENDPOINTS", {})
    first, second = SimEndpoint(), SimEndpoint()
    draws = [[e._scaled(1.0) for _ in range(5)] for e in (first, second)]
    assert draws[0] != draws[1]
    monkeypatch.setattr(sim_endpoint, "_ENDPOINTS", {})
    assert [SimEndpoint()._scaled(1.0) for _ in range(1)] == draws[0][:1]  # reproducible per (seed, index)
