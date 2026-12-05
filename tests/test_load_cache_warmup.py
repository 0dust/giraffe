"""Issue #188: saved-prompt load groups report early vs later cache warm-up."""

from types import SimpleNamespace

import pytest

from giraffe.load_test import _cache_warmup
from tests.test_load_test_phase_a import config
from tests.test_load_test_review2 import perform, saved


def rec(dispatch, first, *, cached=None, inp=100):
    return SimpleNamespace(
        dispatch_ms=dispatch, first_output_ms=first, arrival_first_output_ms=first + 1000,
        cached_prompt_tokens=cached, input_tokens=inp,
    )


def test_halves_follow_dispatch_time_not_record_order():
    rows = [rec(40, 100, cached=90), rec(10, 400, cached=0),
            rec(30, 120, cached=80), rec(20, 300, cached=10)]
    out = _cache_warmup(rows, False)
    assert out["early"]["requests"] == out["later"]["requests"] == 2
    assert out["early"]["first_answer_p50_ms"] == 350
    assert out["later"]["first_answer_p50_ms"] == 110
    assert out["early"]["cached_input_share"] == pytest.approx(0.05)
    assert out["later"]["cached_input_share"] == pytest.approx(0.85)
    assert out["cached_input_share"] == pytest.approx(180 / 400)
    assert out["cache_reported"] == out["valid"] == 4
    assert _cache_warmup(rows, True)["early"]["first_answer_p50_ms"] == 1350


def test_odd_count_gives_early_the_extra_and_unknown_dispatch_sorts_last():
    rows = [rec(None, 900), rec(5, 100), rec(1, 200)]
    out = _cache_warmup(rows, False)
    assert out["early"]["requests"] == 2 and out["later"]["requests"] == 1
    assert out["early"]["first_answer_p95_ms"] == pytest.approx(195)
    assert out["later"]["first_answer_p50_ms"] == 900


def test_unreported_or_impossible_cache_usage_is_none_not_zero():
    out = _cache_warmup([rec(1, 100), rec(2, 100, cached=150), rec(3, 100, cached=5, inp=None)], False)
    assert out["cached_input_share"] is None and out["cache_reported"] == 0
    assert out["early"]["cached_input_share"] is None
    assert out["later"]["cached_input_share"] is None


def test_empty_group_reports_none():
    out = _cache_warmup([], False)
    assert out["early"]["requests"] == 0 and out["early"]["first_answer_p50_ms"] is None


def test_saved_prompt_groups_report_warmup_and_builtin_groups_do_not():
    observed, *_ = perform(saved())
    warmup = observed["points"][0]["groups"][0]["cache_warmup"]
    assert warmup["early"]["requests"] + warmup["later"]["requests"] == warmup["valid"] > 0
    assert set(warmup) == {"early", "later", "cached_input_share", "cache_reported", "valid", "method"}
    observed, *_ = perform(config())
    assert all("cache_warmup" not in g for p in observed["points"] for g in p["groups"])
