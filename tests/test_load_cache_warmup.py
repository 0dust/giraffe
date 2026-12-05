"""Issue #188: saved-prompt load groups report cache warm-up."""

from types import SimpleNamespace

import pytest

from giraffe.load_test import _cache_warmup
from tests.test_load_test_phase_a import config
from tests.test_load_test_review2 import perform, saved


def rec(case, dispatch, first, *, ok=True, cached=None, inp=100):
    return SimpleNamespace(
        workload={"case_id": case}, fixture_id=case, dispatch_ms=dispatch,
        first_output_ms=first, arrival_first_output_ms=first + 1000,
        cached_prompt_tokens=cached, input_tokens=inp, not_dispatched=False, ok=ok,
    )


def split(rows, arrival=False):
    return _cache_warmup(rows, [r for r in rows if r.ok], arrival)


def test_first_send_is_earliest_dispatch_per_prompt_not_record_order():
    a_late, a_early = rec("a", 50, 100, cached=90), rec("a", 10, 400, cached=0)
    b_early, b_late = rec("b", 20, 300, cached=0), rec("b", 60, 120, cached=80)
    out = split([a_late, b_late, a_early, b_early])
    assert out["first_send"]["requests"] == out["repeat_send"]["requests"] == 2
    assert out["first_send"]["first_answer_p50_ms"] == 350
    assert out["repeat_send"]["first_answer_p50_ms"] == 110
    assert out["first_send"]["cached_input_share"] == 0
    assert out["repeat_send"]["cached_input_share"] == pytest.approx(0.85)
    assert out["cached_input_share"] == pytest.approx(170 / 400)
    assert out["cache_reported"] == out["valid"] == 4
    assert split([a_late, a_early], arrival=True)["first_send"]["first_answer_p50_ms"] == 1400


def test_failed_first_send_leaves_later_valid_sends_as_repeat():
    out = split([rec("a", 1, 500, ok=False), rec("a", 2, 100, cached=90)])
    assert out["first_send"]["requests"] == 0
    assert out["first_send"]["first_answer_p50_ms"] is None
    assert out["first_send"]["cached_input_share"] is None
    assert out["repeat_send"]["requests"] == 1
    assert out["repeat_send"]["cached_input_share"] == pytest.approx(0.9)


def test_undispatched_rows_do_not_claim_first_send():
    skipped = rec("a", None, 0, ok=False)
    skipped.not_dispatched = True
    out = split([skipped, rec("a", 5, 100)])
    assert out["first_send"]["requests"] == 1 and out["repeat_send"]["requests"] == 0


def test_unreported_or_impossible_cache_usage_is_none_not_zero():
    out = split([rec("a", 1, 100), rec("a", 2, 100, cached=150), rec("b", 3, 100, cached=5, inp=None)])
    assert out["cached_input_share"] is None and out["cache_reported"] == 0
    assert out["repeat_send"]["cached_input_share"] is None


def test_saved_prompt_groups_report_warmup_and_builtin_groups_do_not():
    observed, *_ = perform(saved())
    warmup = observed["points"][0]["groups"][0]["cache_warmup"]
    assert warmup["first_send"]["requests"] == 1
    assert warmup["first_send"]["requests"] + warmup["repeat_send"]["requests"] == warmup["valid"]
    observed, *_ = perform(config())
    assert all("cache_warmup" not in g for p in observed["points"] for g in p["groups"])
