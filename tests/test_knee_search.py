import pytest

from giraffe.knee_search import choose, next_measurement


def discover(throughput, cap=64):
    rates = {}
    while True:
        level, knee, reason = choose(rates, cap)
        if level is None:
            assert reason
            if knee is not None:
                assert knee in rates
                assert rates[knee - 1] < 0.95 * max(rates.values()) <= rates[knee]
                assert sum(c > knee for c in rates) >= 2
                assert max(rates) >= 1.5 * knee
            return list(rates), knee, reason
        assert level not in rates and 1 <= level <= cap
        assert knee is None and not reason
        rates[level] = throughput(level)


def test_search_responds_to_scaling_and_refines_until_adjacent():
    early, knee, _ = discover(lambda c: min(c, 4))
    assert early == [1, 2, 4, 8, 16, 3]
    assert knee == 4
    late, knee, _ = discover(lambda c: min(c, 223), cap=512)
    assert late[:6] == [1, 2, 4, 8, 16, 32]
    assert knee == 212  # First measured level at 95% of 223.


def test_use_remaining_gap_at_cap_when_the_curve_bends():
    levels, knee, _ = discover(lambda c: min(c, 5), cap=8)
    assert levels == [1, 2, 4, 8, 5, 6]
    assert knee == 5
    assert discover(lambda c: min(c, 6), cap=8)[1] is None  # Too little span.


def test_recheck_witnesses_if_refinement_moves_the_peak():
    rates = {1: 1, 2: 2, 4: 4, 8: 4.1, 16: 4.1}
    assert choose(rates, 64) == (3, None, "")
    rates[3] = 4.2
    assert choose(rates, 64)[1] == 3
    # A higher peak shifts the boundary right of 4. Only 16 confirms 8.
    rates = {1: 1, 2: 2, 4: 4, 8: 4.35, 16: 4.36}
    assert choose(rates, 64) == (32, None, "")


@pytest.mark.parametrize("cap", [1, 2, 3, 9, 33, 64, 512])
def test_linear_growth_is_never_a_knee_even_with_tiny_last_step(cap):
    levels, knee, reason = discover(lambda c: 100 * c, cap)
    assert levels[-1] == cap and knee is None
    assert "cap" in reason


@pytest.mark.parametrize("rates, cause", [
    ({1: 4, 2: 4, 4: 4}, "gain"),
    ({1: 1, 2: 1.1, 4: 1.12, 8: 1.12}, "gain"),
    ({1: 1, 2: 2, 4: 1.7, 8: 2}, "fell"),
    ({1: 1, 2: 1.92, 4: 1.89, 8: 2}, "crossed"),
    ({1: 0}, "Insufficient"),
    ({1: float("nan")}, "Insufficient"),
])
def test_flat_weak_unstable_or_invalid_evidence_is_inconclusive(rates, cause):
    level, knee, reason = choose(rates, 64)
    assert level is knee is None
    assert cause in reason


def test_recheck_peak_when_both_orders_share_the_same_drain_bias():
    # A 32-slot queue with one-second service completes 912 requests in
    # 29 waves. That peak incorrectly puts 30 inside the 95% band.
    rates = {1: 1, 2: 2, 29: 28, 30: 30, 32: 400 / 13, 48: 656 / 21, 64: 912 / 29}
    assert choose(rates, 64)[1] == 30
    latest = {}
    for level, rate in rates.items():
        window = {"throughput_rps": rate, "average_concurrency": level if level != 64 else 61.8,
                  "relative_error": 0, "sent": 912}
        latest[level] = {"concurrency": level, "windows": [window, window], **window}
    level, estimate, reason = next_measurement(latest, list(latest.values()), 64)
    assert level == 64 and estimate is None and "drain" in reason


def test_gradual_drift_cannot_hide_behind_adjacent_agreement():
    def point(rate):
        window = {"throughput_rps": rate, "average_concurrency": 1, "relative_error": .04, "sent": 20}
        return {"concurrency": 1, "windows": [window, window], **window}

    points = [point(100), point(109), point(118)]
    assert next_measurement({1: points[-1]}, points[1:], 64)[0] == 2
    level, estimate, reason = next_measurement({1: points[-1]}, points, 64)
    assert level is estimate is None and "differ by over 10%" in reason


@pytest.mark.parametrize("delta", [-1e-12, 0, 1e-12])
@pytest.mark.parametrize("peaks", [(32, 64), (64, 32)])
def test_competing_peak_drain_does_not_depend_on_measured_winner(peaks, delta):
    latest = {}
    for level in (1, 2, 4, 8, 16, *peaks, 12, 14, 15):
        slots = min(level, 16)
        rate = slots / (.8 + .02 * slots) + (delta if level == 64 else 0)
        if level == 16:
            rate = 174 / (10 * 1.12 + 1.08)
        occupancy = {16: rate * 1.12, 32: 32 - 16 / 120, 64: 64 - 96 / 240}
        window = {"throughput_rps": rate, "average_concurrency": occupancy.get(level, level),
                  "relative_error": .001, "sent": {16: 174, 32: 1920, 64: 3840, 15: 900}.get(level, 512)}
        latest[level] = {"concurrency": level, "windows": [window, window], **window}
    level, estimate, reason = next_measurement(latest, list(latest.values()), 64)
    assert level == 64 and estimate is None and "drain" in reason


@pytest.mark.parametrize("reverse", [True, False])
def test_one_noisy_window_cannot_dilute_precise_evidence_across_attempts(reverse):
    def point(rate, other, error):
        window = {"average_concurrency": 1, "relative_error": .01, "sent": 12}
        windows = [dict(window, throughput_rps=rate), dict(window, throughput_rps=other, relative_error=error)]
        return {"concurrency": 1, "windows": windows, "average_concurrency": 1,
                "throughput_rps": 2 / (1 / rate + 1 / other)}

    points = [point(100, 100, .01), point(112, 104, .04)]
    if reverse:
        points.reverse()
    level, estimate, reason = next_measurement({1: points[-1]}, points, 64)
    assert level is estimate is None and "differ by over 10%" in reason
