"""Choose a new concurrency, lengthen a measurement or conclude the search."""

from math import isfinite


# A window near the boundary should resolve half the 5% plateau band.
_MAX_ERROR = .025


def _error(window):
    # One observation of a fixture cannot distinguish noise from a shift.
    return window["relative_error"] if window["relative_error"] is not None else 1.0


def _full(window, level):
    # At the observed mean lifetime, filling idle slots scales throughput by
    # requested / mean concurrency. Use only to challenge a measured result.
    return window["throughput_rps"] * level / window["average_concurrency"]


def _changed(points):
    """Keep each precise window as evidence even if another order is noisy."""
    level = points[-1]["concurrency"]
    observations = []
    for point in points:
        if point["concurrency"] == level:
            observations.append(point)
            observations.extend(w for w in point["windows"] if _error(w) <= _MAX_ERROR)
    return max(w["throughput_rps"] for w in observations) > 1.1 * min(_full(w, level) for w in observations)


def _reversal(rates):
    """Identify the pair responsible for a drop or a second crossing."""
    top = max(rates, key=rates.get)
    high = min(rates)
    for c in sorted(rates):
        if rates[c] < .95 * rates[high]:
            return [c, high], "Throughput fell by more than 5% as concurrency increased."
        if rates[c] < .95 * rates[top] <= rates[high]:
            return [c, top], "Throughput crossed the plateau boundary more than once."
        if rates[c] > rates[high]:
            high = c
    return [], ""


def window_limit(level):
    """Growth ceiling before rounding up to complete fixture cycles."""
    return max(512, 60 * level)


def _revisit(latest, levels, cause):
    # Spend the next measurement where idle slots and variation have the
    # most influence. The caller enforces strictly increasing window sizes.
    def uncertainty(c):
        return max(1 - w["average_concurrency"] / c + _error(w) for w in latest[c]["windows"])

    available = [c for c in levels if latest[c]["windows"][0]["sent"] < window_limit(c)]
    return max(available or levels, key=uncertainty), None, cause


def confirmation_level(points, estimate):
    """A change in service speed between levels can look like scaling."""
    if {p["concurrency"] for p in points[-2:]} == {estimate - 1, estimate}:
        return None
    return estimate - 1 if points[-1]["concurrency"] == estimate else estimate


def next_measurement(latest, points, cap):
    """A previously tested level requests a larger pair, never a same-size retry."""
    current = points[-1]
    level = current["concurrency"]
    windows = current["windows"]
    slow, fast = sorted(windows, key=lambda w: w["throughput_rps"])
    if _changed(points):
        return None, None, f"Throughput measurements at concurrency {level} differ by over 10% after allowing for idle slots."
    if any(w["average_concurrency"] < .8 * level for w in windows):
        return level, None, "The client did not sustain the requested concurrency."
    if fast["throughput_rps"] > 1.1 * slow["throughput_rps"]:
        return level, None, "Repeated throughput measurements differed by more than 10%."
    if (slow["sent"] < 20 * level and slow["average_concurrency"] < .95 * level
            and fast["throughput_rps"] > 1.05 * slow["throughput_rps"]):
        return level, None, "Window rates were sensitive to drain."

    rates = {c: p["throughput_rps"] for c, p in latest.items()}
    proposed, estimate, reason = choose(rates, cap)
    peak = max(rates.values())
    near = [c for c in rates if rates[c] >= .9 * peak]
    if len(near) > 1:
        for c in near:
            if any(_error(w) > _MAX_ERROR for w in latest[c]["windows"]):
                return c, None, "Too much request variation near the plateau."

    if estimate is None and proposed is None:
        affected, cause = _reversal(rates)
        if affected:
            return _revisit(latest, affected, cause)
        return None, None, reason

    candidate = min(c for c in rates if rates[c] >= .95 * peak)
    # A noisy low sample can push the entire search to higher concurrency.
    # Challenge it before expanding the range or accepting a later boundary.
    for c in rates:
        if c < candidate and any(_full(w, c) * (1 + 2 * _error(w)) >= .95 * peak
                                 for w in latest[c]["windows"]):
            return c, None, "A lower level could reach the plateau without idle time or with less variation."
    if estimate is None:
        return proposed, None, reason

    for index in (0, 1):
        order = {c: p["windows"][index] for c, p in latest.items()}
        curve = {c: w["throughput_rps"] for c, w in order.items()}
        top = max(curve, key=curve.get)
        if choose(curve, cap)[1] != estimate:
            return _revisit(latest, near, "The two measurement windows did not establish the same knee.")
        # A slightly slower measured level can have more idle slots than
        # the observed peak. Challenge the candidate against both.
        adjusted_top = max(order, key=lambda c: _full(order[c], c))
        if curve[estimate] < .95 * _full(order[adjusted_top], adjusted_top):
            return _revisit(latest, [estimate, adjusted_top], "The peak was sensitive to drain.")
        for c, w in order.items():
            if c < estimate and _full(w, c) >= .95 * curve[top]:
                return _revisit(latest, [c, top], "A lower level could reach the plateau without idle time during drain.")
    return None, estimate, reason


def choose(rates: dict[int, float], cap: int) -> tuple[int | None, int | None, str]:
    """Return (next concurrency, measured knee, stop explanation).

    A knee is the first point within 5% of peak after meaningful scaling
    (at least 25% gain on a doubling). Require two higher points in that
    band spanning at least 50% more concurrency, even after refinement.
    """
    if not rates:
        return 1, None, ""
    levels = sorted(rates)
    high = levels[-1]
    if any(not isfinite(rate) or rate <= 0 for rate in rates.values()):
        return None, None, "Insufficient usable throughput measurements."
    _, problem = _reversal(rates)
    if problem:
        return None, None, problem

    peak = max(rates.values())
    index = next(i for i, level in enumerate(levels) if rates[level] >= 0.95 * peak)
    candidate = levels[index]
    higher = levels[index + 1:]
    if len(higher) < 2 or 2 * high < 3 * candidate:
        if high < cap:
            return min(2 * high, cap), None, ""
        # At the cap, try to confirm a plateau inside the final interval.
        if higher and 2 * high >= 3 * candidate and high - candidate > 1:
            return (candidate + high) // 2, None, ""
        boundary = 2 * high // 3
        if index and levels[index - 1] < boundary < candidate:
            lower = levels[index - 1]
            if rates[high] / high < 0.95 * rates[lower] / lower:
                return boundary, None, ""
        return None, None, "Concurrency cap reached without enough evidence of a plateau."

    if not any(2 * level in rates and rates[2 * level] >= 1.25 * rates[level]
               for level in levels[:index]):
        return None, None, "No clear throughput gain before the plateau."
    # Bisect only the gap around the crossing. Every new measurement can
    # move the peak, so recompute the entire bracket on the next call.
    lower = levels[index - 1]
    if candidate - lower > 1:
        return (lower + candidate) // 2, None, ""
    return None, candidate, "Estimated the knee from a sustained throughput plateau."
