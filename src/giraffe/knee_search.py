"""Choose an untested concurrency or conclude from qualified point rates."""

from math import isfinite


def instability(points, estimate: int, cap: int) -> str:
    """Check a pooled estimate against each complete window curve."""
    for index in (0, 1):
        windows = {p["concurrency"]: p["windows"][index] for p in points if not p.get("superseded")}
        rates = {level: w["throughput_rps"] for level, w in windows.items()}
        if choose(rates, cap)[1] != estimate:
            return "The two measurement windows did not establish the same knee."
        # Even opposite orders can leave the same slots idle during drain.
        # At the observed mean request lifetime, filling those slots scales
        # throughput by requested / mean concurrency. Only use this to veto.
        threshold = .95 * max(rates.values())
        if any(rates[level] * level / w["average_concurrency"] >= threshold
               for level, w in windows.items() if level < estimate):
            return "A lower level could reach the plateau without idle time during drain."
    return ""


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
    peak = 0.0
    for level in levels:
        rate = rates[level]
        if not isfinite(rate) or rate <= 0:
            return None, None, "Insufficient usable throughput measurements."
        if rate < 0.95 * peak:
            return None, None, "Throughput fell by more than 5% as concurrency increased."
        peak = max(peak, rate)

    index = next(i for i, level in enumerate(levels) if rates[level] >= 0.95 * peak)
    candidate = levels[index]
    higher = levels[index + 1:]
    if any(rates[level] < 0.95 * peak for level in higher):
        return None, None, "Throughput crossed the plateau boundary more than once."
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
