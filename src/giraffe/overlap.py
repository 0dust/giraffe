"""Server-active streamed response windows, excluding client scheduling stalls.

Concurrency needs a positive intersection from first answer output to response
completion. Fairness and mixed decoding use the narrower first-to-last answer
window instead. Client in-flight counts alone cannot establish either claim.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import groupby

NEEDS_STREAM = "server-side concurrency needs streamed output timing"
MIN_OVERLAP_MS = 1


class _Delays:
    def __init__(self, windows):
        merged = []
        for window in sorted(windows, key=lambda w: w["start_ms"]):
            start, end = window["start_ms"], window["end_ms"]
            if end <= start:
                continue
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        self.windows = merged
        self.ends = [end for _, end in merged]


def _delays(windows):
    return windows if isinstance(windows, _Delays) else _Delays(windows)


def _unstalled(window, delays):
    start, end = window
    index = bisect_right(delays.ends, start)
    for index in range(index, len(delays.windows)):
        a, b = delays.windows[index]
        if a >= end:
            break
        if a - start >= MIN_OVERLAP_MS:
            yield start, a
        start = max(start, b)
        if end - start < MIN_OVERLAP_MS:
            return
    if end - start >= MIN_OVERLAP_MS:
        yield start, end


def _window(record, end_field):
    start, first, end = (getattr(record, name, None) for name in ("timing_start_ms", "first_output_ms", end_field))
    if any(value is None or not math.isfinite(value) for value in (start, first, end)) or end < first:
        return None
    return (start + first, start + end)


def output_window(record):
    """Absolute first answer to response completion; complete responses lack evidence."""
    return _window(record, "stream_end_ms") if getattr(record, "stream", True) else None


def answer_window(record):
    """Absolute first-to-last answer output, for claims about active decoding."""
    return _window(record, "last_output_ms")


def scheduling_delay_windows(run):
    health = getattr(run, "timing_health", None)
    if health is None:
        return _delays(())
    snapshot = health.snapshot()
    return _delays(snapshot["windows"] + ([snapshot["overflow_window"]] if snapshot["overflow_window"] else []))


def output_timing_complete(records, delay_windows=()):
    """Every reply has a usable output window, and no scheduling delay touches its request. The whole request
    counts, because a stall ending just before the first read records a late window."""
    delays = _delays(delay_windows)
    for record in records:
        window = output_window(record)
        if window is None or window[1] - window[0] < MIN_OVERLAP_MS:
            return False
        index = bisect_right(delays.ends, record.timing_start_ms)
        if index < len(delays.windows) and delays.windows[index][0] < window[1]:
            return False
    return True


def _overlap(a, b, delay_windows):
    if a is None or b is None:
        return False
    start, end = max(a[0], b[0]), min(a[1], b[1])
    if end - start < MIN_OVERLAP_MS:
        return False
    return next(_unstalled((start, end), delay_windows), None) is not None


def evidenced_overlap(record, others, delay_windows=(), *, limit=None):
    """1 + same-target responses with >= 1 ms unstalled intersection; optionally capped."""
    window = output_window(record)
    if window is None:
        return 0
    delays, count = _delays(delay_windows), 1
    for other in others:
        if (other is not record and other.target == record.target
                and _overlap(window, output_window(other), delays)):
            count += 1
            if limit is not None and count >= limit:
                break
    return count


def max_evidenced_overlap(records, others, delay_windows=()):
    """Capped at two: a sweep avoids pairwise scans for concurrency gates."""
    selected = {id(record): record for record in records}
    candidates = {id(record): record for record in others}
    delays, events, maximum = _delays(delay_windows), defaultdict(list), 0
    for key, record in (candidates | selected).items():
        window = output_window(record)
        if window is None:
            continue
        if key in selected:
            maximum = 1
        for start, end in _unstalled(window, delays):
            flags = (key in selected, key in candidates)
            events[record.target].extend(((start, 1, *flags), (end - MIN_OVERLAP_MS, -1, *flags)))
    for target_events in events.values():
        active = chosen = other = 0
        for _, batch in groupby(sorted(target_events), key=lambda event: event[0]):
            batch = list(batch)
            for _, delta, is_selected, is_other in batch:
                if delta == 1:
                    active, chosen, other = active + 1, chosen + is_selected, other + is_other
            if active >= 2 and chosen and other:
                return 2
            for _, delta, is_selected, is_other in batch:
                if delta == -1:
                    active, chosen, other = active - 1, chosen - is_selected, other - is_other
    return maximum


def overlap_flags(records, others, delay_windows=()):
    """Per record, keyed by ``id()``: True when its response overlapped another same-target response outside
    scheduling delays (as ``max_evidenced_overlap([record], ...) >= 2``), False when it has unstalled streamed
    evidence and overlapped none, None without that evidence. One sort per target, not one sweep per record."""
    delays, pieces, segments = _delays(delay_windows), {}, defaultdict(list)
    for key, record in ({id(r): r for r in others} | {id(r): r for r in records}).items():
        window = output_window(record)
        if window is None:
            continue
        # Closed intervals, as the sweep trims each end by the margin; one record's pieces never touch.
        pieces[key] = [(start, end - MIN_OVERLAP_MS) for start, end in _unstalled(window, delays)]
        segments[record.target].extend(pieces[key])
    bounds = {target: (sorted(start for start, _ in items), sorted(end for _, end in items))
              for target, items in segments.items()}
    flags = {}
    for record in records:
        parts = pieces.get(id(record))
        if not parts:
            flags[id(record)] = None
            continue
        starts, ends = bounds[record.target]
        # Intervals meeting [start, end]: those starting by its end, less those ending before its start; less itself.
        flags[id(record)] = any(bisect_right(starts, end) - bisect_left(ends, start) > 1 for start, end in parts)
    return flags


def solo_flags(records, others):
    """Per record, keyed by ``id()``: True only when its whole lifetime (dispatch to completion) intersects no other
    same-target request's lifetime. Unknown lifetimes, its own or another same-target request's, never count as solo."""
    def lifetime(record):
        start, end = getattr(record, "dispatch_ms", None), getattr(record, "completed_ms", None)
        if start is None or end is None or not (math.isfinite(start) and math.isfinite(end)) or end < start:
            return None
        return start, end

    spans, unknown = defaultdict(list), defaultdict(int)
    for record in ({id(r): r for r in others} | {id(r): r for r in records}).values():
        span = lifetime(record)
        if span is None:
            unknown[record.target] += 1
        else:
            spans[record.target].append(span)
    bounds = {target: (sorted(s for s, _ in items), sorted(e for _, e in items)) for target, items in spans.items()}
    flags = {}
    for record in records:
        span = lifetime(record)
        if span is None or unknown[record.target]:
            flags[id(record)] = False
            continue
        starts, ends = bounds[record.target]
        # Lifetimes strictly intersecting [start, end]: starting before its end, less those ending by its start.
        flags[id(record)] = bisect_left(starts, span[1]) - bisect_right(ends, span[0]) <= 1
    return flags


def peak_evidenced_concurrency(records, delay_windows=()):
    """Peak simultaneously active responses outside scheduling-delay windows."""
    events = defaultdict(list)
    delays = _delays(delay_windows)
    for record in records:
        window = output_window(record)
        if window is not None:
            for start, end in _unstalled(window, delays):
                events[record.target].extend(((start, 1), (end - MIN_OVERLAP_MS, -1)))
    peak = 0
    for target_events in events.values():
        active = 0
        # Trim ends by the margin; equal-time starts then qualify exactly 1 ms.
        for _, batch in groupby(sorted(target_events), key=lambda event: event[0]):
            batch = list(batch)
            active += sum(delta == 1 for _, delta in batch)
            peak = max(peak, active)
            active -= sum(delta == -1 for _, delta in batch)
    return peak
