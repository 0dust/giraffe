"""Numerical qualification shared by saved request timing diagnostics."""

import math

from .load_observations import WINDOW_TOLERANCE_MS
from .request_outcome import request_outcome


def prompt_work(record, *, allow_budget_exhausted=False):
    """Qualify the server duration and corroborate its processed and cached token counts."""
    timing = record.prefill
    outcomes = {"ok", "budget_exhausted"} if allow_budget_exhausted else {"ok"}
    if (record.http_status != 200 or record.sent is not True or request_outcome(record) not in outcomes
            or timing is None or timing.source != "llamacpp.timings" or timing.scope != "per_request"
            or type(timing.duration_ms) not in (int, float)
            or not math.isfinite(timing.duration_ms) or timing.duration_ms <= 0):
        return None
    counts = timing.processed_tokens, timing.cached_tokens
    if (any(type(count) is not int or count < 0 for count in counts)
            or sum(counts) == 0 or record.input_tokens not in (None, sum(counts))
            or record.cached_prompt_tokens not in (None, counts[1])):
        return None
    return counts


def qualified_first_output(record):
    """Check whether the measured first output falls within the request duration."""
    first, total = record.first_output_ms, record.elapsed_ms
    return (first is not None and math.isfinite(first) and math.isfinite(total)
            and 0 <= first <= total + WINDOW_TOLERANCE_MS and total > 0)
