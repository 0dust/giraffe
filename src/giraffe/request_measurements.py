"""Numerical qualification shared by saved request timing diagnostics."""

import math

from .load_observations import WINDOW_TOLERANCE_MS
from .models import PREFILL_SOURCES
from .request_outcome import request_outcome


def consistent_prompt_counts(record) -> tuple[int | None, int | None] | None:
    """Reconcile counts for cache classification, including when one source is incomplete."""
    counts = record.prefill or record.prefill_prompt_counts
    processed = counts.processed_tokens if counts is not None else None
    cached = counts.cached_tokens if counts is not None else None
    total, usage_cached = record.input_tokens, record.cached_prompt_tokens
    if total == 0 or any(type(count) is not int or count < 0
           for count in (processed, cached, total, usage_cached) if count is not None):
        return None
    if cached is not None and usage_cached is not None and cached != usage_cached:
        return None
    cached = cached if cached is not None else usage_cached
    if total is not None:
        if ((cached is not None and cached > total) or (processed is not None and processed > total)
                or (processed is not None and cached is not None and processed + cached != total)):
            return None
        if cached is not None:
            processed = total - cached
        elif processed is not None:
            cached = total - processed
    if processed == 0 and cached == 0:
        return None
    return processed, cached


def qualified_prompt_timing(record, *, allow_budget_exhausted=False):
    """Return usable per-request engine timing even when it omits token counts."""
    timing = record.prefill
    outcomes = {"ok", "budget_exhausted"} if allow_budget_exhausted else {"ok"}
    if (timing is None or record.http_status != 200 or record.sent is not True or request_outcome(record) not in outcomes
            or timing.source not in PREFILL_SOURCES or timing.scope != "per_request"
            or type(timing.duration_ms) not in (int, float)
            or not math.isfinite(timing.duration_ms) or timing.duration_ms <= 0):
        return None
    return timing


def prompt_work(record, *, allow_budget_exhausted=False) -> tuple[int, int] | None:
    """Require a valid server duration and both directly reported engine counts."""
    timing = qualified_prompt_timing(record, allow_budget_exhausted=allow_budget_exhausted)
    if (timing is None or timing.processed_tokens is None or timing.cached_tokens is None
            or consistent_prompt_counts(record) is None):
        return None
    return timing.processed_tokens, timing.cached_tokens


def qualified_token_mark(first, total):
    """Check whether a client-observed token mark falls within the request duration."""
    return (first is not None and math.isfinite(first) and math.isfinite(total)
            and 0 <= first <= total + WINDOW_TOLERANCE_MS and total > 0)


def qualified_first_output(record):
    """Check whether the measured first output falls within the request duration."""
    return qualified_token_mark(record.first_output_ms, record.elapsed_ms)
