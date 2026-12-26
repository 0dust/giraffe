"""Shared sample statistics for measured requests and saved reports.

Percentiles use linear interpolation between closest ranks, at (n - 1) * p.
Missing, boolean and non-finite values are not observations.
"""
from __future__ import annotations

import math
from collections import Counter
from statistics import fmean
from typing import TYPE_CHECKING

from .request_outcome import count_outcomes, request_outcome

if TYPE_CHECKING:
    from .models import RequestRecord

PERCENTILES = "Linear interpolation between closest ranks: position = (n - 1) × p."


def _values(values):
    return [value for value in values if isinstance(value, (int, float))
            and not isinstance(value, bool) and math.isfinite(value)]


def percentile(values, p):
    """Return the interpolated percentile at fraction p, or None if empty."""
    if not 0 <= p <= 1:
        raise ValueError("percentile fraction must be between 0 and 1")
    ordered = sorted(_values(values))
    if not ordered:
        return None
    position = (len(ordered) - 1) * p
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def median(values):
    """Return the sample median, or None if empty."""
    return percentile(values, .5)


def distribution(values):
    """Return the common distribution fields, including empty-sample counts."""
    values = _values(values)
    return dict(n=len(values), mean=fmean(values) if values else None,
                min=min(values, default=None), median=median(values),
                p90=percentile(values, .9), p95=percentile(values, .95),
                p99=percentile(values, .99), max=max(values, default=None))


def request_stats(records: list[RequestRecord], *, separate_rate_limits: bool = False) -> dict:
    """Count errors only among ok, invalid, failed and timeout outcomes, optionally without 429s."""
    classified = records
    if separate_rate_limits:
        classified = [r for r in records if r.http_status != 429]
    outcomes = count_outcomes(classified)
    good = [r for r in classified if request_outcome(r) == "ok"]
    latencies = [r.elapsed_ms for r in good]
    output = [r.first_output_ms for r in good if r.first_output_ms is not None]
    rates = [r.output_tokens / (r.elapsed_ms / 1000) for r in good
             if r.output_tokens is not None and r.elapsed_ms > 0]
    generation_rates = [rate for r in good if (rate := r.generation_tokens_per_second) is not None]
    result = {
        "attempted": len(records), "completed": len(good),
        "failed": outcomes["failed"] + outcomes["invalid"],
        "reasoning_budget_exhausted": outcomes["budget_exhausted"],
        "timed_out": outcomes["timeout"], "cancelled": outcomes["cancelled"],
        "intentional_stop": outcomes["intentional_stop"], "not_dispatched": outcomes["not_dispatched"],
        "evaluated": outcomes["evaluated"], "error_rate": outcomes["error_rate"],
        "outcome_counts": outcomes,
        "p50_ms": percentile(latencies, .5), "p95_ms": percentile(latencies, .95),
        "first_output_p50_ms": percentile(output, .5),
        "first_output_p95_ms": percentile(output, .95),
        "max_stream_gap_ms": max((r.max_stream_gap_ms for r in good
                                   if r.max_stream_gap_ms is not None), default=None),
        "output_tokens_per_second_p50": percentile(rates, .5),
        "output_tokens_per_second_min": min(rates, default=None),
        "generation_tokens_per_second_p50": percentile(generation_rates, .5),
        "generation_tokens_per_second_min": min(generation_rates, default=None),
        "generation_rate_samples": len(generation_rates),
        "output_tokens": (None if any(r.load_point and r.output_tokens is None for r in good)
                          else sum(r.output_tokens or 0 for r in good)),
        "output_chars": sum(r.output_chars for r in good),
        "scored": sum(r.score is not None for r in records),
        "correct": sum(r.score is True for r in records),
        "actual_input_tokens": [r.input_tokens for r in records if r.input_tokens is not None],
        "unknown_input_length": sum(r.input_tokens is None for r in records),
        "actual_output_tokens": [r.output_tokens for r in records if r.output_tokens is not None],
        "unknown_output_length": sum(r.output_tokens is None for r in records),
        "finish_reasons": dict(Counter(r.finish_reason or "unknown" for r in records)),
        "measurement_window_ms": max((r.completed_ms or 0 for r in records), default=0)-min((r.dispatch_ms or 0 for r in records), default=0),
    }

    if separate_rate_limits:
        result["rate_limited"] = len(records) - len(classified)

    window = result["measurement_window_ms"]/1000
    result["completed_requests_per_second"] = result["completed"]/window if window>0 else None
    result["aggregate_output_tokens_per_second"] = result["output_tokens"]/window if window>0 and not result["unknown_output_length"] else None
    return result


def cannot_meet_correctness(stats: dict, minimum: float) -> bool:
    """Fail only if every valid unscored completion passing would still miss the limit."""
    completed = stats["completed"]
    if not completed:
        return False
    best_possible = (stats["correct"] + completed - stats["scored"]) / completed
    return best_possible < minimum
