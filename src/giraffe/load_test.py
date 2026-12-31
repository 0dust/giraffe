"""Unified load: workload × traffic points, sequential bounded windows.

Order is combinations, mixed, stress, then controlled interference. Within each
workload: increasing concurrency, constant rates, Poisson rates, bursts-only.
"""

from __future__ import annotations

import asyncio
from collections import Counter, namedtuple
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import math
import random
from giraffe import clock
from giraffe import reason_codes as rc
from giraffe import states
from giraffe.stats import median, percentile

from giraffe.check_verdicts import (
    STREAMING_OFF_REMEDY,
    UNATTRIBUTED,
    delivery_phrase,
    engine_subject,
    overlap_evidence,
    parallel_remedy,
    remedy_engine,
)
from giraffe.concurrent_load import (
    OutputProgress,
    _distribution,
    aggregate,
    calibrate,
    context_window,
    inflight,
    make_spec,
    later_reservation,
    window_cause,
)
from giraffe.fixtures import deterministic_options
from giraffe.request_outcome import (
    count_outcomes, dispatched_count, dispatched_records, preparation_failure_reason, request_outcome,
)
from giraffe.models import (
    CheckResult,
    MAX_PLANNED_ARRIVALS,
    MAX_SIMULTANEOUS_REQUESTS,
    TrafficConfig,
    load_shape_label,
    load_validation_error,
)
from giraffe.overlap import (
    _delays,
    MIN_OVERLAP_MS,
    _overlap,
    answer_window,
    peak_evidenced_concurrency,
    scheduling_delay_windows,
)
from giraffe.timing import configured_metrics, missing_timing, qualified_violations, qualify, threshold, timing_violations
from giraffe.traffic import (
    AUTHORITATIVE_TERMINATION_REASONS, ScheduleObservation, arrival_schedule, load_rate_text, run_stage,
)

LOAD_TITLES = {
    "combinations": "Input → output combinations",
    "mixed": "Mixed traffic",
    "stress": "Token stress · large input and output",
    "interference": "Long input during an active short stream",
}
SCHEDULER_LAG_MS = 100  # Same delivery-evidence policy as traffic.py, not an acceptance criterion.


class _LongOutputProgress(OutputProgress):
    requires_confirmed_answer = True
    finished = False

    def on_answer_reset(self):
        self.first, self.chunks = False, 0
        self.changed.set()

    def on_stream_finished(self):
        self.finished = True
        self.changed.set()


def interference_shapes(settings):
    return ["short_short", "short_long" if settings.workloads.interference.mode == "short_during_long" else "long_short"]


def running_shapes(settings):
    w = settings.workloads
    return list(
        dict.fromkeys(
            [
                *(w.combinations.selected if w.combinations.enabled else []),
                *(w.mixed.selected if w.mixed.enabled else []),
                *(w.stress.cases if w.stress.enabled else []),
                *(interference_shapes(settings) if w.interference.enabled else []),
            ]
        )
    )


def input_class_bounds(settings, size, *, floors=None):
    """Adjacent profile targets define inclusive lower/exclusive upper classes."""
    names = ("short", "medium", "long")
    configured = [getattr(settings.profile, name).input_tokens for name in names]
    targets = [max(target, (floors or {}).get(name, target))
               for name, target in zip(names, configured)]
    # A disclosed built-in prompt floor can exceed several configured sizes.
    # Keep the higher classes distinct using the profile's relative spacing.
    for i in range(1, len(targets)):
        if targets[i] <= targets[i - 1]:
            targets[i] = targets[i - 1] * configured[i] / configured[i - 1]
    index = names.index(size)
    return (
        math.sqrt(targets[index - 1] * targets[index]) if index else None,
        math.sqrt(targets[index] * targets[index + 1]) if index < 2 else None,
    )


def _in_input_class(settings, size, tokens, *, floors=None):
    lower, upper = input_class_bounds(settings, size, floors=floors)
    return tokens is not None and (lower is None or tokens >= lower) and (upper is None or tokens < upper)


def _class_label(settings, size, *, floors=None):
    lower, upper = input_class_bounds(settings, size, floors=floors)
    if lower is None:
        return f"{size.title()} < {upper:g}"
    if upper is None:
        return f"{size.title()} ≥ {lower:g}"
    return f"{size.title()} {lower:g}–{upper:g}"


def input_qualification(settings, size, records, *, floors=None):
    # Selection estimates intentionally never enter this measurement evidence.
    valid = [r for r in records if request_outcome(r) == "ok"]
    known = [r.input_tokens for r in valid if r.input_tokens is not None]
    count = sum(_in_input_class(settings, size, n, floors=floors) for n in known)
    outside = len(known) - count
    percentage = outside / len(known) * 100 if known else None
    qualified = count >= settings.pass_criteria.min_valid_responses and percentage <= 10
    target = getattr(settings.profile, size).input_tokens
    actual = median(known) if known else None
    lower, upper = input_class_bounds(settings, size, floors=floors)
    reason = None
    if not known:
        reason = "Input token counts not reported by the endpoint; timing and correctness are shown but capacity is not established"
    elif not qualified:
        reason = f"{size.title()} input not exercised: actual median {actual:g} tokens, target {target} ({_class_label(settings, size, floors=floors)})"
    return dict(qualified=qualified, size=size, target_tokens=target, lower_bound=lower,
                upper_bound=upper, known_valid=len(known), in_class=count,
                out_of_class=outside, out_of_class_percent=percentage,
                unknown_valid=len(valid) - len(known), actual_median=actual, reason=reason)


def _source_tokens(source, records=()):
    from giraffe.question_stack import question_images

    # Source sizing preserves saved-question selection; it does not count outcomes.
    measured = [r.input_tokens for r in records
                if r.fixture_id == source.fixture_id and r.valid and r.input_tokens is not None]
    if measured:
        return median(measured)
    # Used only to choose unchanged saved questions, never to qualify results.
    if question_images(source.messages):
        return None  # Only the server knows how many tokens an image takes.
    chars = source.input_chars or sum(len(str(m.get("content") or "")) for m in source.messages)
    return chars / 4


def _input_class_indices(settings, size, estimates):
    """Saved questions for an input class: those that fit, else those of unknown length, else all."""
    return ([i for i, tokens in enumerate(estimates) if _in_input_class(settings, size, tokens)]
            or [i for i, tokens in enumerate(estimates) if tokens is None]
            or list(range(len(estimates))))


def _shape_sources(settings, size, sources, records=()):
    return [sources[i] for i in _input_class_indices(
        settings, size, [_source_tokens(source, records) for source in sources])]


def _saved_shape_sources(run, settings, point, shape, sources):
    if point["type"] == "interference" and settings.workloads.interference.mode == "short_during_long":
        short = shape.endswith("_short")
        cap = settings.profile.short.output_tokens
        sources = [source for source in sources if (
            (source.max_tokens if source.max_tokens is not None else run.config.max_output_tokens) <= cap
        ) == short]
    return _shape_sources(settings, shape.split("_")[0], sources, run.records)


def stress_output_floor(settings):
    return math.ceil(settings.profile.long.output_tokens * settings.workloads.stress.min_output_percent / 100)


def stress_budget_reason(settings, budget):
    return (f"Saved question budget {budget} tokens cannot reach the required long-output stress coverage "
            f"of {stress_output_floor(settings)} tokens ({settings.workloads.stress.min_output_percent:g}% "
            f"of Long output cap {settings.profile.long.output_tokens})")


def saved_shape_warnings(config):
    from giraffe.fixtures import load_custom_fixtures
    from giraffe.question_stack import message_chars, question_images, tools_chars

    if "load" not in config.checks:
        return []
    estimates = []
    budgets = []
    if config.request_source == "request_pack" and config.request_pack is not None:
        estimates = [None if question_images(case.messages) else
                     (sum(map(message_chars, case.messages)) + tools_chars(case.tools)) / 4
                     for case in config.request_pack.cases]
        cap = config.effective_check("load").get("max_output_tokens", config.max_output_tokens)
        budgets = [case.max_tokens or cap for case in config.request_pack.cases]
    if not estimates and config.custom_fixtures:
        try:
            sources = load_custom_fixtures(config.custom_fixtures)
        except (OSError, ValueError):
            # Planning may inspect a portable configuration before its local
            # source is available. Execution retains source-file validation.
            return []
        estimates = [_source_tokens(source) for source in sources]
        budgets = [source.max_tokens or config.max_output_tokens for source in sources]
    if not estimates:
        return []
    warnings = []
    settings = config.load_test
    for size in dict.fromkeys(shape.split("_")[0] for shape in running_shapes(settings)):
        if any(tokens is None or _in_input_class(settings, size, tokens) for tokens in estimates):
            continue
        shapes = [" → ".join(part.title() for part in s.split("_")) for s in running_shapes(settings) if s.startswith(size + "_")]
        phrase = "long enough" if size == "long" else "in the length class"
        warnings.append(f"No saved question is {phrase} for {size.title()} input; {', '.join(shapes)} results will be inconclusive")
    if settings.workloads.stress.enabled:
        for shape in settings.workloads.stress.cases:
            if not shape.endswith("_long"):
                continue
            eligible = _input_class_indices(settings, shape.split("_")[0], estimates)
            for budget in sorted({budgets[i] for i in eligible if budgets[i] < stress_output_floor(settings)}):
                warnings.append(f"{load_shape_label(shape)}: {stress_budget_reason(settings, budget)}. Results will be inconclusive; saved budgets are preserved.")
    return list(dict.fromkeys(warnings))


def calibration_keys(settings):
    return list(
        dict.fromkeys(
            (s.split("_")[0], "short_answer" if s.split("_")[1] == "short" else "long_output")
            for s in running_shapes(settings)
        )
    )


def point_shapes(settings, point):
    return (
        list(settings.workloads.mixed.selected)
        if point["type"] == "mixed"
        else interference_shapes(settings)
        if point["type"] == "interference"
        else [point["shape"]]
    )


def burst_count(settings):
    b, duration = settings.patterns.bursts, settings.schedule.duration_seconds
    if not b.enabled or b.gap_seconds <= 0 or b.first_seconds >= duration:
        return 0
    first, gap, end = map(lambda v: Decimal(str(v)), (b.first_seconds, b.gap_seconds, duration))
    return int(((end - first) / gap).to_integral_value(rounding="ROUND_CEILING"))


def burst_times(settings):
    b, duration = settings.patterns.bursts, settings.schedule.duration_seconds
    if not b.enabled or b.gap_seconds <= 0 or b.first_seconds >= duration:
        return []
    # Decimal boundaries prevent an exact endpoint being admitted by float drift.
    first, gap, end = map(lambda v: Decimal(str(v)), (b.first_seconds, b.gap_seconds, duration))
    count = int(((end - first) / gap).to_integral_value(rounding="ROUND_CEILING"))
    return [float(first + i * gap) for i in range(min(count, MAX_PLANNED_ARRIVALS + 1))]


def traffic_points(settings):
    p = settings.patterns
    points = []
    if p.concurrent.enabled:
        points += [
            {"pattern": "concurrent", "level": n, "rate": None, "bursts": None}
            for n in p.concurrent.levels
        ]
    for name in ("constant", "poisson"):
        if getattr(p, name).enabled:
            points += [
                {
                    "pattern": name,
                    "rate": r,
                    "level": None,
                    "bursts": p.bursts.model_dump() if p.bursts.enabled else None,
                }
                for r in p.rates
            ]
    if p.bursts.enabled and not (p.constant.enabled or p.poisson.enabled):
        points.append(
            {"pattern": "bursts", "rate": None, "level": None, "bursts": p.bursts.model_dump()}
        )
    return points


def test_points(settings):
    points = []
    w = settings.workloads
    workloads = (
        [("combinations", s, s) for s in w.combinations.selected]
        if w.combinations.enabled
        else []
    )
    if w.mixed.enabled:
        workloads.append(("mixed", "mixed", None))
    if w.stress.enabled:
        workloads += [("stress", s, s) for s in w.stress.cases]
    for kind, workload, shape in workloads:
        for traffic in traffic_points(settings):
            suffix = (
                f"c{traffic['level']}"
                if traffic["level"]
                else f"r{load_rate_text(traffic['rate'])}"
                if traffic["rate"]
                else "only"
            )
            pattern = traffic["pattern"] + (
                "_bursts" if traffic["bursts"] and traffic["pattern"] != "bursts" else ""
            )
            points.append(
                {
                    "id": f"load_primary_{kind}_{workload}_{pattern}_{suffix}",
                    "type": kind,
                    "workload": workload,
                    "shape": shape,
                    **traffic,
                    "configured_window_seconds": settings.schedule.duration_seconds,
                    "windows": 1,
                }
            )
    if w.interference.enabled:
        points += [
            {
                "id": f"load_primary_interference_c{n}",
                "type": "interference",
                "workload": "interference",
                "shape": None,
                "pattern": "interference",
                "interference_mode": w.interference.mode,
                "level": n,
                "rate": None,
                "bursts": None,
                "windows": 2,
                "configured_window_seconds": settings.schedule.duration_seconds,
            }
            for n in settings.patterns.concurrent.levels
            if n >= 2
        ]
    return points


def scheduled_count(settings, point):
    if point["pattern"] in {"concurrent", "interference"}:
        return None
    n = burst_count(settings) * settings.patterns.bursts.size if point["bursts"] else 0
    if point["pattern"] == "constant":
        n += math.ceil(point["rate"] * settings.schedule.duration_seconds)
    elif point["pattern"] == "poisson":
        n += point["rate"] * settings.schedule.duration_seconds
    return n


def load_time_plan(settings, *, predicted_extensions=None):
    predicted_extensions = predicted_extensions or {}
    points = test_points(settings)
    expected = sum(scheduled_count(settings, p) or 0 for p in points)
    unknown = any(p["pattern"] in {"concurrent", "interference"} for p in points)
    approximate = any(p["pattern"] == "poisson" for p in points)
    def known(point):
        bursts = burst_count(settings) * settings.patterns.bursts.size if point["bursts"] else 0
        constant = math.ceil(point["rate"] * settings.schedule.duration_seconds) if point["pattern"] == "constant" else 0
        return bursts + constant
    windows = sum(p["windows"] for p in points)
    sending = sum(p["windows"] * settings.schedule.duration_seconds for p in points)
    allowances = sum(p["windows"] * settings.request_timeout_seconds for p in points)
    extensions = sum(predicted_extensions.get(p["id"], 0) for p in points)
    rows = {}
    for kind in LOAD_TITLES:
        selected = [p for p in points if p["type"] == kind]
        if selected:
            rows[kind] = {
                "title": LOAD_TITLES[kind],
                "test_points": len(selected),
                "windows": sum(p["windows"] for p in selected),
                "configured_load_seconds": sum(
                    p["windows"] * settings.schedule.duration_seconds for p in selected
                ),
                "sending_extension_seconds": sum(
                    predicted_extensions.get(p["id"], 0) for p in selected
                ),
                "finish_allowance_seconds": sum(
                    p["windows"] * settings.request_timeout_seconds for p in selected
                ),
                "expected_requests": sum(
                    scheduled_count(settings, p) or 0 for p in selected
                ),
                "known_scheduled_requests": sum(known(p) for p in selected),
                "unknown_requests": any(
                    scheduled_count(settings, p) is None for p in selected
                ),
                "approximate": any(p["pattern"] == "poisson" for p in selected),
            }
    execution_summary = []
    workloads = settings.workloads
    per_workload = len(traffic_points(settings))
    if workloads.combinations.enabled:
        execution_summary.append(f"{len(workloads.combinations.selected)} individual size combinations × {per_workload} traffic points.")
    if workloads.mixed.enabled:
        execution_summary.append(f"One random mix of {len(workloads.mixed.selected)} request types × {per_workload} traffic points.")
    if workloads.stress.enabled:
        execution_summary.append(f"{len(workloads.stress.cases)} token-stress cases × {per_workload} traffic points.")
        if any(shape.endswith("_long") for shape in workloads.stress.cases):
            execution_summary.append(f"Required long-output stress coverage: {stress_output_floor(settings)} tokens ({workloads.stress.min_output_percent:g}% of Long output cap {settings.profile.long.output_tokens}).")
    comparison = [p for p in points if p["type"] == "interference"]
    if comparison:
        control = sum(p["windows"] * (settings.schedule.duration_seconds + settings.request_timeout_seconds) for p in comparison)
        execution_summary.append(f"{len(comparison)} short-answer checks at concurrency {', '.join(str(p['level']) for p in comparison)}: short answers alone, then with a long request. {int(control // 60)}m {round(control % 60)}s including the per-request timeout upper bound.")
    return {
        "scheduled_tests": sum(p["type"] != "interference" for p in points),
        "comparison_checks": sum(p["type"] == "interference" for p in points),
        "windows": windows,
        "configured_load_seconds": sending,
        "finish_allowance_seconds": allowances,
        "upper_allowance_label": (
            "Upper allowance before any window extension"
            if any(p["pattern"] == "concurrent" and p["type"] not in {"mixed", "interference"}
                   and settings.pass_criteria.min_valid_responses > p["level"]
                   and not predicted_extensions.get(p["id"], 0) for p in points)
            else "Upper allowance including request deadlines"
        ),
        "sending_extension_seconds": extensions,
        "time_with_allowances_seconds": sending + extensions + allowances,
        "expected_scheduled_requests": expected,
        "known_scheduled_requests": sum(known(p) for p in points),
        "unknown_requests": unknown,
        "approximate": approximate,
        "expected_requests_label": (
            "Unknown + " if unknown and expected else "Unknown" if unknown else ""
        )
        + (f"{'≈ ' if approximate else ''}{expected:,.0f}" if expected or not unknown else ""),
        "execution_order": [point_label(p) for p in points],
        "execution_summary": execution_summary,
        "execution_order_notes": (
            ["Level 1: not applicable to the short-answer comparison (needs at least 2 concurrent requests)"]
            if settings.workloads.interference.enabled and 1 in settings.patterns.concurrent.levels else []
        ),
        "minimum_initial_requests_per_target": minimum_reservation(settings),
        "points": points,
        "workloads": rows,
        "burst_previews": [
            {
                "times_seconds": burst_times(v),
                "requests": len(burst_times(v)) * v.patterns.bursts.size,
                "text": f"{len(burst_times(v))} bursts per test: at {', '.join(f'{t:g}' for t in burst_times(v)[:6])}{', …' if len(burst_times(v)) > 6 else ''} seconds. "
                f"{len(burst_times(v)) * v.patterns.bursts.size} "
                + ("additional requests per arrival-pattern test" if v.patterns.constant.enabled or v.patterns.poisson.enabled else "scheduled requests in this burst-only test")
                + f". No burst starts at or after {v.schedule.duration_seconds:g}s.",
            }
            for v in (settings,)
            if v.patterns.bursts.enabled
        ],
        "note": "Configured upper allowance before setup and other checks; completion-driven counts are unknown. Run limits may stop work early.",
    }


def workload_title(kind, interference_mode=None):
    """The setup name of a Load test workload; the interference mode names its own setup."""
    if kind == "interference" and interference_mode == "short_during_long":
        return "Short request during an active long answer"
    return LOAD_TITLES[kind]


def point_label(point):
    shape = (load_shape_label(point["shape"]) if point["shape"]
             else workload_title(point["type"], point.get("interference_mode")))
    return f"{shape} · {point_traffic_label(point)}"


def point_traffic_label(point):
    pattern = point["pattern"]
    level = point.get("level")
    if pattern == "concurrent":
        traffic = "One request at a time" if point.get("level") == 1 else "Maintain concurrent requests"
    elif pattern == "interference":
        if type(level) is not int or level < 2:
            level = None
        reverse = point.get("interference_mode") == "short_during_long"
        phase = point.get("phase")
        if not isinstance(phase, str):
            phase = None
        if reverse:
            traffic = {"baseline": "Short requests alone", "probe": "Short request during an active long answer"}.get(
                phase, "Short requests alone, then during long answers")
            if phase == "probe" and point.get("role") == "long_stream":
                traffic = "Long answer with short-request probes"
        else:
            traffic = {"baseline": "Short answers alone", "probe": "Short answers with a long request"}.get(
                phase, "Short answers alone, then with a long request")
            if phase == "probe" and point.get("role") == "probe":
                traffic = "Long-input request alongside short answers"
        if level:
            baseline = 1 if reverse else level - 1
            if phase == "baseline":
                level = baseline
            elif phase != "probe":
                return f"{traffic} · baseline concurrency {baseline} · probe concurrency {level}"
    else:
        traffic = pattern.capitalize()
    return (
        traffic
        + (" + bursts" if point.get("bursts") and point["pattern"] != "bursts" else "")
        + (
            f" · concurrency {level}"
            if level
            else f" · {load_rate_text(point['rate'])} requests/second"
            if isinstance(point.get("rate"), (int, float)) and point["rate"]
            else ""
        )
    )


def admission_limit(config, settings):
    if config.concurrency is not None:
        return config.concurrency
    p = settings.patterns
    rate = max(p.rates) if p.constant.enabled or p.poisson.enabled else 0
    return min(
        MAX_SIMULTANEOUS_REQUESTS,
        max(
            1,
            math.ceil(rate * settings.request_timeout_seconds)
            + (p.bursts.size if p.bursts.enabled else 0),
        ),
    )


def required_slots(config):
    return max(
        [
            1,
            *[
                point["level"]
                if point["level"] is not None
                else admission_limit(config, config.load_test)
                for point in test_points(config.load_test)
            ],
        ]
    )


def initial_requests(point):
    if point["type"] == "interference":
        return point["level"] + 1 if point.get("interference_mode") == "short_during_long" else point["level"] * 2 - 1
    return point["level"] or 0


def minimum_reservation(settings):
    return sum(initial_requests(point) for point in test_points(settings))


def validate_config(config):
    own, prefix = config.load_test, "load_test."
    levels = own.patterns.concurrent.levels
    if own.workloads.interference.enabled and not any(n >= 2 for n in levels):
        load_validation_error(
            [prefix + "patterns.concurrent.levels", "concurrency"],
            "The long-input / short-answer test needs an eligible concurrency level of at least 2 under the run ceiling.",
        )
    fields = [prefix + "patterns.concurrent.levels", "concurrency"]
    if (
        (own.patterns.concurrent.enabled or own.workloads.interference.enabled)
        and config.concurrency is not None
        and max(levels) * (len(config.targets) if config.overlap_models else 1)
        > config.concurrency
    ):
        load_validation_error(
            fields,
            f"Concurrency levels exceed the run ceiling: {max(levels)}" + (f" × {len(config.targets)} endpoints" if config.overlap_models else "") + f" > {config.concurrency}. Update Run limits or lower the levels.",
            values={prefix + "patterns.concurrent.levels": levels, "concurrency": config.concurrency},
        )
    standard = any(
        getattr(own.workloads, k).enabled for k in ("combinations", "mixed", "stress")
    )
    if standard and own.patterns.bursts.enabled:
        if config.concurrency is not None and own.patterns.bursts.size > config.concurrency:
            load_validation_error(
                [prefix + "patterns.bursts.size", "concurrency"],
                "One burst exceeds the concurrency ceiling and cannot be dispatched in full.",
                values={prefix + "patterns.bursts.size": own.patterns.bursts.size, "concurrency": config.concurrency},
            )
    for point in traffic_points(own) if standard else []:
        count = scheduled_count(own, point) or 0
        if count > MAX_PLANNED_ARRIVALS:
            probe = own.model_copy(deep=True)
            low, high = 0, own.schedule.duration_seconds
            while low < high:
                middle = (low + high + 1) // 2
                probe.schedule.duration_seconds = middle
                if all((scheduled_count(probe, other) or 0) <= MAX_PLANNED_ARRIVALS for other in traffic_points(probe)):
                    low = middle
                else:
                    high = middle - 1
            rate_field = prefix + ("patterns.rates" if point["rate"] else "patterns.bursts.gap_seconds")
            duration_field = prefix + "schedule.duration_seconds"
            minutes, seconds = divmod(low, 60)
            rate_text = f"{point['rate']:g} requests/second × {own.schedule.duration_seconds:,} seconds" if point["rate"] else ""
            if point["bursts"]:
                rate_text += (" + " if rate_text else "") + f"{burst_count(own) * own.patterns.bursts.size:,} burst offers"
            rate_text += " = " if rate_text else ""
            minimum_window = max(1, math.floor(own.patterns.bursts.first_seconds) + 1) if point["bursts"] else 1
            feasible = low >= minimum_window
            boundary = (f"At this rate, the longest stage is {low} seconds ({minutes} minutes {seconds} seconds). "
                if feasible else f"Even the minimum valid sending window ({minimum_window} seconds) exceeds this bound; reduce the sending rate or burst size/frequency. ")
            message = (rate_text + f"{count:,.0f} planned arrivals. This traffic plan allows at most {MAX_PLANNED_ARRIVALS:,} per endpoint. "
                + boundary + "This bounds scheduled traffic only; run budgets are separate.")
            actions = ([{"label": f"Use {low} seconds", "field": duration_field, "value": low}] if feasible else [])
            if point["rate"]:
                actions.append({"label": "Edit Rates (requests/second)", "field": prefix + "patterns.rates"})
            if point["bursts"]:
                actions.append({"label": "Edit Time between burst starts (seconds)", "field": prefix + "patterns.bursts.gap_seconds"})
            load_validation_error(
                [rate_field, duration_field], message,
                values={rate_field: own.patterns.rates if point["rate"] else own.patterns.bursts.gap_seconds, duration_field: own.schedule.duration_seconds,
                        "planned_arrivals": count, "maximum_planned_arrivals": MAX_PLANNED_ARRIVALS,
                        "longest_stage_seconds": low},
                actions=actions,
            )
    if own.workloads.interference.enabled and not config.stream:
        load_validation_error(
            [prefix + "workloads.interference.enabled", "stream"],
            "Long input during an active short stream needs streaming responses.",
            values={prefix + "workloads.interference.enabled": True, "stream": config.stream},
        )
    required = sum(initial_requests(p) for p in test_points(config.load_test)) * len(config.targets)
    if config.max_requests is not None and required > config.max_requests:
        load_validation_error(
            ["max_requests", "load_test.patterns.concurrent.levels"],
            "The request budget cannot cover even the initial concurrent groups and comparison windows.",
            values={"max_requests": config.max_requests, "required_requests": required},
        )


def planned_arrivals(settings, point):
    """Independent seeded interval and shape RNGs, also used for burst offers."""
    schedule = []
    overflow = False
    if point["pattern"] in {"constant", "poisson"}:
        traffic = TrafficConfig(
            duration_seconds=settings.schedule.duration_seconds,
            arrival="poisson" if point["pattern"] == "poisson" else "steady",
            seed=settings.patterns.poisson.seed,
            rates=[point["rate"]],
        )
        base, overflow = arrival_schedule(traffic, point["rate"], poisson_unconditioned=True)
        schedule += [(t, "arrival", None) for t, _ in base]
    if point["bursts"]:
        schedule += [
            (t, "burst", i)
            for i, t in enumerate(burst_times(settings))
            for _ in range(settings.patterns.bursts.size)
        ]
    schedule.sort(key=lambda row: row[0])
    rng = random.Random(settings.patterns.poisson.seed ^ 0x6A09E667)
    weights = (
        settings.workloads.mixed.weights() if point["type"] == "mixed" else {point["shape"]: 100}
    )
    offers = [
        {
            "offset_seconds": t,
            "origin": origin,
            "burst_index": burst,
            "shape": rng.choices(list(weights), weights=list(weights.values()))[0],
        }
        for t, origin, burst in schedule[:MAX_PLANNED_ARRIVALS]
    ]
    return offers, overflow or len(schedule) > MAX_PLANNED_ARRIVALS


def build_spec(
    run, settings, point, shape, calibration, *, role="request", phase=None, progress=None, frozen_sources=None, nonce=None
):
    size, output = shape.split("_")
    key = size, "short_answer" if output == "short" else "long_output"
    details = {
        **{
            k: point[k]
            for k in ("id", "type", "workload", "pattern", "level", "rate", "bursts")
        },
        "point_id": point["id"],
        "shape": shape,
        "role": role,
        "phase": phase,
    }
    if point.get("interference_mode"):
        details["interference_mode"] = point["interference_mode"]
    scenario = point["id"] + ("." + phase if phase else "")
    # Never swap a saved question for a synthetic label prompt. Shape targets
    # remain requested targets; the report exposes actual lengths and shortfall.
    sources = (frozen_sources if frozen_sources is not None else
               getattr(run, "pack_specs", []) or getattr(run, "load_custom_specs", []))
    if sources:
        if frozen_sources is None:
            sources = _saved_shape_sources(run, settings, point, shape, sources)
            if not sources:
                return None
        if (frozen_sources is None and point["type"] == "interference"
                and settings.workloads.interference.mode == "short_during_long"):
            indices = point.setdefault("_source_indices", {})
            index = indices.get(shape, 0)
            indices[shape] = index + 1
        else:
            index = point.get("_source_index", 0)
            point["_source_index"] = index + 1
        if getattr(run, "pack_specs", []):
            cases = {case.fixture_id: case for case in run.config.request_pack.cases}
            rng = random.Random(settings.patterns.poisson.seed + index)
            source = rng.choices(
                sources, weights=[cases[v.workload["case_id"]].weight for v in sources]
            )[0]
        else:
            source = sources[index % len(sources)]
        spec = source.model_copy(deep=True)
        spec.scenario, spec.condition_id, spec.check_ids = scenario, scenario, ["load"]
        spec.load_point = details
        spec.requested_input_tokens = getattr(settings.profile, size).input_tokens
        spec.requested_output_tokens = spec.max_tokens if spec.max_tokens is not None else run.config.max_output_tokens
        # User-provided question budgets and scoring are part of its identity.
    else:
        spec = make_spec(
            settings,
            shape,
            scenario,
            details,
            calibration[key]["filler_chars"],
            request_timeout_seconds=settings.request_timeout_seconds,
            nonce=nonce,
        )
        spec.condition_id = scenario
        prepared = calibration[key]
        spec.workload["input_preparation"] = {
            name: prepared[name] for name in (
                "method", "tokenizer", "tokenizer_source", "input_tokens", "target_tokens",
                "chat_template", "local_files_only", "count_scope", "token_count_scope",
                "encoding", "reason",
            ) if name in prepared
        }
    spec.stream = run.config.stream
    spec.request_timeout_seconds = settings.request_timeout_seconds
    spec.options = deterministic_options(run.config, spec.options)
    return spec


async def concurrent_window(run, target, client, settings, point, calibration, *, phase=None):
    """Refill each slot independently; a minimum sample count never ends a window.

    Plain concurrent points extend sending until the required number of requests
    have started, subject to the existing run and point limits.
    """
    begin = clock.monotonic()
    end = begin + settings.schedule.duration_seconds
    sending_cutoff = end
    minimum = settings.pass_criteria.min_valid_responses
    extendable = phase is None and point["type"] != "mixed"
    dispatched = 0
    extended = False
    records, active = [], {}
    changed = asyncio.Event()
    rng = random.Random(settings.patterns.poisson.seed)
    reason = None
    failure = None
    cutoff = None
    triggered = 0
    reverse = bool(phase and settings.workloads.interference.mode == "short_during_long")
    workers = 1 if reverse and phase == "baseline" else point["level"] - 1 if phase else point["level"]
    scenario = point["id"] + ("." + phase if phase else "")
    run.start_condition(target.name, scenario, planned=None, planned_kind="duration")
    intent = ScheduleObservation(
        run.observations[target.name].setdefault("schedule_transitions", []),
        start=begin, origin=run.start, stage_id=scenario, check_id="load",
        kind="concurrency", label=point_label(point) + (f" · {phase}" if phase else ""),
        pattern=point["pattern"],
        concurrency=workers + (phase == "probe") if reverse else point["level"] - (phase == "control"),
    )

    def ended():
        nonlocal reason, cutoff, sending_cutoff, extended
        if failure is not None:
            return True
        now = clock.monotonic()
        if now >= sending_cutoff:
            if extendable and not extended and dispatched < minimum and now >= end:
                extension_cap = end + math.ceil((minimum - dispatched) / workers) * settings.request_timeout_seconds
                sending_cutoff = min(run.deadline, extension_cap)
                extended = sending_cutoff > end
            else:
                if extended and dispatched < minimum:
                    reason = ("extension limit reached" if sending_cutoff < run.deadline
                              else run.condition_reason(target.name))
                    cutoff = sending_cutoff
                return True
        if not run.allowed(target.name):
            reason = run.condition_reason(target.name)
        elif point.get("request_allowance") is not None and run.budget_counts[target.name] - point["budget_start"] >= point["request_allowance"]:
            reason = "point request allowance used"
        else:
            return False
        cutoff = clock.monotonic() if cutoff is None else cutoff
        return True

    def trigger_ready():
        return len(active) == point["level"] - 1 and all(
            not getattr(p, "finished", False) and (
                p.first if settings.workloads.interference.trigger == "streaming_started" else p.chunks >= 5
            ) for p in active.values()
        )

    def request_started():
        nonlocal dispatched, sending_cutoff
        dispatched += 1
        if extended and dispatched >= minimum:
            sending_cutoff = min(clock.monotonic(), run.deadline)
            changed.set()

    async def send(shape, role, progress=None, index=None):
        while not ended():
            async with run.slot(False, min(sending_cutoff, run.deadline), target.name) as admitted:
                if not admitted:
                    continue  # A slot wait may have used the original cutoff.
                if ended():
                    return None
                probe_request = role == "probe" or reverse and phase == "probe" and role == "short_stream"
                if probe_request and not trigger_ready():
                    return None
                spec = build_spec(run, settings, point, shape, calibration, role=role, phase=phase)
                if spec is None:
                    return None
                admission_deadline = min(sending_cutoff, run.deadline)
                def eligible():
                    return not ended() and (not probe_request or trigger_ready())

                guarded = dict(admission_deadline=admission_deadline, prepared_admission=True,
                               admission_check=eligible, on_start=request_started)
                if reverse:
                    def phase_started():
                        request_started()
                        if index is not None and phase == "probe":
                            active[index] = progress
                            changed.set()

                    guarded.update(on_start=phase_started)
                try:
                    record = await run.request(target, client, spec, event=progress, slot_reserved=True, **guarded)
                except asyncio.CancelledError as exc:
                    record = getattr(exc, "giraffe_record", None)
                    if record is not None:
                        records.append(record)
                    raise
                if record is not None:
                    records.append(record)
                elif clock.monotonic() >= admission_deadline and not ended() and sending_cutoff > admission_deadline:
                    continue  # The minimum-sample extension opened a new sending interval.
                return record
        return None

    async def worker(index):
        while not ended():
            progress = (_LongOutputProgress(changed) if reverse else OutputProgress(changed)) if phase else None
            if reverse:
                shape = "short_long" if phase == "probe" else "short_short"
            elif phase:
                active[index] = progress
                shape = "short_short"
            elif point["type"] == "mixed":
                weights = settings.workloads.mixed.weights()
                shape = rng.choices(list(weights), weights=list(weights.values()))[0]
            else:
                shape = point["shape"]
            try:
                role = "long_stream" if reverse and phase == "probe" else "short_stream" if phase else "request"
                record = await send(shape, role, progress, index)
            finally:
                active.pop(index, None)
                changed.set()
            if record is None:
                break
            await asyncio.sleep(0)

    async def probe():
        nonlocal triggered
        if reverse:
            sources = getattr(run, "pack_specs", []) or getattr(run, "load_custom_specs", [])
            if sources and not _saved_shape_sources(run, settings, point, "short_short", sources):
                return
        while not ended():
            changed.clear()
            if trigger_ready():
                sent = await send("short_short" if reverse else "long_short", "short_stream" if reverse else "probe")
                triggered += sent is not None
                await asyncio.sleep(0)
                continue  # One probe slot alongside the N-1 background streams.
            try:
                await asyncio.wait_for(
                    changed.wait(), max(0.0001, min(sending_cutoff, run.deadline) - clock.monotonic())
                )
            except TimeoutError:
                return

    tasks = [
        asyncio.create_task(worker(i))
        for i in range(workers)
    ]
    if phase == "probe":
        tasks.append(asyncio.create_task(probe()))

    def worker_finished(task):
        nonlocal failure
        if not task.cancelled():
            error = task.exception()
            if failure is None and error is not None:
                failure = error
        changed.set()

    for task in tasks:
        task.add_done_callback(worker_finished)
    cancelled = None
    sending_end = None
    try:
        # Do not await workers directly: requests may outlive the sending window.
        while not ended():
            changed.clear()
            try:
                await asyncio.wait_for(
                    changed.wait(), min(0.02, max(0.0001, sending_cutoff - clock.monotonic()))
                )
            except TimeoutError:
                pass
        if failure is not None:
            raise failure
        sending_end = min(sending_cutoff, cutoff if cutoff is not None else clock.monotonic())
        intent.begin_drain(sending_end)
        finish_end = run.deadline
        while any(not t.done() for t in tasks) and clock.monotonic() < finish_end:
            if failure is not None:
                raise failure
            stop = run.stop_reason(target.name)
            if stop and stop != states.STOP_REQUEST_BUDGET:
                reason = stop
                break
            await asyncio.wait(tasks, timeout=min(0.02, max(0, finish_end - clock.monotonic())),
                               return_when=asyncio.FIRST_EXCEPTION)
    except asyncio.CancelledError as exc:
        if sending_end is None:
            sending_end = min(sending_cutoff, clock.monotonic())
        reason = run.stop_reason(target.name) or "execution cancelled"
        cancelled = exc
    except Exception as exc:
        if failure is None:
            failure = exc
    finally:
        if sending_end is None:
            sending_end = min(sending_cutoff, clock.monotonic())
        intent.begin_drain(sending_end)
        for task in tasks:
            if not task.done():
                task.cancel()
        cleanup = asyncio.gather(*tasks, return_exceptions=True)
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as exc:
                cancelled = exc
                reason = run.stop_reason(target.name) or "execution cancelled"
        # gather can already be complete before task callbacks get another
        # loop turn, notably when the final offers exhaust the request budget.
        for outcome in cleanup.result():
            if failure is None and isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
                failure = outcome
        finished_at = clock.monotonic()
        intent.finish(finished_at)
    if failure is not None:
        reason = "internal load worker error"
        point.update(not_run=False, execution_error=(
            f"Internal error in Giraffe ({type(failure).__name__}); see the Giraffe log."))
        # request() retains terminal evidence before rethrowing an internal
        # failure; include those records even though send() did not return.
        records = [record for record in run.records if record.target == target.name
                   and record.scenario == scenario]
    # Transport cancellation provenance includes designed stops as well as run stops.
    if any(r.status == "cancelled" for r in records) and reason in {
        None, "time limit reached", states.STOP_MAX_DURATION
    }:
        reason = "overall run deadline reached"
    for record in records:
        if record.status == "cancelled":
            if record.termination_reason not in AUTHORITATIVE_TERMINATION_REASONS:
                record.error, record.error_code, record.exception_class = (
                    reason or "overall run deadline reached", rc.LOAD_STAGE_CANCELLED, None)
            record.load_point["cancellation_reason"] = record.error
    if extended and sending_end > end:
        point["window_extension"] = {
            "configured_seconds": settings.schedule.duration_seconds,
            "sending_seconds": sending_end - begin,
            "reason": "min_valid_responses",
        }
        note = (f"Sending continued {sending_end - end:.1f} s past the "
                f"{settings.schedule.duration_seconds:g} s window so {minimum} requests could start.")
        if dispatched < minimum and reason:
            note += f" It stopped early: {reason}."
        point["window_extension_note"] = note
    window = {
        "phase": phase,
        "sending_start_ms": (begin - run.start) * 1000,
        "sending_end_ms": (sending_end - run.start) * 1000,
        "delivered_window_seconds": max(0, sending_end - begin),
        "observation_seconds": finished_at - begin,
        "drain_seconds": max(0, finished_at - sending_end),
        "cut_short": sending_end + 1e-6 < end or (extended and dispatched < minimum),
        "window_reason": reason,
        "triggered": triggered,
        "request_ids": [r.id for r in records],
    }
    run.finish_condition(target.name, scenario, reason=reason)
    windows = point.setdefault("measurement_windows", [])
    windows.append(window)
    if phase is None:
        point.update(window)
    else:
        point.update(
            sending_start_ms=windows[0]["sending_start_ms"],
            sending_end_ms=windows[-1]["sending_end_ms"],
            delivered_window_seconds=sum(w["delivered_window_seconds"] for w in windows),
            observation_seconds=sum(w["observation_seconds"] for w in windows),
            drain_seconds=sum(w["drain_seconds"] for w in windows),
            cut_short=any(w["cut_short"] for w in windows),
            window_reason=reason,
        )
    if failure is not None:
        raise failure
    if cancelled:
        raise cancelled
    return records, window


async def arrival_window(run, target, client, settings, point, calibration):
    offers, overflow = planned_arrivals(settings, point)
    point["offers"] = offers
    begin = clock.monotonic()
    traffic = TrafficConfig(
        duration_seconds=settings.schedule.duration_seconds,
        rates=[point["rate"] or 1],
        arrival="poisson" if point["pattern"] == "poisson" else "steady",
        max_in_flight=admission_limit(run.config, settings),
        drain_timeout_seconds=None,
        seed=settings.patterns.poisson.seed,
        scheduler_lag_tolerance_ms=SCHEDULER_LAG_MS,
    )

    async def send(spec, finalize_record):
        return await run.request(target, client, spec, slot_reserved=True, budget_reserved=True,
                                 finalize_record=finalize_record)

    def offer_spec(index):
        offer = offers[index]
        spec = build_spec(run, settings, point, offer["shape"], calibration)
        spec.load_point.update(origin=offer["origin"], burst_index=offer["burst_index"])
        return spec

    def stop():
        why = run.stop_reason(target.name)
        return None if why == states.STOP_REQUEST_BUDGET else why

    run.start_condition(target.name, point["id"], planned=len(offers))
    evidence = await run_stage(
        traffic=traffic,
        rate_rps=point["rate"] or 1,
        stage_index=0,
        execute=send,
        reserve_offer=lambda: (point.get("request_allowance") is None or run.budget_counts[target.name] - point["budget_start"] < point["request_allowance"]) and run.reserve_offer(target.name),
        try_acquire=run.try_acquire_slot,
        release=run.release_slot,
        stop_reason=stop,
        deadline=run.deadline,
        schedule_override=[(o["offset_seconds"], o["shape"]) for o in offers],
        spec_factory=offer_spec,
        check_id="load",
        scenario=point["id"],
        run_start=run.start,
        on_drop=lambda: run.drop_offer(target.name, point["id"]),
        schedule_observations=run.observations[target.name].setdefault("schedule_transitions", []),
        schedule_stage_id=point["id"],
        schedule_label=point_label(point),
        schedule_pattern=point["pattern"],
    )
    begin = evidence.started_monotonic
    for index, (offer, outcome) in enumerate(zip(offers, evidence.outcomes)):
        offer["outcome"] = outcome
        offer["scheduler_lag_ms"] = evidence.offer_lags_ms[index]
    for index, record in evidence.records:
        offers[index]["request_id"] = record.id
        offers[index]["dispatch_delay_ms"] = record.dispatch_lag_ms
    point.update(
        schedule_overflow=overflow,
        admission_limit=traffic.max_in_flight,
        window_reason="; ".join(evidence.reasons) or None,
        cut_short=evidence.interrupted,
        sending_start_ms=(begin - run.start) * 1000,
        sending_end_ms=(begin - run.start + evidence.sending_seconds) * 1000,
        delivered_window_seconds=evidence.sending_seconds,
        observation_seconds=evidence.observation_seconds,
        drain_seconds=max(0, evidence.observation_seconds - evidence.sending_seconds),
    )
    run.finish_condition(target.name, point["id"], reason=point["window_reason"])
    return [r for _, r in evidence.records]


def _short_work_comparison(baseline, probes, short_output_cap):
    """A changed question mix or generation length cannot establish interference."""
    if any(row.output_tokens is None or row.output_tokens > short_output_cap
           for rows in (baseline, probes) for row in rows):
        return "Matched short work is not comparable: short answers need reported output at or below the Short output cap."
    cohorts = []
    for rows in (baseline, probes):
        grouped = {}
        for row in rows:
            identity = (row.fixture_id, row.requested_max_tokens, row.requested_input_tokens,
                        row.stream, row.workload.get("case_id"))
            grouped.setdefault(identity, []).append(row)
        cohorts.append(grouped)
    if not baseline or not probes or set(cohorts[0]) != set(cohorts[1]):
        return "Matched short work is not comparable: questions or requested budgets differ."
    for identity in cohorts[0]:
        groups = [cohort[identity] for cohort in cohorts]
        if abs(len(groups[0]) / len(baseline) - len(groups[1]) / len(probes)) > .1:
            return "Matched short work is not comparable: question shares differ by more than 10%."
        fields = ["input_tokens", "output_tokens"]
        if any(row.completion_tokens is not None for group in groups for row in group):
            fields.append("completion_tokens")
        if any(row.cached_prompt_tokens is not None for group in groups for row in group):
            fields.append("cached_prompt_tokens")
        for field in fields:
            values = [[getattr(row, field) for row in group] for group in groups]
            if any(value is None for cohort in values for value in cohort):
                return "Matched short work is not comparable: actual token lengths are missing."
            for quantile in (.5, .95):
                a, b = (percentile(cohort, quantile) for cohort in values)
                if max(a, b) > min(a, b) * 1.1:
                    return "Matched short work is not comparable: actual token lengths differ by more than 10%."
    return None


def interference_measurements(records, windows, delay_windows=(), *, mode="long_input_during_short", short_output_cap=0):
    """Match only short streams overlapping the actual long-request prefill.

    Baseline uses the same relative interval in its independent full window.
    This reuses #48's answer-window matching, rather than diluting with all shorts.
    """
    delays = _delays(delay_windows)
    reverse = mode == "short_during_long"
    baseline = next((w for w in windows if w["phase"] == "baseline"), {})
    probe_window = next((w for w in windows if w["phase"] == "probe"), {})
    # Matching needs both time origins. A stop can leave a window with no requests at all.
    measured = all(w.get("sending_start_ms") is not None and not (w.get("cut_short") and not w["request_ids"])
                   for w in (baseline, probe_window))
    probes = [r for r in records if r.load_point.get("role") == ("long_stream" if reverse else "probe")]
    shorts = [
        r
        for r in records
        if r.load_point.get("role") == "short_stream"
        and request_outcome(r) == "ok"
        and (reverse or r.answer_chunks >= 2)
    ]
    matched = {"baseline": [], "probe": []}
    intervals = []
    for probe in probes if measured else ():
        if reverse:
            window = answer_window(probe)
            if (not window or probe.stream is not True or probe.answer_chunks < 2
                    or request_outcome(probe) != "ok"
                    or probe.output_tokens is None or probe.output_tokens <= short_output_cap):
                continue
            a, b = window
        else:
            if probe.timing_start_ms is None or probe.first_output_ms is None:
                continue
            a, b = probe.timing_start_ms, probe.timing_start_ms + probe.first_output_ms
        offset = baseline["sending_start_ms"] - probe_window["sending_start_ms"]
        intervals.append({"probe_ms": [a, b], "baseline_ms": [a + offset, b + offset]})
        for phase, shift in (("probe", 0), ("baseline", offset)):
            for r in shorts:
                window = answer_window(r)
                if reverse:
                    # Dispatch during an active long answer is the exposure. A
                    # serialized server may produce no short output until later.
                    exposed = (r.dispatch_ms is not None and a + shift - 1e-6 <= r.dispatch_ms < b + shift
                               and not any(start <= r.dispatch_ms < end for start, end in delays.windows))
                else:
                    exposed = window and _overlap(window, (a + shift, b + shift), delays)
                if (
                    r.load_point.get("phase") == phase
                    and exposed
                ):
                    if r not in matched[phase]:
                        matched[phase].append(r)
    result = {}
    for phase, rows in matched.items():
        result[phase] = {
            "matched_count": len(rows) if measured else None,
            "request_ids": [r.id for r in rows],
            "completion_median_ms": median([r.elapsed_ms for r in rows]) if rows else None,
            "first_answer_median_ms": median([r.first_output_ms for r in rows if r.first_output_ms is not None]),
            "longest_stream_pause_ms": max(
                (r.max_stream_gap_ms for r in rows if r.max_stream_gap_ms is not None), default=None
            ),
        }
    a, b = result["baseline"]["completion_median_ms"], result["probe"]["completion_median_ms"]
    pauses = [result[k]["longest_stream_pause_ms"] for k in ("baseline", "probe")]
    valid_shorts = [r for r in records if r.load_point.get("role") == "short_stream" and request_outcome(r) == "ok"]
    buffered = sum(r.answer_chunks < 2 for r in valid_shorts)
    result.update(
        mode=mode,
        buffered_stream=bool(valid_shorts) and buffered > len(valid_shorts) / 2,
        buffered_short_streams=buffered,
        valid_short_streams=len(valid_shorts),
        slowdown=b / a if a and b is not None else None,
        matched_measurement_windows=intervals,
        actual_overlap_request_ids=result["probe"]["request_ids"],
        extra_pause_ms=pauses[1] - pauses[0] if all(v is not None for v in pauses) else None,
        triggered=probe_window.get("triggered", 0),
        comparison_metric="short-answer completion time",
    )
    first = result["baseline"]["first_answer_median_ms"]
    later = result["probe"]["first_answer_median_ms"]
    result["first_answer_slowdown"] = later / first if first and later is not None else None
    if reverse:
        result["comparison_metric"] = "short-answer completion and first-answer time after dispatch during a long answer"
        work_reason = _short_work_comparison(matched["baseline"], matched["probe"], short_output_cap)
        result["work_comparison"] = {"qualified": work_reason is None, "reason": work_reason,
                                     "tolerance_percent": 10}
        result["long_output_coverage"] = {
            "required_more_than_tokens": short_output_cap,
            "actual_output_tokens": _distribution([r.output_tokens for r in probes if r.output_tokens is not None]),
            "unknown_output_count": sum(r.output_tokens is None for r in probes),
            "background_request_count": len(probes),
            "qualified_request_ids": [r.id for r in probes if r.stream is True and request_outcome(r) == "ok"
                                      and r.answer_chunks >= 2 and answer_window(r) is not None
                                      and r.output_tokens is not None and r.output_tokens > short_output_cap],
        }
    return result


def _refused_miss(record) -> bool:
    return record.score is False and record.refused and not record.forbidden_matches


@dataclass(frozen=True)
class _PointTiming:
    health: dict | None
    threshold_ms: float
    legacy_max_lag_ms: float

    def quality(self, records, metrics):
        return qualify(records, self.health, self.threshold_ms, metrics,
                       legacy_max_lag_ms=self.legacy_max_lag_ms)


def _capture_point_timing(run, target):
    health = getattr(run, "timing_health", None)
    return _PointTiming(
        health.snapshot() if health is not None else None,
        threshold([r for r in run.records if r.target == target.name]),
        run.max_lag_ms,
    )


def measurements(run, target, settings, point, records, shape):
    """Capture run inputs for a single shape's measurements."""
    pack_specs = getattr(run, "pack_specs", [])
    return _measurements(
        settings, point, records, shape,
        timing=_capture_point_timing(run, target), delays=scheduling_delay_windows(run),
        eligible_pack_specs=_saved_shape_sources(run, settings, point, shape, pack_specs) if pack_specs else None,
        has_saved_questions=bool(pack_specs or getattr(run, "load_custom_specs", [])),
    )


def _measurements(settings, point, records, shape, *, timing, delays, eligible_pack_specs, has_saved_questions):
    from giraffe.traffic import _timing

    criteria = settings.pass_criteria
    limits = criteria.timing_limits()
    rows = [r for r in records if r.load_point.get("shape") == shape]
    outcomes = count_outcomes(rows)
    valid = [r for r in rows if request_outcome(r) == "ok"]
    # Completed throughput retains every completed transport, including excluded budgets.
    completed = [r for r in rows if r.status == "completed"]
    failed = [
        r
        for r in rows
        if request_outcome(r) in {"failed", "invalid"}
    ]
    timed_out = [r for r in rows if request_outcome(r) == "timeout"]
    # Any cancellation makes load evidence inconclusive, including intentional stops.
    cancelled = [r for r in rows if r.status == "cancelled"]
    scored = [r for r in valid if r.score is not None]
    forbidden = Counter(r.fixture_id for r in scored if r.forbidden_matches)
    offers = [o for o in point.get("offers", []) if o["shape"] == shape]
    # Offer fold: dispatching counts as not_offered; drop counts stay separate.
    local = sum(o.get("outcome") == states.OFFER_DROPPED_LOCAL for o in offers)
    late = sum(o.get("outcome") == states.OFFER_DROPPED_LATE for o in offers)
    not_offered = sum(o.get("outcome") in {states.OFFER_NOT_OFFERED, states.OFFER_DISPATCHING} for o in offers)
    arrival = point["pattern"] not in {"concurrent", "interference"}
    unfinished = [r for r in rows if request_outcome(r) in {"timeout", "failed"}]
    quality = timing.quality([*valid, *unfinished], configured_metrics(limits))
    qualified = qualified_violations(valid, limits, quality, arrival=arrival)
    raw = (
        [r.id for r in valid if _timing(r, limits)[0]]
        if arrival
        else timing_violations(valid, limits)
    )
    unfinished_timing = [
        r.model_copy(
            update={
                "elapsed_ms": r.arrival_elapsed_ms
                if r.arrival_elapsed_ms is not None
                else r.elapsed_ms,
                "first_output_ms": r.arrival_first_output_ms,
            }
        )
        if arrival
        else r
        for r in unfinished
    ]
    raw += timing_violations(unfinished_timing, limits, unfinished=True)
    qualified += qualified_violations(unfinished_timing, limits, quality, unfinished=True)
    missing = missing_timing(valid, limits)
    if arrival:
        missing += ["arrival_timing"] if any(_timing(r, limits)[1] for r in valid) else []
    durations = [r.arrival_elapsed_ms if arrival else r.elapsed_ms for r in valid]
    first = [r.arrival_first_output_ms if arrival else r.first_output_ms for r in valid]
    # Throughput includes finish-allowance completions in numerator AND elapsed
    # observation time in denominator. Sending-only throughput is also explicit.
    observation = point.get("observation_seconds", 0)
    sending = point.get("delivered_window_seconds", 0)
    finish_count = sum(
        r.completed_ms is not None
        and r.completed_ms
        > (point.get("sending_end_ms") if point.get("sending_end_ms") is not None else math.inf)
        for r in completed
    )
    tokens = [r.output_tokens for r in completed]
    good = [
        r
        for r in valid
        if r.score is True
        and r.id not in raw
        and not (_timing(r, limits)[1] if arrival else missing_timing([r], limits))
    ]
    a, b = shape.split("_")
    target_tokens, cap = (
        getattr(settings.profile, a).input_tokens,
        getattr(settings.profile, b).output_tokens,
    )
    lengths = {
        "input_target": target_tokens,
        "output_cap": cap,
        "input_tokens": _distribution([r.input_tokens for r in rows if r.input_tokens is not None]),
        "output_tokens": _distribution(
            [r.output_tokens for r in rows if r.output_tokens is not None]
        ),
        "unknown_input_count": sum(r.input_tokens is None for r in rows),
        "unknown_output_count": sum(r.output_tokens is None for r in rows),
        "input_shortfall_tokens": [
            max(0, target_tokens - r.input_tokens) if r.input_tokens is not None else None
            for r in rows
        ],
        "input_method": "endpoint-reported prompt tokens; unknown when absent",
        "output_method": "endpoint-reported completion tokens; unknown when absent",
        "generation_speed_method": "client-observed estimate after first answer read; tokens apportioned by answer characters",
    }
    denominator = outcomes["evaluated"]
    group = {
        k: point[k]
        for k in ("id", "type", "workload", "pattern", "level", "rate", "bursts")
    }
    average, peak = inflight(rows, point.get("sending_start_ms"), point.get("sending_end_ms"))
    group.update(
        client_mean_inflight=average,
        client_peak_inflight=peak,
        server_evidenced_concurrency=peak_evidenced_concurrency(
            rows, delays
        ),
        requested_share_percent=settings.workloads.mixed.weights()[shape]
        if point["type"] == "mixed"
        else 100,
        observed_request_share_percent=len(rows) / len(records) * 100 if records else None,
    )
    group.update(
        id=point["id"] + "." + shape,
        point_id=point["id"],
        shape=shape,
        requested=scheduled_count(settings, point) if point["type"] != "mixed" else None,
        scheduled=len(offers) if arrival else len(rows),
        dispatched=dispatched_count(rows),
        # Local preparation failures were recorded but never sent, so
        # scheduled == dispatched + not_sent still holds.
        not_sent=local + late + not_offered + outcomes["not_dispatched"],
        local_drops=local,
        late_arrivals=late,
        not_offered=not_offered,
        completed=len(completed),
        valid=len(valid),
        reasoning_budget_exhausted=outcomes["budget_exhausted"],
        intentional_stop=outcomes["intentional_stop"],
        not_dispatched=outcomes["not_dispatched"],
        outcome_counts=outcomes,
        failed=len(failed),
        timed_out=len(timed_out),
        cancelled=len(cancelled),
        error_denominator=denominator,
        error_denominator_description="OK responses plus invalid completions, failures and timeouts; intentional stops, cancellations, exhausted reasoning budgets, preparation failures and unsent offers are excluded.",
        error_percent=outcomes["error_rate"] * 100 if outcomes["error_rate"] is not None else None,
        scored=len(scored),
        correct=sum(r.score is True for r in scored),
        # A must_not_contain hit is a forbidden-text failure even when the reply was also a refusal.
        refused=sum(_refused_miss(r) for r in scored),
        # Per-fixture scoring evidence, used to attribute wrong answers whatever the condition's status.
        fixtures=[{"fixture": f, "scored": sum(r.fixture_id == f for r in scored),
                   "wrong": sum(r.fixture_id == f and r.score is False for r in scored),
                   "refused": sum(r.fixture_id == f and _refused_miss(r) for r in scored),
                   **({"forbidden": forbidden[f]} if forbidden[f] else {})}
                  for f in sorted({r.fixture_id for r in scored}, key=lambda f: (f is None, str(f)))],
        unscored=len(valid) - len(scored),
        correct_percent=sum(r.score is True for r in scored) / len(scored) * 100
        if scored
        else None,
        required=criteria.min_valid_responses,
        first_answer_p50_ms=percentile([v for v in first if v is not None], 0.5),
        first_answer_p95_ms=percentile([v for v in first if v is not None], 0.95),
        completion_p50_ms=percentile([v for v in durations if v is not None], 0.5),
        completion_p95_ms=percentile([v for v in durations if v is not None], 0.95),
        longest_stream_pause_ms=max(
            (r.max_stream_gap_ms for r in valid if r.max_stream_gap_ms is not None), default=None
        ),
        generation_tokens_per_second=_distribution(
            [
                r.generation_tokens_per_second
                for r in valid
                if r.generation_tokens_per_second is not None
            ]
        ),
        timing_clock="planned arrival (includes dispatch delay)" if arrival else "dispatch",
        dispatch_delay_ms=_distribution(
            [r.dispatch_lag_ms for r in rows if r.dispatch_lag_ms is not None]
        ),
        timing_quality=quality,
        timing_violations=qualified,
        unattributed_timing_violations=list(set(raw) - set(qualified)),
        missing_timing=sorted(set(missing)),
        lengths=lengths,
        input_qualification=input_qualification(settings, a, rows, floors=point.get("input_class_floors", {}).get("short_answer" if b == "short" else "long_output")),
        completed_during_finish=finish_count,
        throughput_window_seconds=observation,
        sending_window_seconds=sending,
        throughput_description="Completions after sending stops are included; throughput uses sending plus actual drain time, excluding cancelled work.",
        completed_requests_per_second=len(completed) / observation if observation else None,
        aggregate_output_tokens_per_second=sum(tokens) / observation
        if observation and tokens and all(n is not None for n in tokens)
        else None,
        completed_in_sending_window=len(completed) - finish_count,
        correct_work_meeting_limits=len(good),
        correct_work_per_second=len(good) / observation if observation else None,
        request_ids=[r.id for r in rows],
    )
    if eligible_pack_specs is not None:
        group["case_coverage"] = {
            spec.workload["case_id"]: sum(
                r.workload.get("case_id") == spec.workload["case_id"] and r.score is not None
                for r in valid
            )
            for spec in eligible_pack_specs
        }
    if has_saved_questions:
        group["cache_warmup"] = _cache_warmup(valid, arrival)
        group["saved_question_budgets"] = []
        seen = set()
        for record in rows:
            if record.requested_max_tokens == cap:
                continue
            key = (record.workload.get("case_id", record.fixture_id), record.requested_max_tokens)
            if key in seen:
                continue
            seen.add(key)
            group["saved_question_budgets"].append({
                "case_id": key[0], "profile_cap": cap, "sent_cap": record.requested_max_tokens,
                "note": f"Saved question budget {record.requested_max_tokens} tokens used instead of profile {b.title()} output cap {cap}",
            })
    if point["type"] == "stress":
        threshold = stress_output_floor(settings) if b == "long" else None
        group["coverage"] = {
            "threshold_tokens": threshold,
            "profile_output_cap": settings.profile.long.output_tokens,
            "min_output_percent": settings.workloads.stress.min_output_percent,
            "sent_budgets": sorted({r.requested_max_tokens for r in rows}),
            "output_covered": sum(
                r.output_tokens is not None and r.output_tokens >= threshold for r in valid
            )
            if b == "long"
            else None,
            "input_verified": sum(
                r.input_tokens is not None
                and abs(r.input_tokens - target_tokens) <= target_tokens * settings.input_token_tolerance
                for r in valid
            ),
            "required": criteria.min_valid_responses,
        }
    return group


CACHE_WARMUP_METHOD = (
    "Early = the first half of this group's valid responses by dispatch time; later = the "
    "second half. Halves can overlap in time under concurrency. First-answer times use the "
    "same clock as the Response timing table. A high early-half cached share means prompts "
    "were already cached early in this load test, from earlier passes or from earlier sends "
    "in this test. Cached input share = reported cached prompt tokens / prompt tokens on "
    "valid responses that report both. Some servers omit cached tokens on a cache miss; a "
    "share marked partial covers only the responses that report them."
)


def _cached_share(records):
    """Return (share, reported) over records reporting both cached and prompt tokens."""
    usable = [
        r for r in records
        if r.cached_prompt_tokens is not None and r.input_tokens is not None
        and 0 <= r.cached_prompt_tokens <= r.input_tokens
    ]
    total = sum(r.input_tokens for r in usable)
    share = sum(r.cached_prompt_tokens for r in usable) / total if total else None
    return share, len(usable)


def _cache_warmup(valid, arrival):
    """Split a saved-prompt group's valid responses into early and later halves."""
    order = sorted(
        range(len(valid)),
        key=lambda i: (valid[i].dispatch_ms is None, valid[i].dispatch_ms or 0, i),
    )
    ordered = [valid[i] for i in order]
    half = math.ceil(len(ordered) / 2)

    def summary(records):
        first = [
            r.arrival_first_output_ms if arrival else r.first_output_ms for r in records
        ]
        first = [v for v in first if v is not None]
        share, reported = _cached_share(records)
        return {
            "requests": len(records),
            "first_answer_p50_ms": percentile(first, 0.5),
            "first_answer_p95_ms": percentile(first, 0.95),
            "cached_input_share": share,
            "cache_reported": reported,
        }

    share, reported = _cached_share(valid)
    return {
        "early": summary(ordered[:half]),
        "later": summary(ordered[half:]),
        "cached_input_share": share,
        "cache_reported": reported,
        "valid": len(valid),
        "method": CACHE_WARMUP_METHOD,
    }


def score_group(settings, point, group, records):
    scored, _ = _score_group(settings, point, group, records)
    return scored


def _score_group(settings, point, group, records, *, endpoint_abort=None):
    c = settings.pass_criteria
    rows = [r for r in records if r.load_point.get("shape") == group["shape"]]
    local_failure = preparation_failure_reason(rows)

    def result(status, code, reason, **params):
        if local_failure and status == "pass":
            status, code, reason = "inconclusive", "not_dispatched", local_failure
        group.update(status=status, reason_code=code, reason=reason)
        return group, params

    if point.get("blocked"):
        return result("blocked", "context_exceeded", point["blocked"])
    if point.get("execution_error"):
        return result("blocked", "internal_error", point["execution_error"])
    if point.get("calibration_failure"):
        return result("fail", "calibration_failed", point["calibration_failure"])
    if group["error_percent"] is not None and group["error_percent"] > c.max_error_percent:
        return result("fail", "error_rate", "Endpoint errors/timeouts exceed Errors allowed (%).")
    if any(
        r.completion_tokens is not None
        and r.requested_max_tokens
        and r.completion_tokens > r.requested_max_tokens
        for r in rows
    ):
        return result("fail", "output_cap", "Endpoint exceeded the requested output cap.")
    if group["correct_percent"] is not None and group["correct_percent"] < c.min_correct_percent:
        return result(
            "fail",
            "correctness",
            "Correct answers among scored completions are below the requirement; missing judgments remain unknown.",
        )
    if group["timing_violations"]:
        return result(
            "fail", "timing", "A response exceeded a per-response timing or generation-speed limit."
        )
    if group["unattributed_timing_violations"]:
        return result(
            "inconclusive",
            "client_delay",
            "Client scheduling delay overlapped a response limit violation.",
        )
    if point.get("cut_short"):
        # The abort text names the target, so a target called "budget-gpu" must not read as a budget stop.
        stop_text = point.get("window_reason") or ""
        if endpoint_abort:
            stop_text = stop_text.replace(endpoint_abort, "")
        return result(
            "inconclusive",
            window_cause(stop_text),
            "Test truncated: " + (point.get("window_reason") or "run limit"),
        )
    if point.get("schedule_overflow") or group["not_sent"] > group.get("not_dispatched", 0):
        return result(
            "inconclusive",
            "incomplete_delivery",
            "Scheduled requests were not sent; local drops/lateness are client delivery evidence, not endpoint errors.",
            not_sent=group["not_sent"], local_drops=group["local_drops"],
            late_arrivals=group["late_arrivals"], not_offered=group["not_offered"],
        )
    if group["cancelled"]:
        return result(
            "inconclusive",
            "cancelled",
            "Unfinished requests were cancelled by the run deadline or Stop.",
        )
    if point.get("input_not_calibrated"):
        return result("inconclusive", "input_not_calibrated", point.get("preparation_reason") or "Local input preparation was unavailable.")
    if group["valid"] < c.min_valid_responses:
        return result(
            "inconclusive",
            "insufficient_responses",
            "Too few valid responses in this result group.",
        )
    if c.min_correct_percent > 0 and (group["scored"] < c.min_valid_responses or group["unscored"]):
        return result(
            "inconclusive",
            "missing_judgments",
            "Insufficient scored responses or missing judgments.",
        )
    if group.get("case_coverage") and any(count == 0 for count in group["case_coverage"].values()):
        return result(
            "inconclusive",
            "missing_case_coverage",
            "An active saved question lacks scored evidence in this result group.",
            count=sum(count == 0 for count in group["case_coverage"].values()),
        )
    if group["missing_timing"]:
        return result(
            "inconclusive",
            "missing_timing",
            "Required response timing/speed measurements are missing.",
        )
    if group["shape"].startswith("long_") and any(r.input_tokens and r.cached_prompt_tokens is not None and r.cached_prompt_tokens > r.input_tokens / 2 for r in rows):
        return result("inconclusive", "cached_input", "More than half the long input was cached.")
    coverage = group.get("coverage")
    if coverage and coverage["threshold_tokens"] is not None:
        insufficient = [budget for budget in coverage.get("sent_budgets", []) if budget < coverage["threshold_tokens"]]
        if insufficient:
            budget = min(insufficient)
            return result("inconclusive", "insufficient_coverage", stress_budget_reason(settings, budget),
                          coverage_cause="saved_budget", budget=budget, floor=coverage["threshold_tokens"])
    qualification = group.get("input_qualification")
    if qualification and not qualification["qualified"]:
        return result("inconclusive", "input_not_verified", qualification["reason"],
                      input_cause="out_of_class" if qualification["out_of_class"] else "tokens_not_reported",
                      size=qualification["size"], target=qualification["target_tokens"])
    if coverage:
        if group["shape"].startswith("long_") and coverage["input_verified"] < group["valid"]:
            return result(
                "inconclusive", "input_not_verified",
                "Large-input token coverage was not verified for every valid response.",
                input_cause="unverified_share",
            )
        if coverage["output_covered"] is not None and coverage["output_covered"] < group["valid"]:
            return result(
                "inconclusive",
                "insufficient_coverage",
                "An answer ended before the required long-output coverage; length alone is not endpoint failure.",
                coverage_cause="answer_length", floor=coverage["threshold_tokens"],
                covered=coverage["output_covered"], valid=group["valid"],
            )
    if point["pattern"] == "concurrent" and not point.get("load_qualified"):
        return result("inconclusive", "load_not_delivered", delivery_reason(point))
    if (
        point["type"] != "interference"
        and c.max_first_answer_ms is None
        and c.max_completion_ms is None
    ):
        return result(
            "inconclusive",
            "measure_only",
            "Measure only: set a first-answer or completion limit to establish accepted capacity.",
        )
    return result("pass", "criteria_met", "Per-response criteria and result-group evidence met.")


def assess_point(run, target, settings, point, records):
    """Refresh captured point data with scored measurements, without publishing."""
    _assess_point(run, target, settings, point, records)
    return point


def _assess_point(run, target, settings, point, records):
    pack_specs = getattr(run, "pack_specs", [])
    assessed, reason_params = _calculate_point(
        settings, point, records,
        timing=_capture_point_timing(run, target), delays=scheduling_delay_windows(run),
        stream=run.config.stream, concurrency=getattr(run.config, "concurrency", None),
        single_concurrent=_same_shape_single(run, target, point)
        if point["pattern"] == "concurrent" and (point.get("level") or 1) > 1 else None,
        pack_specs_by_shape={
            shape: _saved_shape_sources(run, settings, point, shape, pack_specs)
            for shape in point_shapes(settings, point)
        } if pack_specs else {},
        has_saved_questions=bool(pack_specs or getattr(run, "load_custom_specs", [])),
        endpoint_abort=getattr(run, "endpoint_health", {}).get(target.name, {}).get("abort_reason"),
    )
    point.clear()
    point.update(assessed)
    return reason_params


def _calculate_point(settings, captured, records, *, timing, delays, stream, concurrency,
                     single_concurrent, pack_specs_by_shape, has_saved_questions, endpoint_abort):
    point = dict(captured)
    point.update(
        request_ids=[r.id for r in records],
        dispatched=dispatched_count(records),
        timing_clock="dispatch"
        if point["pattern"] in {"concurrent", "interference"}
        else "planned arrival (includes dispatch delay)",
    )
    average, peak = inflight(records, point.get("sending_start_ms"), point.get("sending_end_ms"))
    evidenced = peak_evidenced_concurrency(records, delays)
    point.update(
        client_mean_inflight=average,
        client_peak_inflight=peak,
        server_evidenced_concurrency=evidenced,
        load_qualified=point["level"] == 1
        or bool(
            stream
            and point["level"] is not None
            and evidenced >= point["level"]
            and average >= 0.9 * point["level"]
        ),
    )
    if point["pattern"] == "concurrent":
        point["delivery_evidence"] = _delivery_evidence(settings, point, records, delays, single_concurrent)
        point["delivery_cause"] = (None if point["load_qualified"] else delivery_cause(
            point, stream, concurrency))
    weights = settings.workloads.mixed.weights() if point["type"] == "mixed" else {}
    point["observed_mix"] = {
        s: {
            "requested_percent": v,
            "dispatched": dispatched_count(r for r in records if r.load_point["shape"] == s),
            "observed_percent": dispatched_count(r for r in records if r.load_point["shape"] == s)
            / dispatched_count(records)
            * 100
            if dispatched_count(records)
            else None,
        }
        for s, v in weights.items()
    }
    scored_groups = [
        _score_group(
            settings, point, _measurements(
                settings, point, records, shape, timing=timing, delays=delays,
                eligible_pack_specs=pack_specs_by_shape.get(shape),
                has_saved_questions=has_saved_questions,
            ), records, endpoint_abort=endpoint_abort,
        )
        for shape in point_shapes(settings, point)
    ]
    point["groups"] = [group for group, _ in scored_groups]
    point["scheduled"] = len(point["offers"]) if "offers" in point else None
    for field in (
        "valid",
        "failed",
        "timed_out",
        "cancelled",
        "reasoning_budget_exhausted",
        "intentional_stop",
        "not_dispatched",
        "local_drops",
        "late_arrivals",
        "not_sent",
    ):
        point[field] = sum(g[field] for g in point["groups"])
    point["outcome_counts"] = count_outcomes(records)
    status = aggregate([g["status"] for g in point["groups"]])
    reason = next((g["reason"] for g in point["groups"] if g["status"] == status), "No evidence.")
    code, reason_params = None, {}
    if point["type"] == "interference":
        reverse = settings.workloads.interference.mode == "short_during_long"
        evidence = interference_measurements(
            records, point.get("measurement_windows", []), delays,
            mode=settings.workloads.interference.mode,
            short_output_cap=settings.profile.short.output_tokens,
        )
        evidence["slowdown_text"], evidence["slowdown_limit_text"] = _completion_slowdown_values(
            evidence["slowdown"], settings.workloads.interference.max_slowdown,
        )
        point["interference"] = evidence
        matched_ids = set(evidence["baseline"]["request_ids"] + evidence["probe"]["request_ids"])
        evidence["timing_quality"] = timing.quality(
            [r for r in records if r.id in matched_ids],
            ("first_output_ms", "latency_ms", "max_stream_gap_ms") if reverse else ("latency_ms", "max_stream_gap_ms"),
        )
        n = settings.pass_criteria.min_valid_responses
        exercised = evidence["triggered"] and all(
            evidence[k]["matched_count"] is not None and evidence[k]["matched_count"] >= n
            for k in ("baseline", "probe")
        )
        window_load = []
        for window in point.get("measurement_windows", []):
            serial_control = reverse and window["phase"] == "baseline"
            role = "long_stream" if reverse and window["phase"] == "probe" else "short_stream"
            shorts = [
                r
                for r in records
                if r.load_point.get("phase") == window["phase"]
                and r.load_point.get("role") == role
                and (not serial_control or request_outcome(r) == "ok"
                     and r.dispatch_ms is not None and r.completed_ms is not None)
            ]
            average, client_peak = inflight(shorts, window["sending_start_ms"], window["sending_end_ms"])
            observed = peak_evidenced_concurrency(shorts, delays)
            window_load.append(
                {
                    "phase": window["phase"],
                    "mean_inflight": average,
                    "client_peak_inflight": client_peak,
                    "evidenced_concurrency": observed,
                    "required_concurrency": 1 if reverse and window["phase"] == "baseline" else point["level"] - 1,
                }
            )
        evidence["background_load" if reverse else "short_stream_load"] = window_load
        evidence["input_qualification"] = {
            phase: input_qualification(settings, "short", [
                r for r in records if r.load_point.get("phase") == phase
                and r.load_point.get("role") == "short_stream"
            ], floors=point.get("input_class_floors", {}).get("short_answer")) for phase in ("baseline", "probe")
        }
        heavy = "long_stream" if reverse else "probe"
        heavy_key = "long_stream" if reverse else "long_probe"
        evidence["input_qualification"][heavy_key] = input_qualification(settings, "short" if reverse else "long", [
            r for r in records if r.load_point.get("role") == heavy
        ], floors=point.get("input_class_floors", {}).get("long_output" if reverse else "short_answer"))
        exercised = (
            exercised
            and len(window_load) == 2
            and all(
                v["mean_inflight"] >= 0.9 * v["required_concurrency"]
                and (v["client_peak_inflight"] == 1 if reverse and v["phase"] == "baseline"
                     else v["evidenced_concurrency"] >= v["required_concurrency"])
                for v in window_load
            )
        )
        if status not in {"fail", "blocked"}:
            if not evidence["input_qualification"][heavy_key]["qualified"]:
                status, reason = "inconclusive", ("Long-answer input not exercised: " if reverse else "long-input probe not exercised: ") + evidence["input_qualification"][heavy_key]["reason"]
                reason_params = dict(causes=["input_not_exercised"])
            elif reverse and (len(evidence["long_output_coverage"]["qualified_request_ids"]) < n
                              or len(evidence["long_output_coverage"]["qualified_request_ids"])
                              != evidence["long_output_coverage"]["background_request_count"]):
                status, reason = "inconclusive", "Long answers need streamed output and reported output longer than the Short output cap."
                reason_params = dict(causes=["long_answers_not_exercised"])
            elif not all(evidence["input_qualification"][phase]["qualified"] for phase in ("baseline", "probe")):
                status, reason = "inconclusive", "Short input not exercised in both short-stream comparison windows."
                reason_params = dict(causes=["input_not_exercised"])
            elif not exercised or evidence["slowdown"] is None:
                status, reason = (
                    "inconclusive",
                    "Trigger or matched overlap was not exercised sufficiently in both full comparison windows.",
                )
                reason_params = dict(causes=["interference_not_exercised"])
            elif reverse and not evidence["work_comparison"]["qualified"]:
                status, reason = "inconclusive", evidence["work_comparison"]["reason"]
                code = "incomparable_short_work"
            elif evidence["slowdown"] > settings.workloads.interference.max_slowdown:
                if evidence["timing_quality"]["affected_request_ids"]:
                    status, reason = (
                        "inconclusive",
                        "Client scheduling delay overlapped the matched short-answer slowdown.",
                    )
                    code = "client_delay"
                else:
                    status, reason = (
                        "fail",
                        "Short-answer completion slowdown exceeded the workload limit.",
                    )
                    code = "interference_slowdown"
                reason_params = dict(slowdown=evidence["slowdown"],
                                     max_slowdown=settings.workloads.interference.max_slowdown)
    local_failure = preparation_failure_reason(records)
    preparation_blocks_pass = bool(local_failure and status == "pass")
    if preparation_blocks_pass:
        status, reason, code = "inconclusive", local_failure, "not_dispatched"
    if code is None:
        # Only use comparison evidence when a result group did not supply the condition's code.
        code, reason_params = next(
            ((group["reason_code"], params) for group, params in scored_groups if group["status"] == status),
            ("comparison", reason_params),
        )
    if point.get("window_extension_note") and not preparation_blocks_pass:
        reason += " " + point["window_extension_note"]
    point.update(status=status, reason=reason, reason_code=code)
    bursts = {o["burst_index"]: [] for o in point.get("offers", []) if o.get("origin") == "burst"}
    for r in records:
        if r.load_point.get("origin") == "burst":
            bursts.setdefault(r.load_point["burst_index"], []).append(r)
    point["burst_delivery"] = []
    for i, observed in bursts.items():
        rows = dispatched_records(observed)
        point["burst_delivery"].append({
            "index": i,
            "scheduled": sum(o.get("burst_index") == i for o in point.get("offers", [])),
            "dispatched": len(rows),
            # Failed preparation produces a record for a started offer. The other unsent offers have no record.
            "not_sent": len(observed) - len(rows) + sum(
                o.get("burst_index") == i
                and o.get("outcome")
                in {states.OFFER_DROPPED_LOCAL, states.OFFER_DROPPED_LATE,
                    states.OFFER_NOT_OFFERED, states.OFFER_DISPATCHING}
                for o in point.get("offers", [])
            ),
            "spread_ms": max(r.dispatch_ms for r in rows) - min(r.dispatch_ms for r in rows)
            if rows and all(r.dispatch_ms is not None for r in rows)
            else None,
            "completion_p50_ms": percentile(
                [r.arrival_elapsed_ms for r in rows if r.arrival_elapsed_ms is not None], 0.5
            ),
        })
    point["response_by_origin"] = {}
    for origin in ("arrival", "burst"):
        observed = [r for r in records if r.load_point.get("origin") == origin]
        if not observed:
            continue
        rows = dispatched_records(observed)
        point["response_by_origin"][origin] = {
            "dispatched": len(rows),
            "completion_p50_ms": percentile(
                [r.arrival_elapsed_ms for r in rows if r.arrival_elapsed_ms is not None], 0.5
            ),
            "failed": count_outcomes(rows)["errors"],
        }
    point.pop("_source_index", None)
    point.pop("budget_start", None)
    return point, reason_params


def publish_point(run, target, point, workload_summary=None):
    # Live cards use aggregate delivery evidence; the complete offered schedule
    # remains in the report rather than being repeated in every progress event.
    payload = {key: value for key, value in point.items() if key != "offers"}
    reason = (point["reason"] if point.get("window_extension") else point.get("window_reason"))
    reason = reason or ("dropped: all request slots busy" if point.get("local_drops") else None) or point["reason"]
    for phase in ("baseline", "probe") if point["type"] == "interference" else (None,):
        scenario = point["id"] + ("." + phase if phase else "")
        run.finish_condition(
            target.name, scenario, reason=reason, load_point_result=payload,
            load_workload_summary=workload_summary if phase != "baseline" else None,
        )


async def execute(run, target, client):
    settings = run.config.load_test
    points = test_points(settings)
    observation = {
        "points": points,
        "plan": load_time_plan(settings),
        "calibrations": [],
        "workload_source": "request_pack"
        if getattr(run, "pack_specs", [])
        else "custom_fixtures"
        if run.config.custom_fixtures
        else "built-in token-target prompts",
        "effective_settings": settings.model_dump(mode="json"),
        "effective_concurrency_ceiling": run.config.concurrency,
        "seed": settings.patterns.poisson.seed,
        "context_windows": {target.name: context_window(target, run.observations[target.name])[0]},
        "context_note": "Unknown endpoint context limits are not inferred from client Context length settings.",
    }
    run.observations[target.name]["load_test"] = observation
    cache = {}
    for point in points:
        for phase in ("baseline", "probe") if point["type"] == "interference" else (None,):
            scenario = point["id"] + ("." + phase if phase else "")
            run.plan_condition(target.name, scenario, planned=None, planned_kind="duration")
    cancellation = None
    reserved_checks = later_reservation(run.config)
    workload_points = _workload_points(points)
    for index, point in enumerate(points):
        cfg = settings
        records = []
        point.update(
            cut_short=False,
            not_run=True,
            delivered_window_seconds=0,
            observation_seconds=0,
            drain_seconds=0,
            window_reason=None,
            sending_start_ms=None,
            sending_end_ms=None,
        )
        shapes = point_shapes(cfg, point)
        context, source = context_window(target, run.observations[target.name])
        if context is not None and any(
            getattr(cfg.profile, s.split("_")[0]).input_tokens
            + getattr(cfg.profile, s.split("_")[1]).output_tokens
            > context
            for s in shapes
        ):
            point["blocked"] = f"Request targets exceed known context window {context} ({source})."
        elif any(v["status"] == "fail" for v in cache.values()):
            point["calibration_failure"] = next(v["reason"] for v in cache.values() if v["status"] == "fail")
        elif run.allowed(target.name) and cancellation is None:
            if not (getattr(run, "pack_specs", []) or getattr(run, "load_custom_specs", [])):
                for shape in shapes:
                    a, b = shape.split("_")
                    key = a, "short_answer" if b == "short" else "long_output"
                    if key not in cache:
                        try:
                            cache[key] = await calibrate(run, target, client, cfg, *key)
                        except asyncio.CancelledError as exc:
                            cancellation = exc
                            point.update(cut_short=True, window_reason=run.stop_reason(target.name) or "execution cancelled")
                            break
                        observation["calibrations"].append(cache[key])
                if any(v["status"] == "fail" for v in cache.values()):
                    point["calibration_failure"] = next(
                        v["reason"] for v in cache.values() if v["status"] == "fail"
                    )
                elif any(v["status"] in {"inconclusive", states.TOKENIZER_CALIBRATION_UNAVAILABLE}
                         for v in cache.values()):
                    point["input_not_calibrated"] = True
                    point["preparation_reason"] = next(
                        v["reason"] for v in cache.values()
                        if v["status"] in {"inconclusive", states.TOKENIZER_CALIBRATION_UNAVAILABLE}
                    )
                point["input_class_floors"] = {
                    variant: {size: value["input_tokens"] for (size, kind), value in cache.items()
                              if kind == variant and value["status"] == states.TOKENIZER_CALIBRATION_CALIBRATED
                              and value.get("token_count_scope") != "builtin_reference"
                              and value["reason_code"] == states.TOKENIZER_CALIBRATION_REASON_MINIMUM_PROMPT_LENGTH
                              and value["input_tokens"] is not None}
                    for variant in ("short_answer", "long_output")
                }
            if cancellation is None and not point.get("calibration_failure") and not point.get("input_not_calibrated"):
                remaining = run.remaining(target.name)
                reserved = reserved_checks + sum(initial_requests(p) for p in points[index + 1:])
                point.update(request_allowance=max(0, remaining - reserved) if remaining is not None else None, reserved_later_requests=reserved, budget_start=run.budget_counts[target.name])
                try:
                    if point["type"] == "interference":
                        for phase in ("baseline", "probe"):
                            rows, window = await concurrent_window(
                                run, target, client, cfg, point, cache, phase=phase
                            )
                            records += rows
                            point["cut_short"] |= window["cut_short"]
                            point["window_reason"] = point["window_reason"] or window["window_reason"]
                        windows = point["measurement_windows"]
                        point.update(
                            sending_start_ms=windows[0]["sending_start_ms"],
                            sending_end_ms=windows[-1]["sending_end_ms"],
                            delivered_window_seconds=sum(
                                w["delivered_window_seconds"] for w in windows
                            ),
                            observation_seconds=sum(w["observation_seconds"] for w in windows),
                            drain_seconds=sum(w["drain_seconds"] for w in windows),
                        )
                    elif point["pattern"] == "concurrent":
                        records, window = await concurrent_window(
                            run, target, client, cfg, point, cache
                        )
                        point.update(window)
                    else:
                        records = await arrival_window(run, target, client, cfg, point, cache)
                    point["not_run"] = False
                except asyncio.CancelledError as exc:
                    cancellation = exc
                    point.update(cut_short=True, not_run=False, window_reason=run.stop_reason(target.name) or "execution cancelled")
                    records = [r for r in run.records if r.target == target.name and (r.load_point or {}).get("point_id") == point["id"]]
        else:
            point.update(cut_short=True, window_reason=run.condition_reason(target.name))
        assess_point(run, target, cfg, point, records)
        members = workload_points[point["type"]]
        summary = None
        if members[-1] is point and not run.judging_pending:
            summary = _workload_summary(run, target, members, settings, _highest_accepted(members))
        publish_point(run, target, point, summary)
    if cancellation is not None and run.stop_reason(target.name) is None:
        raise cancellation
    return observation


def _minimum_request_budget(run):
    from .planning import count_plan
    selected = test_points(run.config.load_test)
    if any(point["pattern"] in {"concurrent", "interference"} for point in selected):
        return None, "duration_based"
    plan = count_plan(run.config.model_copy(update={"max_requests": None}))
    fixed = [row for row in plan["rows"] if not row["id"].startswith("load_")]
    if any(row["requests_per_target"] is None for row in fixed):
        return None, "unknown_request_count"
    required = sum(row["requests_per_target"] for row in fixed)
    for point in selected:
        offers, overflow = planned_arrivals(run.config.load_test, point)
        if overflow:
            return None, "schedule_overflow"
        required += len(offers)
    return required * len(run.config.targets), None


def _result_reason(points, status):
    deciding = [point for point in points if point["status"] == status]
    causes = [_point_code(point) for point in deciding]
    return Counter(causes).most_common(1)[0][0] if causes else None


SERVER_LIMITED = ("serialised", "server_limited")


def _stalled_ms(delays, start, end):
    if start is None or end is None or end <= start:
        return 0.0
    return sum(max(0.0, min(b, end) - max(a, start)) for a, b in delays.windows)


def _same_shape_single(run, target, point):
    observation = run.observations.get(target.name, {}).get("load_test") or {}
    return next((other for other in observation.get("points", [])
                 if other is not point and other.get("pattern") == "concurrent" and other.get("level") == 1
                 and other.get("type") == point.get("type") and other.get("shape") == point.get("shape")
                 and bool(other.get("bursts")) == bool(point.get("bursts"))
                 and (other.get("delivery_evidence") or {}).get("first_answer_p50_ms") is not None), None)


def delivery_evidence(run, target, settings, point, records):
    baseline = _same_shape_single(run, target, point) if (point.get("level") or 1) > 1 else None
    return _delivery_evidence(settings, point, records, scheduling_delay_windows(run), baseline)


def _delivery_evidence(settings, point, records, delays, single_concurrent):
    """Evidence for why maintained concurrency was or was not reached.

    Answers that never overlap are not enough on their own: short or single-chunk
    answers, client stalls and timeouts also hide overlap. A queueing server must
    also make each request wait behind the ones ahead, so first-answer time at N
    concurrent grows by about (N/k - 1) one-request latencies over the
    same-shape 1-concurrent condition.
    """
    level = point.get("level") or 1
    valid = [r for r in records if r.valid and r.stream and r.first_output_ms is not None
             and r.elapsed_ms]
    streams = [r for r in valid if (r.answer_chunks or 0) >= 2 and r.last_output_ms is not None
               and r.last_output_ms - r.first_output_ms >= 2 * MIN_OVERLAP_MS]
    start, end = point.get("sending_start_ms"), point.get("sending_end_ms")
    window = (end - start) if start is not None and end is not None and end > start else None
    evidence = {
        "valid_streamed": len(valid),
        "multi_chunk_streams": len(streams),
        "required_streams": max(2 * level, settings.pass_criteria.min_valid_responses),
        "first_answer_p50_ms": median([r.first_output_ms for r in valid]),
        "completion_p50_ms": median([r.elapsed_ms for r in valid]),
        "window_ms": window,
        "stalled_fraction": _stalled_ms(delays, start, end) / window if window else 0.0,
        "backend_ids": len({r.backend_id for r in records if r.backend_id}),
    }
    if level > 1 and single_concurrent is not None:
        base = single_concurrent["delivery_evidence"]
        evidence.update(baseline_first_answer_p50_ms=base["first_answer_p50_ms"],
                        baseline_completion_p50_ms=base["completion_p50_ms"])
    return evidence


def delivery_cause(point, stream, limit=None):
    """Why a maintained-concurrency condition did not reach its level.

    ``serialised``/``server_limited`` are claimed only with full client occupancy,
    enough multi-chunk streams, no client stall, overlap capped below the level
    and queue-wait growth against the 1-concurrent baseline. Anything else is a
    client-side cause or an unknown cause naming the missing evidence.
    """
    level, average = point.get("level"), point.get("client_mean_inflight")
    peak = point.get("server_evidenced_concurrency") or 0
    e = point.get("delivery_evidence") or {}
    if not stream:
        return "no_stream"
    if limit is not None and limit < level:
        return "client_limit"
    if e.get("stalled_fraction", 0) > 0.1:
        return "client_stalled"
    if average is None or average < 0.9 * level:
        window, latency = e.get("window_ms"), e.get("completion_p50_ms")
        if window and latency and window < 3 * latency:
            return "window_short"
        return "client_unknown"
    if e.get("multi_chunk_streams", 0) < e.get("required_streams", 2 * level) or peak < 1:
        return "few_streams"
    if peak >= level:
        return "client_unknown"
    if e.get("baseline_first_answer_p50_ms") is None or not e.get("baseline_completion_p50_ms"):
        return "no_baseline"
    expected = 0.5 * (level / peak - 1) * e["baseline_completion_p50_ms"]
    if (e.get("first_answer_p50_ms") or 0) - e["baseline_first_answer_p50_ms"] < expected:
        return "no_queue_growth"
    return "serialised" if peak == 1 else "server_limited"


def _overlap_text(level, peak):
    """Measured overlap; "did not overlap" only when no two streamed answers did."""
    return "answers did not overlap" if (peak or 0) <= 1 else f"at most {peak} of {level} answers overlapped"


def _ms(value):
    return f"{value:,.0f} ms" if isinstance(value, (int, float)) else "unknown"


def delivery_reason(point):
    """Per-condition sentence; the check summary uses the same causes."""
    level, peak = point.get("level"), point.get("server_evidenced_concurrency")
    e = point.get("delivery_evidence") or {}
    cause = point.get("delivery_cause")
    if cause in SERVER_LIMITED:
        return (f"{delivery_phrase(cause, peak, 'The endpoint')}: {overlap_evidence(level, peak)}, "
                f"and first answers took {_ms(e.get('first_answer_p50_ms'))} "
                f"(median) against {_ms(e.get('baseline_first_answer_p50_ms'))} at 1 concurrent.")
    return {
        "no_stream": "Streaming is off, so overlapping answers could not be observed.",
        "client_limit": f"The client simultaneous limit is below {level}, so {level} requests could not be kept open.",
        "client_stalled": (f"The client was stalled for {e.get('stalled_fraction', 0):.0%} of the window, "
                           "so the server's concurrency is unknown."),
        "window_short": (f"The sending window ({_ms(e.get('window_ms'))}) was shorter than three answers "
                         f"({_ms(e.get('completion_p50_ms'))} each), so {level} requests were not kept open."),
        "few_streams": (f"Cause unknown: {e.get('multi_chunk_streams', 0)} of {e.get('required_streams', '?')} "
                        "needed multi-chunk streamed answers were received, too few to show whether answers overlapped."),
        "no_baseline": (f"Cause unknown: {_overlap_text(level, peak)}, but no 1-concurrent condition of the same shape "
                        "was available to show requests waiting in a queue."),
        "no_queue_growth": (f"Cause unknown: {_overlap_text(level, peak)}, but first-answer time did not grow with the "
                            "number of requests ahead, so a server queue is not shown."),
    }.get(cause, f"Cause unknown: the client kept {point.get('client_mean_inflight') or 0:.1f} of {level} requests "
                 "open on average without a recorded client stall, limit or short window.")


def point_short_label(point):
    """Shape and traffic as in live progress, e.g. ``Short input / short output · 4 concurrent``."""
    from giraffe.conditions import condition_display_name
    shape = (condition_display_name(point["id"]) if point.get("shape")
             else workload_title(point["type"], point.get("interference_mode")))
    return f"{shape} · {_traffic_short(point)}"


def _traffic_short(point):
    if point["pattern"] == "concurrent" and point.get("level"):
        return f"{point['level']} concurrent"
    if isinstance(point.get("rate"), (int, float)) and point["rate"]:
        return f"{point['rate']:g} req/s · {point['pattern'].capitalize()}"
    return point_traffic_label(point)


def _named_conditions(points):
    """``4 concurrent: Short input / short output, Long input / short output``."""
    groups = {}
    for point in points:
        shape, _, traffic = point_short_label(point).partition(" · ")
        groups.setdefault(traffic, []).append(shape)
    return "; ".join(f"{traffic}: {', '.join(shapes)}" if traffic else ", ".join(shapes)
                     for traffic, shapes in groups.items())


def _delivery_levels(members):
    return (max(point["level"] for point in members),
            max(point.get("server_evidenced_concurrency") or 0 for point in members))


def _delivery_cause_remedy(run, target, cause, members):
    level, peak = _delivery_levels(members)
    if cause in SERVER_LIMITED:
        # Name the engine only for a direct server Giraffe identified; a gateway, several
        # backends or an unknown server get the neutral subject and no engine setting.
        engine = remedy_engine(run, target, members)
        lower = f", or lower load_test.patterns.concurrent.levels to {peak}," if peak > 1 else ""
        remedy = parallel_remedy(engine, level, lower)
        cause_text = f"{delivery_phrase(cause, peak, engine_subject(engine))}, so {level} concurrent was never reached"
        return (cause_text if engine else f"{cause_text} ({UNATTRIBUTED})"), remedy
    window = max(((p.get("delivery_evidence") or {}).get("completion_p50_ms") or 0) for p in members)
    # Level and peak are maxima over the group; pair them only when every condition measured the same.
    measured = {(point["level"], point.get("server_evidenced_concurrency") or 0) for point in members}
    overlap = (_overlap_text(level, peak) if len(measured) == 1 or peak <= 1
               else "answers overlapped less than requested")
    return {
        "no_stream": ("streaming is off, so concurrent answers could not be observed",
                      STREAMING_OFF_REMEDY),
        "client_limit": (f"the client simultaneous limit is below {level}",
                         f"Raise --simultaneous-limit (concurrency) to at least {level} and rerun."),
        "client_stalled": ("the client was stalled during the window, so server concurrency is unknown",
                           "Rerun on a less busy machine."),
        "window_short": (f"the sending window was too short to keep {level} requests open",
                         f"Lengthen load_test.schedule.duration_seconds to at least {max(1, math.ceil(window * 10 / 1000))} s "
                         "or lower the selected concurrency levels."),
        "few_streams": ("cause unknown, too few multi-chunk streamed answers to show whether answers overlapped",
                        "Use longer streamed answers (load_test.profile output tokens) or an endpoint that streams "
                        "tokens as they are generated, then rerun."),
        "no_baseline": (f"{overlap} but the cause is unknown without a 1-concurrent condition of the same shape",
                        "Add 1 to load_test.patterns.concurrent.levels and rerun."),
        "no_queue_growth": (f"{overlap} but first-answer time did not grow with queue position, so the cause is unknown",
                            "Inspect the per-request timings of these conditions before changing server settings."),
    }.get(cause, (f"the client kept fewer than {level} requests open for an unidentified reason",
                  "Inspect the per-request timings of these conditions and rerun."))


def _result_remediation(run, points, status):
    if status == "pass" or run.reason in states.STOP_REQUEST_REASONS:
        return None
    code = _result_reason(points, status)
    if code == "budget_limited":
        minimum, unknown = _minimum_request_budget(run)
        if minimum is not None:
            return {"action": "set_limit", "limit": "max_requests", "minimum": minimum}
        if unknown == "duration_based":
            return {"action": "set_limit", "limit": "max_duration", "clear": "max_requests"}
    if code == "time_limited":
        from .runner import _deadline_remediation
        return _deadline_remediation(run.config)
    if code == "measure_only":
        return {"action": "set_acceptance", "check": "load",
                "limits": ["max_first_answer_ms", "max_completion_ms"]}
    return {"action": "review_check", "check": "load", "code": code or "incomplete"}


_DESCRIPTIONS = {
    "budget_limited": ("request budget reached", None),
    "time_limited": ("run deadline reached", "Increase --max-duration (max_duration_seconds) to cover all selected sending windows and request timeouts, or select fewer rates."),
    "client_delay": ("client scheduling delay", "Reduce the offered load or run the client on a less busy machine."),
    "not_dispatched": ("local request preparation failed before dispatch", "Correct the request inputs and rerun."),
    "incomplete_delivery": ("scheduled requests were not delivered", "Reduce the offered rates or raise --simultaneous-limit to deliver the selected traffic."),
    "cancelled": ("requests were cancelled", "Complete the selected sending windows and allow requests to finish."),
    "input_not_calibrated": ("input preparation unavailable", "Configure an available tokenizer in targets[].tokenizer."),
    "insufficient_responses": ("too few valid responses", "Lengthen load_test.schedule.duration_seconds to collect load_test.pass_criteria.min_valid_responses per result group."),
    "missing_judgments": ("answer judgments missing", "Configure answer scorers and collect the required scored responses."),
    "missing_case_coverage": ("saved questions lack scored responses", "Lengthen load_test.schedule.duration_seconds to exercise every selected saved question."),
    "missing_timing": ("required timing measurements missing", "Enable streaming and use an endpoint that reports the required timing and token usage."),
    "cached_input": ("long input was mostly cached", "Use uncached long inputs to exercise the selected workload."),
    "insufficient_coverage": ("required token coverage not exercised", "Use saved questions and output budgets that reach the selected load_test.profile token targets."),
    "input_not_verified": ("input token coverage not verified", "Use questions in the selected input size classes and an endpoint that reports input token usage."),
    "measure_only": ("no latency acceptance limit configured", "Set load_test.pass_criteria.max_first_answer_ms or load_test.pass_criteria.max_completion_ms in --config to establish accepted capacity."),
    "comparison": ("comparison workload not sufficiently exercised", "Complete both comparison windows with verified input sizes and overlapping short streams."),
    "interference_slowdown": ("short-answer completion slowdown exceeded the workload limit",
                              "Inspect short-answer completion times with and without the overlapping work and rerun."),
    "context_exceeded": ("request exceeds the endpoint context window", "Reduce load_test.profile input or output token targets to fit the endpoint context window."),
    "calibration_failed": ("input preparation failed", "Correct the input preparation failure recorded in the affected conditions."),
    "error_rate": ("endpoint error allowance exceeded", "Correct the endpoint errors recorded in the affected conditions."),
    "output_cap": ("endpoint exceeded the requested output cap", "Configure the endpoint to respect the requested output cap."),
    "correctness": ("the model answered wrong", "Compare the expected and received answers in the failing requests; if the expected answer is wrong, fix the scoring configuration, otherwise check the prompt and the model's answer format, then rerun."),
    "timing": ("response timing limit exceeded", "Reduce the offered load or adjust load_test.pass_criteria to the required service target."),
}
_REQUESTED_STOP_CODES = {"run_stopped", "cancelled", "unfinished", "budget_limited", "time_limited"}


def _point_code(point):
    # Match the recorded stop, since a tokenizer error can carry any name or text.
    if (point.get("reason_code") == "input_not_calibrated"
            and states.STOP_MAX_DURATION in (point.get("preparation_reason") or "")):
        return "time_limited"
    return point.get("reason_code")


_LOAD_REMEDY = ("Compare a failing request at {} with the same prompt at 1 concurrent, then check the server's "
                "batching and parallel-request settings and rerun.")
_SERIAL_REMEDY = ("Compare a failing request at {} with the same prompt at 1 concurrent and check how the server "
                  "handles queued requests, then rerun.")
_COMPARE_REMEDY = "Compare a failing request at {} with the same prompt at 1 concurrent, then rerun."


def _unloaded(point):
    return point.get("pattern") == "concurrent" and point.get("level") == 1


def _load_label(point):
    """``4 concurrent`` or ``2 req/s``."""
    if point.get("pattern") == "concurrent" and point.get("level"):
        return f"{point['level']} concurrent"
    if isinstance(point.get("rate"), (int, float)) and point["rate"]:
        return f"{point['rate']:g} req/s"
    return point_traffic_label(point)


def _fixture_counts(points):
    """{fixture: {"scored", "wrong", "refused"}} summed over the given conditions' groups."""
    counts = {}
    for p in points:
        for group in p.get("groups", []):
            for row in group.get("fixtures", []):
                total = counts.setdefault(row["fixture"], {"scored": 0, "wrong": 0, "refused": 0})
                for key in total:
                    total[key] += row.get(key, 0)
    return counts


def _overlap_kind(point):
    """"queued", "overlapped" or "unknown": whether this condition's own requests overlapped.

    Only the condition's own evidence counts: "queued" when it was serialised, "overlapped" when the server
    ran at least 2 of its requests at once, otherwise "unknown" (never borrowed from another condition).
    """
    if point.get("delivery_cause") == "serialised":
        return "queued"
    return "overlapped" if (point.get("server_evidenced_concurrency") or 0) >= 2 else "unknown"


# One fixture's correctness evidence in one condition: its class, the fixture's counts at 1 concurrent
# (None when unchecked) and ((loaded condition, counts), ...) the sentence names, the condition itself first (at 1 concurrent, the deciding one).
Attribution = namedtuple("Attribution", "kind base loaded")


def _fixture_classes(base, missed, overlap):
    """(class at 1 concurrent, deciding condition, {id(loaded condition): class}) for one fixture in one workload.

    ``missed`` is [(loaded condition, counts)] for the loaded conditions that answered the fixture wrong. A
    loaded condition shows a load signal at twice the baseline miss rate or more, and is clearly worse with at
    least 3 misses, at least twice the baseline rate and at least 3 misses above it; all compared exactly in
    integers, so a rate of exactly twice the baseline counts. With no baseline every
    class is "unchecked"; with no signal anywhere in the workload every class is "not_load". Otherwise no
    condition is "not_load": a clearly-worse condition is classed by its own overlap evidence, any other
    "open". The baseline takes the class of the clearly-worse condition with the largest excess (deciding),
    else "open" with the highest-rate condition deciding.
    """
    if not base or not base["scored"]:
        return "unchecked", None, {id(p): "unchecked" for p, _ in missed}
    bw, bs = base["wrong"], base["scored"]

    def excess(counts):  # misses above the baseline rate
        return Fraction(counts["wrong"] * bs - counts["scored"] * bw, bs)

    signal = [(p, c) for p, c in missed if c["wrong"] * bs >= 2 * bw * c["scored"]]
    if not signal:
        return "not_load", None, {id(p): "not_load" for p, _ in missed}
    worse = [(p, c) for p, c in signal if c["wrong"] >= 3 and excess(c) >= 3]
    kinds = {id(p): "open" for p, _ in missed} | {id(p): overlap[id(p)] for p, _ in worse}
    if worse:
        deciding = max(worse, key=lambda pc: excess(pc[1]))[0]
        return overlap[id(deciding)], deciding, kinds
    return "open", max(missed, key=lambda pc: Fraction(pc[1]["wrong"], pc[1]["scored"]))[0], kinds


def _correctness_attribution(points):
    """{id(condition): {fixture: Attribution}} for each fixture a condition answered wrong, read in one pass.

    The baseline is the fixture's counts at 1 concurrent from every scored condition of the workload,
    whatever its status, and each loaded condition is compared with it separately (``_fixture_classes``).
    A loaded condition keeps its own class; the condition at 1 concurrent, the baseline of every comparison,
    takes the deciding one's. A sentence names the loaded conditions with the same class for the fixture, the
    condition itself (or the deciding one) first: "not_load" names none. A condition with no wrong fixture
    rows is attributed under fixture None, which has no rows at 1 concurrent either ("unchecked").
    """
    own = {id(p): _fixture_counts([p]) for p in points}
    overlap = {id(p): _overlap_kind(p) for p in points}
    workloads = {}
    for p in points:
        workloads.setdefault((p.get("type"), p.get("workload")), []).append(p)
    index = {}
    for same in workloads.values():
        base, classes = _fixture_counts([p for p in same if _unloaded(p)]), {}
        loaded = [p for p in same if not _unloaded(p)]
        for point in same:
            for fixture in [f for f, c in own[id(point)].items() if c["wrong"]] or [None]:
                if fixture not in classes:
                    missed = [(p, c) for p in loaded for c in [own[id(p)].get(fixture)] if c and c["scored"] and c["wrong"]]
                    classes[fixture] = missed, *_fixture_classes(base.get(fixture), missed, overlap)
                missed, kind, deciding, kinds = classes[fixture]
                first = point if id(point) in kinds else deciding
                kind = kinds.get(id(point), kind)
                named = () if kind == "not_load" else tuple(sorted(
                    ((p, c) for p, c in missed if kinds[id(p)] == kind), key=lambda pc: pc[0] is not first))
                checked = base.get(fixture) if kind != "unchecked" else None
                index.setdefault(id(point), {})[fixture] = Attribution(kind, checked, named)
    return index


_CORRECTNESS_TAILS = {
    "overlapped": ", so concurrent load may be the cause",
    "unknown": ", so load may be the cause",
    "queued": ", where the server queued the requests and ran them one at a time, so the cause is open",
    "open": ", not enough to tie the misses to load, so the cause is open",
}


def _correctness_cause(members, attribution, detail):
    """(cause, loaded labels, refusals) for one correctness class, from each fixture's own attribution."""
    rows, seen = [], set()
    for point in members:
        for fixture, evidence in attribution[id(point)].items():
            key = (point.get("type"), point.get("workload"), fixture)
            if evidence.kind == detail and key not in seen:
                seen.add(key)
                rows.append((fixture, evidence))
    # Refusals count only in the conditions the sentence names: 1 concurrent (when checked) and its loaded ones.
    named = [c for _, e in rows for c in ([e.base] if e.base else []) + [c for _, c in e.loaded]]
    refused, wrong = sum(c["refused"] for c in named), sum(c["wrong"] for c in named)
    refusal = f"model refusals accounted for {refused} of {wrong} wrong answers" if refused else ""
    fixtures = [f for f, _ in rows if f is not None]
    labels = " and ".join(dict.fromkeys(_load_label(e.loaded[0][0]) for _, e in rows if e.loaded))
    many = len(fixtures) > 3
    names = ", ".join(fixtures[:3]) + (f" and {len(fixtures) - 3} more" if many else "")
    if detail == "not_load" and not many:
        names = "; ".join((f"{f}, " if f is not None else "") + f"{e.base['wrong']} of {e.base['scored']}" for f, e in rows)
    if detail in ("unchecked", "not_load") or many:
        inner = "; ".join(x for x in (names, refusal) if x)
        inner = f" ({inner})" if inner else ""
        # An "open" class may follow misses at 1 concurrent too: "right" there only when every fixture was.
        right = detail == "open" and not any(e.base["wrong"] for _, e in rows)
        cause = {"unchecked": f"the model answered wrong under load{inner}; it was not checked at 1 concurrent",
                 "not_load": f"the model answered wrong at 1 concurrent too{inner}, so load is not the cause",
                 "open": f"answers were {'right' if right else 'wrong'} at 1 concurrent and "
                         f"{'wrong ' if right else ''}at {labels}{inner}"}.get(
            detail, f"answers were wrong more often at {labels} than at 1 concurrent{inner}")
        return cause + _CORRECTNESS_TAILS.get(detail, ""), labels, refused
    parts = []
    joiner = "and" if detail == "open" else "but"
    for fixture, evidence in rows:
        base, name = evidence.base, f" ({fixture})" if fixture is not None else ""
        at = " and ".join(f"{c['wrong']} of {c['scored']} at {_load_label(p)}" for p, c in evidence.loaded) + name
        parts.append(f"answers were wrong in {base['wrong']} of {base['scored']} at 1 concurrent {joiner} {at}"
                     if base["wrong"] else f"answers were right at 1 concurrent ({base['scored']} of {base['scored']}) "
                     f"{joiner} wrong in {at}")
    return ("; ".join(parts) + _CORRECTNESS_TAILS[detail] + (f"; {refusal}" if refusal else ""),
            labels, refused)


def _stop_requested(run, code, members):
    return (run.reason in states.STOP_REQUEST_REASONS and code in _REQUESTED_STOP_CODES
            and all(p["status"] == "inconclusive" for p in members))


def _cause_remedy(run, target, code, members, detail, attribution):
    if code == "internal_error":
        return next(p["execution_error"] for p in members if p.get("execution_error")), None
    if code == "incomparable_short_work":
        return detail.rstrip("."), "Use matching short questions and token budgets in both windows and verify actual token lengths."
    if _stop_requested(run, code, members):
        return "stopped by you" if run.reason == states.STOP_CANCELLED_BY_USER else "stopped by a shutdown", None
    cause, remedy = _DESCRIPTIONS.get(code, (
        "run stopped before sufficient evidence was collected",
        "Resolve the stop cause recorded in the affected conditions and rerun the selected workload.",
    ))
    if code == "correctness":
        cause, labels, refused = _correctness_cause(members, attribution, detail)
        remedy = {"overlapped": _LOAD_REMEDY, "queued": _SERIAL_REMEDY,
                  "unknown": _COMPARE_REMEDY, "open": _COMPARE_REMEDY}.get(detail, remedy).format(labels)
        if refused:
            remedy = (
                "Rerun with response retention enabled to inspect the model's refusal messages."
                if run.config.retention == "none"
                else "Review the recorded responses in the affected conditions for the model's refusal messages."
            )
        # The comparison above may name only the baseline. Report hits from the actual
        # failing conditions and only for the fixtures assigned to this cause.
        affected = [row for point in members for group in point.get("groups", [])
                    for row in group.get("fixtures", [])
                    if attribution[id(point)].get(row["fixture"])
                    and attribution[id(point)][row["fixture"]].kind == detail]
        forbidden = sum(row.get("forbidden", 0) for row in affected)
        if forbidden:
            wrong = sum(row["wrong"] for row in affected)
            cause += f"; forbidden text appeared in {forbidden} of {wrong} wrong answers in the affected conditions"
            step = ("Review the matched must_not_contain terms and rerun with response retention to inspect the replies."
                    if run.config.retention == "none" else
                    "Check the matched must_not_contain terms against the prompt and each affected reply.")
            remedy = step if forbidden == wrong else f"{remedy} {step}"
    if code == "budget_limited" and run.reason not in states.STOP_REQUEST_REASONS:
        minimum, unknown = _minimum_request_budget(run)
        if unknown == "schedule_overflow":
            remedy = ("Reduce load_test.patterns.rates or load_test.schedule.duration_seconds "
                      "to fit the client arrival-schedule limit before rerunning.")
        elif minimum is not None:
            remedy = f"Raise --max-requests (max_requests) to at least {minimum} or select fewer rates."
        else:
            explanation = ("Duration-based workloads send as many requests as the server can answer"
                           if unknown == "duration_based" else "The selected workloads have no known planned request count")
            remedy = (explanation + ", so bound this run with --max-duration (max_duration_seconds) and "
                      "--no-max-requests (max_requests: null), or select fewer rates.")
    elif code == "time_limited" and run.reason not in states.STOP_REQUEST_REASONS:
        from .runner import _deadline_guidance
        remedy = _deadline_guidance(run.config)
    return cause, remedy


def _cause_groups(points, attribution):
    """Non-passing conditions grouped by their own cause, in condition order.

    A condition that also never reached its concurrency because the server
    queued requests is listed under that cause too, even when another check
    (timing, correctness) decided its status.
    """
    groups = {}
    for point in points:
        if point["status"] == "pass":
            continue
        code = _point_code(point)
        key = ((code, point.get("delivery_cause")) if code == "load_not_delivered"
               else (code, point["interference"]["work_comparison"]["reason"]) if code == "incomparable_short_work"
               else (code, point.get("execution_error")) if code == "internal_error"
               else (code, None))
        for key in ([(code, kind) for kind in dict.fromkeys(e.kind for e in attribution[id(point)].values())]
                    if code == "correctness" else [key]):
            groups.setdefault(key, []).append(point)
        if code != "load_not_delivered" and point.get("delivery_cause") in SERVER_LIMITED:
            groups.setdefault(("load_not_delivered", point["delivery_cause"]), []).append(point)
    return groups


def _cause_reasons(run, target, code, detail, members, point_reason_params):
    stop_kind = run.halt_kind(target.name) if code == "run_stopped" else None
    if _stop_requested(run, code, members):
        yield run.stop_cause_reason(target.name)
        if stop_kind != states.STOP_KIND_ENDPOINTS_UNRESPONSIVE:
            return
    if code == "load_not_delivered":
        level, peak = _delivery_levels(members)
        yield rc.mapped_reason(rc.LOAD_POINT_REASONS, code, delivery_cause=detail, level=level, peak=peak)
    elif code == "correctness":
        yield rc.mapped_reason(rc.LOAD_POINT_REASONS, code, attribution=detail)
    elif code == "run_stopped":
        # Name a recorded stop as the other checks do; run_stopped covers a cause with no reason of its own.
        yield run.halt_reason(target.name) or rc.mapped_reason(rc.LOAD_POINT_REASONS, code, stop_kind=stop_kind)
    elif code == "context_exceeded":
        context = run.observations[target.name]["load_test"]["context_windows"][target.name]
        yield rc.mapped_reason(rc.LOAD_POINT_REASONS, code, context=context)
    else:
        for point in members:
            yield rc.mapped_reason(rc.LOAD_POINT_REASONS, code, **point_reason_params.get(point["id"], {}))


def _join_remedies(remedies):
    parts = []
    for index, remedy in enumerate(dict.fromkeys(r for r in remedies if r)):
        remedy = remedy.rstrip(".")
        if index and remedy[:2].istitle():
            remedy = remedy[0].lower() + remedy[1:]
        parts.append(remedy)
    return "; ".join(parts) + "." if parts else None


def _result_text(run, target, points, status, settings, *, point_reason_params=None):
    """Return the finding, its next step, detail, and ordered verdict reasons for the load check.

    The visible verdict is two sentences: the failing count with the leading cause,
    then that cause's next step. Each cause once, with the failing conditions it explains
    listed under it, and the other next steps go to ``detail`` (UI Details, terminal --verbose).
    Live workload summaries omit ``point_reason_params`` because they only need the text.
    """
    if status == "pass":
        text = f"{len(points)} of {len(points)} load conditions passed."
        return text, None, None, []
    failing = [point for point in points if point["status"] != "pass"]
    counts = Counter(point["status"] for point in failing)
    labels = {"fail": "fail", "blocked": "blocked", "inconclusive": "unfinished"}
    if len(counts) == 1:
        head = f"{len(failing)} of {len(points)} load conditions {labels.get(status, status)}"
    else:
        head = (f"{len(failing)} of {len(points)} load conditions did not pass ("
                + ", ".join(f"{counts[k]} {labels[k]}" for k in labels if counts.get(k)) + ")")
    groups, attribution = [], _correctness_attribution(points)
    for (code, detail), members in _cause_groups(points, attribution).items():
        if code == "load_not_delivered":
            cause, remedy = _delivery_cause_remedy(run, target, detail, members)
        else:
            cause, remedy = _cause_remedy(run, target, code, members, detail, attribution)
        groups.append({"code": code, "detail": detail, "members": members, "cause": cause, "remedy": remedy})
    if len(groups) == 1 and groups[0]["code"] == "internal_error":
        text = f"{head}: {groups[0]['cause']}"
        reasons = [rc.reason("internal_error")] if point_reason_params is not None else []
        return text, None, None, reasons
    # A queueing server leads only for conditions it left unfinished; a condition that failed a
    # criterion (correctness, errors) is led by that criterion, and the queueing stays a detail.
    # Only conditions that decided the verdict can lead. Other causes stay in Details.
    def _explained(group):
        return [p for p in group["members"] if (group["code"] != "load_not_delivered"
                or _point_code(p) == "load_not_delivered") and p["status"] == status]
    # A few scattered misses under load ("open") never lead over another cause's failed criterion.
    failed = any(p["status"] == "fail" for g in groups if (g["code"], g["detail"]) != ("correctness", "open")
                 for p in _explained(g))
    leading = next((g for g in groups if g["detail"] in SERVER_LIMITED and _explained(g)),
                   max(groups, key=lambda g: (not (failed and (g["code"], g["detail"]) == ("correctness", "open")),
                                              len(_explained(g)), g["detail"] in ("overlapped", "queued", "unknown"))))
    finding = (f"{head}: {leading['cause']}." if len(groups) == 1
               else f"{head}; leading cause ({len(_explained(leading))} of {len(failing)}): {leading['cause']}.")
    remedy = leading["remedy"] or next((g["remedy"] for g in groups if g["remedy"] and _explained(g)), None)
    measure_only = settings.pass_criteria.max_first_answer_ms is None and settings.pass_criteria.max_completion_ms is None
    unscored = any(group.get("unscored", 0) for p in points for group in p.get("groups", []))
    if counts.get("inconclusive") and run.reason not in states.STOP_REQUEST_REASONS and (measure_only or unscored):
        additions = []
        if measure_only and not any(g["code"] == "measure_only" for g in groups):
            additions.append("set load_test.pass_criteria.max_first_answer_ms or load_test.pass_criteria.max_completion_ms in --config")
        if unscored:
            additions.append("configure scorers for unscored answers")
        if additions:
            remedy = (remedy.rstrip(".") + "; " if remedy else "") + " and ".join(additions) + "."
    advice = remedy[:1].upper() + remedy[1:] if remedy else None
    # One line per cause (stated once), each failing condition it explains listed under it, even when one
    # cause explains them all: the finding only counts them. A condition with several causes appears under each.
    lines, reasons = [], []
    for group in [leading, *(g for g in groups if g is not leading)]:
        if point_reason_params is not None:
            for reason in _cause_reasons(run, target, group["code"], group["detail"], group["members"],
                                         point_reason_params):
                if reason not in reasons:
                    reasons.append(reason)
        cause = group["cause"]
        lines.append(cause[:1].upper() + cause[1:] + ":")
        lines.extend("- " + point_short_label(point) for point in failing
                     if any(member is point for member in group["members"]))
    detail = "\n".join(lines)
    others = _join_remedies(g["remedy"] for g in groups if g["remedy"] and g["remedy"] != leading["remedy"])
    if others:
        detail += "\nOther next steps: " + others
    return finding, advice, detail, reasons


def _accepted_label(pattern):
    return "Highest accepted concurrency" if pattern == "concurrent" else "Highest accepted request rate"


def _key_result(label, items):
    """One key-result line: a label and its (name, value) parts; each surface joins them, values emphasised."""
    return {"label": label, "items": [{"name": name, "value_text": value} for name, value in items]}


def _accepted_key_results(points, accepted):
    """One line per traffic scope, naming each request type's highest accepted value or "unconfirmed".

    ``accepted`` contains highest-accepted rows by (type, workload, pattern, bursts)."""
    scopes = {}
    for point in points:
        if point["pattern"] in ("concurrent", "constant", "poisson"):
            scope = scopes.setdefault((point["pattern"], bool(point["bursts"])), {})
            scope.setdefault(point["workload"], point)
    lines = []
    for (pattern, bursts), members in scopes.items():
        label = _accepted_label(pattern) + " (tested)"
        if pattern != "concurrent" or bursts:
            label += " · " + point_traffic_label({"pattern": pattern, "bursts": bursts, "level": None, "rate": None})
        items = []
        for workload, point in members.items():
            row = accepted.get((point["type"], workload, pattern, bursts))
            value = ("unconfirmed" if row is None else str(row["value"]) if pattern == "concurrent"
                     else f"{row['value']:g} req/s")
            items.append((load_shape_label(point["shape"]) if point["shape"] else "", value))
        lines.append(_key_result(label, items))
    return lines


def _burst_key_results(points):
    items = []
    for point in points:
        if point["pattern"] != "bursts":
            continue
        scheduled = point.get("scheduled")
        value = "unknown" if scheduled is None else f"{point['dispatched']} / {scheduled}"
        items.append((load_shape_label(point["shape"]) if point["shape"] else "", value))
    return [_key_result("Burst requests dispatched / scheduled", items)] if items else []


def _completion_slowdown_values(value, limit):
    """Keep the compact display unless rounding would change the comparison."""
    if value is None:
        return "unknown", f"{limit:g}×"
    above_limit = value > limit
    for shown_value, shown_limit in ((f"{value:.2f}", f"{limit:g}"), (f"{value:.12g}", f"{limit:.12g}")):
        if (float(shown_value) > float(shown_limit)) == above_limit:
            return f"{shown_value}×", f"{shown_limit}×"
    return f"{value}×", f"{limit}×"


def _interference_key_results(points, settings):
    """Per level: matched short-answer counts and the medians the verdict compares; missing values stay unknown."""
    from .summary_text import check_status_label

    def count(value):
        return "unknown" if value is None else str(value)

    def slowdown(value):
        return "unknown" if value is None else f"{value:.2f}×"

    lines = []
    for point in points:
        evidence = point["interference"]
        baseline, probe = evidence.get("baseline") or {}, evidence.get("probe") or {}
        reverse = point.get("interference_mode") == "short_during_long"
        during = "during a long answer" if reverse else "with a long request"
        matched_label = "Matched short answers"
        if len(points) > 1:
            status = check_status_label(point["status"])
            matched_label = f"At {point['level']} concurrent requests · {status} · {matched_label}"
        rows = [
            (matched_label, [("alone", count(baseline.get("matched_count"))),
                             (during, count(probe.get("matched_count"))),
                             ("need", str(settings.pass_criteria.min_valid_responses))]),
            ("Completion median", [("alone", _ms(baseline.get("completion_median_ms"))),
                                   (during, _ms(probe.get("completion_median_ms"))),
                                   ("slowdown", evidence["slowdown_text"]),
                                   ("limit", evidence["slowdown_limit_text"])]),
        ]
        if reverse:
            rows.append(("First answer median", [("alone", _ms(baseline.get("first_answer_median_ms"))),
                                                 (during, _ms(probe.get("first_answer_median_ms"))),
                                                 ("slowdown", slowdown(evidence.get("first_answer_slowdown")))]))
        lines.extend(_key_result(label, items) for label, items in rows)
    return lines


def _workload_points(points):
    """Group points by workload in selection order."""
    groups = {}
    for point in points:
        groups.setdefault(point["type"], []).append(point)
    return groups


def _workload_summary(run, target, points, settings, accepted):
    """Use the same workload verdict, finding and key results in live and saved views."""
    kind = points[0]["type"]
    status = aggregate([point["status"] for point in points])
    return {
        "id": kind,
        "title": workload_title(kind, points[0].get("interference_mode")),
        "status": status,
        "reason": _result_text(run, target, points, status, settings)[0],
        "key_results": (_interference_key_results(points, settings) if kind == "interference"
                        else _accepted_key_results(points, accepted) + _burst_key_results(points)),
    }


def _highest_accepted(points):
    accepted = {}
    for point in points:
        if point["status"] != "pass" or point["pattern"] == "interference":
            continue
        key = (
            point["type"],
            point["workload"],
            point["pattern"],
            bool(point["bursts"]),
        )
        value = point["level"] if point["pattern"] == "concurrent" else point["rate"]
        if value is not None:
            row = accepted.setdefault(
                key,
                {
                    "workload": point["workload"],
                    "type": point["type"],
                    "pattern": point["pattern"],
                    "bursts": point["bursts"],
                    "qualification": "highest tested, not an absolute capacity limit",
                    "label": _accepted_label(point["pattern"]),
                    "value": value,
                },
            )
            row["value"] = max(row["value"], value)
    return accepted


def result(run, target):
    observed = run.observations[target.name].get("load_test")
    settings = run.config.load_test
    observation = observed if observed is not None else {
        "points": test_points(settings),
        "plan": load_time_plan(settings),
    }
    points = observation["points"]
    point_reason_params = {}
    for point in points:
        # Recompute after deferred AI judgments, retaining inference measurements.
        rows = [
            r
            for r in run.records
            if r.target == target.name
            and r.load_point
            and r.load_point.get("point_id") == point["id"]
        ]
        if "status" not in point:
            point.update(
                cut_short=True,
                window_reason=run.condition_reason(target.name),
                delivered_window_seconds=point.get("delivered_window_seconds", 0),
                observation_seconds=point.get("observation_seconds", 0),
            )
        point_reason_params[point["id"]] = _assess_point(run, target, settings, point, rows)
    accepted = _highest_accepted(points)
    workload_points = _workload_points(points)
    workloads = {kind: _workload_summary(run, target, members, settings, accepted)
                 for kind, members in workload_points.items()}
    observation["highest_accepted"] = list(accepted.values())
    observation["workloads"] = list(workloads.values())
    if observed is not None:
        for point in points:
            kind = point["type"]
            summary = workloads[kind] if workload_points[kind][-1] is point else None
            publish_point(run, target, point, summary)
    status = aggregate([p["status"] for p in points])
    finding, advice, detail, reasons = _result_text(
        run, target, points, status, settings, point_reason_params=point_reason_params,
    )
    summary = finding
    notes = [point["window_extension_note"] for point in points if point.get("window_extension_note")]
    if detail is not None:
        # The visible verdict is the finding and its next step, so window notes go behind them.
        detail = "\n".join([detail, *notes])
    else:
        summary = " ".join([finding, *notes])
    deciding = [p for p in points if p["status"] == status]
    observation["reason_code"] = Counter(p.get("reason_code") for p in deciding).most_common(1)[0][0] if deciding else None
    return CheckResult(
        id="load",
        title="Load test",
        target=target.name,
        status=status,
        required=True,
        summary=summary,
        advice=advice,
        finding_summary=finding,
        detail=detail,
        remediation=_result_remediation(run, points, status),
        metrics=observation,
        evidence_ids=[r.id for r in run.records if r.target == target.name and r.load_point],
        reasons=reasons,
    )
