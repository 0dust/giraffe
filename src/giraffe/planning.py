"""Describe selected target work without traffic, credentials or local input imports."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping
from decimal import Decimal
from functools import lru_cache
from statistics import NormalDist
import math
import heapq
import random
from typing import Any

from giraffe import states
from giraffe.cancellation_recipe import BACKEND_STEP, cancellation_recipe, probe_runtime, server_request_bound
from giraffe.caps import MAX_TOKEN_EVIDENCE_PROBE_ATTEMPTS
from giraffe.fixtures import builtin_fixtures
from giraffe.gateway_access import configured_probe_count as configured_access_probe_count
from giraffe.gateway_attribution import POLL_FRACTIONS, configured_probe_count, reader_preflight_bound
from giraffe.gateway_schedule import gateway_schedule
from giraffe.concurrent_load import context_window as observed_context_window, prompt_overhead
from giraffe.identities import gateway_identities_only
from giraffe.logprob_workload import corpus_width, sample_count
from giraffe.load_test import calibration_keys, load_time_plan, minimum_reservation, test_points, point_shapes, saved_shape_warnings
from giraffe.models import (CATALOGUE_NAMES, CHECK_NAMES, CHECK_OPTION_FIELDS, CORE_CHECKS, SHARED_BASELINE_EXCLUDED_WORKLOADS, ConfigDraft, RunConfig, load_shape_label, required_concurrency)
from giraffe.pack_results import SERIAL_PASS, repeat_pass_label
from giraffe.request_pack import active_pack, pack_summary, pack_settings, restart_first_settings, sends_restart_first_case
from giraffe.response_plan import ResponseBatch, initial_response_batch, response_batches
from giraffe.workloads import fixed_session_turns, prefix_admitted, prefix_history_input_chars, prefix_trial_input_chars
from giraffe.tool_checks import tool_cases


def _target_count(row, target):
    return row.get("target_request_counts", {}).get(target, row["requests_per_target"])


def _target_kind(row, target):
    return row.get("target_kinds", {}).get(target, row["kind"])


def _request_quotas(config):
    if config.max_requests is None:
        return {target.name: None for target in config.targets}
    base, extra = divmod(config.max_requests, len(config.targets))
    return {target.name: base + (index < extra) for index, target in enumerate(config.targets)}


def token_evidence_request_reserve(rows, *, target=None):
    # Shared compatibility uses spare quota before identity probes, while
    # preserving the finite shared work (including bounded conversations).
    reserve = 0
    for row in rows:
        if row["id"] in SHARED_BASELINE_EXCLUDED_WORKLOADS:
            continue
        count = _target_count(row, target)
        reserve += count if count is not None else row.get("known_scheduled_requests", 0)
    return reserve


def recovery_later_reserves(config, *, runtime_counts_by_target=None):
    """Reserve later known planned requests and flag work that shares sustained-load quota."""
    later = [name for name in config.checks
             if (name not in CORE_CHECKS or name == "load") and name != "gateway_attribution"]
    if not later:
        return {target.name: (0, False) for target in config.targets}
    plan = count_plan(config.model_copy(update={"checks": later, "restart_target": None}))
    runtime_counts_by_target = runtime_counts_by_target or {}
    default_known = plan["known_per_target"]
    load_reserve = plan["minimum_reserved_per_target"] - default_known
    result = {}
    for target in config.targets:
        known = plan.get("known_target_counts", {}).get(target.name, default_known)
        planned_identity = {row["id"]: _target_count(row, target.name)
                            for row in plan["rows"] if row["id"] in {"gateway_policy", "gateway_access"}}
        overrides = runtime_counts_by_target.get(target.name, {})
        effective_identity = {name: overrides.get(name, count) for name, count in planned_identity.items()}
        adjustment = sum(count - planned_identity[name] for name, count in effective_identity.items())
        has_later_work = any(name not in effective_identity or effective_identity[name] for name in later)
        result[target.name] = (known + load_reserve + adjustment, has_later_work)
    return result


def _warning_title(row):
    identifier = row["id"]
    check = {"initial": "access", "warm": "access", "context_first_batch": "context",
             "pack_control": "correctness", "pack_loaded": "correctness",
             "limits.stop_control": "cancellation", "backend_cancellation": "cancellation",
             "cancellation_intentional": "cancellation", "cancellation_wait": "cancellation",
             "restart_readiness": "access",
             "recovery_prime": "recovery", "recovery_baseline": "recovery",
             "sustained": "recovery", "recovery_wait": "recovery", "sessions_wait": "sessions"}.get(identifier, identifier)
    if identifier.startswith("load_"):
        check = "load"
    return CATALOGUE_NAMES.get(check, row["title"])


def _time_plan(config: RunConfig | ConfigDraft, rows: list[dict[str, Any]], observations=None, *,
               response: Mapping[str, ResponseBatch] | None = None) -> dict[str, Any]:
    """Describe known traffic time separately from requests at unknown speed."""
    from giraffe.latency import calibrated_context_fixtures, comparable_latency, input_bucket

    if response is None:
        response = {batch.scenario: batch for batch in response_batches(config)}
    components, unknowns, timeline = [], [], []
    timing_phases = []
    uncertain_observations = []
    observation_notes = []
    duration_estimates, duration_runs = {}, {}
    load_warning_groups = {}
    selected = set(config.checks)
    quotas = _request_quotas(config)
    shared_gateway = (not gateway_identities_only(selected) and any(
        _target_count(row, target.name) for row in rows if row["id"] in SHARED_BASELINE_EXCLUDED_WORKLOADS
        for target in config.targets))
    defer_access, defer_policy, defer_attribution, cross_target_attribution = gateway_schedule(config)
    attribution_steps = {"gateway_attribution", "gateway_attribution_preflight", "gateway_attribution_settle"}
    requirements = required_concurrency(config)
    pool = min(requirements["peak"], config.concurrency) if config.concurrency else requirements["peak"]
    shares = {target.name: min(requirements["per_target_peak"], pool) for target in config.targets}

    effective_configs, fixture_metadata = {}, {}

    def effective(check):
        if check not in effective_configs:
            batch = response.get("warm" if check == "serving" else check)
            options = ({"samples": batch.count, "request_timeout_seconds": batch.request_timeout_seconds,
                        "max_output_tokens": batch.max_output_tokens} if batch else config.effective_check(check))
            effective_configs[check] = config.model_copy(update={key: value for key, value in options.items() if key != "limits"})
        return effective_configs[check]

    def fixtures_for(check):
        if check not in fixture_metadata:
            fixture_metadata[check] = builtin_fixtures(effective(check))
        return fixture_metadata[check]

    def pooled_matches(target, queries, entries):
        # Only complete cohorts may participate. Do not invent a complete
        # serving workload from disjoint historical fixtures or load levels.
        signatures = [tuple(sorted(query.items())) for query in queries]
        unique = list(dict.fromkeys(signatures))
        queries = [dict(signature) for signature in unique]
        cohorts = list(dict.fromkeys(entry.get("cohort") for entry in entries))
        complete = []
        for cohort in cohorts:
            source = {target: [entry for entry in entries if entry.get("cohort") == cohort]}
            matches = [comparable_latency(source, target, **query) for query in queries]
            if matches and all(item is not None for item in matches):
                complete.append(cohort)
        source = {target: [entry for entry in entries if entry.get("cohort") in complete]}
        matches = [comparable_latency(source, target, **query) for query in queries]
        if not matches or any(item is None for item in matches):
            return None
        # A shift in any fixture cuts the block for the whole component.
        common = set.intersection(*(set(item.get("cohorts", [item.get("cohort")])) for item in matches))
        drift = any(item.get("drift_detected") for item in matches)
        trending = any(item.get("latency_trending") for item in matches)
        if not common:
            return None
        source = {target: [entry for entry in entries if entry.get("cohort") in common]}
        matches = [comparable_latency(source, target, **query) for query in queries]
        resolved = dict(zip(unique, matches))
        return {"matches": [resolved[signature] for signature in signatures],
                "run_count": len(common), "drift_detected": drift, "latency_trending": trending}

    def measured(target, check, concurrency, specs, source=None):
        entries = (source if source is not None else observations or {}).get(target, [])
        # Logprob requests override global streaming, just as they do in LLMClient.
        use_spec_stream = check == "consistency" and config.consistency.logprobs is not None
        queries = [dict(family=check, concurrency=concurrency,
                        stream=spec.stream if use_spec_stream else config.stream and spec.stream,
                        output_cap=spec.max_tokens, input_bucket=input_bucket(spec.input_chars or 0)) for spec in specs]
        matched = pooled_matches(target, queries, entries)
        if matched:
            converted = [{key: value / 1000 if key.endswith("_ms") and isinstance(value, (int, float))
                          else [item / 1000 for item in value] if key == "quantiles_ms" else value
                          for key, value in item.items()} for item in matched["matches"]]
            return {**matched, **{key: max(item[key] for item in converted) for key in ("p50_ms", "p90_ms")},
                    "min_ms": min(item.get("min_ms", 0) for item in converted), "matches": converted}
        return None

    def observation_note(target, row, observed):
        runs = observed["run_count"]
        if observed.get("latency_trending"):
            uncertain_observations.append(f"{target} · {_warning_title(row)}: latency is trending across recent runs; "
                                          "older measurements cannot support medium confidence.")
        observation_notes.append(f"{target} · {_warning_title(row)}: based on {runs} earlier {'run' if runs == 1 else 'runs'} of this endpoint."
                                 + (" Latency drift detected; only the most recent consistent block is used." if observed["drift_detected"] else ""))

    def time_field(identifier):
        if identifier == "sessions_wait" and config.sessions and config.sessions.sampling and config.sessions.sampling.think_time_seconds:
            return "sessions.sampling.think_time_seconds"
        if identifier.startswith("load_"):
            return "load_test.schedule.duration_seconds"
        if identifier.startswith("pack_"):
            return "request_pack.cases"
        check = {"warm": "serving", "context_first_batch": "context", "recovery_prime": "recovery",
                 "recovery_baseline": "recovery", "limits.stop_control": "cancellation",
                 "backend_cancellation": "cancellation", "cancellation_intentional": "cancellation"}.get(identifier, identifier)
        return {"sessions": "sessions", "consistency": "consistency", "tools": "tool_checks",
                "prefix": "prefix", "prefill": "prefill", "sessions_wait": "sessions.delay_seconds",
                "gateway_access": "gateway_access.request_timeout_seconds",
                "gateway_attribution": "request_timeout_seconds"}.get(check, "test_options." + check)

    def timing_check(identifier):
        if identifier.startswith("load_"):
            return "load"
        if identifier.startswith("multi_user_"):
            return "multi_user"
        if identifier == "warm":
            return "serving" if "serving" in selected else "first_output"
        return {"context_first_batch": "context", "pack_control": "correctness",
                "pack_loaded": "correctness", "limits.stop_control": "cancellation",
                "backend_cancellation": "cancellation", "cancellation_intentional": "cancellation",
                "cancellation_wait": "cancellation", "recovery_prime": "recovery",
                "recovery_baseline": "recovery", "sustained": "recovery",
                "recovery_wait": "recovery", "sessions_wait": "sessions",
                "gateway_attribution_preflight": "gateway_attribution",
                "gateway_attribution_settle": "gateway_attribution"}.get(identifier, identifier)

    def timing_phase(target, row, kind, *, requests=None, batches=None, timeout=0,
                     configured=0, allowance=0, observed=False):
        title = ("Follow-up requests" if row["id"] == "warm" else
                 f"Multi-user · {row['users']} {'user' if row['users'] == 1 else 'users'}"
                 if row["id"].startswith("multi_user_") and "users" in row else row["title"])
        timing_phases.append({"check_id": timing_check(row["id"]), "target": target,
            "id": row["id"], "title": title, "kind": kind, "requests": requests,
            "batches": batches, "request_timeout_seconds": timeout,
            "configured_seconds": configured, "allowance_seconds": allowance,
            "total_seconds": configured + allowance if allowance is not None else None,
            "has_timing_evidence": observed})

    def timing_summaries(phases):
        groups = {}
        for item in phases:
            key = item["check_id"], item["target"]
            group = groups.setdefault(key, {"check_id": key[0], "target": key[1],
                "title": CATALOGUE_NAMES.get(key[0], "Setup and connection"), "phases": {}})
            phase_key = item["id"], item["title"], item["kind"], item["request_timeout_seconds"]
            if phase_key not in group["phases"]:
                group["phases"][phase_key] = {name: value for name, value in item.items()
                                             if name not in {"check_id", "target", "has_timing_evidence"}}
                continue
            phase = group["phases"][phase_key]
            for name in ("requests", "batches", "configured_seconds", "allowance_seconds", "total_seconds"):
                phase[name] = phase[name] + item[name] if phase[name] is not None and item[name] is not None else None
        for group in groups.values():
            group["phases"] = list(group["phases"].values())
            for name in ("configured_seconds", "allowance_seconds", "total_seconds"):
                values = [phase[name] for phase in group["phases"]]
                group[name] = sum(values) if all(value is not None for value in values) else None
            group["unbounded"] = group["total_seconds"] is None
        return list(groups.values())

    def unknown(target, row, count, timeout, bound, *, batches=None):
        item = {"id": row["id"], "title": row["title"], "target": target,
                "requests": count, "request_timeout_seconds": timeout, "timeout_bound_seconds": bound}
        unknowns.append(item)
        timeline.append({**item, "kind": "unknown", "field": time_field(row["id"]),
                         "low_seconds": 0, "high_seconds": bound})
        timing_phase(target, row, "wait" if row["id"].endswith("_wait") else "requests",
                     requests=count, batches=batches if batches is not None else count,
                     timeout=timeout, allowance=bound)

    def setup(target, identifier, title, field, timeout):
        # Setup consumes the run deadline and stays outside the traffic estimate.
        timeline.append({"id": identifier, "title": title, "target": target, "kind": "setup",
                         "field": field, "low_seconds": 0, "high_seconds": timeout, "wait": True})

    @lru_cache(maxsize=256)
    def batch_moments(distributions):
        # For a gather, P(max <= x) = product(F_i(x)). Integrate its
        # survival function for E[max] and E[max**2]. The quantile curve is
        # piecewise linear; midpoint quadrature avoids atoms at repeated values.
        points = sorted({0, *(x for distribution in distributions for x, _ in distribution)})
        grouped = Counter(distributions)

        def cdf(distribution, x):
            index = bisect_right(distribution, (x, math.inf))
            if not index:
                return 0
            if index == len(distribution):
                return 1
            left, right = distribution[index - 1], distribution[index]
            return left[1] + (right[1] - left[1]) * (x - left[0]) / (right[0] - left[0])

        mean = second = third = 0
        for left, right in zip(points, points[1:]):
            step = (right - left) / 16
            for index in range(16):
                x = left + (index + .5) * step
                survival = 1 - math.prod(cdf(distribution, x) ** count
                                        for distribution, count in grouped.items())
                mean += survival * step
                second += 2 * x * survival * step
                third += 3 * x * x * survival * step
        return mean, max(0, second - mean * mean), max(0, third - 3 * mean * second + 2 * mean ** 3)

    @lru_cache(maxsize=256)
    def refill_moments(distributions, count, concurrency):
        # The same FIFO worker pool as runner.group: each completion immediately
        # admits the next request. Fixed draws keep plans reproducible.
        curves = [(tuple(value for value, _ in curve), tuple(q for _, q in curve))
                  for curve in distributions]
        constant = distributions[0][0][0]
        if all(curve[0][0] == curve[-1][0] == constant for curve in distributions):
            return math.ceil(count / concurrency) * constant, 0., 0., None
        rng = random.Random(0)
        durations = []
        simulated = min(count, 2048)
        trials = min(4096, max(256, 131072 // simulated))
        for _ in range(trials):
            available = [0.] * min(concurrency, simulated)
            for index in range(simulated):
                values, quantiles = curves[index % len(curves)]
                q = rng.random()
                right = bisect_right(quantiles, q)
                if not right:
                    duration = values[0]
                elif right == len(values):
                    duration = values[-1]
                else:
                    fraction = (q - quantiles[right - 1]) / (quantiles[right] - quantiles[right - 1])
                    duration = values[right - 1] + fraction * (values[right] - values[right - 1])
                heapq.heapreplace(available, available[0] + duration)
            durations.append(max(available))
        mean = sum(durations) / len(durations)
        variance = sum((value - mean) ** 2 for value in durations) / len(durations)
        third = sum((value - mean) ** 3 for value in durations) / len(durations)
        # Bound planning work for very large counts. The simulated pool retains
        # its startup/drain; remaining independent service work adds at C slots.
        for index, curve in enumerate(distributions):
            extra = (count + len(curves) - 1 - index) // len(curves) - (simulated + len(curves) - 1 - index) // len(curves)
            if extra:
                work_mean, work_variance, work_third = batch_moments((curve,))
                mean += extra * work_mean / concurrency
                variance += extra * work_variance / concurrency ** 2
                third += extra * work_third / concurrency ** 3
        bound = None
        if count > simulated:
            work_mean = work_variance = work_third = 0
            for index, curve in enumerate(distributions):
                requests = (count + len(curves) - 1 - index) // len(curves)
                service_mean, service_variance, service_third = batch_moments((curve,))
                work_mean += requests * service_mean / concurrency
                work_variance += requests * service_variance / concurrency ** 2
                work_third += requests * service_third / concurrency ** 3
            # Graham's list-scheduling bound: W/C <= makespan <=
            # W/C + (1 - 1/C) * longest service time. Keep this coarse range
            # rather than extrapolating away the final partial pool drain.
            bound = (work_mean, work_variance, work_third,
                     (1 - 1 / concurrency) * max(curve[-1][0] for curve in distributions))
        return mean, variance, max(0, third), bound

    def critical(samples=None):
        z = NormalDist().inv_cdf(.995)
        if samples is None:
            return z
        # The variance is learned from finite cohorts, not known. The
        # second-order Cornish-Fisher expansion of Student t uses nu=n-1.
        # Medium confidence already requires n>=15, where this approximation
        # is accurate; sparse cohorts retain their separate low-confidence gate.
        nu = max(1, samples - 1)
        return z + (z ** 3 + z) / (4 * nu) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * nu ** 2)

    def prediction(mean, variance, third, samples=None):
        z = critical(samples)
        uncertainty = z * math.sqrt(variance)
        # Finite small batches have a positively skewed completion time. The
        # first Cornish-Fisher correction retains the normal lower bound and
        # extends the upper tail using measured third moments, not fixed padding.
        tail = (z * z - 1) * third / (6 * variance) if variance else 0
        return max(0, mean - uncertainty), mean + uncertainty + tail

    def distribution(item):
        values = item.get("quantiles_ms")
        if not values:
            return ((item["p50_ms"], .5), (item["p90_ms"], 1))
        points = {index / (len(values) - 1): value for index, value in enumerate(values)}
        # Retain the tail detail between p95 and max in a compact 21-point curve.
        points[.99] = item.get("p99_ms", values[-1])
        return tuple((value, quantile) for quantile, value in sorted(points.items()))

    def finite(target, row, check, count, concurrency=1, specs=None, batches=None, batch_sizes=None, batch_groups=None, source=None):
        options = effective(check)
        configured_concurrency = concurrency
        concurrency = min(concurrency, shares[target])
        explicit_batches = batches is not None
        full, remainder = divmod(count, configured_concurrency)
        batches = (full * math.ceil(configured_concurrency / concurrency)
                   + math.ceil(remainder / concurrency)) if batches is None else batches
        specs = (specs or [])[:count]
        observed = measured(target, check, concurrency, specs, source)
        if observed:
            matches = observed["matches"]
            curves = [distribution(item) for item in matches]
            groups = [range(start, min(count, start + configured_concurrency))
                      for start in range(0, count, configured_concurrency)]
            waves = [list(group)[start:start + concurrency] for group in groups
                     for start in range(0, len(group), concurrency)]
            mean = variance = third = 0
            pool_bound = None
            if not explicit_batches and concurrency > 1:
                mean, variance, third, pool_bound = refill_moments(tuple(curves), count, concurrency)
            for batch in range(batches if explicit_batches or concurrency == 1 else 0):
                if batch_groups is not None:
                    indices = batch_groups[batch]
                elif explicit_batches:
                    size = batch_sizes[batch] if batch_sizes is not None else min(concurrency, count)
                    indices = range(batch * concurrency, batch * concurrency + size)
                else:
                    indices = waves[batch]
                active = [curves[index % len(curves)] for index in indices]
                if active:
                    batch_mean, batch_variance, batch_third = batch_moments(tuple(active))
                    mean += batch_mean
                    variance += batch_variance
                    third += batch_third
            # Include uncertainty in the mean learned from a finite training
            # cohort for either explicit batches or a replenishing pool. This is a 99%
            # prediction interval with a skewed upper tail, not a sum of batch tail bounds.
            minimum_n = min(item.get("effective_n", item["n"]) for item in matches)
            mean += batches * max(item.get("batch_overhead_ms", 0) for item in matches)
            variance += batches ** 2 * max(item.get("batch_overhead_variance_ms2", 0) for item in matches) / 1e6
            variance *= 1 + count / minimum_n
            third *= (1 + count / minimum_n) ** 1.5
            low, high = prediction(mean, variance, third, minimum_n)
            if pool_bound is not None:
                work_mean, work_variance, work_third, drain = pool_bound
                work_mean += batches * max(item.get("batch_overhead_ms", 0) for item in matches)
                work_variance += batches ** 2 * max(item.get("batch_overhead_variance_ms2", 0) for item in matches) / 1e6
                work_variance *= 1 + count / minimum_n
                work_third *= (1 + count / minimum_n) ** 1.5
                work_low, work_high = prediction(work_mean, work_variance, work_third, minimum_n)
                low, high = min(low, work_low), max(high, work_high + drain)
            uncertainty = critical(minimum_n) * math.sqrt(variance)
            item = {"id": row["id"], "title": row["title"], "target": target,
                    "kind": "finite", "requests": count, "concurrency": concurrency,
                    "configured_concurrency": configured_concurrency, "low_seconds": low,
                    "high_seconds": high, "fixed_seconds": 0,
                    "expected_seconds": mean, "prediction_variance": variance, "prediction_third": third,
                    "prediction_samples": minimum_n,
                    "pooled": observed["run_count"] >= 3,
                    **({"upper_bound": True} if pool_bound is not None else {})}
            components.append(item)
            timeline.append({**item, "field": time_field(row["id"])})
            timing_phase(target, row, "requests", requests=count, batches=batches,
                         timeout=options.request_timeout_seconds,
                         allowance=batches * options.request_timeout_seconds, observed=True)
            # With n=150, the chance of missing an independent 2% slow tail is
            # .98**150 < 5%. Smaller pooled cohorts additionally require repeated-run stability.
            runs = observed["run_count"]
            observation_note(target, row, observed)
            pooled = runs >= 3 and minimum_n >= 15
            if observed["drift_detected"] and runs < 5 and minimum_n < 150:
                uncertain_observations.append(f"{target} · {_warning_title(row)}: a recent latency shift requires "
                                              "5 consistent runs or 150 comparable samples before medium confidence can resume.")
            if any("quantiles_ms" not in item for item in matches) or not (minimum_n >= 150 or pooled):
                uncertain_observations.append(f"{target} · {_warning_title(row)}: 150 comparable samples from one run, or at least 15 samples per setting across 3 consistent runs, are required; this component has {minimum_n:g} effective samples across {runs} runs.")
            elif any(item.get("modeled_timing_coverage", item.get("batch_timing_coverage", 0)) < .99 for item in matches):
                uncertain_observations.append(f"{target} · {row['title']}: recorded batch timings must account for at least 99% of traffic time; local scheduling overhead is unmodelled or timing coverage is unavailable.")
            elif not pooled and uncertainty > .4 * mean:
                uncertain_observations.append(f"{target} · {row['title']}: the prediction interval is too wide for medium confidence.")
        else:
            unknown(target, row, count, options.request_timeout_seconds, batches * options.request_timeout_seconds,
                    batches=batches)

    load_sending_extensions = {}
    load_upper_allowance_kind = "upper"

    def fixed(target, row, seconds, field, *, count=1, timeout=0, observed=None, last_gaps=None, minimum_drain=False):
        if not seconds and not timeout:
            return
        drain_high = count * timeout
        gaps = last_gaps or [0] * count
        if observed:
            observation_note(target, row, observed)
        latency = observed["min_ms"] if observed and minimum_drain else observed["p50_ms"] if observed else 0
        drain_low = sum(min(timeout, max(0, latency - gap)) for gap in gaps) if observed else 0
        item = {"id": row["id"], "title": row["title"], "target": target,
                "kind": "fixed", "fixed_seconds": seconds,
                "low_seconds": seconds + drain_low, "high_seconds": seconds + drain_high,
                "drain_uncertainty_seconds": max(0, drain_high - drain_low)}
        components.append(item)
        waiting = row["id"].endswith("_wait") or row["id"] in {
            "gateway_attribution_preflight", "gateway_attribution_settle"}
        timing_phase(target, row, "wait" if waiting else "schedule", batches=count,
                     timeout=timeout, configured=seconds, allowance=drain_high,
                     observed=waiting or bool(observed))
        for index in range(count):
            timeline.append({**item, "title": row["title"] + (f" {index + 1}" if count > 1 else ""),
                             "field": field, "low_seconds": seconds / count + drain_low / count,
                             "high_seconds": seconds / count + timeout,
                             "coverage_high_seconds": seconds / count + (timeout if observed else 0),
                             "stage": index + 1 if count > 1 else None,
                             "wait": row["id"] in {"recovery_wait", "cancellation_wait", "sessions_wait"}})

    # Keep request-breakdown titles stable; duration prose uses readable names.
    time_titles = {"limits.stop_control": "Stop-sequence control", "recovery_baseline": "Recovery baseline",
                   "recovery_prime": "Recovery baseline warm-up"}
    ordered = [{**row, "title": time_titles.get(row["id"], CATALOGUE_NAMES.get(row["id"], row["title"]))} for row in rows]
    # Recovery's sustained window precedes its follow-up probe batch.
    if any(row["id"] == "sustained" for row in ordered):
        sustained = next(row for row in ordered if row["id"] == "sustained")
        ordered.remove(sustained)
        ordered.insert(next(index for index, row in enumerate(ordered) if row["id"] == "recovery"), sustained)
    calibration = next((row for row in ordered if row["id"] == "load_calibration"), None)
    if calibration:
        ordered.remove(calibration)
        ordered.insert(next(index for index, row in enumerate(ordered) if row["id"].startswith("load_")), calibration)
    if any(row["id"] == "context" for row in ordered):
        pack_rows = [row for row in ordered if row["id"] in {"pack_control", "pack_loaded"}]
        ordered = [row for row in ordered if row["id"] not in {"pack_control", "pack_loaded"}]
        after_context = next(index for index, row in enumerate(ordered) if row["id"] == "context") + 1
        ordered[after_context:after_context] = pack_rows
    initial_batch = response.get("initial")
    has_initial = initial_batch is not None
    for target in config.targets:
        has_observations = bool((observations or {}).get(target.name))
        restart_requested = config.restart_target == target.name
        restarting = restart_requested and bool(target.restart_command)
        initial_count = int(has_initial and not restarting)
        if restarting:
            setup(target.name, "restart_hook", "Restart hook", "request_timeout_seconds", config.request_timeout_seconds)
            # Health polling and its inference probe share this timeout.
            setup(target.name, "restart_readiness", "Restart readiness", "readiness_timeout_seconds",
                  config.readiness_timeout_seconds)
        elif initial_count:
            setup(target.name, "initial", "Initial connection allowance", "test_options.access.request_timeout_seconds"
                  if "access" in selected else "test_options.serving.request_timeout_seconds",
                  initial_batch.request_timeout_seconds)
        if config.stream and (restarting or (shared_gateway and not restart_requested)):
            # The ordinary initial request consumes quota; readiness is exempt.
            # Optional streamed evidence uses spare quota and shares one timeout across retries.
            quota = quotas[target.name]
            evidence_reserve = token_evidence_request_reserve(rows, target=target.name)
            if quota is None or quota - initial_count > max(1, evidence_reserve - initial_count):
                setup(target.name, "performance_evidence_probe", "Streamed token and usage support",
                      "request_timeout_seconds", config.request_timeout_seconds)
        for row in ordered:
            name = row["id"]
            count = _target_count(row, target.name)
            if name == "scale_down":
                if config.scale_down and target.name == config.scale_down.target:
                    fixed(target.name, row, 0, "scale_down", timeout=config.scale_down.max_duration_seconds)
                continue
            if name == "recovery_prime" and "cancellation" in selected:
                fixed(target.name, {"id": "recovery_wait", "title": "Recovery cleanup wait"},
                      min(5, config.effective_check("cancellation")["cleanup_seconds"]), "test_options.cancellation.cleanup_seconds")
            if count == 0:
                continue
            check = {"warm": "serving", "pack_control": "correctness",
                     "pack_loaded": "correctness", "context_first_batch": "context",
                     "recovery_prime": "recovery", "recovery_baseline": "recovery",
                     "limits.stop_control": "cancellation", "backend_cancellation": "cancellation",
                     "sustained": "recovery"}.get(name, name)
            if name in {"initial", "restart_readiness"}:
                continue
            if name == "gateway_attribution":
                settings = config.gateway_attribution
                field = "gateway_attribution.settle_seconds"
                if preflight := reader_preflight_bound(config, deferred=cross_target_attribution):
                    fixed(target.name, {"id": "gateway_attribution_preflight", "title": "Gateway reader preflight"},
                          0, field, timeout=preflight)
                timeout = config.request_timeout_seconds
                unknown(target.name, row, count, timeout, count * timeout)
                minimum = POLL_FRACTIONS[-1] * settings.settle_seconds
                settle = {"id": "gateway_attribution_settle", "title": "Gateway spend-log settle",
                          "target": target.name, "kind": "fixed", "fixed_seconds": minimum,
                          "low_seconds": minimum, "high_seconds": settings.settle_seconds}
                components.append(settle)
                timeline.append({**settle, "field": field, "coverage_high_seconds": settings.settle_seconds})
                timing_phase(target.name, settle, "wait", configured=minimum,
                             allowance=settings.settle_seconds - minimum, observed=True)
                continue
            if name == "load_calibration":
                timeout = config.load_test.request_timeout_seconds
                unknown(target.name, row, count, timeout, count * timeout)
                continue
            if name.startswith("load_"):
                points = [p for p in test_points(config.load_test) if p["type"] == name.removeprefix("load_")]
                settings = config.load_test
                entries = (observations or {}).get(target.name, [])
                # Comparable matching requires both quantiles, including for older samples.
                sample_observations = {target.name: [
                    {**entry, "p90_ms": entry.get("p50_ms")}
                    if entry.get("p90_ms") is None or (isinstance(entry["p90_ms"], (int, float))
                                                       and entry["p90_ms"] <= 0) else entry
                    for entry in entries
                ]}
                queries, completion_points = [], []
                sending_estimates = {}
                for point in points:
                    if point["pattern"] != "concurrent":
                        continue
                    extendable = (point["type"] not in {"mixed", "interference"}
                                  and settings.pass_criteria.min_valid_responses > point["level"])
                    if extendable and load_upper_allowance_kind == "upper":
                        load_upper_allowance_kind = "before_extension"
                    shapes = point_shapes(settings, point)
                    completion_points.append((point,len(shapes)))
                    concurrency = min(point["level"], shares[target.name])
                    for shape in shapes:
                        input_size, output_size = shape.split("_")
                        query = dict(family=f"load.{point['type']}.{point['pattern']}",
                            concurrency=concurrency, stream=config.stream,
                            output_cap=getattr(settings.profile,output_size).output_tokens,
                            input_bucket=input_bucket(getattr(settings.profile,input_size).input_tokens*4))
                        queries.append(query)
                        if point["shape"] is None:
                            continue  # A mixed window needs separate evidence for each result group.
                        sample = comparable_latency(sample_observations, target.name, **query)
                        if sample is None:
                            continue
                        latency_ms = sample.get("p90_ms") or 0
                        if latency_ms <= 0:
                            latency_ms = sample["p50_ms"]
                        if latency_ms <= 0:
                            continue
                        # History makes this an estimate even when it predicts no extension.
                        if extendable:
                            load_upper_allowance_kind = "estimate"
                        latency_s = Decimal(str(latency_ms)) / 1000
                        duration = point["configured_window_seconds"]
                        timeout_s = settings.request_timeout_seconds
                        minimum = settings.pass_criteria.min_valid_responses
                        condition = f"{load_shape_label(shape)}, {concurrency} at once"
                        if len(config.targets) > 1:
                            condition = f"{target.name}: {condition}"
                        base = {"target": target.name, "condition": condition, "minimum": minimum}
                        if latency_s >= Decimal(str(timeout_s)):
                            median_s = Decimal(str(sample["p50_ms"])) / 1000
                            kind = "load_timeout_shortfall" if median_s >= Decimal(str(timeout_s)) else "load_timeout_risk"
                            field = "load_test.request_timeout_seconds"
                            load_warning_groups.setdefault((kind, field), []).append({
                                **base, "required_seconds": math.ceil(latency_s * Decimal("1.25")),
                                "latency_s": median_s if kind == "load_timeout_shortfall" else latency_s,
                                "current": timeout_s,
                            })
                            if kind == "load_timeout_shortfall":
                                continue
                        # Slots start at time zero and refill strictly before the cutoff.
                        estimated_requests = math.ceil(Decimal(str(duration)) / latency_s) * concurrency
                        if estimated_requests >= minimum:
                            continue
                        rounds_needed = math.ceil(Decimal(minimum) / concurrency)
                        required = math.floor((rounds_needed - 1) * latency_s) + 1
                        field = "load_test.schedule.duration_seconds"
                        sending_estimates[point["id"]] = required
                        load_sending_extensions[point["id"]] = max(
                            load_sending_extensions.get(point["id"], 0), required - duration
                        )
                        load_warning_groups.setdefault(("load_sample_shortfall", field), []).append({
                            **base, "estimated_requests": estimated_requests, "required_seconds": required,
                            "latency_s": latency_s, "current": duration,
                        })
                observed = pooled_matches(target.name, queries, entries) if queries else None
                if observed and all(item["p50_ms"] > 0 for item in observed["matches"]):
                    estimates, offset = [], 0
                    for point,size in completion_points:
                        p50 = max(item["p50_ms"] for item in observed["matches"][offset:offset+size])/1000
                        estimates.append(point["configured_window_seconds"]*min(point["level"],shares[target.name])/p50)
                        offset += size
                    detail = load_time_plan(config.load_test)["workloads"][name.removeprefix("load_")]
                    # Add known arrivals once; interference remains unknown.
                    duration_estimates.setdefault(name,{})[target.name] = round(sum(estimates)+detail["expected_requests"])
                    duration_runs.setdefault(name,{})[target.name] = observed["run_count"]
                    observation_note(target.name,row,observed)
                for point in points:
                    before = len(timeline)
                    fixed(target.name, row, point["windows"] * sending_estimates.get(point["id"], settings.schedule.duration_seconds),
                          "load_test.schedule.duration_seconds", count=point["windows"], timeout=settings.request_timeout_seconds)
                    for item in timeline[before:]:
                        # Outstanding requests can use their remaining request
                        # timeout after sending stops, even without timing samples.
                        item["coverage_high_seconds"] = item["high_seconds"]
                continue
            if name == "gateway_access":
                settings = config.gateway_access
                timeout = settings.request_timeout_seconds if settings else 0
                unknown(target.name, row, count, timeout, count * timeout)
                continue
            if name.startswith("multi_user_"):
                settings = config.multi_user
                phases = row.get("window_count", 1 + bool(settings.warmup_seconds))
                fixed(target.name, row, row.get("configured_seconds", settings.duration_seconds + settings.warmup_seconds),
                      "multi_user.duration_seconds", count=phases,
                      timeout=config.request_timeout_seconds)
                continue
            if name == "gateway_policy":
                fixed(target.name, row, row.get("configured_seconds", 0),
                      "gateway_policy.duration_seconds", count=1, timeout=0)
                continue
            if name == "sustained":
                options = config.effective_check("recovery")
                from giraffe.fixtures import traffic_fixtures
                heavy = traffic_fixtures(effective("recovery")) if has_observations else {}
                observed = measured(target.name, "recovery", min(options["concurrency"], shares[target.name]),
                                    heavy.get("long_input", []) + heavy.get("long_output", []))
                fixed(target.name, row, options["sustained_seconds"], "test_options.recovery.sustained_seconds",
                      timeout=options["request_timeout_seconds"], observed=observed)
                continue
            if check not in CHECK_OPTION_FIELDS:
                continue
            options = effective(check)
            fixtures = fixtures_for(check) if has_observations else {}
            batch = response.get(name)
            key = (batch.fixture_key if batch else
                   {"recovery_baseline": "sustained", "recovery_prime": "sustained", "recovery": "sustained",
                    "context_first_batch": "context", "limits.stop_control": "limits"}.get(name, name))
            specs = fixtures.get(key, [])
            concurrency = config.effective_check(check).get("concurrency", 1) if check in {"correctness", "json"} else 1
            measurement_source = None
            if name == "context_first_batch":
                # Calibration and measured latency must share a reconstruction profile.
                specs = []
                entries = (observations or {}).get(target.name, [])
                for cohort in dict.fromkeys(entry.get("cohort") for entry in entries):
                    source = {target.name: [entry for entry in entries if entry.get("cohort") == cohort]}
                    candidates = calibrated_context_fixtures(source, target.name, config) or []
                    profile = next((entry.get("context_profile") for entry in source[target.name] if entry.get("family") == "context"), None)
                    compatible = {target.name: [entry for entry in entries if entry.get("context_profile") == profile]}
                    if measured(target.name, check, concurrency, candidates, compatible):
                        specs, measurement_source = candidates, compatible
                        break
            if name == "limits.stop_control":
                specs = [spec for spec in fixtures.get("limits", []) if spec.fixture_id.startswith("limits.stop_control")]
            if name == "cancellation":
                normal = [spec for spec in fixtures.get("limits", []) if spec.cancel_after_ms is None
                          and not spec.fixture_id.startswith("limits.stop_control")]
                normal_count = max(options.samples, len(normal) if has_observations else 2)
                finite(target.name, row, check, normal_count, specs=normal)
                short = fixtures.get("short", [])
                cancelled = sum(spec.cancel_after_ms is not None for spec in fixtures_for("cancellation")["limits"]) if has_observations else 1
                finite(target.name, {**row, "title": "Cancellation health probes"}, check,
                       options.samples + bool(cancelled), specs=short)
                # Intentional cancellation and the deadline self-test are
                # excluded from latency observations. Never infer them from a
                # completed output-control request just because its cap matches.
                unknown(target.name, {"id": "cancellation_intentional", "title": "Cancellation and deadline self-tests"},
                        cancelled + bool(cancelled), options.request_timeout_seconds,
                        (cancelled + bool(cancelled)) * options.request_timeout_seconds)
                continue
            if name == "pack_control" or name == "pack_loaded":
                from types import SimpleNamespace
                from giraffe.question_stack import message_chars, tools_chars
                cap = config.effective_check("correctness")["max_output_tokens"]
                specs = [SimpleNamespace(stream=config.stream, max_tokens=case.max_tokens or cap,
                                         input_chars=sum(map(message_chars, case.messages)) + tools_chars(case.tools))
                         for case in config.request_pack.cases] if has_observations and active_pack(config) else []
                concurrency = config.effective_check("correctness")["concurrency"] if name == "pack_loaded" else 1
            if name == "consistency":
                from giraffe.workloads import consistency_output_cap, consistency_text, spec
                settings = config.consistency
                for shape in settings.shapes:
                    for level in dict.fromkeys([1, *settings.levels]):
                        concurrency = min(level, shares[target.name])
                        requests = (corpus_width(settings) * (settings.repetitions + settings.logprobs.priming_rounds)
                                    if settings.logprobs else settings.prompts_per_shape * sample_count(settings.repetitions, level))
                        specs = []
                        if settings.logprobs:
                            if has_observations:
                                from giraffe.logprob_workload import logprob_fixtures
                                request = logprob_fixtures(options, fixtures)[shape]
                                request.stream = settings.logprobs.response_mode == "stream"
                                specs = [request]
                            rounds = settings.repetitions + settings.logprobs.priming_rounds
                            finite(target.name, row, check, requests, concurrency, specs,
                                   batches=rounds * math.ceil(corpus_width(settings) / concurrency),
                                   batch_sizes=[min(concurrency, corpus_width(settings) - start)
                                                for _ in range(rounds)
                                                for start in range(0, corpus_width(settings), concurrency)])
                        else:
                            for index in range(settings.prompts_per_shape):
                                specs = []
                                if has_observations:
                                    prompt, _ = consistency_text(shape, index, options.context_limit)
                                    specs = [spec(prompt, "consistency", "consistency", max_tokens=consistency_output_cap(options))]
                                finite(target.name, row, check, sample_count(settings.repetitions, level), concurrency, specs)
                continue
            if name == "sessions":
                from giraffe.session_sampling import session_plan, session_value
                from giraffe.workloads import session_prompt, spec
                settings = config.sessions
                sampled = session_plan(settings) if settings.profile == "performance" or settings.sampling else []
                turns = (max(len(plan["turns"]) for plan in sampled) if sampled
                         else len(settings.turns))
                modes = 1 if settings.profile == "performance" else len(settings.modes)
                concurrency = min(settings.sessions, settings.concurrency, shares[target.name])
                waves = math.ceil(settings.sessions / concurrency)
                timeline_start = len(timeline)
                count = count if count is not None else (sum(len(plan["turns"]) for plan in sampled)
                                                        if sampled else settings.sessions * modes * turns)
                truncated = settings.profile != "performance" and settings.modes == ["fixed"] and count < settings.sessions * turns
                pauses = {"id": "sessions_wait", "title": "Conversation pauses"}
                pause_seconds = modes * waves * (turns - 1) * settings.delay_seconds
                if settings.sampling:
                    pause_seconds = sum(turn["think_time_seconds"] for plan in sampled for turn in plan["turns"])
                    unknown(target.name, pauses, None, 0, pause_seconds)
                    unknowns[-1]["reason"] = "Seeded conversation pauses may overlap; elapsed pause time depends on live response timing."
                    timeline[-1]["reason"] = unknowns[-1]["reason"]
                    timeline[-1]["wait"] = True
                elif truncated and pause_seconds:
                    unknown(target.name, pauses, None, 0, pause_seconds)
                    unknowns[-1]["reason"] = f"Conversation history admission determines the pauses (up to {pause_seconds:g} s)."
                    timeline[-1]["wait"] = True
                else:
                    fixed(target.name, pauses, pause_seconds, "sessions.delay_seconds")
                specs = []
                if has_observations and settings.profile != "performance" and settings.modes == ["fixed"] and not truncated:
                    for index in range(settings.sessions):
                        history, value = [], session_value(index, "fixed")
                        for turn, prompt in enumerate(settings.turns):
                            prompt = session_prompt(prompt, turn, value)
                            messages = [*history, {"role": "user", "content": prompt}]
                            chars = sum(len(message["content"]) for message in messages)
                            if chars + settings.max_tokens + 32 > options.context_limit:
                                break
                            request = spec(prompt, "sessions", "sessions", max_tokens=settings.max_tokens)
                            request.input_chars = chars
                            specs.append(request)
                            history = [*messages, {"role": "assistant", "content": value}]
                batch_count = modes * waves * turns
                batch_groups = [[session * turns + turn for session in range(start, min(settings.sessions, start + concurrency))]
                                for _ in range(modes) for start in range(0, settings.sessions, concurrency)
                                for turn in range(turns)]
                finite(target.name, row, check, count, concurrency, specs, batches=batch_count, batch_groups=batch_groups)
                # Session pauses occur between turns, never before the first
                # request. Retain aggregate components for the headline while
                # placing their batches/waits in runtime order for coverage.
                session_timeline = timeline[timeline_start:]
                del timeline[timeline_start:]
                requests = next(item for item in session_timeline if item["id"] == "sessions")
                pause = next((item for item in session_timeline if item["id"] == "sessions_wait"), None)
                for batch in range(batch_count):
                    timeline.append({**requests, "low_seconds": requests["low_seconds"] / batch_count,
                                     "high_seconds": (requests["high_seconds"] / batch_count
                                                      if requests["high_seconds"] is not None else None)})
                    if pause and (batch + 1) % turns:
                        maximum_delay = (max(turn["think_time_seconds"] for plan in sampled for turn in plan["turns"])
                                         if settings.sampling else settings.delay_seconds)
                        timeline.append({**pause, "low_seconds": 0 if truncated or settings.sampling else settings.delay_seconds,
                                         "high_seconds": maximum_delay})
                continue
            if name == "prefix" and has_observations:
                from giraffe.workloads import spec
                settings = config.prefix
                prefix_chars = prefix_trial_input_chars(settings.prefix_chars)
                specs = [spec("x" * prefix_chars, "prefix", "prefix", max_tokens=options.max_output_tokens)]
                for turn in range(settings.history_turns):
                    history_chars = prefix_history_input_chars(turn)
                    if not prefix_admitted(history_chars, options.max_output_tokens, options.context_limit):
                        break
                    specs.append(spec("x" * history_chars, "prefix", "prefix", max_tokens=options.max_output_tokens))
            if name == "tools" and has_observations and not (config.tool_checks and config.tool_checks.conversations):
                from giraffe.models import RequestSpec
                specs = [RequestSpec(fixture_id=case.fixture.fixture_id, scenario="tools", check_ids=["tools"],
                            messages=[message.model_dump() for message in case.fixture.messages],
                            input_chars=sum(len(message.content) for message in case.fixture.messages),
                            max_tokens=options.max_output_tokens, stream=case.mode == "stream")
                         for case in tool_cases(config) if case.kind == "response"]
            if count is None:
                if name == "context":
                    specs = []
                    count = 1 + 2 * next(item["requests_per_target"] for item in rows if item["id"] == "context_first_batch")
                else:
                    unknown(target.name, row, None, options.request_timeout_seconds, None)
                    continue
            finite(target.name, row, check, count, concurrency, specs, source=measurement_source)
            if name == "backend_cancellation":
                options = config.effective_check("cancellation")
                fixed(target.name, {"id": "cancellation_wait", "title": "Cancellation evidence waits"},
                      options["samples"] * options["trace_wait_seconds"], "test_options.cancellation.trace_wait_seconds")

    for row in rows:
        estimates = duration_estimates.get(row["id"], {})
        if len(estimates) == len(config.targets) and len(set(estimates.values())) == 1:
            row["estimated_requests_per_target"] = next(iter(estimates.values()))
            row["estimate_source"] = "from your recent runs" if max(duration_runs[row["id"]].values()) > 1 else "from your last run"

    def phases(items):
        shared, access, policy, attribution = [], [], [], []
        for item in items:
            if defer_access and item["id"] == "gateway_access":
                access.append(item)
            elif defer_policy and item["id"] == "gateway_policy":
                policy.append(item)
            elif defer_attribution and item["id"] in attribution_steps:
                attribution.append(item)
            else:
                shared.append(item)
        return shared, access, policy, attribution

    def combine_phase(items, key):
        totals = [sum(item.get(key, 0) for item in items if item["target"] == target.name) for target in config.targets]
        if not config.overlap_models:
            return sum(totals)
        combined = max(totals, default=0)
        if pool < requirements["peak"]:
            finite = sum(item.get(key, 0) for item in items if item["kind"] == "finite")
            if key == "low_seconds" and pool < len(config.targets):
                combined = max(combined, finite / pool)
            elif key == "high_seconds":
                other = max((sum(item.get(key, 0) for item in items
                             if item["target"] == target.name and item["kind"] != "finite")
                             for target in config.targets), default=0)
                combined = max(combined, other + finite)
        return combined

    def combine(key):
        return sum(combine_phase(phase, key) for phase in phases(components))

    low, high, fixed_seconds = combine("low_seconds"), combine("high_seconds"), combine("fixed_seconds")
    timeline_high = high
    # Independent sequential groups add variances, not interval half-widths.
    # Keep individual component highs in the budget timeline for a conservative
    # completion remedy. Shared-pool overlap retains its contention upper bound.
    if not config.overlap_models or pool >= requirements["peak"]:
        low = high = 0
        for phase in phases(components):
            ranges = []
            for target in config.targets:
                items = [item for item in phase if item["target"] == target.name]
                finite_items = [item for item in items if item["kind"] == "finite" and not item.get("upper_bound")]
                mean = sum(item["expected_seconds"] for item in finite_items)
                # Welch-Satterthwaite df for independent estimated variances keeps
                # one small cohort from setting the df for all sequential work.
                variance = sum(item["prediction_variance"] for item in finite_items)
                df_denominator = sum(item["prediction_variance"] ** 2 / max(1, item["prediction_samples"] - 1)
                                     for item in finite_items)
                samples = 1 + variance ** 2 / df_denominator if df_denominator else None
                finite_low, finite_high = prediction(mean, variance,
                                                    sum(item["prediction_third"] for item in finite_items), samples)
                other = [item for item in items if item["kind"] != "finite" or item.get("upper_bound")]
                ranges.append((sum(item["low_seconds"] for item in other) + finite_low,
                               sum(item["high_seconds"] for item in other) + finite_high))
            low += max((item[0] for item in ranges), default=0) if config.overlap_models else sum(item[0] for item in ranges)
            high += max((item[1] for item in ranges), default=0) if config.overlap_models else sum(item[1] for item in ranges)
    midpoint = (low + high) / 2
    drain_fraction = combine("drain_uncertainty_seconds") / midpoint if midpoint else 0
    fixed_fraction = fixed_seconds / midpoint if midpoint else 0
    if unknowns or uncertain_observations or not components:
        confidence = states.PLAN_CONFIDENCE_LOW
    elif fixed_fraction >= .8 and drain_fraction <= .2:
        confidence = states.PLAN_CONFIDENCE_HIGH
    else:
        confidence = states.PLAN_CONFIDENCE_MEDIUM
    if confidence == states.PLAN_CONFIDENCE_MEDIUM and high - low > midpoint:
        confidence = states.PLAN_CONFIDENCE_LOW
        uncertain_observations.append("The combined duration range is too wide for medium confidence.")
    setup_totals = [sum(item["high_seconds"] for item in timeline
                        if item["target"] == target.name and item["kind"] == "setup") for target in config.targets]
    setup_allowance = max(setup_totals, default=0) if config.overlap_models else sum(setup_totals)
    # Gateway probes have a serial timeout bound per target even without latency samples.
    probe_allowance = 0
    for check, deferred in (("gateway_access", defer_access), ("gateway_attribution", defer_attribution)):
        probe_bounds = [item["timeout_bound_seconds"] for item in unknowns if item["id"] == check]
        parallel_probes = config.overlap_models and (pool >= requirements["peak"]
                                                     or deferred and pool >= len(probe_bounds))
        probe_allowance += max(probe_bounds, default=0) if parallel_probes else sum(probe_bounds)
    budget_high = timeline_high + setup_allowance + probe_allowance
    initial_owner = next((check for check in ("access", "serving", "first_output", "generation")
                          if check in selected), None)
    initial_phases = [{
        "check_id": initial_owner, "target": item["target"], "id": "initial", "title": "Initial request",
        "kind": "requests", "requests": 1, "batches": 1,
        "request_timeout_seconds": item["high_seconds"], "configured_seconds": 0,
        "allowance_seconds": item["high_seconds"], "total_seconds": item["high_seconds"],
        "has_timing_evidence": False,
    } for item in timeline if item["id"] == "initial"]
    check_time_summaries = timing_summaries([*initial_phases, *timing_phases])
    setup_time_summaries = timing_summaries([{
        "check_id": None, "target": item["target"], "id": item["id"], "title": item["title"],
        "kind": "setup", "requests": None,
        "batches": 1, "request_timeout_seconds": item["high_seconds"],
        "configured_seconds": 0, "allowance_seconds": item["high_seconds"],
        "total_seconds": item["high_seconds"], "has_timing_evidence": False,
    } for item in timeline if item["kind"] == "setup" and item["id"] != "initial"])
    # The legacy bounds exclude the initial inference request as connection
    # setup. Its selected-check work still needs evidence for a complete ETA.
    has_complete_time_estimate = bool(timing_phases) and not has_initial and not unknowns and all(
        item["has_timing_evidence"] for item in timing_phases)
    errors, warnings = [], []
    budget = config.max_duration_seconds
    schedule_exceeds_limit = budget is not None and fixed_seconds > budget
    risk_over_budget = False
    if budget is not None:
        cut, first_start = [], None
        cursor_low = cursor_high = cursor_risk = 0
        for phase in phases(timeline):
            phase_start, phase_ends = (cursor_low, cursor_high, cursor_risk), []
            for target in config.targets:
                if config.overlap_models:
                    cursor_low, cursor_high, cursor_risk = phase_start
                for item in (item for item in phase if item["target"] == target.name):
                    if not item.get("wait"):
                        first_start = min(first_start, cursor_low) if first_start is not None else cursor_low
                    estimated = item["low_seconds"] if item["kind"] in {"unknown", "setup"} else item.get("coverage_high_seconds", item["high_seconds"])
                    end_high = cursor_high + estimated
                    cursor_risk = (cursor_risk + item["high_seconds"]
                                   if cursor_risk is not None and item["high_seconds"] is not None else None)
                    risk_over_budget |= cursor_risk is None or cursor_risk > budget
                    if not item.get("wait") and end_high > budget:
                        cut.append(item)
                    cursor_low += item["low_seconds"]
                    cursor_high = end_high
                phase_ends.append((cursor_low, cursor_high, cursor_risk))
            if config.overlap_models:
                cursor_low = max(end[0] for end in phase_ends)
                cursor_high = max(end[1] for end in phase_ends)
                cursor_risk = (None if any(end[2] is None for end in phase_ends)
                               else max(end[2] for end in phase_ends))
        if cut:
            fields = list(dict.fromkeys(["max_duration_seconds", *(item["field"] for item in cut)]))
            fully_known = not unknowns
            suggestion = max(1, math.ceil(budget_high))
            label = f"Use {suggestion:,} s" + ("" if fully_known else " (covers fixed windows only)")
            affected = list(dict.fromkeys(f"{item['target']} · {_warning_title(item)}" + (f" {item['stage']}" if item.get("stage") else "") for item in cut))
            edits = list({item["field"]: {"label": f"Edit {_warning_title(item)}", "field": item["field"]}
                          for item in cut}.values())
            notice = {"kind": "incomplete_coverage", "fields": fields,
                      "values": {"minimum_seconds": fixed_seconds, "max_duration_seconds": budget,
                                 "suggested_seconds": suggestion, "fully_known": fully_known,
                                 "setup_allowance_seconds": setup_allowance},
                      "cut_checks": affected,
                      "actions": ([{"label": label, "field": "max_duration_seconds", "value": suggestion}]
                                  if suggestion > budget else []) + edits,
                      "msg": f"Incomplete coverage: the traffic time limit (Maximum duration) may cut {', '.join(affected)}. " +
                             (f"The full traffic timeline including the initial connection allowance needs up to {budget_high:,g} seconds."
                              if fully_known else "Some request durations are unknown; the suggested limit covers fixed windows only.")}
            if first_start is not None and budget <= first_start:
                errors.append(notice | {"field": fields[0], "loc": ["body", fields[0]]})
            else:
                warnings.append(notice)
        if budget_high > budget or risk_over_budget:
            # One short sentence on what may happen and what to change; each check's allowance is in details.
            # Allowances longer than the limit are possibilities (a request reaching its timeout), never forecasts.
            details, timeouts = [], set()
            limit = f"{budget:,g} s limit"
            risk_components = [item for item in timeline if item["kind"] in {"setup", "unknown"}
                               and (item["high_seconds"] is None or item["high_seconds"] > 0)]
            for item in (item for item in risk_components if item["kind"] == "setup"):
                title = ((CHECK_NAMES["access"] if "access" in selected else "Initial connection") if item["id"] == "initial"
                         else item["title"])
                what = "the first request" if item["id"] == "initial" else "this step"
                timeouts.add(item["high_seconds"])
                details.append(f"{title} for {item['target']}: {what} may wait up to {item['high_seconds']:,g} s if the server is slow to respond."
                               if item["high_seconds"] <= budget else
                               f"{title} for {item['target']}: {what} alone could use the whole {limit} if the server is slow to respond "
                               f"(its timeout is {item['high_seconds']:,g} s).")
            unknown_checks = {(timing_check(item["id"]), item["target"]) for item in unknowns}
            unmeasured = False
            for group in check_time_summaries:
                if (group["check_id"], group["target"]) not in unknown_checks:
                    continue
                unmeasured = True
                label = f"{group['target']} · {group['title']}"
                group_timeouts = {item["request_timeout_seconds"] for item in group["phases"] if item["kind"] == "requests"}
                timeouts.update(group_timeouts)
                if group["unbounded"]:
                    details.append(f"{label} has an unknown workload size and request speed; "
                                   "its completion time cannot be bounded.")
                elif group["configured_seconds"] or any(phase["kind"] == "wait" for phase in group["phases"]):
                    details.append(f"{label}: {group['configured_seconds']:,g} s configured schedule plus up to "
                                   f"{group['allowance_seconds']:,g} s of request and wait allowances "
                                   f"({group['total_seconds']:,g} s in total)." if group["total_seconds"] <= budget else
                                   f"{label}: {group['configured_seconds']:,g} s configured schedule; its request and wait "
                                   f"allowances could take it past the {limit} only if the server is slow.")
                else:
                    deadline = (f"{next(iter(group_timeouts)):,g} s timeout" if len(group_timeouts) == 1
                                else "request and wait allowances")
                    details.append(f"{label}: no timing measurements yet; up to {group['total_seconds']:,g} s "
                                   f"if every request reaches its {deadline}." if group["total_seconds"] <= budget else
                                   f"{label}: no timing measurements yet; it could run past the {limit} "
                                   f"only if its requests reach their {deadline}.")
            if has_complete_time_estimate and high > budget:
                message = (f"The estimated traffic duration may exceed Maximum duration ({budget:,g} s), leaving checks unfinished. "
                           "Raise Maximum duration or select fewer checks.")
            elif schedule_exceeds_limit:
                message = (f"The configured test schedule already exceeds Maximum duration ({budget:,g} s), leaving checks unfinished. "
                           "Raise Maximum duration or shorten the test schedules.")
            else:
                timeouts.discard(None)
                # Never quote an allowance longer than the run's own limit as a wait that will happen.
                wait = ("the request timeout is longer than the whole run limit" if timeouts and max(timeouts) > budget
                        else f"a request may wait up to its {max(timeouts):,g} s timeout" if timeouts
                        else "request timeout and drain allowances add time")
                message = (f"If the server is slow, some checks may not finish within Maximum duration ({budget:,g} s): {wait}"
                           + ("; Giraffe has no timing measurements for some checks yet" if unmeasured else "")
                           + ". Raise Maximum duration or lower the request timeout if that matters.")
            warnings.append({"kind": "estimate_risk",
                             "fields": list(dict.fromkeys(["max_duration_seconds", *(item["field"] for item in risk_components)])),
                             "components": risk_components, "check_time_summaries": check_time_summaries,
                             "setup_time_summaries": setup_time_summaries,
                             "schedule_exceeds_limit": schedule_exceeds_limit,
                             "could_exceed_limit": not schedule_exceeds_limit,
                             "msg": message, "details": details})
    reasons = [f"{item['target']} · {item['title']}: " + (item["reason"] if "reason" in item else
               (("up to " if item.get("upper_bound") else "") + f"{item['requests']:,} requests at unknown speed (up to {item['timeout_bound_seconds']:g} s if every request hits its {item['request_timeout_seconds']:g} s timeout)"
                if item["requests"] is not None else "workload size and request speed are unknown")) for item in unknowns]
    load_sample_warnings = []
    for (kind, field), conditions in load_warning_groups.items():
        required = max(item["required_seconds"] for item in conditions)
        first = conditions[0]
        current = first["current"]
        if kind == "load_timeout_shortfall":
            if len(conditions) == 1:
                message = (f"{first['condition']}: recent responses typically take about {first['latency_s']:.1f} s, "
                           f"longer than the {current:g} s request timeout, so most will time out.")
            else:
                details = "; ".join(
                    f"{item['condition']} (about {item['latency_s']:.1f} s)" for item in conditions
                )
                message = (f"{len(conditions)} conditions typically take longer than the {current:g} s "
                           f"request timeout, so most responses will time out: {details}.")
            message += f" Raise the request timeout to at least {required} s."
            label = f"Set timeout to {required} s"
        elif kind == "load_timeout_risk":
            minimum = first["minimum"]
            if len(conditions) == 1:
                message = (f"{first['condition']}: at least 1 in 10 recent responses took longer than the "
                           f"{current:g} s request timeout (90th percentile about {first['latency_s']:.1f} s), "
                           f"so some may time out and the test may miss its {minimum} required valid responses.")
            else:
                details = "; ".join(
                    f"{item['condition']} (90th percentile about {item['latency_s']:.1f} s)" for item in conditions
                )
                message = (f"{len(conditions)} conditions had at least 1 in 10 recent responses longer than the "
                           f"{current:g} s request timeout, so some may time out and miss the {minimum} "
                           f"required valid responses: {details}.")
            message += f" Raise the request timeout to at least {required} s."
            label = f"Set timeout to {required} s"
        else:
            minimum = first["minimum"]
            if len(conditions) == 1:
                message = (f"{first['condition']}: about {first['estimated_requests']} of the {minimum} "
                           f"required valid responses can start in {current:g} s "
                           f"(recent responses take about {first['latency_s']:.1f} s).")
            else:
                same_minimum = all(item["minimum"] == minimum for item in conditions)
                threshold = f"the {minimum} required valid responses" if same_minimum else "their required valid responses"
                details = "; ".join(
                    f"{item['condition']} (about {item['estimated_requests']}" +
                    ("" if same_minimum else f" of {item['minimum']}") + ")" for item in conditions
                )
                message = (f"{len(conditions)} conditions may get fewer than {threshold} "
                           f"in {current:g} s: {details}.")
            continuation = (f"as needed (about {required} s)" if len(conditions) > 1 else f"to about {required} s")
            message += (f" Giraffe will extend sending {continuation}; "
                        f"set “Send new requests for” to {required} s to plan for it.")
            label = f"Set to {required} s"
        load_sample_warnings.append({
            "kind": kind, "fields": [field], "msg": message,
            "values": {field: current,
                       **({"estimated_requests": min(item["estimated_requests"] for item in conditions)}
                          if kind == "load_sample_shortfall" else {}),
                       "min_valid_responses": min(item["minimum"] for item in conditions),
                       "conditions": [{key: item[key] for key in
                                       ("target", "condition", "estimated_requests", "required_seconds") if key in item}
                                      for item in conditions]},
            "actions": [{"label": label, "field": field, "value": required}],
        })
    known = bool(components) or not unknowns
    states.check_plan_confidence(confidence)
    return {"estimated_seconds": round(midpoint, 3) if known else None,
            "has_complete_time_estimate": has_complete_time_estimate,
            "check_time_summaries": check_time_summaries, "setup_time_summaries": setup_time_summaries,
            "schedule_exceeds_limit": schedule_exceeds_limit,
            "could_exceed_limit": budget is not None and not schedule_exceeds_limit and (budget_high > budget or risk_over_budget),
            "estimated_low_seconds": math.floor(math.nextafter(low * 1000, math.inf)) / 1000 if known else None,
            "estimated_high_seconds": math.ceil(math.nextafter(high * 1000, -math.inf)) / 1000 if known else None,
            "worst_case_seconds": round(high, 3) if known else None,
            "minimum_seconds": fixed_seconds, "time_components": components,
            "unknown_time_components": unknowns, "confidence": confidence,
            "confidence_details": {"fixed_fraction": fixed_fraction, "drain_uncertainty_fraction": drain_fraction,
                                   "insufficient_observations": list(dict.fromkeys(uncertain_observations))},
            "time_timeline": [item for phase in phases(timeline) for item in phase], "budget_high_seconds": budget_high,
            "estimate_exclusions": ["setup/connection", "AI evaluation", "report generation"],
            "time_bound_reasons": reasons, "time_estimate_assumptions": ([
                "Finite request groups model immediate replenishment from comparable recorded distributions; explicit batch barriers retain batch maxima. Large variable pools use conservative work/drain bounds. A nominal 99% prediction interval combines service variance and finite-cohort uncertainty across sequential groups, with Student-t and measured-skew corrections. Medium confidence requires 150 samples from one run or at least 15 samples per setting across 3 consistent runs, at least 99% accounted timing coverage (including small measured inter-batch overhead only after 3 runs), no unknown components and a combined relative half-width at most 50% (single-run components also require a prediction half-width at most 40%). Each run has equal total weight, so recent runs weigh no less than older runs; pooling stops at a detected latency shift."
            ] if any(item["kind"] == "finite" for item in components) else []) + list(dict.fromkeys(observation_notes)) +
                (["Confidence remains low because these components have unknown duration: " +
                  ", ".join(dict.fromkeys(item["title"] for item in unknowns)) + "."] if unknowns else []) +
                ([f"Request deadlines after sending stops contribute {combine('drain_uncertainty_seconds'):g} seconds of uncertainty; more latency samples cannot remove that configured bound."]
                 if confidence == states.PLAN_CONFIDENCE_LOW and drain_fraction > .2 else []),
            "errors": errors, "time_warnings": warnings, "load_sample_warnings": load_sample_warnings,
            "load_sending_extensions": load_sending_extensions,
            "load_upper_allowance_kind": load_upper_allowance_kind}


def _context_window_article(value):
    leading = f"{value:,}".split(",")[0]
    return "an" if leading.startswith("8") or leading in {"11", "18"} else "a"


def _count_state(config: RunConfig | ConfigDraft, *,
                 include_saved_warnings: bool = False,
                 pack_details: dict[str, Any] | None = None,
                 context_windows: dict[str, dict] | None = None,
                 response: Mapping[str, ResponseBatch] | None = None) -> dict[str, Any]:
    """Count complete fixed work before hard caps; leave adaptive totals unknown.

    Rows account for shared controls only once. ``known`` includes only exact
    fixed portions, and evaluator calls share the dataset preview's count rules.
    The optional preview avoids rebuilding request-pack schedules in the API.
    """
    if context_windows is None:
        context_windows = getattr(config, "_preflight_context_windows", None) or {}
    effective_windows = {}
    for target in config.targets:
        entry = (context_windows or {}).get(target.name)
        observation = ({"deployment": {"fields": {"serving.context_limit": {"reported": {
            "value": entry["value"], "provenance": entry["source"]}}}}} if entry else None)
        value, _ = observed_context_window(target, observation)
        if value is not None:
            effective_windows[target.name] = {"value": value, "source": entry["source"] if entry else "configuration"}
    selected = set(config.checks)
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    target_count = len(config.targets)
    attribution_counts = {target.name: configured_probe_count(config, target) for target in config.targets}
    quotas = _request_quotas(config)
    concurrency_warnings = config.concurrency_notices()
    warnings.extend(notice["msg"] for notice in concurrency_warnings)

    def add(identifier: str, count: int | None, summary: str, *,
            source: str = "generated examples", kind: str = "exact", title: str | None = None):
        rows.append({"id": identifier, "title": title or CHECK_NAMES.get(identifier, identifier),
                     "requests_per_target": count, "kind": kind, "source": source,
                     "summary": summary})

    def warn_output_space(title, output, context, output_field="max_output_tokens", context_field="context_limit"):
        if output >= context:
            warnings.append(
                f"{title}: {output_field}={output} leaves no room for the prompt within "
                f"{context_field}={context}. Reduce {output_field}, or set {context_field} to a larger "
                "window only if the model supports it. Servers that reserve prompt and output space may reject these requests.")

    if "scale_down" in selected and config.scale_down:
        settings = config.scale_down
        maximum = settings.max_requests
        add("scale_down", None, f"One external removal on {settings.target}; at most {maximum} requests within {settings.max_duration_seconds:g} seconds, subject to shared run limits.", kind="bounded")
        quota = quotas[settings.target]
        rows[-1].update(max_requests=maximum, max_duration_seconds=settings.max_duration_seconds, target=settings.target,
            effective_request_upper_bound=min(maximum, quota) if quota is not None else maximum,
            effective_duration_upper_bound=min(settings.max_duration_seconds, config.max_duration_seconds)
                if config.max_duration_seconds is not None else settings.max_duration_seconds)
        if quota is not None and quota < maximum:
            warnings.append(f"Scale-down continuity on {settings.target} shares a request allowance of {quota}; its full scenario can offer up to {maximum} requests.")
        if config.max_duration_seconds is not None and config.max_duration_seconds < settings.max_duration_seconds:
            warnings.append(f"Scale-down continuity can observe for up to {settings.max_duration_seconds:g} seconds; the shared {config.max_duration_seconds:g}-second run limit can end it earlier.")
    # Only fixture cardinalities are needed. Keep context filler small even if
    # the operator has configured a very large context limit.
    fixtures = builtin_fixtures(config.model_copy(update={"context_limit": 128}))
    if response is None:
        response = {batch.scenario: batch for batch in response_batches(config)}
    initial_batch = response.get("initial")
    initial = initial_batch is not None
    first_case = config.restart_first_case if sends_restart_first_case(config) else None
    # The chosen question replaces the built-in request on the restarted target; other targets still send it.
    if (initial_batch or config.restart_target) and (first_case is None or initial_batch and len(config.targets) > 1):
        preparation_batch = initial_batch or initial_response_batch(config)
        owner = preparation_batch.output_cap_check
        warn_output_space("Initial connection" if initial else "Restart readiness",
                          preparation_batch.max_output_tokens, config.context_limit,
                          f"test_options.{owner}.max_output_tokens" if owner else "max_output_tokens")
    elif warm_batch := response.get("warm"):
        # Otherwise covered by the warning above, because both take the same limit.
        owner = warm_batch.output_cap_check
        warn_output_space("Warm requests", warm_batch.max_output_tokens, config.context_limit,
                          f"test_options.{owner}.max_output_tokens" if owner else "max_output_tokens")
    if first_case is not None:
        index, case = next((index, case) for index, case in enumerate(config.request_pack.cases)
                           if case.fixture_id == first_case)
        warn_output_space("First request after restart", restart_first_settings(config)["max_output_tokens"], config.context_limit,
                          "max_output_tokens" if case.max_tokens is None else f"request_pack.cases.{index}.max_tokens")
    if initial_batch:
        add("initial", initial_batch.count,
            "One generated request checks the connection. Time to first text uses this same request.",
            title=CHECK_NAMES["access"])
    if config.restart_target:
        add("restart_readiness", None,
            f"GET readiness polls for {config.restart_target}, then " + (
                "one inference probe outside the request budget." if first_case is None else
                f"your question {first_case} as the first request, outside the request budget. It is sent once more "
                "only if it times out or the server is not ready to answer it."),
            kind="bounded", title="Restart readiness")
    if warm_batch := response.get("warm"):
        add("warm", warm_batch.count, "Repeated connection requests reused to compare response timing and mixed-length requests.",
            title=CHECK_NAMES["serving"])
    for check in ("access", "serving", "first_output"):
        if check in selected:
            add(check, 0, "Reuses requests from the other selected checks; adds no requests.")

    if generation_batch := response.get("generation"):
        add("generation", generation_batch.count, f"{generation_batch.count} copies of the generated passage.")

    pack_selected = config.request_source == "request_pack" and bool(selected & {"load", "correctness"})
    pack = active_pack(config)
    details = pack_details if pack_details is not None else pack_summary(config) if pack else None
    for check in sorted(selected & {"generation", "context", "correctness", "json",
                                   "cancellation", "recovery", "prefix"}):
        if pack_selected and check == "correctness":
            continue
        if check == "generation":
            owner = generation_batch.output_cap_check
            warn_output_space(CHECK_NAMES[check], generation_batch.max_output_tokens, config.context_limit,
                              f"test_options.{owner}.max_output_tokens" if owner else "max_output_tokens")
            continue
        options = config.effective_check(check)
        overrides = config.test_options.get(check)
        output_field = (f"test_options.{check}.max_output_tokens" if overrides and overrides.max_output_tokens is not None
                        else "max_output_tokens")
        context_field = (f"test_options.{check}.context_limit" if overrides and overrides.context_limit is not None
                         else "context_limit")
        warn_output_space(CHECK_NAMES[check], options.get("max_output_tokens", config.max_output_tokens),
                          options.get("context_limit", config.context_limit), output_field, context_field)
    if pack_selected and "correctness" in selected:
        count = len(config.request_pack.cases) if pack else None
        add("pack_control", count, "Sends each of your questions once. The answer and arrival checks reuse these results."
            if pack else "Add your questions to calculate their request count.",
            source="your dataset", kind="exact" if pack else "bounded", title=SERIAL_PASS)
        if not pack:
            warnings.append("The selected dataset is empty; request counts and run readiness are incomplete.")

    if pack_selected and "correctness" in selected and "load" not in selected and pack:
        concurrency = config.effective_check("correctness")["concurrency"]
        count = max(len(config.request_pack.cases), concurrency)
        add("pack_loaded", count, "Repeats your questions at the configured concurrency.",
            source="your dataset", title=repeat_pass_label(concurrency))

    if "context" in selected:
        context_options = config.effective_check("context")
        # Bound preview construction without consuming the reserved output room.
        preview_context = min(context_options["context_limit"], context_options["max_output_tokens"] + 512)
        context_shapes = builtin_fixtures(config.model_copy(update={
            **{key: value for key, value in context_options.items() if key != "limits"},
            "context_limit": preview_context}))["context"]
        count = max(context_options["samples"], len(context_shapes))
        add("context_first_batch", count, "The first generated context batch.", title="Initial context cases")
        add("context", 0,
            "Prompts are sized locally with the selected tokenizer; Automatic resolves the model name with a built-in fallback. Server usage determines actual input-size coverage.",
            kind="exact")

    if "correctness" in selected:
        if pack_selected:
            add("correctness", 0, "Uses each question's first result; adds no requests when arrival traffic is also selected.",
                source="your dataset")
        elif config.custom_fixtures:
            add("correctness", None,
                "Built-in questions plus a local custom-fixture file; its case count is unknown without importing the file.",
                source="generated examples and your local fixture file", kind="bounded")
        else:
            count = max(config.effective_check("correctness")["samples"], len(fixtures["correctness"]))
            add("correctness", count, f"{count} requests using {len(fixtures['correctness'])} generated questions with known answers.")
    if "json" in selected:
        count = max(config.effective_check("json")["samples"], len(fixtures["json"]))
        add("json", count, f"{count} generated structured-answer requests.")

    server_counts = {}
    if "cancellation" in selected:
        options = config.effective_check("cancellation")
        recipe = {step.scenario: step for step in cancellation_recipe(options, fixtures["limits"])}
        add("limits.stop_control", recipe["stop_control"].count, "One full-output control for stop-sequence enforcement.")
        count = sum(step.count for step in recipe.values() if step.scenario != "stop_control")
        add("cancellation", count, "Output/stop controls, a pre-cancellation baseline, a client cancellation, a client deadline self-test and follow-up health requests.")
        server_counts = {target.name: server_request_bound(options["samples"], probe_runtime(config, target))
                         for target in config.targets}
        if bound := max(server_counts.values()):
            add(BACKEND_STEP, bound,
                "Each probe sends a cancellation and a follow-up. Only Ollama also sends an uncancelled reference.",
                kind="bounded", title="Backend cancellation verification")
            if len(set(server_counts.values())) > 1:
                rows[-1].update(target_request_counts=server_counts,
                                target_kinds={name: "bounded" if count else "exact" for name, count in server_counts.items()})
    if "recovery" in selected:
        options = config.effective_check("recovery")
        later_reserves = recovery_later_reserves(config)
        minimum_recovery = 2 * options["samples"] + max(options["limits"]["min_samples"], options["concurrency"] * 2)
        # The server-stop row is an upper bound decided at run time; like main's unplanned row it does not
        # reduce warm-up eligibility, only makes the warm-up kind uncertain for targets it may reach.
        warmup_threshold = {target: later_reserves[target][0] + minimum_recovery + sum(
            _target_count(row, target) or 0 for row in rows if row["id"] != BACKEND_STEP) for target in quotas}
        eligible = {target: int(quota is None or quota > warmup_threshold[target]) for target, quota in quotas.items()}
        different_eligibility = len(set(eligible.values())) > 1
        # Per target: only earlier rows that may send it an unknown number of requests make its warm-up uncertain.
        kinds = {target: "bounded" if any(eligible.values()) and config.max_requests is not None and (different_eligibility or any(
                     _target_kind(row, target) != "exact" and _target_count(row, target) != 0 for row in rows)) else "exact"
                 for target in quotas}
        add("recovery_prime", max(eligible.values()), "One baseline warm-up when remaining target/run budget exceeds later fixed work, both probe batches and the minimum load batch.",
            kind="bounded" if "bounded" in kinds.values() else "exact", title="Recovery baseline warm-up")
        if different_eligibility:
            rows[-1]["target_request_counts"] = eligible
        if len(set(kinds.values())) > 1:
            rows[-1]["target_kinds"] = kinds
        add("recovery_baseline", options["samples"], "Matched quiet controls before sustained load.")
        add("recovery", options["samples"], "Fixed follow-up health requests after sustained load.")
        if options["sustained_seconds"] > 0:
            add("sustained", None,
                f"Response pace determines the number of load batches during {options['sustained_seconds']:g} seconds.",
                kind="bounded", title="Sustained load")
    if "gpu" in selected:
        add("gpu", 0, "Observes metrics without adding inference requests.", source="configured metrics endpoint")
    if "prefix" in selected:
        settings = config.prefix
        prefix_options = config.effective_check("prefix")
        context_limit = prefix_options["context_limit"]
        output_cap = prefix_options["max_output_tokens"]
        # Include the 32-character nonce, newline, filler/instruction and trial suffix.
        prefix_chars = prefix_trial_input_chars(settings.prefix_chars)
        if not prefix_admitted(prefix_chars, output_cap, context_limit):
            add("prefix", 0, "Estimated prefix input plus output/template reserves exceeds context_limit; no prefix requests are admitted.")
            warnings.append(
                f"Prefix coverage will be unfinished: the estimated prefix input, template reserve and "
                f"max_output_tokens={output_cap} exceed context_limit={context_limit}. Set test_options.prefix.max_output_tokens "
                "to a smaller prefix-specific allowance, reduce max_output_tokens or prefix.prefix_chars, or set "
                "test_options.prefix.context_limit to a larger window only if the model supports it.")
        else:
            history = sum(prefix_admitted(prefix_history_input_chars(turn), output_cap, context_limit)
                          for turn in range(settings.history_turns))
            add("prefix", 2 * settings.repeats + history,
                f"{2 * settings.repeats} shared/independent prefix controls and {history} fixed-history requests admitted by the token estimate.")
    if "prefill" in selected:
        settings = config.prefill
        add("prefill", len(settings.input_tokens) * (settings.cold_repeats + 1),
            f"{len(settings.input_tokens)} prompt lengths × ({settings.cold_repeats} unique prompts + 1 exact repeat), one at a time.")
        for target in config.targets:
            window = effective_windows.get(target.name)
            too_long = [length for length in settings.input_tokens
                        if window is not None and length + settings.max_tokens > window["value"]]
            if too_long:
                warnings.append(
                    f"Prompt processing speed: {', '.join(f'{length:,}' for length in too_long)}-token prompts plus the "
                    f"{settings.max_tokens}-token output cap may exceed the {target.name} server's {window['value']:,}-token "
                    "context window. Giraffe skips a length only if its prepared prompt plus the output cap exceeds the window.")

    # Only previews need file warnings. Counting requests must not reopen the fixture file.
    if include_saved_warnings:
        warnings.extend(image_warnings(config))

    load_plan = load_time_plan(config.load_test) if "load" in selected else {}
    load_warnings = []
    if load_plan:
        if include_saved_warnings:
            load_plan["saved_shape_warnings"] = saved_shape_warnings(config)
            load_warnings.extend({"fields": [], "msg": warning}
                                 for warning in load_plan["saved_shape_warnings"])
        for kind, detail in load_plan["workloads"].items():
            count = None if detail["unknown_requests"] else detail["expected_requests"]
            add(f"load_{kind}", count, f"{detail['test_points']} tests, {detail['windows']} sending windows; "
                f"{detail['configured_load_seconds']:g} s sending plus up to {detail['finish_allowance_seconds']:g} s finishing. "
                + ("Completion-driven request count is unknown." if detail["unknown_requests"] else
                   "Poisson requests are approximate." if detail["approximate"] else "Scheduled arrivals are exact."),
                title=detail["title"], kind="duration" if detail["unknown_requests"] else "estimate" if detail["approximate"] else "exact",
                source="your dataset" if config.request_source == "request_pack" else "saved questions" if config.custom_fixtures else "generated token-target prompts")
            rows[-1]["expected_scheduled_requests"] = detail["expected_requests"]
            rows[-1]["known_scheduled_requests"] = detail["known_scheduled_requests"]
            rows[-1]["approximate"] = detail["approximate"]
        if config.request_source != "request_pack" and not config.custom_fixtures:
            add("load_calibration", 0, "Prompts use the selected local tokenizer; Automatic resolves the model name with a built-in fallback. Preparation sends no inference requests.", title="Local prompt preparation", kind="exact")
            floors = {}
            for size, variant in calibration_keys(config.load_test):
                floors[size] = max(floors.get(size, 0), prompt_overhead(variant))
            for size, floor in floors.items():
                target = getattr(config.load_test.profile, size).input_tokens
                if target < floor:
                    load_warnings.append({"fields": [f"load_test.profile.{size}.input_tokens"],
                        "msg": f"{size.capitalize()} input target {target} is below the minimum prompt length "
                               f"(≈{floor} tokens); local tokenization reports the actual input length."})
        criteria = config.load_test.pass_criteria
        if criteria.max_first_answer_ms is None and criteria.max_completion_ms is None:
            load_warnings.append({"fields":["load_test.pass_criteria.max_first_answer_ms","load_test.pass_criteria.max_completion_ms"],
                "msg":"Measure only: a first-answer or completion limit is required to establish highest tested accepted capacity."})
        for index, target in enumerate(config.targets):
            fields = ["load_test.profile.long.input_tokens", f"targets.{index}.deployment.serving.context_limit"]
            window = effective_windows.get(target.name)
            entry = (context_windows or {}).get(target.name)
            if window is None:
                load_warnings.append({"kind": "context_window_unknown", "target": target.name, "fields": fields,
                    "msg": "Context window unknown. Giraffe cannot verify that the planned inputs and output caps fit together. "
                           "You can still start the run, or set the server's context window to check first."})
            if entry:
                configured, _ = observed_context_window(target)
                if configured is not None and configured != entry["value"]:
                    load_warnings.append({"kind": "context_window_conflict", "target": target.name, "fields": fields,
                        "msg": f"The {target.name} server reports {_context_window_article(entry['value'])} {entry['value']:,}-token context window; the configuration says {configured:,}. Giraffe uses the reported value."})
            if window is not None:
                own = config.load_test
                seen_shapes = set()
                for point in test_points(own):
                    for shape in point_shapes(own, point):
                        if shape in seen_shapes:
                            continue
                        seen_shapes.add(shape)
                        a, b = shape.split("_")
                        need = getattr(own.profile, a).input_tokens + getattr(own.profile, b).output_tokens
                        if need > window["value"]:
                            context = (f"the {target.name} server's configured context window is {window['value']:,} tokens"
                                       if window["source"] == "configuration" else
                                       f"the {target.name} server reports {_context_window_article(window['value'])} {window['value']:,}-token context window")
                            load_warnings.append({"kind": "context_window_exceeded", "target": target.name,
                                "fields": [f"load_test.profile.{a}.input_tokens", f"load_test.profile.{b}.output_tokens"],
                                "msg": f"{load_shape_label(shape)} needs {need:,} tokens; {context}. Giraffe will block those Load test points instead of sending them."})
        if config.max_requests is not None and load_plan["expected_scheduled_requests"]*target_count > config.max_requests:
            load_warnings.append({"fields":["max_requests","load_test.schedule.duration_seconds","load_test.patterns.rates"],
                "msg":"Expected scheduled Load test requests exceed the total request budget; some tests will be truncated.",
                "values":{"expected_scheduled_requests":load_plan["expected_scheduled_requests"]*target_count,"max_requests":config.max_requests}})
        warnings.extend(w["msg"] for w in load_warnings)
    if "multi_user" in selected:
        from giraffe.multi_user import _planned_observation
        settings = config.multi_user
        windows = _planned_observation(settings, include_offers=False)["windows"]
        for level in settings.levels:
            phases = [window for window in windows if window["population"] == level]
            seconds = sum(window["planned_duration_seconds"] for window in phases)
            add(f"multi_user_{level}", None,
                f"{level} persistent users share the run request slots across {len(phases)} explicit windows "
                f"({seconds:g} s including warmup). Each request drains within its ordinary timeout.",
                source="isolated conversations" if settings.conversations else "generated token-target prompts",
                kind="duration", title=f"Multi-user · {level} users")
            rows[-1].update(users=level, simultaneous_limit=config.concurrency,
                            configured_seconds=seconds, window_count=len(phases), scenarios=settings.scenarios,
                            scheduled_offers=sum(window.get("scheduled_offers", 0) for window in phases))
    if "sessions" in selected:
        settings = config.sessions
        if settings.profile == "performance":
            from giraffe.session_sampling import session_plan
            maximum = sum(len(plan["turns"]) for plan in session_plan(settings))
            add("sessions", maximum if settings.sampling else None,
                f"{maximum} planned turns; prior responses and history admission determine whether all can be sent.",
                source="configured performance conversations and live history",
                kind="exact" if settings.sampling else "bounded")
        else:
            fixed = sum(fixed_session_turns(settings, index, config.effective_check("sessions")["context_limit"])
                        for index in range(settings.sessions)) if "fixed" in settings.modes else 0
            if "live" in settings.modes:
                add("sessions", None,
                    f"{fixed} fixed-history requests and up to {settings.sessions * len(settings.turns)} live requests; actual final-answer lengths determine live history admission.",
                    source="configured session prompts and saved/live history", kind="bounded")
            else:
                add("sessions", fixed,
                    "Fixed seeded histories with exact character admission; failed responses or shared budgets can stop sessions early.",
                    source="configured session prompts and seeded fixed history")
    if "consistency" in selected:
        settings = config.consistency
        levels = len(set([1, *settings.levels]))
        count = len(settings.shapes) * settings.prompts_per_shape * sum(
            sample_count(settings.repetitions, level) for level in set([1, *settings.levels]))
        if settings.logprobs:
            count = len(settings.shapes) * levels * corpus_width(settings) * (settings.repetitions + settings.logprobs.priming_rounds)
            add("consistency", count, f"{settings.repetitions} measured rounds plus {settings.logprobs.priming_rounds} priming rounds per shape and level; {corpus_width(settings)} fixed corpus requests per round. {settings.logprobs.response_mode.capitalize()} responses with logprobs enabled; client overlap does not prove server batching.")
        else:
            add("consistency", count, f"At least {settings.repetitions} repeats of {settings.prompts_per_shape} distinct prompts per shape and level, rounded up to full load groups, including sequential controls once.")
    if "tools" in selected:
        conversations = config.tool_checks.conversations if config.tool_checks else []
        attempts = config.effective_check("tools")["samples"]
        add("tools", sum(case.planned for case in tool_cases(config)),
            f"Each tool fixture in each selected mode, attempted {attempts} time{'' if attempts == 1 else 's'}; the forced diagnostic runs once. "
            "A case whose first attempt ends in a request error is not repeated. Conversation counts are upper bounds: expected calls plus one final answer; invalid or repeated calls stop a conversation early. No tools execute.",
            source="configured tool fixtures" if config.tool_checks and (config.tool_checks.fixtures or conversations) else "generated examples",
            kind="bounded" if conversations else "exact")

    if "gateway_access" in selected:
        access_counts = {target.name: configured_access_probe_count(config, target) for target in config.targets}
        counts = set(access_counts.values())
        count = next(iter(counts)) if len(counts) == 1 else None
        add("gateway_access", count,
            "At most one serial request per declared case with a configured identity. "
            "Both allow and deny evidence are required for a complete policy observation.",
            source="declared LiteLLM access cases")
        if count is None:
            rows[-1]["target_request_counts"] = access_counts

    if "gateway_policy" in selected:
        settings = config.gateway_policy
        if settings is None:
            add("gateway_policy", 0, "Gateway policy unavailable: declare identities, policy and offered work.",
                source="not configured", kind="exact")
        elif not settings.supported:
            add("gateway_policy", 0, "Gateway policy unavailable: selected gateway or capability is unsupported.",
                source="unsupported capability", kind="exact")
        else:
            add("gateway_policy", sum(user.requests for user in settings.users),
                "Bounded requests per declared identity; stops at policy duration or shared run limits.",
                source="fixed identical non-streaming policy probes", kind="exact")
            rows[-1].update(users=len(settings.users), simultaneous_limit=config.concurrency,
                            configured_seconds=settings.duration_seconds)

    if "gateway_attribution" in selected:
        counts = set(attribution_counts.values())
        count = next(iter(counts)) if len(counts) == 1 else None
        add("gateway_attribution", count,
            "Marked identity probes use spare request budget after shared workloads on configured endpoints."
            if any(counts) else "Attribution is unavailable without a supported reader and all selected aliases.",
            source="configured test identity references")
        if count is None:
            rows[-1]["target_request_counts"] = attribution_counts

    sample_counts = {}
    if "prefix" in selected:
        sample_counts["prefix.repeats (excluding first use)"] = config.prefix.repeats - 1
    if "consistency" in selected:
        if config.consistency.logprobs:
            sample_counts["consistency.logprob measured samples"] = config.consistency.repetitions * corpus_width(config.consistency)
        else:
            sample_counts["consistency.repetitions"] = config.consistency.repetitions
    if "sessions" in selected:
        sample_counts["sessions.sessions"] = config.sessions.sessions
    for name, count in sample_counts.items():
        check = name.split(".")[0]
        minimum = config.effective_check(check)["limits"]["min_samples"]
        if count < minimum:
            warnings.append(f"{CATALOGUE_NAMES[check]}: {name}={count:,} is below min_samples={minimum:,}; this check cannot qualify.")

    judging = details["judging"] if details else None
    evaluator = {"active": bool(judging and judging["active"]),
                 "call_upper_bound": judging["planned_call_upper_bound"] if judging else 0,
                 "judge_count": judging["judge_count"] if judging else 0,
                 "ready": judging["ready"] if judging else True,
                 "readiness_errors": judging["readiness_errors"] if judging else []}
    if evaluator["active"]:
        warnings.append("AI judge calls run separately from the target request budget and send cases and generated answers to each judge.")
        warnings.extend(evaluator["readiness_errors"])
    if config.request_source == "request_pack" and not pack_selected and first_case is None:
        warnings.append("Your dataset is inactive: select Answer correctness or Capacity under load to use it.")
    if config.overlap_models and target_count > 1:
        warnings.append("Models run at the same time and share Max concurrency. Their actual overlap depends on when request slots become free.")
    known_counts, planned_counts, counted = {}, {}, {}
    unknown = any(_target_count(row, target) is None for row in rows for target in quotas)
    for target in quotas:
        counts = [_target_count(row, target) for row in rows]
        known_counts[target] = sum(row.get("known_scheduled_requests", count or 0
                                           if _target_kind(row, target) == "exact" else 0)
                                   for row, count in zip(rows, counts))
        if not unknown:
            planned_counts[target] = sum(counts)
        counted[target] = sum(count if count is not None else row.get("expected_scheduled_requests", 0)
                              for row, count in zip(rows, counts))
    known = min(known_counts.values())
    # Known planned charged requests exclude exempt probes, the optional
    # performance-evidence reserve, and adaptive traffic.
    known_total = sum(known_counts.values())
    planned = next(iter(planned_counts.values())) if len(set(planned_counts.values())) == 1 else None
    planned_total = sum(planned_counts.values()) if planned_counts else None
    estimated = any(row["kind"] == "estimate" for row in rows)
    kind = ("bounded" if unknown or any(_target_kind(row, target) == "bounded" for row in rows for target in quotas)
            else "estimate" if estimated else "exact")
    adaptive_estimates = {}
    if config.max_requests is not None and "recovery" in selected and config.effective_check("recovery")["sustained_seconds"] > 0:
        adaptive_estimates["sustained"] = max(config.effective_check("recovery")["limits"]["min_samples"],
            config.effective_check("recovery")["concurrency"] * 2)
    estimated_total = max(counted.values()) + sum(adaptive_estimates.values())
    # A workload row may contain both unknown refills and a known arrival
    # schedule. Preserve the additive schedule in the run headline as well as
    # in the drawer; Poisson expectations remain explicitly approximate.
    scheduled_extra = sum(row.get("expected_scheduled_requests", 0)
                          - row.get("known_scheduled_requests", 0) for row in rows)
    headline_count = known_total + scheduled_extra * target_count
    request_count_label = ("Unknown + " if unknown and headline_count else "Unknown" if unknown else "")
    if headline_count or not unknown:
        request_count_label += f"{'≈ ' if scheduled_extra or estimated else ''}{headline_count:,.0f}"
    def edit_field(row):
        identifier = row["id"]
        if identifier.startswith("load_"):
            return "load_test.schedule.duration_seconds"
        if identifier.startswith("pack_"):
            return "request_pack.cases"
        if identifier == "gateway_access":
            return "gateway_access.cases"
        if identifier in {"prefix", "prefill", "sessions", "consistency"} | SHARED_BASELINE_EXCLUDED_WORKLOADS:
            return identifier
        if identifier == "tools":
            return "tool_checks"
        if identifier in {"initial", "warm"}:
            return "test_options.serving"
        if identifier in {"recovery_prime", "recovery_baseline", "recovery", "sustained"}:
            return "test_options.recovery"
        if identifier in {"limits.stop_control", "cancellation", "backend_cancellation"}:
            return "test_options.cancellation"
        return "test_options." + ("context" if identifier == "context_first_batch" else identifier)

    def required_cap(counts):
        # A remainder slot goes to each earlier endpoint before the next one.
        return max(((count - 1) * target_count + index + 1
                    for index, count in enumerate(counts.values()) if count), default=0)

    exact_limit = required_cap(planned_counts) if kind == "exact" else None
    coverage_counts = planned_counts if exact_limit is not None else known_counts
    if load_plan or any(server_counts.values()):
        # A suggested budget must include finite probe and calibration allowances, even when
        # adaptive traffic elsewhere in the run makes the full request count unknown.
        calibration = sum(row["requests_per_target"] or 0 for row in rows if row["id"] == "load_calibration")
        coverage_counts = {target: math.ceil(planned_counts.get(target, count + calibration + server_counts.get(target, 0)))
                           for target, count in known_counts.items()}

    compatibility_quotas, compatibility_attempts = {}, {}
    gateway_rows = [row for row in rows if row["id"] in SHARED_BASELINE_EXCLUDED_WORKLOADS]
    if config.stream and gateway_rows:
        gateway_only = gateway_identities_only(selected)
        for target in config.targets:
            restart = config.restart_target == target.name
            probes = sum(_target_count(row, target.name) or 0 for row in gateway_rows)
            if not probes or (restart and not target.restart_command) or (gateway_only and not restart):
                continue
            initial_count = int(initial and not restart)
            shared_reserve = token_evidence_request_reserve(rows, target=target.name)
            compatibility_floor = max(initial_count + 1, shared_reserve)
            count = max(coverage_counts[target.name], shared_reserve + probes) - int(initial and restart)
            # The runtime skips setup below this floor. Above it, the gateway
            # probes may need extra quota to allow for the bounded setup retries.
            if count > compatibility_floor:
                compatibility_quotas[target.name] = count + MAX_TOKEN_EVIDENCE_PROBE_ATTEMPTS
                quota = quotas[target.name]
                if quota is not None:
                    compatibility_attempts[target.name] = min(MAX_TOKEN_EVIDENCE_PROBE_ATTEMPTS,
                                                              max(0, quota - compatibility_floor))
    suggested_counts = coverage_counts | compatibility_quotas
    if "recovery" in selected and any(server_counts.values()):
        # The new quota can enable a previously omitted warm-up. Include gateway retries
        # before checking the threshold, even when sustained traffic has no fixed count.
        for target, count in suggested_counts.items():
            if not eligible[target] and count > warmup_threshold[target]:
                suggested_counts[target] += 1
    required = required_cap(suggested_counts)
    attribution_limit = required if any(attribution_counts[target] for target in compatibility_quotas) else None

    request_warnings = []
    affected_targets = []
    for target, quota in quotas.items():
        if quota is None:
            continue
        compatibility_risk = compatibility_quotas.get(target, 0) > quota
        if known_counts[target] + server_counts.get(target, 0) > quota or planned_counts.get(target, 0) > quota or compatibility_risk:
            elapsed, cut, fixed_cut = 0, [], False
            affected_targets.append((target, quota))
            for row in rows:
                row_count = _target_count(row, target) or row.get("known_scheduled_requests", 0)
                elapsed += row_count
                if not row_count:
                    continue
                if elapsed > quota:
                    cut.append(row)
                    fixed_cut = True
                elif (compatibility_risk and row["id"] in SHARED_BASELINE_EXCLUDED_WORKLOADS
                      and elapsed + compatibility_attempts[target] > quota):
                    cut.append(row)
            if compatibility_risk and not cut:
                cut.append(next(row for row in reversed(gateway_rows) if _target_count(row, target)))
            fields = list(dict.fromkeys(["max_requests", *[edit_field(row) for row in cut]]))
            titles = list(dict.fromkeys(_warning_title(row) for row in cut))
            edits = list({(action["label"], action["field"]): action for action in [
                {"label": f"Edit {_warning_title(row)}", "field": edit_field(row)} for row in cut]}.values())
            if fixed_cut or not compatibility_risk:
                message = (f"{target}: incomplete coverage for {', '.join(titles)}; "
                           f"the planned requests exceed this endpoint's share of the request limit (Maximum requests: {quota:,}).")
            else:
                message = f"{target}: {', '.join(titles)} may run out of request quota (Maximum requests: {quota:,})."
            if compatibility_risk:
                message += (f" Allow for up to {MAX_TOKEN_EVIDENCE_PROBE_ATTEMPTS} streamed compatibility attempts "
                            "before the optional gateway probes.")
            request_warnings.append({"kind": "incomplete_coverage", "fields": fields,
                "values": {"max_requests": config.max_requests, "required_request_limit": required, "quota": quota},
                "cut_checks": [row["id"] for row in cut], "msg": message,
                "actions": [{"label": f"Use {required:,} total requests", "field": "max_requests", "value": required},
                            *edits]})
            warnings.append(message)
        # Server probes and the warm-up they can displace have finite allowances.
        finite = {BACKEND_STEP, "recovery_prime"} if server_counts.get(target) else set()
        target_open = any(_target_count(row, target) != 0 and (_target_count(row, target) is None or _target_kind(row, target) != "exact")
                          for row in rows if row["id"] not in finite)
        if target_open and config.max_requests < 20 * estimated_total:
            message = f"{target}: duration-based or adaptive traffic can exhaust the request budget and leave checks unfinished."
            request_warnings.append({"kind": "adaptive_risk", "fields": ["max_requests"], "msg": message})
            warnings.append(message)
    # One correction for the shared run budget, with each endpoint's cut work
    # retained as explanation data for both the sidebar and Review.
    grouped = []
    for warning_kind in ("incomplete_coverage", "adaptive_risk"):
        notices = [item for item in request_warnings if item["kind"] == warning_kind]
        if not notices:
            continue
        if len(notices) == 1:
            grouped.append(notices[0])
            continue
        combined = {**notices[0], "msg": " ".join(item["msg"] for item in notices),
                    "fields": list(dict.fromkeys(field for item in notices for field in item["fields"]))}
        if warning_kind == "incomplete_coverage":
            combined["cut_checks"] = list(dict.fromkeys(check for item in notices for check in item["cut_checks"]))
            combined["targets"] = [{"target": target, "quota": quota, "cut_checks": item["cut_checks"]}
                                   for (target, quota), item in zip(affected_targets, notices)]
            combined["values"] = {**combined["values"], "quotas": quotas}
            combined["actions"] = list({(action.get("field"), action.get("value")): action
                                        for item in notices for action in item["actions"]}.values())
        grouped.append(combined)
        warnings = [item for item in warnings if item not in {notice["msg"] for notice in notices}]
        warnings.append(combined["msg"])
    request_warnings = grouped
    return {"rows": rows, "response": response, "warnings": warnings, "load_plan": load_plan, "load_warnings": load_warnings,
            "concurrency_warnings": concurrency_warnings, "request_warnings": request_warnings,
            "effective_windows": effective_windows, "kind": kind, "planned": planned,
            "planned_total": planned_total, "planned_counts": planned_counts, "known_counts": known_counts,
            "known": known, "known_total": known_total, "estimated_total": estimated_total,
            "adaptive_estimates": adaptive_estimates, "exact_limit": exact_limit,
            "suggested_limit": required if affected_targets and any(server_counts.values()) else None,
            "attribution_limit": attribution_limit, "quotas": quotas, "evaluator": evaluator,
            "request_count_label": request_count_label, "pack_selected": pack_selected,
            "minimum_reserved": known + (minimum_reservation(config.load_test) if load_plan else 0)}


def count_plan(config: RunConfig | ConfigDraft, *,
               pack_details: dict[str, Any] | None = None,
               context_windows: dict[str, dict] | None = None,
               _response: Mapping[str, ResponseBatch] | None = None) -> dict[str, Any]:
    """Request counts and budget reserves, without the duration estimator."""
    state = _count_state(config, pack_details=pack_details, context_windows=context_windows, response=_response)
    known_counts, attribution_limit = state["known_counts"], state["attribution_limit"]
    return {"rows": state["rows"], "planned_total": state["planned_total"],
            "known_per_target": state["known"], "known_total": state["known_total"],
            **({"known_target_counts": known_counts} if len(set(known_counts.values())) > 1 else {}),
            "minimum_reserved_per_target": state["minimum_reserved"],
            "required_request_limit": state["exact_limit"],
            **({"suggested_request_limit": state["suggested_limit"]} if state["suggested_limit"] else {}),
            "conservative_requests_per_target": state["estimated_total"],
            "adaptive_estimates": state["adaptive_estimates"],
            **({"attribution_request_limit": attribution_limit} if attribution_limit is not None else {})}


def image_warnings(config: RunConfig | ConfigDraft) -> list[str]:
    """Say how many saved questions send images, and what their unknown size means for the plan."""
    from giraffe.fixtures import custom_fixtures_used, load_custom_fixtures
    from giraffe.question_stack import question_images

    if active_pack(config):
        count = sum(question_images(case.messages) > 0 for case in config.request_pack.cases)
    elif custom_fixtures_used(config):
        try:
            count = sum(question_images(spec.messages) > 0 for spec in load_custom_fixtures(config.custom_fixtures))
        except (OSError, ValueError):
            return []  # The run reports a missing or invalid file itself.
    else:
        return []
    if not count:
        return []
    message = (f"{count} saved question{'' if count == 1 else 's'} include{'s' if count == 1 else ''} images. "
               "Prompt sizes and time estimates count text only; the server reports image tokens after a request.")
    if "load" in config.checks or "multi_user" in config.checks:
        message += (" Load traffic sends image questions only when no question of known size fits the input length. "
                    "To load-test images, use a file with only image questions.")
    return [message]


def request_plan(config: RunConfig | ConfigDraft, *,
                 pack_details: dict[str, Any] | None = None, observations=None,
                 context_windows: dict[str, dict] | None = None) -> dict[str, Any]:
    """Full preview plan: request counts plus duration estimates, warnings and settings."""
    state = _count_state(config, pack_details=pack_details, context_windows=context_windows,
                         include_saved_warnings=True)
    (rows, warnings, load_plan, load_warnings, concurrency_warnings, request_warnings, effective_windows,
     kind, planned, planned_total, planned_counts, known_counts, known, known_total, estimated_total,
     adaptive_estimates, exact_limit, attribution_limit, quotas, evaluator, request_count_label,
     pack_selected, minimum_reserved) = (state[key] for key in (
        "rows", "warnings", "load_plan", "load_warnings", "concurrency_warnings", "request_warnings",
        "effective_windows", "kind", "planned", "planned_total", "planned_counts", "known_counts", "known",
        "known_total", "estimated_total", "adaptive_estimates", "exact_limit", "attribution_limit", "quotas",
        "evaluator", "request_count_label", "pack_selected", "minimum_reserved"))
    timing = _time_plan(config, rows, observations, response=state["response"])
    predicted_extensions = timing.pop("load_sending_extensions")
    allowance_kind = timing.pop("load_upper_allowance_kind")
    if load_plan:
        load_plan.update(load_time_plan(config.load_test, predicted_extensions=predicted_extensions))
        load_plan["upper_allowance_kind"] = allowance_kind
        load_plan["upper_allowance_label"] = {
            "upper": "Upper allowance including request deadlines",
            "before_extension": "Upper allowance before any window extension",
            "estimate": "Estimated duration including request deadlines",
        }[allowance_kind]
    sample_warnings = timing.pop("load_sample_warnings")
    load_warnings.extend(sample_warnings)
    warnings.extend(notice["msg"] for notice in sample_warnings)
    warnings.extend(notice["msg"] for notice in timing["time_warnings"] if notice["msg"] not in warnings)
    for notice in [*concurrency_warnings, *load_warnings,
                   *request_warnings, *timing["time_warnings"]]:
        fields = notice.get("fields", [])
        if fields:
            notice.setdefault("actions", [{"label": "Edit settings", "fields": fields}])
            if "values" not in notice:
                values = {}
                for field in fields:
                    setting = config
                    for part in field.split("."):
                        setting = getattr(setting, part, None)
                    if type(setting) in {int, bool} or type(setting) is float and math.isfinite(setting):
                        values[field] = setting
                    elif isinstance(setting, list) and all(type(item) in {int, float} and math.isfinite(item) for item in setting):
                        values[field] = setting
                notice["values"] = values
    from .arrival_history import guidance as arrival_guidance
    from .correctness_history import guidance as correctness_guidance
    arrival_history = arrival_guidance(config, observations)
    correctness_history = correctness_guidance(config, observations)
    warnings.extend(row["message"] for row in arrival_history if row["status"] == "warning")
    warnings.extend(row["message"] for row in correctness_history if row["status"] == "warning")
    first_settings = restart_first_settings(config)
    return {**timing, "context_windows": effective_windows, "arrival_history": arrival_history, "correctness_history": correctness_history,
            "count_kind": kind, "planned_per_target": planned,
            **({"request_count_label": request_count_label} if load_plan else {}),
            "planned_total": planned_total,
            **({"planned_target_counts": planned_counts} if planned_counts and planned is None else {}),
            **({"known_target_counts": known_counts} if len(set(known_counts.values())) > 1 else {}),
            "conservative_requests_per_target": estimated_total, "adaptive_estimates": adaptive_estimates,
            "load_test": load_plan,
            "request_settings": {check: (pack_settings(config) if check == "correctness" and pack_selected
                                         else config.effective_check(check)) for check in config.checks},
            **({"restart_first_request_settings": first_settings} if first_settings else {}),
            # On a single restarted target the chosen question replaces the built-in request.
            **({"initial_request_settings": config.effective_initial()}
               if first_settings is None or len(config.targets) > 1 else {}),
            "baseline_comparison": {"regression_percent": config.limits.regression_percent,
                                    "regression_rate_points": config.limits.regression_rate_points,
                                    "field": "limits.regression_percent",
                                    "fields": {"timing": "limits.regression_percent",
                                               "rates": "limits.regression_rate_points"}},
            "configured_load_seconds": load_plan.get("configured_load_seconds", 0),
            "load_warnings": load_warnings, "concurrency_warnings": concurrency_warnings,
            "required_concurrency": required_concurrency(config),
            "minimum_reserved_per_target": minimum_reserved,
            "known_per_target": known, "known_total": known_total,
            "request_warnings": request_warnings, "request_limit": config.max_requests, "memory_limit_bytes": config.max_memory_mb * 1024**2,
            "memory_limit_label": "Maximum memory (RAM growth during this run)",
            "required_request_limit": exact_limit,
            **({"suggested_request_limit": state["suggested_limit"]} if state["suggested_limit"] else {}),
            **({"attribution_request_limit": attribution_limit} if attribution_limit is not None else {}),
            "target_quotas": quotas, "rows": rows, "evaluator": evaluator, "warnings": warnings}
