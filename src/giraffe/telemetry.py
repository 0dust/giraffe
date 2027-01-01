"""Bounded runtime metrics scrapes; shared observations never imply causality."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import ssl
import time
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial

import httpx

from giraffe import clock, outbound, reason_codes as rc
from . import states
from .caps import (
    MAX_DEPLOYMENT_HISTORY, MAX_METRICS_BODY_BYTES, MAX_METRICS_LABELS,
    MAX_METRICS_LABEL_CHARS,
)
from giraffe.deployment import redact_url, sanitize
from .models import MAX_SCALE_DOWN_SNAPSHOTS

logger = logging.getLogger(__name__)

# Public snapshot reasons emitted by the Prometheus parser.
TELEMETRY_SNAPSHOT_REASONS = {
    states.TELEMETRY_EMPTY_RESPONSE: "Successful response contains no usable statistics; system health and instrumentation state unknown.",
    states.TELEMETRY_ABSENT_FAMILIES: "Relevant metric families absent; missing is unknown, not zero.",
    states.TELEMETRY_UNSUPPORTED_FORMAT: "Unrecognized metrics format or runtime profile.",
    states.TELEMETRY_STALE_SAMPLES: "Only stale source samples were returned.",
}


# Exact names and units, not substring guesses. Profiles are explicit runtime contracts.
# vLLM V1: vllm/v1/metrics/loggers.py; legacy: engine/metrics.py.
V1 = {
    "vllm:kv_cache_usage_perc": ("cache_occupancy", "gauge", "fraction"),
    "vllm:num_requests_running": ("running", "gauge", "requests"),
    "vllm:num_requests_waiting": ("waiting", "gauge", "requests"),
    "vllm:num_preemptions_total": ("preemptions", "counter", "events"),
    "vllm:prefix_cache_hits_total": ("prefix_hits", "counter", "tokens"),
    "vllm:prefix_cache_queries_total": ("prefix_queries", "counter", "tokens"),
    "vllm:time_to_first_token_seconds_sum": ("server_ttft_sum", "counter", "seconds"),
    "vllm:time_to_first_token_seconds_count": ("server_ttft_count", "counter", "requests"),
    "vllm:time_to_first_token_seconds_bucket": ("server_ttft_bucket", "counter", "requests"),
    "vllm:prompt_tokens_total": ("prompt_tokens", "counter", "tokens"),
    "vllm:generation_tokens_total": ("generated_tokens", "counter", "tokens"),
}
LEGACY = V1 | {
    "vllm:gpu_cache_usage_perc": ("cache_occupancy", "gauge", "fraction"),
    "vllm:cpu_cache_usage_perc": ("cpu_cache_occupancy", "gauge", "fraction"),
}
# Optional V1 counters: vLLM v0.30.0 v1/spec_decode/metrics.py.
SPEC_DECODE = {
    "vllm:spec_decode_num_drafts_total": ("spec_decode_drafts", "counter", "drafts"),
    "vllm:spec_decode_num_draft_tokens_total": ("spec_decode_draft_tokens", "counter", "tokens"),
    "vllm:spec_decode_num_accepted_tokens_total": ("spec_decode_accepted_tokens", "counter", "tokens"),
    "vllm:spec_decode_num_accepted_tokens_per_pos_total": ("spec_decode_accepted_tokens_per_pos", "counter", "tokens"),
}
PROMPT_SOURCE_COUNTER = "vllm:prompt_tokens_by_source_total"
PROMPT_SOURCE_FAMILY = "prompt_tokens_by_source"
PROMPT_SOURCES = {
    "local_compute": "Computed locally",
    "local_cache_hit": "Local cache hits",
    "external_kv_transfer": "External KV transfers",
}
# vLLM v0.32.0 and later, v1/metrics/loggers.py: cached tokens by the tier that held them, counted at admission.
CACHED_PROMPT_SOURCE_COUNTER = "vllm:prompt_tokens_cached_by_source_total"
CACHED_PROMPT_SOURCE_CREATED = "vllm:prompt_tokens_cached_by_source_created"
CACHED_PROMPT_SOURCE_FAMILY = "prompt_tokens_cached_by_source"
CACHED_PROMPT_SOURCES = {
    "device": "Already on device",
    "host": "Restored from RAM (host pool)",
    "disk": "Restored from disk",
    "p2p": "From another server",
    "external_unspecified": "Source not reported",
}
# In the order they spend the series budget.
SOURCE_COUNTERS = {PROMPT_SOURCE_COUNTER: PROMPT_SOURCES, CACHED_PROMPT_SOURCE_COUNTER: CACHED_PROMPT_SOURCES}
V1 = V1 | SPEC_DECODE | {PROMPT_SOURCE_COUNTER: (PROMPT_SOURCE_FAMILY, "counter", "tokens"),
                         CACHED_PROMPT_SOURCE_COUNTER: (CACHED_PROMPT_SOURCE_FAMILY, "counter", "tokens")}
# SGLang v0.5.22 (baa9befa3815), srt/observability/metrics_collector.py:
# scheduler gauges, NOT cumulative counters. Acceptance length includes the bonus token.
SGLANG_SPEC_DECODE = {
    "sglang:spec_accept_length": ("spec_decode_sglang_acceptance_length", "gauge", "tokens/forward"),
    "sglang:spec_accept_rate": ("spec_decode_sglang_acceptance_ratio", "gauge", "fraction"),
}
OPTIONAL_SPEC_DECODE = SPEC_DECODE | SGLANG_SPEC_DECODE
SGLANG = {
    "sglang:token_usage": ("cache_occupancy", "gauge", "fraction"),
    "sglang:num_running_reqs": ("running", "gauge", "requests"),
    "sglang:num_queue_reqs": ("waiting", "gauge", "requests"),
    "sglang:num_retracted_requests_total": ("retractions", "counter", "requests"),
    "sglang:num_retracted_reqs": ("retractions_current", "gauge", "requests"),
    "sglang:cache_hit_rate": ("prefix_hit_rate", "gauge", "fraction"),
    "sglang:cached_tokens_total": ("cached_tokens", "counter", "tokens"),
    "sglang:prompt_tokens_total": ("prompt_tokens", "counter", "tokens"),
    "sglang:time_to_first_token_seconds_sum": ("server_ttft_sum", "counter", "seconds"),
    "sglang:time_to_first_token_seconds_count": ("server_ttft_count", "counter", "requests"),
    "sglang:time_to_first_token_seconds_bucket": ("server_ttft_bucket", "counter", "requests"),
}
SGLANG = SGLANG | SGLANG_SPEC_DECODE
# Exact metric contracts from the source used for the live Apple Silicon run.
SGLANG_REFERENCE = ("SGLang 44bc47886 srt/observability/metrics_collector.py; "
                    "speculative gauges: v0.5.22 baa9befa3815, same module")
LLAMACPP = {
    "llamacpp:requests_processing": ("running", "gauge", "requests"),
    "llamacpp:requests_deferred": ("waiting", "gauge", "requests"),
    "llamacpp:prompt_tokens_total": ("prompt_tokens", "counter", "tokens"),
    "llamacpp:tokens_predicted_total": ("generated_tokens", "counter", "tokens"),
}
LMDEPLOY = {
    "lmdeploy:num_requests_running": ("running", "gauge", "requests"),
    "lmdeploy:num_requests_waiting": ("waiting", "gauge", "requests"),
    "lmdeploy:gpu_cache_usage_perc": ("cache_occupancy", "gauge", "fraction"),
    "lmdeploy:prefix_cache_hit_rate": ("prefix_hit_rate", "gauge", "fraction"),
    "lmdeploy:cached_tokens_total": ("cached_tokens", "counter", "tokens"),
    "lmdeploy:prompt_tokens_total": ("prompt_tokens", "counter", "tokens"),
    "lmdeploy:generation_tokens_total": ("generated_tokens", "counter", "tokens"),
}
TGI = {
    "tgi_request_queue_duration_sum": ("server_queue_sum", "counter", "seconds"),
    "tgi_request_queue_duration_count": ("server_queue_count", "counter", "requests"),
    "tgi_request_inference_duration_sum": ("server_inference_sum", "counter", "seconds"),
    "tgi_request_inference_duration_count": ("server_inference_count", "counter", "requests"),
    "tgi_request_queue_duration_bucket": ("server_queue_bucket", "counter", "requests"),
    "tgi_request_inference_duration_bucket": ("server_inference_bucket", "counter", "requests"),
}
ENGINE_METRICS = {"llamacpp": LLAMACPP, "lmdeploy": LMDEPLOY, "tgi": TGI}
# MTPLX v2.12.3 server/openai.py _metrics_envelope: completed-request values,
# not cumulative counters, scheduler state, GPU memory or KV-cache occupancy.
MTPLX = {
    "ttft_s": ("mtplx_latest_ttft_seconds", "seconds", "TTFT"),
    "request_elapsed_s": ("mtplx_latest_request_seconds", "seconds", "duration"),
    "decode_tok_s": ("mtplx_latest_decode_tokens_per_second", "tokens/s", "decode rate"),
    "prefill_tok_s": ("mtplx_latest_prefill_tokens_per_second", "tokens/s", "prefill rate"),
    "prompt_tokens": ("mtplx_latest_prompt_tokens", "tokens", "prompt tokens"),
    "completion_tokens": ("mtplx_latest_completion_tokens", "tokens", "completion tokens"),
    "cached_tokens": ("mtplx_latest_cached_tokens", "tokens", "cached tokens"),
}
MTPLX_OUTCOME_FLAGS = ("stream_error", "request_cancelled", "stream_cancelled_by_client", "memory_refusal")
MTPLX_REFERENCE = "https://github.com/youssofal/MTPLX/blob/v2.12.3/mtplx/server/openai.py"
ENGINE_METRIC_REFERENCES = {
    "llamacpp": "llama.cpp tools/server/README.md /metrics contract (b11696)",
    "lmdeploy": "LMDeploy lmdeploy/metrics/loggers.py; runtime/version qualification required",
    "tgi": "TGI router/src/server.rs duration histograms in seconds; runtime/version qualification required",
    "tensorrt-llm": "Native /metrics iteration JSON is not a Prometheus contract; use a separate Prometheus exporter for GPU observations.",
    "mlx-lm": "mlx_lm.server does not expose a Prometheus /metrics endpoint; use a separate host/GPU exporter for system observations.",
}
# vLLM v1/metrics/{stats,loggers}.py observes both histograms once per finished request: the time from first
# scheduled to first token, and the prompt tokens not taken from a cache. The source counter, always present
# from vLLM 0.16.0, says how many tokens this server computed itself. Without it, a disaggregated decode
# worker's histogram, which uses the prefill worker's cached count, would give an inflated rate.
VLLM_PREFILL_SERIES = ("vllm:request_prefill_kv_computed_tokens_sum", "vllm:request_prefill_kv_computed_tokens_count",
                       "vllm:request_prefill_time_seconds_sum", "vllm:request_prefill_time_seconds_count",
                       PROMPT_SOURCE_COUNTER)
# When the serving process and its counters started. Some vLLM setups publish only some of these, or none.
PROCESS_START = "process_start_time_seconds"
VLLM_START_SERIES = (PROCESS_START, "vllm:request_prefill_kv_computed_tokens_created",
                     "vllm:request_prefill_time_seconds_created", "vllm:prompt_tokens_by_source_created")
CLOCK_EVENTS_METRIC = "DCGM_EXP_CLOCK_EVENTS_COUNT"
GPU = {
    "DCGM_FI_DEV_FB_USED_BYTES": ("memory", "gauge", "bytes"),
    "DCGM_FI_DEV_GPU_UTIL_RATIO": ("utilization", "gauge", "ratio"),
    "DCGM_FI_DEV_GPU_TEMP_CELSIUS": ("temperature", "gauge", "celsius"),
    CLOCK_EVENTS_METRIC: ("throttling", "gauge", "count"),
    "DCGM_FI_DEV_XID_ERROR": ("device_errors", "gauge", "code"),
}
HOST = {
    "node_cpu_seconds_total": ("host_cpu_seconds", "counter", "seconds"),
    "node_memory_MemTotal_bytes": ("host_ram_total", "gauge", "bytes"),
    "node_memory_MemAvailable_bytes": ("host_ram_available", "gauge", "bytes"),
    "node_memory_SwapTotal_bytes": ("host_swap_total", "gauge", "bytes"),
    "node_memory_SwapFree_bytes": ("host_swap_free", "gauge", "bytes"),
    "node_uname_info": ("host_identity", "gauge", "info"),
}
# Protect one series per family even when CPU counters fill metrics_max_series. Additional RAM
# and node series share the regular budget for single-run RAM sums and CPU identity checks.
HOST_SINGLE_SERIES = {"host_swap_total", "host_swap_free"}
HOST_RESERVED = HOST_SINGLE_SERIES | {"host_ram_total", "host_ram_available", "host_identity"}

NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?"
LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*?\})?\s+(" + NUMBER + r")(?:\s+(\d+(?:\.\d+)?))?\s*$"
)
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')
_LABEL_IDENTIFIER = r'[a-zA-Z_][a-zA-Z0-9_]*'
_LABEL_QUOTED = r'"(?:\\[\\n"]|[^"\\])*"'
_LABEL_VALUE = r'\s*=\s*"((?:\\[\\n"]|[^"\\])*)"\s*'
SPEC_LABEL = re.compile(rf'\s*({_LABEL_IDENTIFIER}){_LABEL_VALUE}')
_SPEC_LABEL_WITH_QUOTED_NAME = re.compile(rf'\s*({_LABEL_IDENTIFIER}|{_LABEL_QUOTED}){_LABEL_VALUE}')
SERVING_FAMILIES = {"cache_occupancy", "running", "waiting", "preemptions"}
GPU_FAMILIES = {entry[0] for entry in GPU.values()}
# Clock events are optional: no dcgm-exporter default CSV enables DCGM_EXP_CLOCK_EVENTS_COUNT.
GPU_REQUIRED_FAMILIES = GPU_FAMILIES - {"throttling"}
METRIC_FAMILIES = {entry[0] for mapping in (V1, LEGACY, SGLANG, *ENGINE_METRICS.values(), GPU, HOST)
                   for entry in mapping.values()} | {entry[0] for entry in MTPLX.values()}
# Adverse DCGM_EXP_CLOCK_EVENTS_COUNT clock_event values; idle, clock-setting, power-cap,
# sync-boost and display-clock events alone are not failures.
GPU_CLOCK_EVENTS = {"hw_slowdown": "hardware slowdown", "sw_thermal": "software thermal",
                    "hw_thermal": "hardware thermal", "hw_power_brake": "hardware power brake"}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def _dcgm_value(value):
    # DCGM's int64 blank/error sentinels are not values.
    return math.isfinite(value) and 0 <= value < 2**63 - 1024


def _gpu_device(labels):
    # UUID is globally unique; otherwise host/instance disambiguate identical GPU indices.
    uuid = labels.get("UUID") or labels.get("uuid")
    return ("uuid", uuid) if uuid else ("index", labels.get("hostname", ""), labels.get("instance", ""), labels.get("gpu"))


def gpu_sample_usable(sample):
    """Whether a parsed point-in-time GPU sample has a usable value and age."""
    return (sample["family"] in GPU_REQUIRED_FAMILIES and not sample.get("stale", False)
            and _dcgm_value(sample["value"]))


def _fresh_observation(sample):
    if sample["family"] in GPU_REQUIRED_FAMILIES:
        return gpu_sample_usable(sample)
    return not sample.get("stale", False)


def _gpu_device_entry(devices, labels):
    key = _gpu_device(labels)
    devices.setdefault(key, {"families": set(), "timestamped": set(), "changing": False,
                             "gpu": labels.get("gpu"), "hostname": labels.get("hostname", ""),
                             "unknown_identity": key[0] != "uuid" and key[-1] is None})
    return key, devices[key]


def _gpu_sample_stale(row, snap, max_age_seconds):
    timestamp, age = row.get("sample_timestamp_ms"), row.get("age_seconds")
    if timestamp is None:
        return row.get("stale", False)
    if age is None:
        collected = snap.get("collected_at")
        observed = datetime.fromisoformat(collected).timestamp() if collected else time.time()
        age = observed - timestamp / 1000
    return age > max_age_seconds or age < -5


def assess_gpu(snapshots, max_age_seconds, *, gpu_count=None, gpu_max_temperature_c=None):
    """Assess published GPU devices; an advancing scrape alone proves no freshness.

    Value changes establish freshness for that device, not for other GPUs. Unseen
    devices cannot be enumerated from this endpoint; declared counts bound coverage.
    Every device must be fresh in the first and last GPU scrape; final or
    consecutive absences from complete GPU scrapes establish disappearance.
    Clock-event rows (``gpu_clock_counts``) are rolling counts, not measurements: they count
    only for device identity, absence, the last bound, publication and clock attribution.
    Returns the metrics, status, summary and the status's verdict reasons.
    """
    devices, series, alerts = {}, defaultdict(list), []
    temperatures = defaultdict(dict)
    # XID history per (device, metric): exporters may attach err_code/err_msg labels.
    xids = defaultdict(lambda: defaultdict(set))
    presence = defaultdict(dict)
    # Scrapes where a device had clock-event rows; kept out of presence so every
    # measurement rule (first scrape, freshness, XID history) sees samples only.
    listed = defaultdict(set)
    counts = defaultdict(lambda: defaultdict(list))
    # successful: scrapes with a GPU sample; scraped: any GPU row, even if rejected.
    successful, scraped, truncated = [], [], set()
    invalid = {}
    clock_published = set()
    warnings = []
    completed = 0

    for index, snap in enumerate(snapshots):
        if snap.get("status") not in states.TELEMETRY_USABLE_STATUSES:
            continue
        samples = [s for s in snap.get("samples", []) if s["family"] in GPU_FAMILIES]
        clock_rows = snap.get("gpu_clock_counts") or []
        if _families_truncated(snap, GPU_FAMILIES):
            truncated.add(index)
        rejected = GPU_FAMILIES.intersection(snap.get("invalid_families", []))
        if rejected:
            invalid[index] = rejected
        if not samples and not clock_rows and not rejected:
            continue
        scraped.append(index)
        for row in clock_rows:
            labels, value = row.get("labels", {}), row["value"]
            key, _ = _gpu_device_entry(devices, labels)
            listed[key].add(index)
            clock_published.add(key)
            # The unlabeled row (no events, or no usable samples) carries no count.
            if "clock_event" in labels:
                # A rejected event is unknown, even when another event is usable in this scrape.
                valid = not _gpu_sample_stale(row, snap, max_age_seconds) and _dcgm_value(value)
                counts[key][index].append((labels["clock_event"], row if valid else None))
        if not samples:
            continue
        completed += 1
        successful.append(index)
        for sample in samples:
            labels, family, value = sample.get("labels", {}), sample["family"], sample["value"]
            key, device = _gpu_device_entry(devices, labels)
            presence[key].setdefault(index, False)
            timestamp = sample.get("sample_timestamp_ms")
            stale = _gpu_sample_stale(sample, snap, max_age_seconds)
            if family == "device_errors":
                fresh = xids[(key, sample["name"])][index]
            # DCGM's int64 blank/error sentinels are not measurements.
            if not _dcgm_value(value):
                continue
            if family == "device_errors":
                if not stale:
                    fresh.add(value)
            if stale:
                continue
            presence[key][index] = True
            device["families"].add(family)
            if family == "temperature":
                temperatures[key][index] = max(temperatures[key].get(index, value), value)
            if timestamp is not None:
                device["timestamped"].add(family)
            identity = (key, sample["name"], tuple(sorted(labels.items())))
            series[identity].append((index, value))
    for (key, name, _), values in series.items():
        if any(a[0] != b[0] and a[1] != b[1] for a, b in zip(values, values[1:])):
            devices[key]["changing"] = True
    clock_alerts, clock_warnings, informational = _clock_events(
        devices, counts, presence, truncated, snapshots)
    alerts += clock_alerts
    warnings += clock_warnings
    for (key, name), history in xids.items():
        device, previous = devices[key], None
        first = min(presence[key])
        uncertain = (first in truncated or "device_errors" in invalid.get(first, ())
                     or first in history and not history[first])
        for index in sorted(history):
            fresh = history[index]
            if previous is None and (index == first or uncertain):
                warnings.extend({"gpu": device["gpu"], "hostname": device["hostname"], "historical_xid": value,
                                 "history_unknown": uncertain,
                                 "reason": "Initial XID history unknown (stale, blank, malformed or truncated)." if uncertain else
                                           "Last XID predates observation; not an error count."}
                                for value in sorted(fresh) if value > 0)
            else:
                # A series first seen after the device's first scrape is new, whatever its labels.
                alerts.extend({"gpu": device["gpu"], "hostname": device["hostname"], "family": "device_errors",
                               "value": value, "snapshot": index, "reasons": [
                                   "XID changed during observation" if previous is not None else "XID appeared during observation"]}
                              for value in sorted(fresh) if value > 0 and value not in (previous or set()))
            if fresh:
                previous = fresh
    if gpu_max_temperature_c is not None:
        for key, values in temperatures.items():
            above = sorted(index for index, value in values.items() if value > gpu_max_temperature_c)
            if len(above) >= 2:
                alerts.append({"gpu": devices[key]["gpu"], "hostname": devices[key]["hostname"], "family": "temperature",
                               "value": max(values.values()), "snapshots": above,
                               "reasons": ["temperature exceeded configured limit in repeated snapshots"]})
    rows, disappeared = [], False
    # The first bound needs a GPU sample, so placeholder-only warm-up scrapes are skipped;
    # the last bound is the final scrape with any GPU row.
    bounds = {successful[0], scraped[-1]} if successful else set(scraped[-1:])
    for key, device in sorted(devices.items(), key=lambda item: str(item[0])):
        seen = presence[key]
        named = set(seen) | listed.get(key, set())
        # A dropped row might have named the device, so only complete scrapes prove absence.
        absent = [i for i in scraped if i > min(named) and i not in named and i not in truncated and i not in invalid]
        gone = next((i for pos, i in enumerate(scraped) if i in absent and
                     (pos == len(scraped) - 1 or pos and scraped[pos - 1] in absent)), None)
        if absent and gone is None:
            warnings.append({"gpu": device["gpu"], "hostname": device["hostname"], "snapshots": absent,
                             "reason": "GPU device was transiently absent and returned on a later scrape."
                             if max(named) > absent[-1] else
                             "GPU device absent from a GPU scrape. Later scrapes could not establish whether it returned."})
        if gone is not None:
            disappeared = True
            alerts.append({"gpu": device["gpu"], "hostname": device["hostname"], "family": "presence", "value": None,
                           "reasons": ["GPU device disappeared during the run"], "snapshot": gone})
        fresh = device["families"] if device["changing"] else device["timestamped"]
        missing = sorted(GPU_REQUIRED_FAMILIES - device["families"])
        unknown = sorted(device["families"] - fresh)
        rows.append({"gpu": device["gpu"], "hostname": device["hostname"],
                     **({"uuid": key[1]} if key[0] == "uuid" else {"instance": key[2]} if key[2] else {}),
                     "missing_families": missing, "unknown_freshness_families": unknown,
                     "identity_verified": not device["unknown_identity"],
                     "fresh_in_first_and_last_snapshot": all(seen.get(i) for i in bounds),
                     "disappeared_at_snapshot": gone,
                     "freshness": "values changed across scrapes" if device["changing"] else
                     "source timestamps" if device["timestamped"] and not unknown else "unknown"})
    unavailable = sorted({f for key, device in devices.items() for f in GPU_FAMILIES - device["families"]
                          if not (f == "throttling" and listed.get(key))} if devices else GPU_FAMILIES)
    published = bool(devices) and clock_published >= devices.keys()
    published = published or ("partial" if clock_published else False)
    metrics = {"attempted": len(snapshots), "completed": completed, "snapshots": snapshots,
               "unavailable_families": unavailable, "devices": rows, "alerts": alerts,
               "warnings": warnings, "informational_clock_events": informational,
               "clock_events_published": published, "gpu_samples_seen": bool(successful),
               "coverage": "Published GPU labels only; devices absent from all scrapes cannot be discovered.",
               "metrics_max_age_seconds": max_age_seconds}
    observed_count = sum(row["identity_verified"] and row["fresh_in_first_and_last_snapshot"]
                         and row["disappeared_at_snapshot"] is None for row in rows)
    metrics.update({"declared_gpu_count": gpu_count, "observed_gpu_count": observed_count,
                    "max_temperature_c": max((v for values in temperatures.values() for v in values.values()), default=None),
                    "gpu_max_temperature_c": gpu_max_temperature_c})
    qualifier = "this is not device health certification."
    if disappeared:
        return (metrics, "fail", "GPU device disappeared during the run (final or consecutive successful GPU scrapes); " + qualifier,
                [rc.reason("gpu_device_disappeared")])
    if alerts:
        return (metrics, "fail", "GPU telemetry reports a new XID, repeated adverse clock events or configured temperature violation; " + qualifier,
                [rc.reason("gpu_device_errors", alerts=sorted({alert["family"] for alert in alerts}))])
    if any(warning.get("history_unknown") for warning in warnings):
        return (metrics, "inconclusive", "Initial XID history is unknown; cannot distinguish a historical XID from a new error; " + qualifier,
                [rc.reason("gpu_xid_history_unknown")])
    if any(warning.get("clock_history_unknown") for warning in warnings):
        return (metrics, "inconclusive",
                "Adverse clock events predate observation or a gap in clock-event telemetry; "
                "cannot tell whether they continued; " + qualifier,
                [rc.reason("gpu_clock_history_unknown")])
    if truncated:
        return (metrics, "inconclusive", "GPU telemetry was truncated; retained devices cannot establish complete coverage; " + qualifier,
                [rc.reason("gpu_telemetry_truncated")])
    if invalid:
        return (metrics, "inconclusive",
                "Malformed GPU telemetry rows prevent establishing complete coverage; " + qualifier,
                [rc.reason("gpu_telemetry_malformed")])
    if not rows and not any(snap.get("status") in states.TELEMETRY_USABLE_STATUSES for snap in snapshots):
        return (metrics, "inconclusive", "No GPU telemetry scrape succeeded; " + qualifier,
                [rc.reason("gpu_no_successful_scrape")])
    required = ", ".join(name for name, entry in GPU.items() if entry[0] in GPU_REQUIRED_FAMILIES)
    if rows and not metrics["gpu_samples_seen"]:
        return (metrics, "inconclusive",
                f"dcgm-exporter lists {len(rows)} GPU device(s) via {CLOCK_EVENTS_METRIC} "
                f"but publishes no GPU measurements ({required}); " + qualifier,
                [rc.reason("gpu_clock_rows_only", device_count=len(rows))])
    if not rows:
        return (metrics, "inconclusive",
                "No dcgm-exporter GPU series found (" + required +
                "); Giraffe reads dcgm-exporter 4.9.0 or newer; " + qualifier,
                [rc.reason("gpu_measurements_absent")])
    if isinstance(gpu_count, int) and not isinstance(gpu_count, bool) and observed_count < gpu_count:
        return (metrics, "inconclusive", f"GPU telemetry covers {observed_count} devices, fewer than the declared {gpu_count}; " + qualifier,
                [rc.reason("gpu_coverage_short", observed=observed_count, declared=gpu_count)])
    if any(not row["fresh_in_first_and_last_snapshot"] for row in rows):
        return (metrics, "inconclusive", "GPU device samples are stale or missing in the first or last successful scrape; " + qualifier,
                [rc.reason("gpu_samples_stale")])
    if any(row["missing_families"] or row["unknown_freshness_families"] or
                       not row["identity_verified"] for row in rows):
        return (metrics, "inconclusive", "GPU observations lack per-device coverage or freshness evidence; " + qualifier,
                [rc.reason("gpu_coverage_unverified")])
    observed = "Fresh GPU telemetry covers every observed device; no new XID"
    if published is True:
        return metrics, "pass", (observed + ", configured temperature violation or repeated in-run adverse clock "
                                 "events were observed; rolling DCGM clock-event counts cannot prove none occurred; " + qualifier), []
    if published == "partial":
        unmonitored = ", ".join(f"GPU {row['gpu']}" + (f" on {row['hostname']}" if row["hostname"] else "")
                                for key, row in zip(sorted(devices, key=str), rows) if key not in clock_published)
        return metrics, "pass", (observed + ", configured temperature violation or repeated in-run adverse clock "
                                 f"events were observed where {CLOCK_EVENTS_METRIC} is published; slowdown is not "
                                 f"monitored on {unmonitored}; " + qualifier), []
    return metrics, "pass", (observed + " or configured temperature violation was observed; slowdown is not monitored "
                             f"on any device: {CLOCK_EVENTS_METRIC} is not in dcgm-exporter's default counters; " + qualifier), []


def _clock_window(raw):
    try:
        window = float(raw) / 1000
    except (TypeError, ValueError):
        return None
    return window if math.isfinite(window) and window > 0 else None


def _clock_frame(row, snap, first):
    """Place a rolling window relative to the first fresh measurement of this device."""
    window = _clock_window(row["labels"].get("window_size_in_ms"))
    timestamp = row.get("sample_timestamp_ms")
    scraped = snap.get("elapsed_seconds", 0) - first.get("elapsed_seconds", 0)
    elapsed = scraped
    if timestamp is not None:
        if first.get("collected_at"):
            elapsed = timestamp / 1000 - datetime.fromisoformat(first["collected_at"]).timestamp()
        elif row.get("age_seconds") is not None:
            elapsed -= row["age_seconds"]
        else:
            return None
    if window is None or not math.isfinite(elapsed):
        return None
    return window, elapsed, timestamp, elapsed - scraped


def _clock_readings(samples, snap, first):
    """Only a single, unambiguous window can establish zeros for omitted events."""
    readings, frames = {}, set()
    for event, row in samples:
        frame = _clock_frame(row, snap, first) if row else None
        if frame:
            frames.add(frame)
        if event in GPU_CLOCK_EVENTS:
            # Neither a duplicate nor an invalid row is an omitted event.
            readings[event] = (frame, row["value"]) if frame and event not in readings else None
    if len(frames) == 1 and "throttling" not in snap.get("invalid_families", []):
        frame = frames.pop()
        for event in GPU_CLOCK_EVENTS:
            readings.setdefault(event, (frame, 0))
    return readings


def _clock_sources(readings):
    """Find conflicting replays and the largest observed source clock lead."""
    sources = defaultdict(set)
    lead = 0
    for _, (window, _, timestamp, offset), value in readings:
        if timestamp is not None:
            sources[timestamp].add((window, value))
            lead = max(lead, offset)
    return sources, lead


def _clock_extent(readings):
    """Lower bound on in-run samples, without counting a rise and its full window twice."""
    sources, lead = _clock_sources(readings)
    extent = baseline = 0
    involved = []
    previous_window = last_timestamp = None
    previous_time = previous_value = 0
    for i, (window, elapsed, timestamp, _), value in readings:
        delayed = False
        if timestamp is not None:
            # Consume a source time only once. A conflict invalidates even its first appearance.
            observations = sources.pop(timestamp, None)
            if not observations:
                continue
            if len(observations) > 1:
                baseline = max(baseline, max(v for _, v in observations))
                continue
            elapsed -= lead
            delayed = last_timestamp is not None and timestamp < last_timestamp
            if not delayed:
                last_timestamp = timestamp
        # Delayed counts can prove a full window but cannot anchor or extend a rise.
        ordered = not delayed and elapsed >= previous_time
        before = extent
        if ordered and window == previous_window:
            extent += max(0, value - previous_value)
        elif elapsed < window:
            baseline = max(baseline, value)
        if elapsed >= window:
            extent = max(extent, value)
        if extent > before:
            involved.append(i)
        if ordered:
            previous_window, previous_time, previous_value = window, elapsed, value
    return extent, baseline, involved


def _clock_events(devices, counts, presence, truncated, snapshots):
    """Attribute rolling counts only inside each device's fresh measurement span."""
    alerts, warnings, informational = [], [], {}
    for key, device in devices.items():
        seen = [i for i, fresh in presence[key].items() if fresh]
        if not seen:
            continue
        first = snapshots[seen[0]]
        known = defaultdict(list)
        for i, samples in counts[key].items():
            if not seen[0] <= i <= seen[-1]:
                continue
            if i not in truncated:
                for event, reading in _clock_readings(samples, snapshots[i], first).items():
                    if reading:
                        known[event].append((i, *reading))
            for event, row in samples:
                if event is not None and event not in GPU_CLOCK_EVENTS and row and row["value"] > 0:
                    value = row["value"]
                    entry = informational.setdefault((key, event), {
                        "gpu": device["gpu"], "hostname": device["hostname"], "clock_event": event,
                        "max_value": value, "snapshots": []})
                    entry["max_value"] = max(entry["max_value"], value)
                    entry["snapshots"] += [] if i in entry["snapshots"] else [i]
        identity = {"gpu": device["gpu"], "hostname": device["hostname"]}
        for event, reason in GPU_CLOCK_EVENTS.items():
            extent, baseline, involved = _clock_extent(known[event])
            if extent >= 2:
                alerts.append({**identity, "family": "throttling", "clock_event": event, "value": extent,
                               "snapshots": involved, "reasons": [reason]})
            elif baseline:
                warnings.append({**identity, "clock_event": event, "value": baseline, "clock_history_unknown": True,
                                 "reason": "Adverse clock events in the exporter window before this observation "
                                           "could be attributed; cannot tell whether they continued."})
            elif extent:
                warnings.append({**identity, "clock_event": event, "value": extent, "snapshots": involved,
                                 "reason": "One adverse clock-event sample during observation; not repeated."})
    return alerts, warnings, list(informational.values())


def _metrics_headers(target):
    # Metrics has independent secret references, even on the inference origin.
    import os

    headers = {}
    if target.metrics_api_key_env:
        value = os.environ.get(target.metrics_api_key_env)
        if not value:
            raise ValueError("missing metrics credential reference")
        headers["Authorization"] = "Bearer " + value
    for key, ref in target.metrics_headers_env.items():
        value = os.environ.get(ref)
        if not value:
            raise ValueError("missing metrics header reference")
        headers[key] = value
    return headers


def strict_labels(raw_labels, *, allow_quoted_names=False):
    content = (raw_labels or "{}")[1:-1].strip()
    pattern = _SPEC_LABEL_WITH_QUOTED_NAME if allow_quoted_names else SPEC_LABEL
    labels, offset = {}, 0
    while offset < len(content):
        match = pattern.match(content, offset)
        if not match:
            return None
        name, value = match.groups()
        if name.startswith('"'):
            name = name[1:-1]
        if name in labels:
            return None
        labels[name] = value
        offset = match.end()
        if offset == len(content):
            break
        if content[offset] != ",":
            return None
        offset += 1
    return labels


def _mtplx_number(value):
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _mtplx_envelope(body):
    if not body.lstrip().startswith("{"):
        return None
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return None
    if (isinstance(payload, dict) and "latest" in payload
            and (payload["latest"] is None or isinstance(payload["latest"], dict))
            and isinstance(payload.get("recent"), list)
            and isinstance(payload.get("tool_parse_counters"), dict)):
        return payload
    return None


def _parse_mtplx(payload, target, config):
    latest = (payload.get("latest") or {}) if payload is not None else {}
    flags, invalid_flags = {}, []
    for field in MTPLX_OUTCOME_FLAGS:
        if field in latest:
            if type(latest[field]) is bool:
                flags[field] = latest[field]
            else:
                invalid_flags.append(field)
    if flags.get("stream_error") or flags.get("memory_refusal"):
        outcome = "failed"
    elif flags.get("request_cancelled") or flags.get("stream_cancelled_by_client"):
        outcome = "cancelled"
    else:
        outcome = "unknown" if invalid_flags or not latest else "completed"
    outcome_reason = (
        f"MTPLX latest receipt {outcome}; partial-request measurements are withheld from completed-request observations."
        if outcome in {"failed", "cancelled"} else
        "MTPLX latest receipt has invalid outcome flags; completed-request measurements are withheld."
        if invalid_flags else None)
    completed = _mtplx_number(latest.get("completed_at_s"))
    timestamp = completed * 1000 if completed is not None else None
    if timestamp is not None and not math.isfinite(timestamp):
        completed = timestamp = None
    timestamp_reason = (
        "MTPLX latest receipt has an invalid completion timestamp; completed-request measurements are withheld."
        if latest.get("completed_at_s") is not None and completed is None else None)
    measurements = latest if outcome_reason is None and timestamp_reason is None else {}
    age = time.time() - completed if completed is not None else None
    stale = age is not None and (age > config.metrics_max_age_seconds or age < -5)
    samples, invalid, truncated = [], [], []
    # Do not persist latest/recent wholesale: envelopes may contain user text,
    # request/session identity and previews. Only safe outcome flags and numeric
    # fields from a completed request are saved; error rates can use other timing.
    for field, (family, unit, _) in MTPLX.items():
        value = _mtplx_number(measurements.get(field))
        if value is None or unit == "tokens" and not value.is_integer():
            if measurements.get(field) is not None:
                invalid.append(family)
            continue
        if len(samples) >= config.metrics_max_series:
            truncated.append(family)
            continue
        samples.append({
            "name": "mtplx:latest_" + field, "family": family, "kind": "gauge",
            "unit": unit, "value": value, "labels": {},
            "sample_timestamp_ms": timestamp, "age_seconds": age, "stale": stale,
            "freshness": "completed-request timestamp" if completed is not None
                         else "scrape only; completed-request freshness unknown",
            "provenance": "MTPLX latest completed request; not linked to this run",
        })
    families = {sample["family"] for sample in samples if not sample["stale"]}
    state = (states.TELEMETRY_UNSUPPORTED_FORMAT if payload is None else
             states.TELEMETRY_STALE_SAMPLES if samples and stale else states.TELEMETRY_AVAILABLE)
    return {
        "status": state, "samples": samples,
        "missing_families": sorted((SERVING_FAMILIES | {entry[0] for entry in MTPLX.values()}) - families),
        "series_limit_reached": bool(truncated), "truncated_families": sorted(truncated),
        "invalid_families": sorted(invalid), "mapping": "mtplx", "profile": "mtplx",
        "profile_source": "observed MTPLX JSON envelope" if target.metrics_profile == "unknown" else "configured profile",
        "mapping_reference": MTPLX_REFERENCE, "runtime_version": target.metrics_runtime_version,
        "version_verification": "JSON contract matches MTPLX v2.12.3; runtime identity/version require deployment evidence.",
        "instrumentation": target.instrumentation, "instrumentation_provenance": "user-supplied; unverified",
        "latest_completed_at_s": completed, "latest_timestamp_reason": timestamp_reason,
        "latest_outcome": outcome, "latest_outcome_flags": flags,
        "invalid_outcome_flags": invalid_flags, "latest_outcome_reason": outcome_reason,
        "reason": "Unrecognized MTPLX metrics JSON envelope." if payload is None else
                  outcome_reason if outcome_reason is not None else
                  timestamp_reason if timestamp_reason is not None else
                  "Only stale completed-request samples were returned." if samples and stale else
                  "MTPLX endpoint available; latest completed-request fields are missing or invalid, not zero." if not samples else
                  "Latest completed request may predate this run; no request-window attribution or live scheduler coverage.",
    }


def _cached_source_starts(lines, samples, max_age_seconds):
    """Validate optional restart evidence without spending the counter series budget."""
    counters = {tuple(sorted(s["labels"].items())): s for s in samples
                if s["family"] == CACHED_PROMPT_SOURCE_FAMILY}
    if not counters:
        return None, True
    process_start, created = None, {}
    for line in lines:
        if not line.lstrip().startswith((PROCESS_START, CACHED_PROMPT_SOURCE_CREATED)):
            continue
        name = re.match(r"\s*([^\s{]+)", line)[1]
        if name not in (PROCESS_START, CACHED_PROMPT_SOURCE_CREATED):
            continue
        match = LINE.fullmatch(line)
        labels = strict_labels(match[2]) if match else None
        if labels is None or not 0 < (value := float(match[3])) < 2**53:
            return None, False
        if match[4] and not -5 <= time.time() - float(match[4]) / 1000 <= max_age_seconds:
            return None, False
        if name == PROCESS_START:
            if process_start is not None:
                return None, False
            process_start = value
            continue
        key = tuple(sorted(labels.items()))
        if key not in counters or key in created:
            return None, False
        created[key] = value
    # Some exporters omit all creation times. A partial set cannot establish
    # that the other tiers belong to the same process across both scrapes.
    if created and created.keys() != counters.keys():
        return None, False
    for key, value in created.items():
        counters[key]["created"] = value
    return process_start, True


def parse(body, target, config, *, host=False):
    if not host and target.metrics_profile in {"unknown", "mtplx"}:
        envelope = _mtplx_envelope(body)
        if envelope is not None or target.metrics_profile == "mtplx":
            return _parse_mtplx(envelope, target, config)
    # Identify only published exact-name contracts. User-selected contracts win;
    # unrelated exporters and similarly named metrics cannot invent a runtime.
    detected = None
    if not host and target.metrics_profile == "unknown":
        names = {match[1] for line in body.splitlines() if (match := LINE.fullmatch(line))}
        vllm = "vllm-legacy" if names.intersection(set(LEGACY) - set(V1)) else "vllm-v1"
        candidates = [name for name, mapping in {vllm: LEGACY if vllm == "vllm-legacy" else V1, "sglang": SGLANG, **ENGINE_METRICS}.items()
                      if names.intersection(mapping)]
        if len(candidates) == 1:
            detected = candidates[0]
        if detected:
            target = target.model_copy(update={"metrics_profile": detected})
    profile = (
        V1
        if target.metrics_profile == "vllm-v1"
        else LEGACY
        if target.metrics_profile == "vllm-legacy"
        else SGLANG
        if target.metrics_profile == "sglang"
        else ENGINE_METRICS.get(target.metrics_profile, {})
    )
    mapping = HOST if host else profile | GPU
    samples, recognized, truncated_families, invalid_families = [], 0, set(), set()
    # DCGM_EXP_CLOCK_EVENTS_COUNT rows are rolling counts over window_size_in_ms, never
    # point-in-time measurements: they are kept out of samples.
    clock_counts = []
    reserved = set()
    lines = body.splitlines()
    # Spend the bounded series budget on existing families first, regardless
    # of the order in which the exporter lists prompt sources.
    optional_names = OPTIONAL_SPEC_DECODE.keys() | SOURCE_COUNTERS.keys()
    passes = [mapping.keys() - optional_names, mapping.keys() & OPTIONAL_SPEC_DECODE.keys()]
    passes += [{name} for name in SOURCE_COUNTERS if name in mapping and name in body]
    for index, names in enumerate(passes):
        if not names:
            continue
        for line in lines:
            if line.lstrip().startswith("#") or not line.strip():
                continue
            match = LINE.fullmatch(line)
            if not match:
                name_match = re.match(r"\s*([^\s{]+)", line)
                if name_match and name_match[1] in names and (
                        name_match[1] in optional_names or name_match[1] in GPU):
                    invalid_families.add(mapping[name_match[1]][0])
                continue
            if index == 0:
                recognized += 1
            name, raw_labels, raw_value, raw_time = match.groups()
            if name not in names:
                continue
            family, kind, unit = mapping[name]
            sample_value = float(raw_value)
            if not math.isfinite(sample_value):
                if name in optional_names or name in GPU:
                    invalid_families.add(family)
                continue
            bucket = clock_counts if name == CLOCK_EVENTS_METRIC else samples
            if host and family in HOST_RESERVED and family not in reserved:
                reserved.add(family)
            elif (host and family in HOST_SINGLE_SERIES) or len(bucket) - len(reserved) >= config.metrics_max_series:
                truncated_families.add(family)
                continue
            if name in optional_names or name in GPU:
                parsed_labels = strict_labels(raw_labels)
                if parsed_labels is None:
                    invalid_families.add(family)
                    continue
                label_items = parsed_labels.items()
            else:
                label_items = LABEL.findall(raw_labels or "")
            labels = {}
            for key, value in label_items:
                if len(labels) >= MAX_METRICS_LABELS:
                    truncated_families.add(family)
                    break
                if len(value) > MAX_METRICS_LABEL_CHARS:
                    truncated_families.add(family)
                labels[key] = value[:MAX_METRICS_LABEL_CHARS]
            safe_labels = sanitize(labels)
            if name in SOURCE_COUNTERS and (
                labels.get("source") not in SOURCE_COUNTERS[name] or safe_labels != labels
                or not sample_value.is_integer() or not 0 <= sample_value < 2**53
            ):
                invalid_families.add(family)
                continue
            timestamp = float(raw_time) if raw_time else None
            age = time.time() - timestamp / 1000 if timestamp is not None else None
            max_age = config.gpu_metrics_max_age_seconds() if family in GPU_FAMILIES else config.metrics_max_age_seconds
            stale = age is not None and (age > max_age or age < -5)
            bucket.append(
                {
                    "name": name,
                    "family": family,
                    "kind": kind,
                    "unit": unit,
                    "value": sample_value,
                    **({"invalid_value": True} if name in GPU and not _dcgm_value(sample_value) else {}),
                    "labels": safe_labels,
                    # Dropped, shortened or redacted labels cannot show that two counters belong to the same engine.
                    **({"inexact_labels": True} if (name in SPEC_DECODE or family == "generated_tokens")
                       and strict_labels(raw_labels) != safe_labels else {}),
                    "sample_timestamp_ms": timestamp,
                    "age_seconds": age,
                    "stale": stale,
                    "freshness": "source timestamp"
                    if timestamp
                    else "scrape only; source freshness unknown",
                    "provenance": "host node_exporter metrics" if host else "runtime-reported metrics",
                }
            )
    families = {s["family"] for s in samples if not s["stale"]}
    process_start = None
    if CACHED_PROMPT_SOURCE_FAMILY in families:
        process_start, valid = _cached_source_starts(lines, samples, config.metrics_max_age_seconds)
        if not valid:
            invalid_families.add(CACHED_PROMPT_SOURCE_FAMILY)
    state = (
        states.TELEMETRY_STALE_SAMPLES
        if samples and all(s["stale"] for s in samples)
        else states.TELEMETRY_AVAILABLE
        # Keep the endpoint reusable across a clock-only GPU scrape. The rolling
        # rows still do not count toward fresh measurements or a complete window.
        if samples or (clock_counts and "gpu" in config.checks)
        else states.TELEMETRY_ABSENT_FAMILIES
        if recognized or GPU_FAMILIES.intersection(invalid_families)
        else states.TELEMETRY_UNSUPPORTED_FORMAT
    )
    if not body.strip() or body.strip() in {"[]", "{}"}:
        state = states.TELEMETRY_EMPTY_RESPONSE
    required = {"host_cpu_seconds", "host_ram_total", "host_ram_available"} if host else (
        (SERVING_FAMILIES - {"preemptions"}) | {"retractions"}
        if target.metrics_profile == "sglang" else SERVING_FAMILIES
    )
    return {
        "status": state,
        "samples": samples,
        "missing_families": sorted(required - families),
        "series_limit_reached": bool(truncated_families),
        "truncated_families": sorted(truncated_families),
        "invalid_families": sorted(invalid_families),
        **({"cached_source_process_start": process_start} if process_start is not None else {}),
        **({"gpu_clock_counts": clock_counts} if clock_counts else {}),
        "mapping": "node_exporter" if host else target.metrics_profile,
        "profile": "node_exporter" if host else target.metrics_profile,
        "profile_source": "observed exact metric names" if detected else "configured profile",
        "mapping_reference": "https://prometheus.io/docs/guides/node-exporter/" if host else "vLLM 0.30.0 v1/metrics/loggers.py and v1/spec_decode/metrics.py"
        if target.metrics_profile == "vllm-v1"
        else SGLANG_REFERENCE
        if target.metrics_profile == "sglang"
        else "explicit legacy metric-name contract; runtime/version qualification required"
        if target.metrics_profile == "vllm-legacy"
        else ENGINE_METRIC_REFERENCES.get(target.metrics_profile, "No serving metric-name contract selected."),
        "runtime_version": target.metrics_runtime_version,
        "version_verification": ("Metric-name contract detected; runtime identity/version require deployment evidence."
                                 if detected else "user-supplied profile/version; verify with recorded deployment discovery"),
        "instrumentation": target.instrumentation,
        "instrumentation_provenance": "user-supplied; unverified",
        "reason": TELEMETRY_SNAPSHOT_REASONS.get(
            state, "Observed metrics; shared traffic and between-scrape peaks remain unknown."),
    }


def _metrics_client(config, target, timeout):
    # Loading CA certificates can block even for an HTTP statistics endpoint.
    verify = ssl.create_default_context(cafile=config.ca_bundle) if config.ca_bundle else True
    return outbound.attach(httpx.AsyncClient(
        verify=verify, proxy=config.proxy, headers=_metrics_headers(target),
        timeout=timeout, follow_redirects=False,
    ))


def _parse_body(body, target, config, *, host=False):
    # Decoding and Prometheus parsing share the executor, away from the loop
    # that timestamps inference reads.
    return parse(body.decode("utf-8"), target, config, host=host)


def runtime_metrics_url(target):
    # A single same-origin conventional route is safe to discover.
    return target.metrics_url or str(httpx.URL(target.url).copy_with(path="/metrics", query=None, fragment=None))


async def read_runtime_metrics(config, target, url, timeout, parse_body):
    """Use the same bounded, metrics-only transport for observation and pre-run checks."""
    result = {}
    try:
        async with asyncio.timeout(timeout):
            client = await asyncio.to_thread(_metrics_client, config, target, timeout)
            async with client:
                async with client.stream("GET", url) as response:
                    result["http_status"] = response.status_code
                    if response.status_code in {401, 403}:
                        result.update({
                            "status": states.TELEMETRY_AUTHENTICATION_DENIED,
                            "reason": f"Metrics endpoint {redact_url(url)} denied access (HTTP {response.status_code}); inference credentials were not forwarded.",
                        })
                        return result
                    if response.status_code == 404:
                        result.update({
                            "status": states.TELEMETRY_ENDPOINT_ABSENT,
                            "reason": f"Metrics endpoint {redact_url(url)} returned HTTP 404; no runtime exporter was available at that route.",
                        })
                        return result
                    response.raise_for_status()
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > MAX_METRICS_BODY_BYTES:
                            result.update({
                                "status": states.TELEMETRY_RESPONSE_LIMIT,
                                "reason": "Statistics response exceeds 1 MiB.",
                            })
                            return result
                        body.extend(chunk)
        result.update(await asyncio.to_thread(parse_body, body, target, config))
    except (httpx.HTTPError, OSError, ValueError, UnicodeError, TimeoutError) as exc:
        logger.debug("Statistics collection failed", exc_info=True)
        result.update(
            status=states.TELEMETRY_CONNECTION_FAILURE,
            reason=f"Statistics unavailable ({type(exc).__name__}); instrumentation state unknown.",
        )
    return result


def _parse_vllm_prefill(body, target, config, *, read_started_ms):
    """vLLM's prefill counters as samples ``_counter_intervals`` can check, or why they are unusable."""
    samples, started = [], []
    for line in body.decode("utf-8").splitlines():
        name = re.match(r"\s*([^\s{]+)", line)
        if not name or name[1] not in VLLM_PREFILL_SERIES + VLLM_START_SERIES:
            continue
        name, match = name[1], LINE.fullmatch(line)
        labels = strict_labels(match[2]) if match else None
        if (labels is None or not 0 <= (value := float(match[3])) < 2**53
                or name not in ("vllm:request_prefill_time_seconds_sum", *VLLM_START_SERIES) and not value.is_integer()):
            return {"reason": "The metrics endpoint returned invalid vLLM prefill series."}
        # vLLM sends no timestamps. A cached copy's counters can miss these prompts or include earlier ones.
        if match[4] and not read_started_ms <= float(match[4]) <= time.time() * 1000:
            return {"reason": "The metrics endpoint returned vLLM prefill series timestamped outside Giraffe's read, "
                              "so they may not cover these prompts."}
        if name in VLLM_START_SERIES:
            started.append((name, sorted(labels.items()), value))
            continue
        if name == PROMPT_SOURCE_COUNTER:
            # Without its source, this counter must match the histograms' engine and model labels.
            if labels.pop("source", None) != "local_compute":
                continue
        samples.append({"family": name, "labels": labels, "value": value})
    if not {sample["family"] for sample in samples}.issuperset(VLLM_PREFILL_SERIES):
        return {"reason": "The metrics endpoint lacks vLLM's prefill time histogram, computed-token histogram or count "
                          "of locally computed prompt tokens. They need vLLM 0.16.0 or later with statistics logging on."}
    return {"status": states.TELEMETRY_AVAILABLE, "samples": samples, "started": sorted(started)}


async def read_vllm_prefill(run, target):
    """One read of vLLM's cumulative prefill counters, or the reason there is none."""
    elapsed = clock.monotonic() - run.start
    remaining = min(run.config.metrics_timeout_seconds, run.deadline - clock.monotonic())
    if run.stop.is_set() or remaining <= 0:
        return {"reason": "Run stopped or deadline reached."}
    parse = partial(_parse_vllm_prefill, read_started_ms=int(time.time() * 1000))
    reading = await read_runtime_metrics(run.config, target, runtime_metrics_url(target), remaining, parse)
    if "reason" not in reading and reading["http_status"] != 200:
        return {"reason": f"Expected a complete metrics response (HTTP 200), got HTTP {reading['http_status']}."}
    return reading | {"elapsed_seconds": elapsed}


async def _scrape_runtime(run, target, phase, *, force=False):
    url = runtime_metrics_url(target)
    result = {
        "phase": phase,
        "collected_at": stamp(),
        "elapsed_seconds": clock.monotonic() - run.start,
        "runtime_version": target.metrics_runtime_version,
        "profile": target.metrics_profile,
        "samples": [],
        "scope": "published label series; may include unrelated shared traffic",
        "endpoint": url,
        "endpoint_source": "configured metrics_url" if target.metrics_url else "same-origin /metrics discovery",
    }
    previous = run.observations[target.name].get("runtime_metrics_discovery")
    if not target.metrics_url and previous and previous["status"] not in states.TELEMETRY_DISCOVERY_REUSABLE_STATUSES:
        return result | {"status": previous["status"], "reason": previous["reason"], "attempted": False}
    remaining = min(run.config.metrics_timeout_seconds, run.deadline - clock.monotonic())
    if run.stop.is_set() or remaining <= 0:
        return result | {"status": states.TELEMETRY_RUN_STOPPED, "reason": "Run stopped or deadline reached."}
    result.update(await read_runtime_metrics(run.config, target, url, remaining, _parse_body))
    if result["status"] in {states.TELEMETRY_AUTHENTICATION_DENIED, states.TELEMETRY_ENDPOINT_ABSENT,
                            states.TELEMETRY_RESPONSE_LIMIT}:
        return _remember_discovery(run, target, result)
    instrument = (
        (run.observations[target.name].get("deployment") or {})
        .get("fields", {})
        .get("serving.instrumentation", {})
        .get("reported")
    )
    if instrument and instrument.get("value") in {"enabled", "disabled", "unsupported"}:
        result["instrumentation_evidence"] = instrument
        result["instrumentation"] = instrument["value"]
        result["instrumentation_provenance"] = instrument["provenance"]
    result["scrape_duration_seconds"] = clock.monotonic() - run.start - result["elapsed_seconds"]
    return _remember_discovery(run, target, result)


def _remember_discovery(run, target, result):
    result["attempted"] = True
    run.observations[target.name]["runtime_metrics_discovery"] = {
        key: result[key] for key in ("status", "reason", "endpoint", "endpoint_source", "profile") if key in result}
    return result


async def sample_during(run, target, *, stop_event: asyncio.Event):
    from giraffe.deployment import scale_down_enabled, snapshot

    data = run.observations[target.name]["serving_telemetry"]
    lifecycle_enabled = scale_down_enabled(target, run.config)
    lifecycle_history = (run.observations[target.name].setdefault("scale_down_deployment_history", [])
                         if lifecycle_enabled else None)
    lifecycle_limit = min(run.config.metrics_max_samples, MAX_SCALE_DOWN_SNAPSHOTS)

    def lifecycle_limit_reached():
        if lifecycle_history is not None:
            if not lifecycle_history:
                lifecycle_history.append({"scale_down_limitations": []})
            limitations = lifecycle_history[-1].setdefault("scale_down_limitations", [])
            reason = "Lifecycle polling reached the configured sample limit."
            if reason not in limitations:
                limitations.append(reason)

    last = None
    attempts = data.setdefault("host_scrape_attempts", []) if target.host_metrics_url else None
    scrape_options = {"host_attempts": attempts} if attempts is not None else {}
    try:
        while not stop_event.is_set() and not run.stop.is_set() and clock.monotonic() < run.deadline:
            if len(data["snapshots"]) >= run.config.metrics_max_samples - 1:
                data["sample_limit_reached"] = True
                lifecycle_limit_reached()
                return
            phase = (
                ",".join(
                    sorted(
                        s for (name, s), count in run.active.items() if name == target.name and count
                    )
                )
                or "between phases"
            )
            snap = await scrape(run, target, phase, **scrape_options)
            if last is not None:
                data["collection_gaps_seconds"].append(snap["elapsed_seconds"] - last)
            last = snap["elapsed_seconds"]
            data["snapshots"].append(snap)
            if attempts is not None:
                # Keep only a reference once the combined snapshot has been saved.
                del attempts[-1]["host"]
                attempts[-1]["snapshot"] = len(data["snapshots"]) - 1
            deployment_history = run.observations[target.name]["deployment_history"]
            collect_lifecycle = lifecycle_history is not None and len(lifecycle_history) < lifecycle_limit
            if (
                not stop_event.is_set() and target.deployment.collector_url
                and (len(deployment_history) < MAX_DEPLOYMENT_HISTORY or collect_lifecycle)
            ):
                kwargs = {"run_start": run.start} if lifecycle_enabled else {}
                observed = await snapshot(target, run.config, run.deadline, run.stop, **kwargs)
                if len(deployment_history) < MAX_DEPLOYMENT_HISTORY:
                    deployment_history.append(observed)
                if collect_lifecycle:
                    lifecycle_history.append({key: observed[key] for key in
                        ("scale_down_lifecycle", "scale_down_limitations") if key in observed})
                elif lifecycle_enabled:
                    lifecycle_limit_reached()
            # A transport cancellation scope can consume Task.cancel() while
            # finishing a scrape. The target's explicit stop still ends sampling
            # before another interval wait, without stopping peer targets.
            if stop_event.is_set():
                return
            try:
                await asyncio.wait_for(run.stop.wait(), run.config.metrics_interval_seconds)
            except TimeoutError:
                pass
    finally:
        if attempts is not None:
            data["host_sampling_stopped_at"] = clock.monotonic() - run.start


def summarize(data, threshold):
    _, spec_deltas = _derive_spec_decode(data["snapshots"])
    source_deltas = {}
    for counter in SOURCE_COUNTERS:
        source_deltas |= _derive_prompt_sources(data["snapshots"], counter)[1]
    latest_request_families = {family for family, _, _ in MTPLX.values()}
    groups = defaultdict(list)
    phases = defaultdict(set)
    for snap in data["snapshots"]:
        for sample in snap.get("samples", []):
            if _fresh_observation(sample) and sample["family"] not in latest_request_families:
                key = (sample["name"], str(sorted(sample["labels"].items())))
                groups[key].append((snap, sample))
                phases[snap["phase"]].add(key)
    rows = []
    pressure = False
    for key, pairs in groups.items():
        values = [s["value"] for _, s in pairs]
        first = pairs[0][1]
        row = {
            "name": key[0],
            "labels": first["labels"],
            "family": first["family"],
            "unit": first["unit"],
            "kind": first["kind"],
            "samples": len(values),
            "first_collected_at": pairs[0][0]["collected_at"],
            "last_collected_at": pairs[-1][0]["collected_at"],
        }
        if first["kind"] == "gauge":
            row.update(min=min(values), max=max(values), peak=max(values))
            pressure |= first["family"] == "cache_occupancy" and max(values) >= threshold
        else:
            resets = sum(b < a for a, b in zip(values, values[1:]))
            row.update(
                resets=resets,
                delta=None if resets or len(values) < 2 else values[-1] - values[0],
                interpretation="reset/restart; delta unknown"
                if resets
                else "shared endpoint counter window; attribution unknown",
            )
        if first["name"] in SPEC_DECODE or first["name"] in SOURCE_COUNTERS:
            identity = (first["family"], tuple(sorted(first["labels"].items())))
            deltas = source_deltas if first["name"] in SOURCE_COUNTERS else spec_deltas
            row.update(delta=deltas.get(identity),
                       interpretation="Matched fresh adjacent server-wide intervals only; excluded intervals are unknown; attribution unknown.")
        rows.append(row)
    identities = {
        str(sorted(sample["labels"].items()))
        for snap in data["snapshots"]
        for sample in snap.get("samples", [])
    }
    data.update(
        series=rows,
        phases={phase: len(keys) for phase, keys in phases.items()},
        cache_pressure={
            "threshold": threshold,
            "status": "observed"
            if pressure
            else "not_exercised"
            if any(r["family"] == "cache_occupancy" for r in rows)
            else "unverified",
        },
        label_scopes=sorted(identities),
        failures=sum(s["status"] not in states.TELEMETRY_USABLE_STATUSES for s in data["snapshots"]),
        interpretation="Concurrent observations provide context, not causality. Sampling can miss peaks. Missing counters are unknown. Label changes create separate series; counters are never joined across replicas.",
    )
    data["derived"] = derive_server_metrics(data, host_configured=data.get("host_configured", False))
    return data


async def _scrape_host(run, target, phase):
    """Independent read-only exporter; never forward inference/runtime credentials."""
    from urllib.parse import urlsplit

    result = {"phase": phase, "collected_at": stamp(),
              "elapsed_seconds": clock.monotonic() - run.start, "samples": [],
              "host_identity": urlsplit(target.host_metrics_url).hostname,
              "collection_period_seconds": run.config.metrics_interval_seconds,
              "max_age_seconds": run.config.metrics_max_age_seconds,
              "scope": "server-wide; configured exporter host, not runner resources"}
    remaining = min(run.config.metrics_timeout_seconds, run.deadline - clock.monotonic())
    if run.stop.is_set() or remaining <= 0:
        return result | {"status": states.TELEMETRY_RUN_STOPPED, "reason": "Run stopped or deadline reached."}
    try:
        def make_client():
            verify = ssl.create_default_context(cafile=run.config.ca_bundle) if run.config.ca_bundle else True
            return outbound.attach(httpx.AsyncClient(verify=verify, proxy=run.config.proxy, timeout=remaining,
                                                     follow_redirects=False))
        async with asyncio.timeout(remaining):
            client = await asyncio.to_thread(make_client)
            async with client:
                async with client.stream("GET", target.host_metrics_url) as response:
                    response.raise_for_status()
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > MAX_METRICS_BODY_BYTES:
                            return result | {"status": states.TELEMETRY_RESPONSE_LIMIT, "reason": "Host statistics response exceeds 1 MiB."}
                        body.extend(chunk)
        result.update(await asyncio.to_thread(_parse_body, body, target, run.config, host=True))
        hosts = {s["labels"].get("nodename") for s in result["samples"]
                 if s["family"] == "host_identity" and not s["stale"]}
        result["reported_host_identities"] = sorted(h for h in hosts if h)
    except (httpx.HTTPError, OSError, ValueError, UnicodeError, TimeoutError) as exc:
        logger.debug("Statistics collection failed", exc_info=True)
        result.update(status=states.TELEMETRY_CONNECTION_FAILURE, reason=f"Host statistics unavailable ({type(exc).__name__}).")
    result["scrape_duration_seconds"] = clock.monotonic() - run.start - result["elapsed_seconds"]
    return result


async def scrape(run, target, phase, *, force=False, host_attempts=None):
    runtime = _scrape_runtime(run, target, phase, force=force)
    if not target.host_metrics_url:
        return await runtime

    async def collect_host():
        # gather schedules both coroutines. Timestamp the actual host start, even if cancelled,
        # and preserve a finished host reading if the runtime scrape is still pending at teardown.
        if host_attempts is None:
            return await _scrape_host(run, target, phase)
        attempt = {"elapsed_seconds": clock.monotonic() - run.start}
        host_attempts.append(attempt)
        attempt["host"] = await _scrape_host(run, target, phase)
        return attempt["host"]

    result, host = await asyncio.gather(runtime, collect_host())
    result["host"] = host
    result["host_configured"] = True
    return result


def _derived(value, unit, source, *, reason=None, action=None, cause=None, detail=None, state=None, samples=0, eligible=0, **details):
    state = state or ("measured" if value is not None else "insufficient_evidence")
    states.check_metric_state(state, value)
    return {"value": value, "unit": unit, "source": source, "state": state,
            "reason": reason, "action": action, "cause": cause, "detail": detail,
            "sample_count": samples, "eligible_count": eligible, "scope": "server-wide",
            "details": details}


def _families_truncated(snapshot, families):
    truncated = snapshot.get("truncated_families")
    if isinstance(truncated, list) and truncated and all(isinstance(f, str) and f in METRIC_FAMILIES for f in truncated):
        return bool(set(families).intersection(truncated))
    return bool(snapshot.get("series_limit_reached") or truncated)


def _fresh_families(snapshot, families):
    """A failed, truncated, duplicate or stale scope cannot form a counter interval."""
    if (snapshot.get("status") not in {states.TELEMETRY_AVAILABLE, states.TELEMETRY_ABSENT_FAMILIES}
            or _families_truncated(snapshot, families)
            or set(families).intersection(snapshot.get("invalid_families", []))):
        return None
    rows = {family: {} for family in families}
    for sample in snapshot.get("samples", []):
        family = sample.get("family")
        if family not in rows:
            continue
        labels = tuple(sorted(sample.get("labels", {}).items()))
        value = sample.get("value")
        if sample.get("stale") or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or labels in rows[family]:
            return None
        rows[family][labels] = value
    return rows if all(rows.values()) else None


def _counter_intervals(snapshots, families, *, matching=True):
    intervals, excluded = [], 0
    for left, right in zip(snapshots, snapshots[1:]):
        elapsed = right.get("elapsed_seconds", 0) - left.get("elapsed_seconds", 0)
        a, b = _fresh_families(left, families), _fresh_families(right, families)
        identity_changed = (left.get("reported_host_identities") != right.get("reported_host_identities")
                            or left.get("host_identity") != right.get("host_identity"))
        identity_truncated = "host_cpu_seconds" in families and any(
            "host_identity" in (snap.get("truncated_families") or []) for snap in (left, right))
        if (identity_changed or identity_truncated or elapsed <= 0 or not a or not b
                or any(a[f].keys() != b[f].keys() for f in families)):
            excluded += 1
            continue
        if matching and any(a[f].keys() != a[families[0]].keys() for f in families):
            excluded += 1
            continue
        deltas = {f: {labels: b[f][labels] - value for labels, value in a[f].items()} for f in families}
        if any(v < 0 for rows in deltas.values() for v in rows.values()):
            excluded += 1
            continue
        if len(families) == 2 and families[0].endswith("_sum") and any(
                deltas[families[1]][labels] == 0 and value != 0 for labels, value in deltas[families[0]].items()):
            excluded += 1
            continue
        intervals.append((elapsed, deltas))
    return intervals, excluded


def vllm_prefill_interval(before, after, answered):
    """What vLLM's prefill counters recorded between two reads, or why they cannot supply a rate.

    ``answered`` holds the model names in the responses, which reports already keep in full."""
    if reason := before.get("reason") or after.get("reason"):
        return {"reason": reason}
    if before["started"] != after["started"]:
        return {"reason": "vLLM's metrics came from different server processes, such as after a restart or from "
                          "another replica."}
    intervals, _ = _counter_intervals([before, after], VLLM_PREFILL_SERIES)
    if not intervals:
        return {"reason": "vLLM's prefill counters were reset, duplicated or covered different engines during the "
                          "measurement."}
    deltas = intervals[0][1]
    computed, requests, seconds, timed, local = (deltas[name] for name in VLLM_PREFILL_SERIES)
    if requests != timed or any(not count and (computed[labels] or seconds[labels]) for labels, count in requests.items()):
        return {"reason": "vLLM's prefill time and token histograms cover different requests."}
    if any(tokens and not seconds[labels] for labels, tokens in computed.items()):
        return {"reason": "vLLM recorded computed tokens without any prefill time."}
    if local != computed:
        return {"reason": "vLLM's computed-token histogram and counter disagree. Other traffic or a separate prefill "
                          "worker can cause this."}
    models = {dict(labels).get("model_name", "") for labels, count in requests.items() if count}
    if len(models) > 1:
        return {"reason": "vLLM's metrics count requests for several models."}
    # Compare the served name itself: Prometheus escapes labels, and two names can redact alike.
    model = re.sub(r"\\(.)", lambda escape: "\n" if escape[1] == "n" else escape[1], "".join(models))
    if models and model not in answered:
        # vLLM labels its metrics with the name its responses use, except for adapters.
        names = ", ".join(sorted(sanitize(name) for name in answered if name))
        return {"reason": f"vLLM's metrics are for model {sanitize(model) or 'unknown'}, but the responses name "
                          f"{names or 'no model'}. An adapter, a gateway alias or another server's metrics can cause this."}
    return {"model": model, "requests": int(sum(requests.values())), "computed_tokens": int(sum(computed.values())),
            "prefill_seconds": sum(seconds.values())}


def _series_created(snapshot, family):
    return {tuple(sorted(sample["labels"].items())): sample.get("created")
            for sample in snapshot.get("samples", []) if sample.get("family") == family}


def _derive_prompt_sources(snapshots, counter):
    """Count one counter's disjoint token sources over the same server intervals."""
    if not any(s.get("profile") == "vllm-v1" for s in snapshots):
        return {}, {}
    family, expected = V1[counter][0], SOURCE_COUNTERS[counter]
    cached = counter == CACHED_PROMPT_SOURCE_COUNTER
    prefix = "server_cached_prompt" if cached else "server_prompt"
    action = ("Use vLLM 0.32 or later and check that all five source labels appear in two consecutive scrapes "
              "of the same server process." if cached else
              "Check all three source labels across two consecutive vLLM scrapes.")
    totals = dict.fromkeys(expected, 0)
    raw = defaultdict(int)
    windows = []
    for left, right in zip(snapshots, snapshots[1:]):
        if (left.get("endpoint") != right.get("endpoint")
                or any(s.get("profile") != "vllm-v1" for s in (left, right))):
            continue
        intervals, _ = _counter_intervals([left, right], [family])
        if not intervals:
            continue
        # After a restart a counter can pass its old value before the next scrape.
        if cached and (left.get("cached_source_process_start") != right.get("cached_source_process_start")
                       or _series_created(left, family) != _series_created(right, family)):
            continue
        # Remove only the source dimension. Every engine/model/replica must
        # report all sources. A missing external counter is not a measured zero.
        counters = intervals[0][1][family]
        groups = defaultdict(set)
        for labels in counters:
            scope = dict(labels)
            source = scope.pop("source", None)
            groups[tuple(scope.items())].add(source)
        if any(sources != expected.keys() for sources in groups.values()):
            continue
        windows.append((left["elapsed_seconds"], right["elapsed_seconds"]))
        for labels, delta in counters.items():
            totals[dict(labels)["source"]] += int(delta)
            raw[(family, labels)] += int(delta)

    eligible = max(0, len(snapshots) - 1)
    metrics = {}
    for source, count in totals.items():
        metrics[f"{prefix}_{source}_tokens"] = _derived(
            count if windows else None, "tokens", f'{counter}{{source="{source}"}}',
            samples=len(windows), eligible=eligible,
            observed_intervals=len(windows), excluded_intervals=eligible - len(windows),
            first_elapsed_seconds=windows[0][0] if windows else None,
            last_elapsed_seconds=windows[-1][1] if windows else None,
            duration_seconds=sum(end - start for start, end in windows),
            restore_tier=source if source in {"host", "disk"} else None, attribution="Server-wide, including any concurrent traffic.",
            reason=None if windows else "No complete, fresh prompt-source interval with stable counters.",
            cause=None if windows else "data_missing",
            action=None if windows else action,
        )
    return metrics, raw


def _whole_counters(snapshots, families):
    return all(float(sample["value"]).is_integer() for snap in snapshots for sample in snap.get("samples", [])
               if sample.get("family") in families)


def _spec_positions(left, right, totals):
    family = "spec_decode_accepted_tokens_per_pos"
    intervals, _ = _counter_intervals([left, right], [family])
    if not intervals or not _whole_counters([left, right], [family]):
        return None
    deltas = intervals[0][1][family]
    scopes = defaultdict(dict)
    for labels, value in deltas.items():
        labels = dict(labels)
        position = labels.pop("position", "")
        if not re.fullmatch(r"0|[1-9][0-9]*", position):
            return None
        scopes[tuple(sorted(labels.items()))][int(position)] = value
    if scopes.keys() != totals["spec_decode_drafts"].keys():
        return None
    for labels, counts in scopes.items():
        ordered = sorted(counts)
        values = [counts[p] for p in ordered]
        if (ordered != list(range(len(ordered)))
                or sum(values) != totals["spec_decode_accepted_tokens"][labels]
                or any(b > a for a, b in zip(values, values[1:]))
                or values[0] > totals["spec_decode_drafts"][labels]):
            return None
    return deltas


def _derive_sglang_spec_decode(snapshots):
    """Latest scheduler values, kept per label set; never pooled or differenced."""
    latest = snapshots[-1] if snapshots else {}
    metrics = {}
    for family, unit, field, definition in (
        ("spec_decode_sglang_acceptance_length", "tokens/forward", "acceptance_length",
         "Mean accepted draft tokens plus bonus token per forward"),
        ("spec_decode_sglang_acceptance_ratio", "fraction", "acceptance_ratio",
         "Accepted / proposed draft tokens in the scheduler reporting interval"),
    ):
        fresh = _fresh_families(latest, [family])
        values = fresh[family] if fresh else {}
        if field == "acceptance_ratio" and any(v > 1 for v in values.values()):
            values = {}
        series = [{"labels": dict(labels), field: value} for labels, value in sorted(values.items())]
        value = series[0][field] if len(series) == 1 else series or None
        row = _derived(value, unit, f"{definition}; latest SGLang-reported gauge, not a run-window total",
            samples=len(series), eligible=sum(s.get("family") == family for s in latest.get("samples", [])),
            reason=None if series else "No valid SGLang gauge in the latest scrape; enabled state is unknown.",
            cause="data_missing" if value is None else None,
            measurement="scheduler_gauge", activity="unknown", series=series,
            collected_at=latest.get("collected_at"), elapsed_seconds=latest.get("elapsed_seconds"),
            aggregation="Each scheduler label series is separate; no pooling, sums or run-window averages.",
            freshness="Exporter values may describe an earlier scheduler interval; source freshness without timestamps is unknown. A fresh scrape does not establish activity during this run.",
            attribution="Server-wide values are not linked to selected requests or evidence of speedup.")
        if value is None:
            row["action"] = "Enable SGLang metrics and collect a valid scheduler gauge; absent values do not establish disabled speculation."
        metrics[family] = row
    return metrics


def _derive_spec_decode(snapshots):
    families = ["spec_decode_drafts", "spec_decode_draft_tokens", "spec_decode_accepted_tokens"]
    eligible = max(0, len(snapshots) - 1)
    totals = dict.fromkeys(families, 0.0)
    raw, positions = defaultdict(float), defaultdict(lambda: [0.0, 0.0])
    windows, position_windows, generated_windows, generated = [], [], [], 0.0
    for left, right in zip(snapshots, snapshots[1:]):
        intervals, _ = _counter_intervals([left, right], families)
        if not intervals or not _whole_counters([left, right], families):
            continue
        _, deltas = intervals[0]
        if any(deltas[families[2]][labels] > proposed
               or (deltas[families[0]][labels] == 0 and proposed != 0)
               for labels, proposed in deltas[families[1]].items()):
            continue
        if any(not math.isfinite(totals[family] + sum(counters.values()))
               for family, counters in deltas.items()):
            continue
        windows.append((left["elapsed_seconds"], right["elapsed_seconds"]))
        # Zero drafts mean something only if the same engines generated, so one unproven interval voids the total.
        tokens, _ = _counter_intervals([left, right], [families[0], "generated_tokens"])
        if tokens and _whole_counters([left, right], ["generated_tokens"]):
            generated_windows.append(windows[-1])
            generated += sum(tokens[0][1]["generated_tokens"].values())
        for family, counters in deltas.items():
            for labels, value in counters.items():
                totals[family] += value
                raw[(family, labels)] += value
        positional = _spec_positions(left, right, deltas)
        if positional is None:
            continue
        position_windows.append(windows[-1])
        for labels, value in positional.items():
            scope = dict(labels)
            position = int(scope.pop("position"))
            positions[position][0] += value
            positions[position][1] += deltas[families[0]][tuple(sorted(scope.items()))]
            raw[("spec_decode_accepted_tokens_per_pos", labels)] += value

    def coverage(observed):
        return {"observed_intervals": len(observed), "excluded_intervals": eligible - len(observed),
                "duration_seconds": sum(end - start for start, end in observed),
                "first_elapsed_seconds": observed[0][0] if observed else None,
                "last_elapsed_seconds": observed[-1][1] if observed else None,
                "partial_coverage": bool(eligible - len(observed))}

    drafts, proposed, accepted = (totals[family] for family in families)
    activity = "observed" if drafts else "not_observed" if windows else "unknown"
    details = coverage(windows) | {
        "activity": activity,
        "generated_tokens": generated if windows and generated_windows == windows and math.isfinite(generated) else None,
        "attribution": "Server-wide counters may include unrelated shared traffic; not request-linked or evidence of speedup.",
        "activity_scope": "Activity describes valid observed intervals only; zero or missing counters do not establish disabled speculative decoding.",
    }
    reason = "No fresh coherent draft/proposed/accepted counter interval; counters may be absent, stale, reset, incomplete or inconsistent."
    metrics = {}
    for family, unit in zip(families, ("drafts", "tokens", "tokens")):
        metrics[family] = _derived(totals[family] if windows else None, unit,
            "Sum of matching adjacent speculative-decoding counter deltas; server-wide",
            samples=len(windows), eligible=eligible, reason=None if windows else reason,
            cause="data_missing" if not windows else None,
            action=None if windows else "Check that the exporter exposes coherent draft, proposed-token and accepted-token counters.", **details)
    for key, value, unit, formula in (
        ("spec_decode_proposal_length", proposed / drafts if drafts else None, "tokens/draft", "Δproposed tokens / Δdrafts"),
        ("spec_decode_acceptance_ratio", accepted / proposed if proposed else None, "fraction", "Δaccepted tokens / Δproposed tokens"),
    ):
        metrics[key] = _derived(value, unit, formula + "; pooled matching server-wide intervals",
            samples=len(windows), eligible=eligible,
            reason=None if value is not None else reason if not windows else "No nonzero denominator in valid observed intervals; ratio unavailable.",
            cause="data_missing" if not windows else "too_few_samples" if value is None else None,
            action=None if value is not None else "Run more requests so speculative-decoding counters change between scrapes.",
            **details)
    metrics["spec_decode_drafts"]["details"]["generation_coverage"] = coverage(generated_windows)
    metrics["spec_decode_accepted_tokens"]["details"].update(
        accepted_tokens_by_position=[{"position": position, "accepted_tokens": count, "drafts": denominator,
                                     "acceptance_ratio": count / denominator if denominator else None}
                                    for position, (count, denominator) in sorted(positions.items())],
        position_coverage=coverage(position_windows),
        position_denominator="All drafts on engines exposing this zero-based position; not conditional on the position being proposed.")
    return metrics, dict(raw)


def _mean_duration(snapshots, family):
    sum_family, count_family = family + "_sum", family + "_count"
    intervals, excluded = _counter_intervals(snapshots, [sum_family, count_family])
    count = sum(sum(d[count_family].values()) for _, d in intervals)
    total = sum(sum(d[sum_family].values()) for _, d in intervals)
    return _derived(1000 * total / count if count else None, "ms", "1000 × matching Δsum / Δcount; server-wide",
                    samples=count, eligible=len(snapshots), reason=None if count else
                    "No fresh matching duration sum/count increments; reset, missing scope or zero count.",
                    cause=("data_missing" if excluded else "too_few_samples") if not count else None,
                    action=None if count else
                    "Check exporter resets and matching label scopes; collect a fresh stable duration-counter interval." if excluded else
                    "Run more requests so duration counters change between scrapes.",
                    duration_seconds=sum(t for t, _ in intervals), excluded_intervals=excluded,
                    attribution="Includes other server traffic; not request-linked.")


def _histogram_percentiles(snapshots, family):
    bucket_family = family + "_bucket"
    intervals, excluded = _counter_intervals(snapshots, [bucket_family])
    buckets, resolutions, population = defaultdict(float), set(), 0
    valid_intervals = 0
    for _, deltas in intervals:
        scopes = defaultdict(dict)
        try:
            for labels, value in deltas[bucket_family].items():
                labels = dict(labels)
                bound = float(labels.pop("le"))
                scopes[tuple(sorted(labels.items()))][bound] = value
        except (KeyError, ValueError):
            excluded += 1
            continue
        layouts = {tuple(sorted(rows)) for rows in scopes.values()}
        if len(layouts) != 1 or any(math.inf not in rows or any(b < a for a, b in zip(
                [rows[k] for k in sorted(rows)], [rows[k] for k in sorted(rows)][1:])) for rows in scopes.values()):
            excluded += 1
            continue
        layout = next(iter(layouts))
        if any(bound < 0 for bound in layout) or resolutions and layout not in resolutions:
            excluded += 1
            continue
        resolutions.add(layout)
        valid_intervals += 1
        for rows in scopes.values():
            population += rows[math.inf]
            for bound, count in rows.items():
                buckets[bound] += count
    output = {}
    for quantile in (.95, .99):
        value, bounds = None, None
        if population:
            rank, previous_bound, previous_count = quantile * population, 0.0, 0.0
            for bound in sorted(buckets):
                count = buckets[bound]
                if count >= rank:
                    bounds = [previous_bound, bound if math.isfinite(bound) else None]
                    if math.isfinite(bound) and count > previous_count:
                        value = 1000 * (previous_bound + (bound - previous_bound) * (rank - previous_count) / (count - previous_count))
                    break
                previous_bound, previous_count = bound, count
        output[f"p{int(quantile * 100)}"] = _derived(
            value, "ms", "Linear interpolation within classic histogram Δbucket counts; server-wide",
            state="estimated" if value is not None else "insufficient_evidence", samples=population,
            eligible=len(snapshots), reason=None if value is not None else
            "No complete compatible histogram increments, zero observations, or percentile falls in unbounded +Inf bucket.",
            cause="too_few_samples" if value is None else None,
            action=None if value is not None else "Run more requests so histogram counters change between scrapes.",
            bucket_bounds_seconds=bounds,
            bucket_resolution_seconds=[b for b in sorted(buckets) if math.isfinite(b)],
            excluded_intervals=excluded, observed_intervals=valid_intervals,
            approximation="Uniform observations within each finite bucket; no exact percentile or maximum.")
    return output


def _derive_mtplx(snapshots):
    if not any(snap.get("profile", snap.get("mapping")) == "mtplx" for snap in snapshots):
        return {}
    latest = snapshots[-1]
    outcome_reason = latest.get("latest_outcome_reason")
    timestamp_reason = latest.get("latest_timestamp_reason")
    rows = {}
    for family, unit, label in MTPLX.values():
        fresh = (_fresh_families(latest, [family])
                 if latest.get("latest_outcome") not in {"failed", "cancelled", "unknown"} else None)
        values = fresh[family] if fresh else {}
        value = next(iter(values.values())) if len(values) == 1 else None
        row = _derived(value, unit,
            "MTPLX latest completed request; may predate this run; not linked to the selected requests. No averaging or counter deltas.",
            samples=int(value is not None), eligible=1,
            reason=None if value is not None else outcome_reason or timestamp_reason or "No valid fresh field in the final scrape's latest completed request; missing is unknown, not zero.",
            cause="data_missing" if value is None else None,
            collected_at=latest.get("collected_at"), completed_at_s=latest.get("latest_completed_at_s"),
            latest_outcome=latest.get("latest_outcome"), latest_outcome_flags=latest.get("latest_outcome_flags", {}),
            invalid_outcome_flags=latest.get("invalid_outcome_flags", []),
            freshness="Completed-request timestamp when supplied; otherwise source freshness is unknown.",
            selected_window_attribution="not established",
            aggregation="One latest completed request from the final scrape; repeated polls and recent records are not accumulated.")
        row.update(label="MTPLX latest completed request " + label,
                   scope="latest completed request at server endpoint")
        if value is None:
            row["action"] = ("Collect a successful MTPLX request receipt; failed, cancelled or invalid-outcome receipts cannot supply completed-request observations."
                             if outcome_reason else
                             "Collect an MTPLX envelope with a valid latest completed-request field; check the source timestamp and configured maximum age.")
        rows[family] = row
    return rows


def _clock_count_metric(snapshots):
    """Largest adverse DCGM_EXP_CLOCK_EVENTS_COUNT rolling count; benign events are not throttling."""
    rows = [row for snap in snapshots for row in snap.get("gpu_clock_counts", [])]
    reported = [row for row in rows if row.get("labels", {}).get("clock_event") in GPU_CLOCK_EVENTS]
    adverse = [row for row in reported if not row.get("stale") and _dcgm_value(row["value"])]
    partial = len(adverse) != len(reported) or any(
        _families_truncated(snap, {"throttling"}) or "throttling" in snap.get("invalid_families", [])
        for snap in snapshots)
    return _derived(max((row["value"] for row in adverse), default=None), "count",
        f"Maximum adverse {CLOCK_EVENTS_METRIC} rolling count over window_size_in_ms; it may include time "
        "before the run and is not a point-in-time gauge", samples=len(adverse), eligible=len(snapshots),
        partial_coverage=partial, reason=None if adverse else
        f"dcgm-exporter returned no usable adverse {CLOCK_EVENTS_METRIC} counts." if partial else
        f"dcgm-exporter publishes {CLOCK_EVENTS_METRIC} but reported no adverse clock events." if rows else
        f"The exporter returned no {CLOCK_EVENTS_METRIC} rows.",
        cause=None if adverse else "data_missing",
        action=None if adverse or rows else "Check the exporter exposes this gauge for your hardware/runtime.",
        aggregation="Maximum across observed rolling counts/devices, not sum or time-weighted mean.")


def derive_server_metrics(data, *, host_configured=False):
    """Derive server-wide observations from adjacent compatible scrape intervals.

    Scopes must match at both ends and across paired families. Counter resets,
    stale/missing data, failed scrapes and label/replica changes exclude intervals;
    coverage records exclusions. Replica sums/counts and bucket counts are pooled,
    never replica percentiles. Rates use actual elapsed seconds, not the configured
    polling interval. Source freshness without exporter timestamps stays unknown.
    """
    snapshots = data.get("snapshots", [])
    metrics, _ = _derive_spec_decode(snapshots)
    for counter in SOURCE_COUNTERS:
        metrics.update(_derive_prompt_sources(snapshots, counter)[0])
    metrics.update(_derive_sglang_spec_decode(snapshots))
    metrics.update(_derive_mtplx(snapshots))
    for family in ("server_ttft", "server_queue", "server_inference"):
        metrics[family + "_mean_ms"] = _mean_duration(snapshots, family)
        for percentile, row in _histogram_percentiles(snapshots, family).items():
            metrics[family + "_" + percentile + "_ms"] = row
    for family in ("prompt_tokens", "generated_tokens", "preemptions", "retractions"):
        intervals, excluded = _counter_intervals(snapshots, [family])
        duration = sum(t for t, _ in intervals)
        delta = sum(sum(d[family].values()) for _, d in intervals)
        key = "server_" + family + "_per_second"
        metrics[key] = _derived(delta / duration if duration else None,
                               "tokens/s" if family.endswith("tokens") else "events/s",
                               "Compatible server-wide counter delta / actual sample duration",
                               samples=len(intervals), eligible=max(0, len(snapshots)-1),
                               duration_seconds=duration, counter_delta=delta, excluded_intervals=excluded,
                               reason=None if duration else "No fresh stable counter interval; resets, missing samples or changing labels.",
                               cause="data_missing" if not duration else None,
                               action=None if duration else "Check for fresh matching counter samples without resets or changing labels; run more requests between scrapes.")
    intervals, excluded = _counter_intervals(snapshots, ["prefix_hits", "prefix_queries"])
    hits = sum(sum(d["prefix_hits"].values()) for _, d in intervals)
    queries = sum(sum(d["prefix_queries"].values()) for _, d in intervals)
    metrics["prefix_cache_hit_ratio"] = _derived(hits / queries if queries and hits <= queries else None,
        "fraction", "Matching prefix-cache hit/query token-counter deltas; server-wide",
        samples=queries, eligible=len(snapshots), excluded_intervals=excluded,
        reason=None if queries and hits <= queries else "No compatible nonzero hit/query deltas; missing is not zero.",
        cause="data_missing" if not (queries and hits <= queries) else None,
        action=None if queries and hits <= queries else "Check that the exporter exposes matching prefix-cache hit and query counters; run more requests between scrapes.")
    # Runtime direct gauges retain their units; average samples is not a time-weighted average.
    for family in ("running", "waiting", "cache_occupancy", "prefix_hit_rate", "memory", "utilization",
                   "temperature", "device_errors"):
        samples = [s for snap in snapshots for s in snap.get("samples", [])
                   if s.get("family") == family and _fresh_observation(s)]
        unit = samples[0]["unit"] if samples else {
            "running": "requests", "waiting": "requests", "cache_occupancy": "fraction",
            "prefix_hit_rate": "fraction", "memory": "bytes", "utilization": "ratio",
            "temperature": "celsius", "device_errors": "code"}[family]
        metrics[family] = _derived(max((s["value"] for s in samples), default=None), unit,
            "Maximum fresh runtime-reported gauge sample; server-wide", samples=len(samples),
            eligible=len(snapshots), reason=None if samples else f"The exporter returned no fresh {family} samples.",
            cause="data_missing" if not samples else None,
            action=None if samples else "Check the exporter exposes this gauge for your hardware/runtime.",
            aggregation="Maximum across observed samples/replicas, not sum or time-weighted mean.")
    metrics["throttling"] = _clock_count_metric(snapshots)
    host_snapshots = [snap.get("host", {"status": "missing", "elapsed_seconds": snap.get("elapsed_seconds", 0)})
                      for snap in snapshots]
    configured = host_configured or data.get("host_configured") or any("host" in snap for snap in snapshots)
    metrics.update(_derive_host(host_snapshots, configured))
    profiles = {snap.get("profile", snap.get("mapping")) for snap in snapshots
                if snap.get("profile", snap.get("mapping"))}
    mappings = {"vllm-v1": V1, "vllm-legacy": LEGACY, "sglang": SGLANG, **ENGINE_METRICS}
    support = {family for profile in profiles for family, _, _ in mappings.get(profile, {}).values()}
    for key, row in metrics.items():
        row["details"].setdefault("freshness", "Exporter timestamps when supplied; scrape-only samples have unknown source freshness.")
        row["details"].setdefault("partial_coverage", bool(row["details"].get("excluded_intervals")))
        if row["value"] is None and not key.startswith("host_"):
            if not snapshots or all(snap.get("status") == "not_enabled" for snap in snapshots):
                row.update(state="not_collected", cause="collector_unavailable", reason="This saved run has no runtime metrics discovery or collection evidence.",
                           action="New runs discover same-origin /metrics automatically; set targets[].metrics_url only for a different exporter route.")
            elif not any(snap.get("status") in states.TELEMETRY_USABLE_STATUSES for snap in snapshots):
                latest = snapshots[-1]
                row.update(state="not_collected", cause="collector_unavailable", reason=latest.get("reason") or "Runtime metrics discovery did not return usable evidence.",
                    action=("Supply targets[].metrics_url for an existing exporter at a different route." if latest.get("status") == states.TELEMETRY_ENDPOINT_ABSENT
                            else "Supply metrics_api_key_env or metrics_headers_env for the exporter." if latest.get("status") == states.TELEMETRY_AUTHENTICATION_DENIED
                            else "Check the recorded exporter discovery result; server-only evidence is unavailable from chat responses."))
                row["details"].update(collection_status=latest.get("status"), endpoint=latest.get("endpoint"),
                                      endpoint_source=latest.get("endpoint_source"))
            elif profiles == {"mtplx"} and not key.startswith("mtplx_latest_"):
                row.update(state="not_supported", cause="endpoint_unsupported", reason="MTPLX completed-request JSON does not expose this live gauge or cumulative counter contract.",
                           action=None)
            elif profiles and key.startswith("spec_decode_sglang_") and "sglang" not in profiles:
                row.update(state="not_supported", cause="endpoint_unsupported", reason="SGLang scheduler gauges require the sglang metrics profile.", action=None)
            elif profiles and key.startswith("spec_decode_") and not key.startswith("spec_decode_sglang_") and "vllm-v1" not in profiles:
                row.update(state="not_supported", cause="endpoint_unsupported", reason="Optional speculative-decoding counters are documented only for the vllm-v1 profile.", action=None)
            elif profiles and key.startswith(("server_ttft_", "server_queue_", "server_inference_")):
                family = key.rsplit("_", 2)[0]
                required = family + ("_bucket" if "_p95_" in key or "_p99_" in key else "_sum")
                if required not in support:
                    reason = (f"The metrics exporter at {redact_url(snapshots[-1].get('endpoint') or 'the configured endpoint')} "
                              f"does not expose a TTFT histogram (profile {', '.join(sorted(profiles))})."
                              if family == "server_ttft" else
                              f"Runtime profile {', '.join(sorted(profiles))} exposes no documented {required} family in Giraffe's metric contract.")
                    row.update(state="not_supported", cause="endpoint_unsupported",
                               reason=reason if len(reason) <= 200 else "The metrics exporter does not expose this documented duration histogram in the selected runtime profile.",
                               detail=reason if len(reason) > 200 else None, action=None)
            # Partial staleness must not replace an interval-specific explanation or
            # bypass duration-family applicability checks below.
            if not row.get("cause") and row["state"] != "not_collected" and any(
                    snap.get("status") == states.TELEMETRY_STALE_SAMPLES for snap in snapshots):
                row.update(cause="data_missing", reason="Exporter samples were stale (no fresh timestamps or changing values).",
                           action="Check the exporter is live during the run.")
            if row.get("cause") == "endpoint_unsupported" or row["state"] == "not_collected":
                if len(row["reason"] or "") > 200:
                    row["detail"] = row["reason"]
                    latest = snapshots[-1]
                    row["reason"] = ("The metrics exporter returned HTTP 404." if latest.get("status") == states.TELEMETRY_ENDPOINT_ABSENT
                                     else "Runtime metrics collection did not return usable evidence; see the recorded exporter discovery result.")
                continue
            duration_family = next((family for family in ("server_ttft", "server_queue", "server_inference")
                                    if key.startswith(family + "_")), None)
            required = (duration_family + ("_bucket" if "_p95_" in key or "_p99_" in key else "_sum")
                        if duration_family else None)
            present = {sample.get("family") for snap in snapshots for sample in snap.get("samples", [])}
            if required and required not in present and profiles:
                latest = snapshots[-1]
                if duration_family == "server_ttft":
                    reason = (f"The metrics exporter at {redact_url(latest.get('endpoint') or 'the configured endpoint')} "
                              f"does not expose a TTFT histogram (profile {', '.join(sorted(profiles))}).")
                else:
                    reason = f"The metrics exporter does not expose {required} (profile {', '.join(sorted(profiles))})."
                row.update(state="not_supported", cause="endpoint_unsupported",
                           reason=reason if len(reason) <= 200 else "The metrics exporter does not expose a TTFT histogram in this runtime profile.",
                           detail=reason if len(reason) > 200 else None, action=None)
            elif (duration_family and not ("_p95_" in key or "_p99_" in key)
                  and (len(snapshots) < 2 or not row.get("reason"))):
                row.update(cause="too_few_samples",
                           reason=(f"{'Server TTFT' if duration_family == 'server_ttft' else duration_family.replace('_', ' ').capitalize()} "
                                   f"needs two scrapes with new requests between them; got {len(snapshots)} scrape(s) "
                                   f"and {row['sample_count']:g} new request(s)."),
                           action="Run more requests (raise Maximum requests) so the counters move between scrapes.")
            elif not row.get("cause"):
                row.update(cause="too_few_samples" if len(snapshots) < 2 else "unknown")
                if not row.get("reason"):
                    row["reason"] = f"The exporter returned no compatible {key} observations in {len(snapshots)} scrape(s)."
                if not row.get("action"):
                    row["action"] = "Check the exporter samples for missing fields, counter resets or changing labels; rerun with more requests."
    for row in metrics.values():
        states.check_metric_state(row["state"], row["value"])
    return metrics


def _derive_host(snapshots, configured):
    intervals, excluded = _counter_intervals(snapshots, ["host_cpu_seconds"])
    idle, total = 0, 0
    valid_cpu_intervals = 0
    for _, deltas in intervals:
        modes = defaultdict(set)
        for labels in deltas["host_cpu_seconds"]:
            labels = dict(labels)
            mode = labels.pop("mode", None)
            modes[tuple(sorted(labels.items()))].add(mode)
        if any("idle" not in values or not (values - {None, "idle", "guest", "guest_nice"}) for values in modes.values()):
            excluded += 1
            continue
        valid_cpu_intervals += 1
        for labels, delta in deltas["host_cpu_seconds"].items():
            mode = dict(labels).get("mode")
            # guest time is already included in user/nice in node_exporter Linux counters.
            if mode in {"guest", "guest_nice"}:
                continue
            total += delta
            if mode == "idle":
                idle += delta
    cpu = 100 * (1 - idle / total) if total and any(
        dict(labels).get("mode") == "idle" for _, d in intervals for labels in d["host_cpu_seconds"]) else None
    rows = {"host_cpu_percent": _derived(cpu, "percent", "100 × (1 − Δidle / Δtotal CPU seconds); node_exporter; server-wide",
        samples=valid_cpu_intervals, eligible=max(0, len(snapshots)-1), excluded_intervals=excluded)}
    # Match RAM labels in the latest scrape; stale/missing final RAM stays unavailable.
    ram = None
    for snap in snapshots[-1:]:
        fresh = _fresh_families(snap, ["host_ram_total", "host_ram_available"])
        if fresh and fresh["host_ram_total"].keys() == fresh["host_ram_available"].keys():
            if all(0 <= fresh["host_ram_available"][k] <= v for k, v in fresh["host_ram_total"].items()):
                ram = fresh
                break
    total_ram = sum(ram["host_ram_total"].values()) if ram else None
    used = total_ram - sum(ram["host_ram_available"].values()) if ram else None
    for key, value in (("host_ram_total_bytes", total_ram), ("host_ram_used_bytes", used)):
        rows[key] = _derived(value, "bytes", "Latest matching MemTotal − MemAvailable (used), or MemTotal; node_exporter; server-wide",
                             samples=len(ram["host_ram_total"]) if ram else 0, eligible=len(snapshots))
        if value is None:
            rows[key]["action"] = "Collect fresh matching node_memory_MemTotal_bytes and node_memory_MemAvailable_bytes from the configured exporter."
    identities = sorted({s.get("host_identity") for s in snapshots if s.get("host_identity")})
    for row in rows.values():
        row["details"].update(host_identities=identities, collection_period_seconds=sorted({
            s["collection_period_seconds"] for s in snapshots if "collection_period_seconds" in s}),
            freshness="Exporter timestamp when supplied; otherwise scrape time only, source freshness unknown.")
        if not configured:
            row.update(state="not_collected", cause="not_configured", reason="Server host exporter not configured.",
                       action="Set targets[].host_metrics_url to an existing node_exporter Prometheus-text endpoint.")
        elif row["value"] is None:
            row.update(cause="too_few_samples" if len(snapshots) < 2 else "data_missing",
                       reason=("The host exporter returned no fresh matching CPU counter interval."
                               if row["unit"] == "percent" else "The host exporter returned no fresh matching total/available RAM samples."))
            if not row.get("action"):
                row["action"] = "Check that node_exporter exposes fresh node_cpu_seconds_total samples; run more requests between scrapes."
    return rows


HOST_MEMORY_FAMILIES = {"ram": ("host_ram_total", "host_ram_available", "linux-memtotal-minus-memavailable"),
                        "swap": ("host_swap_total", "host_swap_free", "linux-swaptotal-minus-swapfree")}


def _host_memory_reading(host, metric):
    """(nodename, series labels, total, used) when a scrape has one host and one fresh total/free series."""
    total_family, free_family, _ = HOST_MEMORY_FAMILIES[metric]
    fresh = _fresh_families(host, [total_family, free_family])
    nodes = host.get("reported_host_identities") or [host.get("host_identity")]
    if (not fresh or len(nodes) != 1 or "host_identity" in (host.get("truncated_families") or [])
            or len(fresh[total_family]) != 1 or fresh[total_family].keys() != fresh[free_family].keys()):
        return None
    (labels, total), = fresh[total_family].items()
    for sample in host["samples"]:
        if sample["family"] == "host_identity" and not sample.get("stale"):
            identity = sample["labels"]
            if any(key in identity and identity[key] != value for key, value in labels):
                return None
    free = fresh[free_family][labels]
    return (nodes[0], labels, int(total), int(total - free)) if 0 <= free <= total else None


def host_memory_from_snapshots(serving_telemetry, spans):
    """Host RAM and swap start, peak and end over the node_exporter scrapes due in this target's request spans.

    Same record shape and comparison path as the local sampler in ``resources``. A scrape attempt is due
    when it started inside a span, whether or not it was saved. Coverage is complete when every due
    attempt gave one fresh series from one host and host sampling had not stopped before the last span
    ended. One host identity must hold across every used scrape, RAM and swap together.
    """
    from .resources import HOST_METRICS, _HostWindow, in_spans
    data = serving_telemetry or {}
    snapshots = data.get("snapshots") or []
    due = [attempt for attempt in data.get("host_scrape_attempts") or [] if in_spans(attempt["elapsed_seconds"], spans)]
    hosts = [(snapshots[attempt["snapshot"]] if "snapshot" in attempt else attempt).get("host") or {} for attempt in due]
    stopped_at, late = data.get("host_sampling_stopped_at"), None
    if spans and stopped_at is not None and (spans[-1][1] is None or spans[-1][1] > stopped_at):
        late = (f"Sample limit reached after {stopped_at:.0f} s; raise metrics_max_samples or metrics_interval_seconds."
                if data.get("sample_limit_reached") else "Requests ran after host sampling stopped.")
    window, identities = _HostWindow(), set()
    # A peer still contributes load when it exposes uname without memory gauges.
    reported_nodes = {name for host in hosts for name in host.get("reported_host_identities") or []}
    ambiguous = any("host_identity" in (host.get("truncated_families") or []) for host in hosts)
    for attempt, host in zip(due, hosts):
        reading = {}
        for metric in HOST_METRICS:
            value = _host_memory_reading(host, metric)
            if value is not None:
                node, labels, total, used = value
                identities.add((node, labels))
                reading[metric] = {"total_bytes": total, "used_bytes": used,
                                   "definition": HOST_MEMORY_FAMILIES[metric][2]}
        window.add(reading, attempt["elapsed_seconds"])
    periods = sorted({host["collection_period_seconds"] for host in hosts if "collection_period_seconds" in host})
    collected = [host["collected_at"] for host in hosts if host.get("collected_at")]
    node = next(iter(identities))[0] if len(identities) == 1 else None
    result = {"scope": "host-wide", "source": "node_exporter",
              "host": {"label": node or "configured host exporter", "os": None},
              "window": {"definition": "node_exporter scrapes while this target's requests ran",
                         "interval_seconds": periods[0] if len(periods) == 1 else None,
                         "elapsed_seconds": (window.last - window.first) if window.attempted else None,
                         "started_at": collected[0] if collected else None,
                         "finished_at": collected[-1] if collected else None}}
    if not ambiguous and len(reported_nodes) == 1:
        result["host"]["reported_node"] = next(iter(reported_nodes))
    for metric in HOST_METRICS:
        if len(identities) > 1:
            reason = ("Conflicting host identities in one scrape." if len(due) == 1
                      else "Host identity changed between scrapes.")
            result[metric] = {"state": "not_measured", "reason": reason}
            continue
        result[metric] = window.metric(metric, (
            "No host scrape ran while this target's requests were in flight." if not due else
            f"The host exporter returned no fresh matching {'RAM' if metric == 'ram' else metric} samples."), late)
    return result
