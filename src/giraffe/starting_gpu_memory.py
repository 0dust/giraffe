"""Require fresh, whole-device DCGM memory readings before any target gets traffic."""

from __future__ import annotations

import asyncio
from collections import defaultdict
import re
import time

import httpx

from . import telemetry
from .caps import MAX_METRICS_LABEL_CHARS, MAX_METRICS_LABELS
from .deployment import redact_url
from .models import GPU_DEVICE_PATTERN, RunConfig, Target

_UNITS = {"DCGM_FI_DEV_FB_USED": 1, "DCGM_FI_DEV_FB_USED_BYTES": 2**20}
_MEMORY_NAME = r"DCGM_FI_DEV_FB_USED(?:_BYTES)?"
_MEMORY_START = re.compile(rf'{_MEMORY_NAME}\b|{{[ \t]*"{_MEMORY_NAME}"')
_MEMORY_LINE = re.compile(
    rf'(?:(?P<bare>{_MEMORY_NAME})(?:[ \t]*(?P<bare_labels>{{.*}}))?'
    rf'|{{[ \t]*"(?P<quoted>{_MEMORY_NAME})"[ \t]*(?:,(?P<quoted_labels>.*))?}})'
    r'[ \t]+(?P<value>\S+)(?:[ \t]+(?P<timestamp>\S+))?'
)
_MIG_LABELS = {"GPU_I_ID", "GPU_I_PROFILE", "GPU_CI_ID"}


def _parse_memory(body, target, config):
    # The ordinary observation parser intentionally skips malformed samples and
    # truncates labels. Neither is safe when deciding if a reading is unique.
    by_device = defaultdict(list)
    hosts, instances = set(), set()
    count = 0
    for line in body.decode("utf-8").splitlines():
        line = line.strip()
        if not _MEMORY_START.match(line):
            continue
        count += 1
        if count > config.metrics_max_series:
            return {"reason": "GPU memory series exceeded metrics_max_series."}
        match = _MEMORY_LINE.fullmatch(line)
        if not match:
            return {"reason": "Malformed GPU memory sample."}
        name = match["bare"] or match["quoted"]
        raw_labels = match["bare_labels"]
        if match["quoted_labels"] is not None:
            raw_labels = "{" + match["quoted_labels"] + "}"
        raw_value, raw_time = match["value"], match["timestamp"]
        labels = telemetry.strict_labels(raw_labels, allow_quoted_names=True)
        if (labels is None or len(labels) > MAX_METRICS_LABELS or
                any(len(value) > MAX_METRICS_LABEL_CHARS for value in labels.values())):
            return {"reason": "Invalid or oversized GPU memory labels."}
        if _MIG_LABELS.intersection(labels):
            continue
        hosts.update(labels[key] for key in ("Hostname", "hostname") if labels.get(key))
        if labels.get("instance"):
            instances.add(labels["instance"])
        if len(hosts) > 1 or len(instances) > 1:
            return {"reason": "GPU memory samples identify conflicting serving hosts."}
        gpu = labels.get("gpu")
        uuid = labels.get("UUID") or labels.get("uuid")
        if (("UUID" in labels and "uuid" in labels and labels["UUID"] != labels["uuid"])
                or (gpu is not None and not (gpu.isdigit() and re.fullmatch(GPU_DEVICE_PATTERN, gpu)))
                or (uuid is not None and not (uuid.startswith("GPU-") and re.fullmatch(GPU_DEVICE_PATTERN, uuid)))):
            return {"reason": "Invalid or conflicting GPU device identity."}
        # Exclude DCGM int64 blank/error sentinels before normalizing bytes.
        # Keep non-finite readings (NaN, +Inf, -Inf) attached to their own
        # device. They still count when checking for duplicate readings.
        value = float(raw_value) if len(raw_value) <= 64 and re.fullmatch(telemetry.NUMBER, raw_value, re.ASCII) else None
        used = value / _UNITS[name] if value is not None and 0 <= value < 2**63 - 1024 else None
        timestamp = int(raw_time) if raw_time and re.fullmatch(r"[0-9]{1,19}", raw_time) else None
        sample = {"gpu": gpu, "uuid": uuid, "metric": name, "used_mib": used,
                  "sample_timestamp_ms": timestamp if timestamp is not None and timestamp < 2**63 else None}
        for identity in (gpu, uuid):
            if identity is not None:
                by_device[identity].append(sample)
    return {"samples": by_device}


async def _read(config: RunConfig, target: Target, stop_event, unavailable_reason):
    url = target.metrics_url or target.url
    try:
        url = telemetry.runtime_metrics_url(target)
        if unavailable_reason:
            return redact_url(url), {"reason": unavailable_reason}
        if httpx.URL(url).raw_host != httpx.URL(target.url).raw_host:
            return redact_url(url), {"reason": "The metrics URL must use the serving target's hostname."}
        if stop_event is not None and stop_event.is_set():
            return redact_url(url), {"reason": "Run stopped before GPU memory could be checked."}
        reading = await telemetry.read_runtime_metrics(config, target, url, config.metrics_timeout_seconds, _parse_memory)
        if "reason" not in reading and reading["http_status"] != 200:
            reading = {"reason": f"Expected a complete metrics response (HTTP 200), got HTTP {reading['http_status']}."}
    except httpx.InvalidURL:
        reading = {"reason": "The metrics endpoint URL is invalid."}
    return redact_url(url), reading


def _assess(device, selection, reading, now, max_age):
    row = {"device": device, "gpu": None, "uuid": None, "metric": None,
           "sample_timestamp_ms": None, "used_mib": None, "status": "unverified"}
    if "reason" in reading:
        return row | {"reason": reading["reason"]}
    samples = reading["samples"]
    if not samples.get(device):
        return row | {"reason": "No whole-device memory sample identified this GPU."}
    sample = samples[device][0]
    aliases = {sample["gpu"], sample["uuid"]} - {None}
    if any(len(samples[key]) != 1 for key in aliases):
        return row | {"reason": "Ambiguous GPU identity or multiple memory readings."}
    if len(aliases.intersection(selection.devices)) > 1:
        return row | {"reason": "The same GPU was selected by index and UUID."}
    row.update(sample)
    timestamp, used = row["sample_timestamp_ms"], row["used_mib"]
    if used is None:
        return row | {"reason": "Invalid device memory value."}
    if timestamp is None:
        return row | {"reason": "Missing or invalid source timestamp in milliseconds."}
    age = now - timestamp / 1000
    if age > max_age:
        return row | {"reason": f"The memory sample is stale (older than {max_age:g} seconds)."}
    if age < -5:
        return row | {"reason": "The memory sample is more than five seconds in the future."}
    above = used > selection.max_mib
    amount = int(used) if used.is_integer() else used
    comparison = "above" if above else "within"
    return row | {"status": "over_limit" if above else "pass",
                  "reason": f"GPU {device} used {amount} MiB before the run, {comparison} the {selection.max_mib} MiB limit."}


async def check_starting_gpu_memory(config: RunConfig, *, stop_event=None, unavailable_reason: str | None = None) -> dict:
    targets = [target for target in config.targets if target.starting_gpu_memory is not None]
    if not targets:
        return {}
    readings = await asyncio.gather(*(_read(config, target, stop_event, unavailable_reason) for target in targets))
    # A slow second exporter can age out the first reading. Assess them together.
    now = time.time()
    max_age = config.gpu_metrics_max_age_seconds()
    results = {}
    for target, (source, reading) in zip(targets, readings, strict=True):
        selection = target.starting_gpu_memory
        devices = [_assess(device, selection, reading, now, max_age) for device in selection.devices]
        blocked = next((d for d in devices if d["status"] == "over_limit"), None)
        if blocked:
            summary = blocked["reason"]
        elif blocked := next((d for d in devices if d["status"] == "unverified"), None):
            summary = f"Could not verify GPU {blocked['device']} memory before the run. {blocked['reason']}"
        else:
            summary = f"All selected GPUs were within the {selection.max_mib} MiB starting memory limit."
        results[target.name] = {"status": "blocked" if blocked else "pass", "summary": summary,
                                "source": source, "max_mib": selection.max_mib, "devices": devices}
    return results


def starting_gpu_memory_block(readings: dict) -> str | None:
    """Prefer a measured violation when multiple targets block the suite."""
    blocked = [(name, result) for name, result in readings.items() if result["status"] != "pass"]
    if not blocked:
        return None
    name, result = next(((name, result) for name, result in blocked
                         if any(d["status"] == "over_limit" for d in result["devices"])), blocked[0])
    return f"Target {name}: {result['summary']}"
