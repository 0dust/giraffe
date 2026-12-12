"""Observe one idle interval from the model controller's local snapshots."""

from datetime import datetime, timezone
import os
from pathlib import Path

from pydantic import BaseModel, NonNegativeInt, PositiveInt, ValidationError

from giraffe import clock
from giraffe.gateway_json import parse_gateway_json
from giraffe.run_files import open_regular

_MAX_BYTES = 16 * 1024
_MAX_GAP_MS = 2000
_MAX_CLOCK_DRIFT_MS = 100


class _Snapshot(BaseModel, extra="forbid", strict=True):
    model: str
    load_id: str
    observed_at_ms: PositiveInt
    idle_since_ms: PositiveInt
    idle_activity_count: PositiveInt
    activity_count: PositiveInt
    in_flight: NonNegativeInt
    resident: bool
    unloaded_at_ms: PositiveInt | None
    process_id: str | None = None
    process_gpu_bytes: NonNegativeInt | None = None


class _Inconclusive(Exception):
    """Only safe, operator-facing messages, never untrusted file contents."""


def _read(path: Path) -> _Snapshot:
    try:
        with os.fdopen(open_regular(path, os.O_RDONLY), "rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
    except OSError:
        raise _Inconclusive("Cannot read a regular local snapshot file.") from None
    if len(data) > _MAX_BYTES:
        raise _Inconclusive("Snapshot exceeds 16 KiB.")
    try:
        sample = _Snapshot.model_validate(parse_gateway_json(data.decode("utf-8")))
    except (UnicodeError, ValidationError):
        raise _Inconclusive("Invalid or incomplete model residency snapshot.") from None
    if not sample.load_id.strip() or sample.idle_since_ms > sample.observed_at_ms:
        raise _Inconclusive("Missing load identity or invalid idle start.")
    if sample.model_fields_set & {"process_id", "process_gpu_bytes"}:
        if not (sample.process_id or "").strip() or sample.process_gpu_bytes is None:
            raise _Inconclusive("Incomplete process GPU memory evidence.")
    unloaded = sample.unloaded_at_ms
    if sample.resident != (unloaded is None) or (
        unloaded is not None and not sample.idle_since_ms <= unloaded <= sample.observed_at_ms
    ):
        raise _Inconclusive("Unload timestamp conflicts with the reported model state.")
    return sample


def _check_transition(previous: _Snapshot, sample: _Snapshot) -> None:
    if sample.load_id != previous.load_id:
        raise _Inconclusive("Model load identity changed during observation.")
    if (sample.activity_count != previous.activity_count
            or sample.idle_since_ms != previous.idle_since_ms):
        raise _Inconclusive("Traffic or an idle timer reset interrupted the interval.")
    gap = sample.observed_at_ms - previous.observed_at_ms
    if gap < 0 or (gap == 0 and sample != previous):
        raise _Inconclusive("Snapshot timestamps went backwards or conflict.")
    if gap > _MAX_GAP_MS:
        raise _Inconclusive("Gap in residency telemetry exceeded two seconds.")
    if previous.resident:
        if sample.unloaded_at_ms is not None and sample.unloaded_at_ms <= previous.observed_at_ms:
            raise _Inconclusive("Unload time conflicts with a previous loaded observation.")
    elif sample.unloaded_at_ms != previous.unloaded_at_ms:
        raise _Inconclusive("The model reloaded or the reported unload time changed.")


def observe(path: Path, *, model: str, idle_timeout: int, observe_for: int,
            min_release_bytes: int | None = None) -> dict:
    """Observe until the source covers the entire window measured from last completion."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Provide a nonblank model name.")
    if (type(idle_timeout) is not int or type(observe_for) is not int
            or not 1 <= idle_timeout < observe_for <= 86400):
        raise ValueError("Require 1 <= --idle-timeout < --observe-for <= 86400 seconds.")
    if min_release_bytes is not None and (type(min_release_bytes) is not int or min_release_bytes < 1):
        raise ValueError("Minimum GPU memory release must be positive.")

    result = {
        "model": model, "source": "local model residency" + (
            " and process GPU memory" if min_release_bytes is not None else ""),
        "idle_timeout": idle_timeout, "observe_for": observe_for, "idle_since_ms": None,
        "elapsed_seconds": None, "unloaded_at_ms": None,
        "min_release_bytes": min_release_bytes, "released_bytes": None,
    }
    started = clock.monotonic_ns()
    wall_start = clock.time_ns() // 1_000_000
    previous = None
    try:
        while True:
            sample = _read(path)
            now = clock.time_ns() // 1_000_000
            elapsed = (clock.monotonic_ns() - started) // 1_000_000
            if abs(now - wall_start - elapsed) > _MAX_CLOCK_DRIFT_MS:
                raise _Inconclusive("Wall clock changed during observation.")
            if not 0 <= now - sample.observed_at_ms <= _MAX_GAP_MS:
                raise _Inconclusive("Stale or future-dated residency snapshot.")
            if sample.model != model:
                raise _Inconclusive("Snapshot identifies a different model.")
            # A timer reset can occur after the last completion but before our first read.
            if sample.activity_count != sample.idle_activity_count:
                raise _Inconclusive("Traffic or a timer reset occurred since the last completion.")
            if sample.in_flight:
                raise _Inconclusive("Traffic in flight prevents an uninterrupted idle interval.")

            if previous is None:
                first = sample
                expected = first.idle_since_ms + idle_timeout * 1000
                deadline = first.idle_since_ms + observe_for * 1000
                if not first.resident or now >= expected:
                    raise _Inconclusive("Need an initially loaded model before the idle timeout.")
                result["idle_since_ms"] = first.idle_since_ms
            else:
                _check_transition(previous, sample)

            # A fresh post-deadline sample can confirm the exact event time.
            # Its delivery allowance never extends the allowed unload window.
            remaining = deadline + _MAX_GAP_MS - max(now, wall_start + elapsed)
            covered = sample.observed_at_ms >= deadline
            if remaining < 0 or (remaining == 0 and not covered):
                raise _Inconclusive("No timely observation covering the end of the window.")
            result["elapsed_seconds"] = (sample.observed_at_ms - first.idle_since_ms) / 1000
            result["unloaded_at_ms"] = sample.unloaded_at_ms
            # Valid residency evidence survives a gap in process memory attribution.
            if min_release_bytes is not None:
                if sample.process_gpu_bytes is None:
                    raise _Inconclusive("Missing process GPU memory evidence.")
                if sample.process_id != first.process_id:
                    raise _Inconclusive("Serving process identity changed.")
            if covered:
                break
            previous = sample
            clock.thread_sleep(min(0.2, remaining / 1000))
    except _Inconclusive as error:
        return dict(result, outcome="inconclusive", reason=str(error))

    if min_release_bytes is not None:
        result["released_bytes"] = first.process_gpu_bytes - sample.process_gpu_bytes
    if sample.resident:
        return dict(result, outcome="fail", reason="Model stayed loaded through the cutoff.")
    if sample.unloaded_at_ms < expected:
        return dict(result, outcome="inconclusive", reason="Model unloaded before the idle timeout.")
    if sample.unloaded_at_ms > deadline:
        return dict(result, outcome="fail", reason="Model unloaded after the cutoff.")
    if min_release_bytes is None:
        return dict(result, outcome="pass",
                    reason="Model unloaded in time. GPU release was not measured.")
    if result["released_bytes"] < min_release_bytes:
        return dict(result, outcome="fail",
                    reason="Model unloaded in time but GPU release fell below the minimum.")
    return dict(result, outcome="pass",
                reason="Model unloaded in time and met the process GPU release minimum.")


def format_result(result: dict) -> str:
    def timestamp(ms):
        if ms is None:
            return "unknown"
        return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat(timespec="milliseconds")

    elapsed = result["elapsed_seconds"]
    lines = [
        f"{result['outcome'].upper()} {result['model']} - {result['reason']}",
        f"Source: {result['source']}",
        f"Idle start: {timestamp(result['idle_since_ms'])}",
        f"Timeout: {result['idle_timeout']}s   Window: {result['observe_for']}s",
        f"Elapsed: {str(elapsed) + 's' if elapsed is not None else 'unknown'}",
        f"Unloaded at: {timestamp(result['unloaded_at_ms'])}",
    ]
    if result["min_release_bytes"] is not None:
        released = result["released_bytes"]
        lines.append(f"Process GPU release (bytes): {released if released is not None else 'unknown'}"
                     f"   Minimum: {result['min_release_bytes']}")
    return "\n".join(lines)
