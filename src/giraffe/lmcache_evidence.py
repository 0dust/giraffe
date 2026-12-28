"""Optional, request-linked observations from a local LMCache MP event capture."""

from collections import Counter, defaultdict
from datetime import datetime
import json
import math
import os
import re

from .storage import NotRegularFileError, open_run_file

MAX_BYTES = 16 * 1024 * 1024
MAX_LINE = 16 * 1024
LOOKUP = "mp.lookup_prefetch.end"
RETRIEVE = "mp.retrieve.end"
SUBMITTED = "mp.retrieve.submitted"


def _read_error(error):
    # Reports can be shared. Do not include the local path or the exception text.
    if isinstance(error, (FileNotFoundError, NotADirectoryError)):
        return "The LMCache event file was not found."
    if isinstance(error, (NotRegularFileError, IsADirectoryError)):
        return "The LMCache event file must be a regular file without symlinks."
    if isinstance(error, PermissionError):
        return "Permission denied reading the LMCache event file."
    return "The LMCache event file could not be read."


def check_capture_path(path):
    """Check access before traffic. An active capture may still be empty."""
    try:
        os.close(open_run_file(path))
    except (OSError, NotRegularFileError) as error:
        raise ValueError(f"--lmcache-events: {_read_error(error)}") from None


class _CaptureTooLarge(ValueError):
    pass


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate event field")
    return result


def _events(path):
    with os.fdopen(open_run_file(path), "rb") as stream:
        remaining = MAX_BYTES
        while line := stream.readline(MAX_LINE + 1):
            remaining -= len(line)
            if remaining < 0 or len(line) > MAX_LINE:
                raise _CaptureTooLarge
            event = json.loads(line, object_pairs_hook=_unique_fields)
            if not isinstance(event, dict):
                raise ValueError("Invalid event")
            if event.get("type") in (LOOKUP, SUBMITTED, RETRIEVE):
                yield event


def _counts(record, lookup, retrieve):
    """Keep the engine, full-chunk lookup and actual transfer counts separate."""
    engine = lookup.get("engine_hit_tokens")
    l1, l2 = lookup.get("l1_hit_tokens"), lookup.get("l2_hit_tokens")
    full = lookup.get("hit_tokens")
    cached = record.cached_prompt_tokens
    prompt = lookup.get("prompt_tokens")
    if not all(type(v) is int and v >= 0 for v in (engine, l1, l2, full, cached, prompt)):
        return None
    if prompt != record.input_tokens or not engine <= cached <= prompt or full != l1 + l2:
        return None
    covered = lookup.get("apc_covered_tokens", engine)
    if type(covered) is not int or not 0 <= covered <= engine:
        return None
    # LMCache's request count is the longer prefix, not a sum of overlapping ranges.
    expected = max(engine, covered + full)
    request_hits = lookup.get("request_hit_tokens", expected)
    if type(request_hits) is not int or request_hits != expected:
        return None
    transferred = retrieve.get("num_tokens") if retrieve is not None else None
    if retrieve is None:
        # vLLM can pass a block-aligned hint to the connector, e.g. 832
        # for an API hit of 992. Neither the gap nor a lookup boundary
        # establishes a restore. Keep this out of the matched totals.
        if (not full and engine < cached and covered == engine
                and "apc_covered_tokens" in lookup and "request_hit_tokens" in lookup):
            return {"engine_hint_tokens": engine, "unattributed_tokens": cached - engine}
        if cached != engine or full:
            return None
    elif (type(transferred) is not int or transferred <= 0
          or covered + transferred != cached or full > transferred):
        return None
    elif transferred > full:
        # A tail is counted by the transfer but not by the full-chunk hit split.
        boundary = lookup.get("unfull_chunk_boundary")
        if type(boundary) is not int or boundary != cached:
            return None
    # A transfer starts at the chunk boundary and may include the engine's last partial chunk.
    return {"engine_tokens": covered if retrieve is not None else engine,
            "l1_full_tokens": l1, "l2_full_tokens": l2,
            "retrieved_tokens": transferred}


def attach_lmcache_events(report, path):
    """Join only unique response IDs in the run window. Never copy raw session data."""
    records = [r for r in report.requests if r.server_request_id]
    ids = Counter(r.server_request_id for r in records)
    matches = defaultdict(dict)
    ambiguous = set()
    reason = None
    try:
        start = datetime.fromisoformat(report.started_at).timestamp()
        end = datetime.fromisoformat(report.finished_at).timestamp()
        for event in _events(path):
            session = event.get("session")
            if not isinstance(session, str) or not session:
                continue
            # vLLM c410543d InputProcessor.assign_request_id optionally adds
            # "-<8 hex>". Reject collisions with an exact response ID.
            base = re.sub(r"-[0-9a-f]{8}\Z", "", session)
            candidates = {key for key in (session, base) if key in ids}
            if len(candidates) != 1:
                ambiguous.update(candidates)
                continue
            key = candidates.pop()
            ts = event.get("ts")
            meta = event.get("meta")
            if type(ts) not in (int, float) or not math.isfinite(ts):
                ambiguous.add(key)
                continue
            if not start <= ts <= end:
                continue
            if not isinstance(meta, dict):
                ambiguous.add(key)
                continue
            group = matches[key]
            kind = event["type"]
            if kind in group or group.setdefault("session", session) != session:
                ambiguous.add(key)
                continue
            group[kind] = meta
            group[kind + "_ts"] = ts
    except (OSError, NotRegularFileError) as error:
        reason = _read_error(error)
    except _CaptureTooLarge:
        reason = "The LMCache event file or a line in it exceeds the size limit."
    except (ValueError, OverflowError, RecursionError):
        reason = "The LMCache event file contains invalid JSON Lines data."

    targets = report.observations.get("targets", {})
    for target in targets.values():
        target["lmcache_restore"] = {
            "scope": "request", "source": "LMCache MP events", "reason": reason,
            "requests": {}, "partial_requests": {}, "unavailable": {},
        }
    if reason:
        return
    for record in records:
        key = record.server_request_id
        group = matches.get(key, {})
        if record.target not in targets or record.status != "completed" or not record.valid:
            continue
        result = targets[record.target]["lmcache_restore"]
        unavailable = result["unavailable"]
        if ids[key] != 1 or key in ambiguous:
            unavailable[record.id] = "ambiguous_session"
            continue
        if LOOKUP not in group:
            unavailable[record.id] = "missing_lookup"
            continue
        if record.input_tokens is None or record.cached_prompt_tokens is None:
            unavailable[record.id] = "missing_usage"
            continue
        if SUBMITTED in group and RETRIEVE not in group:
            unavailable[record.id] = "incomplete_retrieval"
            continue
        try:
            sent = datetime.fromisoformat(record.started_at).timestamp()
            done = datetime.fromisoformat(record.completed_at).timestamp() if record.completed_at else end
        except (ValueError, OSError, OverflowError):
            unavailable[record.id] = "invalid_window"
            continue
        lookup_ts = group[LOOKUP + "_ts"]
        submitted = group.get(SUBMITTED + "_ts", lookup_ts)
        if not sent <= lookup_ts <= submitted <= group.get(RETRIEVE + "_ts", submitted) <= done:
            unavailable[record.id] = "invalid_window"
            continue
        row = _counts(record, group[LOOKUP], group.get(RETRIEVE))
        if row is None:
            unavailable[record.id] = "inconsistent_counts"
        elif "unattributed_tokens" in row:
            result["partial_requests"][record.id] = row
        else:
            result["requests"][record.id] = row
