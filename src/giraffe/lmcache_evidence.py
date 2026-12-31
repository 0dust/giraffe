"""Optional, request-linked observations from a local LMCache MP event capture."""

from collections import Counter, defaultdict
from datetime import datetime
import json
import math
import os
import re

from .storage import NotRegularFileError, open_run_file

MAX_LINE = 16 * 1024
GEOMETRY = "mp.lookup"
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


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate event field")
    return result


def _lines(stream):
    """Yield (line, finished) up to the size at open. The server may still be appending.

    A line over MAX_LINE is read to its end and yielded once as None.
    """
    remaining = os.fstat(stream.fileno()).st_size

    def read():
        nonlocal remaining
        part = stream.readline(min(MAX_LINE + 1, remaining))
        remaining -= len(part)
        return part

    while line := read():
        end, too_long = line, len(line) > MAX_LINE
        while not end.endswith(b"\n") and (part := read()):
            end = part
        yield None if too_long else line, end.endswith(b"\n")


def _parse(line):
    """Return the JSON object on this line, or None."""
    if line is None:
        return None
    try:
        event = json.loads(line, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return None
    return event if isinstance(event, dict) else None


def _events(path):
    """Yield each LMCache event, and None for each line that cannot be read.

    The file is a log that outlives many runs, so one bad line must not hide the rest.
    """
    recognised = unreadable = False
    with os.fdopen(open_run_file(path), "rb") as stream:
        for line, finished in _lines(stream):
            if line is not None and not line.strip():
                continue
            event = _parse(line)
            if event is None:
                unreadable = True
                if finished:  # otherwise the server is still writing it
                    yield None
            elif event.get("type") == GEOMETRY:
                # Legacy logs can contain mp.lookup without any chunk metadata.
                meta = event.get("meta")
                if isinstance(meta, dict) and meta.get("chunk_size") is not None:
                    recognised = True
                    yield event
            elif event.get("type") in (LOOKUP, SUBMITTED, RETRIEVE):
                recognised = True
                yield event
    if unreadable and not recognised:
        raise ValueError("Not an LMCache capture")


def _counts(record, lookup, retrieve, chunk_size=None):
    """Split the cached tokens between the engine and LMCache, if every count agrees."""
    engine = lookup.get("engine_hit_tokens")
    l1, l2 = lookup.get("l1_hit_tokens"), lookup.get("l2_hit_tokens")
    hit = lookup.get("hit_tokens")
    cached = record.cached_prompt_tokens
    prompt = lookup.get("prompt_tokens")
    if not all(type(v) is int and v >= 0 for v in (engine, l1, l2, hit, cached, prompt)):
        return None
    if prompt != record.input_tokens or not engine <= cached <= prompt or hit != l1 + l2:
        return None
    # LMCache works in whole chunks, so its range starts at or before the engine's end.
    covered = lookup.get("apc_covered_tokens", engine)
    if type(covered) is not int or not 0 <= covered <= engine:
        return None
    # LMCache's request count is the longer prefix, not a sum of overlapping ranges.
    expected = max(engine, covered + hit)
    request_hits = lookup.get("request_hit_tokens", expected)
    if type(request_hits) is not int or request_hits != expected:
        return None
    if retrieve is None:
        # A lookup hit may go unused, because the engine already holds as much.
        if cached == engine:
            return {"engine_tokens": engine, "retrieved_tokens": None, "overlap_tokens": 0,
                    "l1_tokens": 0, "l2_tokens": 0}
        # vLLM can pass a block-aligned hint to the connector, e.g. 832 for an API
        # hit of 992. Nothing here says where the other tokens came from.
        if "apc_covered_tokens" in lookup and "request_hit_tokens" in lookup:
            return {"engine_hint_tokens": engine, "unattributed_tokens": cached - engine}
        return None
    retrieved = retrieve.get("num_tokens")
    if type(retrieved) is not int or retrieved <= 0:
        return None
    # A retrieval ends where the lookup's hit ends. LMCache f581e6f5 leaves a partial
    # last chunk out of the hit counts, so there it can end at the boundary instead.
    hit_end = covered + hit
    boundary = lookup.get("unfull_chunk_boundary")
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0 or chunk_size % 2):
        return None
    if chunk_size is not None and boundary == hit_end and boundary:
        # found_count includes the APC-covered prefix, but excludes the partial
        # final chunk. New LMCache versions add that tail to L1 after the L2 run.
        count = lookup.get("found_count")
        if (type(count) is not int or type(boundary) is not int or boundary > prompt
                or count != boundary // chunk_size or covered % chunk_size or l2 % chunk_size):
            return None
        tail = boundary % chunk_size
        if not 0 < tail <= l1:
            return None
        # Use the same full-chunk ranges as older captures. A windowed model
        # can leave the entire tail behind when it needs to recompute the end.
        if cached == boundary - tail and boundary != prompt:
            return None
        l1 -= tail
        hit_end -= tail
    ends = [hit_end]
    if type(boundary) is int and boundary > hit_end:
        ends.append(boundary)
    for end in ends:
        start = end - retrieved
        # vLLM must compute at least one token. When the whole prompt is cached it can
        # recompute the last one and report one token fewer.
        reached = cached == end or end == prompt == cached + 1
        # A later start is a whole number of chunks away, and chunk sizes are even. An odd
        # distance means LMCache held back the last prompt token.
        if reached and start >= covered and (start - covered) % (chunk_size or 2) == 0:
            break
    else:
        return None
    # Newer versions count the partial last chunk in L1, which hides where L2 begins.
    if start > covered and l1 and l2 and boundary == hit_end:
        return None
    # The hit is L1 chunks, then L2 chunks. A partial last chunk always comes from L1.
    from_l2 = max(0, hit_end - max(start, covered + l1))
    engine = max(engine, start)
    row = {"engine_tokens": engine, "retrieved_tokens": retrieved,
           "overlap_tokens": engine - start,
           "l1_tokens": retrieved - from_l2, "l2_tokens": from_l2}
    if start > covered:
        # vLLM cached more while the request waited. The start is rounded down to a
        # chunk, so the engine and overlap counts are only minimums.
        row["engine_grew"] = True
    return row


def attach_lmcache_events(report, path):
    """Join only unique response IDs in the run window. Never copy raw session data."""
    records = [r for r in report.requests if r.server_request_id]
    ids = Counter(r.server_request_id for r in records)
    matches = defaultdict(dict)
    ambiguous = set()
    reason = None
    skipped = 0
    try:
        start = datetime.fromisoformat(report.started_at).timestamp()
        end = datetime.fromisoformat(report.finished_at).timestamp()
        for event in _events(path):
            if event is None:
                skipped += 1
                continue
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
            # isfinite overflows on a huge integer. The window check below rejects those.
            if type(ts) is not int and (type(ts) is not float or not math.isfinite(ts)):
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
            group[kind] = meta.get("chunk_size") if kind == GEOMETRY else meta
            group[kind + "_ts"] = ts
    except (OSError, NotRegularFileError) as error:
        reason = _read_error(error)
    except (ValueError, OverflowError):
        reason = "The LMCache event file contains invalid JSON Lines data."

    targets = report.observations.get("targets", {})
    for target in targets.values():
        target["lmcache_restore"] = {
            "scope": "request", "source": "LMCache MP events", "reason": reason,
            "skipped_lines": skipped,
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
        shape_ts = group.get(GEOMETRY + "_ts", lookup_ts)
        finished = group.get(RETRIEVE + "_ts", submitted)
        if not sent <= shape_ts <= lookup_ts <= submitted <= finished <= done:
            unavailable[record.id] = "invalid_window"
            continue
        row = _counts(record, group[LOOKUP], group.get(RETRIEVE), group.get(GEOMETRY))
        if row is None:
            unavailable[record.id] = "inconsistent_counts"
        elif "unattributed_tokens" in row:
            result["partial_requests"][record.id] = row
        else:
            result["requests"][record.id] = row
