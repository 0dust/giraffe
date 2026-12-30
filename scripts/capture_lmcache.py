"""Launch an LMCache MP server and capture one restore per tensor-parallel group."""

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
import json
import os


GEOMETRY = "mp.lookup"
LOOKUP = "mp.lookup_prefetch.end"
SUBMITTED = "mp.retrieve.submitted"
RETRIEVE = "mp.retrieve.end"
MAX_PENDING = 4096
LOOKUP_FIELDS = (
    "prompt_tokens", "engine_hit_tokens", "apc_covered_tokens", "hit_tokens",
    "l1_hit_tokens", "l2_hit_tokens", "request_hit_tokens", "unfull_chunk_boundary",
)


@dataclass
class _Retrieval:
    submissions: list[float] = field(default_factory=list)
    completions: dict[int, float] = field(default_factory=dict)
    evidence: tuple | None = None

    def add_worker(self, event):
        # Only the completion carries an engine_id on the LMCache-driven path.
        meta = event.metadata
        engine, tokens = meta.get("engine_id"), meta.get("num_tokens")
        evidence = (tokens, meta.get("model_name"), meta.get("cache_salt"))
        if (type(engine) is not int or engine in self.completions
                or type(tokens) is not int or tokens <= 0
                or len(self.completions) >= len(self.submissions)
                or event.timestamp < self.submissions[0]
                or (self.evidence is not None and self.evidence != evidence)):
            return False
        self.evidence = evidence
        self.completions[engine] = event.timestamp
        return True


class Capture:
    """Called serially by the MP EventBus drain thread."""

    def __init__(self, output, workers, *, chunk_geometry=False):
        if workers < 1:
            raise ValueError("Expected at least one worker")
        self.output = output
        self.workers = workers
        self.chunk_geometry = chunk_geometry
        self.pending = OrderedDict()

    def __call__(self, event):
        session, kind, meta = event.session_id, event.event_type.value, event.metadata
        if not session:
            return
        if kind == GEOMETRY and self.chunk_geometry:
            # The same event can contain token IDs and hashes. Never copy them.
            size = meta.get("chunk_size")
            if type(size) is int and size > 0:
                self.write(event, {"chunk_size": size})
        elif kind == LOOKUP:
            counts = {k: meta[k] for k in LOOKUP_FIELDS if k in meta}
            if self.chunk_geometry and type(meta.get("found_count")) is int:
                counts["found_count"] = meta["found_count"]
            self.write(event, counts)
        elif kind == SUBMITTED:
            if session not in self.pending:
                # Publish immediately. A lost completion must still look incomplete.
                self.write(event, {})
                if len(self.pending) >= MAX_PENDING:
                    self.pending.popitem(last=False)
                self.pending[session] = _Retrieval()
            group = self.pending[session]
            group.submissions.append(event.timestamp)
            if len(group.submissions) > self.workers or event.timestamp < group.submissions[0]:
                del self.pending[session]
                self.write(event, {})  # duplicate submission marks the session ambiguous
        elif kind == RETRIEVE:
            group = self.pending.get(session)
            if group is None or not group.add_worker(event):
                self.pending.pop(session, None)
                self.write(event, {})  # no trustworthy token count
                return
            if len(group.completions) == self.workers:
                del self.pending[session]
                ends = sorted(group.completions.values())
                if any(end < start for start, end in zip(sorted(group.submissions), ends)):
                    self.write(event, {})
                    return
                # The ranks transfer different KV shards of the same tokens.
                self.write(event, {"num_tokens": meta["num_tokens"], "workers": self.workers}, ends[-1])

    def write(self, event, meta, timestamp=None):
        row = {"ts": event.timestamp if timestamp is None else timestamp,
               "session": event.session_id, "type": event.event_type.value, "meta": meta}
        self.output.write(json.dumps(row, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True, help="Ranks per retrieval")
    parser.add_argument("--chunk-geometry", action="store_true",
                        help="Read the effective chunk size from MP_LOOKUP for partial chunks")
    parser.add_argument("--output", required=True, help="New local JSON Lines file")
    parser.add_argument("command", choices=["server"])
    parser.add_argument("server_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    # Run this script in the server environment. Giraffe itself needs no LMCache import.
    from lmcache.cli.main import main as serve
    from lmcache.v1.mp_observability.event import EventType
    from lmcache.v1.mp_observability.event_bus import EventBus

    start = EventBus.start

    def start_capture(bus):
        EventBus.start = start
        if args.chunk_geometry:
            bus.subscribe(EventType.MP_LOOKUP, capture)
        for kind in (EventType.MP_LOOKUP_PREFETCH_END, EventType.MP_RETRIEVE_SUBMITTED,
                     EventType.MP_RETRIEVE_END):
            bus.subscribe(kind, capture)
        return start(bus)

    with open(args.output, "x", encoding="utf-8", buffering=1,
              opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
        capture = Capture(output, args.workers, chunk_geometry=args.chunk_geometry)
        EventBus.start = start_capture
        try:
            return serve([args.command, *args.server_args])
        finally:
            EventBus.start = start


if __name__ == "__main__":
    raise SystemExit(main())
