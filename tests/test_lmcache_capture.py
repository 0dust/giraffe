"""Capture one token range across tensor-parallel shards without importing LMCache."""

from datetime import datetime
from io import StringIO
import json
from types import SimpleNamespace

import pytest

from scripts import capture_lmcache as capture
from scripts.capture_lmcache import Capture, LOOKUP, RETRIEVE, SUBMITTED


def event(kind, ts, session="x", **meta):
    return SimpleNamespace(event_type=SimpleNamespace(value=kind), timestamp=ts,
                           session_id=session, metadata=meta)


def end(worker, ts, tokens=1024, session="x", **meta):
    return event(RETRIEVE, ts, session, engine_id=worker, num_tokens=tokens, **meta)


def rows(events, workers=2):
    output = StringIO()
    collect = Capture(output, workers)
    for item in events:
        collect(item)
    return [json.loads(line) for line in output.getvalue().splitlines()]


@pytest.mark.parametrize("events", [
    [event(SUBMITTED, 1), end(1000, 2), event(SUBMITTED, 3), end(1001, 4)],
    [event(SUBMITTED, 1), event(SUBMITTED, 2), end(1001, 4), end(1000, 3)],
])
def test_worker_shards_count_once_including_interleaved_completions(events):
    assert rows(events) == [
        {"session": "x", "type": SUBMITTED, "ts": 1, "meta": {}},
        {"session": "x", "type": RETRIEVE, "ts": 4,
         "meta": {"num_tokens": 1024, "workers": 2}},
    ]


@pytest.mark.parametrize("bad", [
    end(1, 4), end(2, 4, 512), end(2, 4, 0), end(2, 4, True),
    end(2, 4, model_name="other"), end(2, 4, cache_salt="other"),
    end(None, 4), end(True, 4), end(2, 0), event(RETRIEVE, 4),
])
def test_disagreement_never_reports_a_transfer(bad):
    result = rows([event(SUBMITTED, 1), event(SUBMITTED, 2), end(1, 3), bad])
    assert all("num_tokens" not in row["meta"] for row in result)


def test_unfinished_sessions_stay_incomplete_and_do_not_mix():
    result = rows([event(SUBMITTED, 1), event(SUBMITTED, 2, "y"),
                   end(1, 3), end(2, 4, session="y"), event(SUBMITTED, 5), end(2, 6)])
    assert [(r["session"], r["type"]) for r in result] == [
        ("x", SUBMITTED), ("y", SUBMITTED), ("x", RETRIEVE)]


def test_extra_submissions_and_repeated_transfers_stay_ambiguous():
    pair = [event(SUBMITTED, 1), end(1, 2), event(SUBMITTED, 3), end(2, 4)]
    assert sum(r["type"] == SUBMITTED for r in rows(pair + pair)) == 2
    assert sum(r["type"] == SUBMITTED for r in rows([event(SUBMITTED, 1)] * 3)) == 2
    assert "num_tokens" not in rows([end(1, 1)])[0]["meta"]


def test_missing_worker_and_reversed_timestamps():
    assert [r["type"] for r in rows([event(SUBMITTED, 1), end(1, 2)])] == [SUBMITTED]
    result = rows([event(SUBMITTED, 1), event(SUBMITTED, 5), end(1, 2), end(2, 3)])
    assert "num_tokens" not in result[-1]["meta"]


def test_bounded_state_cannot_attribute_a_late_completion(monkeypatch):
    monkeypatch.setattr(capture, "MAX_PENDING", 1)
    result = rows([event(SUBMITTED, 1), event(SUBMITTED, 2, "y"), end(1, 3)], workers=1)
    assert "num_tokens" not in result[-1]["meta"]


def test_single_rank_keeps_lookup_counts_without_private_fields():
    result = rows([event(LOOKUP, 1, apc_covered_tokens=256, engine_hit_tokens=320,
                         prompt="private", model_name="private"),
                   event(SUBMITTED, 2), end(1, 3, 512, cache_salt="private")], workers=1)
    assert result[0]["meta"] == {"apc_covered_tokens": 256, "engine_hit_tokens": 320}
    assert result[-1]["meta"] == {"num_tokens": 512, "workers": 1}
    assert "private" not in json.dumps(result)


def test_require_worker_count():
    with pytest.raises(ValueError):
        Capture(StringIO(), 0)


def test_only_chunk_size_from_mp_lookup_reaches_disk(tmp_path):
    path = tmp_path / "events.jsonl"
    with path.open("x") as output:
        collect = Capture(output, 1, chunk_geometry=True)
        collect(event(capture.GEOMETRY, 1, chunk_size=832, token_ids=[123456789] * 32768,
                      chunk_hashes=[b"private"], model_name="private", request_id="private"))
    assert json.loads(path.read_text()) == {
        "session": "x", "ts": 1, "type": "mp.lookup", "meta": {"chunk_size": 832},
    }


@pytest.mark.parametrize("size", [None, True, -2, 0, "private", {"token_ids": [1234]}])
def test_missing_or_malformed_chunk_size_is_not_recorded(size):
    output = StringIO()
    collect = Capture(output, 1, chunk_geometry=True)
    collect(event(capture.GEOMETRY, 1, chunk_size=size, token_ids=[1234]))
    assert not output.getvalue()


def test_default_capture_keeps_the_old_format():
    assert rows([event(capture.GEOMETRY, 1, chunk_size=256),
                 event(LOOKUP, 2, found_count=5, prompt_tokens=1500)]) == [
        {"session": "x", "ts": 2, "type": LOOKUP, "meta": {"prompt_tokens": 1500}}]


@pytest.mark.parametrize("geometry", [False, True])
def test_mixed_transfer_round_trip(tmp_path, geometry):
    from giraffe.lmcache_evidence import attach_lmcache_events
    from tests.test_lmcache_evidence import run, shown

    value = run(1500, prompt=1500)
    ts = datetime.fromisoformat(value.started_at).timestamp() + 1
    path = tmp_path / "events.jsonl"
    with path.open("x") as output:
        collect = Capture(output, 1, chunk_geometry=geometry)
        sid = "chatcmpl-x"
        collect(event(capture.GEOMETRY, ts, sid, chunk_size=256))
        collect(event(LOOKUP, ts + .01, sid, prompt_tokens=1500, engine_hit_tokens=0,
                      apc_covered_tokens=0, hit_tokens=1500, l1_hit_tokens=220, l2_hit_tokens=1280,
                      found_count=5, request_hit_tokens=1500, unfull_chunk_boundary=1500))
        collect(event(SUBMITTED, ts + .02, sid))
        collect(end(1, ts + .03, 988, sid))
    attach_lmcache_events(value, path)
    evidence = value.observations["targets"]["t"]["lmcache_restore"]
    if geometry:
        assert evidence["requests"] == {"0": shown(512, 988, 0, 220, 768, True)}
    else:
        assert evidence["unavailable"] == {"0": "inconsistent_counts"}


@pytest.mark.parametrize("workers", [1, 2])
def test_giraffe_reads_what_the_capture_writes(tmp_path, workers):
    from giraffe.lmcache_evidence import attach_lmcache_events
    from tests.test_lmcache_evidence import run, shown

    ts = datetime.fromisoformat("2026-01-01T00:00:01+00:00").timestamp()
    session = "chatcmpl-x-1234abcd"
    path = tmp_path / "events.jsonl"
    with path.open("w") as output:
        collect = Capture(output, workers)
        collect(event(LOOKUP, ts, session, prompt_tokens=1000, engine_hit_tokens=320,
                      apc_covered_tokens=256, hit_tokens=512, l1_hit_tokens=512, l2_hit_tokens=0,
                      request_hit_tokens=768, unfull_chunk_boundary=0))
        for worker in range(workers):
            collect(event(SUBMITTED, ts + .001, session))
        for worker in range(workers):
            collect(end(worker, ts + .002, 512, session))
    value = run(768)
    attach_lmcache_events(value, path)
    evidence = value.observations["targets"]["t"]["lmcache_restore"]
    assert evidence["requests"] == {"0": shown(320, 512, 64, 512, 0)}
    assert evidence["skipped_lines"] == 0
