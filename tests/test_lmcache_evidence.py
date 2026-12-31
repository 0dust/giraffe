"""Request-scoped LMCache evidence is optional and independent of the verdict."""
from datetime import datetime
import json

import pytest

from giraffe.lmcache_evidence import GEOMETRY, LOOKUP, MAX_LINE, RETRIEVE, attach_lmcache_events
from giraffe.performance import build_performance
from tests.test_performance import record, report


def run(cached=960, ids=("chatcmpl-x",), prompt=1000):
    requests = [record(str(i), server_request_id=key, input_tokens=prompt, cached_prompt_tokens=cached)
                for i, key in enumerate(ids)]
    return report(requests, observations={"targets": {"t": {}}},
                  config={"targets": [{"name": "t", "url": "http://inference/v1", "model": "test"}]})


def events(*, session="chatcmpl-x-1234abcd", l1=768, l2=0, engine=0, transferred=960):
    start = datetime.fromisoformat("2026-01-01T00:00:01+00:00").timestamp()
    rows = [dict(type=LOOKUP, session=session, ts=start, meta=dict(
        prompt_tokens=1000, engine_hit_tokens=engine, hit_tokens=l1+l2,
        l1_hit_tokens=l1, l2_hit_tokens=l2, unfull_chunk_boundary=960 if l1 else 0,
        unrelated_private_field="secret-payload"))]
    if transferred is not None:
        rows.append(dict(type=RETRIEVE, session=session, ts=start+.01,
                         meta={"num_tokens": transferred}))
    return rows


def shown(engine, retrieved, overlap, l1, l2, grew=False):
    row = dict(engine_tokens=engine, retrieved_tokens=retrieved, overlap_tokens=overlap,
               l1_tokens=l1, l2_tokens=l2)
    return dict(row, engine_grew=True) if grew else row


def request(prompt, cached, *, engine, covered, l1=0, l2=0, retrieved=None, boundary=0):
    """One request and its events, with every count LMCache reports."""
    rows = events(l1=l1, l2=l2, engine=engine, transferred=retrieved)
    rows[0]["meta"].update(prompt_tokens=prompt, apc_covered_tokens=covered,
                           request_hit_tokens=max(engine, covered + l1 + l2),
                           unfull_chunk_boundary=boundary)
    return run(cached, prompt=prompt), rows


def attach(value, tmp_path, rows):
    path = tmp_path / "private.jsonl"
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    attach_lmcache_events(value, path)
    assert value.overall == "inconclusive" and not value.checks
    assert "secret-payload" not in value.model_dump_json()
    return value.observations["targets"]["t"]["lmcache_restore"]["requests"]


@pytest.mark.parametrize("cached, args, expected", [
    (0, dict(l1=0, transferred=None), (0, None, 0, 0, 0)),
    (768, dict(l1=0, l2=768, transferred=768), (0, 768, 0, 0, 768)),
    (960, {}, (0, 960, 0, 960, 0)),
    (960, dict(l1=0, engine=960, transferred=None), (960, None, 0, 0, 0)),
    (768, dict(l1=256, l2=512, transferred=768, session="chatcmpl-x"), (0, 768, 0, 256, 512)),
])
def test_retrieval_and_lookup_are_not_added_twice(tmp_path, cached, args, expected):
    value = run(cached)
    data = attach(value, tmp_path, events(**args))
    assert data["0"] == shown(*expected)
    assert build_performance(value)["targets"][0]["request_series"][0]["lmcache_restore"] == data["0"]


def with_geometry(rows, count, size=256):
    lookup = rows[0]
    lookup["meta"]["found_count"] = count
    return [dict(type=GEOMETRY, session=lookup["session"], ts=lookup["ts"] - .01,
                 meta={"chunk_size": size}), *rows]


@pytest.mark.parametrize("covered, l1, l2, transfer, expected", [
    # A100, 256-token chunks. The transfer skipped the first two L2 chunks.
    (0, 220, 1280, 988, (512, 988, 0, 220, 768, True)),
    (0, 732, 768, 988, (512, 988, 0, 220, 768, True)),
    (256, 476, 768, 988, (512, 988, 0, 220, 768, True)),
    (0, 220, 1280, 220, (1280, 220, 0, 220, 0, True)),
])
def test_mixed_tail_after_prefix_growth(tmp_path, covered, l1, l2, transfer, expected):
    value, rows = request(1500, 1500, engine=covered, covered=covered, l1=l1, l2=l2,
                          retrieved=transfer, boundary=1500)
    assert attach(value, tmp_path, with_geometry(rows, 5))["0"] == shown(*expected)


@pytest.mark.parametrize("case", ["mixed", "window", "ordinary"])
def test_missing_size_ignores_unrelated_lookup_metadata(tmp_path, case):
    if case == "mixed":
        value, rows = request(1500, 1500, engine=0, covered=0, l1=220, l2=1280,
                              retrieved=988, boundary=1500)
    elif case == "window":
        value, rows = request(1025, 1024, engine=0, covered=0, l1=1025, retrieved=1024,
                              boundary=1025)
    else:
        value, rows = run(), events()
    attach(value, tmp_path, rows)
    baseline = value.observations["targets"]["t"]["lmcache_restore"]
    # Older logs can carry unrelated mp.lookup rows with no usable size.
    detail = dict(type=GEOMETRY, session=rows[0]["session"], ts=rows[0]["ts"] + .001,
                  meta={"token_ids": [7], "chunk_hashes": ["secret-payload"]})
    attach(value, tmp_path, [detail, *rows])
    assert value.observations["targets"]["t"]["lmcache_restore"] == baseline


@pytest.mark.parametrize("count", [None, 0, -1, True, 5.0, 4, 6, 1500])
def test_mixed_tail_needs_a_consistent_chunk_count(tmp_path, count):
    value, rows = request(1500, 1500, engine=0, covered=0, l1=220, l2=1280,
                          retrieved=988, boundary=1500)
    assert not attach(value, tmp_path, with_geometry(rows, count))


@pytest.mark.parametrize("size", [0, -1, True, 255, 128, "256", [], {}])
def test_invalid_chunk_geometry(tmp_path, size):
    value, rows = request(1500, 1500, engine=0, covered=0, l1=220, l2=1280,
                          retrieved=988, boundary=1500)
    assert not attach(value, tmp_path, with_geometry(rows, 5, size))


@pytest.mark.parametrize("prompt", [1025, 1089])
def test_windowed_full_hit_leaves_a_tail(tmp_path, prompt):
    value, rows = request(prompt, 1024, engine=0, covered=0, l1=prompt, retrieved=1024,
                          boundary=prompt)
    assert not attach(value, tmp_path, rows)
    assert attach(value, tmp_path, with_geometry(rows, 4))["0"] == shown(0, 1024, 0, 1024, 0)


@pytest.mark.parametrize("prompt,cached,l1,l2,retrieved", [
    (1500, 1500, 732, 768, 986),  # starts inside a chunk
    (1500, 1500, 731, 769, 988),  # L2 cannot supply part of a chunk
    (1500, 1500, 732, 768, 218),  # shorter than the tail
    (1600, 1280, 732, 768, 1280),  # no full-prompt hit
    (1280, 1280, 732, 768, 1280),  # lookup past the prompt
])
def test_geometry_cannot_rescue_conflicting_counts(tmp_path, prompt, cached, l1, l2, retrieved):
    value, rows = request(prompt, cached, engine=0, covered=0, l1=l1, l2=l2,
                          retrieved=retrieved, boundary=1500)
    assert not attach(value, tmp_path, with_geometry(rows, 5))


@pytest.mark.parametrize("invalid", ["duplicate", "late", "another_session"])
def test_geometry_must_belong_to_this_lookup(tmp_path, invalid):
    value, rows = request(1500, 1500, engine=0, covered=0, l1=220, l2=1280,
                          retrieved=988, boundary=1500)
    rows = with_geometry(rows, 5)
    if invalid == "duplicate":
        rows.append(rows[0])
    elif invalid == "late":
        rows[0]["ts"] = rows[1]["ts"] + .005
    else:
        rows[0]["session"] = "other"
    assert not attach(value, tmp_path, rows)


@pytest.mark.parametrize("prompt, cached, counts, expected", [
    # Counts from a live two-worker capture, where the engine held part of a chunk.
    pytest.param(1000, 768, dict(engine=320, covered=256, l1=512, retrieved=512),
                 (320, 512, 64, 512, 0), id="engine-holds-part-of-a-chunk"),
    pytest.param(1024, 1024, dict(engine=960, covered=768, l1=256, retrieved=256),
                 (960, 256, 192, 256, 0), id="whole-prompt"),
    pytest.param(1024, 1023, dict(engine=960, covered=768, l1=256, retrieved=256),
                 (960, 256, 192, 256, 0), id="last-token-recomputed"),
    pytest.param(1000, 960, dict(engine=0, covered=0, l1=768, retrieved=960, boundary=960),
                 (0, 960, 0, 960, 0), id="tail-outside-hit-counts"),
    pytest.param(1000, 960, dict(engine=0, covered=0, l1=960, retrieved=960, boundary=960),
                 (0, 960, 0, 960, 0), id="tail-inside-hit-counts"),
    pytest.param(1000, 960, dict(engine=0, covered=0, l2=768, retrieved=960, boundary=960),
                 (0, 960, 0, 192, 768), id="l2-chunks-with-l1-tail"),
    pytest.param(1000, 960, dict(engine=320, covered=256, l2=512, retrieved=704, boundary=960),
                 (320, 704, 64, 192, 512), id="l1-tail-after-engine-hit"),
    pytest.param(1000, 960, dict(engine=960, covered=768, l1=192, boundary=960),
                 (960, None, 0, 0, 0), id="unused-lookup-hit"),
    pytest.param(1000, 320, dict(engine=320, covered=256),
                 (320, None, 0, 0, 0), id="no-lookup-hit"),
    pytest.param(1000, 960, dict(engine=0, covered=0, l1=448, l2=512, retrieved=960, boundary=960),
                 (0, 960, 0, 448, 512), id="l2-chunks-with-tail-inside-l1-count"),
    pytest.param(1025, 1024, dict(engine=0, covered=0, l1=1024, retrieved=1025, boundary=1025),
                 (0, 1025, 0, 1025, 0), id="one-token-tail-recomputed"),
    # vLLM cached more after the lookup. The first case is from a live burst.
    pytest.param(1300, 1280, dict(engine=0, covered=0, l1=1280, retrieved=512),
                 (768, 512, 0, 512, 0, True), id="growth-l1"),
    pytest.param(1300, 1280, dict(engine=0, covered=0, l2=1280, retrieved=512),
                 (768, 512, 0, 0, 512, True), id="growth-l2"),
    pytest.param(1300, 1280, dict(engine=0, covered=0, l1=768, l2=512, retrieved=768),
                 (512, 768, 0, 256, 512, True), id="growth-starts-inside-l1"),
    pytest.param(1300, 1280, dict(engine=0, covered=0, l1=768, l2=512, retrieved=256),
                 (1024, 256, 0, 0, 256, True), id="growth-starts-inside-l2"),
    pytest.param(1300, 1280, dict(engine=320, covered=256, l1=1024, retrieved=768),
                 (512, 768, 0, 768, 0, True), id="growth-past-an-engine-hit"),
    pytest.param(1000, 960, dict(engine=0, covered=0, l1=256, l2=512, retrieved=448, boundary=960),
                 (512, 448, 0, 192, 256, True), id="growth-with-tail-outside-hit-counts"),
    pytest.param(1000, 960, dict(engine=0, covered=0, l1=768, retrieved=192, boundary=960),
                 (768, 192, 0, 192, 0, True), id="growth-leaves-only-the-tail"),
    pytest.param(1000, 960, dict(engine=0, covered=0, l1=960, retrieved=448, boundary=960),
                 (512, 448, 0, 448, 0, True), id="growth-with-tail-inside-hit-counts"),
    pytest.param(1280, 1279, dict(engine=0, covered=0, l1=1280, retrieved=512),
                 (768, 512, 0, 512, 0, True), id="growth-last-token-recomputed"),
    pytest.param(1025, 1024, dict(engine=0, covered=0, l1=1024, retrieved=769, boundary=1025),
                 (256, 769, 0, 769, 0, True), id="growth-one-token-tail-recomputed"),
])
def test_matched_counts_add_up_to_the_api_count(tmp_path, prompt, cached, counts, expected):
    value, rows = request(prompt, cached, **counts)
    data = attach(value, tmp_path, rows)["0"]
    assert data == shown(*expected)
    total = data["engine_tokens"] + (data["retrieved_tokens"] or 0) - data["overlap_tokens"]
    assert total == cached or total == prompt == cached + 1
    if data["retrieved_tokens"]:
        assert data["l1_tokens"] + data["l2_tokens"] == data["retrieved_tokens"]


@pytest.mark.parametrize("prompt, cached, counts", [
    pytest.param(1000, 999, dict(engine=0, covered=0, l1=768, retrieved=768), id="prompt-not-covered"),
    pytest.param(1000, 767, dict(engine=0, covered=0, l1=768, retrieved=768), id="one-short-of-a-chunk"),
    pytest.param(769, 768, dict(engine=0, covered=0, l1=512, retrieved=512), id="retrieval-ends-earlier"),
    pytest.param(1024, 1022, dict(engine=0, covered=0, l1=1024, retrieved=1024), id="two-tokens-short"),
    pytest.param(1000, 832, dict(engine=320, covered=256, l1=512, retrieved=512), id="overlap-counted-twice"),
    pytest.param(1000, 960, dict(engine=0, covered=0, l1=768, retrieved=960, boundary=959), id="wrong-boundary"),
    pytest.param(1000, 768, dict(engine=0, covered=0, l1=960, retrieved=768), id="ends-short-of-the-hit"),
    pytest.param(1000, 512, dict(engine=0, covered=0, l1=768, retrieved=512, boundary=512), id="boundary-inside-the-hit"),
    pytest.param(1000, 768, dict(engine=320, covered=256, l1=512, retrieved=768), id="starts-before-lmcache-range"),
    pytest.param(1000, 960, dict(engine=0, covered=0, l1=448, l2=512, retrieved=448, boundary=960),
                 id="growth-with-unknown-l1-prefix"),
    pytest.param(1025, 1024, dict(engine=0, covered=0, l1=1025, retrieved=1024, boundary=1025),
                 id="last-token-held-back"),
    pytest.param(1025, 1024, dict(engine=0, covered=0, l1=1025, retrieved=768, boundary=1025),
                 id="last-token-held-back-after-growth"),
])
def test_counts_that_do_not_add_up_are_rejected(tmp_path, prompt, cached, counts):
    value, rows = request(prompt, cached, **counts)
    assert not attach(value, tmp_path, rows)
    evidence = value.observations["targets"]["t"]["lmcache_restore"]
    assert evidence["unavailable"] == {"0": "inconsistent_counts"}


@pytest.mark.parametrize("problem", [
    "duplicate", "truncated", "wrong_id", "different_session", "stale", "reversed", "missing_tier",
    "inconsistent", "non_integer", "unknown_tail", "wrong_prompt", "duplicate_response", "collision",
    "conflicting_lookup", "outside_request",
])
def test_ambiguous_events_do_not_assign_a_source(tmp_path, problem):
    value = run()
    rows = events()
    if problem == "duplicate":
        rows.append(rows[0])
    if problem == "truncated":
        rows.pop()
    if problem == "wrong_id":
        rows = events(session="chatcmpl-x-unrelated")
    if problem == "different_session":
        rows[1]["session"] = "chatcmpl-x-abcdef12"
    if problem == "stale":
        rows[0]["ts"] -= 60
    if problem == "reversed":
        rows[1]["ts"] -= .5
    if problem == "missing_tier":
        del rows[0]["meta"]["l2_hit_tokens"]
    if problem == "inconsistent":
        rows[1]["meta"]["num_tokens"] = 1024
    if problem == "conflicting_lookup":
        rows[0]["meta"]["request_hit_tokens"] = 1000
    if problem == "outside_request":
        value.requests[0].completed_at = "2026-01-01T00:00:01.005Z"
    if problem == "non_integer":
        rows[0]["meta"]["engine_hit_tokens"] = False
    if problem == "unknown_tail":
        del rows[0]["meta"]["unfull_chunk_boundary"]
    if problem == "wrong_prompt":
        rows[0]["meta"]["prompt_tokens"] = 1001
    if problem == "duplicate_response":
        value = run(ids=("chatcmpl-x", "chatcmpl-x"))
    if problem == "collision":
        value = run(ids=("chatcmpl-x", rows[0]["session"]))
    assert not attach(value, tmp_path, rows)


@pytest.mark.parametrize("bad, skipped", [
    (None, 0), (b"{", 0), (b"not json\n", 1), (b'{"a":1,"a":2}\n[]\n', 2),
    (b"x" * 40000 + b"\n", 1), (b"x" * 40000, 0),
])
def test_optional_capture_may_be_unavailable_without_losing_the_report(tmp_path, bad, skipped):
    value = run()
    path = tmp_path / "events.jsonl"
    if bad:
        path.write_bytes(bad)
    attach_lmcache_events(value, path)
    evidence = value.observations["targets"]["t"]["lmcache_restore"]
    assert evidence["reason"] == ("The LMCache event file contains invalid JSON Lines data." if bad
                                  else "The LMCache event file was not found.")
    assert not evidence["requests"] and evidence["skipped_lines"] == skipped
    assert "missing_lookup" not in evidence["unavailable"].values()
    assert str(tmp_path) not in value.model_dump_json()
    assert value.overall == "inconclusive"


HALF_LINE = b'{"ts": 1767225601.0, "session": "chat'


@pytest.mark.parametrize("before, after, skipped", [
    pytest.param(b"\n  \n", b"\r\n", 0, id="blank"),
    pytest.param(b"", HALF_LINE, 0, id="half-written-last-line"),
    pytest.param(b"", b"x" * (MAX_LINE * 3), 0, id="half-written-long-last-line"),
    pytest.param(HALF_LINE + b"\n", b"", 1, id="half-line-in-the-middle"),
    pytest.param(b'{"a":1,"a":2}\n[1]\n\xff\n', b"", 3, id="duplicate-field-array-and-bytes"),
    pytest.param(b"[" * 16000 + b"\n", b"", 1, id="deeply-nested"),
    pytest.param(b"x" * (MAX_LINE * 3) + b"\n", b"", 1, id="oversized"),
    pytest.param(b"x" * MAX_LINE + b"\n", b"y" * (MAX_LINE * 2 + 2) + b"\n", 2, id="two-oversized"),
])
def test_an_unreadable_line_keeps_the_other_evidence(tmp_path, before, after, skipped):
    value = run()
    path = tmp_path / "events.jsonl"
    path.write_bytes(before + "".join(json.dumps(row) + "\n" for row in events()).encode() + after)
    attach_lmcache_events(value, path)
    evidence = value.observations["targets"]["t"]["lmcache_restore"]
    assert evidence["requests"] == {"0": shown(0, 960, 0, 960, 0)}
    assert evidence["reason"] is None and evidence["skipped_lines"] == skipped
    row = build_performance(value)["targets"][0]["request_series"][0]
    assert row.get("lmcache_skipped_lines", 0) == skipped


def test_a_complete_last_line_needs_no_newline(tmp_path):
    value = run()
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in events()))
    attach_lmcache_events(value, path)
    assert value.observations["targets"]["t"]["lmcache_restore"]["requests"]


def test_a_lost_line_affects_only_its_own_request(tmp_path):
    value = run(ids=("kept", "lost"))
    lines = [json.dumps(row) for row in events(session="kept") + events(session="lost")]
    lines[2] = lines[2][:-5]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(lines) + "\n")
    attach_lmcache_events(value, path)
    evidence = value.observations["targets"]["t"]["lmcache_restore"]
    assert list(evidence["requests"]) == ["0"] and evidence["skipped_lines"] == 1
    assert evidence["unavailable"] == {"1": "missing_lookup"}


def test_a_huge_timestamp_does_not_discard_the_file(tmp_path):
    rows = [dict(events()[0], ts=10**400)] + events()
    assert attach(run(), tmp_path, rows)["0"] == shown(0, 960, 0, 960, 0)


def test_a_long_history_does_not_hide_this_run(tmp_path):
    old = json.dumps(dict(events(session="old")[0], padding="x" * 8000)) + "\n"
    path = tmp_path / "events.jsonl"
    path.write_text(old * (17 * 1024 * 1024 // len(old) + 1)
                    + "".join(json.dumps(row) + "\n" for row in events()))
    assert path.stat().st_size > 16 * 1024 * 1024
    value = run()
    attach_lmcache_events(value, path)
    evidence = value.observations["targets"]["t"]["lmcache_restore"]
    assert evidence["requests"] == {"0": shown(0, 960, 0, 960, 0)} and not evidence["skipped_lines"]


def test_lines_appended_while_reading_are_left_for_later(tmp_path):
    from giraffe.lmcache_evidence import _events

    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps(events()[0]) + "\n")
    reader = _events(path)
    assert next(reader)["type"] == LOOKUP
    with path.open("a") as stream:
        stream.write(json.dumps(events()[1]) + "\n")
    assert list(reader) == []


@pytest.mark.parametrize("kind", ["absent", "directory"])
def test_bad_capture_path_stops_before_run(tmp_path, capsys, monkeypatch, kind):
    from giraffe import cli

    path = tmp_path / "private"
    if kind == "directory":
        path.mkdir()
    monkeypatch.setattr(cli, "_run", lambda *a, **kw: pytest.fail("unexpected traffic"))
    out = tmp_path / "out"
    assert cli.main(["run", "--url", "http://localhost:11434/v1", "--model", "test",
                     "--skip-preflight", "--output", str(out), "--lmcache-events", str(path)]) == 4
    message = capsys.readouterr().err
    assert "--lmcache-events" in message and "private" not in message
    assert not out.exists()


@pytest.mark.realtime(reason="Inspect a saved report after the capture disappeared")
def test_capture_removed_during_run_is_not_a_lookup_miss(tmp_path):
    from giraffe.lmcache_evidence import check_capture_path
    from giraffe.report_html import write_report_html
    from giraffe.reporting import write_report
    from tests.test_report_export import mount

    path = tmp_path / "private.jsonl"
    path.touch()
    check_capture_path(path)
    path.unlink()
    value = run()
    attach_lmcache_events(value, path)
    saved = write_report(value, tmp_path / "out")
    assert "private.jsonl" not in saved.read_text()
    write_report_html(saved.parent)
    mount(saved.with_suffix(".html"), r"""
assert.match($('.lmcache-evidence').textContent,/file was not found/);
await fire('keydown',$('[data-performance-chart="cached"]'),{key:'Home'});
const label=$('#performance-inspection-cached').textContent;
assert.match(label,/file was not found/);
assert.doesNotMatch(label,/No matching lookup/);
""")


@pytest.mark.realtime(reason="Renders and mounts a saved HTML report in the Node UI harness")
def test_html_export_includes_only_bound_counts(tmp_path):
    from giraffe.cli import load_report
    from giraffe.report_html import write_report_html
    from giraffe.reporting import write_report
    from tests.test_report_export import mount

    value, rows = request(1000, 768, engine=320, covered=256, l1=512, retrieved=512)
    attach(value, tmp_path, [["not an event"], *rows])
    path = write_report(value, tmp_path / "run")
    assert "secret-payload" not in path.read_text()
    assert load_report(path).requests[0].cached_prompt_tokens == 768
    write_report_html(path.parent)
    mount(path.with_suffix(".html"), r"""
const section=$('#performance-tokens').textContent;
assert.match(section,/LMCache restore evidence/);
assert.match(section,/Matched 1 of 1/);
const table=$('.lmcache-evidence table');
assert.deepEqual([...table.querySelectorAll('th')].map(x=>x.textContent),
  ['Engine hit','Retrieved from LMCache','In both','From L1','From L2']);
assert.deepEqual([...table.querySelectorAll('td')].map(x=>x.textContent),
  ['320 tokens','512 tokens','64 tokens','512 tokens','0 tokens']);
assert.match(section,/1 line in the LMCache event file could not be read/);
assert.doesNotMatch(section,/secret-payload/);
const chart=$('[data-performance-chart="cached"]');
await fire('keydown',chart,{key:'Home'});
assert.match($('#performance-inspection-cached').textContent,/engine hit 320, retrieved from LMCache 512 \(L1 512, L2 0\), in both 64/);
""")


@pytest.mark.parametrize("prompt, cached, hint, covered, l1", [
    (1000, 992, 832, 832, 0), (2000, 1984, 1664, 1664, 0), (3000, 2976, 2496, 2496, 0), (40, 32, 0, 0, 0),
    # The lookup found tokens, but no retrieval shows that vLLM used them.
    (1000, 992, 832, 768, 0), (1000, 992, 832, 768, 128), (1000, 992, 832, 768, 224),
])
def test_block_aligned_hint_leaves_remainder_unattributed(tmp_path, prompt, cached, hint, covered, l1):
    value, rows = request(prompt, cached, engine=hint, covered=covered, l1=l1)
    assert not attach(value, tmp_path, rows)
    partial = value.observations["targets"]["t"]["lmcache_restore"]["partial_requests"]
    assert partial == {"0": {"engine_hint_tokens": hint, "unattributed_tokens": cached - hint}}
    assert build_performance(value)["targets"][0]["request_series"][0]["lmcache_partial"] == partial["0"]


@pytest.mark.parametrize("problem", ["absent", "no_covered", "transfer", "tier", "mismatch", "missing_usage"])
def test_missing_or_conflicting_evidence_is_never_partial(tmp_path, problem):
    value = run(992)
    rows = events(l1=0, engine=832, transferred=None)
    rows[0]["meta"].update(apc_covered_tokens=832, request_hit_tokens=832)
    if problem == "absent":
        del rows[0]["meta"]["request_hit_tokens"]
    if problem == "no_covered":
        del rows[0]["meta"]["apc_covered_tokens"]
    if problem == "transfer":
        rows.append(dict(rows[0], type="mp.retrieve.submitted"))
    if problem == "tier":
        del rows[0]["meta"]["l2_hit_tokens"]
    if problem == "mismatch":
        rows[0]["meta"]["engine_hit_tokens"] = 993
    if problem == "missing_usage":
        value.requests[0].cached_prompt_tokens = None
    assert not attach(value, tmp_path, rows)
    evidence = value.observations["targets"]["t"]["lmcache_restore"]
    assert not evidence["partial_requests"]
    assert evidence["unavailable"]["0"] == {
        "transfer": "incomplete_retrieval",
        "missing_usage": "missing_usage",
    }.get(problem, "inconsistent_counts")


@pytest.mark.realtime(reason="Checks the partial and ambiguous cases in a mounted HTML export")
def test_html_separates_partial_and_complete_requests(tmp_path):
    from giraffe.report_html import write_report_html
    from giraffe.reporting import write_report
    from tests.test_report_export import mount

    value = run(992, ids=("complete", "partial", "conflict"))
    rows = events(session="complete", l1=0, engine=992, transferred=None)
    rows += events(session="partial", l1=0, engine=832, transferred=None)
    rows[-1]["meta"].update(apc_covered_tokens=832, request_hit_tokens=832)
    rows += events(session="conflict", l1=0, engine=999, transferred=None)
    attach(value, tmp_path, rows)
    path = write_report(value, tmp_path / "run")
    write_report_html(path.parent)
    mount(path.with_suffix(".html"), r"""
const panel=$('.lmcache-evidence');
assert.match(panel.textContent,/Matched 1 of 3/);
assert.match(panel.textContent,/remaining 160 is unknown/);
assert.doesNotMatch(panel.querySelector('table').textContent,/832|160/);
const chart=$('[data-performance-chart="cached"]');
await fire('keydown',chart,{key:'Home'});
await fire('keydown',chart,{key:'ArrowRight'});
assert.match($('#performance-inspection-cached').textContent,/Engine hint: 832 tokens. Source unknown for 160/);
await fire('keydown',chart,{key:'End'});
assert.match($('#performance-inspection-cached').textContent,/Token counts disagree/);
""")


@pytest.mark.realtime(reason="Checks minimum counts in a mounted HTML export")
def test_html_marks_engine_growth_as_a_minimum(tmp_path):
    from giraffe.report_html import write_report_html
    from giraffe.reporting import write_report
    from tests.test_report_export import mount

    value = run(768, ids=("grown", "normal"))
    rows = events(session="grown", l1=768, transferred=256)
    rows += events(session="normal", l1=512, engine=320, transferred=512)
    rows[2]["meta"].update(apc_covered_tokens=256, request_hit_tokens=768)
    assert attach(value, tmp_path, rows) == {
        "0": shown(512, 256, 0, 256, 0, True), "1": shown(320, 512, 64, 512, 0)}
    path = write_report(value, tmp_path / "run")
    write_report_html(path.parent)
    mount(path.with_suffix(".html"), r"""
assert.deepEqual([...$('.lmcache-evidence table').querySelectorAll('td')].map(x=>x.textContent),
  ['at least 832 tokens','768 tokens','at least 64 tokens','768 tokens','0 tokens']);
const chart=$('[data-performance-chart="cached"]'),label=()=>$('#performance-inspection-cached').textContent;
await fire('keydown',chart,{key:'Home'});
assert.match(label(),/engine hit at least 512, retrieved from LMCache 256 \(L1 256, L2 0\), in both at least 0/);
await fire('keydown',chart,{key:'End'});
assert.match(label(),/engine hit 320, .*in both 64/);
""")
