"""Request-scoped LMCache evidence is optional and independent of the verdict."""
from datetime import datetime
import json

import pytest

from giraffe.lmcache_evidence import LOOKUP, RETRIEVE, attach_lmcache_events
from giraffe.performance import build_performance
from tests.test_performance import record, report


def run(cached=960, ids=("chatcmpl-x",)):
    requests = [record(str(i), server_request_id=key, input_tokens=1000, cached_prompt_tokens=cached)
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


def attach(value, tmp_path, rows):
    path = tmp_path / "private.jsonl"
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    attach_lmcache_events(value, path)
    assert value.overall == "inconclusive" and not value.checks
    assert "secret-payload" not in value.model_dump_json()
    return value.observations["targets"]["t"]["lmcache_restore"]["requests"]


@pytest.mark.parametrize("cached, args, expected", [
    (0, dict(l1=0, transferred=None), (0, 0, 0, None)),
    (768, dict(l1=0, l2=768, transferred=768), (0, 0, 768, 768)),
    (960, {}, (0, 768, 0, 960)),
    (960, dict(l1=0, engine=960, transferred=None), (960, 0, 0, None)),
    (768, dict(l1=256, l2=512, transferred=768, session="chatcmpl-x"), (0, 256, 512, 768)),
])
def test_retrieval_and_lookup_are_not_added_twice(tmp_path, cached, args, expected):
    value = run(cached)
    data = attach(value, tmp_path, events(**args))
    assert data["0"] == dict(zip(("engine_tokens", "l1_full_tokens", "l2_full_tokens",
                                  "retrieved_tokens"), expected))
    assert build_performance(value)["targets"][0]["request_series"][0]["lmcache_restore"] == data["0"]


def test_retrieval_overlaps_last_partial_engine_chunk(tmp_path):
    value = run(768)
    rows = events(engine=320, l1=256, l2=256, transferred=512)
    rows[0]["meta"].update(apc_covered_tokens=256, request_hit_tokens=768)
    assert attach(value, tmp_path, rows)["0"] == {
        "engine_tokens": 256, "l1_full_tokens": 256,
        "l2_full_tokens": 256, "retrieved_tokens": 512,
    }
    # The old double-counted total must no longer pass validation.
    assert not attach(run(832), tmp_path, rows)
    assert value.requests[0].cached_prompt_tokens == 768


def test_lookup_without_a_transfer_keeps_the_full_engine_prefix(tmp_path):
    rows = events(engine=320, l1=0, transferred=None)
    rows[0]["meta"].update(apc_covered_tokens=256, request_hit_tokens=320)
    assert attach(run(320), tmp_path, rows)["0"]["engine_tokens"] == 320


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
        rows[1]["meta"]["num_tokens"] = 768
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


@pytest.mark.parametrize("bad", [None, b"{", b'{"a":1,"a":2}', b"x"*17000])
def test_optional_capture_may_be_unavailable_without_losing_the_report(tmp_path, bad):
    value = run()
    path = tmp_path / "events.jsonl"
    if bad:
        path.write_bytes(bad)
    attach_lmcache_events(value, path)
    evidence = value.observations["targets"]["t"]["lmcache_restore"]
    assert evidence["reason"] and not evidence["requests"]
    assert "missing_lookup" not in evidence["unavailable"].values()
    assert str(tmp_path) not in value.model_dump_json()
    assert value.overall == "inconclusive"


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

    value = run()
    attach(value, tmp_path, events())
    path = write_report(value, tmp_path / "run")
    assert "secret-payload" not in path.read_text()
    assert load_report(path).requests[0].cached_prompt_tokens == 960
    write_report_html(path.parent)
    mount(path.with_suffix(".html"), r"""
const section=$('#performance-tokens').textContent;
assert.match(section,/LMCache restore evidence/);
assert.match(section,/Matched 1 of 1/);
assert.match(section,/768 tokens/);
assert.match(section,/960 tokens/);
assert.doesNotMatch(section,/secret-payload/);
const chart=$('[data-performance-chart="cached"]');
await fire('keydown',chart,{key:'Home'});
assert.match($('#performance-inspection-cached').textContent,/L1\/L2 full chunks 768\/0, retrieved 960/);
""")


@pytest.mark.parametrize("prompt,cached,hint", [
    (1000, 992, 832), (2000, 1984, 1664), (3000, 2976, 2496), (40, 32, 0),
])
def test_block_aligned_hint_leaves_remainder_unattributed(tmp_path, prompt, cached, hint):
    value = run(cached)
    value.requests[0].input_tokens = prompt
    rows = events(l1=0, engine=hint, transferred=None)
    rows[0]["meta"].update(prompt_tokens=prompt, apc_covered_tokens=hint, request_hit_tokens=hint)
    assert not attach(value, tmp_path, rows)
    partial = value.observations["targets"]["t"]["lmcache_restore"]["partial_requests"]
    assert partial == {"0": {"engine_hint_tokens": hint, "unattributed_tokens": cached - hint}}
    assert build_performance(value)["targets"][0]["request_series"][0]["lmcache_partial"] == partial["0"]


@pytest.mark.parametrize("problem", ["absent", "transfer", "tier", "mismatch", "missing_usage"])
def test_missing_or_conflicting_evidence_is_never_partial(tmp_path, problem):
    value = run(992)
    rows = events(l1=0, engine=832, transferred=None)
    rows[0]["meta"].update(apc_covered_tokens=832, request_hit_tokens=832)
    if problem == "absent":
        del rows[0]["meta"]["request_hit_tokens"]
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
