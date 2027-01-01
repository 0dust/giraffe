"""Run-level vLLM evidence. No model, GPU or remote exporter required."""

import json
import time

import pytest

from giraffe import telemetry
from tests.test_performance_telemetry import settings, snapshot

NAME = "vllm:prompt_tokens_by_source_total"
SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")


def body(values, engine="0", model="model"):
    return "".join(
        f'{NAME}{{engine="{engine}",model_name="{model}",source="{source}"}} {value}\n'
        for source, value in zip(SOURCES, values)
    )


def breakdown(*scrapes):
    metrics = telemetry.derive_server_metrics({"snapshots": scrapes})
    return [metrics[f"server_prompt_{name}_tokens"] for name in SOURCES]


# Synthetic Prometheus scrapes using the four 30-request windows in #362.
@pytest.mark.parametrize("start, end, expected", [
    ((0, 0, 0), (15960, 15040, 0), (15960, 15040, 0)),
    ((15960, 15040, 0), (19120, 30080, 12800), (3160, 15040, 12800)),
    ((19120, 30080, 12800), (20040, 45120, 27840), (920, 15040, 15040)),
    ((20040, 45120, 27840), (20960, 75200, 27840), (920, 30080, 0)),
])
def test_four_phase_snapshots(start, end, expected):
    rows = breakdown(snapshot(body(start), 2, "unknown"), snapshot(body(end), 9))
    assert tuple(row["value"] for row in rows) == expected
    for row in rows:
        assert row["state"] == "measured" and row["unit"] == "tokens"
        assert row["scope"] == "server-wide"
        assert row["details"]["duration_seconds"] == 7
        assert row["details"]["restore_tier"] is None
        assert NAME in row["source"]


def test_pool_after_differencing_engines_and_keep_idle_zero():
    first = body([101, 100, 1]) + body([0, 5, 10], engine="1")
    last = body([4, 9, 15], engine="1") + body([101, 100, 1])
    rows = breakdown(snapshot(first, 1), snapshot(last, 3))
    assert [r["value"] for r in rows] == [4, 4, 5]
    assert [r["value"] for r in breakdown(snapshot(first, 0), snapshot(first, 1))] == [0, 0, 0]


@pytest.mark.parametrize("bad", [
    body([11, 0, 12]),  # local reset hidden by an increase on the other replica
    body([11, 12]),  # no external series
    body([11, 12, 13], model="other"),
    body([11, 12, 13]).replace('source="local_cache_hit"', 'source="other"'),
    body([11, 12, 13]).replace('source="local_compute"', 'source="local_cache_hit"'),
    body([11, 12, 13]).replace('source="local_compute"', 'source="local_compute",source="x"'),
    body([11, 12, 13]) + body([12, 13, 14]),
    body([11, 12, 13]) + NAME + '{source="other"} NaN\n',
    body([11, 12, 13.5]),
    body([11, 12, 1e300]),
    body([11, 12, 13]).replace(" 12\n", " 12 1000\n"),
])
def test_ambiguous_or_incomplete_engine_is_not_a_partial_source_total(bad):
    initial = body([10, 10, 10]) + body([0, 0, 0], "1")
    last = bad + body([100, 100, 100], "1")
    assert all(r["value"] is None for r in breakdown(snapshot(initial, 0), snapshot(last, 1)))


def test_failed_scrape_breaks_window_including_raw_series():
    series = [snapshot(body([i, 2*i, 0]), i) for i in range(4)]
    series[1]["status"] = "connection_failure"
    data = telemetry.summarize({"snapshots": series}, .95)
    rows = breakdown(*series)
    assert [r["value"] for r in rows] == [1, 2, 0]
    assert rows[0]["details"]["excluded_intervals"] == 2
    assert rows[0]["details"]["first_elapsed_seconds"] == 2
    assert rows[0]["details"]["partial_coverage"]
    assert sorted(r["delta"] for r in data["series"]) == [0, 1, 2]


def test_optional_family_preserves_budget_and_profile():
    target, config = settings()
    config.metrics_max_series = 2
    text = body([1, 2, 3]) + "vllm:prompt_tokens_total 13\nvllm:spec_decode_num_drafts_total 4\n"
    parsed = telemetry.parse(text, target, config)
    assert [s["family"] for s in parsed["samples"]] == ["prompt_tokens", "spec_decode_drafts"]
    assert parsed["truncated_families"] == ["prompt_tokens_by_source"]
    for profile in ("vllm-legacy", "sglang", "unknown"):
        data = snapshot(body([1, 2, 3]) if profile != "unknown" else "unrelated 1", 0, profile)
        assert not data["samples"]
        metrics = telemetry.derive_server_metrics({"snapshots": [data]})
        assert "server_prompt_local_compute_tokens" not in metrics


def test_changed_exporter_or_incomplete_window_is_not_a_zero():
    first = snapshot(body((0, 0, 0)), 0)
    last = snapshot(body((10, 5, 0)), 2)
    for pair in [(first,), (first, {**last, "endpoint": "http://other/metrics"}),
                 (first, {**last, "elapsed_seconds": 0}),
                 (first, {**last, "truncated_families": ["prompt_tokens_by_source"]})]:
        assert all(row["value"] is None for row in breakdown(*pair))


def test_missing_source_does_not_synthesize_zero_or_change_old_cache_hit_metric():
    def text(n):
        return f"vllm:prefix_cache_hits_total {n}\nvllm:prefix_cache_queries_total {2*n}\n"
    pair = [snapshot(text(i), i) for i in (1, 2)]
    assert all(r["value"] is None for r in breakdown(*pair))
    assert telemetry.derive_server_metrics({"snapshots": pair})["prefix_cache_hit_ratio"]["value"] == .5
    json.dumps(breakdown(*pair), allow_nan=False)


CACHED = "vllm:prompt_tokens_cached_by_source_total"
CREATED = "vllm:prompt_tokens_cached_by_source_created"
TIERS = ("device", "host", "disk", "p2p", "external_unspecified")


def cached(values, started=1000, engine="0"):
    def series(name, rows):
        return "".join(f'{name}{{engine="{engine}",model_name="model",source="{tier}"}} {value}\n'
                       for tier, value in zip(TIERS, rows))
    text = series(CACHED, values)
    return text if started is None else text + series(CREATED, [started + i / 1000 for i in range(len(values))])


def tiers(*scrapes):
    metrics = telemetry.derive_server_metrics({"snapshots": scrapes})
    return [metrics[f"server_cached_prompt_{name}_tokens"] for name in TIERS]


def values(rows):
    return [row["value"] for row in rows]


# Counter values from sequential requests to vLLM 0.36.0 with vLLM-Metal 0.36.0.post1. The disk
# pair follows a server restart. Creation times are shortened.
@pytest.mark.parametrize("first, last, prompt, expected", [
    ((body([0, 0, 0]) + cached([0, 0, 0, 0, 0])), (body([1003, 0, 0]) + cached([0, 0, 0, 0, 0])),
     [1003, 0, 0], [0, 0, 0, 0, 0]),
    ((body([1003, 0, 0]) + cached([0, 0, 0, 0, 0])), (body([1014, 992, 0]) + cached([992, 0, 0, 0, 0])),
     [11, 992, 0], [992, 0, 0, 0, 0]),
    ((body([1014, 992, 0]) + cached([992, 0, 0, 0, 0])), (body([1025, 992, 992]) + cached([992, 992, 0, 0, 0])),
     [11, 0, 992], [0, 992, 0, 0, 0]),
    ((body([0, 0, 0]) + cached([0, 0, 0, 0, 0], 2000)), (body([11, 0, 992]) + cached([0, 0, 992, 0, 0], 2000)),
     [11, 0, 992], [0, 0, 992, 0, 0]),
], ids=["cold", "device", "host", "disk"])
def test_cached_tokens_show_the_tier_that_the_transfer_count_merges(first, last, prompt, expected):
    pair = snapshot(first, 0), snapshot(last, 2)
    rows = tiers(*pair)
    assert values(breakdown(*pair)) == prompt and values(rows) == expected
    for tier, row in zip(TIERS, rows):
        assert row["state"] == "measured" and row["scope"] == "server-wide" and CACHED in row["source"]
        assert row["details"]["restore_tier"] == (tier if tier in {"host", "disk"} else None)


def test_restart_without_a_falling_counter_is_excluded():
    before = snapshot(body([5, 0, 0]) + cached([0, 0, 0, 0, 0]), 0)
    after = snapshot(body([11, 0, 992]) + cached([0, 0, 992, 0, 0], 2000), 2)
    assert values(tiers(before, after)) == [None] * 5
    assert values(breakdown(before, after)) == [6, 0, 992]
    series = telemetry.summarize({"snapshots": [before, after]}, .95)["series"]
    assert [row["delta"] for row in series if row["name"] == CACHED] == [None] * 5
    assert not any(row["name"] == CREATED for row in series)

    later = snapshot(body([20, 0, 992]) + cached([0, 0, 1000, 0, 0], 2000), 3)
    rows = tiers(before, after, later)
    assert values(rows) == [0, 0, 8, 0, 0]
    assert rows[0]["details"]["excluded_intervals"] == 1 and rows[0]["details"]["partial_coverage"]


@pytest.mark.parametrize("before, after, expected", [
    (None, None, [0, 992, 0, 0, 0]), (None, 1000, [None] * 5), (1000, None, [None] * 5),
])
def test_creation_times_may_be_absent_but_not_appear_or_vanish(before, after, expected):
    pair = snapshot(cached([0, 0, 0, 0, 0], before), 0), snapshot(cached([0, 992, 0, 0, 0], after), 1)
    assert values(tiers(*pair)) == expected


@pytest.mark.parametrize("evidence", ["stale", "fresh", "old-last", "old-first"])
def test_creation_times_must_be_fresh_and_unique(evidence):
    """A metrics relay can serve the new process's totals with the old process's creation times."""
    totals = cached([0, 0, 992, 0, 0], None)
    old = cached([0] * 5).removeprefix(cached([0] * 5, None))
    new = cached([0] * 5, 2000).removeprefix(cached([0] * 5, None))
    age = {"stale": 90, "fresh": 1}.get(evidence)
    created = {"old-last": new + old, "old-first": old + new}.get(evidence) or "".join(
        f"{line} {int((time.time() - age) * 1000)}\n" for line in old.splitlines())
    pair = (snapshot(body([5, 0, 0]) + cached([0] * 5), 0),
            snapshot(body([11, 0, 992]) + totals + created, 2))
    expected = [0, 0, 992, 0, 0] if evidence == "fresh" else [None] * 5
    assert values(tiers(*pair)) == expected
    assert values(breakdown(*pair)) == [6, 0, 992]
    series = telemetry.summarize({"snapshots": list(pair)}, .95)["series"]
    assert [row["delta"] for row in series if row["name"] == CACHED] == expected


GOOD = cached([10, 1002, 10, 10, 10])


@pytest.mark.parametrize("bad", [
    "",  # vLLM before 0.32
    cached([10, 1002]),
    cached([9, 1002, 10, 10, 10]),
    GOOD + cached([10, 1002, 10, 10, 10]),
    GOOD.replace('source="p2p"', 'source="other"'),
    GOOD.replace('engine="0"', 'engine="2"'),
    GOOD.replace(" 1002\n", " 1002.5\n"),
    GOOD.replace(" 1002\n", " 1002 1000\n"),
    GOOD.replace(f'{CREATED}{{engine="0",model_name="model",source="disk"}} 1000.002',
                 f'{CREATED}{{engine="0",model_name="model",source="disk"}} NaN'),
], ids=["absent", "no-disk", "falling", "duplicate", "unknown", "engine", "fraction", "stale", "created"])
def test_incomplete_cached_sources_are_unavailable_without_changing_the_prompt_breakdown(bad):
    pair = snapshot(body([0, 0, 0]) + cached([10] * 5), 0), snapshot(body([11, 0, 992]) + bad, 1)
    rows = tiers(*pair)
    assert values(rows) == [None] * 5
    assert all(row["cause"] == "data_missing" and "vLLM 0.32" in row["action"] for row in rows)
    assert values(breakdown(*pair)) == [11, 0, 992]


def test_unidentified_tier_and_engines_stay_separate():
    first = cached([0, 0, 0, 0, 5]) + cached([0, 50, 0, 0, 0], 1500, "1")
    last = cached([0, 0, 0, 0, 25]) + cached([0, 80, 7, 0, 0], 1500, "1")
    assert values(tiers(snapshot(first, 0), snapshot(last, 1))) == [0, 30, 7, 0, 20]
    reset = cached([0, 0, 0, 0, 1]) + cached([0, 80, 7, 0, 0], 1500, "1")
    assert values(tiers(snapshot(first, 0), snapshot(reset, 1))) == [None] * 5


@pytest.mark.parametrize("started", [None, 1000], ids=["no-created-lines", "unchanged-created-lines"])
def test_cached_sources_reject_a_restart_and_resume_on_the_next_interval(started):
    def scrape(process_start, disk, elapsed):
        text = cached([0, 0, disk, 0, 0], started) + f"process_start_time_seconds {process_start}\n"
        return snapshot(text, elapsed)

    before, after, later = scrape(10, 64, 0), scrape(20, 1056, 1), scrape(20, 1088, 2)
    assert values(tiers(before, after)) == [None] * 5
    rows = tiers(before, after, later)
    assert values(rows) == [0, 0, 32, 0, 0]
    assert rows[2]["details"]["excluded_intervals"] == 1
    raw = telemetry.summarize({"snapshots": [before, after, later]}, .95)["series"]
    assert [s["delta"] for s in raw if s["name"] == CACHED and s["labels"]["source"] == "disk"] == [32]


@pytest.mark.parametrize("marker", [
    "process_start_time_seconds 20 1000\n",  # stale relay
    "process_start_time_seconds 20\nprocess_start_time_seconds 20\n",
    "process_start_time_seconds NaN\n",
    "process_start_time_seconds -1\n",
    f'{CREATED}{{engine="0",model_name="model",source="host"}} 20\n',  # only one tier
    f'{CREATED}{{engine="1",model_name="model",source="device"}} 20\n',  # wrong engine
])
def test_ambiguous_start_markers_do_not_prove_a_restore(marker):
    first = snapshot(marker + cached([0] * 5, None) + body([0, 0, 0]), 0)
    last = snapshot(marker + cached([0, 992, 0, 0, 0], None) + body([11, 0, 992]), 1)
    assert values(tiers(first, last)) == [None] * 5
    assert values(breakdown(first, last)) == [11, 0, 992]


@pytest.mark.parametrize("first, last, expected", [
    ("", "process_start_time_seconds 10\n", None),
    ("process_start_time_seconds 10\n", "", None),
    ("process_start_time_seconds 10\n", "process_start_time_seconds 10\n", 992),
])
def test_process_start_must_be_stable_when_reported(first, last, expected):
    before = snapshot(first + cached([0] * 5, None), 0, "unknown")
    after = snapshot(cached([0, 0, 992, 0, 0], None) + last, 1, "unknown")
    assert tiers(before, after)[2]["value"] == expected
    assert all(s["name"] == CACHED for s in before["samples"] + after["samples"])


def test_cached_sources_spend_the_series_budget_last():
    target, config = settings()
    config.metrics_max_series = 4
    text = cached([1, 2, 3, 4, 5]) + body([1, 2, 3]) + "vllm:prompt_tokens_total 6\n"
    parsed = telemetry.parse(text, target, config)
    assert [s["family"] for s in parsed["samples"]] == ["prompt_tokens"] + ["prompt_tokens_by_source"] * 3
    assert parsed["truncated_families"] == ["prompt_tokens_cached_by_source"]
    config.metrics_max_series = 9
    parsed = telemetry.parse(text, target, config)
    assert len(parsed["samples"]) == 9 and not parsed["truncated_families"]


def report_for(*snapshots):
    from tests.test_performance import record, report

    data = telemetry.summarize({"snapshots": list(snapshots)}, .95)
    return report(
        [record(input_tokens=1000, cached_prompt_tokens=960)],
        config={"targets": [{"name": "t", "url": "http://inference/v1", "model": "test"}]},
        observations={"targets": {"t": {"serving_telemetry": data}}},
    )


def test_saved_report_keeps_request_counts_separate_from_shared_traffic(tmp_path):
    from giraffe.cli import load_report
    from giraffe.reporting import write_report
    from tests.test_performance import summary

    report = report_for(snapshot(body([100, 0, 0]), 0), snapshot(body([116, 960, 3008]), 2))
    restored = load_report(write_report(report, tmp_path))
    data = summary(restored)
    assert restored.requests[0].cached_prompt_tokens == 960
    assert restored.requests[0].cache_source is None
    assert restored.overall == report.overall and restored.checks == report.checks
    rows = data["sections"]["prompt_sources"]
    assert [x["value"] for x in rows] == [16, 960, 3008]
    assert all(x["scope"] == "server-wide" and x["details"]["restore_tier"] is None for x in rows)
    assert all(x["details"]["selected_window_attribution"] == "not established" for x in rows)
    assert "prompt_sources" not in summary(report_for(snapshot("sglang:token_usage 0", 0, "sglang")))["sections"]


@pytest.mark.realtime(reason="Mounts measured and missing source panels in the Node UI harness")
def test_source_panel_preserves_the_cached_token_chart_and_unavailable_state():
    from tests.test_ui_performance import render_assertions

    value = report_for(snapshot(body([0, 0, 0]), 0), snapshot(body([40, 960, 0]), 2))
    render_assertions(value.performance, r"""
const section=$('#performance-tokens');
assert.match(section.textContent,/Cached prompt tokens by request/);
assert.match(section.textContent,/Prompt tokens by source · server-wide/);
assert.match(section.textContent,/External KV transfers/);
assert.match(section.textContent,/RAM from disk/);
assert.match(section.textContent,/1 \/ 1 telemetry intervals/);
""")
    unavailable = report_for(snapshot(body([40, 960]), 0), snapshot(body([80, 980]), 2))
    render_assertions(unavailable.performance, """
assert.match($('#performance-tokens').textContent,/Breakdown unavailable/);
""")


def test_saved_report_keeps_cached_sources_server_wide(tmp_path):
    from giraffe.cli import load_report
    from giraffe.reporting import write_report
    from tests.test_performance import summary

    first, last = body([0, 0, 0]), body([11, 0, 992])
    plain = report_for(snapshot(first, 0), snapshot(last, 2))
    report = report_for(snapshot(first + cached([0] * 5), 0), snapshot(last + cached([0, 0, 992, 0, 0]), 2))
    restored = load_report(write_report(report, tmp_path))
    assert restored.requests[0].cached_prompt_tokens == 960 and restored.requests[0].cache_source is None
    assert restored.overall == plain.overall and restored.checks == plain.checks
    sections = summary(restored)["sections"]
    assert sections["prompt_sources"] == summary(plain)["sections"]["prompt_sources"]
    rows = sections["cached_prompt_sources"]
    assert values(rows) == [0, 0, 992, 0, 0]
    for row in rows:
        assert CACHED in row["source"] and row["scope"] == "server-wide"
        assert "1 / 1 telemetry intervals" in row["display_note"]
        assert row["details"]["selected_window_attribution"] == "not established"
    data = restored.observations["targets"]["t"]["serving_telemetry"]
    assert telemetry.derive_server_metrics(data) == data["derived"]

    for key in [key for key in data["derived"] if key.startswith("server_cached_prompt_")]:
        del data["derived"][key]
    from giraffe.performance import build_performance
    older = build_performance(restored, target="t")["targets"][0]
    assert all("cached_prompt_sources" not in window["sections"] for window in older["summaries"].values())
    assert "cached_prompt_sources" not in summary(report_for(snapshot("sglang:token_usage 0", 0, "sglang")))["sections"]


@pytest.mark.realtime(reason="Mounts measured and missing cached-source panels in the Node UI harness")
def test_cached_source_panel_sits_beside_the_prompt_breakdown():
    from tests.test_ui_performance import render_assertions

    first, last = body([0, 0, 0]), body([11, 0, 992])
    value = report_for(snapshot(first + cached([0] * 5), 0), snapshot(last + cached([0, 992, 0, 0, 0]), 2))
    render_assertions(value.performance, r"""
const text=$('#performance-tokens').textContent;
assert.match(text,/Prompt tokens by source · server-wide[\s\S]*Cached prompt tokens by source · server-wide/);
assert.match(text,/Restored from RAM \(host pool\)/);
assert.match(text,/Restored from disk/);
assert.match(text,/when it admits a request/);
""")
    unavailable = report_for(snapshot(first, 0), snapshot(last, 2))
    render_assertions(unavailable.performance, """
const text=$('#performance-tokens').textContent;
assert.match(text,/External KV transfers/);
assert.match(text,/Breakdown unavailable.*vLLM 0.32/);
""")
