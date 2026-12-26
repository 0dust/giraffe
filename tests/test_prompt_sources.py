"""Run-level vLLM evidence. No model, GPU or remote exporter required."""

import json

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
