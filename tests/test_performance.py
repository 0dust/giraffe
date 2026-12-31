"""Deterministic arithmetic/contract tests
    no endpoint or socket."""
import json

import pytest

from giraffe.measurement_reasons import record_client_reasons
from giraffe.models import RequestRecord, RunReport
from giraffe.performance import PERFORMANCE_SCHEMA, build_performance, completion_buckets, concurrency_series
from tests.performance_fixture import synthetic_report_1000


def record(identifier="a", start=0, end=1000, **values):
    return RequestRecord(id=identifier, target="t", fixture_id="test", scenario="generation", check_ids=["generation"],
        started_at="2026-01-01T00:00:00Z", status="completed", valid=True,
        dispatch_ms=start, completed_ms=end, elapsed_ms=end-start, **values)


def point(level=1, pattern="concurrent"):
    suffix = f"c{level}" if pattern == "concurrent" else "only" if pattern == "bursts" else f"r{level}"
    return f"load_primary_combinations_short_short_{pattern}_{suffix}"


# Cohort of every ``load_record``; delivery level and pattern are windows, not workloads.
LOAD_COHORT = "load_primary_combinations_short_short:shape=short_short:check=load"


def load_record(identifier="a", start=0, end=1000, *, level=1, pattern="concurrent", **values):
    """A load request as the executor records it: it names the point that admitted it."""
    name = point(level, pattern)
    return record(identifier, start=start, end=end, **values).model_copy(update=dict(
        scenario=name, condition_id=name, check_ids=["load"],
        load_point={"point_id": name, "shape": "short_short", "pattern": pattern, "level": level}))


def report(records, *, config=None, **extra):
    return RunReport(run_id="test", started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:05Z",
        overall="inconclusive", manifest={"config": config or {"targets": [{"name": "t"}]}}, requests=records, **extra)


def summary(value, target=0, window=None):
    name = value.performance["available_targets"][target]["target"]
    data = build_performance(value, target=name, window=window)["targets"][0] if window else value.performance["targets"][target]
    return data["summaries"][window or data["default_window"]]


def test_new_and_legacy_reports_expose_versioned_contract():
    value = report([record()])
    assert value.performance["performance_schema"] == PERFORMANCE_SCHEMA
    old = value.model_dump()
    old.pop("performance")
    hydrated = RunReport.model_validate(old)
    metrics = summary(hydrated)["metrics"]
    assert metrics["client_ttft"]["value"] is None
    assert metrics["client_ttft"]["state"] == "insufficient_evidence"
    assert metrics["tpot"]["value"] is None
    for row in metrics.values():
        assert set(("value", "unit", "source", "state", "reason", "action", "counts", "window", "target")) <= row.keys()
    json.dumps(hydrated.performance, allow_nan=False)


def test_distributions_timing_origins_dispatch_order_and_no_decimation():
    values = [record(str(i), start=i*100, end=i*100+latency,
        timing_start_ms=i*100+25, first_output_ms=100, last_output_ms=200,
        stream_end_ms=latency-25, timing_schema=1, first_token_ms=50, first_token_reason=None)
        for i, latency in enumerate((1000,2000,3000,4000))]
    value = report(list(reversed(values)))
    result = summary(value)
    dist = result["distributions"]["response_latency"]["value"]
    assert dist == pytest.approx({"n":4,"mean":2500,"min":1000,"median":2500,"p90":3700,"p95":3850,"p99":3970,"max":4000})
    series = value.performance["targets"][0]["request_series"]
    assert result["request_row_indices"] == list(range(4))
    assert [row["request_id"] for row in series] == ["0","1","2","3"]
    assert [row["number"] for row in series] == [1,2,3,4]
    assert series[0]["values"]["before_first_useful_output_ms"] == 125
    assert result["metrics"]["first_useful_output"]["value"] == 100
    assert series[0]["values"]["answer_streaming_ms"] == 100
    assert series[0]["values"]["completion_tail_ms"] == 775


@pytest.mark.parametrize(("first_token_ms", "state", "sample_count", "reason"), [
    (0, "measured", 1, None),
    (None, "insufficient_evidence", 0, "Not recorded for 1/1 requests."),
])
def test_client_ttft_explains_missing_samples_only(first_token_ms, state, sample_count, reason):
    result = summary(report([record(timing_schema=1, first_token_ms=first_token_ms)]))
    for section in ("metrics", "distributions"):
        row = result[section]["client_ttft"]
        assert (row["state"], row["sample_count"], row["reason"]) == (state, sample_count, reason)


def test_concurrency_clips_carry_in_and_uses_completion_before_dispatch_ties():
    records = [record("carry", -100, 500), record("next", 500, 1500), record("zero",500,500), record("partial",750,3000)]
    result = concurrency_series(records, 0, 1000)
    assert result["peak"] == 2
    assert result["average"] == 1.25
    assert [p["in_flight"] for p in result["points"] if p["elapsed_s"] == .5] == [0,1]
    assert concurrency_series(records,0,0)["average"] is None


def test_buckets_boundary_final_partial_and_failed_completions():
    records = [record("a",0,1000), record("b",0,2000), record("c",0,2500)]
    records[-1].status = "timeout"
    records[-1].valid = False
    result = completion_buckets(records,0,2500)
    assert [b["count"] for b in result["buckets"]] == [0,1,2]
    assert sum(b["valid_completions"] for b in result["buckets"]) == 2
    assert result["final_partial_bucket"]
    assert result["buckets"][-1]["duration_s"] == .5


def test_performance_success_cohorts_follow_declared_outcomes():
    records = [record("ok"), record("designed-stop", intentional=True),
               record("local-failure", not_dispatched=True)]
    buckets = completion_buckets(records, 0, 1000)
    assert sum(bucket["count"] for bucket in buckets["buckets"]) == 3
    assert sum(bucket["valid_completions"] for bucket in buckets["buckets"]) == 1
    value = report(records)
    result = summary(value)
    assert result["metrics"]["request_throughput"]["value"] == 1
    assert result["distributions"]["response_latency"]["sample_count"] == 1
    assert value.performance["targets"][0]["cohorts"][0]["valid_completions"] == 1


def test_tokens_do_not_double_count_reasoning_cache_or_missing_usage():
    a = record("a", input_tokens=100, output_tokens=20, completion_tokens=30, reasoning_tokens=10, cached_prompt_tokens=50)
    b = record("b",start=100,end=2000,input_tokens=None,output_tokens=None,completion_tokens=None)
    result = summary(report([a,b]))["metrics"]
    assert result["total_tokens"]["value"] == 130
    assert result["total_tokens"]["partial"]
    assert result["cached_share"]["value"] == .5
    assert result["missing_usage"]["value"]["answer"] == 1
    assert result["output_throughput"]["value"] == 10
    assert not result["completion_throughput"]["semantically_identical_to_answer"]


def test_equal_completion_answer_without_reasoning_usage_is_not_same_semantics():
    metrics = summary(report([record(input_tokens=100,output_tokens=20,completion_tokens=20)]))["metrics"]
    assert not metrics["completion_throughput"]["semantically_identical_to_answer"]
    assert metrics["reasoning_tokens"]["value"] is None


def test_outcomes_use_existing_reasoning_and_cancellation_accounting():
    a = record("a", score=True)
    b = record("b")
    b.status="timeout"
    b.valid=False
    c = record("c")
    c.status="cancelled"
    c.valid=False
    d = record("d", first_reasoning_ms=30, reasoning="thinking",finish_reason="length",completion_tokens=10,reasoning_tokens=10,output_tokens=0,
        error="reasoning exhausted the output budget before an answer", error_code="reasoning_budget_exhausted")
    d.valid=False
    e = record("e",first_output_ms=40)
    e.status="failed"
    e.valid=False
    metrics = summary(report([a,b,c,d,e]))["metrics"]
    assert metrics["reasoning_budget_exhausted"]["value"] == 1
    assert metrics["error_rate"]["value"] == pytest.approx(2/3)
    assert metrics["correctness"]["value"] == 1
    assert metrics["unscored"]["value"] == 4
    assert metrics["partial_failed"]["value"] == 1


@pytest.mark.parametrize(("scenarios", "rate_limited"), [
    (("warm", "warm"), 2),
    (("load_short_short_constant", "load_short_short_constant"), 0),
    (("warm", "sustained"), 1),
])
def test_outcomes_classify_only_ordinary_429s_separately(scenarios, rate_limited):
    records = [record(str(i), condition_id="shared").model_copy(update={"scenario": scenarios[0]})
               for i in range(4)]
    records.extend(record(f"limited-{i}", condition_id="shared").model_copy(update={
        "scenario": scenario, "http_status": 429, "status": "failed", "valid": False,
    }) for i, scenario in enumerate(scenarios))

    result = summary(report(records))
    metrics = result["metrics"]
    eligible = 6 - rate_limited
    assert metrics["attempted"]["value"] == 6
    assert metrics["completed"]["value"] == 4
    assert metrics["failed"]["value"] == 2 - rate_limited
    assert metrics["rate_limited"]["value"] == rate_limited
    assert metrics["error_rate"]["value"] == pytest.approx((2 - rate_limited) / eligible)
    assert metrics["error_rate"]["counts"] == {"sample": eligible, "eligible": eligible, "missing": 0}
    assert metrics["rate_limited"] in result["sections"]["outcomes"]
def test_error_rate_sample_metadata_counts_only_evaluated_outcomes():
    values = [record(str(index)) for index in range(6)]
    values[1].valid = False
    values[2].intentional = True
    values[3].not_dispatched = True
    values[3].status = "failed"
    values[4].status = "cancelled"
    values[5].valid = False
    values[5].finish_reason = "length"
    values[5].reasoning = "private reasoning"
    values[5].error, values[5].error_code = "reasoning exhausted the output budget before an answer", "reasoning_budget_exhausted"

    metric = summary(report(values))["metrics"]["error_rate"]
    assert metric["value"] == .5
    assert metric["sample_count"] == metric["eligible_count"] == 2


def test_no_intended_history_invented_from_ceiling_and_zero_window():
    a=record(start=10,end=10)
    value=report([a])
    value.manifest["config"]["concurrency"]=1000
    result=build_performance(value)["targets"][0]["summaries"]["full:generation"]
    assert result["intended_concurrency"] == []
    assert result["metrics"]["configured_ceiling"]["value"] == 1000
    assert result["metrics"]["request_throughput"]["value"] is None
    assert result["metrics"]["average_concurrency"]["value"] is None


def test_scope_separates_target_warmup_control_probe_and_stages():
    records = [record("warm", start=-1000,end=-500),load_record("a",end=800),record("probe",start=1000,end=2000),record("other")]
    records[0].scenario="warm"
    records[2].scenario="probe"
    records[3].target="other"
    value=report(records,observations={"targets":{"t":{"schedule_transitions":[dict(stage_id=point(1),label="C1",kind="concurrency",start_ms=0,end_ms=500,intended_concurrency=1),dict(stage_id=point(1)+".drain",kind="drain",start_ms=500,end_ms=1000,intended_concurrency=0)]}}})
    target=value.performance["targets"][0]
    assert target["default_cohort"] == LOAD_COHORT
    assert len(value.performance["targets"]) == 1
    assert [t["target"] for t in value.performance["available_targets"]] == ["t", "other"]
    assert build_performance(value, target="other")["targets"][0]["request_series"][0]["request_id"] == "other"
    assert len(target["request_series"]) == 3
    result=summary(value)
    assert result["metrics"]["attempted"]["value"] == 1
    assert [s["intended_concurrency"] for s in result["intended_concurrency"]] == [1,0]
    assert any(w["includes_drain"] and w["kind"]=="stage" for w in target["windows"])
    # The stage ends with its recorded drain, not its last completion (800 ms),
    # so every stage rate divides by the full 1 s of sending + drain.
    stage = next(w for w in target["windows"] if w["kind"] == "stage")
    assert (stage["sending_end_ms"], stage["end_ms"], stage["duration_s"]) == (500, 1000, 1.0)
    assert summary(value, window=stage["id"])["metrics"]["dispatch_rate"]["value"] == 2.0


def test_synthetic_thousand_preserves_full_dataset_and_reconciles():
    value = synthetic_report_1000()
    assert value.manifest["synthetic"]
    assert len(value.requests)==1000
    target=value.performance["targets"][0]
    assert len(target["request_series"])==1000
    # The six level changes are windows of the same comparable workload.
    assert len(target["cohorts"])==1
    result=summary(value)
    assert result["metrics"]["attempted"]["value"]==1000
    assert sum(b["count"] for b in result["completion_buckets"]["buckets"])==1000
    stages=[window for window in target["windows"] if window["kind"]=="stage"]
    assert [window["request_count"] for window in stages]==[80,140,200,300,180,100]
    assert sum(window["request_count"] for window in stages)==1000
    assert sum(b["count"] for window in target["windows"] if window["kind"]=="stage"
               for b in summary(value,window=window["id"])["completion_buckets"]["buckets"])==1000
    assert len(value.observations["targets"]["SYNTHETIC"]["schedule_transitions"])==7
    assert max(row["values"]["response_latency_ms"] for row in target["request_series"]) > 7000
    assert summary(value)["metrics"]["knee"]["value"] is None


def test_all_sections_have_contract_rows_and_no_answer_text_leaks(tmp_path):
    from giraffe.reporting import write_report
    from giraffe.cli import load_report
    from giraffe.performance import default_window_summaries
    from giraffe.report_stream import expanded_report_chunks

    value = report([record(output="private answer", reasoning="private thought", input_tokens=10, completion_tokens=2, output_tokens=2)])
    value.manifest["config"]["retention"] = "none"
    value.requests[0].first_output_ms = 100
    path = write_report(value, tmp_path)
    saved = load_report(path)
    # AM5 stores the default summary while avoiding a duplicate raw series.
    assert "performance" in json.loads(path.read_text())
    assert all("request_series" not in target for target in json.loads(path.read_text())["performance"]["targets"])
    assert saved.performance == json.loads(''.join(expanded_report_chunks(path)))["performance"]
    assert "private answer" not in json.dumps(saved.performance)
    assert "private thought" not in json.dumps(saved.performance)
    assert all(row["value"] is None or row["state"] in {"measured", "estimated"} for row in summary(saved)["metrics"].values())
    entry, = default_window_summaries(saved)
    assert ("Completed request throughput", "1 req/s") in entry.rows
    assert entry.unavailable and all(group.state and group.metrics and group.reason for group in entry.unavailable)
    # The standalone report renders the same KPI as a card, with its unit in
    # separate markup, rather than the Phase A placeholder's CLI-style line.
    assert not saved.requests[0].output and not saved.requests[0].reasoning
    assert summary(saved)["metrics"]["baseline_timing"]["state"] == "no_baseline"
    assert summary(saved)["metrics"]["websocket_rtt"]["state"] == "not_applicable"
    assert len(summary(saved)["sections"]) == 7


def test_old_json_download_derives_performance_without_retaining_text(tmp_path):
    from giraffe.report_stream import expanded_report_chunks
    from giraffe.cli import load_report

    value = report([record(first_output_ms=100, output="retained answer", input_tokens=100)])
    raw = value.model_dump()
    raw.pop("performance")
    raw.pop("conditions")
    path = tmp_path / "old.json"
    path.write_text(json.dumps(raw))
    expanded = json.loads(''.join(expanded_report_chunks(path)))
    current = load_report(path)
    assert expanded["performance"] == current.performance
    assert expanded["requests"][0]["output"] == "retained answer"
    assert expanded["performance"]["targets"][0]["summaries"]["full:generation"]["metrics"]["client_ttft"]["value"] is None


def test_stage_counts_its_dispatches_through_its_own_drain_once():
    value = report([load_record("a",start=0,end=500,level=2), load_record("b",start=250,end=1000,level=2)], observations={"targets":{"t":{"schedule_transitions":[
        {"stage_id":point(2),"kind":"concurrency","start_ms":0,"end_ms":500,"intended_concurrency":2},
        {"stage_id":point(2)+".drain","kind":"drain","start_ms":500,"end_ms":1000,"intended_concurrency":0}]}}})
    target=value.performance["targets"][0]
    stage,=[w for w in target["windows"] if w["kind"]=="stage"]
    assert (stage["id"], stage["end_ms"], stage["sending_end_ms"], stage["schedule_indices"]) == (f"stage:0:{LOAD_COHORT}", 1000, 500, [0, 1])
    metrics=summary(value,window=stage["id"])["metrics"]
    assert metrics["request_throughput"]["value"] == 2
    assert metrics["dispatch_rate"]["value"] == 4
    # Measured while sending (0–500 ms), as the Load table's in-flight.
    assert metrics["average_concurrency"]["value"] == 1.5
    assert sum(b["count"] for b in summary(value, window=stage["id"])["completion_buckets"]["buckets"]) == 2


def answer_events(*arrivals):
    """One answer event per (receipt ms, read id, token count)."""
    return [{"kind": "answer", "at_ms": at, "read_id": read, "token_count": tokens} for at, read, tokens in arrivals]


def test_multitoken_arrivals_keep_direct_tpot_and_itl_with_grouping_detail():
    r=record(timing_schema=1, input_tokens=10,output_tokens=4,completion_tokens=4,
        first_output_ms=100,last_output_ms=400,answer_reads=2,answer_chars=16,first_read_answer_chars=4,
        answer_read_timestamps_ms=[100,400],output_events=answer_events((100,1,1),(400,2,3)))
    data=summary(report([r]))
    assert data["metrics"]["tpot_direct"]["value"] == 100
    assert data["metrics"]["tpot"]["state"] == "measured"
    itl=data["metrics"]["itl"]
    assert itl["value"] == 300 and itl["unit"] == "ms" and itl["exclusion_reasons"] == {}
    assert itl["sample_unit"] == data["distributions"]["itl"]["sample_unit"] == "arrival gaps"
    assert itl["grouping"] == {"arrivals": 2, "multi_token_arrivals": 1, "tokens_per_arrival_mean": 2}
    assert itl["detail"] == ("Tokens arrived together: about 2.0 tokens per arrival (1/2 arrivals held more than one token). "
                             "ITL is the gap between arrivals.")
    assert data["distributions"]["itl"]["detail"] is None
    assert data["distributions"]["answer_read_gap"]["value"]["median"] == 300


@pytest.mark.parametrize("schema", [PERFORMANCE_SCHEMA - 1, PERFORMANCE_SCHEMA])
def test_stored_performance_is_reused_only_at_the_current_schema(schema):
    r=record(timing_schema=1, output_tokens=4, completion_tokens=4,
        output_events=answer_events((100,1,1),(400,2,3)))
    raw=report([r]).model_dump(mode="json")
    target=raw["performance"]["targets"][0]
    window=target["default_window"]
    raw["performance"]["performance_schema"]=schema
    target["summaries"][window]["metrics"]["itl"]["value"]=987
    loaded=RunReport.model_validate(raw)
    default=build_performance(loaded)["targets"][0]["summaries"][window]["metrics"]["itl"]["value"]
    explicit=build_performance(loaded, target="t", window=window)["targets"][0]["summaries"][window]["metrics"]["itl"]["value"]
    assert explicit == 300
    assert loaded._stored_derived is (schema == PERFORMANCE_SCHEMA)
    assert default == (987 if schema == PERFORMANCE_SCHEMA else explicit)
    assert loaded.performance["performance_schema"] == PERFORMANCE_SCHEMA


@pytest.mark.usefixtures("local_tokenizer")
def test_schema_2_summary_from_before_one_stage_model_is_recomputed(monkeypatch):
    # Schema 2 summaries counted each activation step as a stage; this PR's stage
    # model changes stored summaries, so a schema-2 copy is stale and recomputed.
    from tests.test_stage_invariants import _row_7

    raw = _row_7(monkeypatch).model_dump(mode="json")
    target = raw["performance"]["targets"][0]
    window = target["default_window"]
    assert target["summaries"][window]["window"]["stage_count"] == 1
    raw["performance"]["performance_schema"] = 2
    target["summaries"][window]["window"]["stage_count"] = 2
    loaded = RunReport.model_validate(raw)
    assert loaded._stored_derived is False
    assert build_performance(loaded)["targets"][0]["summaries"][window]["window"]["stage_count"] == 1


def test_single_token_arrivals_have_no_grouping_detail_and_exclusions_name_reasons():
    one=record("one", timing_schema=1, output_tokens=3, completion_tokens=3,
        output_events=answer_events((100,1,1),(200,2,1),(400,3,1)))
    buffered=record("buffered", timing_schema=1, output_tokens=2, completion_tokens=2,
        output_events=answer_events((100,1,1),(100,1,1)))
    assert summary(report([one, buffered]))["metrics"]["itl"]["exclusion_reasons"] == {}
    record_client_reasons(buffered)
    assert buffered.missing_reasons["token_timing"] == "single_arrival"
    itl=summary(report([one, buffered]))["metrics"]["itl"]
    assert itl["value"] == 150 and itl["detail"] is None
    assert itl["grouping"] == {"arrivals": 3, "multi_token_arrivals": 0, "tokens_per_arrival_mean": 1}
    assert itl["exclusion_reasons"] == {"Every answer token arrived in one network read, leaving no interval to time.": 1}


def test_cli_kpi_line_reports_tokens_per_arrival_for_grouped_itl():
    from giraffe.performance import default_window_summaries
    r=record(timing_schema=1, output_tokens=6, completion_tokens=6,
        output_events=answer_events((100,1,1),(300,2,3),(500,3,2)))
    rows=dict(default_window_summaries(report([r]))[0].rows)
    assert rows["Inter-token latency (ITL)"] == "200 ms (about 2.0 tokens/arrival)"


def slow_report(gap):
    """A 2780 ms answer with ``gap`` ms between tokens, beside a 3,000-token answer of the same length."""
    slow=record("slow", end=2780, timing_schema=1, output_tokens=3, completion_tokens=3,
        output_events=answer_events((100,1,1),(100+gap,2,1),(100+2*gap,3,1)))
    return report([slow, record("fast", end=2780, output_tokens=3000, completion_tokens=3000)])


@pytest.mark.parametrize("gap,itl,tpot", [(850, "850 ms", "850 ms/token"), (999.6, "1 s", "1 s/token"),
                                          (1234.5, "1.23 s", "1.23 s/token")])
def test_cli_kpi_lines_choose_readable_units_without_exponents(gap, itl, tpot):
    from giraffe.performance import default_window_summaries
    rows=dict(default_window_summaries(slow_report(gap))[0].rows)
    assert rows == {"Completed request throughput": "0.719 req/s",
        "Output token throughput (all requests)": "1,080 tok/s", "Response latency": "2.78 s",
        "Time per output token (TPOT)": tpot, "Inter-token latency (ITL)": itl}


def test_readable_cli_units_leave_the_saved_metric_in_milliseconds():
    metric=summary(slow_report(850))["metrics"]["response_latency"]
    assert (metric["value"], metric["unit"]) == (2780, "ms")


def test_sessions_and_qualified_load_evidence_are_bound_instead_of_placeholder_rows():
    from giraffe.models import CheckResult
    r=record()
    r.scenario="session_live"
    r.condition_id="session_live"
    session=report([r],checks=[CheckResult(id="sessions",target="t",title="Sessions",summary="Measured",status="inconclusive",
        metrics={"conversation_performance":{"planned_conversations":2,"started_conversations":2,"completed_conversations":1,
            "users_with_measured_generation":1,"users":[{"session_id":"a","generation_tokens_per_second_mean":10}],
            "turns":[{"turn":1,"p50_ms":100,"first_output_p50_ms":50,"generation_tokens_per_second_mean":10}]}})])
    metrics=summary(session)["metrics"]
    assert metrics["conversation_completion"]["value"] == .5
    assert metrics["turn_latency"]["value"][0]["p50_ms"] == 100
    assert metrics["user_fairness"]["state"] == "estimated"
    r.scenario="load_primary_combo_short_short_c1"
    r.condition_id=r.scenario
    r.load_point={"point_id":r.scenario,"role":"request","shape":"short_short"}
    loaded=report([r], config={"targets": [{"name": "t"}], "load_test": {"pass_criteria": {"max_completion_ms": 1000}}}, checks=[CheckResult(id="load",target="t",title="Load test",summary="Qualified",status="pass",
        metrics={"points":[{"id":r.scenario,"status":"pass","pattern":"constant","rate":1,"observation_seconds":1,
            "groups":[{"shape":"short_short","status":"pass","correct_work_meeting_limits":1,
                       "timing_quality":{"status":"qualified"},"client_mean_inflight":1}]}]})])
    metrics=summary(loaded)["metrics"]
    assert metrics["goodput"]["value"] == 1
    assert metrics["highest_acceptable_rate"]["value"] == 1
    assert metrics["workload_occupancy"]["value"][0]["shape"] == "short_short"
    assert metrics["latency_attainment"]["value"]


def test_partial_failed_and_reasoning_only_event_evidence_remains_observed():
    a=record("failed",timing_schema=1,first_token_ms=25,first_reasoning_ms=25,reasoning_read_timestamps_ms=[25,50],
        first_output_ms=100,answer_read_timestamps_ms=[100,150])
    a.status="failed"
    a.valid=False
    b=record("truncated",timing_schema=1,first_token_ms=50,read_timestamps_truncated=True,output_events_truncated=True)
    result=summary(report([a,b]))
    assert result["metrics"]["client_ttft"]["value"] == 37.5
    assert result["metrics"]["first_reasoning"]["value"] == 25
    assert result["distributions"]["answer_read_gap"]["value"]["median"] == 50
    assert result["event_evidence"]["truncated_requests"] == 1
    assert result["metrics"]["tpot_direct"]["value"] is None


def test_completion_interference_is_not_relabelled_decode_slowdown():
    from giraffe.models import CheckResult
    r=record()
    r.load_point={"point_id":"point","role":"short_stream","phase":"probe"}
    value=report([r],checks=[CheckResult(id="load",target="t",title="Load",summary="Compared",status="pass",
        metrics={"points":[{"id":"point","interference":{"comparison_metric":"short-answer completion time","slowdown":1.25}}]})])
    metrics=summary(value)["metrics"]
    assert metrics["decode_interference"]["value"] is None
    assert metrics["response_interference"]["value"] == [1.25]


def test_empty_and_larger_than_thousand_runs_keep_missing_distinct_from_zero():
    empty=summary(report([]))
    assert empty["metrics"]["attempted"]["value"] == 0
    assert empty["metrics"]["request_throughput"]["value"] is None
    assert empty["metrics"]["response_latency"]["value"] is None
    large=report([record(str(i),start=i,end=i+1000) for i in range(2001)])
    data=summary(large)
    series = large.performance["targets"][0]["request_series"]
    assert len(series) == 2001
    assert len(data["request_row_indices"]) == 2001
    assert series[-1]["number"] == 2001
    assert data["metrics"]["peak_concurrency"]["value"] == 1000
    assert sum(b["count"] for b in data["completion_buckets"]["buckets"]) == 2001


def test_baseline_rows_reuse_comparable_results_and_preserve_no_baseline_states():
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import make_report
    compared=compare_baseline(make_report(latency=200),make_report("baseline"))
    rows=summary(compared)["metrics"]
    assert rows["baseline_timing"]["state"] == "measured"
    assert rows["baseline_quality"]["state"] == "measured"
    assert rows["baseline_capacity"]["value"] is None


@pytest.mark.parametrize("baseline_hits", [14, 0], ids=["matched-cache-share", "changed-cache-share"])
def test_schema_6_summary_restores_cache_split_baseline_timing(baseline_hits):
    from giraffe.reporting import compare_baseline
    from tests.test_baseline_cache_split import SPLIT, cache_report

    compared = compare_baseline(cache_report(uncached_ms=200), cache_report("baseline", cached=baseline_hits))
    raw = compared.model_dump(mode="json")
    raw["performance"]["performance_schema"] = 6
    target = raw["performance"]["targets"][0]
    stored = target["summaries"][target["default_window"]]["metrics"]["baseline_timing"]
    for field in ("value", "evidence"):
        stored[field] = [row for row in stored[field] if row["metric"] not in SPLIT]
    stored["sample_count"] = len(stored["value"])

    loaded = RunReport.model_validate_json(json.dumps(raw))
    timing = summary(loaded)["metrics"]["baseline_timing"]
    evidence = {row["metric"]: row for row in timing["evidence"]}
    assert SPLIT <= evidence.keys()
    uncached = evidence["first_output_uncached_ms"]
    assert (uncached["baseline"], uncached["current"]) == (100, 200)

    qualified = {row["metric"]: row["status"] for row in timing["value"] if row["metric"] in SPLIT}
    if baseline_hits:
        assert qualified == {"first_output_uncached_ms": "fail", "first_output_cached_ms": "pass"}
    else:
        assert uncached["status"] == "inconclusive"
        assert qualified == {}


@pytest.mark.parametrize("stored_without_point_id", [False, True])
def test_load_window_baseline_rows_match_point_shape_and_role(stored_without_point_id):
    from giraffe.reporting import compare_baseline
    from tests.test_load_test_baseline import arrival_report

    current = arrival_report(("short_short", "short_long"), concurrent=True, count=16)
    compared = compare_baseline(current, current.model_copy(deep=True))
    entry = compared.baseline["targets"][0]
    for row in entry["comparisons"]:
        if stored_without_point_id:
            row["load_point"].pop("point_id", None)
        else:
            assert row["load_point"]["point_id"] == row["scenario"].rsplit(".", 1)[0]
    measured = next(row for row in entry["comparisons"] if row["metric"] == "latency_ms")
    entry["comparisons"].append({**measured, "load_point": {**measured["load_point"], "phase": "probe"}})
    entry["comparisons"].append({**measured, "load_point": {**measured["load_point"], "role": "probe"}})
    entry["comparisons"].append({**measured, "load_point": {**measured["load_point"], "shape": "unrelated"}})
    data = build_performance(compared)["targets"][0]
    rows = data["summaries"][data["default_window"]]["metrics"]

    for metric, expected in (("baseline_timing", 4), ("baseline_throughput", 2), ("baseline_quality", 6)):
        assert rows[metric]["state"] == "measured"
        assert len(rows[metric]["value"]) == expected
        assert {row["load_point"]["shape"] for row in rows[metric]["value"]} == {"short_long"}
        assert not any(row["load_point"].get("phase") or row["load_point"].get("role") == "probe"
                       for row in rows[metric]["value"])


def test_performance_summary_includes_failing_p95_baseline_rows():
    from giraffe.reporting import compare_baseline
    from tests.test_load_test_baseline import arrival_report

    baseline = arrival_report(concurrent=True, count=60)
    current = arrival_report(concurrent=True, count=60)
    for point in current.checks[0].metrics["points"]:
        records = [record for record in current.requests if record.scenario == point["id"]]
        for record in records[-9:]:
            record.elapsed_ms = 100
            record.arrival_elapsed_ms = 100

    compared = compare_baseline(current, baseline)
    data = build_performance(compared)["targets"][0]
    rows = data["summaries"][data["default_window"]]["metrics"]["baseline_timing"]["value"]

    assert any(row["metric"] == "latency_p95_ms" and row["status"] == "fail" for row in rows)


def test_load_window_capacity_uses_established_changes_even_when_neutral():
    from giraffe.reporting import compare_baseline
    from tests.test_load_test_baseline import arrival_report

    current = arrival_report(concurrent=True, count=16)
    compared = compare_baseline(current, current.model_copy(deep=True))
    points = compared.baseline["targets"][0]["load_test"]["points"]
    points[1].update(acceptance_change="unchanged_not_accepted", status="inconclusive")
    points.append({**points[0], "acceptance_change": "accepted_baseline_not_established", "status": "pass"})
    data = build_performance(compared)["targets"][0]
    rows = data["summaries"][data["default_window"]]["metrics"]

    assert rows["baseline_capacity"]["state"] == "measured"
    assert [row["acceptance_change"] for row in rows["baseline_capacity"]["value"]] == [
        "unchanged_accepted", "unchanged_not_accepted"]


@pytest.mark.parametrize('status', ['pass', 'fail', 'inconclusive'])
def test_historical_load_capacity_preserves_recorded_status_after_reload(status):
    from giraffe.reporting import compare_baseline
    from tests.test_load_test_baseline import concurrent_report

    current = concurrent_report()
    compared = compare_baseline(current, current.model_copy(deep=True))
    points = compared.baseline['targets'][0]['load_test']['points']
    for point in points:
        point.pop('acceptance_change')
        point['status'] = status
    # Historical reports predate persisted derived performance and conditions.
    raw = compared.model_dump(mode='json', exclude={'performance', 'conditions'})
    reloaded = RunReport.model_validate(raw)
    recorded = json.dumps(reloaded.baseline, sort_keys=True)

    data = build_performance(reloaded)['targets'][0]
    capacity = data['summaries'][data['default_window']]['metrics']['baseline_capacity']

    established = status in {'pass', 'fail'}
    assert capacity['state'] == ('measured' if established else 'insufficient_evidence')
    assert capacity['sample_count'] == (2 if established else 0)
    assert capacity['value'] == (points if established else None)
    assert json.dumps(reloaded.baseline, sort_keys=True) == recorded


@pytest.mark.parametrize('change', [None, 'unknown', 'work_changed', 'not_established'])
@pytest.mark.parametrize('status', ['pass', 'fail'])
def test_current_load_capacity_does_not_fall_back_to_status_for_unqualified_change(change, status):
    from giraffe.reporting import compare_baseline
    from tests.test_load_test_baseline import concurrent_report

    current = concurrent_report()
    compared = compare_baseline(current, current.model_copy(deep=True))
    for point in compared.baseline['targets'][0]['load_test']['points']:
        point.update(acceptance_change=change, status=status)

    data = build_performance(compared)['targets'][0]
    capacity = data['summaries'][data['default_window']]['metrics']['baseline_capacity']

    assert capacity['state'] == 'insufficient_evidence'
    assert capacity['sample_count'] == 0 and capacity['value'] is None


def test_missing_completion_clock_does_not_inflate_token_rate():
    a=record("clocked",output_tokens=10,input_tokens=10,completion_tokens=10)
    b=record("unclocked",output_tokens=100,input_tokens=100,completion_tokens=100)
    b.completed_ms=None
    data=summary(report([a,b]))["metrics"]
    assert data["answer_tokens"]["value"] == 110
    assert data["output_throughput"]["value"] == 10
    assert data["output_throughput"]["partial"]
    assert data["total_throughput"]["value"] == 20


@pytest.mark.parametrize("scored,limit,correct,expected", [
    (0, None, 0, None), (0, 1000, 0, None), (16, None, 16, None),
    (16, 1000, 0, 0), (16, 1000, 16, 8), (8, 1000, 8, 4), (16, "missing", 16, None),
])
def test_goodput_requires_scoring_and_latency_limits_without_losing_measured_zero(scored, limit, correct, expected):
    from giraffe.models import CheckResult

    records = [record(str(i), score=(i < correct) if i < scored else None,
                      load_point={"point_id": "load", "shape": "short_short"}) for i in range(16)]
    group = {"shape": "short_short", "valid": 16, "scored": scored, "unscored": 16-scored,
             "correct_work_meeting_limits": correct, "timing_quality": {"status": "qualified"}}
    value = report(records, checks=[CheckResult(id="load", target="t", title="Load", status="inconclusive",
        summary="Measured", metrics={"points": [{"id": "load", "source": "primary", "observation_seconds": 2,
            "groups": [group]}]})])
    if limit != "missing":
        value.manifest["config"]["load_test"] = {"pass_criteria": {
            "max_first_answer_ms": None, "max_completion_ms": limit}}
    data = build_performance(value)["targets"][0]
    metric = data["summaries"][data["default_window"]]["metrics"]["goodput"]
    assert metric["value"] == expected
    assert metric["state"] == ("measured" if expected is not None else
                               "not_collected" if not scored or limit in (None, "missing") else "insufficient_evidence")
    assert metric["sample_count"] == (0 if expected is None else 1)
    assert metric["eligible_count"] == 1
    assert metric["sample_unit"] == "load points"
    assert metric["request_coverage"] == {"sample": scored, "eligible": 16, "missing": 16-scored}
    assert f"{scored} / 16 scored valid requests" in metric["display_note"]
    if not scored:
        assert "no expected answer or scorer" in metric["reason"].lower()
    if scored and limit in (None, "missing"):
        assert "limit" in metric["reason"].lower()
    if 0 < scored < 16:
        assert metric["label"] == "Scored-subset correct goodput"
        assert metric["scored_subset"]
    # Raw workload accounting remains a count of demonstrated successes.
    assert group["correct_work_meeting_limits"] == correct


@pytest.mark.parametrize("probe_only", [False, True])
def test_probe_measurement_scope_and_default_window(probe_only):
    probe = record("probe").model_copy(update={"scenario": "performance_evidence_probe", "check_ids": []})
    failed = [record(scenario).model_copy(update={"scenario": scenario, "check_ids": [],
              "status": "failed", "http_status": 500, "valid": False}) for scenario in ("initial", "warm")]
    target = report([probe] if probe_only else [*failed, probe]).performance["targets"][0]
    if probe_only:
        assert target["default_window"] == "full:performance_evidence_probe"
    else:
        assert target["default_window"] == "full:initial"
    scopes = {row["id"]: row["measurement_scope"] for row in target["cohorts"]}
    assert scopes["performance_evidence_probe"] is False
    if not probe_only:
        assert scopes["initial"] is scopes["warm"] is True


def test_mixed_probe_cohort_is_in_measurement_scope():
    records = [record(scenario).model_copy(update={"scenario": scenario, "check_ids": [], "condition_id": "shared"})
               for scenario in ("initial", "performance_evidence_probe")]
    target = report(records).performance["targets"][0]
    assert len(target["cohorts"]) == 1
    assert target["cohorts"][0]["measurement_scope"] is True


def test_window_summary_exposes_shared_precondition_without_dropping_row_copy():
    failed = record('failed')
    failed = failed.model_copy(update={'status': 'failed', 'valid': False, 'http_status': 503})
    record_client_reasons(failed)
    assert failed.missing_reasons['outcome'] == 'http_error_status'
    value = report([failed], config={'targets': [{'name': 't'}], 'checks': ['generation']})
    window = summary(value)
    note = window['availability']
    assert note['cause'] == 'data_missing'
    assert '1/1' in note['reason'] and 'failed' in note['reason'] and 'HTTP 503' in note['reason']
    assert 'Fix the failing requests' in note['action']
    for key in ('input_tokens', 'cached_tokens', 'itl'):
        row = window['metrics'][key]
        assert {field: row[field] for field in ('cause', 'reason', 'action')} == note
    assert summary(report([record(stream=True, timing_schema=1)]))['availability'] is None


OUTCOME_COUNT_ROWS = ("completed", "failed", "timed_out", "cancelled", "reasoning_budget_exhausted",
                      "intentional_stop", "not_dispatched", "rate_limited")


@pytest.mark.parametrize("stopped,row", [
    ({"status": "cancelled", "valid": False, "intentional": True}, "intentional_stop"),
    ({"status": "failed", "valid": False, "not_dispatched": True}, "not_dispatched"),
])
def test_outcome_rows_account_for_deliberate_stops_and_preparation_failures(stopped, row):
    data = summary(report([record("ok"), record("stop", 100, 600).model_copy(update=stopped)]))
    metrics, section = data["metrics"], data["sections"]["outcomes"]
    assert metrics["attempted"]["value"] == 2 and metrics["completed"]["value"] == 1
    assert metrics[row]["value"] == 1 and metrics["cancelled"]["value"] == 0
    assert {"intentional_stop", "not_dispatched"} <= {item["id"] for item in section}
    assert sum(metrics[key]["value"] for key in OUTCOME_COUNT_ROWS) == metrics["attempted"]["value"]
    assert metrics["error_rate"]["value"] == 0


def staged(records, transitions):
    return report(records, observations={"targets": {"t": {"schedule_transitions": transitions}}})


def test_back_to_back_stages_each_end_at_their_own_drain():
    # Issue 195: a stage is its own dispatches measured through its own drain;
    # the next stage never counts them and there is no separate Drain window.
    value = staged([load_record("a", start=0, end=2500), load_record("b", start=500, end=1500),
                    load_record("c", start=3000, end=5500, level=2), load_record("d", start=3500, end=3900, level=2)], [
        dict(stage_id=point(1), kind="concurrency", label="C1", start_ms=0, end_ms=1000, intended_concurrency=1),
        dict(stage_id=point(1)+".drain", kind="drain", start_ms=1000, end_ms=3000, intended_concurrency=0),
        dict(stage_id=point(2), kind="concurrency", label="C2", start_ms=3000, end_ms=4000, intended_concurrency=2),
        dict(stage_id=point(2)+".drain", kind="drain", start_ms=4000, end_ms=6000, intended_concurrency=0)])
    stages = [w for w in value.performance["targets"][0]["windows"] if w["kind"] == "stage"]
    assert [(w["id"], w["label"], w["end_ms"]) for w in stages] == [(f"stage:0:{LOAD_COHORT}", "C1", 3000), (f"stage:2:{LOAD_COHORT}", "C2", 6000)]
    assert [w["sending_end_ms"] for w in stages] == [1000, 4000]
    assert "Drain" not in "".join(w["selection_label"] + w["description"] for w in stages)
    assert stages[1]["description"] == "C2 · 1.00 s sending + 2.00 s drain · 2 requests"
    for window, ids in zip(stages, ({"a", "b"}, {"c", "d"}), strict=True):
        result = summary(value, window=window["id"])
        assert {value.requests[index].id for index in result["request_row_indices"]} == ids
        assert result["metrics"]["request_throughput"]["value"] == pytest.approx(2/3)


@pytest.mark.parametrize("late_finish", [9990, 10010])
def test_stage_rates_do_not_depend_on_which_side_of_the_cutoff_a_request_finishes(late_finish):
    # Issue 195: 15 long requests, 4 or 5 of them finished before sending stopped.
    # Identical work must read the same throughput, and latency covers all 15 requests.
    # A 16th request sent in the stage and cancelled at the drain deadline never
    # completes: it is the stage's work (attempted) but adds no throughput.
    finishes = [2000, 3000, 4000, 5000, late_finish, *(11000 + index*500 for index in range(10))]
    cancelled = load_record("r15", start=9600, end=20000, level=2).model_copy(update={"status": "cancelled", "valid": False, "completed_ms": None})
    value = staged([*(load_record(f"r{index:02}", start=index*600, end=finish, level=2, output_tokens=512, input_tokens=64,
                                  completion_tokens=512) for index, finish in enumerate(finishes)), cancelled], [
        dict(stage_id=point(2), kind="concurrency", label="C2", start_ms=0, end_ms=10000, intended_concurrency=2),
        dict(stage_id=point(2)+".drain", kind="drain", start_ms=10000, end_ms=20000, intended_concurrency=0)])
    metrics = summary(value, window=f"stage:0:{LOAD_COHORT}")["metrics"]
    assert metrics["attempted"]["value"] == 16
    assert metrics["output_throughput"]["value"] == pytest.approx(15*512/20)
    assert metrics["request_throughput"]["value"] == pytest.approx(15/20)
    assert metrics["dispatch_rate"]["value"] == pytest.approx(16/10)
    assert metrics["response_latency"]["sample_count"] == 15


def test_stage_keeps_requests_it_admitted_that_reached_transport_at_or_after_its_cutoff():
    # Issue 195 review: transport dispatch follows local preparation, so a request
    # the scheduler admitted while sending can be dispatched at or after the
    # sending end. It is still the stage's work; one never sent stays counted as
    # attempted but not dispatched, as in the Load table group.
    unsent = load_record("e", start=0, end=0).model_copy(update={
        "dispatch_ms": None, "completed_ms": None, "status": "failed", "valid": False, "not_dispatched": True})
    value = staged([load_record("a", start=0, end=400, output_tokens=32),
                    load_record("b", start=400, end=900, output_tokens=32),
                    load_record("c", start=1000, end=1500, output_tokens=32),
                    load_record("d", start=1200, end=2000, output_tokens=32), unsent], [
        dict(stage_id=point(1), kind="concurrency", label="C1", start_ms=0, end_ms=1000, intended_concurrency=1),
        dict(stage_id=point(1)+".drain", kind="drain", start_ms=1000, end_ms=3000, intended_concurrency=0)])
    stage, = [w for w in value.performance["targets"][0]["windows"] if w["kind"] == "stage"]
    result = summary(value, window=stage["id"])
    metrics = result["metrics"]
    assert {value.requests[index].id for index in result["request_row_indices"]} == {"a", "b", "c", "d", "e"}
    assert (metrics["attempted"]["value"], metrics["completed"]["value"], metrics["not_dispatched"]["value"]) == (5, 4, 1)
    assert metrics["answer_tokens"]["value"] == 128
    assert metrics["output_throughput"]["value"] == pytest.approx(128/3)
    assert metrics["dispatch_rate"]["value"] == pytest.approx(4/1)
    assert (stage["request_count"], stage["dispatch_count"], stage["completion_count"]) == (
        metrics["attempted"]["value"], metrics["dispatch_rate"]["sample_count"], metrics["request_throughput"]["sample_count"])


def test_stage_whose_requests_all_reached_transport_during_drain_stays_selectable():
    # A burst offered before the cutoff can reach transport only during drain.
    value = staged([load_record("a", start=1100, end=1600, pattern="bursts", output_tokens=8),
                    load_record("b", start=1200, end=1800, pattern="bursts", output_tokens=8)], [
        dict(stage_id=point(pattern="bursts"), kind="arrival_rate", pattern="bursts", start_ms=0, end_ms=1000),
        dict(stage_id=point(pattern="bursts")+".drain", kind="drain", start_ms=1000, end_ms=2000)])
    stage, = [w for w in value.performance["targets"][0]["windows"] if w["kind"] == "stage"]
    assert (stage["request_count"], stage["dispatch_count"], stage["completion_count"]) == (2, 2, 2)
    metrics = summary(value, window=stage["id"])["metrics"]
    assert (metrics["attempted"]["value"], metrics["completed"]["value"]) == (2, 2)
    assert metrics["request_throughput"]["value"] == pytest.approx(2/2)


def test_overlapping_stage_throughput_per_in_flight_uses_its_own_occupancy():
    # Issue 195 review: C16 follows C32, whose requests are still in flight. The
    # numerator is C16's own throughput, so the ratio divides by C16's own
    # occupancy; the workload-wide concurrency remains context.
    value = synthetic_report_1000()
    windows = build_performance(value)["targets"][0]["windows"]
    stage = [w for w in windows if w["kind"] == "stage" and w["stage_id"] == "synthetic_stage_2"][0]
    result = build_performance(value, window=stage["id"])["targets"][0]["summaries"][stage["id"]]
    metrics = result["metrics"]
    own = [r for r in value.requests if r.scenario == "synthetic_stage_2"]
    workload = concurrency_series(value.requests, stage["start_ms"], stage["end_ms"])["average"]
    stage_average = concurrency_series(own, stage["start_ms"], stage["end_ms"])["average"]
    assert workload > stage_average
    # Shown Average concurrency covers sending only, as the Load table's in-flight;
    # the chart keeps the whole stage window.
    sending = concurrency_series(value.requests, stage["start_ms"], stage["sending_end_ms"])["average"]
    assert metrics["average_concurrency"]["value"] == pytest.approx(sending)
    assert result["actual_concurrency"]["average"] == pytest.approx(workload)
    for prefix in ("output", "total"):
        assert metrics[prefix+"_per_in_flight"]["value"] == pytest.approx(metrics[prefix+"_throughput"]["value"] / stage_average)
    assert metrics["output_per_in_flight"]["value"] == pytest.approx(30.37, abs=0.01)
