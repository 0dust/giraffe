"""Performance explanations may cite only recorded codes or window facts."""
from typing import get_args

from giraffe.availability import CAUSES, LIMITS, REASONS, REQUEST_FIELDS, WindowFacts, explain_window
from giraffe.measurement_reasons import MeasurementField, MeasurementReason
from tests.test_performance import record, report, summary


def test_every_measurement_reason_has_a_sentence_and_an_action():
    assert set(REASONS) == {*get_args(MeasurementReason), "journal_not_retained"}
    assert {field for fields in REQUEST_FIELDS.values() for field in fields} | {"outcome"} == set(get_args(MeasurementField))
    for code, item in REASONS.items():
        assert item.cause in CAUSES
        assert item.reason and len(item.reason) <= LIMITS["reason"], code
        assert item.action and len(item.action) <= LIMITS["action"], code


def test_absent_codes_cannot_be_reconstructed_from_identical_leftovers():
    raw = record(stream=False, timing_schema=1, read_timestamps_truncated=True, answer_reads=0,
                 reasoning="private", first_token_reason="private", finish_reason="length",
                 workload={"token_evidence": {"logprobs": "rejected", "usage": "rejected"}})
    result = summary(report([raw]))
    for key in REQUEST_FIELDS:
        row = result["metrics"][key]
        if row["value"] is None:
            assert row["cause"] == "data_missing", key
            assert row["reason"] == "Not recorded for 1/1 requests.", key
            assert "private" not in str(row)
    assert result["metrics"]["itl"]["exclusion_reasons"] == {}


def test_mixed_codes_and_unknowns_count_the_actual_measurement_population():
    replies = [
        record("a", missing_reasons={"last_output_ms": "no_answer_text"}),
        record("b", missing_reasons={"last_output_ms": "read_timestamps_capped"}),
        record("c", missing_reasons={"last_output_ms": "no_answer_text"}),
        record("d"),
    ]
    timed_out = record("e", missing_reasons={"outcome": "timed_out"})
    timed_out.status, timed_out.valid = "timeout", False
    result = summary(report([*replies, timed_out]))
    reason = result["metrics"]["completion_tail"]["reason"]
    assert "2/4 — " + REASONS["no_answer_text"].reason in reason
    assert "1/4 — " + REASONS["read_timestamps_capped"].reason in reason
    assert "Not recorded for 1/4 requests." in reason
    assert "timed out" not in reason
    assert result["distributions"]["completion_tail"]["reason"] == reason
    first = result["metrics"]["first_useful_output"]["reason"]
    assert "1/5 — " + REASONS["timed_out"].reason in first
    assert "Not recorded for 4/5 requests." in first


def test_rate_uses_only_its_own_completions_and_no_cross_window_diagnosis():
    inside = record("a", missing_reasons={"output_tokens": "no_usage_counts"})
    outside = record("b", end=2000, missing_reasons={"output_tokens": "reasoning_unseparated"})
    records = [inside, outside]
    facts = WindowFacts(report(records), {"start_ms": 0, "end_ms": 1000}, records, records, [inside], [], 1, [inside])
    for rates, expected in (([inside], "1/1 — " + REASONS["no_usage_counts"].reason),
                            ([], "No valid completion was recorded inside the rate window.")):
        facts.rate_good = rates
        rows = {"output_throughput": {"value": None, "state": "not_measured"}}
        explain_window(rows, {}, facts)
        assert rows["output_throughput"]["reason"] == expected
    assert summary(report(records))["metrics"]["response_latency"]["value"] == 1500


def test_journal_gap_preserves_unconfigured_collectors_and_request_fields():
    observations = {"missing_reasons": {"serving_telemetry": "journal_not_retained",
                                        "client_timing_health": "journal_not_retained"}}
    rows = summary(report([record()], observations=observations))["metrics"]
    for key in ("server_ttft", "max_event_loop_delay", "delayed_intervals"):
        assert rows[key]["reason"] == REASONS["journal_not_retained"].reason
    assert rows["host_cpu"]["cause"] == "not_configured"
    assert rows["completion_tail"]["reason"] == "Not recorded for 1/1 requests."
