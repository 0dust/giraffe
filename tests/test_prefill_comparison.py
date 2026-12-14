"""Saved prefill rates describe complete sets of comparable cold prompts."""

import pytest

from giraffe import reporting
from giraffe.reporting import compare_baseline, comparison_target_for_display
from tests.test_prefill import LLAMACPP, check, lengths, plan, runs

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def saved(report):
    return type(report).model_validate_json(report.model_dump_json())


def measure(monkeypatch, *, mixed=False):
    # Keep cache evidence identical across runs while ensuring every independent
    # run uses fresh nonces. Distinct leading digits keep one slot's reuse stable.
    nonces = iter(f"{index % 6}{index:031d}" for index in range(12))
    monkeypatch.setattr("giraffe.prefill._nonce", lambda: next(nonces))
    options = {"checks": ["access", "serving", "first_output", "prefill"]} if mixed else {}
    old, current = runs(monkeypatch, plan(**options),
                        plan(timings={**LLAMACPP, "ms_per_token": 0.1}, **options))
    return saved(old), saved(current)


def rates(report):
    return {row["input_tokens"]: row for row in report.baseline["targets"][0]["prefill_rates"]}


def cold_indices(report, length=1024):
    return [index for index, record in enumerate(report.requests) if record.scenario == f"prefill_cold_{length}"]


def test_half_speed_is_descriptive_after_saved_run_roundtrip(monkeypatch):
    old, current = measure(monkeypatch)
    assert (check(current, "prefill").status, check(current, "prefill").required) == ("pass", False)
    assert lengths(current)[1024]["conditions"]["cold"]["n"] == 3
    assert all(current.requests[index].request_hash != old.requests[index].request_hash
               for index in cold_indices(current))
    comparison = compare_baseline(current, old)
    assert comparison.baseline["status"] == "inconclusive"
    assert comparison.overall == compare_baseline(old, old).overall
    target = comparison.baseline["targets"][0]
    assert target["comparisons"] == []
    message = "No pass/fail metrics were comparable. Prompt processing rates are reported separately."
    assert target["summary"] == check(comparison, "baseline").summary == message
    assert "request_timings" not in target
    for row in rates(comparison).values():
        assert (row["matched"], row["planned"], row["exclusions"]) == (3, 3, {})
        assert row["tokens_per_second"] == pytest.approx({
            "baseline": 20_000, "current": 10_000, "delta": -10_000,
        })


def test_mixed_ordinary_results_and_timings_ignore_prefill_availability(monkeypatch):
    old, current = measure(monkeypatch, mixed=True)
    original = reporting._request_traffic_comparison
    rebuilt = []

    def traffic(*args):
        rebuilt.append(args[-1])
        return original(*args)

    monkeypatch.setattr(reporting, "_request_traffic_comparison", traffic)
    comparison = compare_baseline(current, old)
    assert len(rebuilt) == 1
    available = comparison.baseline["targets"][0]
    assert available["comparisons"]
    assert available["request_timings"]
    assert "Prompt processing rates are reported separately." not in available["summary"]
    current.manifest.pop("prefill_workload_version")
    missing = compare_baseline(saved(current), old)
    missing_target = missing.baseline["targets"][0]
    assert missing.overall == comparison.overall
    assert missing.baseline["status"] == comparison.baseline["status"]
    assert missing_target["request_timings"] == available["request_timings"]
    assert missing_target["comparisons"] == available["comparisons"]
    assert rates(missing)[1024]["exclusions"] == {"prefill_definition_differs": 3}


@pytest.mark.parametrize(("change", "reason"), [
    ("source", "prefill_evidence_unavailable"),
    ("work", "request_work_differs"),
    ("definition", "prefill_definition_differs"),
    ("order", "prefill_evidence_invalid"),
    ("id", "prefill_evidence_invalid"),
    ("digest", "prefill_evidence_invalid"),
    ("missing_member", "prefill_evidence_invalid"),
    ("summary", "prefill_evidence_invalid"),
    ("stale_median", "prefill_evidence_invalid"),
    ("headers", "endpoint_traffic_differs"),
    ("missing_headers", "endpoint_traffic_unavailable"),
    ("overlap", "endpoint_traffic_differs"),
])
def test_unsound_comparison_withholds_the_delta(monkeypatch, change, reason):
    old, current = measure(monkeypatch)
    first, second, _ = cold_indices(current)
    record = current.requests[first]
    other = current.requests[second]
    if change == "source":
        record.prefill = record.prefill.model_copy(update={"source": "other"})
    elif change == "work":
        record.prefill = record.prefill.model_copy(update={"processed_tokens": record.prefill.processed_tokens + 1})
        record.input_tokens += 1
    elif change == "definition":
        record.workload["prefill_definition"] = "unknown"
    elif change == "order":
        record.workload["order"] = other.workload["order"]
    elif change == "id":
        record.id = other.id
    elif change == "digest":
        record.request_hash = other.request_hash
    elif change == "missing_member":
        check(current, "prefill").evidence_ids.remove(record.id)
    elif change == "summary":
        lengths(current)[1024]["conditions"]["cold"]["request_ids"] = {"invalid": record.id}
    elif change == "stale_median":
        lengths(current)[1024]["conditions"]["cold"]["median_tokens_per_second"] = 123
    elif change == "headers":
        current.manifest["config"]["targets"][0]["headers_env"] = {"X-Routing": "NEW_ROUTE"}
    elif change == "missing_headers":
        del current.manifest["config"]["targets"][0]["headers_env"]
    elif change == "overlap":
        record.completed_ms = other.dispatch_ms + 10
    comparison = compare_baseline(saved(current), old)
    shorter, longer = (rates(comparison)[length] for length in (1024, 2048))
    assert shorter["tokens_per_second"] is None
    assert shorter["exclusions"].get(reason)
    if change in {"source", "work", "definition", "id", "missing_member", "summary", "stale_median"}:
        assert longer["tokens_per_second"]["delta"] == pytest.approx(-10_000)


@pytest.mark.parametrize("change", ["missing_versions", "different_versions", "missing_timeouts"])
def test_comparison_requires_qualified_traffic_boundaries(monkeypatch, change):
    old, current = measure(monkeypatch)
    if change == "different_versions":
        current.manifest["timing_measurement_version"] += 1
    else:
        for report in (old, current):
            if change == "missing_versions":
                report.manifest.pop("timing_measurement_version")
            else:
                for index in cold_indices(report):
                    report.requests[index].request_timeout_seconds = None
    comparison = compare_baseline(saved(current), saved(old))
    assert rates(comparison)[1024]["tokens_per_second"] is None
    assert rates(comparison)[1024]["exclusions"] == {"endpoint_traffic_unavailable": 3}


def test_orphaned_prefill_records_stay_out_of_comparison_groups(monkeypatch):
    old, current = measure(monkeypatch)
    for report in (old, current):
        report.checks = [item for item in report.checks if item.id != "prefill"]
    comparison = compare_baseline(current, old)
    assert comparison.baseline["status"] == "inconclusive"
    assert comparison.baseline["targets"][0]["comparisons"] == []
    assert rates(comparison)[1024]["exclusions"] == {"prefill_evidence_unavailable": 3}


def test_prefill_comparison_projection_only_copies_public_values():
    row = {
        "input_tokens": 1024, "matched": 2, "planned": 3, "tokens_per_second": None,
        "exclusions": {"endpoint_traffic_differs": 1},
    }
    private = {
        **row, "header": "secret", "exclusions": {**row["exclusions"], "secret": 1},
        "tokens_per_second": {"baseline": 20, "current": 10, "delta": -10, "secret": "test"},
    }
    malformed = {**row, "input_tokens": 2048, "matched": 3, "tokens_per_second": private["tokens_per_second"]}
    result = comparison_target_for_display({"prefill_rates": [private, malformed]})
    assert result["prefill_rates"] == [row]
