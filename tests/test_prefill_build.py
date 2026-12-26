"""Dedicated Prefill rates match exact, independently observed server builds."""

import pytest

from giraffe.models import PrefillBuildEvidence, RequestRecord, RunReport
from giraffe.reporting import compare_baseline
from giraffe.runner import run_suite
from tests.fake_endpoint import FakeEndpoint
from tests.sim_endpoint import SimEndpoint
from tests.test_prefill import LLAMACPP, check, config, lengths, plan, runs
from tests.test_prefill_comparison import rates, set_prefill_nonces
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.mark.parametrize("candidate", ["b13304-123456789", "b13304-12345678a"])
def test_future_builds_are_measured_and_exactly_matched_after_roundtrip(monkeypatch, candidate):
    baseline = "b13304-123456789"
    settings = {"input_tokens": [1024]}
    set_prefill_nonces(monkeypatch)
    first, second = runs(
        monkeypatch,
        plan(timings={**LLAMACPP, "build": baseline}, settings=settings),
        plan(timings={**LLAMACPP, "build": candidate}, settings=settings),
    )
    for report in (first, second):
        assert check(report, "prefill").status == "pass"
    restored = [RunReport.model_validate_json(report.model_dump_json()) for report in (first, second)]
    row = rates(compare_baseline(restored[1], restored[0]))[1024]
    if candidate == baseline:
        assert row["matched"] == 3
        assert row["tokens_per_second"]["delta"] == pytest.approx(0)
    else:
        assert row["matched"] == 0
        assert row["tokens_per_second"] is None
        assert row["exclusions"] == {"prefill_build_differs": 3}


@pytest.mark.parametrize("metadata,qualified", [
    ({}, True),
    ({"system_fingerprint": "b13269-467be7e23"}, True),
    ({"system_fingerprint": "b13269-467be7e24"}, False),
    ({"system_fingerprint": ""}, False),
    ({"system_fingerprint": None}, False),
    ({"system_fingerprint": 13269}, False),
    ({"system_fingerprint": ["b13269-467be7e23"]}, False),
])
@pytest.mark.parametrize("position", ["initial_completion_metadata", "completion_metadata"])
def test_dedicated_stream_distinguishes_absent_and_invalid_build_markers(monkeypatch, metadata, qualified, position):
    async def replay():
        with SimEndpoint(timings=LLAMACPP, **{position: metadata}) as endpoint:
            return await run_suite(config(endpoint, checks=["first_output", "prefill"],
                                          prefill={"input_tokens": [1024], "cold_repeats": 3}))

    report = run_virtual(monkeypatch, replay(), exporter=True)
    assert check(report, "first_output").status == "pass"
    assert check(report, "prefill").status == ("pass" if qualified else "inconclusive")
    assert lengths(report)[1024]["conditions"]["cold"]["n"] == (3 if qualified else 0)
    cold_records = [record for record in report.requests if record.scenario == "prefill_cold_1024"]
    assert len(cold_records) == 3
    assert all(record.valid and (record.prefill_build_sha256 is not None) == qualified for record in cold_records)
    ordinary = {record.id: record for record in report.requests}
    for record_id in check(report, "first_output").evidence_ids:
        record = ordinary[record_id]
        if metadata.get("system_fingerprint") != "b13269-467be7e24":
            assert set(record.prefill.measurements()) == {
                "source", "scope", "duration_ms", "processed_tokens", "cached_tokens",
            }
        assert record.prefill_build is None and record.prefill_build_sha256 is None
        assert "prefill_build" not in record.model_fields_set
        assert "prefill_build_sha256" not in record.model_fields_set


def test_stream_without_any_build_marker_has_no_qualified_rate(monkeypatch):
    original = FakeEndpoint._prefill_timings

    def omit_build(endpoint, prompt):
        response = original(endpoint, prompt)
        response.pop("system_fingerprint")
        return response

    monkeypatch.setattr(FakeEndpoint, "_prefill_timings", omit_build)
    report, = runs(monkeypatch, plan(settings={"input_tokens": [1024]},
                                    target={"metrics_profile": "llamacpp"}))
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["excluded"] == {"no_engine_build": 3}
    assert cold["n"] == 0 and cold["first_output_n"] == 3


@pytest.mark.parametrize("fingerprint", [
    None, 13269, b"b1-abcdef0", "", "b0-abcdef0", "b01-abcdef0", "b-1-abcdef0", "b+1-abcdef0", "b١-abcdef0",
    "b1-abcdef", "b123-ABCDEFG", "b123-a1b2c3g", "b1-0000000", "fp_ollama",
    "b12345678901-1234567", "b1-" + "a" * 41, "b1-abcdef0\n", " b1-abcdef0", "b1-abcdef0 ",
])
def test_noncanonical_build_markers_do_not_supply_identity(fingerprint):
    assert PrefillBuildEvidence.from_fingerprint(fingerprint) is None


@pytest.mark.parametrize("fingerprint,number", [
    ("b1-abcdef0", 1),
    ("b123-abcdefabc", 123),
    ("b9999999999-" + "a" * 40, 9_999_999_999),
])
def test_canonical_build_markers_need_no_release_number_allowlist(fingerprint, number):
    evidence = PrefillBuildEvidence.from_fingerprint(fingerprint)
    assert evidence.number == number
    assert evidence.version == 1
    assert len(evidence.commit_sha256) == len(evidence.binding_sha256) == 64
    assert fingerprint not in evidence.model_dump_json()


@pytest.mark.parametrize("damage", [
    {"version": 2}, {"version": True}, {"version": None}, {"number": "13304"}, {"number": 13_305},
    {"commit_sha256": "a" * 64}, {"commit_sha256": "f" * 63}, {"commit_sha256": "F" * 64},
])
def test_invalid_saved_build_evidence_is_optional(damage, monkeypatch):
    report, = runs(monkeypatch, plan(timings={**LLAMACPP, "build": "b13304-123456789"},
                                    settings={"input_tokens": [1024]}))
    record = next(row for row in report.requests if row.scenario == "prefill_cold_1024")
    saved = record.model_dump(mode="json")
    changed = saved | {"prefill_build": saved["prefill_build"] | damage}
    restored = RequestRecord.model_validate(changed)
    assert restored.prefill == record.prefill
    assert restored.first_output_ms == record.first_output_ms
    assert restored.prefill_build is None and restored.prefill_build_sha256 is None
