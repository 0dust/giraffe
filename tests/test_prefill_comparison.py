"""Saved prefill rates describe complete sets of comparable cold prompts."""

import pytest

from giraffe import reporting
from giraffe.reporting import compare_baseline, comparison_target_for_display
from tests.fake_endpoint import FakeEndpoint, _Scenario
from tests.sim_endpoint import HOST, PORTS
from tests.test_prefill import LLAMACPP, OLLAMA, check, lengths, plan, runs

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def saved(report):
    return type(report).model_validate_json(report.model_dump_json())


def set_prefill_nonces(monkeypatch, count=12):
    # Keep cache evidence identical across runs while ensuring every independent
    # run uses fresh nonces. Distinct leading digits keep one slot's reuse stable.
    nonces = iter(f"{index % 6}{index:031d}" for index in range(count))
    monkeypatch.setattr("giraffe.prefill._nonce", lambda: next(nonces))


def measure(monkeypatch, *, mixed=False):
    set_prefill_nonces(monkeypatch)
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


@pytest.mark.parametrize("change", [
    "skipped", "executed", "unproven", "changed_max_tokens", "changed_timeout", "missing_projection",
    "unexpected_completion", "unexpected_measurement", "impossible_window", "uncalibrated_count",
    "later_prompt_exceeds",
])
def test_added_prefill_length_only_preserves_ordinary_comparisons_when_proven_unsent(monkeypatch, change):
    set_prefill_nonces(monkeypatch, count=15)
    if change == "later_prompt_exceeds":
        from giraffe import local_tokenizer

        prepare = local_tokenizer.prepare_messages

        async def prepare_with_longer_variant(*args, **kwargs):
            result = await prepare(*args, **kwargs)
            if result["target_tokens"] == 4096:
                result["input_counts"][-1] = 4097
            return result

        monkeypatch.setattr(local_tokenizer, "prepare_messages", prepare_with_longer_variant)
    window = {"executed": 8192, "later_prompt_exceeds": 4104}.get(change, 3000)
    options = {"checks": ["access", "serving", "first_output", "prefill"],
               "target": {"deployment": {"serving": {"context_limit": window}}}}
    old, current = runs(monkeypatch, plan(**options), plan(
        settings={"input_tokens": [1024, 2048, 4096], **({"max_tokens": 4} if change == "changed_max_tokens" else {})},
        **options,
    ))
    length_row = lengths(current)[4096]
    added = length_row["conditions"]
    if change == "executed":
        assert added["cold"]["n"] == 3
    else:
        assert added["cold"]["excluded"] == {"window_exceeded": 3}
    if change == "unproven":
        added["cache_hit"]["excluded"] = {"not_sent": 1}
    elif change == "unexpected_completion":
        condition = next(row for row in current.conditions if row["condition_id"] == "prefill_cold_4096")
        condition["completed"] = 3
    elif change == "unexpected_measurement":
        added["cold"].update(processed_tokens_median=2500, prompt_ms_median=200)
    elif change == "impossible_window":
        length_row["window"] = 65_536
    elif change == "uncalibrated_count":
        length_row["local_input_tokens"] = 5000
    elif change == "later_prompt_exceeds":
        assert length_row["local_input_tokens"] == 4096
        assert "Up to 4,097 input tokens" in added["cold"]["reason"]
    elif change == "changed_timeout":
        current.manifest["effective_checks"]["prefill"]["request_timeout_seconds"] = 4.0
    elif change == "missing_projection":
        current.manifest["fixture_pack"].pop("shared_workload_fixture_sha256")

    reference = compare_baseline(saved(old), saved(old)).baseline["targets"][0]
    compared = compare_baseline(saved(current), saved(old))
    target = compared.baseline["targets"][0]
    if change in {"skipped", "later_prompt_exceeds"}:
        assert target["status"] == reference["status"] == "pass"
        assert len(target["comparisons"]) == len(reference["comparisons"]) > 0
        assert len(target["request_timings"]) == len(reference["request_timings"]) > 0
        assert [rates(compared)[length]["matched"] for length in (1024, 2048)] == [3, 3]
    else:
        assert target["status"] == "inconclusive"
        assert all(row["status"] == "inconclusive" for row in target["comparisons"])
        assert "request_timings" not in target


def test_disjoint_fully_window_skipped_lengths_preserve_mixed_comparisons(monkeypatch):
    set_prefill_nonces(monkeypatch, count=6)
    options = {"checks": ["access", "serving", "first_output", "prefill"],
               "target": {"deployment": {"serving": {"context_limit": 3000}}}}
    old, current = runs(monkeypatch, plan(settings={"input_tokens": [4096]}, **options),
                        plan(settings={"input_tokens": [8192]}, **options))
    assert all(next(iter(lengths(report).values()))["conditions"]["cold"]["excluded"] == {"window_exceeded": 3}
               for report in (old, current))
    compared = compare_baseline(saved(current), saved(old))
    target = compared.baseline["targets"][0]
    assert target["status"] == "pass"
    assert target["comparisons"]
    assert target["request_timings"]
    assert all(row["tokens_per_second"] is None for row in rates(compared).values())


def test_prefill_projection_does_not_attest_an_unexplained_full_digest_mismatch(monkeypatch):
    old, current = measure(monkeypatch, mixed=True)
    current.manifest["fixture_pack"]["workload_fixture_sha256"] = "a" * 64
    assert (current.manifest["fixture_pack"]["shared_workload_fixture_sha256"]
            == old.manifest["fixture_pack"]["shared_workload_fixture_sha256"])
    target = compare_baseline(saved(current), old).baseline["targets"][0]
    assert target["status"] == "inconclusive"
    assert any(detail["code"] == "fixture_pack_differs" for detail in target["reason_details"])


@pytest.mark.parametrize("damage", ["hash", "order", "membership"])
def test_invalid_exact_repeat_withholds_only_later_dependent_comparisons(monkeypatch, damage):
    old, current = measure(monkeypatch)
    repeat = next(record for record in current.requests if record.scenario == "prefill_cache_hit_1024")
    if damage == "hash":
        repeat.request_hash = current.requests[cold_indices(current)[0]].request_hash
    elif damage == "order":
        repeat.workload["order"] = 1
    else:
        check(current, "prefill").evidence_ids.remove(repeat.id)
    compared = rates(compare_baseline(saved(current), old))
    assert compared[1024]["tokens_per_second"]["delta"] == pytest.approx(-10_000)
    assert compared[2048]["tokens_per_second"] is None
    assert compared[2048]["exclusions"] == {"endpoint_traffic_differs": 3}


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
    ("wrong_cache_summary", "prefill_evidence_invalid"),
    ("contradictory_exclusions", "prefill_evidence_invalid"),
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
    elif change == "wrong_cache_summary":
        lengths(current)[1024]["conditions"]["cold"].update(processed_tokens_median=1, cached_tokens_median=1053)
    elif change == "contradictory_exclusions":
        lengths(current)[1024]["conditions"]["cold"]["excluded"] = {"not_sent": 1}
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
    if change in {"source", "work", "definition", "id", "missing_member", "summary", "stale_median",
                  "wrong_cache_summary", "contradictory_exclusions"}:
        assert longer["tokens_per_second"]["delta"] == pytest.approx(-10_000)


def test_valid_measurements_from_distinct_builds_cannot_be_compared(monkeypatch):
    set_prefill_nonces(monkeypatch)
    old, current = runs(monkeypatch, plan(), plan(timings={**LLAMACPP, "build": "b12257-17701e48d"}))
    assert check(old, "prefill").status == check(current, "prefill").status == "pass"
    for row in rates(compare_baseline(saved(current), saved(old))).values():
        assert row["tokens_per_second"] is None
        assert row["exclusions"] == {"prefill_build_differs": 3}


def ollama_plan(version="0.40.17", target=None):
    return plan(timings={**OLLAMA, "version": version}, settings={"input_tokens": [1024]}, stream=True,
                target={"deployment": {"discovery": "ollama"}} if target is None else target)


CONFIGURED_ONLY = {"deployment": {"runtime": {"engine": "ollama", "version": "0.40.17"}}}
COLLECTOR_ONLY = {"deployment": {"collector_url": f"http://{HOST}:{PORTS[0]}/configuration"}}
STALE_COLLECTOR = {"deployment": {"discovery": "ollama", **COLLECTOR_ONLY["deployment"]}}


@pytest.mark.parametrize(("before", "after", "reason"), [
    (ollama_plan(), ollama_plan(), None),
    (ollama_plan(), ollama_plan("0.40.26"), "prefill_build_differs"),
    (ollama_plan(target={}), ollama_plan(target={}), "prefill_engine_version_unavailable"),
    (ollama_plan(target=CONFIGURED_ONLY), ollama_plan(target=CONFIGURED_ONLY), "prefill_engine_version_unavailable"),
    (ollama_plan(""), ollama_plan(""), "prefill_engine_version_unavailable"),
    (ollama_plan(target=COLLECTOR_ONLY), ollama_plan(target=COLLECTOR_ONLY), "prefill_engine_version_unavailable"),
    (ollama_plan(target=STALE_COLLECTOR), ollama_plan("0.40.26", target=STALE_COLLECTOR), "prefill_engine_version_unavailable"),
    (plan(settings={"input_tokens": [1024]}, stream=True), ollama_plan(target={}), "prefill_engine_version_unavailable"),
    (plan(settings={"input_tokens": [1024]}, stream=True), ollama_plan(), "prefill_build_differs"),
], ids=["same", "different", "unreported", "configured", "empty", "collector-only", "stale-collector",
        "llamacpp-unreported", "llamacpp-reported"])
def test_ollama_rates_compare_only_on_one_reported_version(monkeypatch, before, after, reason):
    original = _Scenario.get

    def with_collector(self, path):
        if path == "/configuration":
            yield from self._json(200, {"runtime": {"version": "0.40.17"}})
        else:
            yield from original(self, path)

    monkeypatch.setattr(_Scenario, "get", with_collector)
    set_prefill_nonces(monkeypatch, 6)
    old, current = runs(monkeypatch, before, after)
    assert all(lengths(report)[1024]["conditions"]["cold"]["n"] == 3 for report in (old, current))
    row = rates(compare_baseline(saved(current), saved(old)))[1024]
    assert row["exclusions"] == ({reason: 3} if reason else {})
    assert (row["tokens_per_second"] is None) is (reason is not None)


def fail_show_after_traffic(monkeypatch):
    """Fail the end-of-run /api/show, which discovery needs before it keeps the version."""
    original = _Scenario.post_other

    def post_other(self, path):
        if path == "/api/show" and self.endpoint.requests:
            yield from self._json(503, {"error": "unavailable"})
        else:
            yield from original(self, path)

    monkeypatch.setattr(_Scenario, "post_other", post_other)


@pytest.mark.parametrize("final_version", ["0.40.17", "0.40.26"])
@pytest.mark.parametrize("show_fails", [False, True])
def test_ollama_version_must_be_read_unchanged_at_the_end_of_the_run(monkeypatch, final_version, show_fails):
    original = _Scenario.get

    def upgraded_after_traffic(self, path):
        if path == "/api/version" and self.endpoint.requests:
            yield from self._json(200, {"version": final_version})
        else:
            yield from original(self, path)

    set_prefill_nonces(monkeypatch, 6)
    old, = runs(monkeypatch, ollama_plan())
    monkeypatch.setattr(_Scenario, "get", upgraded_after_traffic)
    if show_fails:
        fail_show_after_traffic(monkeypatch)
    current, = runs(monkeypatch, ollama_plan())
    row = rates(compare_baseline(saved(current), saved(old)))[1024]
    withheld = show_fails or final_version != "0.40.17"
    assert row["exclusions"] == ({"prefill_engine_version_unavailable": 3} if withheld else {})
    assert (row["tokens_per_second"] is None) is withheld


@pytest.mark.parametrize(("middle", "matched"), [
    ({}, 3), ({"runtime.version": {"reported": {"value": "0.40.26", "provenance": "runtime-reported"}}}, 0),
], ids=["failed", "different"])
def test_ollama_version_read_during_the_run_may_fail_but_not_differ(monkeypatch, middle, matched):
    set_prefill_nonces(monkeypatch, 6)
    old, current = runs(monkeypatch, ollama_plan(), ollama_plan())
    observation, = current.observations["targets"].values()
    observation["deployment_history"].insert(0, {"fields": middle})
    assert rates(compare_baseline(saved(current), saved(old)))[1024]["matched"] == matched


def test_identical_per_position_builds_do_not_make_a_mixed_build_cohort_comparable(monkeypatch):
    original = FakeEndpoint._prefill_timings

    def mixed_builds(self, prompt):
        result = original(self, prompt)
        if prompt.startswith(("Notes 0", "Notes 3")):
            result["system_fingerprint"] = "b12257-17701e48d"
        return result

    monkeypatch.setattr(FakeEndpoint, "_prefill_timings", mixed_builds)
    old, current = measure(monkeypatch)
    for report in (old, current):
        assert check(report, "prefill").status == "inconclusive"
        assert lengths(report)[1024]["conditions"]["cold"]["excluded"] == {"mixed_engine_builds": 3}
    for row in rates(compare_baseline(current, old)).values():
        assert row["tokens_per_second"] is None
        assert row["exclusions"] == {"prefill_build_differs": 3}


def test_persistence_order_does_not_change_measured_rate_comparison(monkeypatch):
    old, current = measure(monkeypatch)
    expected = rates(compare_baseline(current, old))
    current.requests.reverse()
    assert rates(compare_baseline(saved(current), old)) == expected


def test_duplicate_prior_unique_nonce_prevents_a_later_rate_match(monkeypatch):
    old, current = measure(monkeypatch)
    first, second, _ = cold_indices(current)
    current.requests[second].request_hash = current.requests[first].request_hash
    compared = rates(compare_baseline(saved(current), old))
    assert compared[1024]["exclusions"] == {"prefill_evidence_invalid": 3}
    assert compared[2048]["tokens_per_second"] is None
    assert compared[2048]["exclusions"] == {"endpoint_traffic_differs": 3}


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
