"""Prompt processing speed uses qualified timing for the prompts it actually sends."""

import json

import pytest
from pydantic import ValidationError

from giraffe import states
from giraffe.cli import load_report, main
from giraffe.conditions import condition_for
from giraffe.deployment import now, probe_context_windows
from giraffe.evidence import EvidenceWriter
from giraffe.models import PrefillBuildEvidence, RequestRecord, RunConfig, RunReport
from giraffe.planning import request_plan
from giraffe.prefill import DEFINITION_ID, prefill_rate, validated_condition_summary
from giraffe.reporting import write_report
from giraffe.runner import record_sink, run_suite
from giraffe.summary_model import build_run_summary
from giraffe.summary_text import extra_section
from tests.fake_endpoint import FakeEndpoint, _Scenario
from tests.sim_endpoint import SimEndpoint
from tests.test_workloads import check, config
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")
LLAMACPP = {"preamble": 30, "metrics": True}
OLLAMA = {"engine": "ollama", "preamble": 30, "overhead_ms": 4.3}
TIMING_FIELDS = {"source", "scope", "duration_ms", "processed_tokens", "cached_tokens"}


def runs(monkeypatch, *plans):
    """Run each (endpoint timings, prefill settings, target fields, run fields) against its own server."""
    async def scenario():
        reports = []
        for timings, settings, target, extra in plans:
            with SimEndpoint(timings=timings) as endpoint:
                values = config(endpoint, **{"checks": ["prefill"], **extra}, prefill=settings).model_dump(mode="json")
                values["targets"][0].update(target)
                reports.append(await run_suite(RunConfig.model_validate(values)))
        return reports

    return run_virtual(monkeypatch, scenario(), exporter=True)


def plan(timings=LLAMACPP, settings=None, target=None, **extra):
    return timings, {"input_tokens": [1024, 2048], "cold_repeats": 3, **(settings or {})}, target or {}, extra


def lengths(report):
    return {entry["requested_input_tokens"]: entry for entry in check(report, "prefill").metrics["prefill"]["lengths"]}


def terminal_lines(report):
    summary = build_run_summary(report)
    section = next(section for section in summary.sections if section.kind == "prefill")
    return extra_section(summary, section)


class FailingLongPrompts(SimEndpoint):
    """Answers HTTP 503 to the chosen long (2,048-token) prompts, in order of arrival."""

    def __init__(self, fail, **kwargs):
        self.fail, self.long_seen = fail, 0
        super().__init__(response_delay=self._choose, **kwargs)

    def _choose(self, payload):
        self.mode = "healthy"
        if len(payload["messages"][-1]["content"]) > 6000:
            self.long_seen += 1
            if mode := self.fail(self.long_seen):
                self.mode = mode if isinstance(mode, str) else "http_error"
        return 0


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("provider_rate", [None, 50_000])
def test_prompt_speed_comes_from_processed_tokens_and_duration(monkeypatch, stream, provider_rate):
    original = FakeEndpoint._prefill_timings

    def response_timings(self, prompt):
        response = original(self, prompt)
        if provider_rate is None:
            response["timings"].pop("prompt_per_second")
        else:
            response["timings"]["prompt_per_second"] = provider_rate
        return response

    monkeypatch.setattr(FakeEndpoint, "_prefill_timings", response_timings)
    report, = runs(monkeypatch, plan(stream=stream))
    result = check(report, "prefill")
    assert (result.status, result.required) == ("pass", False)
    records = [r for r in report.requests if "prefill" in r.check_ids]
    assert result.evidence_ids == [r.id for r in records]
    assert len(records) == 8
    assert {r.requested_input_tokens for r in records} == {1024, 2048}

    for length, entry in lengths(report).items():
        assert entry["local_input_tokens"] == length
        cold, hit = entry["conditions"]["cold"], entry["conditions"]["cache_hit"]
        assert (cold["state"], cold["n"], cold["planned"], cold["excluded"]) == ("measured", 3, 3, {})
        assert (hit["state"], hit["n"], hit["planned"], hit["excluded"]) == ("measured", 1, 1, {})
        assert cold["input_tokens_median"] == length + LLAMACPP["preamble"]
        assert 0 < cold["cached_tokens_median"] < cold["processed_tokens_median"]
        assert hit["processed_tokens_median"] == 1
        assert hit["cached_tokens_median"] == length + LLAMACPP["preamble"] - 1
        for condition, row in (("cold", cold), ("cache_hit", hit)):
            assert row["median_tokens_per_second"] == pytest.approx(20000)
            assert (row["source"], row["scope"]) == ("llamacpp.timings", "per_request")
            samples = [r for r in records if r.scenario == f"prefill_{condition}_{length}"]
            assert row["request_ids"] == [r.id for r in samples]
            for record in samples:
                evidence = record.model_dump(mode="json")["prefill"]
                assert set(evidence) == TIMING_FIELDS
                assert evidence["processed_tokens"] * 1000 / evidence["duration_ms"] == pytest.approx(20000)
    assert condition_for("prefill_cold_8192")["label"] == "Unique prompt · 8,192 tokens"
    assert condition_for("prefill_cache_hit_8192")["label"] == "Exact repeat · 8,192 tokens"
    assert condition_for("prefill_cache_hit_8192")["check"] == "prefill"


@pytest.mark.parametrize("stream", [True, False])
def test_mixed_run_keeps_ordinary_and_dedicated_timings_in_report_and_journal(monkeypatch, tmp_path, stream):
    async def replay(checks):
        with SimEndpoint(timings=LLAMACPP) as endpoint:
            selected = config(endpoint, checks=checks, stream=stream, retention="none",
                              **({"prefill": {"input_tokens": [1024], "cold_repeats": 3}} if "prefill" in checks else {}))
            report = await run_suite(selected)
            return report, endpoint.requests

    control, control_calls = run_virtual(monkeypatch, replay(["first_output"]), exporter=True)
    writer = EvidenceWriter(tmp_path, manifest={"config": {"retention": "none"}})
    token = record_sink.set(writer.record_finished)
    try:
        mixed, mixed_calls = run_virtual(monkeypatch, replay(["first_output", "prefill"]), exporter=True)
    finally:
        record_sink.reset(token)
        writer.close()

    assert check(mixed, "first_output").status == check(control, "first_output").status == "pass"
    assert mixed_calls[:len(control_calls)] == control_calls
    dedicated_calls = mixed_calls[len(control_calls):]
    assert len(dedicated_calls) == 4
    messages = [call["messages"] for call in dedicated_calls]
    assert len({m[-1]["content"] for m in messages[:-1]}) == 3
    assert messages[-1] == messages[-2]
    assert mixed.observations["request_counts"]["sent"] == len(mixed_calls)
    assert writer.dropped_count == 0

    journal_text = (tmp_path / "evidence.jsonl").read_text()
    journal = {row["record"]["id"]: row["record"] for line in journal_text.splitlines()
               if (row := json.loads(line))["type"] == "record"}
    saved_path = write_report(mixed, tmp_path)
    saved_text = saved_path.read_text()
    restored = load_report(saved_path)
    saved = {row["id"]: row for row in json.loads(saved_text)["requests"]}
    ordinary_ids = check(restored, "first_output").evidence_ids
    dedicated_ids = check(restored, "prefill").evidence_ids
    assert len(ordinary_ids) == len(check(control, "first_output").evidence_ids) > 0
    assert len(dedicated_ids) == len(dedicated_calls) and set(ordinary_ids).isdisjoint(dedicated_ids)
    assert journal.keys() == saved.keys() == {record.id for record in restored.requests}
    for record in restored.requests:
        if record.scenario in states.SETUP_PROBE_SCENARIOS:
            assert "prefill" not in saved[record.id] and "prefill" not in journal[record.id]
            continue
        evidence = record.prefill.measurements()
        assert evidence == saved[record.id]["prefill"] == journal[record.id]["prefill"]
        assert set(evidence) == TIMING_FIELDS
        assert (evidence["source"], evidence["scope"]) == ("llamacpp.timings", "per_request")
        assert evidence["duration_ms"] == pytest.approx(evidence["processed_tokens"] * .05)
        assert evidence["cached_tokens"] == record.cached_prompt_tokens
    expected_build = PrefillBuildEvidence.from_fingerprint("b13269-467be7e23")
    for record_id in dedicated_ids:
        assert (saved[record_id]["prefill_build_sha256"] == journal[record_id]["prefill_build_sha256"]
                == expected_build.binding_sha256)
        assert saved[record_id]["prefill_build"] == journal[record_id]["prefill_build"] == expected_build.model_dump()
    for record_id in ordinary_ids:
        assert {"prefill_build", "prefill_build_sha256"}.isdisjoint(saved[record_id])
        assert {"prefill_build", "prefill_build_sha256"}.isdisjoint(journal[record_id])
    assert "467be7e23" not in saved_text + journal_text
    assert check(restored, "prefill").metrics == check(mixed, "prefill").metrics


@pytest.mark.parametrize("timings, target", [
    (None, {}),
    (LLAMACPP, {"metrics_profile": "ollama", "deployment": {"runtime": {"engine": "llamacpp"}}}),
    ({**LLAMACPP, "build": "fp_ollama"}, {"metrics_profile": "llamacpp"}),
])
def test_missing_or_unqualified_timing_leaves_first_answers_usable(monkeypatch, timings, target):
    report, = runs(monkeypatch, plan(timings=timings, target=target, settings={"input_tokens": [1024]}))
    result = check(report, "prefill")
    assert (result.status, result.required) == ("inconclusive", False)
    assert report.overall != "fail"
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert (cold["state"], cold["n"], cold["planned"]) == ("unavailable", 0, 3)
    assert cold["median_tokens_per_second"] is None
    assert cold["excluded"] == {"no_engine_timing": 3}
    assert cold["first_output_n"] == 3 and cold["first_output_median_ms"] >= 0
    records = [r for r in report.requests if "prefill" in r.check_ids]
    assert len(records) == 4 and all(r.valid and r.prefill is None for r in records)


@pytest.mark.parametrize("stream", [True, False])
def test_conflicting_cache_counts_withhold_the_rate(monkeypatch, stream):
    # An otherwise valid llama.cpp timing says 0 cached, while usage says 20.
    async def replay():
        with SimEndpoint(first_token_delay=.05, completion_metadata={
            "system_fingerprint": "b13269-467be7e23",
            "timings": {"prompt_n": 1000, "cache_n": 0, "prompt_ms": 50},
            "usage": {"prompt_tokens": 1000, "completion_tokens": 1,
                      "prompt_tokens_details": {"cached_tokens": 20}},
        }) as endpoint:
            return await run_suite(config(endpoint, checks=["first_output", "prefill"], stream=stream,
                                          prefill={"input_tokens": [1024], "cold_repeats": 2}))

    report = run_virtual(monkeypatch, replay())
    assert check(report, "first_output").status == "pass"
    assert check(report, "prefill").status == "inconclusive"
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["n"] == 0 and cold["median_tokens_per_second"] is None
    assert cold["excluded"] == {"inconsistent_timing": 2}
    assert cold["first_output_n"] == cold["first_output_verified_n"] == 0
    samples = [r for r in report.requests if r.scenario == "prefill_cold_1024"]
    assert len(samples) == 2
    assert all(r.valid and r.first_output_ms is not None and r.cached_prompt_tokens == 20
               and r.prefill.cached_tokens == 0 and r.elapsed_ms >= r.prefill.duration_ms for r in samples)


@pytest.mark.parametrize(("duration_ms", "state"), [(100, "unavailable"), (3, "measured")])
def test_prefill_duration_cannot_extend_past_first_output(monkeypatch, duration_ms, state):
    async def replay():
        with SimEndpoint(first_token_delay=.005, chunk_delay=.150, completion_metadata={
            "system_fingerprint": "b13269-467be7e23",
            "timings": {"prompt_n": 900, "cache_n": 0, "prompt_ms": duration_ms},
            "usage": {"prompt_tokens": 900, "completion_tokens": 1},
        }) as endpoint:
            return await run_suite(config(endpoint, checks=["prefill"], stream=True,
                                          prefill={"input_tokens": [1024], "cold_repeats": 2}))

    report = run_virtual(monkeypatch, replay())
    cold_records = [r for r in report.requests if r.scenario == "prefill_cold_1024"]
    assert len(cold_records) == 2
    for record in cold_records:
        assert record.first_output_ms == pytest.approx(5.5)
        assert record.elapsed_ms == pytest.approx(155.5)
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["first_output_median_ms"] == pytest.approx(5.5)
    assert cold["first_output_verified_n"] == 2
    assert cold["state"] == state
    if state == "measured":
        assert cold["median_tokens_per_second"] == pytest.approx(300000)
    else:
        assert cold["median_tokens_per_second"] is None
        assert cold["excluded"] == {"inconsistent_timing": 2}
        assert check(report, "prefill").status == "inconclusive"


@pytest.mark.parametrize(("counts", "usage", "answer_n", "verified"), [
    ({"cache_n": 900}, {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 0}}, 0, 0),
    ({"cache_n": 0}, {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 900}}, 0, 0),
    ({"cache_n": 900}, {"prompt_tokens_details": {"cached_tokens": 0}}, 0, 0),
    ({"prompt_n": 1100}, {"prompt_tokens": 1000}, 0, 0),
    ({"cache_n": 1100}, {"prompt_tokens": 1000}, 0, 0),
    ({}, {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 1100}}, 0, 0),
    ({"prompt_n": 900, "cache_n": 0}, {"prompt_tokens": 1000}, 0, 0),
    ({"prompt_n": 900}, {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 0}}, 0, 0),
    ({"cache_n": 0}, {"prompt_tokens": 1000}, 2, 2),
    ({"prompt_n": 1000}, {"prompt_tokens": 1000}, 2, 2),
    ({"prompt_n": 1000}, {"prompt_tokens_details": {"cached_tokens": 0}}, 2, 2),
    ({}, {"prompt_tokens": 1000}, 2, 0),
    ({}, {"prompt_tokens": 0}, 0, 0),
    ({"cache_n": 900}, {"prompt_tokens": 1000}, 0, 0),
])
def test_partial_cache_counts_preserve_only_coherent_first_answers(monkeypatch, counts, usage, answer_n, verified):
    async def replay():
        with SimEndpoint(first_token_delay=.05, completion_metadata={
            "system_fingerprint": "b13269-467be7e23",
            "timings": {**counts, "prompt_ms": 40},
            "usage": {**usage, "completion_tokens": 1},
        }) as endpoint:
            return await run_suite(config(endpoint, checks=["first_output", "prefill"], stream=True,
                                          prefill={"input_tokens": [1024], "cold_repeats": 2}))

    report = run_virtual(monkeypatch, replay())
    assert check(report, "first_output").status == "pass"
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["n"] == 0
    assert cold["first_output_n"] == answer_n
    assert cold["first_output_verified_n"] == verified
    assert cold["label"] == ("Cold" if verified else "Unique prompt · cache unverified" if answer_n else "Unique prompt")
    for record in report.requests:
        if record.scenario == "prefill_cold_1024":
            assert record.first_output_ms == pytest.approx(50.5)


def test_ollama_rates_exclude_cached_tokens_and_disclose_rounding(monkeypatch):
    report, llamacpp = runs(monkeypatch, plan(timings=OLLAMA, stream=True), plan(timings={**LLAMACPP, "overhead_ms": 4.3}))
    assert check(report, "prefill").status == "pass"
    for length, entry in lengths(report).items():
        cold, hit = entry["conditions"]["cold"], entry["conditions"]["cache_hit"]
        assert (cold["n"], hit["n"], cold["source"], hit["source"]) == (3, 1, "ollama.timings", "ollama.timings")
        assert cold["input_tokens_median"] == hit["input_tokens_median"] == length + 30
        assert 0 < cold["cached_tokens_median"] < length * .1
        assert (hit["processed_tokens_median"], hit["prompt_ms_median"]) == (1, 4)
        assert cold["median_tokens_per_second"] == pytest.approx(
            cold["processed_tokens_median"] * 1000 / cold["prompt_ms_median"], rel=.01)
        assert hit["median_tokens_per_second"] == 250
        assert hit["notes"] == ["Ollama reports whole milliseconds, so this rate may be overstated by up to about 25%."]
        assert bool(cold["notes"]) is (cold["prompt_ms_median"] < 100)
    assert {bool(entry["conditions"]["cold"]["notes"]) for entry in lengths(report).values()} == {True, False}
    assert all(not row["notes"] for entry in lengths(llamacpp).values() for row in entry["conditions"].values())


def test_ollama_zero_millisecond_repeat_keeps_the_cold_rate_and_first_answers(monkeypatch):
    report, = runs(monkeypatch, plan(timings={**OLLAMA, "overhead_ms": 0}, settings={"input_tokens": [1024]}, stream=True))
    cold, hit = (lengths(report)[1024]["conditions"][condition] for condition in ("cold", "cache_hit"))
    assert (cold["n"], cold["first_output_n"], check(report, "prefill").status) == (3, 3, "pass")
    assert (hit["n"], hit["excluded"], hit["first_output_n"]) == (0, {"no_engine_timing": 1}, 1)


def ollama_replay(monkeypatch, *, timings=None, usage_total=None, cached=None, stream=True):
    """Answer two unique prompts and one exact repeat of 1,024 prepared tokens with fixed Ollama fields."""
    usage = {"completion_tokens": 1}
    if usage_total is not None:
        usage["prompt_tokens"] = usage_total
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    metadata = {"system_fingerprint": "fp_ollama", "usage": usage, **({"timings": timings} if timings else {})}

    async def replay():
        with SimEndpoint(first_token_delay=.05, completion_metadata=metadata) as endpoint:
            return await run_suite(config(endpoint, checks=["prefill"], stream=stream,
                                          prefill={"input_tokens": [1024], "cold_repeats": 2}))

    return run_virtual(monkeypatch, replay())


@pytest.mark.parametrize(("total", "usage_total", "cached", "excluded", "answers", "verified"), [
    (1000, 1000, 100, {}, 2, 2),
    (922, 922, 0, {}, 2, 2),  # 90% of the prepared 1,024 tokens is a counting difference, not a shortened prompt.
    (1000, 1000, None, {"inconsistent_timing": 2}, 2, 0),
    (512, None, 0, {"inconsistent_timing": 2}, 2, 0),
    (1100, 1000, 0, {"inconsistent_timing": 2}, 0, 0),
    (1000, 1000, 1100, {"inconsistent_timing": 2}, 0, 0),
])
def test_ollama_counts_must_agree_with_usage(monkeypatch, total, usage_total, cached, excluded, answers, verified):
    report = ollama_replay(monkeypatch, timings={"prompt_n": total, "prompt_ms": 40}, usage_total=usage_total, cached=cached)
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert cold["excluded"] == excluded
    assert cold["median_tokens_per_second"] == (None if excluded else pytest.approx((total - cached) * 25))
    assert (cold["first_output_n"], cold["first_output_verified_n"]) == (answers, verified)


@pytest.mark.parametrize(("condition", "total", "cached", "stream", "reason", "answers"), [
    ("cache_hit", 512, 511, True, "context_truncated", 0),
    ("cache_hit", 1024, 1023, True, "no_engine_timing", 1),
    ("cold", 512, 0, False, "context_truncated", 0),
    ("cold", 512, None, False, "context_truncated", 0),
    ("cold", 1024, 0, False, "no_engine_timing", 2),
])
def test_ollama_shortening_is_found_without_a_prompt_duration(monkeypatch, condition, total, cached, stream, reason, answers):
    report = ollama_replay(monkeypatch, timings={"prompt_n": total, "prompt_ms": 0} if stream else None,
                           usage_total=total, cached=cached, stream=stream)
    row = lengths(report)[1024]["conditions"][condition]
    planned = 2 if condition == "cold" else 1
    assert (row["n"], row["excluded"], row["first_output_n"]) == (0, {reason: planned}, answers)
    restored = RunReport.model_validate_json(report.model_dump_json())
    validated = validated_condition_summary(row, restored.requests, condition=condition, length=1024, planned=planned)
    assert validated.rate_matches and validated.first_output_matches


def test_ollama_rounding_note_bounds_the_median_of_the_sample_rates(monkeypatch):
    report = ollama_replay(monkeypatch, timings={"prompt_n": 1000, "prompt_ms": 40}, usage_total=1000, cached=0)
    first, second = (record for record in report.requests if record.scenario == "prefill_cold_1024")
    first.prefill = first.prefill.model_copy(update={"duration_ms": 4.0})
    cold = validated_condition_summary({"request_ids": [first.id, second.id]}, [first, second],
                                       condition="cold", length=1024, planned=2).expected
    # Rates of 250,000 and 25,000 tok/s could truly be as low as 200,000 and 24,390.
    assert cold["median_tokens_per_second"] == 137_500
    assert cold["notes"] == ["Ollama reports whole milliseconds, so this rate may be overstated by up to about 23%."]


@pytest.mark.parametrize("build", [
    None, "b0-abc", "b123-ABC", "b123-abc-tail", "b" + "9" * 100 + "-abc", "b0123-abcdefabc",
])
def test_dedicated_rates_require_a_valid_build_even_on_a_declared_engine(monkeypatch, build):
    report, = runs(monkeypatch, plan(timings={**LLAMACPP, "build": build},
                                    settings={"input_tokens": [1024]}, target={"metrics_profile": "llamacpp"}))
    cold = lengths(report)[1024]["conditions"]["cold"]
    assert check(report, "prefill").status == "inconclusive"
    assert cold["excluded"] == {"no_engine_build": 3}
    assert cold["n"] == 0 and cold["first_output_n"] == 3
    for record in report.requests:
        assert "prefill_build_sha256" not in record.model_dump(mode="json")


def test_condition_with_mixed_builds_withholds_rates_but_keeps_first_answers(monkeypatch):
    original = FakeEndpoint._prefill_timings

    def response_timings(self, prompt):
        response = original(self, prompt)
        if prompt.startswith("Notes " + "2" * 32):
            response["system_fingerprint"] = "b12257-17701e48d"
        return response

    monkeypatch.setattr(FakeEndpoint, "_prefill_timings", response_timings)
    nonces = iter(["1" * 32, "2" * 32, "3" * 32])
    monkeypatch.setattr("giraffe.prefill._nonce", lambda: next(nonces))
    report, = runs(monkeypatch, plan(settings={"input_tokens": [1024]}))
    cold, repeat = (lengths(report)[1024]["conditions"][condition] for condition in ("cold", "cache_hit"))
    assert cold["excluded"] == {"mixed_engine_builds": 3}
    assert cold["n"] == 0 and cold["first_output_n"] == cold["first_output_verified_n"] == 3
    assert check(report, "prefill").status == "inconclusive"
    assert repeat["state"] == "measured"


@pytest.mark.parametrize("mark", ["first_token_ms", "first_reasoning_ms", "first_output_ms"])
@pytest.mark.parametrize(("elapsed_ms", "mark_ms", "expected"), [
    (102_400.0, None, 10.0),
    (102_399.9995, None, 10.0),
    (102_405.0, 102_399.9995, 10.0),
    (102_405.0, 102_399.998, None),
    (102_405.0, -1, None),
    (102_405.0, 102_406.0, None),
    (102_405.0, float("nan"), None),
    (102_405.0, float("inf"), None),
    (7.5, None, None),
    (float("nan"), None, None),
    (float("inf"), None, None),
])
def test_prefill_rate_requires_possible_server_duration(mark, elapsed_ms, mark_ms, expected):
    build = PrefillBuildEvidence.from_fingerprint("b13269-467be7e23")
    record = RequestRecord(
        id="r1", target="local", fixture_id="prefill.1024.v1", scenario="prefill_cold_1024",
        check_ids=["prefill"], started_at="", status="completed", http_status=200, sent=True,
        valid=True, elapsed_ms=102_400.0, input_tokens=1024, cached_prompt_tokens=0,
        prefill_build=build, prefill_build_sha256=build.binding_sha256,
        workload={"prefill_definition": DEFINITION_ID, "planned_cache": "unique"},
        prefill={"source": "llamacpp.timings", "scope": "per_request", "duration_ms": 102_400.0,
                 "processed_tokens": 1024, "cached_tokens": 0},
    )
    assert prefill_rate(record.model_copy(update={"elapsed_ms": elapsed_ms, mark: mark_ms})) == expected


def test_saved_prefill_build_without_its_bound_evidence_cannot_restore_a_rate(monkeypatch):
    report, = runs(monkeypatch, plan(settings={"input_tokens": [1024]}))
    record = next(r for r in report.requests if r.scenario == "prefill_cold_1024")
    assert prefill_rate(record) is not None

    saved = record.model_dump(mode="json")
    for missing in ("prefill_build", "prefill_build_sha256"):
        restored = RequestRecord.model_validate({key: value for key, value in saved.items() if key != missing})
        assert restored.prefill == record.prefill
        assert restored.first_output_ms == record.first_output_ms
        assert prefill_rate(restored) is None


@pytest.mark.parametrize(("collector_stamp", "probe_stamp", "planned_window"), [
    ("2000-01-01T00:00:00Z", None, 8192),
    ("2000-01-01T00:00:00Z", "2000-01-01T00:00:00Z", 900),
    (None, None, 900),
])
def test_fresh_target_context_probe_replaces_only_a_stale_collector_window(
    monkeypatch, collector_stamp, probe_stamp, planned_window,
):
    original = _Scenario.get

    def models_with_context(self, path):
        if path == "/v1/models":
            yield from self._json(200, {"data": [{"id": "fake-model", "max_model_len": 8192}]})
        else:
            yield from original(self, path)

    monkeypatch.setattr(_Scenario, "get", models_with_context)

    async def replay():
        with SimEndpoint(timings={**LLAMACPP, "context": 8192}) as endpoint:
            endpoint.discovery_export = {
                "collected_at": collector_stamp or now(),
                "serving": {"context_limit": 900},
            }
            run_config = config(endpoint, checks=["prefill"], prefill={"input_tokens": [1024], "cold_repeats": 1})
            target = run_config.targets[0]
            target.deployment.collector_url = endpoint.url.removesuffix("/v1") + "/configuration"
            run_config._preflight_context_windows = await probe_context_windows(run_config)
            assert run_config._preflight_context_windows[target.name]["value"] == 8192
            if probe_stamp is not None:
                run_config._preflight_context_windows[target.name]["collected_at"] = probe_stamp
            return await run_suite(run_config)

    report = run_virtual(monkeypatch, replay(), exporter=True)
    entry = lengths(report)[1024]
    cold = entry["conditions"]["cold"]
    assert entry["window"] == planned_window
    if planned_window == 8192:
        assert cold["n"] == 1 and cold["excluded"] == {}
        assert entry["window_source"] == "preflight /v1/models max_model_len"
    else:
        assert cold["excluded"] == {"window_exceeded": 1}


def test_engine_count_and_local_length_remain_distinct(monkeypatch):
    report, = runs(monkeypatch, plan(timings={**LLAMACPP, "chars_per_token": 2}, settings={"input_tokens": [1024]}))
    entry = lengths(report)[1024]
    cold = entry["conditions"]["cold"]
    assert entry["local_input_tokens"] == 1024
    assert cold["state"] == "measured" and cold["input_tokens_median"] == 2078


@pytest.mark.parametrize(("settings", "message"), [
    ({"input_tokens": [2048, 2048]}, "increasing order"),
    ({"input_tokens": [512]}, "greater than or equal to 1024"),
    ({"input_tokens": list(range(1024, 10240, 1024))}, "at most 8 items"),
    ({"cold_repeats": 0}, "greater than or equal to 1"),
    ({"input_tokens": [2048.0]}, "valid integer"),
])
def test_settings_are_validated(settings, message):
    with pytest.raises(ValidationError, match=message):
        RunConfig(targets=[{"name": "a", "url": "http://localhost:1/v1", "model": "m"}], checks=["prefill"],
                  prefill=settings)


def test_selecting_the_check_adds_defaults_and_plans_twelve_requests():
    values = {"targets": [{"name": "a", "url": "http://localhost:1/v1", "model": "m",
                           "deployment": {"serving": {"context_limit": 4096}}}]}
    selected = RunConfig(**values, checks=["prefill"])
    assert selected.prefill.model_dump() == {"input_tokens": [2048, 8192], "cold_repeats": 5, "max_tokens": 8}
    assert RunConfig(**values, prefill={}).checks[-1] == "prefill"
    preview = request_plan(selected)
    assert [(row["id"], row["requests_per_target"]) for row in preview["rows"]] == [("prefill", 12)]
    assert len(preview["warnings"]) == 1 and "8,192" in preview["warnings"][0] and "4,096" in preview["warnings"][0]
    few = request_plan(RunConfig(**values, checks=["prefill"], prefill={"input_tokens": [2048], "cold_repeats": 2}))
    assert [(row["id"], row["requests_per_target"]) for row in few["rows"]] == [("prefill", 3)]


@pytest.mark.realtime(reason="runs the CLI against a loopback HTTP endpoint")
def test_cli_saves_prefill_evidence(tmp_path):
    path = tmp_path / "prefill.json"
    with FakeEndpoint(timings=LLAMACPP) as endpoint:
        path.write_text(json.dumps({
            "targets": [{"name": "local", "url": endpoint.url, "model": "fake-model"}],
            "checks": ["prefill"],
            "prefill": {"input_tokens": [1024], "cold_repeats": 2},
        }))
        directory = tmp_path / "run"
        code = main(["run", "--config", str(path), "--output", str(directory)])
    report = load_report(directory / "report.json")
    result = check(report, "prefill")
    assert code == states.EXIT_CODES[report.overall]
    assert (result.status, result.required) == ("pass", False)
    assert len(result.evidence_ids) == 3
    assert lengths(report)[1024]["conditions"]["cold"]["median_tokens_per_second"] == pytest.approx(20000)
