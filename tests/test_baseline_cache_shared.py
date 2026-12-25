"""Compare saved prompt-cache evidence from the shared response workload."""

import pytest

from giraffe import runner
from giraffe.cli_parser import load_report
from giraffe.planning import count_plan
from giraffe.reporting import compare_baseline, write_report
from tests.test_prefill_comparison import measure, rates, saved
from tests.test_response_plan import CHECKS, configured, run
from tests.test_runner import FakeClient


CACHE_METRICS = {"first_output_cached_ms", "first_output_uncached_ms"}


@pytest.mark.parametrize("initial_hit", [False, True], ids=["all-zero", "initial-hit"])
def test_cached_initial_response_keeps_shared_check_evidence(monkeypatch, tmp_path, initial_hit):
    sent = []

    class CacheClient(FakeClient):
        initial_slow = True
        scenarios = []
        closed = []
        initial_hit = False

        async def execute(self, spec, **kwargs):
            sent.append(spec.model_dump())
            record = await super().execute(spec, **kwargs)
            # This client finishes the stream with its last simulated answer.
            record.elapsed_ms = record.stream_end_ms = record.last_output_ms
            record.cached_prompt_tokens = (
                record.input_tokens if self.initial_hit and spec.scenario == "initial" else 0)
            record.cache_source = "usage.prompt_tokens_details.cached_tokens"
            return record

    monkeypatch.setattr(runner, "LLMClient", CacheClient)
    config = configured()
    assert count_plan(config)["planned_total"] == 6

    def saved(label, hit):
        CacheClient.initial_hit = hit
        report = run(monkeypatch, config)
        return load_report(write_report(report, tmp_path / label))

    baseline = saved("baseline", False)
    current = saved("current", initial_hit)
    snapshots = [report.model_dump(mode="json") for report in (current, baseline)]
    compared = compare_baseline(current, baseline)
    assert len(sent) == 12 and sent[:6] == sent[6:]
    assert [spec["scenario"] for spec in sent[:6]] == [
        "initial", "warm", "warm", "generation", "generation", "generation",
    ]
    assert [report.model_dump(mode="json") for report in (current, baseline)] == snapshots
    assert [check for check in compared.checks if check.id != "baseline"] == current.checks

    for report, hit in ((baseline, False), (current, initial_hit)):
        records = report.requests
        checks = {check.id: check for check in report.checks}
        assert [record.cached_prompt_tokens for record in records] == [
            records[0].input_tokens if hit else 0, 0, 0, 0, 0, 0]
        assert [checks[check].evidence_ids for check in CHECKS] == [
            [record.id for record in records[start:]] for start in (0, 0, 1, 3)
        ]
        assert records[0].first_output_ms == 500
        assert checks["first_output"].metrics["first_output_p95_ms"] == 2
        assert [checks[check].status for check in CHECKS] == ["pass", "pass", "pass", "inconclusive"]
        assert checks["generation"].metrics["reason_code"] == "insufficient_timing_samples"

    target = compared.baseline["targets"][0]
    split = [row for row in target["comparisons"] if row["metric"] in CACHE_METRICS]
    if not initial_hit:
        assert not split
        return

    assert len(split) == 6
    assert {(row["check"], row["scenario"], row["metric"]) for row in split} == {
        (check, "initial", metric)
        for check in ("access", "serving", "first_output")
        for metric in CACHE_METRICS
    }
    for row in split:
        cached = row["metric"] == "first_output_cached_ms"
        assert (row["current_samples"], row["baseline_samples"]) == ((1, 0) if cached else (0, 1))
        assert (row["current"], row["baseline"]) == ((500, None) if cached else (None, 500))
        assert row["evidence_ids"] == ([current.requests[0].id] if cached else [])
        assert row["cache_unknown_samples"] == {"current": 0, "baseline": 0}
        assert row["status"] == "inconclusive"
        assert row["reason"].startswith("Needs at least 5 measured samples in each run.")


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("ordinary_hit", [False, True], ids=["dedicated-hits-only", "ordinary-hit"])
def test_saved_ordinary_cache_groups_are_independent_of_dedicated_prefill(monkeypatch, tmp_path, ordinary_hit):
    old, current = measure(monkeypatch, mixed=True)
    for report in (old, current):
        ordinary = [r for r in report.requests if "serving" in r.check_ids and "prefill" not in r.check_ids]
        hit = next(r for r in ordinary if r.scenario == "warm")
        for record in ordinary:
            reused = record.input_tokens if ordinary_hit and record is hit else 0
            record.cached_prompt_tokens = reused
            if record.prefill is not None:
                record.prefill = record.prefill.model_copy(update={
                    "cached_tokens": reused, "processed_tokens": record.input_tokens - reused,
                })

    old, current = [load_report(write_report(report, tmp_path / label))
                    for label, report in (("old", old), ("current", current))]
    dedicated = next(check for check in current.checks if check.id == "prefill")
    assert (dedicated.status, dedicated.required) == ("pass", False)
    assert len(dedicated.evidence_ids) == 8
    assert sum(record.scenario.startswith("prefill_cache_hit_") and record.prefill.cached_tokens > 0
               for record in current.requests) == 2

    comparison = compare_baseline(current, old)
    target = comparison.baseline["targets"][0]
    ordinary_rows = target["comparisons"]
    assert ordinary_rows and target["request_timings"]
    assert all(row["check"] != "prefill" for row in ordinary_rows)
    split = [row for row in ordinary_rows if row["metric"] in CACHE_METRICS]
    assert len(split) == (6 if ordinary_hit else 0)
    assert {(row["check"], row["scenario"], row["metric"]) for row in split} == (
        {(check, "warm", metric) for check in ("access", "serving", "first_output") for metric in CACHE_METRICS}
        if ordinary_hit else set()
    )
    ordinary_warm = [record for record in current.requests if record.scenario == "warm"]
    for row in split:
        reused = row["metric"] == "first_output_cached_ms"
        cohort = [record.id for record in ordinary_warm if bool(record.cached_prompt_tokens) == reused]
        assert row["evidence_ids"] == cohort
        assert set(cohort).isdisjoint(dedicated.evidence_ids)
        assert row["current_samples"] == row["baseline_samples"] == len(cohort)
    assert target["status"] == comparison.baseline["status"] == comparison.overall == "inconclusive"
    assert set(rates(comparison)) == {1024, 2048}
    for row in rates(comparison).values():
        assert (row["matched"], row["planned"], row["exclusions"]) == (3, 3, {})
        assert row["tokens_per_second"]["delta"] == pytest.approx(-10_000)

    current.manifest.pop("prefill_workload_version")
    unavailable = compare_baseline(saved(current), old)
    unavailable_target = unavailable.baseline["targets"][0]
    assert unavailable_target["comparisons"] == ordinary_rows
    assert unavailable_target["request_timings"] == target["request_timings"]
    assert unavailable_target["status"] == target["status"]
    assert unavailable.baseline["status"] == comparison.baseline["status"]
    assert unavailable.overall == comparison.overall
    for row in rates(unavailable).values():
        assert (row["matched"], row["planned"], row["tokens_per_second"]) == (0, 3, None)
        assert row["exclusions"] == {"prefill_definition_differs": 3}
