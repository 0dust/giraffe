"""Compare saved prompt-cache evidence from the shared response workload."""

import pytest

from giraffe import runner
from giraffe.cli_parser import load_report
from giraffe.planning import count_plan
from giraffe.reporting import compare_baseline, write_report
from tests.test_response_plan import CHECKS, configured, run
from tests.test_runner import FakeClient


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
            record.cached_prompt_tokens = int(self.initial_hit and spec.scenario == "initial")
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
        assert [record.cached_prompt_tokens for record in records] == [int(hit), 0, 0, 0, 0, 0]
        assert [checks[check].evidence_ids for check in CHECKS] == [
            [record.id for record in records[start:]] for start in (0, 0, 1, 3)
        ]
        assert records[0].first_output_ms == 500
        assert checks["first_output"].metrics["first_output_p95_ms"] == 2
        assert [checks[check].status for check in CHECKS] == ["pass", "pass", "pass", "inconclusive"]
        assert checks["generation"].metrics["reason_code"] == "insufficient_timing_samples"

    target = compared.baseline["targets"][0]
    metrics = {"first_output_cached_ms", "first_output_uncached_ms"}
    split = [row for row in target["comparisons"] if row["metric"] in metrics]
    if not initial_hit:
        assert not split
        return

    assert len(split) == 6
    assert {(row["check"], row["scenario"], row["metric"]) for row in split} == {
        (check, "initial", metric)
        for check in ("access", "serving", "first_output")
        for metric in metrics
    }
    for row in split:
        cached = row["metric"] == "first_output_cached_ms"
        assert (row["current_samples"], row["baseline_samples"]) == ((1, 0) if cached else (0, 1))
        assert (row["current"], row["baseline"]) == ((500, None) if cached else (None, 500))
        assert row["evidence_ids"] == ([current.requests[0].id] if cached else [])
        assert row["cache_unknown_samples"] == {"current": 0, "baseline": 0}
        assert row["status"] == "inconclusive"
        assert row["reason"].startswith("Needs at least 5 measured samples in each run.")
