"""GPU clock telemetry shares the serving run without changing inference."""

from giraffe import runner
from giraffe.cli_parser import load_report
from giraffe.models import Limits, RunConfig
from giraffe.planning import request_plan
from giraffe.reporting import write_report
from tests.reasons import assert_reasons
from tests.sim_endpoint import SimEndpoint
from tests.test_runner import _dcgm_device
from tests.virtual_clock import run_virtual


def test_gpu_placeholder_end_preserves_shared_serving_work_and_saved_evidence(monkeypatch, tmp_path):
    async def scenario():
        def delay(_payload):
            # The sampler has reached its cap when the last response starts.
            if len(endpoint.requests) == start + 3:
                endpoint.metrics_text = serving_metrics + "\n".join(_dcgm_device("0", "placeholder", 0))
            return .15

        with SimEndpoint(response_delay=delay) as endpoint:
            serving_metrics = endpoint.metrics_text
            reports, sends = {}, {}
            for name, checks in (("control", ["serving"]), ("mixed", ["serving", "gpu"])):
                endpoint.metrics_text = serving_metrics + "\n".join(_dcgm_device("0", "fresh", 0))
                reads = endpoint.metrics_reads
                start = len(endpoint.requests)
                config = RunConfig(
                    targets=[{"name": "local", "model": "fake-model", "url": endpoint.url,
                              "metrics_url": endpoint.url.removesuffix("/v1") + "/metrics"}],
                    checks=checks, samples=2, concurrency=1, stream=False,
                    max_requests=3, gpu_min_observation_seconds=.3,
                    metrics_interval_seconds=.1, metrics_max_samples=4,
                    limits=Limits(min_samples=2),
                )
                plan = request_plan(config)
                assert plan["planned_total"] == plan["minimum_reserved_per_target"] == 3
                result = await runner.run_suite(config)
                reports[name] = load_report(write_report(result, tmp_path / name))
                sends[name] = endpoint.requests[start:]
                assert endpoint.metrics_reads - reads == 4
                assert len(sends[name]) == 3
            return reports, sends

    reports, sends = run_virtual(monkeypatch, scenario(), exporter=True)
    assert sends["mixed"] == sends["control"]

    serving_evidence = []
    for report in reports.values():
        assert [(r.scenario, r.fixture_id, r.score) for r in report.requests] == [
            ("initial", "short.code.v2", True),
            ("warm", "short.code.v2", True),
            ("warm", "short.copy.v2", True),
        ]
        serving = next(check for check in report.checks if check.id == "serving")
        assert serving.status == "pass"
        assert serving.evidence_ids == [record.id for record in report.requests]
        serving_evidence.append((serving.metrics["scored"], serving.metrics["correct"]))
        assert report.observations["request_counts"]["sent"] == 3
        telemetry = report.observations["targets"]["local"]["serving_telemetry"]
        assert telemetry["sample_limit_reached"] is True
        snapshots = telemetry["snapshots"]
        assert len(snapshots) == 4
        assert (snapshots[0]["phase"], snapshots[-1]["phase"]) == ("start", "end")
        assert all(any(sample["family"] == "running" and sample["unit"] == "requests"
                       for sample in snap["samples"]) for snap in telemetry["snapshots"])
    assert serving_evidence == [(3, 3), (3, 3)]

    gpu = next(check for check in reports["mixed"].checks if check.id == "gpu")
    assert gpu.status == "inconclusive" and gpu.evidence_ids == []
    assert_reasons(gpu, "gpu_observation_window_incomplete",
                   sentence="GPU end scrape did not return fresh device samples", end_scrape_fresh=False)
    assert gpu.metrics["completed"] == 3
    first, *_, final = gpu.metrics["snapshots"]
    assert any(sample["family"] == "memory" and sample["unit"] == "bytes" for sample in first["samples"])
    assert final["samples"] == []
    assert [(row["value"], row["unit"]) for row in final["gpu_clock_counts"]] == [(0, "count")]
