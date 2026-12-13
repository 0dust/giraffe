"""A GPU prerequisite failure cannot produce saved timing, scores or Load deltas."""

import httpx
import pytest

from giraffe import runner
from giraffe.answer_evaluation import recheck_correctness
from giraffe.cli_parser import load_report
from giraffe.experiments import compare_pairs
from giraffe.first_answer import recheck_first_answer
from giraffe.reporting import write_report
from tests.test_runner import client as client, load_config, load_point
from tests.test_starting_gpu_memory import sample
from tests.virtual_clock import run_virtual


def test_blocked_start_has_no_saved_measurement(monkeypatch, tmp_path, client):
    config = load_config(
        duration=1, checks=["first_output", "correctness", "load"],
        targets=[{"name": "service", "model": "local", "url": "http://service.invalid/v1",
                  "starting_gpu_memory": {"max_mib": 1024, "devices": ["0"]}}],
    )
    requests = []
    used_mib = 1536

    async def metrics(_client, request, **kwargs):
        requests.append((request.method, request.url.path))
        return httpx.Response(200, text=sample(value=used_mib), request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", metrics)

    def save(name):
        with monkeypatch.context() as clock_patch:
            report = run_virtual(clock_patch, runner.run_suite(config))
        return write_report(report, tmp_path / name)

    blocked_path = save("blocked")
    blocked = load_report(blocked_path)
    assert requests == [("GET", "/metrics")]
    assert client.scenarios == []
    assert blocked.overall == "blocked"
    assert blocked.requests == []
    assert blocked.observations["request_counts"]["sent"] == 0
    memory = blocked.observations["targets"]["service"]["starting_gpu_memory"]
    assert memory["max_mib"] == 1024
    assert memory["devices"][0]["used_mib"] == 1536
    assert memory["devices"][0]["status"] == "over_limit"
    assert {check.id: check.status for check in blocked.checks} == dict.fromkeys(config.checks, "blocked")
    assert all(not check.evidence_ids for check in blocked.checks)

    original = blocked_path.read_bytes()
    with pytest.raises(ValueError, match="report lacks compatible First answer completion facts"):
        recheck_first_answer(blocked, target="service", first_output_ms=10_000)
    with pytest.raises(ValueError, match="Report lacks compatible Answer correctness reassessment facts"):
        recheck_correctness(blocked, target="service", min_correctness=0)
    assert blocked_path.read_bytes() == original
    assert requests == [("GET", "/metrics")]

    used_mib = 512
    control_path = save("control")
    control = load_report(control_path)
    assert control.overall == "pass"
    point_id = load_point(control)["id"]
    result = compare_pairs([("AB", str(blocked_path), str(control_path))],
                           target="service", point_id=point_id)
    pair, = result["pairs"]
    assert pair["status"] == "invalid"
    assert pair["a"]["run_id"] == blocked.run_id
    assert pair["a"]["observation"] is None
    assert pair["b"]["observation"]["counts"]["completed"] == 40
    assert pair["reasons"] == [f"A: Load point {point_id!r} for target 'service' was not found."]
    assert pair["deltas"] is None
    assert pair["group_deltas"] is None
    assert result["summary"]["matched"] == 0
