"""The GPU limit must run before even a model-loading connection probe."""

import json
import time

import pytest

from giraffe.cli import main
from tests.fake_endpoint import FakeEndpoint
from tests.test_web import browser, finished, start

pytestmark = [
    pytest.mark.usefixtures("local_tokenizer"),
    pytest.mark.realtime(reason="verify request ordering on loopback exporter and inference sockets"),
]


def _metrics(used, timestamp):
    return (f'DCGM_FI_DEV_FB_USED{{gpu="0"}} 256 {timestamp}\n'
            f'DCGM_FI_DEV_FB_USED{{gpu="1"}} {used} {timestamp}\n')


def _check_saved_run(directory, endpoint, source, timestamp, used):
    report = json.loads((directory / "report.json").read_text())
    observations = report["observations"]
    gate = observations["targets"]["local"]["starting_gpu_memory"]
    assert gate["source"] == source
    assert gate["max_mib"] == 1024
    assert gate["status"] == report["overall"] == ("blocked" if used > 1024 else "pass")
    assert sorted((row["device"], row["sample_timestamp_ms"], row["used_mib"], row["status"])
                  for row in gate["devices"]) == [
        ("0", timestamp, 256, "pass"),
        ("1", timestamp, used, "over_limit" if used > 1024 else "pass"),
    ]
    counts = observations["request_counts"]
    assert counts["complete"] and counts["available"]
    assert counts["sent"] == len(endpoint.requests)
    if used > 1024:
        assert endpoint.requests == report["requests"] == []
        assert counts["budget_counted"] == counts["budget_exempt"] == 0
        summary = observations["summary"].replace(",", "")
        assert "1536 MiB" in summary and "1024 MiB" in summary
    else:
        assert endpoint.requests and report["requests"]
    return gate


@pytest.mark.parametrize("used", [1024, 1536])
def test_cli_gates_before_preflight_and_preserves_original_reading(tmp_path, capsys, used):
    with FakeEndpoint() as server, FakeEndpoint() as exporter:
        source = exporter.url.removesuffix("/v1") + "/metrics"
        timestamp = time.time_ns() // 1_000_000
        exporter.metrics_text = _metrics(used, timestamp)

        def load_model(payload):
            # The first POST changes the readings for all subsequent scrapes.
            exporter.metrics_text = _metrics(8192, timestamp)
            return 0

        server.response_delay = load_model
        directory = tmp_path / "run"
        code = main(["run", "--url", server.url, "--model", "fake-model", "--checks", "access",
                     "--metrics-url", source, "--max-starting-gpu-memory-mib", "1024",
                     "--gpu-devices", "0,1", "--output", str(directory)])
        assert code == (3 if used > 1024 else 0)
        _check_saved_run(directory, server, source, timestamp, used)
        if used > 1024:
            output = " ".join(capsys.readouterr().out.replace(",", "").split())
            assert "1536 MiB" in output and "1024 MiB" in output
        else:
            assert server.preflight_markers[0] == "1"


@pytest.mark.parametrize("used", [1024, 1536])
async def test_ui_launch_uses_serving_metrics_and_exposes_saved_readings(tmp_path, used):
    with FakeEndpoint() as server:
        timestamp = time.time_ns() // 1_000_000
        server.metrics_text = _metrics(used, timestamp)
        target = {"name": "local", "url": server.url, "model": "fake-model",
                  "starting_gpu_memory": {"max_mib": 1024, "devices": ["0", "1"]}}
        async with browser(tmp_path) as client:
            identifier = await start(client, {"targets": [target], "checks": ["access"]})
            detail = await finished(client, identifier)
        assert detail["state"] == "completed"
        source = server.url.removesuffix("/v1") + "/metrics"
        gate = _check_saved_run(tmp_path / identifier, server, source, timestamp, used)
        assert detail["report"]["observations"]["targets"]["local"]["starting_gpu_memory"] == gate
