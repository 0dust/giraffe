"""The GPU limit must run before even a model-loading connection probe."""

import json
import time

import pytest

from giraffe.cli import main
from tests.fake_endpoint import FakeEndpoint, _Scenario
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


@pytest.mark.parametrize("second_used_mib", [1024, 1536])
def test_cli_checks_every_target_before_any_preflight(tmp_path, second_used_mib):
    with FakeEndpoint() as first, FakeEndpoint() as second:
        timestamp = time.time_ns() // 1_000_000
        first.metrics_text = f'DCGM_FI_DEV_FB_USED{{gpu="0"}} 512 {timestamp}\n'
        second.metrics_text = f'DCGM_FI_DEV_FB_USED{{gpu="0"}} {second_used_mib} {timestamp}\n'

        def load_first_model(payload):
            # A first-target POST would make a late second-target scrape fail.
            second.metrics_text = f'DCGM_FI_DEV_FB_USED{{gpu="0"}} 8192 {timestamp}\n'
            return 0

        first.response_delay = load_first_model
        config = tmp_path / "config.yaml"
        config.write_text(json.dumps({
            "targets": [
                {"name": name, "url": endpoint.url, "model": "fake-model",
                 "starting_gpu_memory": {"max_mib": 1024, "devices": ["0"]}}
                for name, endpoint in (("first", first), ("second", second))
            ],
            "checks": ["access"],
        }))
        directory = tmp_path / "run"
        blocked = second_used_mib > 1024
        assert main(["run", "--config", str(config), "--output", str(directory)]) == (3 if blocked else 0)
        report = json.loads((directory / "report.json").read_text())
        assert report["overall"] == ("blocked" if blocked else "pass")
        observations = report["observations"]
        first_gate = observations["targets"]["first"]["starting_gpu_memory"]
        second_gate = observations["targets"]["second"]["starting_gpu_memory"]
        assert (first_gate["status"], first_gate["devices"][0]["used_mib"]) == ("pass", 512)
        assert (second_gate["status"], second_gate["devices"][0]["used_mib"]) == (
            ("blocked" if blocked else "pass"), second_used_mib)
        counts = observations["request_counts"]
        for name, endpoint in (("first", first), ("second", second)):
            assert counts["targets"][name]["sent"] == len(endpoint.requests)
            if blocked:
                assert endpoint.requests == []
            else:
                assert endpoint.preflight_markers[0] == "1"
        if blocked:
            assert report["requests"] == []
            assert [(row["target"], row["status"], row["reasons"][0]["code"]) for row in report["checks"]] == [
                (name, "blocked", "run_blocked_before_check") for name in ("first", "second")]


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


@pytest.mark.parametrize(("check", "used", "skip_preflight"), [
    ("prefill", 1536, False),
    ("prefill", 1024, False),
    ("prefill", 1024, True),
    ("load", 1024, False),
])
def test_cli_context_probe_follows_the_starting_gpu_gate(tmp_path, monkeypatch, check, used, skip_preflight):
    context_reads = []
    get = _Scenario.get

    def capture_models(scenario, path):
        if path == "/v1/models":
            context_reads.append(list(scenario.endpoint.preflight_markers))
            yield from scenario._json(200, {"data": [{"id": "fake-model", "max_model_len": 512}]})
        else:
            yield from get(scenario, path)

    monkeypatch.setattr(_Scenario, "get", capture_models)
    with FakeEndpoint() as server:
        server.metrics_text = _metrics(used, time.time_ns() // 1_000_000)
        config = tmp_path / "config.json"
        config.write_text(json.dumps({
            "targets": [{
                "name": "local", "url": server.url, "model": "fake-model",
                "starting_gpu_memory": {"max_mib": 1024, "devices": ["0", "1"]},
            }],
            "checks": [check],
            **({"prefill": {"input_tokens": [1024], "cold_repeats": 1}} if check == "prefill" else {
                "load_test": {
                    "workloads": {"combinations": {"selected": ["short_short"]}},
                    "patterns": {"concurrent": {"levels": [1]}, "constant": {"enabled": False}},
                    "schedule": {"duration_seconds": 1},
                },
            }),
        }))
        directory = tmp_path / "run"
        args = ["run", "--config", str(config), "--output", str(directory)]
        if skip_preflight:
            args.append("--skip-preflight")
        code = main(args)
        report = json.loads((directory / "report.json").read_text())

        if used > 1024:
            assert code == 3 and report["overall"] == "blocked"
            assert server.requests == report["requests"] == context_reads == []
            return

        deployment = report["observations"]["targets"]["local"]["deployment"]
        if skip_preflight:
            assert context_reads == []
            assert "1" not in server.preflight_markers
            assert any("prefill" in row["check_ids"] for row in report["requests"])
            assert "serving.context_limit" not in deployment["fields"]
        else:
            assert context_reads == [["1"]]
            assert server.preflight_markers.count("1") == 1
            context = deployment["fields"]["serving.context_limit"]["reported"]
            assert context["value"] == 512 and context["provenance"] == "preflight /v1/models max_model_len"
            if check == "prefill":
                prefill, = (result for result in report["checks"] if result["id"] == "prefill")
                length, = prefill["metrics"]["prefill"]["lengths"]
                assert length["conditions"]["cold"]["excluded"] == {"window_exceeded": 1}
                assert all("prefill" not in row["check_ids"] for row in report["requests"])
