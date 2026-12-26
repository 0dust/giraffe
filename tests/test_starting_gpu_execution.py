"""A starting GPU limit is a prerequisite for the entire suite, including setup."""
import json

import pytest

from giraffe import cli, runner, states
from giraffe.models import RunConfig, Target
from giraffe.reporting import compare_baseline, write_report

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def _config(**options):
    return RunConfig(
        targets=[Target(name="first", url="http://first/v1", model="tiny"),
                 Target(name="second", url="http://second/v1", model="tiny",
                        starting_gpu_memory={"max_mib": 1024, "devices": ["0"]})],
        **options,
    )


def _reading(used):
    return {"second": {"status": "blocked", "max_mib": 1024,
                       "source": "http://second/metrics",
                       "summary": f"GPU 0 used {used} MiB with a limit of 1024 MiB.",
                       "devices": [{"device": "0", "status": "over_limit", "used_mib": used}]}}


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("checks", [["access", "serving", "cancellation"], ["gpu"]])
async def test_one_block_prevents_every_target_and_restart(monkeypatch, tmp_path, overlap, checks):
    config = _config(checks=checks, overlap_models=overlap, restart_target="first")

    async def measure(config, **kwargs):
        return _reading(1536)

    monkeypatch.setattr("giraffe.starting_gpu_memory.check_starting_gpu_memory", measure)
    monkeypatch.setattr(runner, "_target", lambda *args, **kwargs: pytest.fail("started a target"))
    monkeypatch.setattr(runner.host_memory, "start", lambda *args, **kwargs: pytest.fail("started host tracking"))
    events = []
    report = await runner.run_suite(config, progress=events.append)
    assert [event["event"] for event in events] == ["run_started", "run_finished"]
    assert report.overall == "blocked" and report.abort_reason is None
    assert report.requests == []
    counts = report.observations["request_counts"]
    assert counts["sent"] == counts["budget_counted"] == counts["budget_exempt"] == 0
    assert counts["available"] and counts["complete"]
    assert report.observations["targets"]["second"]["starting_gpu_memory"] == _reading(1536)["second"]
    assert "starting_gpu_memory" not in report.observations["targets"]["first"]
    assert all("backend_cancellation" not in target for target in report.observations["targets"].values())
    assert "second" in report.observations["summary"] and "1536 MiB" in report.observations["summary"]
    assert sorted((check.target, check.id) for check in report.checks) == [
        (target.name, check_id) for target in config.targets for check_id in sorted(checks)
    ]
    assert all(check.required and check.status == "blocked" and check.reasons[0].code == "run_blocked_before_check"
               for check in report.checks)
    assert compare_baseline(report, report.model_copy(update={"run_id": "previous"})).overall == "blocked"
    saved = json.loads(write_report(report, tmp_path).read_text())
    assert saved["overall"] == "blocked"
    assert saved["observations"]["targets"]["second"]["starting_gpu_memory"] == _reading(1536)["second"]


@pytest.mark.parametrize("skip_preflight", [False, True])
def test_cli_gate_precedes_preflight_and_cannot_be_skipped(monkeypatch, tmp_path, capsys, skip_preflight):
    config = _config(checks=["access", "cancellation"])
    config.targets[0].api_key_env = "GIRAFFE_TEST_DEFAULT_AUTH"
    config.targets[0].headers_env = {"aUtHoRiZaTiOn": "GIRAFFE_TEST_CUSTOM_AUTH"}
    monkeypatch.setenv("GIRAFFE_TEST_DEFAULT_AUTH", "test-default-auth-value")
    monkeypatch.setenv("GIRAFFE_TEST_CUSTOM_AUTH", "test-custom-auth-value")
    config_path = tmp_path / "config.json"
    config_path.write_text(config.model_dump_json())
    events = []

    async def measure(config, **kwargs):
        events.append("gate")
        return _reading(1536)

    monkeypatch.setattr("giraffe.starting_gpu_memory.check_starting_gpu_memory", measure)
    monkeypatch.setattr("giraffe.preflight.check_target", lambda *args: pytest.fail("sent preflight"))
    monkeypatch.setattr(runner, "_target", lambda *args, **kwargs: pytest.fail("started a target"))
    directory = tmp_path / "run"
    assert cli.main(["run", "--config", str(config_path), "--output", str(directory),
                     "--json", "--no-html", "--fail-on", "never",
                     *(["--skip-preflight"] if skip_preflight else [])]) == states.EXIT_CODE_BLOCKED
    assert events == ["gate"]
    output = json.loads(capsys.readouterr().out)
    assert output["outcome"] == "blocked" and output["request_counts"]["sent"] == 0
    assert "1536 MiB" in output["summary"] and "1024 MiB" in output["summary"]
    saved_text = (directory / "report.json").read_text()
    saved = json.loads(saved_text)
    assert saved["observations"]["targets"]["second"]["starting_gpu_memory"] == _reading(1536)["second"]
    target_config = saved["manifest"]["config"]["targets"][0]
    assert target_config["api_key_env"] is None
    assert target_config["headers_env"] == {"Authorization": "GIRAFFE_TEST_CUSTOM_AUTH"}
    assert "test-default-auth-value" not in saved_text
    assert "test-custom-auth-value" not in saved_text


async def test_cli_preflight_evidence_cannot_be_reused_by_a_later_run(monkeypatch):
    config = _config(checks=["access"])
    config._preflight_gpu_memory = _reading(1536)

    async def measure(config, **kwargs):
        return _reading(2048)

    monkeypatch.setattr("giraffe.starting_gpu_memory.check_starting_gpu_memory", measure)
    first = await runner.run_suite(config)
    second = await runner.run_suite(config)
    assert "1536 MiB" in first.observations["summary"]
    assert "2048 MiB" in second.observations["summary"]


@pytest.mark.parametrize("stopped_before", [True, False])
def test_stop_during_startup_remains_a_user_stop(monkeypatch, stopped_before):
    import asyncio
    from tests.virtual_clock import run_virtual

    config = _config(checks=["access"], restart_target="first")
    stop = asyncio.Event()
    if stopped_before:
        stop.set()

    async def metrics(*args, **kwargs):
        assert not stopped_before
        stop.set()
        return {"reason": "Exporter unavailable."}

    monkeypatch.setattr("giraffe.telemetry.read_runtime_metrics", metrics)
    monkeypatch.setattr(runner, "_restart", lambda *args: pytest.fail("attempted restart"))
    report = run_virtual(monkeypatch, runner.run_suite(config, stop_event=stop))
    assert report.overall == "inconclusive"
    assert report.abort_reason == states.STOP_CANCELLED_BY_USER
    assert report.observations["stop_cause"]["kind"] == states.STOP_KIND_USER
    assert report.observations["request_counts"]["sent"] == 0


async def test_preflight_count_without_prior_reading_cannot_establish_starting_state(monkeypatch):
    config = _config(checks=["access"])
    monkeypatch.setattr("giraffe.telemetry.read_runtime_metrics", lambda *args: pytest.fail("post-inference scrape"))
    report = await runner.run_suite(config, preflight_counts={"first": 1})
    assert report.overall == "blocked"
    assert report.observations["request_counts"]["sent"] == 1
    assert "No test requests were sent" not in report.observations["summary"]
    assert "preflight" in report.observations["summary"]
    assert report.observations["targets"]["second"]["starting_gpu_memory"]["devices"][0]["status"] == "unverified"
