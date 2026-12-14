"""The pre-run gate needs attributable device-wide memory with a source time."""

import asyncio
import json
import time

import httpx
import pytest

from giraffe import clock
from giraffe.caps import MAX_METRICS_BODY_BYTES
from giraffe.models import RunConfig, Target
from giraffe.starting_gpu_memory import check_starting_gpu_memory
from tests.virtual_clock import run_virtual


def target(devices=("0",), *, limit=1024, **options):
    return Target(name="test", model="demo", url="https://worker:8000/v1",
                  starting_gpu_memory={"max_mib": limit, "devices": devices}, **options)


def sample(labels='gpu="0"', value=512, *, age=0, metric="DCGM_FI_DEV_FB_USED"):
    timestamp = "" if age is None else f" {int((time.time() - age) * 1000)}"
    return f"{metric}{{{labels}}} {value}{timestamp}\n"


def check(monkeypatch, body, selected=None, *, status=200, **settings):
    client = httpx.AsyncClient
    def respond(request):
        assert request.method == "GET"
        if callable(body):
            return body(request)
        return httpx.Response(status, text=body)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(**kw, transport=httpx.MockTransport(respond)))
    config = RunConfig(targets=[selected or target()], **settings)
    return run_virtual(monkeypatch, check_starting_gpu_memory(config))["test"]


def test_disabled_and_stopped_do_not_contact_exporter(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: pytest.fail("unexpected request"))
    config = RunConfig(targets=[Target(name="unconfigured", url="https://worker", model="demo")])
    assert run_virtual(monkeypatch, check_starting_gpu_memory(config)) == {}
    stop = asyncio.Event()
    stop.set()
    blocked = run_virtual(monkeypatch, check_starting_gpu_memory(RunConfig(targets=[target()]), stop_event=stop))
    assert blocked["test"]["status"] == "blocked"


def test_selected_devices_include_boundary_and_ignore_unselected(monkeypatch):
    body = (sample('gpu="1",UUID="GPU-c",Hostname="worker"', 1536) +
            sample('gpu="0",UUID="GPU-a",Hostname="worker"', 1024) +
            sample('gpu="2",uuid="GPU-b",hostname="worker"', 0, metric="DCGM_FI_DEV_FB_USED_BYTES"))
    result = check(monkeypatch, body, target(["GPU-b", "0"]))
    assert result["source"] == "https://worker:8000/metrics"
    assert result["status"] == "pass" and result["max_mib"] == 1024
    assert [(d["device"], d["gpu"], d["uuid"], d["used_mib"], d["status"]) for d in result["devices"]] == [
        ("GPU-b", "2", "GPU-b", 0, "pass"), ("0", "0", "GPU-a", 1024, "pass")]
    assert result["devices"][0]["metric"] == "DCGM_FI_DEV_FB_USED_BYTES"
    assert all(d["sample_timestamp_ms"] for d in result["devices"])


@pytest.mark.parametrize("series", [
    'DCGM_FI_DEV_FB_USED {gpu="0"}',
    'DCGM_FI_DEV_FB_USED\t{"gpu" = "0"}',
    '{ "DCGM_FI_DEV_FB_USED" , "gpu" = "0", "exporter note" = "worker" }',
])
@pytest.mark.parametrize("value,expected", [(1024, "pass"), (1536, "over_limit")])
def test_real_prometheus_series_syntax_preserves_memory_threshold(monkeypatch, series, value, expected):
    body = f"{series} {value} {int(time.time() * 1000)}\n"
    result = check(monkeypatch, body)
    assert result["status"] == ("pass" if expected == "pass" else "blocked")
    assert result["devices"][0]["status"] == expected
    assert result["devices"][0]["used_mib"] == value


def test_quoted_metric_cannot_hide_another_reading_for_the_selected_gpu(monkeypatch):
    timestamp = int(time.time() * 1000)
    body = f'{{"DCGM_FI_DEV_FB_USED",gpu="0",UUID="GPU-abc"}} 1536 {timestamp}\n'
    result = check(monkeypatch, sample(value=1024) + body)
    assert result["status"] == "blocked"
    assert result["devices"][0]["status"] == "unverified"
    assert "Ambiguous" in result["summary"]


@pytest.mark.parametrize("series", [
    '{"DCGM_FI_DEV_FB_USED",gpu="0","gpu"="1"}',
    '{"DCGM_FI_DEV_FB_USED",gpu="0",bad}',
    '{"DCGM_FI_DEV_FB_USED",gpu="0"',
])
def test_malformed_quoted_memory_sample_blocks_even_with_valid_sample(monkeypatch, series):
    body = sample(value=1024) + f"{series} 1536 {int(time.time() * 1000)}\n"
    result = check(monkeypatch, body)
    assert result["status"] == "blocked"
    assert result["devices"][0]["status"] == "unverified"


def test_one_excess_blocks_and_retains_all_readings(monkeypatch):
    body = sample(value=1024) + sample('gpu="1"', 1536 * 2**20, metric="DCGM_FI_DEV_FB_USED_BYTES")
    result = check(monkeypatch, body, target(["0", "1", "2"]))
    assert result["status"] == "blocked"
    assert [d["status"] for d in result["devices"]] == ["pass", "over_limit", "unverified"]
    assert all(part in result["summary"] for part in ("GPU 1", "1536 MiB", "1024 MiB"))
    assert result["devices"][2]["used_mib"] is None


def test_no_rounding_before_comparison(monkeypatch):
    result = check(monkeypatch, sample(value=1, metric="DCGM_FI_DEV_FB_USED_BYTES"), target(limit=0))
    assert result["devices"][0]["status"] == "over_limit"
    assert result["devices"][0]["used_mib"] == 1 / 2**20


@pytest.mark.parametrize("body", [
    "", "vllm:gpu_cache_usage_perc 0.01", sample('UUID="GPU-a"'), sample('gpu="1"'),
    sample('gpu="0",GPU_I_ID="1"'), sample('gpu="0",GPU_I_PROFILE="1g.5gb"'),
    sample('gpu="0",GPU_CI_ID="2"'), sample('gpu="0",UUID="MIG-b"'),
    sample('gpu="0",gpu="1"'), sample('gpu="0",UUID="GPU-a",uuid="GPU-b"'),
    sample('gpu="0",Hostname="a",hostname="b"'), sample('gpu="0",bad'),
    sample('gpu="0",Hostname="a"') + sample('gpu="1",Hostname="b"'),
    sample() + sample(), sample() + sample(value="NaN"),
    sample('gpu="0",UUID="GPU-a"') + sample('gpu="1",UUID="GPU-a"'),
    sample('gpu="0",pod="' + 'x' * 257 + '"'),
    sample('gpu="0"' + ''.join(f',k{i}="v"' for i in range(16))),
    sample(value=-1), sample(value="NaN"), sample(value="+Inf"), sample(value="1e400"),
    sample(value=2**63 - 1024, metric="DCGM_FI_DEV_FB_USED_BYTES"),
    sample(age=None).strip() + " 123.45", sample(age=None).strip() + " " + "9" * 5000,
])
def test_unverifiable_memory_never_passes(monkeypatch, body):
    result = check(monkeypatch, body)
    assert result["status"] == "blocked"
    assert result["devices"][0]["status"] == "unverified"
    assert result["devices"][0]["reason"]
    json.dumps(result, allow_nan=False)


def test_same_gpu_cannot_fill_two_selected_slots(monkeypatch):
    result = check(monkeypatch, sample('gpu="0",UUID="GPU-a"'), target(["0", "GPU-a"]))
    assert result["status"] == "blocked"
    assert all(d["status"] == "unverified" for d in result["devices"])


@pytest.mark.parametrize("age,phrase", [(None, "timestamp"), (300, "stale"), (-20, "future")])
def test_source_time_required_even_when_another_metric_is_fresh(monkeypatch, age, phrase):
    body = sample(age=age) + sample(metric="DCGM_FI_DEV_GPU_UTIL")
    result = check(monkeypatch, body)
    assert result["status"] == "blocked"
    assert phrase in result["summary"].lower()
    row = result["devices"][0]
    assert row["used_mib"] == 512
    assert (row["sample_timestamp_ms"] is None) == (age is None)


def test_gpu_freshness_override(monkeypatch):
    result = check(monkeypatch, sample(age=30), checks=["gpu"], test_options={"gpu": {"metrics_max_age_seconds": 10}})
    assert "stale" in result["summary"].lower()


def test_series_limit(monkeypatch):
    result = check(monkeypatch, sample() + sample('gpu="1"'), metrics_max_series=1)
    assert result["status"] == "blocked"


def test_metrics_credentials_and_endpoint_are_independent_of_inference(monkeypatch):
    monkeypatch.setenv("INFERENCE_KEY", "private")
    monkeypatch.setenv("METRICS_KEY", "read-metrics")
    def respond(request):
        assert str(request.url) == "http://worker:9400/custom"
        assert request.headers["Authorization"] == "Bearer read-metrics"
        assert "private" not in str(request.headers)
        return httpx.Response(200, text=sample())

    result = check(monkeypatch, respond, target(metrics_url="http://worker:9400/custom",
                                              api_key_env="INFERENCE_KEY", metrics_api_key_env="METRICS_KEY"))
    assert result["status"] == "pass"
    assert "read-metrics" not in str(result)


def test_remote_target_never_contacts_client_exporter(monkeypatch):
    result = check(monkeypatch, lambda req: pytest.fail("contacted client exporter"),
                   target(metrics_url="http://127.0.0.1:9400/metrics"))
    assert result["status"] == "blocked"
    assert "host" in result["summary"]


@pytest.mark.parametrize("status", [302, 401, 404, 503])
def test_exporter_errors_block(monkeypatch, status):
    assert check(monkeypatch, sample(), status=status)["status"] == "blocked"


def test_oversized_response_blocks_even_if_reading_precedes_limit(monkeypatch):
    assert check(monkeypatch, sample() + "#" * MAX_METRICS_BODY_BYTES)["status"] == "blocked"


def test_exporter_timeout_blocks(monkeypatch):
    async def slow(request):
        await asyncio.sleep(15)
        return httpx.Response(200, text=sample())
    assert check(monkeypatch, slow)["status"] == "blocked"


def test_invalid_exporter_address_blocks(monkeypatch):
    result = check(monkeypatch, lambda req: pytest.fail("invalid URL was contacted"),
                   target(metrics_url="http://worker:abc/metrics"))
    assert result["status"] == "blocked"
    assert "URL" in result["summary"]


@pytest.mark.parametrize("unavailable", ["NaN", "+Inf", "-Inf"])
def test_invalid_values_only_disqualify_their_device(monkeypatch, unavailable):
    result = check(monkeypatch, sample() + sample('gpu="1"', unavailable))
    assert result["status"] == "pass"


def test_partial_content_cannot_verify_unique_device(monkeypatch):
    result = check(monkeypatch, sample(), status=206)
    assert result["status"] == "blocked"
    assert "206" in result["summary"]


def test_age_checked_after_all_exporters_finish(monkeypatch):
    from types import SimpleNamespace

    now = int(time.time())

    def wall_time():
        return now + clock.monotonic()

    async def respond(request):
        if request.url.host != "worker":
            await asyncio.sleep(1)
        stamp = int(wall_time())
        return httpx.Response(200, text=f'DCGM_FI_DEV_FB_USED{{gpu="0"}} 512 {stamp * 1000}\n')

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(**kw, transport=httpx.MockTransport(respond)))
    monkeypatch.setattr("giraffe.starting_gpu_memory.time", SimpleNamespace(time=wall_time))
    other = target().model_copy(update={"name": "other", "url": "https://other:8000/v1"})
    config = RunConfig(targets=[target(), other], metrics_max_age_seconds=0.5)
    readings = run_virtual(monkeypatch, check_starting_gpu_memory(config))
    assert "stale" in readings["test"]["summary"]
    assert readings["other"]["status"] == "pass"


def test_already_sent_preflight_cannot_establish_starting_conditions(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: pytest.fail("unexpected request"))
    config = RunConfig(targets=[target()])
    readings = run_virtual(monkeypatch, check_starting_gpu_memory(config, unavailable_reason="Preflight already sent."))
    assert readings["test"]["status"] == "blocked"
    assert readings["test"]["devices"][0]["reason"] == "Preflight already sent."
