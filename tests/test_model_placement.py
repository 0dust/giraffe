import asyncio
import json
import time

import httpx
import pytest

from giraffe.deployment import model_placement, model_residency, placement_comparison
from giraffe.models import RunConfig

REALTIME = pytest.mark.realtime(reason="runtime discovery requests run under a real-loop timeout")
SECRET = "sk-placement-secret-value"
OLLAMA_REASON = "Runtime reported placement for the requested model."


def config(discovery="ollama", model="tiny", **kwargs):
    return RunConfig(targets=[{"name": "local", "model": model, "url": "http://server/v1", "api_key_env": "PLACEMENT_KEY",
                               "deployment": {"discovery": discovery}}], checks=["correctness"], **kwargs)


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("PLACEMENT_KEY", SECRET)


def inventory(monkeypatch, payload, status=200):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(status, json=payload)
    monkeypatch.setattr("giraffe.deployment._discovery_client",
                        lambda *_: httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    return calls


async def observe(monkeypatch, payload, discovery="ollama", model="tiny", status=200):
    calls = inventory(monkeypatch, payload, status)
    cfg = config(discovery, model)
    record = await model_placement(cfg.targets[0], cfg)
    assert SECRET not in json.dumps(record)
    return record, calls


def ollama(size, vram, name="tiny:latest"):
    return {"models": [{"name": name, "model": name, "size": size, "size_vram": vram, "digest": "abc"}]}


@REALTIME
@pytest.mark.parametrize("size,vram,placement,share", [
    (4_000_000_000, 0, "cpu", 0.0), (4_000_000_000, 4_000_000_000, "gpu", 1.0),
    (6591830464, 5333539264, "mixed", 5333539264 / 6591830464)])
async def test_ollama_placement_follows_processor_column(monkeypatch, size, vram, placement, share):
    record, calls = await observe(monkeypatch, ollama(size, vram))
    assert [(r.method, r.url.path) for r in calls] == [("GET", "/api/ps")]
    assert calls[0].headers["authorization"] == f"Bearer {SECRET}"
    assert record["state"] == "observed" and record["placement"] == placement and record["gpu_share"] == share
    assert record["share_basis"] == "total_allocation" and record["runtime"] == "ollama"
    assert record["model"] == "tiny:latest" and record["requested_model"] == "tiny"
    assert record["source"] == "ollama /api/ps" and record["collected_at"] and record["reason"] == OLLAMA_REASON
    assert record["memory"] == [
        {"measure": "total_allocation", "device": None, "location": None, "bytes": size},
        {"measure": "gpu_allocation", "device": None, "location": "gpu", "bytes": vram}]


@REALTIME
@pytest.mark.parametrize("payload,reason", [
    ({"models": []}, "Requested model was not loaded when placement was observed."),
    ({"models": [{"name": "other", "size": 1, "size_vram": 0}]}, "Requested model was not loaded when placement was observed."),
    ({"models": ollama(10, 0)["models"] + [{"model": "library/tiny", "size": 10, "size_vram": 10}]},
     "Runtime listed the requested model more than once; placement is ambiguous."),
    (ollama(10, 11), "Runtime reported invalid placement values."),
    (ollama(10, -1), "Runtime reported invalid placement values."),
    (ollama(10, True), "Runtime reported invalid placement values."),
    (ollama(0, 0), "Runtime reported invalid placement values."),
    (ollama(True, 0), "Runtime reported invalid placement values."),
    ({"models": [{"name": "tiny", "size": 10}]}, "Runtime reported invalid placement values."),
    ({}, "Runtime placement inventory unavailable or invalid."),
    ({"models": [42]}, "Runtime placement inventory unavailable or invalid."),
])
async def test_ollama_unclassifiable_inventory_is_unavailable(monkeypatch, payload, reason):
    record, calls = await observe(monkeypatch, payload)
    assert len(calls) == 1
    assert (record["state"], record["placement"], record["gpu_share"], record["memory"]) == ("unavailable", None, None, [])
    assert record["reason"] == reason and record["source"] == "ollama /api/ps"


@REALTIME
async def test_http_error_is_unavailable_and_leaks_nothing(monkeypatch):
    record, _ = await observe(monkeypatch, {"error": SECRET}, status=500)
    assert record["state"] == "unavailable"
    assert record["reason"] == "Runtime placement inventory unavailable or invalid."


def device(kind, name, model, context=0, compute=0):
    return {"kind": kind, "name": name, "total": 99, "free": 98, "model": model, "context": context, "compute": compute}


def llamacpp(devices, *, status="loaded", model_id="tiny", effective=True):
    memory = {"status": "measured", "min": {"devices": []}, "max": {"devices": []},
              "effective": {"n_ctx": 131072, "devices": devices} if effective else None}
    return {"data": [{"id": model_id, "path": "/home/private/models/tiny.gguf", "status": {"value": status},
                      "memory": memory}]}


@REALTIME
@pytest.mark.parametrize("devices,placement,share", [
    ([device("device", "CUDA0", 4986635264, 536870912, 301989888), device("host", "Host", 0)], "gpu", 1.0),
    ([device("host", "Host", 263454720, 0, 16793600)], "cpu", 0.0),
    ([device("device", "CUDA0", 4986635264, 536870912, 301989888), device("host", "Host", 263454720, 0, 16793600)],
     "mixed", 4986635264 / (4986635264 + 263454720)),
])
async def test_llamacpp_placement_uses_effective_device_weights(monkeypatch, devices, placement, share):
    record, calls = await observe(monkeypatch, llamacpp(devices), "llamacpp")
    assert [(r.method, r.url.path) for r in calls] == [("GET", "/models")]
    assert record["state"] == "observed" and record["placement"] == placement and record["gpu_share"] == share
    assert record["share_basis"] == "weights" and record["source"] == "llamacpp /models" and record["model"] == "tiny"
    text = json.dumps(record)
    assert "/home/private" not in text and '"total"' not in text and '"free"' not in text
    expected = [{"measure": measure, "device": d["name"], "location": "gpu" if d["kind"] == "device" else "cpu",
                 "bytes": d[key]} for d in devices
                for key, measure in (("model", "weights"), ("context", "context_cache"), ("compute", "compute_buffers"))]
    assert record["memory"] == expected


@REALTIME
@pytest.mark.parametrize("payload,reason", [
    (llamacpp([device("device", "CUDA0", 1)], status="unloaded"), "Requested model was not loaded when placement was observed."),
    (llamacpp([device("device", "CUDA0", 1)], effective=False),
     "Runtime did not report the loaded model's device memory (llama.cpp router with --models-memory-margin)."),
    (llamacpp([]), "Runtime did not report the loaded model's device memory (llama.cpp router with --models-memory-margin)."),
    (llamacpp([device("accelerator", "X", 1)]), "Runtime reported invalid placement values."),
    (llamacpp([device("device", "CUDA0", -1)]), "Runtime reported invalid placement values."),
    (llamacpp([{**device("device", "CUDA0", 1), "context": "big"}]), "Runtime reported invalid placement values."),
    (llamacpp([device("device", "CUDA0", 0), device("host", "Host", 0)]), "Runtime reported invalid placement values."),
    (llamacpp([device("device", "CUDA0", 1)], model_id="other"), "Runtime did not list the requested model."),
    ({"data": llamacpp([device("device", "CUDA0", 1)])["data"] * 2},
     "Runtime listed the requested model more than once; placement is ambiguous."),
    ({"object": "list"}, "Runtime placement inventory unavailable or invalid."),
])
async def test_llamacpp_unclassifiable_inventory_is_unavailable(monkeypatch, payload, reason):
    record, calls = await observe(monkeypatch, payload, "llamacpp")
    assert len(calls) == 1
    assert (record["state"], record["placement"], record["memory"], record["reason"]) == ("unavailable", None, [], reason)
    assert "/home/private" not in json.dumps(record)


@pytest.mark.parametrize("discovery,runtime,reason", [
    ("vllm", "vllm", "This runtime does not report model placement."),
    ("none", None, "Runtime discovery is not enabled.")])
async def test_unsupported_runtime_sends_no_request(monkeypatch, discovery, runtime, reason):
    record, calls = await observe(monkeypatch, ollama(1, 1), discovery)
    assert not calls
    assert (record["state"], record["runtime"], record["source"], record["reason"]) == ("unavailable", runtime, None, reason)


@pytest.mark.parametrize("discovery", ["ollama", "llamacpp"])
async def test_stopped_or_expired_run_sends_no_request(monkeypatch, discovery):
    calls = inventory(monkeypatch, ollama(1, 1))
    cfg = config(discovery)
    stop = asyncio.Event()
    stop.set()
    for kwargs in [{"deadline": time.monotonic() - 1}, {"stop": stop}]:
        record = await model_placement(cfg.targets[0], cfg, **kwargs)
        assert record["state"] == "unavailable" and record["reason"] == "Run stopped before placement could be observed."
    assert not calls
    # Residency shares the request plumbing and keeps its own wording.
    if discovery == "ollama":
        assert (await model_residency(cfg.targets[0], cfg, stop=stop))["reason"] == "Run stopped before residency could be observed."


def record(placement="gpu", share=1.0, source="ollama /api/ps", memory=None, state="observed", runtime="ollama"):
    return {"state": state, "placement": placement if state == "observed" else None, "gpu_share": share,
            "runtime": runtime, "source": source,
            "memory": memory if memory is not None else [{"measure": "total_allocation", "device": None, "bytes": 100},
                                                         {"measure": "gpu_allocation", "device": None, "bytes": 100}]}


def test_placement_comparison_compares_only_matching_memory():
    baseline = record(memory=[{"measure": "weights", "device": "CUDA0", "bytes": 100},
                              {"measure": "weights", "device": "Host", "bytes": 5}], source="llamacpp /models")
    current = record("mixed", 0.5, memory=[{"measure": "weights", "device": "CUDA0", "bytes": 60},
                                           {"measure": "weights", "device": "CUDA1", "bytes": 40}], source="llamacpp /models")
    value = placement_comparison(current, baseline)
    assert value["changed"] is True and value["baseline"] is baseline and value["current"] is current
    assert value["memory"] == [{"measure": "weights", "device": "CUDA0", "baseline": 100, "current": 60, "difference": -40}]
    assert value["memory_note"] is None
    assert placement_comparison(record(), record())["changed"] is False
    assert placement_comparison(record(share=0.9), record())["changed"] is True


def test_placement_comparison_never_mixes_sources_or_invents_changes():
    other = placement_comparison(record(source="llamacpp /models"), record())
    assert other["memory"] == [] and other["memory_note"] == "Memory values come from different sources and are not compared."
    one_side = placement_comparison(record(state="unavailable"), record())
    assert one_side["changed"] is None and one_side["baseline"] and one_side["current"] and one_side["memory"] == []
    assert placement_comparison(record(), None)["baseline"] is None
    assert placement_comparison(record(state="unavailable", runtime="vllm"), None) is None
    assert placement_comparison(None, None) is None


def test_placement_never_changes_the_comparison_outcome():
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import make_report

    def compared(current_record, baseline_record):
        current, old = make_report(), make_report("baseline")
        for value, placed in ((current, current_record), (old, baseline_record)):
            if placed is not None:
                value.observations.setdefault("targets", {}).setdefault("local", {})["deployment"] = {
                    "model_placement": placed}
        result = compare_baseline(current, old)
        target = result.baseline["targets"][0]
        outcome = {key: target[key] for key in ("status", "reasons", "reason_details", "comparability", "summary")}
        checks = [(c.id, c.status, c.summary) for c in result.checks]
        return outcome, checks, result.overall, target["placement"]

    plain = compared(None, None)
    assert plain[3] is None
    for pair in [(record(), None), (None, record()), (record("cpu", 0.0), record()),
                 (record(state="unavailable"), record(source="llamacpp /models"))]:
        changed = compared(*pair)
        assert changed[3] is not None
        assert changed[:3] == plain[:3]


@pytest.mark.realtime(reason="runs the suite against a socket FakeEndpoint")
@pytest.mark.usefixtures("local_tokenizer")
async def test_run_saves_one_placement_per_run(monkeypatch, tmp_path):
    from tests.fake_endpoint import FakeEndpoint
    from tests.test_workloads import config as run_config
    from giraffe.runner import run_suite
    from giraffe.reporting import write_report, reproduction_export
    placements = iter(["cpu", "gpu"])
    calls = []

    async def observe_placement(target, cfg, **kwargs):
        calls.append(target.name)
        return {"state": "observed", "placement": next(placements), "target": target.name}
    monkeypatch.setattr("giraffe.deployment.model_placement", observe_placement)
    with FakeEndpoint() as endpoint:
        cfg = run_config(endpoint, checks=["correctness"])
        first = await run_suite(cfg)
        second = await run_suite(cfg)
    assert calls == ["local", "local"]
    assert first.observations["targets"]["local"]["deployment"]["model_placement"]["placement"] == "cpu"
    assert second.observations["targets"]["local"]["deployment"]["model_placement"]["placement"] == "gpu"
    write_report(first, tmp_path)
    assert reproduction_export(first)["deployments"]["local"]["model_placement"]["placement"] == "cpu"
