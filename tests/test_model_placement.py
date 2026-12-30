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


UNSUPPORTED = {
    "vllm": "vLLM reports KV-cache usage only as a fraction, not where it loaded the model.",
    "tensorrt-llm": "TensorRT-LLM reports model memory only through its opt-in signed /memory_report, which Giraffe does not read.",
    "tgi": "TGI /info names the model but reports no device or memory.",
    "lmdeploy": "LMDeploy reports model identity only, not device or memory.",
}


@pytest.mark.parametrize("discovery,runtime,reason", [
    *[(engine, engine, reason) for engine, reason in UNSUPPORTED.items()],
    ("none", None, "Runtime discovery is not enabled.")])
async def test_unsupported_runtime_sends_no_request(monkeypatch, discovery, runtime, reason):
    from giraffe.deployment import placement_visible
    record, calls = await observe(monkeypatch, ollama(1, 1), discovery)
    assert not calls
    assert (record["state"], record["runtime"], record["source"], record["reason"]) == ("unavailable", runtime, None, reason)
    assert placement_visible(record) is (discovery != "none")
    comparison = placement_comparison(record, record)
    if discovery == "none":
        assert comparison is None
    else:
        assert comparison["baseline"]["reason"] == comparison["current"]["reason"] == reason
        assert comparison["changed"] is None and comparison["memory"] == []


def alias_row(model_id, aliases, gpu=10):
    row = llamacpp([device("device", "CUDA0", gpu)], model_id=model_id)["data"][0]
    return {**row, "aliases": aliases}


@REALTIME
@pytest.mark.parametrize("rows,state,detail", [
    ([alias_row("org/tiny-Q4.gguf", ["other", 7, "tiny"])], "observed", "org/tiny-Q4.gguf"),
    ([alias_row("a", ["tiny"]), alias_row("b", ["tiny"])], "unavailable",
     "Runtime listed the requested model more than once; placement is ambiguous."),
    ([alias_row("other", ["tiny"], gpu=0) | {"memory": None}, alias_row("tiny", [])], "observed", "tiny"),
    ([alias_row("canonical", "tiny")], "unavailable", "Runtime did not list the requested model."),
])
async def test_llamacpp_router_matches_id_then_aliases(monkeypatch, rows, state, detail):
    record, _ = await observe(monkeypatch, {"data": rows}, "llamacpp")
    assert record["state"] == state
    if state == "observed":
        assert record["placement"] == "gpu" and record["model"] == detail and record["requested_model"] == "tiny"
    else:
        assert record["reason"] == detail


GIB = 1 << 30
SGLANG_SCOPE = ("configured endpoint; one reading per data-parallel rank in reply order, ranks not identified, "
                "each measured on that rank's first tensor-parallel device; other replicas unverified")


def sglang(*usages, device="cuda", model="tiny"):
    return {"served_model_name": model, "model_path": "/home/private/weights", "api_key": SECRET, "device": device,
            "tp_size": 2, "internal_states": [{"memory_usage": {"weight": w, "kvcache": k, "graph": 0.5},
                                               "last_gen_throughput": 1.0} for w, k in usages or [(1.5, 2.25)]]}


@REALTIME
@pytest.mark.parametrize("device,location", [("cuda", "gpu"), ("cpu", "cpu"), ("npu", None)])
async def test_sglang_reports_memory_only(monkeypatch, device, location):
    record, calls = await observe(monkeypatch, sglang(device=device), "sglang")
    assert [call.url.path for call in calls] == ["/get_server_info"]
    assert record == record | {
        "state": "partial", "placement": None, "gpu_share": None, "share_basis": None, "runtime": "sglang",
        "model": "tiny", "source": "sglang /get_server_info", "scope": SGLANG_SCOPE,
        "reason": "SGLang reports device memory for the model but not a CPU/GPU split.",
        "memory": [{"measure": "weight_load_delta", "device": device, "location": location, "bytes": 3 * GIB // 2},
                   {"measure": "kv_cache_pool", "device": device, "location": location, "bytes": 9 * GIB // 4}]}
    assert record["collected_at"]
    assert "/home/private" not in json.dumps(record) and "model_path" not in json.dumps(record)


@REALTIME
async def test_sglang_records_each_data_parallel_rank_without_inventing_ranks(monkeypatch):
    record, _ = await observe(monkeypatch, sglang((1, 2), (0.001, 3)), "sglang")
    assert [(row["measure"], row["device"], row["bytes"]) for row in record["memory"]] == [
        ("weight_load_delta", "cuda", GIB), ("kv_cache_pool", "cuda", 2 * GIB),
        ("weight_load_delta", "cuda", round(0.001 * GIB)), ("kv_cache_pool", "cuda", 3 * GIB)]


@REALTIME
@pytest.mark.parametrize("weight", [0, -0.5])
async def test_sglang_omits_non_positive_readings(monkeypatch, weight):
    payload = {"served_model_name": "tiny", "device": "cpu",
               "internal_states": [{"memory_usage": {"weight": weight, "kvcache": 2}}]}
    record, _ = await observe(monkeypatch, payload, "sglang")
    assert record["state"] == "partial"
    assert record["memory"] == [{"measure": "kv_cache_pool", "device": "cpu", "location": "cpu", "bytes": 2 * GIB}]


@REALTIME
async def test_sglang_with_no_positive_readings_is_unavailable(monkeypatch):
    record, _ = await observe(monkeypatch, sglang((0, 0), (-1, 0)), "sglang")
    assert (record["state"], record["memory"]) == ("unavailable", [])
    assert record["reason"] == "Runtime reported no usable memory readings for the model."


def _padded_sglang(ranks, pad):
    payload = sglang(*[(1, 2)] * ranks)
    for state in payload["internal_states"]:
        state.update({f"server_arg_{i}": "x" * 100 for i in range(pad // 100)})
    return payload


@REALTIME
async def test_sglang_placement_reads_beyond_the_discovery_bound(monkeypatch):
    payload = _padded_sglang(8, 10_000)
    assert 64 * 1024 < len(json.dumps(payload)) < 1 << 20
    record, _ = await observe(monkeypatch, payload, "sglang")
    assert record["state"] == "partial" and len(record["memory"]) == 16


@REALTIME
async def test_oversized_placement_response_is_unavailable(monkeypatch):
    payload = _padded_sglang(8, 140_000)
    assert len(json.dumps(payload)) > 1 << 20
    record, _ = await observe(monkeypatch, payload, "sglang")
    assert (record["state"], record["memory"]) == ("unavailable", [])
    assert record["reason"] == "Runtime placement response exceeds 1 MiB."


def _without(payload, key):
    return {k: v for k, v in payload.items() if k != key}


INVALID_VALUES = "Runtime reported invalid placement values."


@REALTIME
@pytest.mark.parametrize("payload,reason", [
    (sglang(model="other"), "Runtime serves a different model than the one tested."),
    (_without(sglang(), "served_model_name"), "Runtime placement inventory unavailable or invalid."),
    ([], "Runtime placement inventory unavailable or invalid."),
    (_without(sglang(), "internal_states"), INVALID_VALUES),
    (sglang() | {"internal_states": []}, INVALID_VALUES),
    (sglang() | {"internal_states": [{"memory_usage": [1, 2]}]}, INVALID_VALUES),
    (sglang() | {"internal_states": ["x"]}, INVALID_VALUES),
    (sglang((True, 1)), INVALID_VALUES),
    (sglang((1, None)), INVALID_VALUES),
    (sglang(("1", 1)), INVALID_VALUES),
    (sglang() | {"internal_states": [{"memory_usage": {"weight": 1}}]}, INVALID_VALUES),
    (_without(sglang(), "device"), INVALID_VALUES),
], ids=range(12))
async def test_sglang_unusable_server_info_is_unavailable(monkeypatch, payload, reason):
    record, _ = await observe(monkeypatch, payload, "sglang")
    assert (record["state"], record["memory"], record["reason"]) == ("unavailable", [], reason)
    assert record["scope"] == "configured endpoint; other replicas unverified"
    assert "/home/private" not in json.dumps(record)


@pytest.mark.parametrize("usage", [(float("nan"), 1), (1, float("inf"))], ids=repr)
def test_sglang_non_finite_memory_is_invalid(usage):
    # Python's json accepts NaN/Infinity, which the mock transport refuses to send.
    from giraffe.deployment import _PlacementUnavailable, _sglang_placement
    with pytest.raises(_PlacementUnavailable, match="invalid placement values"):
        _sglang_placement(sglang(usage), config("sglang").targets[0])


@REALTIME
async def test_sglang_http_error_leaks_nothing(monkeypatch):
    record, _ = await observe(monkeypatch, {"error": SECRET, "model_path": "/home/private"}, "sglang", status=500)
    assert record["state"] == "unavailable" and "/home/private" not in json.dumps(record)


PARSED_FIELDS = {
    "sglang": ("served_model_name", "device", "internal_states", "memory_usage", "weight", "kvcache"),
    "ollama": ("models", "name", "model", "size", "size_vram"),
    "llamacpp": ("data", "id", "aliases", "status", "value", "memory", "effective", "devices", "kind", "name",
                 "model", "context", "compute"),
}


def _replace_field(value, field, bad):
    """Replace ``field`` at every depth of a JSON value."""
    if isinstance(value, dict):
        return {key: bad if key == field else _replace_field(item, field, bad) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_field(item, field, bad) for item in value]
    return value


def _valid_inventory(discovery):
    if discovery == "sglang":
        return sglang()
    if discovery == "ollama":
        return ollama(10, 10, name="tiny")
    payload = llamacpp([device("device", "CUDA0", 10)])
    payload["data"][0]["aliases"] = ["tiny"]
    return payload


@REALTIME
@pytest.mark.parametrize("bad", [[], {}, None, True, "x", 1.5], ids=repr)
@pytest.mark.parametrize("discovery,field", [(d, f) for d, fields in PARSED_FIELDS.items() for f in fields])
async def test_wrong_typed_runtime_fields_never_raise(monkeypatch, discovery, field, bad):
    record, calls = await observe(monkeypatch, _replace_field(_valid_inventory(discovery), field, bad), discovery)
    assert len(calls) == 1
    # Ollama prefers ``model`` over ``name``; an exact llama.cpp id needs no aliases, and
    # another string id still matches through the ``tiny`` alias; any string is a device name.
    if ((discovery, field) in {("ollama", "name"), ("llamacpp", "aliases")}
            or (discovery, bad) == ("llamacpp", "x") and field in {"id", "name"}):
        assert record["state"] == "observed" and record["placement"] == "gpu"
    elif discovery == "sglang" and (field, repr(bad)) in {("device", "'x'"), ("weight", "1.5"), ("kvcache", "1.5")}:
        assert record["state"] == "partial" and record["placement"] is None
    else:
        assert (record["state"], record["placement"]) == ("unavailable", None) and record["reason"]


@pytest.mark.parametrize("discovery", ["ollama", "llamacpp", "sglang"])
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
    assert placement_comparison(record(state="unavailable", runtime=None), None) is None
    assert placement_comparison(None, None) is None


def test_placement_comparison_compares_memory_only_readings():
    rows = [{"measure": "weight_load_delta", "device": "cuda", "bytes": 100},
            {"measure": "kv_cache_pool", "device": "cuda", "bytes": 50}]
    partial = record(state="partial", source="sglang /get_server_info", runtime="sglang", memory=rows)
    grown = record(state="partial", source="sglang /get_server_info", runtime="sglang",
                   memory=[rows[0], {**rows[1], "bytes": 80}])
    value = placement_comparison(grown, partial)
    assert value["changed"] is None and value["memory_note"] is None
    assert value["memory"] == [
        {"measure": "weight_load_delta", "device": "cuda", "baseline": 100, "current": 100, "difference": 0},
        {"measure": "kv_cache_pool", "device": "cuda", "baseline": 50, "current": 80, "difference": 30}]
    mixed = placement_comparison(partial, record())
    assert mixed["changed"] is None and mixed["memory"] == []
    assert mixed["memory_note"] == "Memory values come from different sources and are not compared."


def _sglang_rows(*usages):
    return [{"measure": measure, "device": "cuda", "bytes": value * GIB}
            for weight, kv in usages for measure, value in (("weight_load_delta", weight), ("kv_cache_pool", kv))]


def test_placement_comparison_skips_readings_without_worker_identity():
    def partial(*usages):
        return record(state="partial", source="sglang /get_server_info", runtime="sglang", memory=_sglang_rows(*usages))
    value = placement_comparison(partial((5, 2), (3, 1)), partial((3, 1), (5, 2)))
    assert value["memory"] == []
    assert value["memory_note"] == "Memory readings without a worker identity are not compared."


@REALTIME
async def test_placement_comparison_skips_multi_entry_rows_left_unique_by_omission(monkeypatch):
    baseline, _ = await observe(monkeypatch, sglang((0, 2), (5, 2)), "sglang")
    current, _ = await observe(monkeypatch, sglang((3, 2), (0, 2)), "sglang")
    assert all(row["identified"] is False for row in baseline["memory"] + current["memory"])
    value = placement_comparison(current, baseline)
    assert value["memory"] == []
    assert value["memory_note"] == "Memory readings without a worker identity are not compared."


def test_placement_comparison_compares_single_entry_readings():
    def partial(*usages):
        return record(state="partial", source="sglang /get_server_info", runtime="sglang", memory=_sglang_rows(*usages))
    single = placement_comparison(partial((5, 2)), partial((3, 1)))
    assert single["memory_note"] is None
    assert [row["difference"] for row in single["memory"]] == [2 * GIB, GIB]


def test_placement_comparison_with_unique_devices_is_unchanged():
    baseline = record(memory=[{"measure": "weights", "device": "CUDA0", "bytes": 100},
                              {"measure": "weights", "device": "CUDA1", "bytes": 20}], source="llamacpp /models")
    current = record(memory=[{"measure": "weights", "device": "CUDA1", "bytes": 30},
                             {"measure": "weights", "device": "CUDA0", "bytes": 90}], source="llamacpp /models")
    value = placement_comparison(current, baseline)
    assert value["memory_note"] is None
    assert value["memory"] == [{"measure": "weights", "device": "CUDA1", "baseline": 20, "current": 30, "difference": 10},
                               {"measure": "weights", "device": "CUDA0", "baseline": 100, "current": 90, "difference": -10}]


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
                 (record(state="unavailable"), record(source="llamacpp /models")),
                 (record(state="partial", source="sglang /get_server_info"), record())]:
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



def _virtual_run(monkeypatch, discovery, respond, *, endpoint_kwargs=None, declared=None, **extra):
    """Run the suite on virtual time against a SimEndpoint.

    ``respond(request, endpoint)`` answers discovery GETs; returns the report and the placement calls.
    """
    from giraffe import deployment, runner
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual
    real, calls, live = deployment.model_placement, [], {}

    async def counted(target, cfg, **kwargs):
        calls.append(target.name)
        return await real(target, cfg, **kwargs)
    monkeypatch.setattr("giraffe.deployment.model_placement", counted)

    async def handle(request):
        return await respond(request, live["endpoint"])
    monkeypatch.setattr("giraffe.deployment._discovery_client",
                        lambda *_: httpx.AsyncClient(transport=httpx.MockTransport(handle)))

    async def scenario():
        with SimEndpoint(**(endpoint_kwargs or {})) as endpoint:
            live["endpoint"] = endpoint
            cfg = RunConfig.model_validate({
                "targets": [{"name": "local", "url": endpoint.url, "model": "fake-model",
                             "deployment": {"discovery": discovery, **(declared or {})}}],
                "checks": ["correctness"], "concurrency": 2, "samples": 2, "context_limit": 2048,
                "max_output_tokens": 128, "max_requests": 150, "request_timeout_seconds": 3,
                "limits": {"min_samples": 2}, **extra})
            return await runner.run_suite(cfg), list(endpoint.requests)
    report, requests = run_virtual(monkeypatch, scenario())
    return report, requests, calls


def _placement(report):
    return report.observations["targets"]["local"]["deployment"]["model_placement"]


def _status(report, check_id="correctness"):
    return next(c.status for c in report.checks if c.id == check_id)


@pytest.mark.usefixtures("local_tokenizer")
def test_slow_placement_inventory_never_eats_the_run_budget(monkeypatch):
    def run(delay):
        async def respond(request, endpoint):
            if request.url.path != "/models":
                return httpx.Response(404, json={})
            await asyncio.sleep(delay)
            return httpx.Response(200, json=llamacpp([device("device", "CUDA0", 10)], model_id="fake-model"))
        return _virtual_run(monkeypatch, "llamacpp", respond, max_duration_seconds=1.75, metrics_timeout_seconds=2)

    control, control_requests, _ = run(0)
    slow, slow_requests, calls = run(3)
    assert _status(control) == "pass" and _placement(control)["placement"] == "gpu"
    assert _status(slow) == "pass" and len(slow_requests) == len(control_requests) > 0
    assert calls == ["local"]
    assert _placement(slow)["state"] == "unavailable" and _placement(slow)["placement"] is None


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("discovery", ["ollama", "llamacpp"])
def test_cold_model_is_read_after_the_first_successful_inference(monkeypatch, discovery):
    async def respond(request, endpoint):
        warm = bool(endpoint.requests)
        if discovery == "ollama" and request.url.path == "/api/ps":
            return httpx.Response(200, json=ollama(10, 10, name="fake-model") if warm else {"models": []})
        if discovery == "llamacpp" and request.url.path == "/models":
            return httpx.Response(200, json=llamacpp([device("device", "CUDA0", 10)], model_id="fake-model",
                                                     status="loaded" if warm else "unloaded"))
        return httpx.Response(404, json={})
    report, requests, calls = _virtual_run(monkeypatch, discovery, respond, stream=False)
    assert requests and calls == ["local"]
    assert _placement(report)["state"] == "observed" and _placement(report)["placement"] == "gpu"


@pytest.mark.usefixtures("local_tokenizer")
def test_sglang_run_saves_memory_only_placement(monkeypatch):
    async def respond(request, endpoint):
        if request.url.path == "/get_server_info":
            return httpx.Response(200, json=sglang(model="fake-model"))
        return httpx.Response(404, json={})
    report, requests, calls = _virtual_run(monkeypatch, "sglang", respond)
    assert requests and calls == ["local"] and _status(report) == "pass"
    placement = _placement(report)
    assert placement["state"] == "partial" and placement["placement"] is None and len(placement["memory"]) == 2
    assert "/home/private" not in json.dumps(report.observations)


@pytest.mark.usefixtures("local_tokenizer")
def test_run_without_successful_inference_keeps_the_default_reason(monkeypatch):
    async def respond(request, endpoint):
        return httpx.Response(200, json=llamacpp([device("device", "CUDA0", 10)], model_id="fake-model"))
    report, requests, calls = _virtual_run(monkeypatch, "llamacpp", respond, endpoint_kwargs={"mode": "http_error"})
    assert requests and calls == []
    assert _placement(report)["state"] == "unavailable"
    assert _placement(report)["reason"] == "No inference request succeeded, so placement was not observed."


@pytest.mark.usefixtures("local_tokenizer")
def test_summaries_render_when_the_run_stops_before_deployment_discovery(monkeypatch, tmp_path):
    from giraffe import runner
    from giraffe.ci_output import write_summary_md
    from giraffe.terminal_summary import print_run_summary
    from tests.virtual_clock import run_virtual

    async def scenario():
        stop = asyncio.Event()
        stop.set()
        cfg = config("llamacpp")
        return await runner.run_suite(cfg, stop_event=stop)
    report = run_virtual(monkeypatch, scenario())
    assert report.observations["targets"]["local"]["deployment"] is None
    print_run_summary(report, tmp_path / "report.json", None)
    write_summary_md(report, tmp_path / "summary.md")


@pytest.mark.usefixtures("local_tokenizer")
def test_wrong_typed_runtime_field_never_breaks_the_run(monkeypatch):
    async def respond(request, endpoint):
        return httpx.Response(200, json=llamacpp([device([], "CUDA0", 10)], model_id="fake-model"))
    report, _, calls = _virtual_run(monkeypatch, "llamacpp", respond)
    assert _status(report) == "pass" and calls == ["local"]
    assert _placement(report)["reason"] == "Runtime reported invalid placement values."


def test_no_placement_read_starts_after_run_level_collection(monkeypatch):
    from types import SimpleNamespace
    from giraffe import runner
    from tests.virtual_clock import run_virtual
    calls = []

    async def observe_placement(target, cfg, **kwargs):
        calls.append(target.name)
    monkeypatch.setattr("giraffe.deployment.model_placement", observe_placement)
    monkeypatch.setattr(runner, "request_outcome", lambda record: "ok")

    async def scenario():
        cfg = config("llamacpp")
        run = runner._Run(cfg, None, None)
        run.observations["local"]["deployment"] = {"model_placement": "default"}
        await runner._collect_placement(run, False, None)
        run._observe_placement(cfg.targets[0], SimpleNamespace())
        assert run.placement_tasks == {"local": None}
        assert run.observations["local"]["deployment"]["model_placement"] == "default"
    run_virtual(monkeypatch, scenario())
    assert calls == []


def _slow_models(monkeypatch, delay):
    original = httpx.AsyncClient

    async def respond(request):
        if request.url.path != "/models":
            return httpx.Response(404, json={})
        await asyncio.sleep(delay)
        return httpx.Response(200, json=llamacpp([device("device", "CUDA0", 10)], model_id="fake-model"))
    monkeypatch.setattr("giraffe.deployment._discovery_client",
                        lambda *_: original(transport=httpx.MockTransport(respond)))


@pytest.mark.usefixtures("local_tokenizer")
def test_slow_placement_never_delays_the_next_sequential_target(monkeypatch):
    from giraffe import runner
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual

    def run(delay):
        _slow_models(monkeypatch, delay)

        async def scenario():
            with SimEndpoint() as first, SimEndpoint() as second:
                cfg = RunConfig.model_validate({
                    "targets": [{"name": "one", "url": first.url, "model": "fake-model",
                                 "deployment": {"discovery": "llamacpp"}},
                                {"name": "two", "url": second.url, "model": "fake-model"}],
                    "checks": ["correctness"], "overlap_models": False, "context_limit": 2048,
                    "max_output_tokens": 128, "max_duration_seconds": 1.75, "metrics_timeout_seconds": 2})
                return await runner.run_suite(cfg), len(first.requests), len(second.requests)
        return run_virtual(monkeypatch, scenario())

    control, *control_counts = run(0)
    slow, *slow_counts = run(3)
    assert slow_counts == control_counts and min(control_counts) > 0
    assert all(c.status == "pass" for c in control.checks if c.id == "correctness")
    assert all(c.status == "pass" for c in slow.checks if c.id == "correctness")
    assert slow.observations["targets"]["one"]["deployment"]["model_placement"]["state"] in {"observed", "unavailable"}


@pytest.mark.usefixtures("local_tokenizer")
def test_slow_placement_never_delays_deferred_gateway_access(monkeypatch):
    from giraffe import runner
    from tests.virtual_clock import run_virtual
    monkeypatch.setenv("ALLOW_KEY", "allow-secret")
    monkeypatch.setenv("DENY_KEY", "deny-secret")
    original = httpx.AsyncClient

    def handler(request):
        if request.method != "POST":
            return httpx.Response(404)
        if request.headers.get("authorization") == "Bearer deny-secret":
            return httpx.Response(401, json={"error": {"type": "token_not_found_in_db"}})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "OK"},
                                                      "finish_reason": "stop"}]})

    def run(delay):
        _slow_models(monkeypatch, delay)
        sent = []

        def counted(request):
            sent.append(request)
            return handler(request)
        monkeypatch.setattr(httpx, "AsyncClient",
                            lambda **kw: original(transport=httpx.MockTransport(counted), **kw))
        cfg = RunConfig.model_validate({
            "targets": [{"name": "proxy", "url": "http://proxy/v1", "model": "fake-model", "route": "gateway",
                         "deployment": {"discovery": "llamacpp"},
                         "test_identities": {"allowed": {"api_key_env": "ALLOW_KEY"},
                                             "denied": {"api_key_env": "DENY_KEY"}}}],
            "checks": ["access", "gateway_access"], "stream": False, "max_duration_seconds": 1.75,
            "metrics_timeout_seconds": 2, "gateway_access": {"profile": "litellm", "cases": [
                {"name": "valid", "identity": "allowed", "expected": "allow"},
                {"name": "invalid", "identity": "denied", "expected": "deny"}]}})
        report = run_virtual(monkeypatch, runner.run_suite(cfg))
        monkeypatch.setattr(httpx, "AsyncClient", original)
        return report, len([r for r in sent if r.method == "POST"])

    control, control_sent = run(0)
    slow, slow_sent = run(3)
    assert slow_sent == control_sent == 3
    for report in (control, slow):
        assert {c.id: c.status for c in report.checks if c.id in {"access", "gateway_access"}} == {
            "access": "pass", "gateway_access": "pass"}


@pytest.mark.usefixtures("local_tokenizer")
def test_cancelled_run_leaves_no_placement_task_running(monkeypatch):
    from giraffe import runner
    started = asyncio.Event()

    async def respond(request, endpoint):
        if request.url.path != "/models":
            return httpx.Response(404, json={})
        started.set()
        await asyncio.sleep(3600)

    real_run_suite = runner.run_suite
    seen = {}

    async def cancel_after_read(cfg, **kwargs):
        task = asyncio.create_task(real_run_suite(cfg, **kwargs))
        await started.wait()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError as exc:
            report = exc.giraffe_report
        seen["pending"] = [t for t in asyncio.all_tasks() if "counted" in repr(t.get_coro())
                           and not t.done()]
        return report
    monkeypatch.setattr(runner, "run_suite", cancel_after_read)
    report, _, calls = _virtual_run(monkeypatch, "llamacpp", respond, max_duration_seconds=60,
                                    metrics_timeout_seconds=10)
    assert calls == ["local"] and seen["pending"] == []
    assert _placement(report)["reason"] == "Run stopped before placement could be observed."


def test_every_discovery_engine_has_exactly_one_placement_outcome():
    from typing import get_args

    from giraffe import deployment
    from giraffe.models import Deployment
    engines = get_args(Deployment.model_fields["discovery"].annotation)
    assert engines and "none" in engines
    for engine in engines:
        if engine != "none":
            assert (engine in deployment.PLACEMENT_RUNTIMES) != (engine in deployment._PLACEMENT_UNREPORTED), engine


def _stop_during_collection(monkeypatch, release_after=None, *, targets=("local",), finished=(), discovery="llamacpp"):
    """Set Stop 0.1 s into run-level collection while reads are pending; ``finished`` targets answer at once."""
    from giraffe import runner
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual
    stop, seen = asyncio.Event(), {}
    real_collect = runner._collect_placement

    async def collect(run, *args):
        async def stopper():
            await asyncio.sleep(.1)
            stop.set()
            seen["stop_at"] = asyncio.get_running_loop().time()
        helper = asyncio.create_task(stopper())
        await real_collect(run, *args)
        await helper
    monkeypatch.setattr(runner, "_collect_placement", collect)

    async def respond(request):
        if request.url.path != "/models":
            return httpx.Response(404, json={})
        if request.url.netloc not in seen["finished_hosts"]:
            await stop.wait()
            await asyncio.sleep(3600 if release_after is None else release_after)
        return httpx.Response(200, json=llamacpp([device("device", "CUDA0", 10)], model_id="fake-model"))
    monkeypatch.setattr("giraffe.deployment._discovery_client",
                        lambda *_: httpx.AsyncClient(transport=httpx.MockTransport(respond)))

    async def scenario():
        endpoints = [SimEndpoint() for _ in targets]
        for endpoint in endpoints:
            endpoint.__enter__()
        try:
            seen["finished_hosts"] = {httpx.URL(e.url).netloc for name, e in zip(targets, endpoints) if name in finished}
            cfg = RunConfig.model_validate({
                "targets": [{"name": name, "url": e.url, "model": "fake-model", "deployment": {"discovery": discovery}}
                            for name, e in zip(targets, endpoints)],
                "checks": ["correctness"], "stream": False, "max_duration_seconds": 15,
                "metrics_timeout_seconds": 1.25, "context_limit": 2048, "max_output_tokens": 128})
            report = await runner.run_suite(cfg, stop_event=stop)
            seen["after_stop"] = asyncio.get_running_loop().time() - seen["stop_at"]
            seen["pending"] = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
            return report, [len(e.requests) for e in endpoints]
        finally:
            for endpoint in endpoints:
                endpoint.__exit__(None, None, None)
    report, counts = run_virtual(monkeypatch, scenario())
    return report, counts, seen


STOPPED = "Run stopped before placement could be observed."


def _outcome(report):
    return (report.observations.get("stop_cause"), str(report.overall), report.abort_reason,
            {c.id: c.status for c in report.checks})


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("release_after", [None, .25])
def test_stop_during_placement_collection_cancels_the_pending_read(monkeypatch, release_after):
    control, control_counts, _ = _stop_during_collection(monkeypatch, discovery="none")
    report, counts, seen = _stop_during_collection(monkeypatch, release_after)
    assert counts == control_counts == [6] and _status(report) == "pass"
    assert _outcome(report) == _outcome(control)
    assert _placement(report)["state"] == "unavailable" and _placement(report)["reason"] == STOPPED
    assert seen["after_stop"] < .2 and seen["pending"] == []


@pytest.mark.usefixtures("local_tokenizer")
def test_stop_during_collection_keeps_reads_that_finished_first(monkeypatch):
    names = ("one", "two", "three")
    control, _, _ = _stop_during_collection(monkeypatch, targets=names, discovery="none")
    report, counts, seen = _stop_during_collection(monkeypatch, targets=names, finished=("one",))
    places = {name: report.observations["targets"][name]["deployment"]["model_placement"] for name in names}
    assert counts == [6, 6, 6] and _outcome(report) == _outcome(control)
    assert places["one"]["state"] == "observed"
    assert places["two"]["reason"] == places["three"]["reason"] == STOPPED
    assert seen["after_stop"] < .2 and seen["pending"] == []


def _instant_inventory(monkeypatch):
    async def respond(request):
        return httpx.Response(200, json=llamacpp([device("device", "CUDA0", 10)], model_id="fake-model"))
    monkeypatch.setattr("giraffe.deployment._discovery_client",
                        lambda *_: httpx.AsyncClient(transport=httpx.MockTransport(respond)))


def _cfg(url, discovery, **extra):
    return RunConfig.model_validate({
        "targets": [{"name": "local", "url": url, "model": "fake-model", "deployment": {"discovery": discovery}}],
        "checks": ["correctness"], "stream": False, "context_limit": 2048, "max_output_tokens": 128,
        "max_duration_seconds": 15, "metrics_timeout_seconds": 1.25, **extra})


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("discovery", ["llamacpp", "none"])
def test_stop_after_inference_never_changes_the_outcome(monkeypatch, discovery):
    from giraffe import resources, runner
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual
    _instant_inventory(monkeypatch)
    stop = asyncio.Event()
    real_set_phase = resources.PhaseSampler.set_phase

    def set_phase(self, phase):
        real_set_phase(self, phase)
        if phase == "scoring":
            stop.set()
    monkeypatch.setattr(resources.PhaseSampler, "set_phase", set_phase)

    async def scenario():
        with SimEndpoint() as endpoint:
            return await runner.run_suite(_cfg(endpoint.url, discovery), stop_event=stop)
    report = run_virtual(monkeypatch, scenario())
    assert stop.is_set() and _status(report) == "pass" and report.observations.get("stop_cause") is None
    if discovery == "none":
        assert _placement(report)["reason"] == "Runtime discovery is not enabled."
    else:
        assert _placement(report)["state"] == "observed"


def _interrupt_mid_inference(monkeypatch, outer_cancel):
    from giraffe import runner
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual
    _instant_inventory(monkeypatch)

    async def scenario():
        stop = asyncio.Event()
        with SimEndpoint(first_token_delay=0.2) as endpoint:
            cfg = _cfg(endpoint.url, "llamacpp", samples=30, concurrency=1, limits={"min_samples": 2})
            task = asyncio.create_task(runner.run_suite(cfg, stop_event=stop))
            while len(endpoint.requests) < 4:
                await asyncio.sleep(.01)
            task.cancel() if outer_cancel else stop.set()
            try:
                return await task
            except asyncio.CancelledError as exc:
                return exc.giraffe_report
    return run_virtual(monkeypatch, scenario())


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("outer_cancel", [False, True])
def test_interrupt_during_inference_keeps_a_finished_read(monkeypatch, outer_cancel):
    report = _interrupt_mid_inference(monkeypatch, outer_cancel)
    assert _placement(report)["state"] == "observed"


class _CancelSuiteWhenWaitIsCancelled(asyncio.Event):
    """An outer cancellation landing while collection tears down its Stop helper."""
    suite = None

    async def wait(self):
        try:
            await super().wait()
        except asyncio.CancelledError:
            if self.suite is not None and not self.suite.done():
                self.suite.cancel()
                self.suite = None
            raise


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("discovery", ["none", "llamacpp"])
def test_cancel_during_collection_teardown_still_returns_a_report(monkeypatch, discovery):
    from giraffe import runner
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual
    _instant_inventory(monkeypatch)

    async def scenario():
        with SimEndpoint() as endpoint:
            stop = _CancelSuiteWhenWaitIsCancelled()
            task = asyncio.create_task(runner.run_suite(_cfg(endpoint.url, discovery), stop_event=stop))
            stop.suite = task
            try:
                return await task
            except asyncio.CancelledError as exc:
                return getattr(exc, "giraffe_report", None)
    assert run_virtual(monkeypatch, scenario()) is not None


def _held_inventory_run(monkeypatch, discovery, **extra):
    from giraffe import runner
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual

    async def respond(request):
        if request.url.path != "/models":
            return httpx.Response(404, json={})
        await asyncio.sleep(3600)
    monkeypatch.setattr("giraffe.deployment._discovery_client",
                        lambda *_: httpx.AsyncClient(transport=httpx.MockTransport(respond)))

    async def scenario():
        with SimEndpoint() as endpoint:
            return await runner.run_suite(_cfg(endpoint.url, discovery, **extra))
    return run_virtual(monkeypatch, scenario())


@pytest.mark.usefixtures("local_tokenizer")
def test_deadline_cutting_a_pending_read_saves_the_stopped_reason(monkeypatch):
    budget = {"max_duration_seconds": 1, "metrics_timeout_seconds": 5}
    control = _held_inventory_run(monkeypatch, "none", **budget)
    report = _held_inventory_run(monkeypatch, "llamacpp", **budget)
    assert _placement(report)["reason"] == STOPPED
    assert _outcome(report) == _outcome(control)


@pytest.mark.usefixtures("local_tokenizer")
def test_metrics_timeout_before_the_deadline_keeps_the_generic_reason(monkeypatch):
    report = _held_inventory_run(monkeypatch, "llamacpp", max_duration_seconds=15, metrics_timeout_seconds=.5)
    assert _placement(report)["reason"] == "Runtime placement inventory unavailable or invalid."
