"""The engine table is complete, matches the code that must exist, and drives every engine list."""

import asyncio
import json
import subprocess
import sys
from dataclasses import replace
from typing import get_args

import httpx
import pytest
import yaml

from giraffe import clock, engines as engine_table, telemetry
from giraffe.backend_cancellation import KNOWN_UNSUPPORTED_RUNTIMES, SUPPORTED_RUNTIMES
from giraffe.capabilities import capabilities
from giraffe.cli_parser import parser
from giraffe.deployment import snapshot
from giraffe.engines import ENGINES, Engine
from giraffe.init_config import write_config
from giraffe.models import Deployment, RunConfig, Target
from tests.test_run_limits_phase6_ui import Markup, rendered_form
from tests.virtual_clock import run_virtual

READABLE_PROFILES = {*telemetry.PROFILE_METRICS, "mtplx"}


def discover(monkeypatch, value):
    """Requested paths and the snapshot, or the error, for a discovery setting that skipped validation."""
    actual, seen = httpx.AsyncClient, []

    def respond(request):
        seen.append(request.url.path)
        return httpx.Response(404)

    target = Target(name="local", url="http://localhost:8000/v1", model="m")
    target = target.model_copy(update={"deployment": target.deployment.model_copy(update={"discovery": value})})

    async def collect():
        return await snapshot(target, RunConfig(targets=[Target(name="local", url=target.url, model="m")]),
                              clock.monotonic() + 5, asyncio.Event())

    with monkeypatch.context() as patch:
        patch.setattr(httpx, "AsyncClient", lambda **kw: actual(**kw, transport=httpx.MockTransport(respond)))
        try:
            return seen, run_virtual(patch, collect())
        except NotImplementedError as error:
            return seen, error


def problems(engines, monkeypatch):
    found = []
    for field, values in (("id", [e.id for e in engines]), ("name", [e.name for e in engines]),
                          ("profile", [p for e in engines for p in e.metrics_profiles]),
                          ("discovery", [e.discovery for e in engines if e.discovery])):
        found += [f"repeated {field} {value}" for value in sorted({v for v in values if values.count(v) > 1})]
    for engine in engines:
        def report(problem):
            found.append(f"{engine.id}: {problem}")
        if not engine.id or not engine.name:
            report("missing ID or name")
        for reason in (engine.init_omitted, engine.quick_fill_omitted):
            if reason is not None and not reason.strip():
                report("blank omission reason")
        if engine.init_omitted is None and not (engine.port and engine.metrics_profiles):
            report("init needs a port and metrics profile, or a reason")
        if engine.quick_fill_omitted is None and not engine.port:
            report("Quick fill needs a port, or a reason")
        if engine.quick_fill_sets_profile and not engine.metrics_profiles:
            report("Quick fill has no profile to set")
        if engine.reads_metrics and not engine.metrics_profiles:
            report("reads metrics without a profile")
        for profile in engine.metrics_profiles:
            if engine.reads_metrics != (profile in READABLE_PROFILES):
                report(f"reads_metrics does not match telemetry for {profile}")
        if engine.server_stop not in {"confirmed", "capacity_only", "unsupported", None}:
            report("unknown server_stop")
        if engine.discovery:
            if engine.discovery != engine.id:
                report("discovery differs from the ID recorded as the runtime engine")
            if isinstance(discover(monkeypatch, engine.discovery)[1], NotImplementedError):
                report("discovery has no branch")
    return found


def test_engine_table_is_complete_and_matches_the_code(monkeypatch):
    assert problems(ENGINES, monkeypatch) == []
    assert READABLE_PROFILES <= {profile for engine in ENGINES for profile in engine.metrics_profiles}


ENGINE = Engine(id="future", name="Future", port=9000, metrics_profiles=("future",), reads_metrics=False,
                discovery=None, server_stop=None)


@pytest.mark.parametrize("entry,expected", [
    (replace(ENGINE, name=""), "missing ID or name"),
    (replace(ENGINE, port=None), "init needs a port"),
    (replace(ENGINE, port=None), "Quick fill needs a port"),
    (replace(ENGINE, metrics_profiles=()), "init needs a port and metrics profile"),
    (replace(ENGINE, init_omitted=" "), "blank omission reason"),
    (replace(ENGINE, id="vllm"), "repeated id vllm"),
    (replace(ENGINE, name="vLLM"), "repeated name vLLM"),
    (replace(ENGINE, metrics_profiles=("vllm-v1",), reads_metrics=True), "repeated profile vllm-v1"),
    (replace(ENGINE, discovery="vllm"), "repeated discovery vllm"),
    (replace(ENGINE, reads_metrics=True), "reads_metrics does not match telemetry for future"),
    (replace(ENGINE, discovery="future"), "discovery has no branch"),
    (replace(ENGINE, server_stop="maybe"), "unknown server_stop"),
])
def test_engine_table_check_reports_a_broken_entry(monkeypatch, entry, expected):
    assert any(expected in problem for problem in problems((*ENGINES, entry), monkeypatch))


def test_a_required_engine_fact_has_no_default():
    with pytest.raises(TypeError, match="server_stop"):
        Engine(id="future", name="Future", port=9000, metrics_profiles=("future",), reads_metrics=False, discovery=None)


def test_accepted_values_are_unchanged():
    discovery = get_args(Deployment.model_fields["discovery"].annotation)
    profiles = get_args(Target.model_fields["metrics_profile"].annotation)
    assert sorted(discovery) == sorted(["none", "ollama", "vllm", "sglang", "llamacpp", "tensorrt-llm", "lmdeploy", "tgi"])
    assert sorted(profiles) == sorted(["unknown", "vllm-v1", "vllm-legacy", "ollama", "sglang", "llamacpp",
                                       "tensorrt-llm", "lmdeploy", "tgi", "mtplx", "mlx-lm"])
    commands = next(action for action in parser()._actions if action.dest == "command").choices
    choices = {(name, action.dest): action for name in ("init", "run") for action in commands[name]._actions}
    assert sorted(choices["init", "engine"].choices) == sorted([
        "ollama", "vllm", "sglang", "llamacpp", "tgi", "lmdeploy", "tensorrt-llm", "mlx-lm"])
    assert choices["init", "engine"].default == "ollama"
    assert choices["run", "metrics_profile"].choices == profiles
    assert choices["run", "runtime_discovery"].choices == discovery
    with pytest.raises(ValueError):
        Deployment(discovery="future-engine")
    with pytest.raises(ValueError):
        Target(name="a", url="http://localhost/v1", model="m", metrics_profile="lmstudio")


@pytest.mark.parametrize("engine,port,profile", [
    ("ollama", 11434, "ollama"), ("vllm", 8000, "vllm-v1"), ("sglang", 30000, "sglang"),
    ("llamacpp", 9931, "llamacpp"), ("tgi", 8080, "tgi"), ("lmdeploy", 23333, "lmdeploy"),
    ("tensorrt-llm", 8000, "tensorrt-llm"), ("mlx-lm", 8080, "mlx-lm"),
])
def test_init_writes_the_documented_address_and_profile(engine, port, profile, tmp_path):
    output = tmp_path / "giraffe.yaml"
    write_config(output, engine=engine)
    assert yaml.safe_load(output.read_text())["targets"][0] == {
        "name": engine, "url": f"http://127.0.0.1:{port}/v1", "model": "replace-with-served-model-id",
        "metrics_profile": profile}


def test_server_stop_support_is_unchanged():
    assert SUPPORTED_RUNTIMES == {"sglang", "vllm", "ollama"}
    assert KNOWN_UNSUPPORTED_RUNTIMES == {"llamacpp", "tensorrt-llm", "lmdeploy", "tgi", "mlx-lm"}


def test_describe_lists_what_giraffe_supports_for_each_engine():
    rows = {row["id"]: row for row in capabilities()["engines"]}
    assert list(rows) == [engine.id for engine in ENGINES]
    assert rows["vllm"] == {
        "id": "vllm", "name": "vLLM", "default_port": 8000, "metrics_profiles": ["vllm-v1", "vllm-legacy"],
        "reads_metrics": True, "discovery": "vllm", "server_stop": "confirmed", "quick_fill_sets_profile": False,
        "init_omitted": None, "quick_fill_omitted": None}
    assert rows["ollama"]["server_stop"] == "capacity_only"
    for engine in ("lmstudio", "mtplx"):
        assert rows[engine]["server_stop"] is None and rows[engine]["discovery"] is None
    # The only difference between the engines init and Quick fill offer, with its reason.
    differs = {name for name, row in rows.items() if (row["init_omitted"] is None) != (row["quick_fill_omitted"] is None)}
    assert differs == {"lmstudio"} and "metrics profile" in rows["lmstudio"]["init_omitted"]
    assert rows["mtplx"]["init_omitted"] and rows["mtplx"]["quick_fill_omitted"]


def test_discovery_without_a_branch_raises_before_any_request(monkeypatch):
    seen, error = discover(monkeypatch, "future-engine")
    assert isinstance(error, NotImplementedError) and "future-engine" in str(error)
    assert seen == []
    seen, result = discover(monkeypatch, "vllm")
    assert seen == ["/version"] and result["discovery"][0]["status"] == "unavailable"


@pytest.mark.realtime(reason="imports Giraffe with a changed engine table in a subprocess")
def test_one_table_entry_adds_an_engine_that_uses_existing_features(tmp_path):
    """Import Giraffe with one more entry in the table's source and read every derived list."""
    script = '''
import json, sys, types
from pathlib import Path
import giraffe
path = Path(giraffe.__file__).with_name("engines.py")
source = path.read_text(encoding="utf-8")
assert source.count("ENGINES = (\\n    Engine(") == 1
source = source.replace("ENGINES = (\\n", """ENGINES = (
    Engine(id="future", name="Future Engine", port=9000, metrics_profiles=("future-v1",), reads_metrics=False,
           discovery=None, server_stop="unsupported"),
""")
module = types.ModuleType("giraffe.engines")
sys.modules["giraffe.engines"] = giraffe.engines = module
exec(compile(source, str(path), "exec"), module.__dict__)

from giraffe import backend_cancellation, capabilities, check_verdicts
from giraffe.cli_parser import parser
from giraffe.init_config import write_config
from giraffe.models import RunConfig, Target
output = Path(sys.argv[1])
write_config(output, engine=parser().parse_args(["init", "--engine", "future"]).engine)
import yaml
target = Target.model_validate(yaml.safe_load(output.read_text(encoding="utf-8"))["targets"][0])
run = parser().parse_args(["run", "--metrics-profile", "future-v1"])
blocker = backend_cancellation.server_stop_blocker(RunConfig(targets=[target]), target)
server = {"status": "inconclusive", "reason": blocker[0], "runtime": blocker[1]}
print(json.dumps({
    "url": target.url, "profile": target.metrics_profile, "run": run.metrics_profile, "blocker": blocker,
    "reason": backend_cancellation.server_stop_reason({}, server).model_dump(mode="json"),
    "name": check_verdicts.engine_subject(check_verdicts._engine_key(target.metrics_profile)),
    "described": capabilities.capabilities()["engines"][0]["id"]}))
'''
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path / "giraffe.yaml")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    reason = result.pop("reason")
    assert result == {"url": "http://127.0.0.1:9000/v1", "profile": "future-v1", "run": "future-v1",
                      "blocker": ["runtime_unsupported", "future"], "name": "Future Engine", "described": "future"}
    assert reason["code"] == "backend_unverified"
    assert reason["params"] == {"backend_cause": "runtime_unsupported", "runtime": "future"}
    assert "future" not in engine_table.INIT_ENGINES


@pytest.mark.realtime(reason="runs the UI in a Node subprocess")
def test_connect_step_lists_engines_from_the_table():
    markup = Markup(rendered_form())
    buttons = [node["data-runtime"] for node in markup.nodes if node.get("data-action") == "runtime-shortcut"]
    assert buttons == ["Ollama", "vLLM", "SGLang", "LM Studio", "llama.cpp", "mlx-lm", "TGI", "LMDeploy", "TensorRT-LLM"]
    servers, = markup.named("runtime_discovery")
    for name in ("Not set", "Ollama", "llama.cpp", "vLLM", "SGLang", "TensorRT-LLM", "LMDeploy", "TGI"):
        assert name in servers["text"]
    assert "LM Studio" not in servers["text"] and "MTPLX" not in servers["text"]
