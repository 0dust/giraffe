"""Exercise a wheel installed in a fresh environment, outside the checkout."""

import asyncio
from contextlib import asynccontextmanager
import hashlib
from importlib import metadata, resources
import os
from pathlib import Path
import re
from runpy import run_path
import socket
import subprocess
import sys
import sysconfig
import tempfile
from urllib.parse import parse_qs, urljoin, urlsplit
from unittest.mock import patch

import giraffe
import httpx
from giraffe.models import RunConfig, RunReport, Target


def check_builtin_tokenizer(data):
    encoding = data.joinpath("o200k_base.tiktoken").read_bytes()
    expected_hash = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
    if hashlib.sha256(encoding).hexdigest() != expected_hash:
        raise RuntimeError("Installed built-in tokenizer encoding is missing or corrupted")
    notices = data.joinpath("THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    for required in (expected_hash, "MIT License", "Copyright (c) 2022 OpenAI, Shantanu Jain"):
        if required not in notices:
            raise RuntimeError("Installed tokenizer third-party notices are missing or incomplete")
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "home"
        cache = Path(directory) / "cache"
        home.mkdir(mode=0o500)
        cache.mkdir(mode=0o500)
        environment = dict(os.environ, HOME=str(home), XDG_CACHE_HOME=str(cache),
                           TIKTOKEN_CACHE_DIR=str(cache))
        try:
            subprocess.run([sys.executable, "-c", '''
import os
import socket
def blocked(*args, **kwargs):
    raise AssertionError("Built-in tokenizer attempted network access")
class BlockedSocket(socket.socket):
    def __new__(cls, *args, **kwargs):
        return blocked()
socket.socket = BlockedSocket
socket.create_connection = blocked
from giraffe.local_tokenizer import _builtin_encoding
environment = dict(os.environ)
encoding = _builtin_encoding()
text = "Giraffe tokenizes offline. 🦒"
assert encoding.decode(encoding.encode(text)) == text
assert dict(os.environ) == environment, "Built-in tokenizer changed the environment"
'''], check=True, timeout=30, env=environment)
            if any(home.iterdir()) or any(cache.iterdir()):
                raise RuntimeError("Built-in tokenizer wrote to home or cache")
        finally:
            home.chmod(0o700)
            cache.chmod(0o700)


def check_builtin_questions():
    from giraffe.capabilities import capabilities
    from giraffe.fixtures import builtin_fixtures
    from giraffe.question_data import data, pack, text
    from giraffe.tool_checks import default_tool_fixture

    for name in ("short.json", "correctness.json", "structured-json.json", "copy.json",
                 "limits.json", "traffic.json", "consistency.json", "probes.json",
                 "sample-questions.json", "sample-pack.json"):
        pack(name)
    for name in ("context.json", "sessions.json", "consistency-fragments.json", "prefix.json",
                 "load.json", "tool.json", "editor-defaults.json"):
        if not data(name):
            raise RuntimeError(f"Installed question data is empty: {name}")
    if not text("judge.txt").strip():
        raise RuntimeError("Installed judge prompt is empty: judge.txt")

    config = RunConfig(targets=[Target(name="local", url="http://localhost/v1", model="package-smoke")],
                       checks=["serving", "correctness", "json", "cancellation"])
    fixtures = builtin_fixtures(config)
    if [(spec.fixture_id, spec.expected) for spec in fixtures["correctness"]] != [
        ("correctness.extraction.v2", "T8R2"),
        ("correctness.arithmetic.v1", "25"),
        ("correctness.classification.v1", "B"),
    ] or fixtures["json"][0].expected != {"label": "J6Q2", "count": 3, "ready": True}:
        raise RuntimeError("Installed built-in fixtures did not resolve the expected cases")
    stop_control = next(spec for spec in fixtures["limits"] if spec.scenario == "stop_control")
    if stop_control.expected != {"text": "blue [END] green"}:
        raise RuntimeError("Installed cancellation fixtures did not resolve the stop control")
    if not default_tool_fixture().expected_calls:
        raise RuntimeError("Installed tool fixture did not resolve its expected call")

    info = capabilities(config)
    datasets = info["datasets"]
    if not (datasets["sample_questions"] and datasets["sample_pack"] and info["editor_defaults"]):
        raise RuntimeError("Installed capabilities did not expose its question samples and editor defaults")


def check_asset_version(url, content):
    version = f"{giraffe.__version__}-{hashlib.sha256(content).hexdigest()[:16]}"
    if parse_qs(urlsplit(url).query).get("v") != [version]:
        raise RuntimeError(f"Installed UI asset has a stale or missing version: {url}")


async def check_ui_assets(client, static):
    response = await client.get("/")
    response.raise_for_status()
    if "<!doctype html>" not in response.text.lower():
        raise RuntimeError("Installed UI did not serve its HTML page")
    urls = re.findall(r'(?:src|href)="(/static/[^\"]+)"', response.text)
    for name in ("boot.js", "styles.css", "app.js"):
        references = [url for url in urls if urlsplit(url).path == f"/static/{name}"]
        if len(references) != 1:
            raise RuntimeError(f"Installed UI must reference its asset once: {name}")
        url = references[0]
        response = await client.get(url)
        response.raise_for_status()
        expected = static.joinpath(name).read_bytes()
        if name == "app.js":
            # Only the module dependency URLs may differ from the packaged script.
            for module in ("form-config.mjs", "run-view.mjs"):
                pattern = rb"from '(\./" + re.escape(module.encode()) + rb"(?:\?[^']*)?)'"
                original = re.search(pattern, expected)
                served = re.search(pattern, response.content)
                if original is None or served is None:
                    raise RuntimeError(f"Installed UI script is missing its {module} import")
                dependency_url = urljoin(url, served.group(1).decode())
                dependency = await client.get(dependency_url)
                dependency.raise_for_status()
                expected_dependency = static.joinpath(module).read_bytes()
                if not expected_dependency or dependency.content != expected_dependency:
                    raise RuntimeError(f"Installed UI asset is missing or corrupted: {module}")
                check_asset_version(dependency_url, dependency.content)
                expected = expected[:original.start(1)] + served.group(1) + expected[original.end(1):]
        if not expected or response.content != expected:
            raise RuntimeError(f"Installed UI asset is missing or corrupted: {name}")
        check_asset_version(url, response.content)
    for name in ("fonts/Geist-Variable.woff2", "fonts/GeistMono-Variable.woff2", "fonts/OFL.txt"):
        expected = static.joinpath(name).read_bytes()
        response = await client.get(f"/static/{name}")
        response.raise_for_status()
        if not expected or response.content != expected:
            raise RuntimeError(f"Installed UI asset is missing or corrupted: {name}")


async def check_report_reader(client, runs):
    configuration = RunConfig(targets=[Target(
        name="local", url="http://localhost/v1", model="package-smoke")], checks=["serving"])
    report = RunReport(run_id="package-smoke", started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:00:01Z", overall="pass",
        manifest={"config": configuration.model_dump(mode="json")})
    directory = runs / report.run_id
    directory.mkdir(parents=True)
    # Valid trailing whitespace crosses the 256 KiB subprocess threshold.
    (directory / "report.json").write_bytes(report.model_dump_json().encode("utf-8") + b"\n" * (300 * 1024))
    decoy = runs.parent / "decoy"
    package = decoy / "giraffe"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('raise RuntimeError("decoy Giraffe imported")\n')
    with patch.dict(os.environ, {"PYTHONPATH": str(decoy)}):
        response = await client.get(f"/api/runs/{report.run_id}")
    response.raise_for_status()
    if response.json()["report"]["run_id"] != report.run_id:
        raise RuntimeError("Installed UI did not open the packaged report")


async def check_workload(command, client, runs, endpoint):
    """Exercise the installed CLI, saved reports, and UI launch with real HTTP traffic."""
    output = runs / "cli-smoke"
    subprocess.run([command, "run", "--url", endpoint.url, "--output", output],
                   check=True, timeout=90)
    report = RunReport.model_validate_json((output / "report.json").read_bytes())
    if not endpoint.requests or report.overall != "pass" or not report.requests:
        raise RuntimeError("Default CLI workload did not pass with recorded endpoint traffic")
    if not (output / "report.html").is_file():
        raise RuntimeError("CLI workload did not save its HTML report")
    subprocess.run([command, "report", output, "--html"], check=True, timeout=60)

    response = await client.post("/api/runs", json={"config": {
        "targets": [{"name": "local", "url": endpoint.url, "model": "fake-model"}],
        "checks": ["serving"],
    }})
    response.raise_for_status()
    identifier = response.json()["id"]
    async with asyncio.timeout(90):
        while True:
            response = await client.get(f"/api/runs/{identifier}")
            response.raise_for_status()
            detail = response.json()
            if detail["terminal"]:
                break
            await asyncio.sleep(0.1)
    if detail["state"] != "completed" or detail["report"]["overall"] != "pass":
        raise RuntimeError(f"UI workload did not pass: {detail['state']} {detail.get('error')}")
    response = await client.get(f"/api/runs/{identifier}/report.html")
    response.raise_for_status()
    if b"<!doctype html>" not in response.content.lower():
        raise RuntimeError("UI workload did not serve its HTML report")


@asynccontextmanager
async def live_ui(runs):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # Start the installed interpreter directly so CI owns the UI process on both platforms.
    # Its report helper inherits a decoy PYTHONPATH; the parent imports only the wheel.
    server = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-m", "giraffe.cli", "ui", "--no-browser", "--runs-dir", str(runs),
        "--host", "127.0.0.1", "--port", str(port), stdout=asyncio.subprocess.PIPE,
        env=dict(os.environ, PYTHONPATH=str(runs.parent / "decoy")),
    )
    try:
        line = await asyncio.wait_for(server.stdout.readline(), timeout=30)
        match = re.search(rb"\?token=([A-Za-z0-9_-]+)", line)
        if not match:
            raise RuntimeError("Installed UI did not print its access link")
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                                     headers={"X-Giraffe-Token": match[1].decode("ascii")},
                                     timeout=30) as client:
            yield client
    finally:
        if server.returncode is None:
            server.terminate()
            try:
                await asyncio.wait_for(server.wait(), timeout=15)
            except TimeoutError:
                server.kill()
                await server.wait()


async def main():
    package = Path(giraffe.__file__).resolve()
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Smoke test imported source instead of the installed wheel: {package}")
    installed = metadata.distribution("giraffe-llm")
    if installed.version != giraffe.__version__:
        raise RuntimeError("Distribution and runtime versions disagree")
    entries = {e.name: e.value for e in installed.entry_points if e.group == "console_scripts"}
    if entries.get("giraffe") != "giraffe.cli:main":
        raise RuntimeError("The giraffe command is missing or points to the wrong entry point")
    command = Path(sysconfig.get_path("scripts")) / ("giraffe.exe" if os.name == "nt" else "giraffe")
    subprocess.run([str(command), "--help"], check=True, timeout=30)
    check_builtin_tokenizer(resources.files("giraffe").joinpath("data"))
    check_builtin_questions()
    static = resources.files("giraffe").joinpath("static")
    with tempfile.TemporaryDirectory() as directory:
        runs = Path(directory) / "runs"
        async with live_ui(runs) as client:
            await check_ui_assets(client, static)
            await check_report_reader(client, runs)
            # Load only the loopback fixture, keeping the checkout off sys.path.
            fixture = Path(__file__).resolve().parents[2] / "tests" / "fake_endpoint.py"
            with run_path(str(fixture))["FakeEndpoint"]() as endpoint:
                await check_workload(command, client, runs, endpoint)
    print(f"Installed giraffe-llm {installed.version}: CLI and UI workloads, reports, built-in questions, offline tokenizer and UI assets passed")


if __name__ == "__main__":
    asyncio.run(main())
