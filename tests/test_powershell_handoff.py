"""Run the Windows command handoffs in a real PowerShell process."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from giraffe import handoff
from giraffe.cli_parser import configuration, parser
from giraffe.models import RunConfig, RunReport, Target
from giraffe.report_export import next_run
from tests.test_next_run_commands import js_commands


def invoke(tmp_path, script, *, exit_code=0, legacy=False):
    # Alias the native interpreter to giraffe. Its first argument ("run" or
    # "cold-start") is a capture script, so arguments go through native argv parsing.
    capture = """
import json
from pathlib import Path
import sys
args = sys.argv[1:]
files = {flag: json.loads(Path(args[args.index(flag) + 1]).read_bytes())
         for flag in ("--config", "--baseline") if flag in args}
Path("captured.json").write_text(json.dumps({"args": args, "files": files}))
sys.exit(%s)
""" % exit_code
    for name in ("run", "cold-start"):
        (tmp_path / name).write_text(capture, encoding="utf-8")
    payload = ("$PSNativeCommandUseErrorActionPreference = $true\nSet-Alias giraffe "
               + handoff.shell_word(sys.executable) + "\n" + script + "\nexit $LASTEXITCODE")
    if legacy:
        payload = "$PSNativeCommandArgumentPassing = 'Legacy'\n" + payload
    path = tmp_path / "copied command.ps1"
    path.write_text(payload, encoding="utf-8-sig")  # Windows PowerShell 5.1 reads script files with BOMs.
    shell = shutil.which("powershell") if os.name == "nt" else None
    shell = shell or shutil.which("pwsh")
    if shell is None:
        if os.name == "nt":
            pytest.fail("Windows command test requires PowerShell")
        pytest.skip("PowerShell is unavailable")
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(path)],
                            cwd=tmp_path, capture_output=True, timeout=30)
    assert result.returncode == exit_code, result.stderr
    return json.loads((tmp_path / "captured.json").read_text())


@pytest.fixture(autouse=True)
def native_shell(monkeypatch):
    monkeypatch.setattr(handoff, "POWERSHELL", True)


@pytest.mark.realtime(reason="executes the UI handoff with a native PowerShell process")
@pytest.mark.parametrize("compare,legacy", [(True, True), (False, False)])
def test_powershell_handoff(tmp_path, compare, legacy):
    name = 'model\'s "café" ’ `$HOME & $(Write-Error wrong) 🦒'
    target = Target(name=name, model=name + "\n'@\nend", url="http://localhost:11434", restart_command=["restart"])
    config = RunConfig(targets=[target], checks=["access"])
    baseline = RunReport(run_id="before", started_at="then", finished_at="then", overall="pass",
                         manifest={"config": config.model_dump(mode="json")}) if compare else None
    command = handoff.cli_command(config, mode="cold-start", restart_target=name, baseline=baseline)
    captured = invoke(tmp_path, command, exit_code=3, legacy=legacy)
    assert captured["args"][0] == "--restart=" + name
    assert captured["files"]["--config"] == config.model_dump(mode="json")
    if compare:
        assert captured["files"]["--baseline"] == baseline.model_dump(mode="json")
    for flag in captured["files"]:
        assert not Path(captured["args"][captured["args"].index(flag) + 1]).exists()


@pytest.mark.realtime(reason="executes the exported page's selected command through Node and PowerShell")
@pytest.mark.parametrize("multiple", [True, False])
def test_powershell_export_commands(tmp_path, multiple):
    target = Target(name="local", model="served-model", url="http://localhost:11434")
    targets = [target, target.model_copy(update={"name": "other"})] if multiple else [target]
    config = RunConfig(targets=targets, checks=["access"])
    directory = tmp_path / "Alice’s runs & drafts"
    directory.mkdir()
    report = RunReport(run_id="before", started_at="then", finished_at="then", overall="pass",
                       manifest={"config": config.model_dump(mode="json")})
    (directory / "report.json").write_text(report.model_dump_json(), encoding="utf-8")
    next_value = next_run(report, directory, [])
    checks = ["serving", "json"]
    choices = js_commands(next_value, {"choice": checks})["choice"]
    for variant in ("from", "portable"):
        captured = invoke(tmp_path, choices[variant])
        args = captured["args"]
        saved = captured["files"].get("--config")
        if saved:
            # Temp files have been removed; validate the captured contents through the actual CLI parser.
            config_path = tmp_path / "copied.json"
            config_path.write_text(json.dumps(saved), encoding="utf-8")
            args[args.index("--config") + 1] = str(config_path)
        parsed = configuration(parser().parse_args(["run", *args]))
        expected = RunConfig.model_validate({**config.model_dump(), "checks": checks})
        assert parsed.model_dump() == expected.model_dump()
