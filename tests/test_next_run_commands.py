"""Next-run commands in the exported report parse back to the configuration Python expects."""

from __future__ import annotations

import contextlib
import io
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from giraffe.cli import configuration, load_report, main, parser
from giraffe.models import RunConfig, RunReport
from giraffe.report_export import flags_command, next_run
from tests.fake_endpoint import FakeEndpoint

ROOT = Path(__file__).parents[1]
TARGET = {"name": "local", "url": "http://127.0.0.1:9/v1", "model": "served-model"}


def saved(values: dict) -> RunReport:
    config = RunConfig.model_validate(values).model_dump(mode="json")
    return RunReport.model_validate({"run_id": "r", "started_at": "2026-11-29T00:00:00+00:00",
                                     "finished_at": "2026-11-29T00:00:01+00:00", "overall": "pass",
                                     "manifest": {"config": config}})


CASES = {
    "flags": ({"targets": [TARGET], "checks": ["access", "serving"]}, "flags"),
    "flags with limits": ({"targets": [TARGET], "checks": ["access"], "max_requests": 40, "concurrency": 3,
                           "max_output_tokens": 64, "stream": False}, "flags"),
    "env key reference": ({"targets": [{**TARGET, "api_key_env": "MY_SERVICE_KEY"}], "checks": ["access"]}, "flags"),
    "heredoc": ({"targets": [TARGET, {**TARGET, "name": "second", "model": "other"}], "checks": ["access"]}, "config"),
    "heredoc options": ({"targets": [{**TARGET, "headers_env": {"X-Team": "TEAM_HEADER"}}], "checks": ["access", "correctness"],
                         "request_options": {"temperature": 0.2}}, "config"),
}
CHOICES = {"same": None, "added": ["access", "serving", "json"], "removed": ["serving"]}


def js_commands(next_value: dict, choices: dict) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node builds the commands in the exported page")
    script = """
import {readFileSync} from 'node:fs';
const source=readFileSync(%s,'utf8').replace(/^import .*$/m,'const escape=x=>x,date=x=>x,checkGroups=[],checkGuide={},RUN={},createRunView=null,createRunViewState=null,patchMarkup=null;');
const module=await import('data:text/javascript,'+encodeURIComponent(source));
const next=%s,choices=%s,out={};
for(const [name,checks] of Object.entries(choices))out[name]={portable:module.nextRunCommand(next,{checks,portable:true}),from:module.nextRunCommand(next,{checks})};
console.log(JSON.stringify(out));
""" % (json.dumps(str(ROOT / "src/giraffe/static/report-view.mjs")), json.dumps(next_value), json.dumps(choices))
    result = subprocess.run([node, "--input-type=module", "-"], input=script, capture_output=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def parsed(command: str) -> RunConfig:
    """What `giraffe run` builds from the command, without sending traffic."""
    if "<<'" in command:
        head, body = command.split("\n", 1)
        delimiter = re.search(r"<<'([^']+)'", head).group(1)
        text = body[:body.rindex("\n" + delimiter)]
        assert head.startswith("giraffe run --config - ")
        return RunConfig.model_validate(yaml.safe_load(text))
    words = shlex.split(command)
    assert words[:2] == ["giraffe", "run"]
    with contextlib.redirect_stderr(io.StringIO()):
        return configuration(parser().parse_args(words[1:]))


@pytest.mark.realtime(reason="runs the export's command builder in a Node subprocess")
@pytest.mark.parametrize("case", list(CASES))
def test_portable_commands_rebuild_the_chosen_configuration(case, monkeypatch):
    values, kind = CASES[case]
    monkeypatch.setenv("MY_SERVICE_KEY", "sk-live-secret-value")
    report = saved(values)
    value = next_run(report, Path("/runs/example run"), [])
    assert value["portable"]["kind"] == kind
    assert value["from"] == "giraffe run --from '/runs/example run'"
    assert "sk-live-secret-value" not in json.dumps(value)
    commands = js_commands(value, CHOICES)
    for name, checks in CHOICES.items():
        expected = RunConfig.model_validate({**report.manifest["config"], **({"checks": checks} if checks else {})})
        assert parsed(commands[name]["portable"]).model_dump(mode="json") == expected.model_dump(mode="json"), (case, name)
        suffix = f" --checks {','.join(checks)}" if checks else ""
        assert commands[name]["from"] == value["from"] + suffix


def test_flags_are_offered_only_when_they_rebuild_the_exact_configuration():
    config = RunConfig.model_validate({"targets": [TARGET], "checks": ["access"], "request_options": {"seed": 3}})
    assert flags_command(config) is None
    assert flags_command(RunConfig.model_validate({"targets": [TARGET], "checks": ["access"]})) == [
        "--url", TARGET["url"], "--model", TARGET["model"]]


def run_cli(*arguments: str) -> int:
    return main(["run", *arguments])


@pytest.mark.realtime(reason="runs the export's command builder in a Node subprocess")
def test_from_reruns_a_saved_run_with_overrides(tmp_path):
    with FakeEndpoint() as endpoint:
        first = tmp_path / "first"
        # Untimed checks only: a runner stall must not turn the saved run inconclusive.
        assert run_cli("--url", endpoint.url, "--model", "fake-model", "--max-output-tokens", "96",
                       "--checks", "access,serving,correctness", "--output", str(first), "--no-html") == 0
        assert not (first / "report.html").exists()
        second = tmp_path / "second"
        assert run_cli("--from", str(first), "--checks", "access,serving,json", "--output", str(second)) in {0, 1, 2}
        third = tmp_path / "third"
        assert run_cli("--from", str(first), "--max-output-tokens", "80", "--output", str(third)) in {0, 1, 2}
    original = load_report(first).manifest["config"]
    rerun = load_report(second).manifest["config"]
    assert rerun["checks"] == ["access", "serving", "json"]
    assert RunConfig.model_validate({**rerun, "checks": original["checks"]}).model_dump() == \
        RunConfig.model_validate(original).model_dump()
    overridden = load_report(third).manifest["config"]
    assert overridden["max_output_tokens"] == 80 and overridden["checks"] == original["checks"]
    assert (second / "report.html").is_file() and (third / "report.html").is_file()


def test_from_errors_and_partial_runs(tmp_path, capsys):
    assert run_cli("--from", str(tmp_path / "missing")) == 4
    assert "Run folder or report file not found" in capsys.readouterr().err
    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "report.json").write_text("{not json")
    assert run_cli("--from", str(corrupt)) == 4
    assert "unreadable" in capsys.readouterr().err.lower()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert run_cli("--from", str(empty)) == 4
    assert "No saved run configuration" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parser().parse_args(["run", "--from", str(empty), "--config", "x.yaml"])
    # A run that stopped before report.json was saved still recorded its configuration.
    partial = tmp_path / "partial"
    partial.mkdir()
    config = RunConfig.model_validate({"targets": [TARGET], "checks": ["access"]}).model_dump(mode="json")
    (partial / ".web.json").write_text(json.dumps({"state": "interrupted", "config": config}))
    with contextlib.redirect_stderr(io.StringIO()):
        rebuilt = configuration(parser().parse_args(["run", "--from", str(partial), "--checks", "serving"]))
    assert rebuilt.checks == ["serving"] and rebuilt.targets[0].model == "served-model"


def from_values(tmp_path):
    """A saved run folder for --from: defaults, plus limits a no-limit flag can clear."""
    directory = tmp_path / "saved"
    target = TARGET | {"starting_gpu_memory": {"max_mib": 1024, "devices": ["0"]},
                       "deployment": {"discovery": "ollama"}}
    report = saved({"targets": [target], "checks": ["access"], "concurrency": 8, "max_requests": 50,
                    "max_duration_seconds": 60})
    directory.mkdir()
    (directory / "report.json").write_text(report.model_dump_json())
    return directory


def override_value(action, tmp_path):
    """A value for one --from override flag that differs from the saved defaults."""
    import argparse
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return []
    files = {"deployment_file": ("deployment.json", json.dumps({"model": {"revision": "r2"}})),
             "request_pack_file": ("pack.json", json.dumps({"version": 1, "cases": [{"fixture_id": "hello", "messages": [
                 {"role": "user", "content": "Reply hello"}], "scorer": "exact", "expected": "hello"}]}))}
    if action.dest in files:
        name, text = files[action.dest]
        (tmp_path / name).write_text(text)
        return [str(tmp_path / name)]
    special = {"gpu_devices": "0,1", "checks": "access,json", "custom_fixtures": str(tmp_path / "fixtures.json"),
               "metrics_url": "http://metrics.invalid/metrics", "host_metrics_url": "http://node.invalid:9100/metrics",
               "metrics_api_key_env": "METRICS_TOKEN", "ca_bundle": str(tmp_path / "ca.pem"),
               "proxy": "http://proxy.invalid:3128", "max_error_rate": "0.25", "min_correctness": "0.5",
               "context_limit": "2048", "max_output_tokens": "300"}
    if action.dest in special:
        return [special[action.dest]]
    if action.choices:
        return [list(action.choices)[-1]]
    return ["3" if action.type is int else "1.5" if action.type is float else "value"]


def run_command():
    from giraffe.cli_parser import parser
    return parser()._subparsers._group_actions[0].choices["run"]


def test_from_help_lists_exactly_the_flags_that_override_a_saved_run():
    from giraffe.cli_parser import from_overrides
    command = run_command()
    help_text = next(action.help for action in command._actions if action.dest == "from_run")
    listed = re.findall(r"--[a-z0-9-]+", help_text.split("these flags override the rest:")[1])
    assert listed == from_overrides(command)
    assert "--checks" in listed and "--max-requests" in listed
    assert not {"--url", "--model", "--api-key-env", "--output", "--baseline"} & set(listed)
    assert "targets (endpoint, model, key) come from the saved run" in help_text


def test_every_listed_from_override_changes_the_rerun_configuration(tmp_path):
    from giraffe.cli_parser import from_overrides
    directory = from_values(tmp_path)
    command = run_command()
    actions = {action.option_strings[0]: action for action in command._actions if action.option_strings}
    baseline = parsed_from(directory, [])
    for flag in from_overrides(command):
        rerun = parsed_from(directory, [flag, *override_value(actions[flag], tmp_path)])
        assert rerun != baseline, flag


def parsed_from(directory, extra):
    from giraffe.cli_parser import configuration, parser
    with contextlib.redirect_stderr(io.StringIO()):
        return configuration(parser().parse_args(["run", "--from", str(directory), *extra])).model_dump(mode="json")


@pytest.mark.parametrize("flags", [["--url", "http://other/v1"], ["--model", "other"], ["--api-key-env", "OTHER_KEY"],
                                   ["--url", "http://other/v1", "--model", "other"]])
def test_from_with_target_flags_is_a_usage_error_naming_from(tmp_path, capsys, flags):
    directory = from_values(tmp_path)
    assert main(["run", "--from", str(directory), *flags, "--output", str(tmp_path / "next")]) == 4
    err = capsys.readouterr().err
    assert "--from reruns the saved run's targets; remove --url, --model and --api-key-env" in err
    assert not (tmp_path / "next").exists()


def test_running_docs_list_the_same_from_overrides_as_the_help():
    from giraffe.cli_parser import from_overrides
    text = (Path(__file__).parents[1] / "docs/running.md").read_text()
    section = text[text.index("## Run a saved run again"):text.index("## Compare with a baseline")]
    listed = re.findall(r"`(--[a-z0-9-]+)`", section.split("These flags override the rest;")[1].split("```")[0])
    assert listed[1:] == from_overrides(run_command())  # The first is `--checks` in the sentence itself.
    assert "`--url`, `--model` and `--api-key-env` are refused" in section
    assert "`--config` or\n`--manifest`" in section
