"""The CLI keeps optional suite ceilings separate from check parallelism."""

import json
from pathlib import Path

import pytest
import yaml

from giraffe.cli import configuration, main, parser
from giraffe.models import RunConfig, RunReport


TARGET = {"name": "local", "url": "http://localhost", "model": "tiny"}
BASE = ["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness"]


def test_flag_only_configs_are_v2_without_migration_notes(capsys):
    config = configuration(parser().parse_args(BASE))
    assert config.config_version == 2
    assert config.concurrency is config.max_requests is config.max_duration_seconds is None
    assert config.default_concurrency == 4
    assert config.effective_check("correctness")["concurrency"] == 4
    assert not capsys.readouterr().err


@pytest.mark.parametrize("flag", [["--concurrency", "40"], ["--concurrency=40"]])
def test_a24_removed_concurrency_flag_names_its_replacement(capsys, flag):
    assert main(BASE + flag) == 4
    assert capsys.readouterr().err == (
        "giraffe: --concurrency was removed; use --simultaneous-limit 40 --default-concurrency 40.\n")
    config = configuration(parser().parse_args(BASE + ["--simultaneous-limit", "40", "--default-concurrency", "40"]))
    assert config.concurrency == config.default_concurrency == 40
    assert config.effective_check("correctness")["concurrency"] == 40


REMOVE_IT = "remove it, since your other concurrency flags already set both values."


# (flags with --concurrency, expected hint, origin/main's (limit, default) for those flags)
@pytest.mark.parametrize(("given", "hint", "expected"), [
    (["--concurrency", "40"], "use --simultaneous-limit 40 --default-concurrency 40.", (40, 40)),
    (["--concurrency=40"], "use --simultaneous-limit 40 --default-concurrency 40.", (40, 40)),
    (["--conc", "40"], "use --simultaneous-limit 40 --default-concurrency 40.", (40, 40)),
    (["--concurrency"], "use --simultaneous-limit N --default-concurrency N.", None),
    (["--default-concurrency", "2", "--concurrency", "40"], "use --simultaneous-limit 40.", (40, 2)),
    (["--default-conc", "2", "--concurrency", "40"], "use --simultaneous-limit 40.", (40, 2)),
    (["--default-concurrency=2", "--concurrency", "40"], "use --simultaneous-limit 40.", (40, 2)),
    (["--concurrency", "40", "--default-conc", "2"], "use --simultaneous-limit 40.", (40, 2)),
    (["--simultaneous-limit", "64", "--concurrency", "40"], "use --default-concurrency 40.", (64, 40)),
    (["--simultaneous-lim=64", "--concurrency", "40"], "use --default-concurrency 40.", (64, 40)),
    (["--max-concurrency", "64", "--concurrency", "40"], "use --default-concurrency 40.", (64, 40)),
    (["--max-conc", "64", "--concurrency", "40"], "use --default-concurrency 40.", (64, 40)),
    (["--concurrency", "40", "--max-conc", "64"], "use --default-concurrency 40.", (64, 40)),
    (["--no-simultaneous-limit", "--concurrency", "40"], "use --default-concurrency 40.", (None, 40)),
    (["--concurrency", "40", "--no-simultaneous-limit"], "use --default-concurrency 40.", (None, 40)),
    (["--simultaneous-limit", "8", "--default-concurrency", "2", "--concurrency", "40"], REMOVE_IT, (8, 2)),
    (["--max-conc", "8", "--default-conc", "2", "--conc", "40"], REMOVE_IT, (8, 2)),
    (["--concurrency", "40", "--simultaneous-lim=8", "--default-conc=2"], REMOVE_IT, (8, 2)),
])
def test_a24_removed_concurrency_hint_keeps_explicit_flags(capsys, given, hint, expected):
    assert main(BASE + given) == 4
    assert capsys.readouterr().err == f"giraffe: --concurrency was removed; {hint}\n"
    if expected is None:
        return
    index = next(i for i, flag in enumerate(given) if flag.partition("=")[0] in ("--concurrency", "--conc"))
    takes_value = "=" not in given[index]
    suggested = hint.removeprefix("use ").removesuffix(".").split() if hint != REMOVE_IT else []
    applied = given[:index] + suggested + given[index + 1 + takes_value:]
    config = configuration(parser().parse_args(BASE + applied))
    limit, default = expected
    assert (config.concurrency, config.default_concurrency) == (limit, default)
    assert config.effective_check("correctness")["concurrency"] == default


@pytest.mark.parametrize(("given", "hint", "expected"), [
    (["--default-conc", "2", "--concurrency", "+40"], "use --simultaneous-limit 40.", (40, 2)),
    (["--concurrency", "1_0"], "use --simultaneous-limit 10 --default-concurrency 10.", (10, 10)),
    (["--concurrency=+40"], "use --simultaneous-limit 40 --default-concurrency 40.", (40, 40)),
    (["--concurrency", "\u00b2"], "use --simultaneous-limit N --default-concurrency N.", None),
    (["--concurrency", "4.0"], "use --simultaneous-limit N --default-concurrency N.", None),
    (["--concurrency", "abc"], "use --simultaneous-limit N --default-concurrency N.", None),
])
def test_removed_concurrency_hint_value_matches_int_conversion(capsys, given, hint, expected):
    assert main(BASE + given) == 4
    assert capsys.readouterr().err == f"giraffe: --concurrency was removed; {hint}\n"
    if expected is None:
        return
    index = next(i for i, flag in enumerate(given) if flag.partition("=")[0] == "--concurrency")
    takes_value = "=" not in given[index]
    suggested = hint.removeprefix("use ").removesuffix(".").split()
    applied = given[:index] + suggested + given[index + 1 + takes_value:]
    config = configuration(parser().parse_args(BASE + applied))
    limit, default = expected
    assert (config.concurrency, config.default_concurrency) == (limit, default)
    assert config.effective_check("correctness")["concurrency"] == default


@pytest.mark.parametrize(("flag", "removed", "replacement"), [
    ("--nonstr", "--nonstream", "use --no-stream"),
    ("--struct", "--structured-output", "add json to --checks"),
    ("--tool-call", "--tool-calling", "add tools to --checks"),
])
def test_abbreviated_removed_flags_name_their_replacement(capsys, flag, removed, replacement):
    assert main(BASE + [flag]) == 4
    assert capsys.readouterr().err == f"giraffe: {removed} was removed; {replacement}.\n"


def test_a24_simultaneous_limit_does_not_set_default_parallelism(capsys):
    config = configuration(parser().parse_args(BASE + ["--simultaneous-limit", "40"]))
    assert config.concurrency == 40 and config.default_concurrency == 4
    assert config.effective_check("correctness")["concurrency"] == 4
    assert not capsys.readouterr().err


def test_default_concurrency_and_simultaneous_limit_are_independent(capsys):
    config = configuration(parser().parse_args(BASE + [
        "--default-concurrency", "8", "--simultaneous-limit", "64",
    ]))
    assert config.concurrency == 64 and config.default_concurrency == 8
    assert config.effective_check("correctness")["concurrency"] == 8
    assert not capsys.readouterr().err


@pytest.mark.parametrize("flag,field", [
    ("--no-max-requests", "max_requests"),
    ("--no-max-duration", "max_duration_seconds"),
    ("--no-simultaneous-limit", "concurrency"),
])
def test_a4_disabled_limit_wins_after_saved_values_and_flag_overrides(tmp_path, flag, field):
    values = {"config_version": 2, "targets": [TARGET], "checks": ["correctness"],
              "max_requests": 300, "max_duration_seconds": 300, "concurrency": 40}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    config = configuration(parser().parse_args([
        "run", "--config", str(path), flag, "--max-requests", "20", "--max-duration", "25",
        "--simultaneous-limit", "30",
    ]))
    expected = {"max_requests": 20, "max_duration_seconds": 25, "concurrency": 30}
    expected[field] = None
    assert {name: getattr(config, name) for name in expected} == expected
    assert config.model_dump(mode="json")[field] is None


def test_a19_explicit_null_is_not_set_without_notes(capsys):
    config = RunConfig.model_validate({"targets": [TARGET], "checks": ["correctness"],
                                    "concurrency": None, "max_requests": None, "max_duration_seconds": None})
    assert config.concurrency is config.max_requests is config.max_duration_seconds is None
    assert config.default_concurrency == 4
    assert not capsys.readouterr().err


def test_a4_save_config_and_manifest_roundtrip_null_limits(tmp_path, monkeypatch, capsys):
    saved = tmp_path / "config.json"

    async def run(config, **kwargs):
        return RunReport(run_id="unlimited", started_at="now", finished_at="now", overall="pass",
                         manifest={"config": config.model_dump(mode="json")})

    monkeypatch.setattr("giraffe.cli._run", run)
    assert main(BASE + ["--skip-preflight", "--save-config", str(saved), "--output", str(tmp_path / "run")]) == 0
    text = capsys.readouterr()
    assert "Requests not set · Simultaneous not set · Duration not set" in text.err
    values = json.loads(saved.read_text())
    assert values["config_version"] == 2
    assert values["max_requests"] is values["max_duration_seconds"] is values["concurrency"] is None
    loaded = configuration(parser().parse_args(["run", "--config", str(saved)]))
    manifest = configuration(parser().parse_args(["run", "--manifest", str(tmp_path / "run")]))
    assert loaded == manifest
    assert loaded.model_dump(mode="json") == values
    assert not capsys.readouterr().err


@pytest.mark.parametrize("command", ["validate", "preview"])
def test_a4_null_limit_prints_not_set_and_serializes_null(command, tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"config_version": 2, "targets": [TARGET], "checks": ["correctness"],
                                "max_requests": None, "max_duration_seconds": None, "concurrency": None}))
    assert main([command, "--config", str(path), "--output-format", "text"]) == 0
    assert "Maximum requests: Not set" in capsys.readouterr().out
    assert main([command, "--config", str(path), "--output-format", "json"]) == 0
    values = json.loads(capsys.readouterr().out)["config"]
    assert values["config_version"] == 2
    assert values["max_requests"] is values["max_duration_seconds"] is values["concurrency"] is None


def test_versioned_examples_and_validation_configs_load():
    # The October 8 validation configs are historical records using removed check ids.
    for path in [*Path("examples").glob("*.yaml"), *Path("docs/validation").glob("2026-11-10*.yaml")]:
        values = yaml.safe_load(path.read_text())
        if "targets" not in values:
            continue
        assert values["config_version"] == 2, path
        assert RunConfig.model_validate(values).config_version == 2, path


def test_cli_concurrency_conflict_preserves_structured_fields_and_values(tmp_path, capsys):
    path = tmp_path / "conflict.json"
    path.write_text(json.dumps({"config_version": 2, "targets": [TARGET], "checks": ["correctness"],
                                "concurrency": 40, "test_options": {"correctness": {"concurrency": 64}}}))
    assert main(["validate", "--config", str(path), "--output-format", "json"]) == 4
    error = json.loads(capsys.readouterr().out)["errors"][0]
    assert error["type"] == "concurrency_conflict"
    assert error["fields"] == ["test_options.correctness.concurrency", "concurrency"]
    assert error["values"] == {"test_options.correctness.concurrency": 64, "concurrency": 40}


@pytest.mark.parametrize("block", ["load_test", "multi_user"])
@pytest.mark.parametrize("checks", [None, ["correctness", "load"]])
def test_current_format_concurrency_override_matches_versioned_config(tmp_path, capsys, block, checks):
    values = {"targets": [TARGET], block: {}, "concurrency": 8,
              "test_options": {"correctness": {"concurrency": 2}}}
    if checks is not None:
        values["checks"] = checks
    path = tmp_path / "current.json"
    args = ["run", "--config", str(path), "--simultaneous-limit", "40", "--default-concurrency", "40"]
    path.write_text(json.dumps(values))
    current = configuration(parser().parse_args(args))
    current_stderr = capsys.readouterr().err
    path.write_text(json.dumps({**values, "config_version": 2}))
    versioned = configuration(parser().parse_args(args))
    versioned_stderr = capsys.readouterr().err
    assert current.model_dump() == versioned.model_dump()
    assert current_stderr == versioned_stderr
    assert current.concurrency == current.default_concurrency == 40
    assert current.effective_check("correctness")["concurrency"] == 2
    assert ("load" in current.checks) == (checks is not None)
