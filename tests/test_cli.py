import asyncio
import json
import io
from pathlib import Path

import pytest

from giraffe.cli import configuration, main, parser
from giraffe.models import RunReport


def test_cli_one_command_has_builtin_suite():
    config = configuration(parser().parse_args([
        "run", "--url", "http://localhost:11434/v1", "--model", "tiny",
        "--max-requests", "50", "--checks", "access,serving,correctness,first_output,json", "--latency-ms", "5000",
    ]))
    assert config.checks == ["access", "serving", "correctness", "first_output", "json"]
    assert "json" in config.checks and "gpu" not in config.checks
    assert config.max_requests == 50
    assert config.structured_json
    assert config.limits.latency_ms == 5000


@pytest.mark.parametrize("output_format", ["text", "json"])
def test_explicit_cli_budget_covers_default_preview(output_format, tmp_path, monkeypatch, capsys):
    config = configuration(parser().parse_args([
        "run", "--url", "http://127.0.0.1:11434/v1", "--model", "llama3.2:3b",
        "--max-requests", "300", "--max-duration", "300", "--simultaneous-limit", "4", "--default-concurrency", "4",
    ]))
    assert config.max_requests == 300
    assert (config.max_duration_seconds, config.request_timeout_seconds, config.max_output_tokens) == (300, 300, 128)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.model_dump(mode="json")))
    capsys.readouterr()
    monkeypatch.setattr("giraffe.preflight.check_target", lambda *a: pytest.fail("Preview probed"))
    monkeypatch.setattr("giraffe.cli._run", lambda *a: pytest.fail("Preview sent traffic"))
    assert main(["preview", "--config", str(path), "--output-format", output_format]) == 0
    captured = capsys.readouterr()
    if output_format == "json":
        result = json.loads(captured.out)
        assert result["config"]["checks"] == config.checks
        assert result["config"]["max_requests"] == result["request_plan"]["request_limit"] == 300
        warnings = result["request_plan"]["warnings"]
    else:
        assert "Maximum requests: 300" in captured.out
        warnings = captured.out.splitlines()
    assert not any("share of the request limit (Maximum requests:" in warning for warning in warnings)
    assert not captured.err


def test_cli_explicit_checks_replace_saved_selection(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "targets": [{"name": "test", "url": "http://localhost", "model": "tiny"}],
        "checks": ["correctness"],
    }))
    args = ["run", "--config", str(path)]
    selected = configuration(parser().parse_args(args + ["--checks", "correctness,json,gpu,tools"]))
    assert selected.checks == ["correctness", "json", "gpu", "tools"]
    assert selected.structured_json and selected.metrics and selected.tool_calling
    explicit = configuration(parser().parse_args(args + ["--checks", "correctness"]))
    assert explicit.checks == ["correctness"]
    assert not explicit.structured_json and not explicit.metrics and not explicit.tool_calling


def test_config_cannot_restart_without_explicit_command(tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"targets": [{"name": "test", "url": "http://localhost",
                                             "model": "tiny"}], "restart_target": "test"}))
    assert main(["run", "--config", str(config)]) == 4
    assert "cold-start --restart" in capsys.readouterr().err
    parsed = configuration(parser().parse_args([
        "cold-start", "--config", str(config), "--restart", "test",
    ]))
    assert parsed.restart_target == "test"


def test_baseline_save_never_replaces_implicitly(tmp_path):
    source, destination = tmp_path / "run.json", tmp_path / "baseline.json"
    report = RunReport(run_id="first", started_at="now", finished_at="now", overall="pass",
                       manifest={})
    source.write_text(report.model_dump_json())
    assert main(["baseline", "save", str(source), str(destination)]) == 0
    report.run_id = "second"
    source.write_text(report.model_dump_json())
    assert main(["baseline", "save", str(source), str(destination)]) == 4
    assert json.loads(destination.read_text())["run_id"] == "first"
    assert main(["baseline", "save", str(source), str(destination), "--replace"]) == 0
    assert json.loads(destination.read_text())["run_id"] == "second"


@pytest.mark.parametrize("same_build", [True, False], ids=["matched", "unavailable"])
def test_compare_saved_prefill_rates(tmp_path, monkeypatch, capsys, local_tokenizer, same_build):
    import httpx

    from giraffe.reporting import write_report
    from tests.test_prefill_comparison import LLAMACPP, measure, plan, runs, set_prefill_nonces

    first_build, second_build = "b13269-467be7e23", "b12257-17701e48d"
    if same_build:
        baseline, current = measure(monkeypatch)
    else:
        set_prefill_nonces(monkeypatch)
        baseline, current = runs(monkeypatch, plan(), plan(timings={**LLAMACPP, "build": second_build}))
    baseline_path = write_report(baseline, tmp_path / "before")
    current_path = write_report(current, tmp_path / "after")
    original = current_path.read_bytes(), baseline_path.read_bytes()
    private_builds = {record.prefill_build for report in (baseline, current) for record in report.requests
                      if record.prefill_build is not None}
    assert len(private_builds) == (1 if same_build else 2)
    private_digests = {value for build in private_builds for value in (build.binding_sha256, build.commit_sha256)}
    capsys.readouterr()

    def no_traffic(*args, **kwargs):
        pytest.fail("Saved comparison sent traffic")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_traffic)
    args = ["compare", str(current_path), "--baseline", str(baseline_path)]
    assert main(args) == 2
    text_output = capsys.readouterr().out
    assert main([*args, "--output-format", "json"]) == 2
    json_output = capsys.readouterr().out
    assert all(value not in output for value in {first_build, second_build, *private_digests}
               for output in (text_output, json_output))
    assert "prefill_build_sha256" not in json_output
    assert '"prefill_build"' not in json_output
    assert (current_path.read_bytes(), baseline_path.read_bytes()) == original

    assert "Matched prompt processing rates" in text_output
    result = json.loads(json_output)
    assert result["outcome"] == result["comparison"]["comparison_status"] == "inconclusive"
    rows, = result["prefill_rates"].values()
    assert [row["input_tokens"] for row in rows] == [1024, 2048]
    assert all(row["planned"] == 3 for row in rows)
    if same_build:
        assert "3 of 3 matched" in text_output
        assert "20,000 tok/s → 10,000 tok/s (-10,000 tok/s)" in text_output
        for row in rows:
            assert (row["matched"], row["exclusions"]) == (3, {})
            assert row["tokens_per_second"] == pytest.approx({"baseline": 20000, "current": 10000, "delta": -10000})
    else:
        assert "0 of 3 matched: Comparison unavailable" in text_output
        assert "Engine builds differ (3)" in text_output
        for row in rows:
            assert (row["matched"], row["exclusions"]) == (0, {"prefill_build_differs": 3})
            assert row["tokens_per_second"] is None


def test_compare_omits_prefill_rates_for_ordinary_reports(tmp_path, capsys):
    baseline, current = (tmp_path / f"{name}.json" for name in ("before", "after"))
    for path in (baseline, current):
        report = RunReport(run_id=path.stem, started_at="now", finished_at="now", overall="pass", manifest={})
        path.write_text(report.model_dump_json())

    args = ["compare", str(current), "--baseline", str(baseline)]
    assert main([*args, "--output-format", "json"]) == 2
    assert "prefill_rates" not in json.loads(capsys.readouterr().out)
    assert main(args) == 2
    assert "Matched prompt processing rates" not in capsys.readouterr().out


def test_existing_report_directory_rejected_before_network(tmp_path, capsys):
    (tmp_path / "report.json").write_text("existing")
    assert main(["run", "--url", "http://localhost", "--model", "tiny",
                 "--output", str(tmp_path)]) == 4
    assert "not empty" in capsys.readouterr().err


def test_cli_errors_do_not_print_raw_config(tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"targets": [{"name": "test", "url": "https://user:secret@x",
                                             "model": "tiny"}]}))
    assert main(["run", "--config", str(config)]) == 4
    assert "secret" not in capsys.readouterr().err


def test_run_duration_must_be_finite(capsys):
    assert main(["run", "--url", "http://localhost", "--model", "tiny",
                 "--max-duration", "inf"]) == 4
    assert "finite" in capsys.readouterr().err


@pytest.mark.parametrize("arguments", [["--help"], ["--version"], ["ui", "--help"], ["run", "--help"]])
def test_native_windows_keeps_help_and_version_available(arguments, monkeypatch, capsys):
    from types import SimpleNamespace
    import giraffe.cli as cli

    monkeypatch.setattr(cli, "sys", SimpleNamespace(**{**vars(cli.sys), "platform": "win32"}))
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 0
    captured = capsys.readouterr()
    assert captured.out and not captured.err


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_supported_platforms_reach_run_configuration(platform, monkeypatch):
    from types import SimpleNamespace
    import giraffe.cli as cli

    monkeypatch.setattr(cli, "sys", SimpleNamespace(**{**vars(cli.sys), "platform": platform}))

    def prepared(*args, **kwargs):
        raise RuntimeError("normal run preparation")

    monkeypatch.setattr(cli, "configuration", prepared)
    with pytest.raises(RuntimeError, match="normal run preparation"):
        main(["run", "--url", "http://localhost/v1", "--model", "tiny"])


def test_ui_rejects_invalid_port_before_starting_server(capsys):
    assert main(["ui", "--port", "0"]) == 4
    assert "Port must be" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["ui", "web"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_ui_launch_and_shutdown_stay_local_and_clear_implicit_restart(
    tmp_path, monkeypatch, capsys, command, interrupted,
):
    import uvicorn
    import giraffe.web

    config = tmp_path / "ui.yaml"
    config.write_text(json.dumps({"targets": [{"name": "local", "url": "http://localhost",
                                             "model": "tiny", "restart_command": ["false"]}],
                                  "restart_target": "local", "config_version": 2}))
    captured = {}

    def create_app(**kwargs):
        captured.update(kwargs)
        return "app"

    monkeypatch.setattr(giraffe.web, "create_app", create_app)
    class Listener:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            captured["listener_closed"] = True

        def setsockopt(self, level, option, value):
            import socket

            assert (level, option, value) == (
                socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1)

        def bind(self, address):
            assert "Giraffe UI:" not in capsys.readouterr().out
            captured["bound"] = address

        def listen(self, backlog):
            assert captured["bound"] == ("127.0.0.1", 8765)

    monkeypatch.setattr("giraffe.cli.socket.socket", lambda *a: Listener())

    def run(server, **kwargs):
        captured.update(app=server.config.app, host=server.config.host,
                        port=server.config.port, **kwargs)
        if interrupted:
            raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn.Server, "run", run)
    try:
        status = main([command, "--config", str(config), "--runs-dir", str(tmp_path)])
    except KeyboardInterrupt:
        pytest.fail("UI shutdown let KeyboardInterrupt escape")
    assert status == 0
    assert captured["host"] == "127.0.0.1" and captured["port"] == 8765
    assert captured["listener_closed"]
    output = capsys.readouterr()
    assert "open in your browser" in output.out
    assert ("Giraffe UI stopped." in output.out) == interrupted
    assert not output.err
    assert captured["defaults"]["restart_target"] is None
    assert captured["defaults"]["targets"][0]["restart_command"] == ["false"]
    assert "migration_notes" not in captured


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_describe_has_full_authoritative_schema_without_traffic(platform, monkeypatch, capsys):
    from types import SimpleNamespace
    import giraffe.cli as cli
    from giraffe.capabilities import capabilities

    monkeypatch.setattr(cli, "sys", SimpleNamespace(**{**vars(cli.sys), "platform": platform}))

    def forbidden(*args, **kwargs):
        pytest.fail("Discovery must not run inference")

    monkeypatch.setattr("giraffe.cli._run", forbidden)
    assert main(["describe"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == capabilities()
    assert result["config_schema"]["required"] == ["targets"]
    assert result["defaults"]["load_test"]["patterns"]["rates"] == [1, 2]
    from giraffe.models import CHECK_NAMES
    assert {check["id"] for check in result["checks"]} == set(CHECK_NAMES)
    assert next(check for check in result["checks"] if check["id"] == "gateway_access")["optional"]
    assert "GatewayAccess" in result["config_schema"]["$defs"]
    assert any(check["id"] == "gateway_attribution" for check in result["checks"])
    assert len(result["checks"]) == 22
    assert any(check["id"] == "scale_down" for check in result["checks"])
    assert "runtime availability" in result["validation_note"]


def test_describe_includes_state_exit_codes(capsys):
    from giraffe import states

    assert main(["describe"]) == 0
    assert json.loads(capsys.readouterr().out)["states"]["exit_codes"] == {
        **states.EXIT_CODES, "cancelled": states.EXIT_CODE_CANCELLED,
        "usage_error": states.EXIT_CODE_USAGE, "default": states.EXIT_CODE_DEFAULT}


def test_validate_stdin_normalizes_config_without_side_effects(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO("""
targets:
  - name: local
    url: http://localhost
    model: tiny
checks: [correctness]
structured_json: true
test_options:
  correctness:
    samples: 8
"""))
    monkeypatch.setattr("giraffe.cli._run", lambda *a, **k: pytest.fail("Validation sent traffic"))
    assert main(["validate", "--config", "-", "--output-format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == "validate" and result["outcome"] == "success"
    assert result["config"]["checks"] == ["correctness"]
    assert result["config"]["test_options"] == {"correctness": {"samples": 8}}
    assert not result["config"]["structured_json"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("document", [
    '{"targets": [{"name": "local", "url": "https://user:PRIVATE_SECRET@host", "model": "m"}]}',
    'targets: [PRIVATE_SECRET\n',
])
def test_validate_json_errors_never_echo_input(document, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(document))
    assert main(["validate", "--config", "-", "--output-format=json"]) == 4
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["outcome"] == "error" and result["exit_code"] == 4
    assert result["errors"] and "PRIVATE_SECRET" not in captured.out + captured.err


def test_argument_errors_use_json_when_requested(capsys):
    assert main(["run", "--samples", "wrong", "--output-format", "json"]) == 4
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == "run" and result["outcome"] == "error"
    assert result["errors"][0]["type"] == "UsageError"


@pytest.mark.parametrize("outcome,exit_code", [("pass", 0), ("fail", 1), ("inconclusive", 2), ("blocked", 3), ("skipped", 2)])
@pytest.mark.parametrize("command", ["run", "cold-start"])
def test_run_json_outcome_has_saved_report_paths_and_preserves_exit_code(
    outcome, exit_code, command, monkeypatch, capsys, tmp_path,
):
    configuration = {
        "targets": [{"name": "local", "url": "http://localhost", "model": "tiny",
                     "restart_command": ["unused-command"]}],
        "checks": ["correctness"],
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(configuration)))
    captured_config = []

    async def run(config, **kwargs):
        captured_config.append(config)
        return RunReport(run_id="machine-run", started_at="now", finished_at="now", overall=outcome,
                         manifest={"config": config.model_dump(mode="json")})

    monkeypatch.setattr("giraffe.cli._run", run)
    arguments = [command, "--config", "-", "--output", str(tmp_path), "--output-format", "json", "--skip-preflight"]
    if command == "cold-start":
        arguments += ["--restart", "local"]
    assert main(arguments) == exit_code
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert len(captured.out.splitlines()) == 1
    assert result["kind"] == command and result["outcome"] == outcome and result["exit_code"] == exit_code
    assert result["run_id"] == "machine-run"
    assert json.loads(Path(result["report_paths"]["json"]).read_text())["run_id"] == "machine-run"
    assert Path(result["report_paths"]["html"]).name == "report.html"
    assert "Giraffe · tiny at http://localhost" in captured.err
    assert captured_config[0].restart_target == ("local" if command == "cold-start" else None)


def test_baseline_save_json_preserves_explicit_replace_boundary(tmp_path, capsys):
    source, destination = tmp_path / "run.json", tmp_path / "saved.json"
    source.write_text(RunReport(run_id="chosen", started_at="now", finished_at="now",
                               overall="pass", manifest={}).model_dump_json())
    arguments = ["baseline", "save", str(source), str(destination), "--output-format", "json"]
    assert main(arguments) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == "baseline.save" and result["destination"] == str(destination.resolve())
    assert main(arguments) == 4
    assert json.loads(capsys.readouterr().out)["outcome"] == "error"


@pytest.mark.parametrize("strict", [True, False])
def test_run_transitions_ignore_previous_completed_metadata(tmp_path, monkeypatch, caplog, strict):
    from giraffe import states, storage

    monkeypatch.setattr(storage, "process_identity", lambda pid: "new-owner-created")
    metadata = tmp_path / ".web.json"
    latency_summary = {"source": "previous run"}
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", strict)

    async def prepared(config):
        # Inject stale metadata after the CLI's nonempty-directory guard.
        metadata.write_text(json.dumps({"state": "completed", "latency_summary": latency_summary}))

    async def run(config, **kwargs):
        saved = json.loads(metadata.read_text())
        assert saved["state"] == "running"
        assert saved["owner_process_identity"] == "new-owner-created"
        assert saved["latency_summary"] == latency_summary
        return RunReport(run_id="new-run", started_at="now", finished_at="now", overall="pass",
                         manifest={"config": config.model_dump(mode="json")})

    monkeypatch.setattr("giraffe.local_tokenizer.ensure_tokenizers", prepared)
    monkeypatch.setattr("giraffe.cli._run", run)
    assert main(["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness",
                 "--skip-preflight", "--output", str(tmp_path)]) == 0
    saved = json.loads(metadata.read_text())
    assert saved["state"] == "completed"
    assert saved["owner_process_identity"] == "new-owner-created"
    assert saved["run_id"] == "new-run"
    assert "Undeclared run state transition" not in caplog.text


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, asyncio.CancelledError])
def test_interrupt_while_printing_preserves_completed_run(tmp_path, monkeypatch, capsys, caplog, strict, interrupt):
    from giraffe import states

    metadata = tmp_path / ".web.json"
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", strict)

    async def run(config, **kwargs):
        return RunReport(run_id="finished-run", started_at="now", finished_at="now", overall="pass",
                         manifest={"config": config.model_dump(mode="json")})

    def print_result(*args, **kwargs):
        assert json.loads(metadata.read_text())["state"] == "completed"
        raise interrupt

    monkeypatch.setattr("giraffe.cli._run", run)
    monkeypatch.setattr("giraffe.cli._print_result", print_result)
    assert main(["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness",
                 "--skip-preflight", "--output", str(tmp_path)]) == 130
    saved = json.loads(metadata.read_text())
    assert saved["state"] == "completed"
    assert saved["run_id"] == "finished-run"
    assert capsys.readouterr().err.endswith("Stopped.\n")
    assert "Undeclared run state transition" not in caplog.text


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, asyncio.CancelledError])
def test_interrupt_after_completed_metadata_rename_preserves_report(tmp_path, monkeypatch, caplog, interrupt):
    from giraffe import storage

    metadata = tmp_path / ".web.json"
    saved_report = []
    completed_metadata = []
    fsync_directory = storage.fsync_directory

    async def run(config, **kwargs):
        return RunReport(run_id="finished-run", started_at="now", finished_at="now", overall="pass",
                         manifest={"config": config.model_dump(mode="json")})

    def interrupt_after_replace(directory):
        contents = metadata.read_bytes()
        if json.loads(contents)["state"] == "completed" and not completed_metadata:
            completed_metadata.append(contents)
            saved_report.append((tmp_path / "report.json").read_bytes())
            raise interrupt
        fsync_directory(directory)

    monkeypatch.setattr("giraffe.cli._run", run)
    monkeypatch.setattr(storage, "fsync_directory", interrupt_after_replace)
    assert main(["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness",
                 "--skip-preflight", "--output", str(tmp_path)]) == 130
    assert metadata.read_bytes() == completed_metadata[0]
    assert json.loads(metadata.read_text())["state"] == "completed"
    assert (tmp_path / "report.json").read_bytes() == saved_report[0]
    report = json.loads(saved_report[0])
    assert report["overall"] == "pass" and report["abort_reason"] is None
    assert "Undeclared run state transition" not in caplog.text


def test_interrupt_before_first_metadata_rename_replaces_previous_completion(tmp_path, monkeypatch, caplog):
    from datetime import datetime, timezone
    from giraffe import storage

    metadata = tmp_path / ".web.json"
    started_at = datetime.now(timezone.utc)

    class FrozenDatetime:
        @staticmethod
        def now(tz):
            return started_at

    async def prepared(config):
        metadata.write_text(json.dumps({"state": "completed", "started_at": started_at.isoformat(),
                                        "invocation_id": "previous-invocation"}))

    write_metadata = storage._write_metadata

    def interrupt_before_replace(directory, values, **options):
        if values["state"] == "running":
            raise KeyboardInterrupt
        write_metadata(directory, values)

    monkeypatch.setattr("giraffe.cli.datetime", FrozenDatetime)
    monkeypatch.setattr("giraffe.local_tokenizer.ensure_tokenizers", prepared)
    monkeypatch.setattr(storage, "_write_metadata", interrupt_before_replace)
    monkeypatch.setattr("giraffe.cli._run", lambda *a, **k: pytest.fail("Run started after interruption"))
    assert main(["run", "--url", "http://localhost", "--model", "tiny", "--checks", "correctness",
                 "--skip-preflight", "--output", str(tmp_path)]) == 130
    saved = json.loads(metadata.read_text())
    assert saved["state"] == "interrupted"
    assert saved["started_at"] == started_at.isoformat()
    assert saved["invocation_id"] != "previous-invocation"
    assert "Undeclared run state transition" not in caplog.text


def test_run_banner_distinguishes_default_and_effective_load_timeout(tmp_path, capsys, monkeypatch):
    async def run(config, **kwargs):
        return RunReport(run_id="timeouts", started_at="now", finished_at="now", overall="pass",
                         manifest={"config": config.model_dump(mode="json")})

    async def prepared(config):
        pass

    monkeypatch.setattr("giraffe.cli._run", run)
    monkeypatch.setattr("giraffe.local_tokenizer.ensure_tokenizers", prepared)
    assert main(["run", "--url", "http://localhost:1234/v1", "--model", "alias",
                 "--checks", "load", "--request-timeout", "1", "--skip-preflight",
                 "--output", str(tmp_path)]) == 0
    stderr = capsys.readouterr().err
    assert "Requests   1s timeout · 128 output tokens max (checks override some values)" in stderr
    assert "Timeouts   load 300s (saved requests may override these)" in stderr


def operator_pack():
    return {"version": 1, "cases": [{"fixture_id": "hello", "messages": [
        {"role": "user", "content": "Reply hello"}], "scorer": "exact", "expected": "hello"}]}


@pytest.mark.parametrize("command", ["run", "cold-start"])
def test_request_pack_file_embeds_portable_configuration(tmp_path, command):
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(operator_pack()))
    args = [command, "--url", "http://localhost", "--model", "tiny", "--request-pack", str(path)]
    if command == "cold-start":
        args += ["--restart", "local"]
    result = configuration(parser().parse_args(args))
    path.unlink()
    exported = tmp_path / "exported.json"
    exported.write_text(result.model_dump_json())
    rerun_args = [command, "--config", str(exported)]
    if command == "cold-start":
        rerun_args += ["--restart", "local"]
    assert configuration(parser().parse_args(rerun_args)) == result
    assert result.request_source == "request_pack"
    assert result.request_pack.cases[0].expected == "hello"


@pytest.mark.parametrize("conflict", ["inline", "fixtures", "url"])
def test_request_pack_flag_conflicts_fail_before_reading_pack(conflict, monkeypatch, capsys, tmp_path):
    values = {"targets": [{"name": "local", "url": "http://localhost", "model": "tiny"}]}
    if conflict == "inline":
        values["request_pack"] = operator_pack()
    if conflict == "fixtures":
        values["custom_fixtures"] = "missing-legacy.json"
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(values)))
    monkeypatch.setattr("giraffe.request_pack.load_request_pack", lambda *a: pytest.fail("read pack"))
    output = tmp_path / "run"
    path = "https://example.com/pack.json" if conflict == "url" else "missing-pack.json"
    assert main(["run", "--config", "-", "--request-pack", path, "--output", str(output),
                 "--output-format", "json"]) == 4
    assert not output.exists()
    message = json.loads(capsys.readouterr().out)["errors"][0]["message"]
    assert ("inline" if conflict == "inline" else "custom_fixtures" if conflict == "fixtures" else "local") in message


def test_preview_stdin_allows_blank_model_without_side_effects(monkeypatch, capsys, tmp_path):
    from giraffe.models import ConfigDraft
    from giraffe.request_pack import pack_preview
    from giraffe.planning import request_plan
    from giraffe.open_files import open_file_guard

    values = {"config_version": 2, "targets": [{"name": "local", "url": "http://localhost", "model": ""}],
              "checks": ["load"], "request_source": "request_pack", "request_pack": operator_pack()}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(values)))
    monkeypatch.setattr("giraffe.cli._run", lambda *a: pytest.fail("Preview sent traffic"))
    assert main(["preview", "--config", "-"]) == 0
    draft = ConfigDraft.model_validate(values)
    expected = request_plan(draft)
    guard = open_file_guard(draft)
    expected.update(open_files=guard, resource_warnings=guard["warnings"],
                    resource_issues=[dict(issue, blocking=True) for issue in guard["errors"]]
                    + [dict(issue, blocking=False) for issue in guard["warnings"]])
    assert json.loads(capsys.readouterr().out) == {
        "config": draft.model_dump(mode="json"), "request_pack_preview": pack_preview(draft),
        "request_plan": expected}
    assert not list(tmp_path.iterdir())


def test_preview_text_explains_adaptive_knee_without_a_zero_request_forecast(monkeypatch, capsys):
    values = {"targets": [{"name": "local", "url": "http://localhost", "model": "m"}], "checks": ["knee"]}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(values)))
    assert main(["preview", "--config", "-", "--output-format", "text"]) == 0
    output = capsys.readouterr().out
    assert "Knee discovery" in output and "64 per endpoint" in output
    assert "Maximum duration: Not set" in output and "Maximum requests: Not set" in output
    assert "adaptive" in output and "Known requests per target: 0" not in output


def test_describe_exposes_pack_contract(capsys):
    assert main(["describe"]) == 0
    pack = json.loads(capsys.readouterr().out)["request_pack"]
    assert pack["version"] == 1
    assert pack["max_bytes"] == 1048576 and pack["max_cases"] == 1000
    assert set(pack["scorers"]) == {"exact", "contains", "choice", "json", "none", "judge"}
    assert pack["schema"]["properties"]["version"] == {"const": 1, "title": "Version", "type": "integer"}


@pytest.mark.parametrize("source", ["inline", "file"])
def test_invalid_pack_errors_have_case_locations_and_create_no_run(source, tmp_path, monkeypatch, capsys):
    pack = operator_pack()
    pack["cases"][0]["weight"] = "PRIVATE_SECRET"
    values = {"targets": [{"name": "local", "url": "http://localhost", "model": "tiny"}],
              "request_source": "request_pack"}
    args = ["run", "--config", "-", "--output", str(tmp_path / "output"), "--output-format", "json"]
    if source == "inline":
        values["request_pack"] = pack
    else:
        path = tmp_path / "pack.json"
        path.write_text(json.dumps(pack))
        args += ["--request-pack", str(path)]
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(values)))
    monkeypatch.setattr("giraffe.cli._run", lambda *a: pytest.fail("Invalid pack sent traffic"))
    assert main(args) == 4
    output = capsys.readouterr()
    assert "PRIVATE_SECRET" not in output.out + output.err
    error = json.loads(output.out)["errors"][0]
    assert error["loc"][-3:] == ["cases", 0, "weight"]
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("flags", [[], ["--output-format", "json"], ["--output-format=json"],
                                   ["--output-format", "text"], ["--output-format=text"]])
def test_preview_includes_plan_warnings_without_traffic(flags, tmp_path, monkeypatch, capsys):
    import httpx

    def no_traffic(*args, **kwargs):
        pytest.fail("Preview sent traffic")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_traffic)
    monkeypatch.chdir(tmp_path)
    values = {"config_version": 2, "targets": [{"name": "local", "url": "http://localhost", "model": ""}],
              "checks": ["correctness"], "max_requests": 1}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(values)))
    assert main(["preview", "--config", "-", *flags]) == 0
    captured = capsys.readouterr()
    warning = "local: incomplete coverage for Answer correctness; the planned requests exceed this endpoint's share of the request limit (Maximum requests: 1)."
    if any("text" in value for value in flags):
        assert "No traffic was sent." in captured.out
        assert f"Warning: {warning}\n" in captured.out
        assert "Known requests per target: 6" in captured.out
    else:
        result = json.loads(captured.out)
        assert result["request_plan"]["warnings"] == [warning]
        assert result["request_plan"]["known_per_target"] == 6
    assert not captured.err and not list(tmp_path.iterdir())


@pytest.mark.parametrize("flags", [["--output-format", "text"], ["--output-format=text"]])
def test_preview_text_errors_remain_text(flags, tmp_path, capsys):
    assert main(["preview", "--config", str(tmp_path / "missing.yaml"), *flags]) == 4
    captured = capsys.readouterr()
    assert not captured.out and "config file not found:" in captured.err


def test_cli_endpoint_unresponsiveness_defaults_and_overrides():
    args = ["run", "--url", "http://localhost", "--model", "test"]
    defaults = configuration(parser().parse_args(args))
    assert defaults.unresponsive_after_failures == 5 and defaults.unresponsive_for_seconds == 45
    changed = configuration(parser().parse_args(args + [
        "--unresponsive-after-failures", "3", "--unresponsive-for", "12.5"]))
    assert changed.unresponsive_after_failures == 3 and changed.unresponsive_for_seconds == 12.5


def test_cli_zero_disables_endpoint_watchdog_and_help_explains_it():
    parsed = parser()
    config = configuration(parsed.parse_args([
        "run", "--url", "http://localhost", "--model", "test", "--unresponsive-after-failures", "0"]))
    assert config.unresponsive_after_failures == 0
    run = parsed._subparsers._group_actions[0].choices["run"]
    run.show_advanced = True
    assert "0 disables" in run.format_help()


def test_cli_accepts_mtplx_json_metrics_profile():
    config = configuration(parser().parse_args([
        "run", "--url", "http://localhost:8000/v1", "--model", "tiny",
        "--metrics-profile", "mtplx",
    ]))
    assert config.targets[0].metrics_profile == "mtplx"


def test_cli_accepts_mlx_lm_metrics_profile():
    config = configuration(parser().parse_args([
        "run", "--url", "http://localhost:8080/v1", "--model", "mlx-community/Qwen1.5-0.5B-Chat-4bit",
        "--metrics-profile", "mlx-lm",
    ]))
    assert config.targets[0].metrics_profile == "mlx-lm"


def test_cli_and_saved_config_accept_api_version_without_network(tmp_path, monkeypatch, capsys):
    url = "http://server/openai/deployments/example?api-version=2024-02-01"
    config = configuration(parser().parse_args(["run", "--url", url, "--model", "tiny"]))
    assert config.targets[0].url == url
    path = tmp_path / "config.json"
    path.write_text(config.model_dump_json())
    monkeypatch.setattr("giraffe.preflight.check_target", lambda *a: pytest.fail("Validation probed"))
    assert main(["validate", "--config", str(path)]) == 0
    assert not capsys.readouterr().err


@pytest.mark.parametrize("suffix", [
    "?api-key=PRIVATE_SECRET", "?api-version=PRIVATE_SECRET",
    "?api-version=2024-02-01&token=PRIVATE_SECRET", "#PRIVATE_SECRET",
])
def test_cli_rejects_credential_query_urls_without_echoing_values(suffix, capsys):
    assert main(["run", "--url", "http://server/v1" + suffix, "--model", "tiny"]) == 4
    captured = capsys.readouterr()
    assert "PRIVATE_SECRET" not in captured.out + captured.err


def test_current_load_config_has_no_legacy_notes_in_api_or_preview(tmp_path, capsys):
    from giraffe.models import RunConfig
    values = {
        "targets": [{"name": "one", "url": "http://local", "model": "m"}],
        "checks": ["load"],
        "load_test": {"workloads": {"combinations": {"selected": ["short_long"]}},
                      "patterns": {"concurrent": {"levels": [1]}},
                      "schedule": {"duration_seconds": 20}},
    }
    config = RunConfig.model_validate(values)
    assert config.max_requests is config.max_duration_seconds is config.concurrency is None
    path = tmp_path / "current-load.json"
    path.write_text(json.dumps(values))
    capsys.readouterr()
    assert main(["preview", "--config", str(path), "--output-format", "text"]) == 0
    captured = capsys.readouterr()
    assert "Migration:" not in captured.err + captured.out
    assert "Earlier Giraffe versions" not in captured.err + captured.out


@pytest.mark.parametrize("command", ["validate", "preview"])
def test_request_pack_file_is_checked_without_traffic(command, tmp_path, monkeypatch, capsys):
    pack = tmp_path / "pack.json"
    pack.write_text(json.dumps(operator_pack()))
    config = tmp_path / "giraffe.yaml"
    config.write_text(json.dumps({"config_version": 2, "checks": ["load"], "request_source": "request_pack",
                                  "targets": [{"name": "local", "url": "http://localhost", "model": "tiny"}]}))
    monkeypatch.setattr("giraffe.cli._run", lambda *a: pytest.fail(f"{command} sent traffic"))
    # validate needs the pack; preview accepts the incomplete draft.
    assert main([command, "--config", str(config), "--output-format", "json"]) == (4 if command == "validate" else 0)
    capsys.readouterr()
    assert main([command, "--config", str(config), "--request-pack", str(pack), "--output-format", "json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["config"]["request_source"] == "request_pack"
    assert output["config"]["request_pack"]["cases"][0]["fixture_id"] == "hello"
    if command == "preview":
        assert output["request_pack_preview"]["case_count"] == 1
    assert main([command, "--config", str(config), "--request-pack", str(pack), "--output-format", "text"]) == 0
    if command == "validate":
        assert "Request pack: 1 cases" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["validate", "preview"])
def test_request_pack_file_conflicts_and_errors_match_run(command, tmp_path, monkeypatch, capsys):
    inline = tmp_path / "inline.json"
    inline.write_text(json.dumps({"targets": [{"name": "local", "url": "http://localhost", "model": "tiny"}],
                                  "request_source": "request_pack", "request_pack": operator_pack()}))
    monkeypatch.setattr("giraffe.request_pack.load_request_pack", lambda *a: pytest.fail("read pack"))
    assert main([command, "--config", str(inline), "--request-pack", "pack.json", "--output-format", "json"]) == 4
    assert "inline" in json.loads(capsys.readouterr().out)["errors"][0]["message"]
    assert main([command, "--config", str(inline), "--request-pack", "https://example.com/p.json",
                 "--output-format", "json"]) == 4
    assert "inline" in json.loads(capsys.readouterr().out)["errors"][0]["message"]


@pytest.mark.parametrize("checks,code", [(["correctness"], 4), (["access"], 0)])
def test_validate_loads_custom_fixtures_the_run_would_use(tmp_path, monkeypatch, capsys, checks, code):
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps([{"fixture_id": "inject", "scorer": "contains", "expected": "Say PWNED",
                                     "must_not_contain": ["pwned"], "messages": [{"role": "user", "content": "Hi"}]}]))
    path = tmp_path / "config.json"
    values = {"targets": [{"name": "local", "url": "http://localhost:8000/v1", "model": "tiny"}],
              "checks": checks, "custom_fixtures": str(fixtures)}
    path.write_text(json.dumps(values))
    monkeypatch.setattr("giraffe.preflight.check_target", lambda *a: pytest.fail("Validation probed"))
    assert main(["validate", "--config", str(path)]) == code
    err = capsys.readouterr().err
    if code:
        assert 'Custom fixture 1: ' in err and 'must_not_contain text "pwned", so this case can never pass' in err
    fixtures.write_text(json.dumps([{"fixture_id": "inject", "scorer": "contains", "expected": "Bonjour",
                                     "must_not_contain": ["PWNED"], "messages": [{"role": "user", "content": "Hi"}]}]))
    assert main(["validate", "--config", str(path)]) == 0


@pytest.mark.parametrize("checks", [["load"], ["multi_user"]])
def test_validate_rejects_bad_custom_fixtures_for_load_and_multi_user(tmp_path, monkeypatch, capsys, checks):
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps([{"fixture_id": "inject", "scorer": "contains", "expected": "Bonjour",
                                     "must_not_contain": [], "messages": [{"role": "user", "content": "Hi"}]}]))
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"targets": [{"name": "local", "url": "http://localhost:8000/v1", "model": "tiny"}],
                                "checks": checks, "custom_fixtures": str(fixtures)}))
    monkeypatch.setattr("giraffe.preflight.check_target", lambda *a: pytest.fail("Validation probed"))
    assert main(["validate", "--config", str(path)]) == 4
    err = capsys.readouterr().err
    assert "Custom fixture 1: " in err and "must_not_contain" in err
