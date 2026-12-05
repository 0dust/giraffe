"""Native CLI behaviors that differ between Windows and POSIX."""

import asyncio
import io
import json
import os
import signal
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from giraffe import cli
from giraffe.cli_parser import load_configuration
from giraffe.models import RunConfig, RunReport
from giraffe.storage import pid_alive


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_cli_reads_powershell_configuration_encodings(tmp_path, encoding):
    path = tmp_path / "按名称 配置.yaml"
    path.write_bytes("model: 麒麟".encode(encoding))
    assert load_configuration(path) == {"model": "麒麟"}


def test_redirected_console_can_print_unicode_paths_in_a_legacy_codepage():
    output = io.BytesIO()
    stream = cli._PipeSafeStream(io.TextIOWrapper(output, encoding="cp1252"))
    assert stream.write("C:/麒麟") == len("C:/麒麟")
    stream.flush()
    assert output.getvalue() == rb"C:/\u9e92\u9e9f"


def test_validate_show_config_preserves_unicode_json_in_a_legacy_codepage(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text(
        "targets:\n  - name: local\n    url: http://localhost\n    model: test🦒\n",
        encoding="utf-8",
    )
    output = io.BytesIO()
    with io.TextIOWrapper(output, encoding="cp1252") as stream:
        monkeypatch.setattr(sys, "stdout", stream)
        assert cli.main(["validate", "--config", str(path), "--show-config"]) == 0
        stream.flush()
        normalized = output.getvalue().decode("cp1252").partition("\n{")[2]
        assert json.loads("{" + normalized)["targets"][0]["model"] == "test🦒"


@pytest.mark.realtime(reason="probes an actual child process before and after its exit")
def test_owner_pid_probe_keeps_live_process_and_recognizes_its_exit():
    with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.buffer.read(1)"],
                          stdin=subprocess.PIPE) as child:
        try:
            assert pid_alive(child.pid, uncertain=False)
            child.stdin.write(b"x")
            child.stdin.flush()
            assert child.wait(timeout=5) == 0
            assert not pid_alive(child.pid, uncertain=True)
        finally:
            if child.poll() is None:
                child.kill()


async def test_windows_interrupt_wakes_run_and_restores_previous_handler(monkeypatch):
    loop = asyncio.get_running_loop()
    previous = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(**{**vars(sys), "platform": "win32"}))

    def unsupported(*args):
        raise NotImplementedError

    monkeypatch.setattr(loop, "add_signal_handler", unsupported)
    partial = RunReport(run_id="partial", started_at="now", finished_at="now",
                        overall="inconclusive", manifest={})

    async def run(config, *, progress, stop_event):
        signal.raise_signal(signal.SIGINT)
        await asyncio.sleep(0)
        assert stop_event.is_set()
        return partial

    monkeypatch.setattr("giraffe.runner.run_suite", run)
    config = RunConfig(targets=[{"name": "local", "url": "http://localhost", "model": "test"}])
    with pytest.raises(asyncio.CancelledError) as cancelled:
        await cli._run(config, quiet=True)
    assert cancelled.value.giraffe_report is partial
    assert signal.getsignal(signal.SIGINT) is previous


@pytest.mark.skipif(os.name != "nt", reason="requires a private Windows console")
@pytest.mark.realtime(reason="waits for a Windows console control event in a real CLI subprocess")
def test_console_ctrl_c_saves_partial_report(tmp_path):
    # CREATE_NEW_CONSOLE ensures the event reaches only this CLI's console.
    program = textwrap.dedent("""
        import asyncio
        import os
        import signal
        import sys
        from giraffe import cli, runner
        from giraffe.models import RunReport

        async def interrupted(config, *, progress, stop_event, **kwargs):
            os.kill(0, signal.CTRL_C_EVENT)
            await asyncio.wait_for(stop_event.wait(), timeout=10)
            return RunReport(run_id="partial", started_at="now", finished_at="now",
                             overall="inconclusive", abort_reason="cancelled by user",
                             manifest={"config": config.model_dump(mode="json")})

        runner.run_suite = interrupted
        raise SystemExit(cli.main(["run", "--url", "http://localhost", "--model", "tiny",
                                   "--skip-preflight", "--output", sys.argv[1],
                                   "--min-free-disk", "0", "--json", "--no-html"]))
    """)
    directory = tmp_path / "partial"
    result = subprocess.run([sys.executable, "-c", program, str(directory)],
                            capture_output=True, text=True, timeout=30,
                            creationflags=subprocess.CREATE_NEW_CONSOLE)
    assert result.returncode == 130, result.stderr
    assert json.loads(result.stdout)["exit_code"] == 130
    assert json.loads((directory / "report.json").read_bytes())["run_id"] == "partial"
