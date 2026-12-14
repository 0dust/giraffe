"""report.html has one writer: source-hashed, compare-and-replace, never recreating a deleted run."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from giraffe import report_html
from giraffe.models import RunReport
from giraffe.report_export import display_path, page_source
from giraffe.report_html import (DISCARDED, FAILED, INTERRUPTED, SKIPPED, WRITTEN, is_current, record_html_warning,
                                 write_report_html)
from giraffe.reporting import write_comparison_report, write_report
from giraffe.storage import apply_cleanup
from giraffe.web import create_app
from tests.test_report_export import page_payload
from tests.test_ci_cli import interrupted_cli_run
from tests.test_report_write_failures import tiny_report


def saved_run(root: Path, name: str = "run-a") -> Path:
    directory = root / name
    write_report(tiny_report(), directory)
    (directory / ".web.json").write_text(json.dumps({"id": name, "state": "completed",
                                                     "started_at": "2026-01-01T00:00:00+00:00"}))
    return directory


def test_written_page_records_the_exact_report_json_it_was_rendered_from(tmp_path):
    directory = saved_run(tmp_path)
    result = write_report_html(directory)
    assert result.status == WRITTEN and result.path == directory / "report.html" and result.warning is None
    import hashlib
    digest = hashlib.sha256((directory / "report.json").read_bytes()).hexdigest()
    page = (directory / "report.html").read_text(encoding="utf-8")
    assert page_source(page[:4096]) == {"report_sha256": digest, "run_dir": display_path(directory)}
    assert page_payload(page)["meta"]["source"] == {"report_sha256": digest, "run_dir": display_path(directory)}
    assert is_current(directory)
    # Any change to report.json, even one that keeps its size and time, makes the page stale.
    stat = (directory / "report.json").stat()
    data = (directory / "report.json").read_bytes()
    (directory / "report.json").write_bytes(data.replace(b'"pass"', b'"fail"', 1))
    os.utime(directory / "report.json", ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert not is_current(directory)
    # The same page in another folder (moved or copied run) is not current there.
    copy = tmp_path / "copy"
    shutil.copytree(directory, copy)
    (copy / "report.json").write_bytes(data)
    assert not is_current(copy)
    assert write_report_html(copy).status == WRITTEN and is_current(copy)


def test_export_with_older_embedded_renderer_is_stale(tmp_path, monkeypatch):
    from giraffe import report_export

    directory = saved_run(tmp_path)
    assert write_report_html(directory).status == WRITTEN
    assert is_current(directory)
    css, run_view, report_view = report_export._assets()
    monkeypatch.setattr(report_export, "_assets", lambda: (css, run_view + "changed", report_view))
    report_export._renderer_version.cache_clear()
    try:
        assert not is_current(directory)
    finally:
        report_export._renderer_version.cache_clear()


def test_download_recomputes_embedded_performance_after_a_schema_change(tmp_path, monkeypatch):
    from giraffe import performance, report_export

    directory = saved_run(tmp_path)
    assert write_report_html(directory).status == WRITTEN
    assert is_current(directory)
    # The measurement definition can change while report.json and the UI assets stay identical.
    monkeypatch.setattr(performance, "PERFORMANCE_SCHEMA", performance.PERFORMANCE_SCHEMA + 1)
    report_export._renderer_version.cache_clear()
    try:
        assert not is_current(directory)
        download = tmp_path / "download.html"
        assert write_report_html(directory, output=download, reuse_current=True).status == WRITTEN
        embedded = page_payload(download.read_text(encoding="utf-8"))["performance"]
        assert {value["performance_schema"] for value in embedded["values"]} == {performance.PERFORMANCE_SCHEMA}
    finally:
        report_export._renderer_version.cache_clear()


def test_an_export_page_of_another_format_is_never_current(tmp_path):
    directory = saved_run(tmp_path)
    (directory / "report.html").write_text('<!doctype html><meta name="giraffe-export" content="1"><title>old</title>')
    assert not is_current(directory)


def test_the_export_names_its_run_in_an_escaped_marker_not_through_its_title(tmp_path):
    from giraffe.report_html import html_run_id

    value = tiny_report()
    value.run_id = 'a "quoted" <run> & id'
    directory = tmp_path / "run"
    write_report(value, directory)
    assert write_report_html(directory).status == WRITTEN
    head = (directory / "report.html").read_text(encoding="utf-8")[:report_html.HTML_MARKER_BYTES]
    assert '<meta name="giraffe-run-id" content="a &quot;quoted&quot; &lt;run&gt; &amp; id">' in head
    assert html_run_id(directory / "report.html") == value.run_id
    # Without the marker the page is not Giraffe HTML.
    stripped = re.sub(r'<meta name="giraffe-run-id"[^>]*>', "", head)
    assert report_html._page_run_id(stripped) is None


async def test_one_freshness_test_for_the_summary_listing_the_download_and_its_reuse(tmp_path, capsys):
    """Only an exported page whose recorded report.json hash and folder match is current, whatever the times."""
    from giraffe.cli import main
    from giraffe.report_html import companion_html, html_run_id

    directory = saved_run(tmp_path)
    run_id = json.loads((directory / "report.json").read_text(encoding="utf-8"))["run_id"]
    json_path, page = directory / "report.json", directory / "report.html"

    def listed() -> bool:
        assert main(["report", str(directory), "--summary-md", str(tmp_path / "s.md")]) == 0
        out, markdown = capsys.readouterr().out, (tmp_path / "s.md").read_text(encoding="utf-8")
        shown = f"  HTML   {page}" in out.splitlines()
        assert shown == (f"- HTML: {page}" in markdown.splitlines())
        assert shown != (f"giraffe report {directory} --html" in out)
        return shown

    async def downloaded() -> bytes:
        app = create_app(tmp_path)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://127.0.0.1:8787") as client:
                response = await client.get(f"/api/runs/{directory.name}/report.html")
        assert response.status_code == 200
        return response.content

    assert write_report_html(directory).status == WRITTEN
    assert html_run_id(page) == run_id  # the export names its run like every Giraffe page
    os.utime(page, (1, 1))  # older than report.json, same report: still current
    assert is_current(directory) and companion_html(json_path) == page and listed()
    exported = page.read_bytes()
    assert await downloaded() == exported  # served as saved, not rendered again
    json_path.write_bytes(json_path.read_bytes() + b"\n")  # same run id and times can follow; the hash does not
    assert not is_current(directory) and companion_html(json_path) is None and not listed()



@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
def test_report_json_replaced_during_the_render_discards_the_page_silently(tmp_path):
    """Competing writers (finding 3): the slower, older render never replaces the newer page."""
    directory = saved_run(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def slow(path, temporary):
        result = report_html.render_file(path, temporary)
        entered.set()
        assert release.wait(5)
        return result

    outcome = {}
    worker = threading.Thread(target=lambda: outcome.update(result=write_report_html(directory, render=slow)))
    worker.start()
    assert entered.wait(10)
    compared = RunReport.model_validate_json((directory / "report.json").read_text(encoding="utf-8"))
    compared.warnings.append("COMPARED-MARKER")
    write_comparison_report(compared, directory, max_run_storage=0)
    release.set()
    worker.join()
    assert outcome["result"].status == DISCARDED and outcome["result"].warning is None
    assert not (directory / "report.html").exists()
    assert not list(directory.glob("*.tmp"))
    # The comparison's own writer exports the new report.
    assert write_report_html(directory).status == WRITTEN
    assert "COMPARED-MARKER" in json.dumps(page_payload((directory / "report.html").read_text(encoding="utf-8"))["detail"])
    assert is_current(directory)


def test_a_run_deleted_during_the_render_is_not_recreated(tmp_path):
    """Cleanup during the write (finding 2): no ghost folder, no warning, no metadata."""
    directory = saved_run(tmp_path)

    def cleanup_during_render(path, temporary):
        result = report_html.render_file(path, temporary)
        deleted = apply_cleanup(tmp_path, [directory.name], active_id=None, older_than_days=1)
        assert deleted["deleted"] == [directory.name]
        return result

    result = write_report_html(directory, render=cleanup_during_render)
    assert result.status == DISCARDED and result.warning is None
    assert not directory.exists()
    record_html_warning(directory, "HTML report could not be saved: disk full; report.json is complete")
    assert not directory.exists()
    assert list(tmp_path.iterdir()) == []


def test_record_html_warning_appends_once_and_logs_failures(tmp_path, caplog, monkeypatch):
    directory = saved_run(tmp_path)
    record_html_warning(directory, "First warning.")
    record_html_warning(directory, "First warning.")
    record_html_warning(directory, None)
    assert json.loads((directory / ".web.json").read_text(encoding="utf-8"))["error"] == "First warning."

    def failing(*args, **kwargs):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(report_html, "update_metadata", failing)
    record_html_warning(directory, "Second warning.")
    assert "Could not record the report.html warning" in caplog.text


def test_storage_limit_skips_with_one_warning_and_counts_both_files(tmp_path, monkeypatch):
    # The page embeds its export time inside the gzip payload, so the compressed size can change when two
    # renders straddle a second; freeze it so the probe and the folder page are the same size.
    from datetime import datetime, timezone

    from giraffe import report_export

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(report_export, "datetime", FrozenDatetime)
    directory = saved_run(tmp_path)
    json_size = (directory / "report.json").stat().st_size
    probe = write_report_html(directory, output=tmp_path / "probe.html")
    size = (tmp_path / "probe.html").stat().st_size
    assert probe.status == WRITTEN
    assert write_report_html(directory, max_run_storage=json_size + size).status == WRITTEN
    skipped = write_report_html(directory, max_run_storage=json_size + size - 1)
    assert skipped.status == SKIPPED and skipped.path is None
    assert skipped.warning.startswith("HTML report skipped: report.html (") and skipped.warning.endswith("report.json is complete")
    assert not (directory / "report.html").exists()
    # An explicit output outside the folder is not part of the run's storage.
    assert write_report_html(directory, max_run_storage=1, output=tmp_path / "elsewhere.html").status == WRITTEN


def test_one_formatter_for_every_page_warning(tmp_path):
    directory = tmp_path / "run"
    assert report_html.html_warning(SKIPPED, directory=directory, detail=(2048, 1024)) == (
        "HTML report skipped: report.html (2 KiB) would exceed the per-run storage limit (1 KiB); report.json is complete")
    assert report_html.html_warning(FAILED, directory=directory, detail=OSError(28, "full")) == (
        "HTML report could not be saved: disk full; report.json is complete")
    assert report_html.html_warning(FAILED, directory=directory, detail=ValueError("x")) == (
        "HTML report could not be generated (ValueError); report.json is complete")
    assert report_html.html_warning(INTERRUPTED, directory=directory) == (
        f"report.html not written (interrupted). Regenerate: giraffe report {display_path(directory)} --html")
    assert report_html.html_warning(WRITTEN, directory=directory) is None


def test_the_child_render_reports_the_original_error(tmp_path):
    from scripts.measure_storage import synthetic_report

    directory = tmp_path / "saved"
    write_report(synthetic_report(2, 10, "all"), directory)
    raw = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    next(iter(raw["inputs"].values()))[0]["content"] = "changed evidence"
    (directory / "report.json").write_text(json.dumps(raw))
    result = write_report_html(directory, isolate=True)
    assert result.status == FAILED and "SHA-256 mismatch" in result.detail
    assert result.warning == "HTML report could not be generated (ValidationError); report.json is complete"
    assert not list(directory.glob("*.tmp"))


@pytest.mark.parametrize("home_relative", [True, False])
def test_commands_and_paths_hide_the_home_folder_and_still_run_in_bash(tmp_path, monkeypatch, home_relative):
    home = tmp_path / "home" / "someone"
    parent = home / "my runs" if home_relative else tmp_path / "outside"
    directory = saved_run(parent, "run 'a'")
    monkeypatch.setenv("HOME", str(home))
    shown = display_path(directory)
    if home_relative:
        assert shown == "~/" + "'my runs/run '\"'\"'a'\"'\"''" and "someone" not in shown
    else:
        assert shown.startswith("'/") and str(directory) in shown.replace("'\"'\"'", "'")
    assert write_report_html(directory).status == WRITTEN
    payload = page_payload((directory / "report.html").read_text(encoding="utf-8"))
    if home_relative:
        assert "someone" not in json.dumps(payload["next_run"]) + json.dumps(payload["meta"])
    expanded = subprocess.run(["bash", "-c", f"printf %s {shown}"], capture_output=True, text=True,
                              env={**os.environ, "HOME": str(home)}).stdout
    assert Path(expanded).resolve() == directory.resolve()
    assert payload["next_run"]["from"] == f"giraffe run --from {shown}"


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
def test_the_ui_server_never_renders_report_html_in_its_own_process(tmp_path, monkeypatch):
    """Finding 1: post-run, comparison and download pages are rendered by a child process."""
    from tests.test_web import config, report as web_report, saved_comparison_fixture

    def in_server(*args, **kwargs):
        raise AssertionError("report.html rendered inside the UI server")

    async def runner(configuration, **kwargs):
        return web_report(configuration)

    monkeypatch.setattr("giraffe.web.run_suite", runner)
    monkeypatch.setattr(report_html, "render_file", in_server)
    pids = []
    child = report_html._render_in_child

    def recording(directory, temporary, *group):
        value = child(directory, temporary, *group)
        pids.append(value)
        return value

    monkeypatch.setattr(report_html, "_render_in_child", recording)

    async def scenario():
        app = create_app(tmp_path, min_free_disk=0)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://127.0.0.1:8787") as client:
                identifier = (await client.post("/api/runs", json={"config": config()})).json()["id"]
                for _ in range(1000):
                    if (tmp_path / identifier / "report.html").is_file():
                        break
                    await asyncio.sleep(0.01)
                assert is_current(tmp_path / identifier)
                (tmp_path / identifier / "report.html").unlink()
                download = await client.get(f"/api/runs/{identifier}/report.html")
                assert download.status_code == 200 and b'name="giraffe-export"' in download.content
                baseline = (await client.post("/api/baselines", json={"run_id": "before", "name": "Before"})).json()
                compared = await client.post("/api/runs/after/compare", json={"baseline_id": baseline["id"]})
                assert compared.status_code == 200 and compared.json()["warning"] is None
                assert is_current(tmp_path / "after")
        return identifier

    saved_comparison_fixture(tmp_path, "before")
    saved_comparison_fixture(tmp_path, "after")
    asyncio.run(scenario())
    assert len(pids) == 3  # The finished run's page, the download and the comparison's page, all from the child.


def test_cli_ctrl_c_during_the_render_skips_only_the_page(tmp_path, monkeypatch, capsys, local_tokenizer):
    """Finding 6: the verdict and exit code stay; one warning says how to regenerate."""
    from giraffe.cli import main
    from tests.test_storage_cli_regressions import report, run_arguments

    async def run(config, **kwargs):
        return report("pass")

    def interrupted(directory, temporary):
        signal.raise_signal(signal.SIGINT)
        raise AssertionError("SIGINT did not stop the render")

    monkeypatch.setattr("giraffe.cli._run", run)
    monkeypatch.setattr(report_html, "render_file", interrupted)
    directory = tmp_path / "one"
    assert main(run_arguments(directory)) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["outcome"] == "pass" and output["report_paths"]["html"] is None
    expected = f"report.html not written (interrupted). Regenerate: giraffe report {display_path(directory)} --html"
    assert output["warnings"].count(expected) == 1
    assert not (directory / "report.html").exists() and not list(directory.glob("*.tmp"))
    assert json.loads((directory / "report.json").read_text(encoding="utf-8"))["overall"] == "pass"


def test_cli_prints_the_page_stage_and_cleans_up_after_the_page(tmp_path, monkeypatch, capsys, local_tokenizer):
    """Finding 5: automatic cleanup sees report.html, so its size counts."""
    from giraffe.cli import main
    import giraffe.storage
    from tests.test_storage_cli_regressions import report, run_arguments

    async def run(config, **kwargs):
        return report("pass")

    seen = []
    original = giraffe.storage.automatic_cleanup

    def cleanup(root, policy, *, active_id, **kwargs):
        seen.append((Path(root) / active_id / "report.html").is_file())
        return original(root, policy, active_id=active_id, **kwargs)

    monkeypatch.setattr("giraffe.cli._run", run)
    monkeypatch.setattr(giraffe.storage, "automatic_cleanup", cleanup)
    directory = tmp_path / "one"
    arguments = [argument for argument in run_arguments(directory) if argument not in {"--output-format", "json"}]
    assert main([*arguments, "--runs-dir", str(tmp_path), "--auto-cleanup-keep-latest", "5"]) == 0
    assert seen == [True]
    err = capsys.readouterr().err
    assert len(re.findall(r"^ +\S+  Writing report\.html$", err, re.M)) == 1  # a stage line like the others
    assert json.loads((directory / ".web.json").read_text(encoding="utf-8"))["auto_cleanup"]["deleted"] == []


# --- Round 2: render slots, child lifetime, the folder file lock -------------------------------

def test_a_folder_deleted_before_the_render_starts_is_not_recreated(tmp_path):
    """The writer cannot create its temporary file: discarded, no warning, no folder."""
    directory = saved_run(tmp_path)
    shutil.rmtree(directory)
    result = write_report_html(directory)
    assert result.status == DISCARDED and result.warning is None
    assert not directory.exists() and list(tmp_path.iterdir()) == []


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
def test_a_copy_waiting_for_a_render_serves_the_page_that_render_saved(tmp_path):
    """A download behind another writer of the same run does not render it a second time."""
    directory = saved_run(tmp_path)
    entered, release = threading.Event(), threading.Event()
    renders = []

    def slow(path, temporary):
        renders.append(path)
        result = report_html.render_file(path, temporary)
        entered.set()
        assert release.wait(10)
        return result

    writer = threading.Thread(target=lambda: write_report_html(directory, render=slow))
    writer.start()
    assert entered.wait(10)
    copied = {}
    download = threading.Thread(target=lambda: copied.update(
        result=write_report_html(directory, output=tmp_path / "download.html", render=slow, reuse_current=True)))
    download.start()
    download.join(0.5)
    assert download.is_alive()  # It waits for the render slot.
    release.set()
    writer.join(10)
    download.join(10)
    assert len(renders) == 1
    assert copied["result"].status == WRITTEN
    assert (tmp_path / "download.html").read_bytes() == (directory / "report.html").read_bytes()


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
async def test_a_long_render_holds_up_no_other_run_cleanup_or_comparison(tmp_path, monkeypatch):
    """While one run's page renders, another run's saved page, cleanup and a comparison go ahead."""
    from tests.test_web import browser, saved_comparison_fixture

    big = saved_run(tmp_path, "big")
    small = saved_run(tmp_path, "small")
    assert write_report_html(small).status == WRITTEN
    saved_comparison_fixture(tmp_path, "before")
    saved_comparison_fixture(tmp_path, "after")
    entered, release = threading.Event(), threading.Event()
    renders = []
    child = report_html._render_in_child

    def render(source, temporary, *group):
        renders.append(source.parent.name)
        if source.parent == big:
            entered.set()
            assert release.wait(20)
        return child(source, temporary, *group)

    monkeypatch.setattr(report_html, "_render_in_child", render)
    async with browser(tmp_path) as client:
        baseline = (await client.post("/api/baselines", json={"run_id": "before", "name": "Before"})).json()
        rendering = asyncio.create_task(client.get("/api/runs/big/report.html"))
        assert await asyncio.to_thread(entered.wait, 10)
        comparing = asyncio.create_task(client.post("/api/runs/after/compare", json={"baseline_id": baseline["id"]}))
        await asyncio.sleep(0.5)  # The comparison saves report.json, then waits for a render slot for its page.
        current = await asyncio.wait_for(client.get("/api/runs/small/report.html"), 2)
        assert current.status_code == 200 and current.content == (small / "report.html").read_bytes()
        assert (await asyncio.wait_for(client.post("/api/storage/cleanup", json={"ids": []}), 2)).status_code == 200
        assert not comparing.done()
        release.set()
        assert (await comparing).status_code == 200
        assert (await rendering).status_code == 200
    assert renders == ["big", "after"]  # The small run's current page was copied, not rendered.


def test_a_child_render_that_runs_too_long_is_stopped_and_leaves_no_page(tmp_path, monkeypatch):
    directory = saved_run(tmp_path)
    monkeypatch.setattr(report_html, "RENDER_TIMEOUT_SECONDS", 0.01)
    started = []
    start = report_html.ChildRenders._start

    def recorded(self, *args, **kwargs):
        started.append(start(self, *args, **kwargs))
        return started[-1]

    monkeypatch.setattr(report_html.ChildRenders, "_start", recorded)
    outcome = {}
    worker = threading.Thread(target=lambda: outcome.update(result=write_report_html(directory, isolate=True)))
    worker.start()
    worker.join(30)
    assert not worker.is_alive()
    result = outcome["result"]
    assert result.status == INTERRUPTED
    assert result.warning.startswith("report.html not written: rendering took longer than ")
    assert result.warning.endswith(f". Regenerate: giraffe report {display_path(directory)} --html")
    assert started and started[0].poll() is not None
    assert not (directory / "report.html").exists() and not list(directory.glob("report.html.*.tmp"))


def test_every_interruption_has_one_warning_and_none_is_a_failure(tmp_path):
    directory = tmp_path / "run"
    regenerate = f"Regenerate: giraffe report {display_path(directory)} --html"
    assert report_html.RENDER_TIMEOUT_SECONDS == 15 * 60
    assert report_html.html_warning(INTERRUPTED, directory=directory, detail=report_html.TIMED_OUT) == (
        f"report.html not written: rendering took longer than 15 minutes. {regenerate}")
    assert report_html.html_warning(INTERRUPTED, directory=directory, detail=report_html.SERVER_STOPPED) == (
        f"report.html not written: the UI server stopped. {regenerate}")
    # One wording for an interruption, whoever stopped the render: Ctrl-C in the CLI, or a killed child (P3-1).
    for interruption in (None, report_html.KILLED):
        assert report_html.html_warning(INTERRUPTED, directory=directory, detail=interruption) == (
            f"report.html not written (interrupted). {regenerate}")


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="POSIX reports death by signal in the exit status")
def test_a_killed_child_render_is_an_interruption_not_a_failure(tmp_path, monkeypatch):
    directory = saved_run(tmp_path)
    start = report_html.ChildRenders._start

    def killed(self, *args, **kwargs):
        process = start(self, *args, **kwargs)
        os.kill(process.pid, signal.SIGKILL)
        return process

    monkeypatch.setattr(report_html.ChildRenders, "_start", killed)
    result = write_report_html(directory, isolate=True)
    assert result.status == INTERRUPTED
    assert result.warning == f"report.html not written (interrupted). Regenerate: giraffe report {display_path(directory)} --html"
    assert not (directory / "report.html").exists() and not list(directory.glob("report.html.*.tmp"))


def _children_of(pid: int) -> list[int]:
    listed = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    return [int(value) for value in listed]


def _exited(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
@pytest.mark.skipif(shutil.which("pgrep") is None, reason="needs pgrep to find the child render")
def test_the_child_render_has_its_own_session_and_exits_when_its_parent_dies(tmp_path):
    """A terminal Ctrl-C reaches only the server; a server that dies takes its renders with it."""
    directory = saved_run(tmp_path)
    parent = subprocess.Popen([sys.executable, "-c", "import sys; from pathlib import Path; "
                               "from giraffe import report_html; "
                               "report_html._CHILD_PROGRAM = report_html._CHILD_PROGRAM.replace("
                               "'from pathlib import Path', 'import time; time.sleep(60); from pathlib import Path'); "
                               "report_html.write_report_html(Path(sys.argv[1]), isolate=True)", str(directory)])
    child = None
    try:
        deadline = time.monotonic() + 20
        while child is None and time.monotonic() < deadline:
            children = _children_of(parent.pid)
            child = children[0] if children else None
            time.sleep(0.05)
        assert child is not None
        assert os.getsid(child) == child != os.getsid(0)
        parent.kill()
        parent.wait(10)
        assert _exited(child, 10)
    finally:
        parent.kill()
        if child is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(child, signal.SIGKILL)


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
async def test_shutdown_waits_briefly_for_page_renders_then_stops_them(tmp_path, monkeypatch):
    """The server waits a short grace period for a page, then stops its render and records why."""
    import giraffe.web as web
    from tests.test_web import config, report as web_report

    async def runner(configuration, **kwargs):
        return web_report(configuration)

    monkeypatch.setattr(web, "run_suite", runner)
    monkeypatch.setattr(web, "_SHUTDOWN_RENDER_SECONDS", 0.5)
    monkeypatch.setattr(report_html, "RENDER_TIMEOUT_SECONDS", 20)
    started = []
    start = report_html.ChildRenders._start

    def stalled(self, arguments, **kwargs):
        # Keep the child busy until shutdown asks the group to stop it.
        process = start(self, [sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(report_html.ChildRenders, "_start", stalled)
    app = create_app(tmp_path, min_free_disk=0, auto_cleanup={"older_than_days": 3650})
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://127.0.0.1:8787") as client:
            identifier = (await client.post("/api/runs", json={"config": config()})).json()["id"]
            for _ in range(1000):
                if started:
                    break
                await asyncio.sleep(0.01)
            assert started
        stopping = time.monotonic()
    waited = time.monotonic() - stopping
    # No await since the server stopped: everything below was finished during shutdown.
    meta = json.loads((tmp_path / identifier / ".web.json").read_text(encoding="utf-8"))
    directory = tmp_path / identifier
    assert 0.5 <= waited < 10
    assert started[0].poll() is not None
    assert f"report.html not written: the UI server stopped. Regenerate: giraffe report {display_path(directory)} --html" in meta["error"]
    assert meta["auto_cleanup"]["deleted"] == []  # The page's task finished, cleanup included.
    assert not (directory / "report.html").exists() and not list(directory.glob("report.html.*.tmp"))


def test_abandoned_page_temporaries_are_removed_by_cleanup_and_at_ui_start(tmp_path):
    from fastapi.testclient import TestClient

    hour_ago = time.time() - 3601
    folders = {}
    for root in ("cleaned", "served"):
        directory = saved_run(tmp_path / root)
        old, recent = directory / "report.html.abandoned.tmp", directory / "report.html.writing.tmp"
        old.write_text("partial page")
        recent.write_text("partial page")
        os.utime(old, (hour_ago, hour_ago))
        folders[root] = (directory, old, recent)
    apply_cleanup(tmp_path / "cleaned", [], older_than_days=3650)
    directory, old, recent = folders["cleaned"]
    assert directory.is_dir() and not old.exists() and recent.exists()
    directory, old, recent = folders["served"]
    with TestClient(create_app(tmp_path / "served"), base_url="http://127.0.0.1:8787") as client:
        assert not old.exists() and recent.exists()
        # A temporary file is never a report.
        page = client.get(f"/api/runs/{directory.name}/report.html")
        assert page.status_code == 200 and b"partial page" not in page.content
        assert b'name="giraffe-export"' in page.content


def test_report_json_is_hashed_in_chunks_never_read_whole_for_the_hash(tmp_path, monkeypatch):
    directory = saved_run(tmp_path)
    prerendered = tmp_path / "prerendered.html"
    rendered = report_html.render_file(directory / "report.json", prerendered)

    def render(source, temporary):
        shutil.copyfile(prerendered, temporary)
        return rendered

    read_bytes, read_text = Path.read_bytes, Path.read_text

    def guarded(reader):
        def read(self, *args, **kwargs):
            assert self.name != "report.json", "report.json read whole to hash it"
            return reader(self, *args, **kwargs)
        return read

    monkeypatch.setattr(Path, "read_bytes", guarded(read_bytes))
    monkeypatch.setattr(Path, "read_text", guarded(read_text))
    assert write_report_html(directory, render=render).status == WRITTEN
    assert is_current(directory)


def test_a_failed_page_download_is_a_500_with_its_reason_and_a_logged_warning(tmp_path, monkeypatch, caplog):
    from fastapi.testclient import TestClient

    directory = saved_run(tmp_path)

    def failing(source, temporary, *group):
        raise report_html.RenderFailed("MemoryError", "")

    monkeypatch.setattr(report_html, "_render_in_child", failing)
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        with caplog.at_level(logging.WARNING, logger="giraffe.web"):
            response = client.get(f"/api/runs/{directory.name}/report.html")
        assert response.status_code == 500
        assert response.json() == {"detail": "The HTML report could not be generated: MemoryError."}
        logged = [record for record in caplog.records if record.name == "giraffe.web" and record.levelno == logging.WARNING]
        assert logged and isinstance(logged[-1].exc_info[1], report_html.RenderFailed)
        (directory / "report.json").unlink()
        assert client.get(f"/api/runs/{directory.name}/report.html").status_code == 404


def _hold_folder_lock(directory: Path) -> subprocess.Popen:
    holder = subprocess.Popen([sys.executable, "-c", "import sys\nfrom giraffe.storage import run_folder_lock\n"
                               "with run_folder_lock(sys.argv[1]):\n print('locked', flush=True)\n sys.stdin.read()",
                               str(directory)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "locked"
    return holder


def _waits_for_the_other_process(directory: Path, write, *, while_waiting=lambda: None) -> None:
    holder = _hold_folder_lock(directory)
    done = threading.Event()
    worker = threading.Thread(target=lambda: (write(), done.set()))
    try:
        worker.start()
        assert not done.wait(1), "the writer did not wait for the folder lock another process holds"
        while_waiting()
    finally:
        holder.stdin.close()
        holder.wait(10)
    assert done.wait(30)
    worker.join()


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
@pytest.mark.parametrize("writer", ["final report.json", "comparison", "page"])
def test_every_report_writer_waits_for_the_folder_lock_of_another_process(tmp_path, writer):
    directory = saved_run(tmp_path)
    saved = RunReport.model_validate_json((directory / "report.json").read_text(encoding="utf-8"))
    write = {"final report.json": lambda: write_report(saved, directory),
             "comparison": lambda: write_comparison_report(saved, directory, max_run_storage=0),
             "page": lambda: write_report_html(directory)}[writer]
    _waits_for_the_other_process(directory, write)
    if writer == "page":
        assert is_current(directory)


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
def test_recovery_waits_for_the_folder_lock_of_another_process(tmp_path, monkeypatch, capsys):
    from giraffe.cli import main

    directory = interrupted_cli_run.__wrapped__(tmp_path, monkeypatch)

    def not_saved_yet():
        assert not (directory / "report.json").exists()

    _waits_for_the_other_process(directory, lambda: main(["report", str(directory)]), while_waiting=not_saved_yet)
    assert RunReport.model_validate_json((directory / "report.json").read_text(encoding="utf-8")).overall == "inconclusive"


def test_the_folder_lock_never_creates_a_deleted_folder(tmp_path):
    from giraffe.storage import run_folder_lock

    with pytest.raises(FileNotFoundError):
        with run_folder_lock(tmp_path / "deleted"):
            pass
    assert not (tmp_path / "deleted").exists()


def test_the_lock_file_is_not_storage_and_goes_with_its_run(tmp_path):
    from giraffe.storage import RUN_LOCK_FILE, cleanup_plan, run_size

    directory = saved_run(tmp_path)
    lock = directory / RUN_LOCK_FILE
    assert lock.is_file()
    lock.write_text("x")  # Holds nothing; even with content it is not run data.
    assert run_size(directory) == sum(path.stat().st_size for path in directory.iterdir() if path != lock)
    plan = cleanup_plan(tmp_path, older_than_days=0)
    assert [row["id"] for row in plan["candidates"]] == [directory.name]
    assert apply_cleanup(tmp_path, [directory.name], older_than_days=0)["deleted"] == [directory.name]
    assert not directory.exists()


def test_a_page_rendered_for_a_replaced_report_never_removes_the_newer_page(tmp_path):
    """The storage limit is checked only for the report.json the page was rendered from."""
    directory = saved_run(tmp_path)

    def newer_page_during_render(path, temporary):
        result = report_html.render_file(path, temporary)
        compared = RunReport.model_validate_json(path.read_text(encoding="utf-8"))
        compared.warnings.append("NEWER-REPORT")
        write_comparison_report(compared, directory, max_run_storage=0)
        newer = tmp_path / "newer.html"  # Another process's writer saves the newer report's page.
        report_html.render_file(path, newer)
        newer.replace(directory / "report.html")
        return result

    result = write_report_html(directory, max_run_storage=1, render=newer_page_during_render)
    assert result.status == DISCARDED and result.warning is None
    assert is_current(directory)
    assert "NEWER-REPORT" in json.dumps(page_payload((directory / "report.html").read_text(encoding="utf-8"))["detail"])


def test_giraffe_report_uses_the_storage_limit_the_run_was_saved_with(tmp_path, capsys):
    from giraffe.cli import main

    directory = tmp_path / "limited"
    write_report(tiny_report(), directory, max_run_storage=200_000)
    assert json.loads((directory / "report.json").read_text(encoding="utf-8"))["manifest"]["storage"]["limit_bytes"] == 200_000
    assert main(["report", str(directory), "--html"]) == 0
    assert "would exceed the per-run storage limit (195.3 KiB)" in " ".join(capsys.readouterr().err.split())
    assert not (directory / "report.html").exists()
    # A report without a recorded limit uses the default limit.
    raw = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    del raw["manifest"]["storage"]
    (directory / "report.json").write_text(json.dumps(raw))
    assert main(["report", str(directory), "--html"]) == 0
    assert is_current(directory)


async def test_a_server_started_again_renders_pages_again(tmp_path):
    """Stopping renders at shutdown applies to that server lifetime only."""
    directory = saved_run(tmp_path)
    app = create_app(tmp_path)
    async with app.router.lifespan_context(app):
        pass
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://127.0.0.1:8787") as client:
            page = await client.get(f"/api/runs/{directory.name}/report.html")
    assert page.status_code == 200 and b'name="giraffe-export"' in page.content


_SLOW_CHILD_UI = """\
import sys
from giraffe import report_html
from giraffe.cli import main
# Every page render runs (and keeps watching its stdin) for ten minutes.
report_html._CHILD_PROGRAM = report_html._CHILD_PROGRAM.replace(
    "from pathlib import Path\\n", "import time; time.sleep(600)\\nfrom pathlib import Path\\n", 1)
raise SystemExit(main(["ui", "--no-browser", "--runs-dir", sys.argv[1], "--port", sys.argv[2]]))
"""


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
@pytest.mark.skipif(os.name == "nt" or shutil.which("pgrep") is None, reason="requires POSIX signals and pgrep")
def test_ui_shutdown_is_bounded_with_a_download_render_in_flight(tmp_path):
    """P3-2: Ctrl-C stops `giraffe ui` within the HTTP shutdown bound while a download is rendering;
    the render's child process does not outlive the server."""
    import socket
    from giraffe.web import HTTP_SHUTDOWN_SECONDS

    assert HTTP_SHUTDOWN_SECONDS == 10
    directory = saved_run(tmp_path)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-c", _SLOW_CHILD_UI, str(tmp_path), str(port)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        token = re.search(r"token=(\S+)", server.stdout.readline()).group(1)
        result = {}

        def download():
            try:
                result["response"] = httpx.get(f"http://127.0.0.1:{port}/api/runs/{directory.name}/report.html",
                                               headers={"X-Giraffe-Token": token}, timeout=120)
            except httpx.HTTPError as error:
                result["error"] = error

        client = threading.Thread(target=download, daemon=True)
        client.start()
        deadline = time.monotonic() + 30
        while not (children := _children_of(server.pid)) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert children, "the download did not start a child render"
        stopping = time.monotonic()
        server.send_signal(signal.SIGINT)
        server.wait(timeout=HTTP_SHUTDOWN_SECONDS + 15)
        assert time.monotonic() - stopping < HTTP_SHUTDOWN_SECONDS + 10
        assert all(_exited(pid, 5) for pid in children)  # stopped, or gone with its parent via its stdin watch
        client.join(10)
        assert "response" not in result or result["response"].status_code != 200
        assert not (directory / "report.html").exists() and not list(directory.glob("report.html.*.tmp"))
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()


@pytest.mark.parametrize("where", ["read-only folder", "missing folder", "read-only run folder"])
def test_an_explicit_export_that_cannot_be_written_fails_with_exit_4_naming_the_file(tmp_path, capsys, where):
    from giraffe.cli import main

    directory = saved_run(tmp_path)
    if where == "read-only run folder":  # the default destination: the run's own page
        source, destination, locked = directory, directory / "report.html", directory
    else:
        locked = tmp_path / "read-only" if where == "read-only folder" else None
        folder = locked or tmp_path / "missing"
        source, destination = directory / "report.json", folder / "page.html"
    if locked is not None:
        if os.name == "nt":
            pytest.skip("directory write permissions require a Windows ACL")
        locked.mkdir(exist_ok=True)
        locked.chmod(0o555)
    try:
        extra = [] if where == "read-only run folder" else ["--output", str(destination)]
        assert main(["report", str(source), "--html", *extra]) == 4
    finally:
        if locked is not None:
            locked.chmod(0o755)
    out, err = capsys.readouterr()
    reason = "No such file or directory" if where == "missing folder" else "Permission denied"
    assert err.strip().splitlines() == [f"giraffe: HTML report not written to {destination}: {reason}"]
    assert "Traceback" not in out + err and "HTML:" not in out
    assert not destination.exists()


@pytest.mark.parametrize("overall,code", [("pass", 0), ("fail", 1)])
def test_a_run_whose_page_cannot_be_saved_keeps_its_exit_status_and_records_the_warning(
        tmp_path, monkeypatch, capsys, local_tokenizer, overall, code):
    from giraffe.cli import main
    from tests.test_storage_cli_regressions import report, run_arguments

    async def run(config, **kwargs):
        return report(overall)

    replace = report_html.replace_run_file

    def read_only(self, target):
        if Path(target).name == "report.html":
            raise PermissionError(13, "Permission denied")
        return replace(self, target)

    monkeypatch.setattr("giraffe.cli._run", run)
    monkeypatch.setattr(report_html, "replace_run_file", read_only)
    directory = tmp_path / "one"
    assert main(run_arguments(directory)) == code
    output = json.loads(capsys.readouterr().out)
    warning = "HTML report could not be saved: permission denied; report.json is complete"
    assert output["outcome"] == overall and output["report_paths"]["html"] is None
    assert output["warnings"].count(warning) == 1
    assert warning in json.loads((directory / ".web.json").read_text(encoding="utf-8"))["error"]
    assert not (directory / "report.html").exists() and json.loads((directory / "report.json").read_text(encoding="utf-8"))["overall"] == overall


NOT_GIRAFFE = b"<html><body>my notes, not Giraffe's</body></html>\n"


def _not_written(path: Path) -> str:
    return f"report.html not written: {path} exists and is not a Giraffe HTML report"


def test_the_writer_never_replaces_or_removes_a_file_that_is_not_giraffe_html(tmp_path):
    """Every caller gets the check: before rendering, and again just before the replacement (here the file
    appears while the page renders); a page over the storage limit removes only Giraffe HTML."""
    directory = saved_run(tmp_path)
    page = directory / "report.html"
    page.write_bytes(NOT_GIRAFFE)
    renders = []

    def counted(source, temporary):
        renders.append(source)
        return report_html.render_file(source, temporary)

    for limit in (0, 1):
        result = write_report_html(directory, max_run_storage=limit, render=counted)
        assert (result.status, result.path, result.warning) == (report_html.REFUSED, None, _not_written(page))
        assert page.read_bytes() == NOT_GIRAFFE and not renders  # refused before anything was rendered
    page.unlink()

    def appears(source, temporary):
        value = report_html.render_file(source, temporary)
        page.write_bytes(NOT_GIRAFFE)
        return value

    for limit in (0, 1):
        page.unlink(missing_ok=True)
        result = write_report_html(directory, max_run_storage=limit, render=appears)
        assert result.status == report_html.REFUSED and result.warning == _not_written(page)
        assert page.read_bytes() == NOT_GIRAFFE and not list(directory.glob("*.tmp"))
    # Giraffe HTML of another run is replaced by the folder's own page; over the limit it is removed.
    other = saved_run(tmp_path / "elsewhere", "another-run")
    write_report_html(other)
    page.write_bytes((other / "report.html").read_bytes())
    assert write_report_html(directory, max_run_storage=1).status == SKIPPED and not page.exists()


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
async def test_ui_recovery_keeps_a_file_at_report_html_that_is_not_a_giraffe_page(tmp_path):
    from giraffe.evidence import EvidenceWriter
    from tests.test_evidence import record
    from tests.test_web import browser

    directory = tmp_path / "crashed"
    directory.mkdir()
    writer = EvidenceWriter(directory, {"config": {"retention": "all"}}, run_id="crashed")
    writer.record_finished(record().model_copy(update={"sent": True}))
    writer.close()
    with subprocess.Popen([sys.executable, "-c", "pass"]) as owner:
        owner.wait(timeout=5)
    import socket
    (directory / ".web.json").write_text(json.dumps({
        "id": "crashed", "state": "running", "owner_pid": owner.pid, "owner_host": socket.gethostname(),
        "started_at": "2026-01-01T00:00:00+00:00", "heartbeat_at": "2000-01-01T00:00:00Z"}))
    (directory / "report.html").write_bytes(NOT_GIRAFFE)
    warning = _not_written(directory / "report.html")
    async with browser(tmp_path) as client:
        for _ in range(500):
            detail = (await client.get("/api/runs/crashed")).json()
            if warning in (detail.get("error") or ""):
                break
            await asyncio.sleep(0.02)
        assert warning in detail["error"] and detail["report"] is not None
    assert (directory / "report.json").is_file() and (directory / "report.html").read_bytes() == NOT_GIRAFFE
    assert json.loads((directory / ".web.json").read_text(encoding="utf-8"))["error"].count(warning) == 1


async def test_a_comparison_keeps_a_file_at_report_html_that_is_not_a_giraffe_page(tmp_path):
    from tests.test_web import browser, saved_comparison_fixture

    saved_comparison_fixture(tmp_path, "before")
    saved_comparison_fixture(tmp_path, "after")
    page = tmp_path / "after" / "report.html"
    page.write_bytes(NOT_GIRAFFE)
    async with browser(tmp_path) as client:
        baseline = (await client.post("/api/baselines", json={"run_id": "before", "name": "Before"})).json()
        compared = await client.post("/api/runs/after/compare", json={"baseline_id": baseline["id"]})
        assert compared.status_code == 200 and compared.json()["warning"] == _not_written(page)
        assert _not_written(page) in (await client.get("/api/runs/after")).json()["error"]
    assert json.loads((tmp_path / "after" / "report.json").read_text(encoding="utf-8"))["baseline"]["saved_baseline_id"] == baseline["id"]
    assert page.read_bytes() == NOT_GIRAFFE


@pytest.mark.parametrize("overall,code", [("pass", 0), ("fail", 1)])
def test_a_cli_run_keeps_a_file_at_report_html_that_is_not_a_giraffe_page(
        tmp_path, monkeypatch, capsys, local_tokenizer, overall, code):
    from giraffe.cli import main
    from tests.test_storage_cli_regressions import report, run_arguments

    directory = tmp_path / "one"

    async def run(config, **kwargs):
        (directory / "report.html").write_bytes(NOT_GIRAFFE)  # written into the run folder while the run ran
        return report(overall)

    monkeypatch.setattr("giraffe.cli._run", run)
    assert main(run_arguments(directory)) == code
    output = json.loads(capsys.readouterr().out)
    warning = _not_written(directory / "report.html")
    assert output["outcome"] == overall and output["report_paths"]["html"] is None
    assert output["warnings"].count(warning) == 1
    assert warning in json.loads((directory / ".web.json").read_text(encoding="utf-8"))["error"]
    assert (directory / "report.html").read_bytes() == NOT_GIRAFFE and (directory / "report.json").is_file()


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
async def test_queued_page_downloads_hold_no_server_worker_and_reuse_the_page_being_rendered(tmp_path, monkeypatch):
    """F4: render admission is awaited on the event loop, so downloads queued behind a render take no worker
    thread and other requests stay responsive; after admission each finds the page that render saved."""
    from tests.test_web import browser, saved_comparison_fixture

    saved_comparison_fixture(tmp_path, "before")
    saved_comparison_fixture(tmp_path, "after")
    entered, release = threading.Event(), threading.Event()
    renders = []

    def paused(source, temporary, *group):
        renders.append(source.parent.name)
        entered.set()
        assert release.wait(10)
        return report_html.render_file(source, temporary)

    monkeypatch.setattr(report_html, "_render_in_child", paused)
    async with browser(tmp_path) as client:
        baseline = (await client.post("/api/baselines", json={"run_id": "before", "name": "Before"})).json()
        comparing = asyncio.create_task(client.post("/api/runs/after/compare", json={"baseline_id": baseline["id"]}))
        assert await asyncio.to_thread(entered.wait, 10)  # the comparison's page is rendering
        downloads = [asyncio.create_task(client.get("/api/runs/after/report.html")) for _ in range(45)]
        try:
            await asyncio.sleep(0.5)  # every download has reached the render queue
            assert not any(task.done() for task in downloads)
            started = time.perf_counter()
            detail = await asyncio.wait_for(client.get("/api/runs/before"), 2)
            elapsed = time.perf_counter() - started
            assert detail.status_code == 200 and elapsed < 0.2, elapsed
            abandoned = downloads.pop()  # a client that disconnects while queued gives its place back
            abandoned.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await abandoned
        finally:
            release.set()
        assert (await comparing).status_code == 200
        responses = await asyncio.wait_for(asyncio.gather(*downloads), 60)
    page = (tmp_path / "after" / "report.html").read_bytes()
    assert all(response.status_code == 200 and response.content == page for response in responses)
    assert len(responses) == 44 and renders == ["after"]  # one render: every queued download copied its page


@pytest.mark.parametrize("chosen", [False, True])
def test_ctrl_c_during_an_explicit_export_exits_130_and_leaves_no_file(tmp_path, monkeypatch, capsys, chosen):
    """An export the user asked for and then interrupted is cancelled (130), unlike the page after a run."""
    from giraffe.cli import main

    directory = saved_run(tmp_path)

    def interrupted(source, temporary):
        signal.raise_signal(signal.SIGINT)
        raise AssertionError("SIGINT did not stop the render")

    monkeypatch.setattr(report_html, "render_file", interrupted)
    destination = tmp_path / "chosen.html" if chosen else directory / "report.html"
    extra = ["--output", str(destination)] if chosen else []
    assert main(["report", str(directory), "--html", *extra]) == 130
    out, err = capsys.readouterr()
    assert err.strip().splitlines() == [f"giraffe: HTML report not written to {destination} (interrupted)."]
    assert "HTML:" not in out and not destination.exists()
    assert not list(directory.glob("*.tmp")) and not list(tmp_path.glob("*.tmp"))


# I3: a destination path is judged by what it is (lstat), never by what it points to.
_DESTINATIONS = ("giraffe page", "unrelated file", "link to giraffe page", "link to json",
                 "dangling link", "directory")
_REPLACEABLE = {"giraffe page"}


def _place_destination(kind: str, page: Path, outside: Path) -> dict:
    """Put a `kind` file at `page` (a run folder's report.html); returns what must survive when it is refused."""
    outside.mkdir(exist_ok=True)
    other = saved_run(outside, "other-run")
    write_report_html(other)
    giraffe_page = (other / "report.html").read_bytes()
    if kind == "giraffe page":
        page.write_bytes(giraffe_page)
    elif kind == "unrelated file":
        page.write_bytes(NOT_GIRAFFE)
    elif kind == "directory":
        page.mkdir()
        (page / "keep.txt").write_text("mine")
    else:
        target = {"link to giraffe page": outside / "target.html", "link to json": outside / "target.json",
                  "dangling link": outside / "missing.html"}[kind]
        if kind == "link to giraffe page":
            target.write_bytes(giraffe_page)
        elif kind == "link to json":
            target.write_bytes((other / "report.json").read_bytes())
        os.symlink(target, page)
        return {"link": os.readlink(page), "target": target,
                "target_bytes": target.read_bytes() if target.exists() else None}
    return {"bytes": None if kind == "directory" else page.read_bytes()}


def _assert_kept(kind: str, page: Path, kept: dict) -> None:
    if kind == "directory":
        assert page.is_dir() and not page.is_symlink() and (page / "keep.txt").read_text(encoding="utf-8") == "mine"
    elif "link" in kept:
        assert page.is_symlink() and os.readlink(page) == kept["link"], kind  # the link itself is preserved
        target = kept["target"]
        assert (target.read_bytes() if target.exists() else None) == kept["target_bytes"], kind
    else:
        assert not page.is_symlink() and page.read_bytes() == kept["bytes"], kind
    assert not list(page.parent.glob("report.html.*.tmp"))


@pytest.mark.parametrize("kind", _DESTINATIONS)
@pytest.mark.parametrize("path", ["cli report --html", "run final write", "stale removal"])
def test_every_destination_check_judges_the_path_not_what_it_points_to(tmp_path, capsys, kind, path):
    from giraffe.cli import _write_report_html, main

    directory = saved_run(tmp_path, "mine")
    page = directory / "report.html"
    kept = _place_destination(kind, page, tmp_path / "outside")
    if path == "cli report --html":
        code = main(["report", str(directory), "--html"])
        assert code == (0 if kind in _REPLACEABLE else 4), (kind, capsys.readouterr())
    elif path == "run final write":
        result = _write_report_html(directory, max_run_storage=0)
        assert result.status == (WRITTEN if kind in _REPLACEABLE else report_html.REFUSED), (kind, result)
    else:  # a newer report.json removes the page that described the old one, and only Giraffe HTML
        saved = RunReport.model_validate_json((directory / "report.json").read_text(encoding="utf-8"))
        write_comparison_report(saved, directory, max_run_storage=0)
        report_html._remove_stale(directory, page)
        if kind in _REPLACEABLE:
            assert not os.path.lexists(page)
        else:
            _assert_kept(kind, page, kept)
        return
    if kind in _REPLACEABLE:
        assert not page.is_symlink() and is_current(directory)
    else:
        _assert_kept(kind, page, kept)


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
async def test_ui_recovery_judges_report_html_by_what_it_is(tmp_path):
    """UI recovery column of the destination matrix: one crashed run per destination kind, recovered at start."""
    from tests.test_web import browser

    pages = {}
    for index, kind in enumerate(_DESTINATIONS):
        directory = _crashed_ui_run(tmp_path, f"crashed{index}")
        pages[kind] = (directory, _place_destination(kind, directory / "report.html", tmp_path / f".out{index}"))
    async with browser(tmp_path) as client:
        for kind, (directory, _) in pages.items():
            for _ in range(500):
                detail = (await client.get(f"/api/runs/{directory.name}")).json()
                if (is_current(directory) if kind in _REPLACEABLE else "report.html not written" in (detail.get("error") or "")):
                    break
                await asyncio.sleep(0.02)
            else:
                pytest.fail(f"recovery did not finish for {kind}: {detail.get('error')}")
    for kind, (directory, kept) in pages.items():
        assert (directory / "report.json").is_file()
        if kind in _REPLACEABLE:
            assert is_current(directory)
        else:
            _assert_kept(kind, directory / "report.html", kept)


def _crashed_ui_run(root: Path, name: str) -> Path:
    import socket

    from giraffe.evidence import EvidenceWriter
    from tests.test_evidence import record

    directory = root / name
    directory.mkdir()
    writer = EvidenceWriter(directory, {"config": {"retention": "all"}}, run_id=name)
    writer.record_finished(record().model_copy(update={"sent": True}))
    writer.close()
    with subprocess.Popen([sys.executable, "-c", "pass"]) as owner:
        owner.wait(timeout=5)
    (directory / ".web.json").write_text(json.dumps({
        "id": name, "state": "running", "owner_pid": owner.pid, "owner_host": socket.gethostname(),
        "started_at": "2026-01-01T00:00:00+00:00", "heartbeat_at": "2000-01-01T00:00:00Z"}))
    return directory


@pytest.mark.parametrize("kind", ["dangling link", "link to json", "link to giraffe page"])
def test_no_output_is_written_through_a_symbolic_link(tmp_path, capsys, kind):
    """CLI outputs (--html --output, --summary-md, --junit) refuse a link at the destination before any write."""
    from giraffe.cli import main

    directory = saved_run(tmp_path, "mine")
    for flag in (["--html", "--output"], ["--summary-md"], ["--junit"]):
        destination = tmp_path / "dest"
        kept = _place_destination(kind, destination, tmp_path / "outside")
        assert main(["report", str(directory), *flag, str(destination)]) == 4, flag
        assert "is a symbolic link" in capsys.readouterr().err
        assert destination.is_symlink() and os.readlink(destination) == kept["link"]
        assert (kept["target"].read_bytes() if kept["target"].exists() else None) == kept["target_bytes"]
        destination.unlink()


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
async def test_no_ui_request_waits_in_a_worker_thread_for_a_folder_lock(tmp_path):
    """I2: another process holds a run's .report.lock. Downloads of its current page (45 at once) need no
    lock and are served; keep needs none; the comparison (and the cleanup queued behind it) wait for the
    lock on the event loop, so another run's details stay fast; both finish once the lock is released."""
    from tests.test_web import browser, saved_comparison_fixture

    saved_comparison_fixture(tmp_path, "before")
    saved_comparison_fixture(tmp_path, "after")
    directory = tmp_path / "after"
    assert write_report_html(directory).status == WRITTEN
    page = (directory / "report.html").read_bytes()
    async with browser(tmp_path) as client:
        baseline = (await client.post("/api/baselines", json={"run_id": "before", "name": "Before"})).json()
        holder = await asyncio.to_thread(_hold_folder_lock, directory)
        try:
            downloads = [asyncio.create_task(client.get("/api/runs/after/report.html")) for _ in range(45)]
            comparing = asyncio.create_task(client.post("/api/runs/after/compare", json={"baseline_id": baseline["id"]}))
            await asyncio.sleep(0.05)
            started = time.perf_counter()
            detail = await asyncio.wait_for(client.get("/api/runs/before"), 2)
            elapsed = time.perf_counter() - started
            assert detail.status_code == 200 and elapsed < 0.2, elapsed
            kept = await asyncio.wait_for(client.post("/api/runs/after/keep", json={"keep": True}), 2)
            assert kept.status_code == 200
            cleaning = asyncio.create_task(client.post("/api/storage/cleanup",
                                                       json={"ids": ["after"], "older_than_days": 0}))
            responses = await asyncio.wait_for(asyncio.gather(*downloads), 10)  # the lock is still held
            assert all(response.status_code == 200 and response.content == page for response in responses)
            await asyncio.sleep(0.3)
            assert not comparing.done() and not cleaning.done()  # these wait for the lock (and start_lock)
            started = time.perf_counter()
            detail = await asyncio.wait_for(client.get("/api/runs/before"), 2)
            assert detail.status_code == 200 and time.perf_counter() - started < 0.2
        finally:
            holder.stdin.close()
            await asyncio.to_thread(holder.wait, 10)
        compared = await asyncio.wait_for(comparing, 30)
        assert compared.status_code == 200, compared.text
        assert (await asyncio.wait_for(cleaning, 30)).status_code == 200
    assert json.loads((directory / "report.json").read_text(encoding="utf-8"))["baseline"]["saved_baseline_id"] == baseline["id"]
    assert is_current(directory) and (directory / "report.html").read_bytes() != page  # the comparison's page


@pytest.mark.realtime(reason="child-process renders and another process's folder lock run on real time")
async def test_ui_recovery_never_waits_in_a_worker_thread_for_a_folder_lock(tmp_path, monkeypatch):
    """I2, recovery: a crashed run whose lock another process holds is skipped without waiting (the server
    starts and answers), and recovered on a later pass once the lock is released."""
    from giraffe import web
    from tests.test_web import browser, saved_comparison_fixture

    monkeypatch.setattr(web, "_RECOVERY_SECONDS", 0.05)
    saved_comparison_fixture(tmp_path, "other")
    directory = _crashed_ui_run(tmp_path, "crashed")
    holder = _hold_folder_lock(directory)
    try:
        async with asyncio.timeout(5):  # startup recovery does not wait for the lock
            async with browser(tmp_path) as client:
                started = time.perf_counter()
                assert (await client.get("/api/runs/other")).status_code == 200
                assert time.perf_counter() - started < 0.2
                await asyncio.sleep(0.2)
                assert not (directory / "report.json").exists()
                holder.stdin.close()
                await asyncio.to_thread(holder.wait, 10)
                for _ in range(200):
                    if is_current(directory):
                        break
                    await asyncio.sleep(0.02)
                assert (directory / "report.json").is_file() and is_current(directory)
    finally:
        if holder.poll() is None:
            holder.stdin.close()
            holder.wait(10)
