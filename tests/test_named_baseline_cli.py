import errno
import json
import os
from pathlib import Path

import httpx
import pytest

from giraffe import baselines
from giraffe.cli_parser import load_report
from giraffe.storage import cleanup_plan

from giraffe.cli import main
from giraffe.web import create_app
from tests.test_web import saved_comparison_fixture


async def test_named_baselines_work_in_both_interfaces(tmp_path, capsys):
    root = tmp_path / "history"
    saved_comparison_fixture(root, "before")
    saved_comparison_fixture(root, "after", latency=200)
    current = root / "after" / "report.json"
    original = current.read_bytes()
    args = ["--runs-dir", str(root)]
    assert main(["baseline", "save", str(root / "before"), "--name", "Before upgrade", *args]) == 0
    capsys.readouterr()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(root)),
                                 base_url="http://127.0.0.1:8787") as client:
        row, = (await client.get("/api/baselines")).json()["baselines"]
        assert (row["name"], row["run_id"]) == ("Before upgrade", "before")
        assert (await client.post("/api/baselines", json={"run_id": "before", "name": "From UI"})).status_code == 201
    for reference in ("From UI", str(root / "before"), str(root / "before" / "report.json")):
        assert main(["compare", str(current), "--baseline", reference, "--output-format", "json", *args]) == 2
        result = json.loads(capsys.readouterr().out)
        assert result["comparison"]["comparison_status"] == "inconclusive"
        assert "fixture" in result["comparison"]["reason"].lower()
    assert current.read_bytes() == original
    assert main(["compare", str(current), "--baseline", "unknown", *args]) == 4
    assert "unknown" in capsys.readouterr().err
    assert main(["compare", str(current), "--baseline", str(current)]) == 4
    assert "different run" in capsys.readouterr().err
    assert main(["baseline", "save", str(current), "--name", "From UI", *args]) == 4
    assert "--replace" in capsys.readouterr().err
    assert main(["baseline", "save", str(current), "--name", "From UI", "--replace", *args]) == 0


def test_compare_finds_saved_name_when_filename_probe_is_too_long(tmp_path, monkeypatch, capsys):
    saved_comparison_fixture(tmp_path, "before")
    saved_comparison_fixture(tmp_path, "after", latency=200)
    name = "日" * 90  # Within the name limit, but over a 255-byte filename component limit.
    args = ["--runs-dir", str(tmp_path)]
    assert main(["baseline", "save", str(tmp_path / "before"), "--name", name, *args]) == 0
    capsys.readouterr()

    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path == Path(name):
            raise OSError(errno.ENAMETOOLONG, "File name too long", str(path))
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    assert main(["compare", str(tmp_path / "after"), "--baseline", name, *args]) == 2
    result = capsys.readouterr()
    assert f"Baseline ({name}):" in result.out
    assert result.err == ""


def test_explicit_name_selects_path_like_baseline_for_a_new_run(tmp_path, monkeypatch, local_tokenizer):
    root = tmp_path / "runs"
    saved_comparison_fixture(root, "before")
    current = saved_comparison_fixture(tmp_path, "after")
    args = ["--runs-dir", str(root)]
    name = "./before"
    assert main(["baseline", "save", str(root / "before"), "--name", name, *args]) == 0

    async def run(config, **kwargs):
        return current

    monkeypatch.setattr("giraffe.cli._run", run)
    output = root / "compared"
    assert main(["run", "--url", "http://localhost", "--model", "tiny", "--skip-preflight",
                 "--baseline-name", name, "--output", str(output), *args]) == 2
    baseline = load_report(output).baseline
    assert baseline["saved_baseline_name"] == name
    assert baseline["run_id"] == "before"


def test_explicit_relative_path_uses_platform_separator_even_when_a_saved_name_matches(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    saved_comparison_fixture(root, "before")
    reference = "." + os.sep + "unavailable.json"
    source = root / "before" / "report.json"
    saved = baselines.save_named_baseline(root, source, reference)
    monkeypatch.chdir(tmp_path)
    assert baselines.resolve_reference(reference, None, root) == (Path("unavailable.json"), None)
    assert baselines.resolve_reference(None, reference, root) == (
        root / ".baselines" / saved["id"] / "report.json", saved)


def test_replacing_legacy_snapshot_publishes_metadata_and_evidence_together(tmp_path, monkeypatch):
    legacy_path = tmp_path / ".baselines" / "old-id"
    before = saved_comparison_fixture(tmp_path, "before")
    after = saved_comparison_fixture(tmp_path, "after")
    legacy_path.mkdir(parents=True)
    path = legacy_path / "report.json"
    path.write_bytes((tmp_path / "before" / "report.json").read_bytes())
    row = {"id": legacy_path.name, "name": "Reference", "run_id": before.run_id}
    (legacy_path / "baseline.json").write_text(json.dumps(row))
    source = tmp_path / "after" / "report.json"
    original = baselines._snapshot_chunks

    def partial(report, summary):
        yield next(original(report, summary))
        assert baselines.saved_baselines(tmp_path) == [row]
        raise OSError("could not finish writing")

    with monkeypatch.context() as fault:
        fault.setattr(baselines, "_snapshot_chunks", partial)
        with pytest.raises(OSError, match="could not finish"):
            baselines.save_named_baseline(tmp_path, source, "Reference", replace=True)
    assert baselines.saved_baselines(tmp_path) == [row] and load_report(path).run_id == before.run_id
    new = baselines.save_named_baseline(tmp_path, source, "Reference", replace=True)
    assert new["id"] == legacy_path.name
    assert baselines.saved_baselines(tmp_path) == [new] and load_report(path).run_id == after.run_id
    assert {item["id"] for item in cleanup_plan(tmp_path, keep_latest=0)["protected"]} == {"after"}


@pytest.mark.parametrize("url", ["https://localhost/?token=credential", 123])
def test_invalid_saved_target_url_cannot_reach_the_baseline_store(tmp_path, capsys, url):
    original = saved_comparison_fixture(tmp_path, "before")
    original.manifest["config"]["targets"][0]["url"] = url
    path = tmp_path / "input.json"
    path.write_text(original.model_dump_json())
    assert main(["baseline", "save", str(path), "--name", "unsafe", "--runs-dir", str(tmp_path)]) == 4
    assert "credential" not in capsys.readouterr().err
    assert baselines.saved_baselines(tmp_path) == []
