"""External task outcomes travel with a rendered summary, never the saved run."""
import re
import xml.etree.ElementTree as ET

import pytest

from giraffe.cli import main
from tests.summary_fixtures import check, report


def test_task_results_appear_with_endpoint_checks_for_this_render_only(tmp_path, capsys):
    other = check("access", "pass").model_copy(update={"target": "remote"})
    source = tmp_path / "report.json"
    source.write_text(report([check("access", "pass"), other], targets=("local", "remote")).model_dump_json())
    original = source.read_bytes()
    markdown = tmp_path / "combined.md"
    junit = tmp_path / "checks.xml"
    assert main(["report", str(tmp_path), "--summary-md", str(markdown), "--junit", str(junit),
                 "--task-result", "local", "patch", "pass",
                 "--task-result", "remote", "patch", "fail",
                 "--task-result", "local", "build", "error",
                 "--task-result", "local", "integration", "timeout"]) == 0
    terminal = capsys.readouterr().out
    assert terminal.startswith("PASS  ")
    assert markdown.read_text().startswith("## PASS")
    for text in (terminal, markdown.read_text()):
        assert "Checks" in text and "User-supplied task results" in text
        assert re.search(r"local.*patch.*Passed", text)
        assert re.search(r"remote.*patch.*Failed", text)
        assert re.search(r"local.*build.*Inconclusive.*verifier error", text)
        assert re.search(r"local.*integration.*Inconclusive.*verifier timeout", text)
    assert ET.parse(junit).getroot().attrib == {"tests": "2", "failures": "0", "errors": "0"}
    assert source.read_bytes() == original
    assert main(["report", str(source), "--summary-md", str(markdown)]) == 0
    for text in (capsys.readouterr().out, markdown.read_text()):
        assert "User-supplied task results" not in text and "patch" not in text


def test_markdown_task_target_is_literal(tmp_path):
    name = "db|`![label](image.png)`"
    target = check("access", "pass").model_copy(update={"target": name})
    saved = report([target], targets=(name,))
    saved.manifest["config"]["targets"][0]["url"] = "http://local/v1"
    (tmp_path / "report.json").write_text(saved.model_dump_json())
    markdown = tmp_path / "combined.md"
    assert main(["report", str(tmp_path), "--task-result", name, "patch", "pass",
                 "--summary-md", str(markdown)]) == 0
    assert r"| `` db\|`![label](image.png)` `` | `patch` | Passed |" in markdown.read_text()


def test_task_targets_keep_distinct_controls_and_literal_backslashes(tmp_path, capsys):
    names = ("west coast", "west\ncoast", r"west\ncoast")
    checks = [check("access", "pass").model_copy(update={"target": name}) for name in names]
    saved = report(checks, targets=names)
    for target in saved.manifest["config"]["targets"]:
        target["url"] = "http://local/v1"
    (tmp_path / "report.json").write_text(saved.model_dump_json())
    markdown = tmp_path / "combined.md"
    assert main(["report", str(tmp_path), "--summary-md", str(markdown),
                 "--task-result", names[0], "patch", "pass",
                 "--task-result", names[1], "patch", "fail",
                 "--task-result", names[2], "patch", "timeout"]) == 0
    for text in (capsys.readouterr().out, markdown.read_text()):
        tasks = text.split("User-supplied task results")[1]
        for label, result in (("west coast", "Passed"), (r"west\ncoast", "Failed"),
                              (r"west\\ncoast", "Inconclusive")):
            assert re.search(re.escape(label) + r".*patch.*" + result, tasks)


@pytest.mark.parametrize("target, outcome", [("local", "typo"), ("unknown", "pass")])
def test_invalid_task_leaves_interrupted_run_protected_until_valid_retry(tmp_path, capsys, target, outcome):
    from giraffe.storage import cleanup_plan
    from tests.test_web_metadata_reconcile import journal

    run = tmp_path / "interrupted"
    journal(run, {"state": "interrupted"})
    original = {name: (run / name).read_bytes() for name in (".web.json", "evidence.jsonl")}
    assert main(["report", str(run), "--task-result", target, "patch", outcome]) == 4
    assert "--task-result" in capsys.readouterr().err
    assert not (run / "report.json").exists() and not (run / "report.html").exists()
    assert all((run / name).read_bytes() == contents for name, contents in original.items())
    assert [item["id"] for item in cleanup_plan(tmp_path, keep_latest=0)["protected"]] == [run.name]

    assert main(["report", str(run), "--task-result", "local", "patch", "timeout"]) == 0
    assert "Inconclusive (verifier timeout)" in capsys.readouterr().out
    assert (run / "report.json").is_file() and (run / "report.html").is_file()


@pytest.mark.parametrize("target, task, outcome", [
    ("unknown", "patch", "pass"), ("local", "patch", "failed"),
    ("local", "", "error"), ("local", "a" * 65, "error"),
    ("local", "private\ntext", "timeout"), ("local", "existing", "fail"),
])
def test_invalid_task_result_prevents_exports(tmp_path, capsys, target, task, outcome):
    source = tmp_path / "report.json"
    source.write_text(report([check("access", "pass")]).model_dump_json())
    markdown = tmp_path / "combined.md"
    assert main(["report", str(source), "--summary-md", str(markdown), "--html",
                 "--task-result", "local", "existing", "pass",
                 "--task-result", target, task, outcome]) == 4
    error = capsys.readouterr().err
    assert "--task-result" in error and "unrecognized" not in error and "private" not in error
    assert not markdown.exists() and not (tmp_path / "report.html").exists()


def test_markdown_keeps_all_tasks_when_endpoint_details_are_cut(tmp_path, monkeypatch):
    from giraffe import ci_output

    source = tmp_path / "saved.json"
    checks = [check("access", "fail"), check("serving", "pass", "Long detail " * 1000)]
    source.write_text(report(checks, overall="fail").model_dump_json())
    markdown = tmp_path / "combined.md"
    monkeypatch.setattr(ci_output, "STEP_SUMMARY_LIMIT_BYTES", 3000)
    tasks = [arg for i in range(12) for arg in ("--task-result", "local", f"task-{i}", "timeout")]
    assert main(["report", str(source), "--summary-md", str(markdown), *tasks]) == 0
    text = markdown.read_text()
    assert text.startswith("## FAIL") and "Some sections were left out" in text
    assert text.count("Inconclusive (verifier timeout)") == 12
    assert markdown.stat().st_size <= 3000

    monkeypatch.setattr(ci_output, "STEP_SUMMARY_LIMIT_BYTES", 500)
    assert main(["report", str(source), "--summary-md", str(markdown), *tasks]) == 4
    assert markdown.read_text() == text
