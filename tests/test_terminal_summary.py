"""The terminal, Markdown and JUnit views of a run come from one summary model."""
import html
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from giraffe import states
from giraffe.ci_output import write_junit, write_summary_md
from giraffe.cli import _print_result, _say, _warn, main
from giraffe.display_format import display_width, elapsed, number, plain_number, quantity
from giraffe.models import CHECK_NAMES, CheckResult, RunConfig, RunReport
from giraffe.run_wire import api_report
from giraffe.stop_cause import stop_kind_of
from giraffe.summary_model import build_run_summary, headline_detail, run_headline
from giraffe.terminal_summary import (Console, ProgressLines, Terminal, aligned_rows, run_header_lines,
                                      summary_lines, wrap)
from tests.fake_endpoint import FakeEndpoint
from tests.summary_fixtures import (Stream, baseline_regression_report, check, full_report, not_selected, render_summary,
                                    report, with_unavailable_probe)
from tests.test_report_export import page_payload
from tests.test_ux_results import run_render_checks

ESCAPE = "\x1b"
HOSTILE = "bad\x1b]0;PWNED\x07\x1b[2J text\x9b31m"


def progress_console(config, clock=None, **options):
    """A ProgressLines writing to a list after a header line, and that list."""
    lines = []
    console = Console(Terminal(Stream(), {}), lambda text: lines.extend(text.split("\n")), Stream())
    console.write(["Giraffe · header"])
    return ProgressLines(console, config, clock=clock, **options), lines


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


# --- layout primitives ---------------------------------------------------------------------------

@pytest.mark.parametrize("value,unit,expected", [
    (850, "ms", "850 ms"), (999.4, "ms", "999 ms"), (999.5, "ms", "1 s"), (999.6, "ms", "1 s"),
    (2780, "ms", "2.78 s"), (61234, "ms", "61.2 s"), (0, "ms", "0 ms"), (0.0000123, "ms", "0.0000123 ms"),
    (1234.5, "ms/token", "1.23 s/token"), (12345.678, "tok/s", "12,346 tok/s"), (0.0042, "req/s", "0.0042 req/s"),
    (None, "ms", "—")])
def test_quantity_chooses_a_readable_unit(value, unit, expected):
    assert quantity(value, unit) == expected


@pytest.mark.parametrize("value,expected", [(None, "—"), (0, "0"), (0.0000123, "0.0000123"), (12.345, "12.3"),
                                            (99.96, "100"), (999.6, "1,000"), (1234567, "1,234,567")])
def test_plain_number_never_uses_an_exponent(value, expected):
    assert plain_number(value) == expected


@pytest.mark.parametrize("width", [60, 100, 120])
def test_prose_wraps_with_hanging_indent_and_never_splits_paths(width):
    path = "/very/" + "long/" * 30 + "report.json"
    lines = wrap(f"Finding {path} " + "word " * 60, width, "      ", "        ")
    assert all(display_width(line) <= width for line in lines if path not in line)
    assert any(path in line for line in lines)
    assert lines[0].startswith("      F") and all(line.startswith("        ") for line in lines[1:])


def test_width_is_clamped(monkeypatch):
    for columns, expected in (("20", 60), ("500", 120), ("90", 90)):
        monkeypatch.setenv("COLUMNS", columns)
        assert Terminal(Stream()).width == expected


def test_wrapping_and_alignment_count_display_columns(monkeypatch):
    finding = "日本語のテキスト 😀 " * 12
    value = report([check("access", "pass", finding), check("serving", "pass", "plain")])
    text, term = render_summary(value, monkeypatch=monkeypatch, width=60)
    rows = [line for line in text.splitlines() if re.match(r"  ✓ ", line)]
    assert rows and all(display_width(line) <= 60 for line in text.splitlines() if "日本語" in line)
    continuation = [line for line in text.splitlines() if "日本語" in line and not line.startswith("  ✓")]
    assert continuation and all(display_width(line[:len(line) - len(line.lstrip())]) == 24 for line in continuation)
    assert display_width("日本") == 4 and display_width("é") == 1
    assert aligned_rows(term, [("日本", "x"), ("ab", "y")])[1].index("y") == 2 + 4 + 3


@pytest.mark.parametrize("tty,env,colored", [
    (False, {"TERM": "xterm"}, False), (True, {"TERM": "xterm", "NO_COLOR": "1"}, False),
    (True, {"TERM": "dumb"}, False), (True, {"TERM": "xterm"}, True), (True, {"TERM": "xterm", "NO_COLOR": ""}, True),
])
def test_colour_only_for_a_capable_tty(tty, env, colored):
    term = Terminal(Stream(tty), env)
    value = report([check("access", "pass"), check("serving", "fail")], overall="fail")
    summary = build_run_summary(value, json_path=Path("/r/report.json"), directory=Path("/r"))
    output = term.render(summary_lines(summary, term))
    assert (ESCAPE in output) is colored
    assert ("\x1b[1;36mResponse validity" in output) is colored


def test_ascii_fallback_for_streams_that_cannot_encode_glyphs():
    assert Terminal(Stream(encoding="ascii"), {}).render(["✓ ✗ – a · b →"]) == "+ x - a . b ->"
    assert Terminal(Stream(encoding="utf-8"), {}).render(["✓ · →"]) == "✓ · →"


# --- hostile text --------------------------------------------------------------------------------

def assert_inert(text):
    assert ESCAPE not in text and "\x07" not in text and "\x9b" not in text
    assert "\\x1b" in text


@pytest.mark.parametrize("tty", [False, True])
def test_terminal_controls_in_server_text_never_reach_the_stream(tty, tmp_path, monkeypatch):
    value = report([check("access", "fail", f"Finding {HOSTILE}")], overall="fail",
                   abort_reason=f"stopped {HOSTILE}", observations={"summary": f"note {HOSTILE}"})
    text, term = render_summary(value, tty=tty, monkeypatch=monkeypatch, directory=tmp_path / f"run{HOSTILE}",
                                html=tmp_path / f"run{HOSTILE}" / "report.html")
    assert "PWNED" in text
    plain = Terminal(Stream(), {"TERM": "xterm"}).render(["x" + HOSTILE])
    assert_inert(plain)
    assert not re.search(r"\x1b\](?!8;;)", text) and "\x1b[2J" not in text
    # Only styling and hyperlinks that Terminal itself wrote survive on a TTY.
    stripped = re.sub(r"\x1b\[[0-9;]*m|\x1b\]8;;[^\x1b]*\x1b\\", "", text)
    assert ESCAPE not in stripped and "\x07" not in stripped


def test_progress_titles_and_warnings_are_neutralised(monkeypatch, capsys):
    config = RunConfig(targets=[{"name": "local", "url": "http://x/v1", "model": "tiny"}])
    progress, lines = progress_console(config, verbose=True)
    progress({"event": "request_started", "target": "local", "scenario": f"scenario{HOSTILE}", "elapsed_seconds": 1})
    assert lines and all(ESCAPE not in line and "\x07" not in line for line in lines) and "\\x1b" in lines[-1]
    _warn(f"Server says {HOSTILE}")
    _say(f"Using model {HOSTILE} (only model served)")
    assert_inert(capsys.readouterr().err)


def test_markdown_does_not_pass_raw_html(tmp_path):
    value = report([check("access", "fail", "<img src=x onerror=alert(1)> <details> & more")], overall="fail",
                   abort_reason="<script>x</script>")
    path = tmp_path / "summary.md"
    write_summary_md(value, path, tmp_path / "report.json")
    text = path.read_text()
    assert "<img" not in text and "<details" not in text and "<script" not in text
    assert "&lt;img src=x onerror=alert(1)&gt; &lt;details&gt; &amp; more" in text


# --- structure and content ----------------------------------------------------------------------

def test_sections_are_ordered_and_separated_by_one_blank_line(monkeypatch):
    value = with_unavailable_probe(report([check("access", "pass"), check("serving", "pass"),
                                           not_selected("json")], selected=["access", "serving"]))
    value.observations["targets"]["local"]["serving_telemetry"] = {"snapshots": [{"status": "endpoint_absent"}]}
    text, _ = render_summary(value, monkeypatch=monkeypatch)
    headings = [line for line in text.splitlines() if line and not line.startswith((" ", "PASS"))]
    assert headings == ["Checks", "Optional measurements unavailable", "Performance · No requests", "Serving telemetry",
                        "Not selected", "Report"]
    assert "\n\n\n" not in text and not text.endswith("\n")
    # Under the headline, the run page's line (here the next step after a clean pass), then where it ran.
    assert text.splitlines()[:3] == ["PASS  Selected acceptance checks passed",
                                     "      The recorded checks met their configured limits. Save a baseline to compare your next change.",
                                     "      tiny · http://local/v1 · 5.5s"]


def test_attention_checks_come_first_with_ui_names(monkeypatch):
    value = report([check("access", "pass"), check("serving", "skipped"), check("first_output", "inconclusive"),
                    check("correctness", "fail"), check("json", "blocked")], overall="fail",
                   selected=["access", "serving", "first_output", "correctness", "json"])
    text, _ = render_summary(value, monkeypatch=monkeypatch)
    names = [re.match(r"  \S (.+?)   ", line)[1].strip() for line in text.splitlines() if re.match(r"  [✓✗!–] ", line)]
    assert names == ["Answer correctness", "JSON correctness", "First answer", "Response validity", "Endpoint response"]
    assert "Checks · 4 need attention" in text


def test_single_target_has_no_prefixes_and_multiple_targets_get_blocks(monkeypatch):
    single, _ = render_summary(report([check("access", "pass")]), monkeypatch=monkeypatch)
    assert "local /" not in single and "Checks · local" not in single
    two = report([check("access", "pass"), CheckResult(id="access", target="other", title="Access", status="fail", summary="No.")],
                 overall="fail", targets=("local", "other"))
    text, _ = render_summary(two, monkeypatch=monkeypatch)
    assert "Checks · local\n" in text and "Checks · other · 1 need attention\n" in text
    assert text.splitlines()[2].strip() == "2 targets · 5.5s"


@pytest.mark.parametrize("configured", [True, False])
def test_not_selected_has_one_definition_everywhere(configured, tmp_path, monkeypatch):
    """The recorded reason code decides, whatever the wording and whether or not the config lists checks."""
    skipped = [not_selected("json", "Left out of this run."), not_selected("gpu")]
    value = report([check("access", "pass"), *skipped], selected=["access"] if configured else None)
    if not configured:
        del value.manifest["config"]["checks"]
    summary = build_run_summary(value)
    assert {check_id for check_id, _ in summary.unselected} == {"json", "gpu"}
    assert [line.id for line in summary.checks] == ["access"] and summary.selected_ids == ["access"]
    assert summary.headline == "Selected acceptance checks passed"
    junit, markdown = tmp_path / "junit.xml", tmp_path / "summary.md"
    write_junit(value, junit)
    write_summary_md(value, markdown, None)
    assert [case.get("name") for case in ET.parse(junit).findall(".//testcase")] == ["access"]
    assert "GPU metrics" not in markdown.read_text().split("### Not selected")[0]
    text, _ = render_summary(value, monkeypatch=monkeypatch)
    assert "GPU metrics (gpu)" in text and "need attention" not in text
    assert "--checks access,<check id>" in text


def test_an_explicitly_selected_skip_stays_a_result_whatever_its_wording(tmp_path):
    value = report([check("access", "pass"), check("gpu", "skipped", "Not selected.")], selected=["access", "gpu"])
    summary = build_run_summary(value)
    assert summary.unselected == [] and [line.id for line in summary.checks] == ["gpu", "access"]
    junit = tmp_path / "junit.xml"
    write_junit(value, junit)
    assert ET.parse(junit).find(".//testcase[@name='gpu']/skipped") is not None


def test_unselected_checks_match_the_run_detail_page():
    from giraffe.summary_model import unselected_check

    skipped = {
        "coded": (not_selected("load"), True),
        "coded, other wording": (not_selected("load", "Left out of this run."), True),
        "uncoded": (check("load", "skipped", "Not selected.", metrics={"points": [{"id": "one"}]}), False),
        "not skipped": (check("load", "inconclusive", "Not selected."), False),
    }
    cases = []
    for name, (row, expected) in skipped.items():
        for selected in (None, ["access"], ["access", "load"]):
            value = report([check("access", "pass"), row], selected=selected)
            if selected is None:
                del value.manifest["config"]["checks"]
            assert unselected_check(row) is expected, name
            assert [check_id for check_id, _ in build_run_summary(value).unselected] == (["load"] if expected else [])
            cases.append({"name": name, "report": api_report(value), "expected": expected})
    run_render_checks(f"""
const cases={json.dumps(cases)};
for(const {{name,report,expected}} of cases){{
  assert.deepEqual(report.checks.map(unselectedCheck),[false,expected],name);
  const html=detail(report);
  assert.equal(/<summary>Not selected: Load test/.test(html),expected,name);
  assert.equal(html.includes('data-check="local:load"'),!expected,name);
  // Saved analyses offer a selected check that holds saved points, and never an unselected one.
  report.checks[1]={{...report.checks[1],required:true,metrics:{{points:[{{id:'one'}}]}}}};
  const listed=report.manifest.config.checks?.includes('load')??true;
  assert.equal(savedAnalysisChoices().load.length,!expected&&listed?1:0,name);
  // The recheck API refuses a check missing from the saved selection.
  report.checks[1]={{...report.checks[1],id:'first_output',status:'pass',reasons:[]}};
  for(const selected of [['access'],['access','first_output']]){{
    report.manifest.config.checks=selected;
    assert.equal('first_output' in savedAnalysisChoices().recheck,selected.includes('first_output'),name);
  }}
}}
""")


@pytest.mark.realtime(reason="renders the live and exported pages in a Node subprocess")
def test_reports_saved_before_check_reasons_keep_their_unselected_checks(tmp_path, capsys):
    from giraffe.web import create_app

    rows = [check("access", "pass"), check("json", "skipped", "Left out of this run.", required=False),
            check("scale_down", "skipped", "Not selected for this target.", required=False),
            check("tools", "skipped", "Not selected."), check("gpu", "inconclusive", "No metrics.", required=False)]
    value = report(rows, selected=["access", "scale_down"], overall="inconclusive").model_dump(mode="json")
    for row in value["checks"]:
        row.pop("reasons", None)
    folder = tmp_path / "saved"
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps(value))

    summary = build_run_summary(RunReport.model_validate(value))
    assert [check_id for check_id, _ in summary.unselected] == ["json"]
    junit = tmp_path / "junit.xml"
    assert main(["report", str(folder), "--html", "--junit", str(junit)]) == 0
    capsys.readouterr()
    assert {case.get("name") for case in ET.parse(junit).findall(".//testcase")} == {"access", "scale_down", "tools", "gpu"}
    client = TestClient(create_app(tmp_path), base_url="http://localhost")
    live = client.get("/api/runs/saved").json()
    client.close()
    pages = json.dumps({"live": live, "exported": page_payload((folder / "report.html").read_text())["detail"]})
    run_render_checks(f"""
for(const [name,page] of Object.entries({pages})){{
  state.detail=page;renderDetail();
  assert.match(document.querySelector('.check-count').textContent,/^4 checks · 3 need attention · 1 passed/,name);
  assert.equal(document.querySelector('.checks-not-selected summary').textContent,'Not selected: JSON correctness',name);
}}
""", dom=True)


def test_optional_measurements_only_when_unavailable(monkeypatch):
    shown, _ = render_summary(with_unavailable_probe(report([check("access", "pass")])), monkeypatch=monkeypatch)
    assert ("Optional measurements unavailable\n  Streamed token and usage support: The stream did not provide "
            "token boundaries (logprobs.content).\n  Unsupported measurements stay unknown; this does not establish a workload failure.") in shown
    passed = report([check("access", "pass")])
    passed.observations["targets"] = {"local": {"preparations": {states.SETUP_PROBE_PERFORMANCE_EVIDENCE: {
        "scenario": states.SETUP_PROBE_PERFORMANCE_EVIDENCE, "step": "x", "status": "completed", "reason": "ok"}}}}
    passed.conditions = [{"target": "local", "condition_id": states.SETUP_PROBE_PERFORMANCE_EVIDENCE, "status": "passed"}]
    assert "Optional measurements" not in render_summary(passed, monkeypatch=monkeypatch)[0]
    inconclusive = report([check("access", "pass")])
    inconclusive.conditions = [{"target": "local", "condition_id": states.SETUP_PROBE_PERFORMANCE_EVIDENCE,
                                "status": "inconclusive", "reason": "No usage counts."}]
    assert "Streamed token and usage support: No usage counts." in render_summary(inconclusive, monkeypatch=monkeypatch)[0]


def test_unavailable_metrics_are_one_row_per_reason(monkeypatch):
    value = full_report()
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=120)
    rows = [line for line in text.splitlines() if re.match(r"  (Insufficient evidence|Not measured|Not collected) ", line)]
    assert rows and all(line.split("   ")[0].strip() in {"Insufficient evidence", "Not measured", "Not collected"} for line in rows)
    assert not any(" · " in line and ":" in line for line in rows)


def test_not_selected_lists_ids_and_hint_uses_selected_checks(monkeypatch):
    value = report([check("access", "pass"), not_selected("json"), not_selected("gpu")],
                   selected=["access"])
    text, _ = render_summary(value, monkeypatch=monkeypatch)
    assert "  JSON correctness (json), GPU metrics (gpu)\n  To add checks, rerun with --checks access,<check id>." in text
    assert "Not selected" not in render_summary(report([check("access", "pass")]), monkeypatch=monkeypatch)[0]


@pytest.mark.parametrize("status", states.TELEMETRY_SNAPSHOT_STATUSES)
def test_every_telemetry_status_reads_as_a_sentence_and_only_read_telemetry_is_qualified(status, monkeypatch):
    value = report([check("access", "pass")])
    value.observations["targets"] = {"local": {"serving_telemetry": {"snapshots": [{"status": status}]}}}
    text, _ = render_summary(value, monkeypatch=monkeypatch)
    sentences = " ".join(text.split("Serving telemetry\n")[1].split("\n\n")[0].split())
    assert sentences[0].isupper() and sentences.endswith(".")
    assert ("qualified in report.json" in sentences) == (status in states.TELEMETRY_USABLE_STATUSES)


def test_unknown_telemetry_status_falls_back_to_plain_words(monkeypatch):
    value = report([check("access", "pass")])
    value.observations["targets"] = {"local": {"serving_telemetry": {"snapshots": [{"status": "odd_state"}]}}}
    assert "Odd state." in render_summary(value, monkeypatch=monkeypatch)[0]


def test_report_rows_are_always_one_line_and_link_the_html_on_a_tty(monkeypatch, tmp_path):
    long_dir = tmp_path / ("deeply" + "/nested" * 20)
    value = report([check("access", "pass")])
    plain, _ = render_summary(value, monkeypatch=monkeypatch, width=60, directory=long_dir, html=long_dir / "report.html")
    assert f"  JSON   {long_dir / 'report.json'}" in plain.splitlines()
    assert f"  HTML   {long_dir / 'report.html'}" in plain.splitlines() and ESCAPE not in plain
    command, _ = render_summary(value, monkeypatch=monkeypatch, directory=Path("/runs/r"))
    assert "  HTML   giraffe report /runs/r --html" in command.splitlines()
    linked, _ = render_summary(value, tty=True, monkeypatch=monkeypatch, html=Path("/runs/r/report.html"))
    assert "\x1b]8;;file:///runs/r/report.html\x1b\\/runs/r/report.html\x1b]8;;\x1b\\" in linked


def test_report_command_shows_an_existing_html_and_hides_the_command(tmp_path, capsys):
    (tmp_path / "report.json").write_text(report([check("access", "pass")]).model_dump_json())
    assert main(["report", str(tmp_path)]) == 0
    assert f"  HTML   giraffe report {tmp_path} --html" in capsys.readouterr().out
    assert main(["report", str(tmp_path), "--html"]) == 0
    capsys.readouterr()
    assert main(["report", str(tmp_path)]) == 0
    written = capsys.readouterr().out
    assert f"  HTML   {tmp_path / 'report.html'}" in written and "giraffe report" not in written


def test_report_rows_name_the_files_written_for_a_run_directory_ending_in_json(tmp_path, capsys):
    run = tmp_path / "run.json"
    with FakeEndpoint(mode="healthy") as endpoint:
        assert main(["run", "--url", endpoint.url, "--model", "fake-model", "--checks", "access",
                     "--output", str(run), "--summary-md", str(tmp_path / "run.md")]) == 0
    assert (run / "report.json").is_file() and (run / "report.html").is_file()
    out = capsys.readouterr().out.splitlines()
    assert f"  JSON   {run / 'report.json'}" in out and f"  HTML   {run / 'report.html'}" in out
    markdown = (tmp_path / "run.md").read_text().splitlines()
    assert f"- JSON: {run / 'report.json'}" in markdown and f"- HTML: {run / 'report.html'}" in markdown


def test_report_rows_name_the_report_file_opened_whatever_its_suffix(tmp_path, capsys):
    archived = tmp_path / "archived.snapshot"
    archived.write_text(report([check("access", "pass")]).model_dump_json())
    (tmp_path / "report.html").write_text("<html></html>")  # another report's HTML in the same directory
    assert main(["report", str(archived), "--summary-md", str(tmp_path / "archived.md")]) == 0
    out = capsys.readouterr().out.splitlines()
    assert f"  JSON   {archived}" in out and f"  HTML   giraffe report {archived} --html" in out
    markdown = (tmp_path / "archived.md").read_text().splitlines()
    assert f"- JSON: {archived}" in markdown and f"- HTML: giraffe report {archived} --html" in markdown


def _saved(path, status, run_id):
    value = report([check("access", status)], overall=status)
    value.run_id = run_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.model_dump_json())


def _html_row(lines, prefix):
    return next(line for line in lines if line.startswith(prefix)).split(prefix, 1)[1].strip()


def _run_printed(command):
    """Run a printed ``giraffe ...`` command exactly as a shell would, with this interpreter's giraffe."""
    return subprocess.run(f"{shlex.quote(sys.executable)} -m giraffe.cli {command.split(' ', 1)[1]}", shell=True,
                          capture_output=True, text=True)


@pytest.mark.parametrize("name, html_name", [("archived.snapshot", "archived.snapshot.report.html"),
                                              ("archived report.snapshot", "archived report.snapshot.report.html"),
                                              ("report.snapshot", "report.snapshot.report.html")])
def test_archived_report_html_never_replaces_its_directorys_html(tmp_path, capsys, name, html_name):
    """An archive beside a run gets its own HTML; the printed command runs as one argument even with a space;
    reopening the run still lists only the HTML rendered from its own report.json."""
    run = tmp_path / "runs" / "pass"
    _saved(run / "report.json", "pass", "passrun")
    assert main(["report", str(run), "--html"]) == 0
    own_html = (run / "report.html").read_text()
    capsys.readouterr()
    archived = run / name
    _saved(archived, "fail", "failrun")
    assert main(["report", str(archived), "--summary-md", str(tmp_path / "archive.md")]) == 0
    terminal = _html_row(capsys.readouterr().out.splitlines(), "  HTML   ")
    markdown = _html_row((tmp_path / "archive.md").read_text().splitlines(), "- HTML: ")
    assert terminal == markdown == f"giraffe report {shlex.quote(str(archived))} --html"
    result = _run_printed(markdown)
    assert result.returncode == 0, result.stderr
    assert "failrun" in (run / html_name).read_text() and (run / "report.html").read_text() == own_html
    assert main(["report", str(run), "--summary-md", str(tmp_path / "reopened.md")]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("PASS") and f"  HTML   {run / 'report.html'}" in out
    assert f"- HTML: {run / 'report.html'}" in (tmp_path / "reopened.md").read_text().splitlines()


def test_json_named_like_html_is_exported_beside_itself_and_stays_readable(tmp_path, capsys):
    source = tmp_path / "archived.html"
    _saved(source, "fail", "failrun")
    before = source.read_bytes()
    assert main(["report", str(source), "--summary-md", str(tmp_path / "s.md")]) == 0
    command = _html_row((tmp_path / "s.md").read_text().splitlines(), "- HTML: ")
    result = _run_printed(command)
    assert result.returncode == 0, result.stderr
    assert source.read_bytes() == before and main(["report", str(source)]) == 0
    assert "failrun" in (tmp_path / "archived.html.report.html").read_text()


def test_reports_sharing_a_stem_keep_separate_html(tmp_path):
    _saved(tmp_path / "sample.json", "pass", "passrun")
    _saved(tmp_path / "sample.snapshot", "fail", "failrun")
    for name in ("sample.json", "sample.snapshot"):
        assert main(["report", str(tmp_path / name), "--html"]) == 0
    assert "passrun" in (tmp_path / "sample.json.report.html").read_text()
    assert "failrun" in (tmp_path / "sample.snapshot.report.html").read_text()
    assert not (tmp_path / "sample.html").exists()


def test_html_export_refuses_unsafe_destinations(tmp_path, capsys):
    source = tmp_path / "run.snapshot"
    _saved(source, "pass", "mine")
    before = source.read_bytes()
    assert main(["report", str(source), "--html", "--output", str(source)]) == 4  # the input itself
    assert source.read_bytes() == before and "pass a different --output" in capsys.readouterr().err
    other = tmp_path / "notes.html"
    other.write_text("<html>mine, not Giraffe's</html>")
    assert main(["report", str(source), "--html", "--output", str(other)]) == 4
    assert other.read_text() == "<html>mine, not Giraffe's</html>"
    assert f"{other} exists and is not a Giraffe HTML report" in capsys.readouterr().err
    run = tmp_path / "run"
    _saved(run / "report.json", "pass", "dir-run")
    assert main(["report", str(run), "--html"]) == 0
    _saved(run / "report", "fail", "other-run")
    # An explicit --output may replace any Giraffe HTML report.
    assert main(["report", str(run / "report"), "--html", "--output", str(run / "report.html")]) == 0
    assert "other-run" in (run / "report.html").read_text()


# HTML without the run-id marker (e.g. from a renderer before the marker existed) is not
# recognised as Giraffe HTML, so it is never overwritten.
UNMARKED_HTML = "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>Giraffe — {}</title><main></main>"


def _other_run_html(tmp_path, destination):
    _saved(tmp_path / "other" / "report.json", "fail", "theirs")
    assert main(["report", str(tmp_path / "other"), "--html", "--output", str(destination)]) == 0


def test_run_directory_regenerates_its_companion_over_other_run_html(tmp_path):
    _saved(tmp_path / "report.json", "pass", "mine")
    _other_run_html(tmp_path, tmp_path / "report.html")
    assert main(["report", str(tmp_path), "--html"]) == 0
    assert '<meta name="giraffe-run-id" content="mine">' in (tmp_path / "report.html").read_text()


def test_unmarked_html_at_the_companion_path_is_refused(tmp_path, capsys):
    _saved(tmp_path / "report.json", "pass", "mine")
    (tmp_path / "report.html").write_text(UNMARKED_HTML.format("mine"))
    assert main(["report", str(tmp_path), "--html"]) == 4
    assert "exists and is not a Giraffe HTML report" in capsys.readouterr().err
    assert (tmp_path / "report.html").read_text() == UNMARKED_HTML.format("mine")


def test_default_destination_with_html_of_another_run_is_refused(tmp_path, capsys):
    _saved(tmp_path / "a.snapshot", "pass", "mine")
    _other_run_html(tmp_path, tmp_path / "a.snapshot.report.html")
    before = (tmp_path / "a.snapshot.report.html").read_bytes()
    assert main(["report", str(tmp_path / "a.snapshot"), "--html"]) == 4
    assert "run theirs" in capsys.readouterr().err
    assert (tmp_path / "a.snapshot.report.html").read_bytes() == before


@pytest.mark.parametrize("args", [[], ["report.json"], ["--output", "report.html"]])
def test_json_at_the_canonical_html_path_is_never_overwritten(tmp_path, capsys, args):
    canonical = tmp_path / "canonical"
    _saved(canonical / "report.json", "pass", "passrun")
    _saved(canonical / "report.html", "fail", "failrun")
    before = (canonical / "report.html").read_bytes()
    source = canonical / args[0] if args[:1] == ["report.json"] else canonical
    extra = ["--output", str(canonical / "report.html")] if args[:1] == ["--output"] else []
    assert main(["report", str(source), "--html", *extra]) == 4
    err = capsys.readouterr().err
    assert f"{canonical / 'report.html'} exists and is not a Giraffe HTML report" in err and "pass a different --output" in err
    assert (canonical / "report.html").read_bytes() == before
    assert main(["report", str(canonical / "report.html")]) == 0  # still a readable report
    assert capsys.readouterr().out.startswith("FAIL")


def test_json_quoting_a_giraffe_title_is_not_giraffe_html(tmp_path, capsys):
    canonical = tmp_path / "canonical"
    _saved(canonical / "report.json", "pass", "passrun")
    value = report([check("access", "fail", "<!doctype html><title>Giraffe — failrun</title>")], overall="fail")
    (canonical / "report.html").write_text(value.model_dump_json())
    before = (canonical / "report.html").read_bytes()
    assert main(["report", str(canonical), "--html"]) == 4
    assert (canonical / "report.html").read_bytes() == before


def test_canonical_companion_regenerates_over_giraffe_html_of_any_run(tmp_path):
    _saved(tmp_path / "report.json", "pass", "mine")
    _other_run_html(tmp_path, tmp_path / "report.html")
    assert main(["report", str(tmp_path), "--html"]) == 0
    assert '<meta name="giraffe-run-id" content="mine">' in (tmp_path / "report.html").read_text()


@pytest.mark.parametrize("first", ["archive", "directory"])
def test_extensionless_report_archive_keeps_its_own_html(tmp_path, capsys, first):
    run = tmp_path / "extensionless"
    _saved(run / "report.json", "pass", "passrun")
    _saved(run / "report", "fail", "failrun")
    order = [run / "report", run] if first == "archive" else [run, run / "report"]
    for source in order:
        assert main(["report", str(source), "--html"]) == 0
    assert "failrun" in (run / "report.report.html").read_text() and "passrun" not in (run / "report.report.html").read_text()
    assert "passrun" in (run / "report.html").read_text() and "failrun" not in (run / "report.html").read_text()
    capsys.readouterr()
    assert main(["report", str(run / "report"), "--summary-md", str(tmp_path / "s.md")]) == 0
    result = _run_printed(_html_row((tmp_path / "s.md").read_text().splitlines(), "- HTML: "))
    assert result.returncode == 0 and str(run / "report.report.html") in result.stdout


def test_ci_outputs_never_alias_the_input_or_each_other(tmp_path, capsys):
    from tests.fake_endpoint import FakeEndpoint
    source = tmp_path / "run" / "report.json"
    _saved(source, "pass", "mine")
    before = source.read_bytes()
    for args in (["--junit", str(source)], ["--summary-md", str(source)], ["--html", "--output", str(source)],
                 ["--junit", str(tmp_path / "x"), "--summary-md", str(tmp_path / "x")],
                 ["--html", "--output", str(tmp_path / "x.html"), "--summary-md", str(tmp_path / "x.html")]):
        assert main(["report", str(source.parent), *args]) == 4, args
        assert source.read_bytes() == before and not (tmp_path / "x").exists() and not (tmp_path / "x.html").exists()
    assert "is the report being read" in capsys.readouterr().err
    (tmp_path / "old.md").write_text("old")  # overwriting an existing explicit CI file is still fine
    assert main(["report", str(source.parent), "--summary-md", str(tmp_path / "old.md")]) == 0
    with FakeEndpoint(mode="healthy") as endpoint:
        common = ["run", "--url", endpoint.url, "--model", "fake-model", "--checks", "access"]
        assert main([*common, "--baseline", str(source), "--junit", str(source)]) == 4
        assert main([*common, "--output", str(tmp_path / "new"), "--junit", str(tmp_path / "ci"),
                     "--summary-md", str(tmp_path / "ci")]) == 4
        assert main([*common, "--output", str(tmp_path / "new"), "--summary-md", str(tmp_path / "new" / "report.json")]) == 4
        # Every run writes report.html, so a CI file there collides before the run starts; --no-html frees it.
        assert main([*common, "--output", str(tmp_path / "new"), "--junit", str(tmp_path / "new" / "report.html")]) == 4
        assert "HTML and --junit are the same file" in capsys.readouterr().err
        assert not (tmp_path / "new").exists()
        assert main([*common, "--output", str(tmp_path / "free"), "--no-html",
                     "--junit", str(tmp_path / "free" / "report.html")]) == 0
        assert (tmp_path / "free" / "report.html").read_text().startswith("<?xml")
    assert source.read_bytes() == before and not (tmp_path / "ci").exists() and not (tmp_path / "new" / "report.json").exists()


@pytest.mark.realtime(reason="FakeEndpoint is a real socket server")
def test_no_run_output_aliases_a_file_the_run_reads(tmp_path, capsys):
    """--from (a folder's report.json or a report file), --manifest, --baseline and --config are inputs: no CI file
    or saved configuration may be one of them, by path or as the same file, and the run never starts."""
    with FakeEndpoint(mode="healthy") as endpoint:
        saved = report([check("access", "pass")], overall="pass")
        saved.manifest = {"config": RunConfig(targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}],
                                              checks=["access"]).model_dump(mode="json")}
        old = tmp_path / "old"
        old.mkdir()
        (old / "report.json").write_text(saved.model_dump_json())
        (tmp_path / "backup.json").write_text(saved.model_dump_json())
        (tmp_path / "run.json").write_text(json.dumps(saved.manifest["config"]))
        os.link(old / "report.json", tmp_path / "linked.json")  # the same file under another name
        inputs = {path: path.read_bytes() for path in (old / "report.json", tmp_path / "backup.json", tmp_path / "run.json")}
        cases = [(["--from", str(old)], old / "report.json"), (["--from", str(old)], tmp_path / "linked.json"),
                 (["--from", str(tmp_path / "backup.json")], tmp_path / "backup.json"),
                 (["--manifest", str(old / "report.json")], old / "report.json"),
                 (["--config", str(tmp_path / "run.json")], tmp_path / "run.json"),
                 (["--config", str(tmp_path / "run.json"), "--baseline", str(old)], old / "report.json")]
        for source, target in cases:
            for flag in ("--summary-md", "--junit", "--save-config"):
                capsys.readouterr()
                assert main(["run", *source, "--output", str(tmp_path / "new"), flag, str(target)]) == 4, (source, flag)
                err = capsys.readouterr().err
                assert f"{target} is the --" in err and "pass a different path" in err, err
                assert {path: path.read_bytes() for path in inputs} == inputs
                assert not (tmp_path / "new").exists()  # the run never started
        # The same flags with other paths run.
        assert main(["run", "--from", str(tmp_path / "backup.json"), "--output", str(tmp_path / "new"),
                     "--summary-md", str(tmp_path / "s.md"), "--save-config", str(tmp_path / "saved.json")]) == 0
    assert {path: path.read_bytes() for path in inputs} == inputs


def test_report_html_defaults_for_directories_and_report_json(tmp_path, capsys):
    run = tmp_path / "run.json"  # a run directory named like a file
    _saved(run / "report.json", "pass", "a")
    assert main(["report", str(run), "--html"]) == 0
    assert (run / "report.html").is_file() and not (tmp_path / "run.html").exists()
    assert main(["report", str(run / "report.json"), "--html"]) == 0
    assert f"HTML: {run / 'report.html'}" in capsys.readouterr().out
    # Only the run's own page (and the writer's folder lock file); no second HTML file.
    assert sorted(p.name for p in run.iterdir() if p.name != ".report.lock") == ["report.html", "report.json"]


@pytest.mark.parametrize("stale", ["other run", "report changed", "no marker or title"])
def test_reopened_directory_lists_only_its_own_html(tmp_path, capsys, stale):
    _saved(tmp_path / "report.json", "pass", "mine")
    if stale == "other run":
        _saved(tmp_path / "other" / "report.json", "fail", "theirs")
        assert main(["report", str(tmp_path / "other"), "--html", "--output", str(tmp_path / "report.html")]) == 0
    elif stale == "report changed":  # an exported page records the report.json it shows, whatever the times
        assert main(["report", str(tmp_path), "--html"]) == 0
        (tmp_path / "report.json").write_bytes((tmp_path / "report.json").read_bytes() + b"\n")
        os.utime(tmp_path / "report.json", (1, 1))
    else:
        (tmp_path / "report.html").write_text("<html><title>mine</title></html>")
    capsys.readouterr()
    assert main(["report", str(tmp_path), "--summary-md", str(tmp_path / "s.md")]) == 0
    command = f"giraffe report {shlex.quote(str(tmp_path))} --html"
    assert f"  HTML   {command}" in capsys.readouterr().out.splitlines()
    assert f"- HTML: {command}" in (tmp_path / "s.md").read_text().splitlines()


def test_blocked_and_inconclusive_rows_name_their_status_in_redirected_plain_output(tmp_path):
    """One target blocked by a missing API key, one inconclusive at the request budget; stdout is a pipe, NO_COLOR=1."""
    with FakeEndpoint(mode="healthy") as first, FakeEndpoint(mode="healthy") as second:
        config = {"targets": [{"name": "first", "url": first.url, "model": "fake-model",
                               "api_key_env": "GIRAFFE_REVIEW_MISSING_KEY"},
                              {"name": "second", "url": second.url, "model": "fake-model"}],
                  "checks": ["access", "serving", "correctness"], "samples": 8, "overlap_models": True, "max_requests": 4}
        (tmp_path / "mixed.json").write_text(json.dumps(config))
        env = {key: value for key, value in os.environ.items() if key != "GIRAFFE_REVIEW_MISSING_KEY"}
        result = subprocess.run([sys.executable, "-m", "giraffe.cli", "run", "--config", str(tmp_path / "mixed.json"),
                                 "--skip-preflight", "--output", str(tmp_path / "run"),
                                 "--summary-md", str(tmp_path / "mixed.md")],
                                capture_output=True, text=True, env={**env, "NO_COLOR": "1"})
    saved = json.loads((tmp_path / "run" / "report.json").read_text())["checks"]
    statuses = {(c["target"], c["id"]): c["status"] for c in saved}
    assert {statuses[("first", name)] for name in ("serving", "correctness")} == {"blocked"}
    assert {statuses[("second", name)] for name in ("serving", "correctness")} == {"inconclusive"}
    assert ESCAPE not in result.stdout
    sections = result.stdout.split("Checks · ")
    rows = {(section.split(" ", 1)[0], line[4:].split("   ", 1)[0]): line for section in sections[1:]
            for line in section.splitlines() if line.startswith("  ! ")}
    markdown = (tmp_path / "mixed.md").read_text()
    for (target, check_id), status in statuses.items():
        if status in {"blocked", "inconclusive"}:
            name = CHECK_NAMES[check_id]
            label = {"blocked": "Blocked", "inconclusive": "Inconclusive"}[status]
            assert re.search(rf"^  ! {name}\s+{label} · ", rows[(target, name)]), rows[(target, name)]
            assert f"| {name} | {label} |" in markdown


def test_quiet_keeps_the_machine_line_and_request_counts(tmp_path, capsys):
    value = report([check("access", "pass")])
    _print_result(value, tmp_path / "report.json", None, {}, quiet=True)
    assert capsys.readouterr().out.splitlines() == [
        f"PASS  1 checks passed · report: {tmp_path / 'report.json'}", "Requests: not recorded for this report"]


def test_quiet_keeps_plain_digits_for_counts_above_999(tmp_path, capsys):
    """--quiet is read by scripts: counts stay ungrouped, as before, while the full summary groups them."""
    counts = {"sent": 15014, "budget_counted": 15013, "budget_counted_unsent": 1200, "budget_exempt": 1001,
              "saved_observations": 15012, "budget_exempt_by_reason": {"preflight": 1001}, "available": True,
              "complete": True}
    value = report([check("access", "pass")], observations={"request_counts": {**counts, "targets": {"local": counts}}})
    _print_result(value, tmp_path / "report.json", None, {}, quiet=True)
    assert capsys.readouterr().out.splitlines() == [
        f"PASS  1 checks passed · 15014 requests sent · report: {tmp_path / 'report.json'}",
        "Requests: 15014 sent · 15013 counted toward the limit · 1001 exempt · 15012 saved observations"
        " · 1200 counted but not sent",
        "Exempt: 1001 connection preflights"]
    value.observations["request_counts"] = {"available": False, "complete": False, "saved_observations": 1234}
    _print_result(value, tmp_path / "report.json", None, {}, quiet=True)
    assert capsys.readouterr().out.splitlines()[1] == "Requests: counts unavailable for this recovered run · 1234 saved observations"


def test_numbers_and_durations_read_as_the_run_page_writes_them(monkeypatch, tmp_path):
    counts = {"sent": 15014, "budget_counted": 15013, "budget_counted_unsent": 0, "budget_exempt": 1,
              "saved_observations": 15012, "budget_exempt_by_reason": {"preflight": 1}, "available": True, "complete": True}
    value = report([check("access", "pass")], observations={"request_counts": {**counts, "targets": {"local": counts}}})
    value.finished_at = "2026-11-29T10:03:01+00:00"
    text, _ = render_summary(value, monkeypatch=monkeypatch)
    assert "Requests: 15,014 sent\n" in text
    assert "tiny · http://local/v1 · 3m 1s" in text
    markdown = tmp_path / "summary.md"
    write_summary_md(value, markdown, None)
    assert "3m 1s" in markdown.read_text() and "15,014 sent" in markdown.read_text()


def test_number_and_elapsed_match_the_run_page():
    numbers = [(0, 0), (1234.5, 1), (1234567.891, 1), (0.05, 1), (2.25, 1), (3.0, 1), (99999.96, 1), (15014, 0)]
    spans = [0, 0.04, 5.5, 5.96, 59.9, 60, 61, 181, 3601, 7322.5]
    cases = {"numbers": [[value, digits, number(value, digits)] for value, digits in numbers],
             "elapsed": [[seconds, elapsed(seconds)] for seconds in spans]}
    run_render_checks(f"""
const cases={json.dumps(cases)};
for(const [value,digits,expected] of cases.numbers)assert.equal(number(value,digits),expected,String(value));
for(const [seconds,expected] of cases.elapsed)assert.equal(elapsed(seconds),expected,String(seconds));
""")


# --- progress, warnings and the header ----------------------------------------------------------

def test_progress_prints_stage_changes_and_a_sparse_heartbeat_without_exempt_noise():
    config = RunConfig(targets=[{"name": "local", "url": "http://x/v1", "model": "tiny"}], max_requests=5000)
    clock = Clock()
    progress, lines = progress_console(config, clock)
    counts = {"budget_counted": 1200, "budget_exempt": 1}
    load = "load_primary_combinations_short_short_concurrent_c4"
    for now, kind, scenario in [(0, "request_started", "initial"),
                                (1, "scenario_started", "load_test"),
                                (1.2, "preparation_started", "load_preparation_short_short_answer"),
                                (1.5, "scenario_started", "gpu"), (1.6, "scenario_finished", "gpu"),
                                (2, "request_started", load), (3, "request_started", load),
                                (20, "request_completed", load), (33, "request_completed", load),
                                (40, "request_completed", load), (64, "request_completed", load),
                                (65, "condition_planned", "load_primary_combinations_long_short_concurrent_c1")]:
        clock.now = now
        progress({"event": kind, "target": "local", "scenario": scenario, "elapsed_seconds": now, "request_counts": counts})
    # The bare "Load test" start is replaced by its first specific stage; "GPU metrics" has none, so it stays.
    assert lines[1:] == ["",
                     "     0.00s  Connection check",
                     "     1.20s  Load test · Preparing test traffic",
                     "     1.50s  GPU metrics",
                     "     2.00s  Load test · Short input / short output · 4 concurrent",
                     "       33s    still running · 1,200 of 5,000 counted requests",
                     "     1m 4s    still running · 1,200 of 5,000 counted requests"]
    assert not any("exempt" in line for line in lines) and len(set(lines)) == len(lines)


@pytest.mark.parametrize("verbose", [False, True])
def test_interleaved_requests_of_two_active_conditions_print_one_line_each(verbose):
    config = RunConfig(targets=[{"name": "local", "url": "http://x/v1", "model": "tiny"}])
    clock = Clock()
    progress, lines = progress_console(config, clock, verbose=verbose)
    short, long = ("load_primary_combinations_short_short_concurrent_c4", "load_primary_combinations_long_short_concurrent_c4")
    progress({"event": "condition_started", "target": "local", "scenario": short, "elapsed_seconds": 0,
              "condition": {"id": short}})
    for step in range(1, 9):
        clock.now = step / 10
        scenario = (short, long)[step % 2]
        progress({"event": "request_started", "target": "local", "scenario": scenario, "condition_id": scenario,
                  "elapsed_seconds": clock.now})
    stages = lines[2:]
    assert len(stages) == 2 and len(set(stages)) == 2, stages


def _load_progress(conditions, events):
    config = RunConfig(targets=[{"name": "local", "url": "http://x/v1", "model": "tiny"}])
    clock = Clock()
    progress, lines = progress_console(config, clock)
    for step, scenario in enumerate(events):
        clock.now = step / 10
        if scenario in conditions:
            conditions.remove(scenario)
            progress({"event": "condition_started", "target": "local", "scenario": scenario, "elapsed_seconds": clock.now,
                      "condition": {"id": scenario}})
        progress({"event": "request_started", "target": "local", "scenario": scenario, "condition_id": scenario,
                  "elapsed_seconds": clock.now})
    return lines[2:]


def test_equal_rate_conditions_of_different_patterns_print_one_line_each():
    """Constant and Poisson at the same rate are distinct conditions, named with the run page's pattern label."""
    constant, poisson = ("load_primary_combinations_short_short_constant_r5",
                         "load_primary_combinations_short_short_poisson_r5")
    stages = _load_progress([constant, poisson], [constant, constant, poisson, poisson])
    assert stages == ["     0.00s  Load test · Short input / short output · 5 req/s · Constant",
                      "     0.20s  Load test · Short input / short output · 5 req/s · Poisson"]


def test_interleaved_requests_of_one_condition_print_one_line():
    poisson = "load_primary_combinations_short_short_poisson_r5"
    assert _load_progress([poisson], [poisson] * 8) == ["     0.00s  Load test · Short input / short output · 5 req/s · Poisson"]


def test_load_titles_tell_every_traffic_pattern_apart():
    from giraffe.summary_text import progress_stage_title
    ids = [f"load_primary_combinations_short_short_{tail}" for tail in
           ("constant_r5", "poisson_r5", "constant_bursts_r5", "poisson_bursts_r5", "bursts_only", "concurrent_c5")]
    ids.append("load_legacy_capacity_combinations_short_short_constant_r5")
    titles = [progress_stage_title(value) for value in ids]
    assert len(set(titles)) == len(titles), titles
    assert titles[2].endswith("5 req/s · Constant + bursts") and titles[4].endswith("· Bursts only")


def test_session_turns_are_one_condition_with_one_line():
    """Turns of interleaved sessions are one condition; announcing each turn repeated them all run long."""
    config = RunConfig(targets=[{"name": "local", "url": "http://x/v1", "model": "tiny"}], checks=["sessions"],
                       sessions={"sessions": 12, "concurrency": 3, "modes": ["fixed"],
                                 "turns": ["Remember the name.", "Repeat it.", "Again."]})
    clock = Clock()
    progress, lines = progress_console(config, clock)
    progress({"event": "scenario_started", "target": "local", "scenario": "sessions", "elapsed_seconds": 0})
    progress({"event": "condition_started", "target": "local", "scenario": "session_fixed_turn0", "elapsed_seconds": 0,
              "condition": {"id": "session_fixed"}})
    for wave in range(12):  # four rounds of three sessions, each through three turns
        clock.now = wave / 10
        for _ in range(3):
            progress({"event": "request_started", "target": "local", "scenario": f"session_fixed_turn{wave % 3}",
                      "condition_id": "session_fixed", "elapsed_seconds": clock.now})
    assert lines[2:] == ["     0.00s  Concurrent conversations", "     0.00s  Fixed sessions · 3 concurrent"]


def test_heartbeat_omits_the_limit_when_unset():
    config = RunConfig(targets=[{"name": "local", "url": "http://x/v1", "model": "tiny"}])
    clock = Clock()
    progress, lines = progress_console(config, clock)
    for now in (0, 31):
        clock.now = now
        progress({"event": "request_started", "target": "local", "scenario": "warm", "elapsed_seconds": now,
                  "request_counts": {"budget_counted": 7}})
    assert lines[-1] == "       31s    still running · 7 counted requests"


async def test_a_held_stage_line_is_flushed_when_the_run_raises(monkeypatch, capsys):
    from giraffe.cli import _run

    async def run(config, *, progress, stop_event):
        progress({"event": "scenario_started", "target": "local", "scenario": "gpu", "elapsed_seconds": 2})
        raise RuntimeError("endpoint exploded")

    monkeypatch.setattr("giraffe.runner.run_suite", run)
    with pytest.raises(RuntimeError):
        await _run(RunConfig(targets=[{"name": "local", "url": "http://x/v1", "model": "tiny"}]))
    assert "     2.00s  GPU metrics" in capsys.readouterr().err


def test_header_lists_facts_and_only_differing_timeouts():
    config = RunConfig(targets=[{"name": "local", "url": "http://x/v1", "model": "tiny"}],
                       checks=["access", "load"], request_timeout_seconds=100, max_requests=2000)
    text = "\n".join(run_header_lines(config, Terminal(Stream(), {})))
    assert text.splitlines()[0] == "Giraffe · tiny at http://x/v1"
    assert "  Checks     Endpoint response, Load test" in text
    assert "Requests 2,000 · Simultaneous not set · Duration not set" in text
    assert "  Requests   100s timeout · 128 output tokens max (checks override some values)" in text
    assert "  Timeouts   load 300s (saved requests may override these)" in text
    plain = "\n".join(run_header_lines(RunConfig(
        targets=[{"name": name, "url": "http://x/v1", "model": "tiny"} for name in ("a", "b")], checks=["access"]),
        Terminal(Stream(), {})))
    assert plain.splitlines()[0] == "Giraffe · 2 targets" and "Timeouts" not in plain


def test_warnings_wrap_under_the_text_after_the_label(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "60")
    message = "Short input to Short output needs " + "many tokens and " * 10 + "stops."
    _warn(message)
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("Warning: Short input") and len(lines) > 2
    assert all(len(line) <= 60 and line.startswith(" " * 9) for line in lines[1:])
    assert " ".join(" ".join(lines).split()) == "Warning: " + message


async def test_in_run_timeout_warnings_wrap_like_the_others(monkeypatch, capsys):
    from giraffe.cli import _run
    from tests.test_cli_timeout_warning import warning

    async def run(config, *, progress, stop_event):
        progress(warning(3))
        return RunReport(run_id="r", started_at="now", finished_at="now", overall="pass", manifest={})

    monkeypatch.setenv("COLUMNS", "60")
    monkeypatch.setattr("giraffe.runner.run_suite", run)
    await _run(RunConfig(targets=[{"name": "local", "url": "http://x/v1", "model": "tiny"}]))
    lines = capsys.readouterr().err.splitlines()
    warning_lines = lines[:next(i for i, line in enumerate(lines) if "Press Ctrl+C" in line)]
    assert warning_lines[0].startswith("Warning: ") and len(warning_lines) > 1
    assert all(len(line) <= 60 for line in warning_lines) and all(line.startswith(" " * 9) for line in warning_lines[1:])


def test_blank_lines_separate_warnings_header_progress_and_summary(tmp_path):
    with FakeEndpoint(mode="healthy") as endpoint:
        result = subprocess.run(
            [sys.executable, "-c", "from giraffe.cli import main; raise SystemExit(main())", "run", "--url", endpoint.url,
             "--model", "fake-model", "--checks", "access,serving,correctness", "--max-requests", "5",
             "--output", str(tmp_path / "run")],
            capture_output=True, text=True, timeout=120)
    # What the user sees with 2>&1: stderr first, then the summary the process printed last.
    lines = (result.stderr + result.stdout).splitlines()
    assert "\n\n\n" not in "\n".join(lines)
    header = next(i for i, line in enumerate(lines) if line.startswith("Giraffe · "))
    assert lines[header - 1] == "" and "Warning:" in "\n".join(lines[:header - 1])
    first_stage = next(i for i, line in enumerate(lines) if re.match(r" +[0-9.]+s  ", line))
    assert lines[first_stage - 1] == "" and lines[first_stage - 2].startswith("  Ctrl-C")
    last_stage = max(i for i, line in enumerate(lines) if re.match(r" +[0-9.]+s  ", line))
    assert lines[last_stage + 1] == "" and lines[last_stage + 2].split("  ")[0] in {"PASS", "FAIL", "INCONCLUSIVE"}
    # The separating blank line is on stderr; scripts reading stdout get the verdict on line 1.
    assert result.stderr.endswith("\n\n") and re.match(r"(PASS|FAIL|INCONCLUSIVE)  \S", result.stdout)


def test_a_passing_run_prints_its_verdict_on_the_first_line_of_stdout(tmp_path):
    with FakeEndpoint(mode="healthy") as endpoint:
        result = subprocess.run(
            [sys.executable, "-c", "from giraffe.cli import main; raise SystemExit(main())", "run", "--url", endpoint.url,
             "--model", "fake-model", "--checks", "access", "--output", str(tmp_path / "run")],
            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert re.search(r"\d+s  ", result.stderr)  # progress was printed before the summary
    assert result.stdout.startswith("PASS  ")


def test_giraffe_report_prints_no_leading_blank_line(tmp_path, capsys):
    (tmp_path / "report.json").write_text(report([check("access", "pass")]).model_dump_json())
    assert main(["report", str(tmp_path)]) == 0
    assert capsys.readouterr().out.startswith("PASS  ")


def test_json_output_stays_pure_and_json_progress_is_untouched(tmp_path, capsys):
    with FakeEndpoint(mode="healthy") as endpoint:
        assert main(["run", "--url", endpoint.url, "--model", "fake-model", "--checks", "access,serving",
                     "--output", str(tmp_path / "run"), "--output-format", "json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["outcome"] == "pass"
    assert "Checks" not in captured.out and "Performance" not in captured.out
    with FakeEndpoint(mode="healthy") as endpoint:
        assert main(["run", "--url", endpoint.url, "--model", "fake-model", "--checks", "access",
                     "--output", str(tmp_path / "run2"), "--json"]) == 0
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    assert events and all("event" in event for event in events)


# --- parity with the run page -------------------------------------------------------------------

def stopped_report(kind, abort_reason):
    """A stopped run whose saved stop text says nothing reliable about its recorded cause."""
    return report([check("access", "pass"), check("serving", "inconclusive")], overall="inconclusive",
                  abort_reason=abort_reason,
                  observations={"stop_cause": {"kind": kind, "text": abort_reason, "scope": None}})


def parity_reports():
    connect = report([check("access", "blocked")], overall="blocked",
                     observations={"summary": "could not connect to local (ConnectError); no checks could run. Check the URL."})
    return [
        report([check("access", "pass"), not_selected("json")], selected=["access"]),
        report([check("correctness", "fail", metrics={"scored": 5, "correct": 3})], overall="fail"),
        report([check("correctness", "fail")], overall="fail"),
        report([check("correctness", "fail", "An incorrect answer."),
                CheckResult(target="other", id="serving", title="Response validity", status="fail",
                            summary="A response was invalid."),
                check("first_output", "inconclusive", "The test window ended.",
                      metrics={"reason_code": "time_limited"})],
               targets=("local", "other"), overall="fail", abort_reason="maximum run duration reached"),
        report([check("access", "inconclusive")], overall="inconclusive"),
        report([check("serving", "blocked")], overall="blocked"),
        report([check("access", "pass")], overall="inconclusive", abort_reason="cancelled by user"),
        report([check("access", "pass")], overall="inconclusive", abort_reason="maximum run duration reached"),
        report([check("access", "pass")], overall="inconclusive", abort_reason="run cancelled"),
        stopped_report("user", "Interrupted at the operator's request."),
        stopped_report("user", "Giraffe stopped before this run finished; 3 requests recorded."),
        stopped_report("duration", "cancelled by user"),
        stopped_report("memory", "cancelled by user"),
        report([check("access", "pass"), check("serving", "blocked")], overall="inconclusive",
               abort_reason="memory limit reached (over 4096 MiB)", observations={
                   "stop_cause": {"kind": "memory", "text": "memory limit reached (over 4096 MiB)", "scope": None},
                   "resources": {"memory_interrupted_checks": [{"target": "local", "id": "serving"}]}}),
        baseline_regression_report(),
        report([check("access", "pass")], overall="inconclusive", baseline={"status": "inconclusive"}),
        report([check("access", "pass"), check("serving", "skipped")], selected=["access", "serving"], overall="inconclusive"),
        report([check("access", "skipped"), check("serving", "skipped")], selected=["access", "serving"], overall="skipped"),
        report([], overall="inconclusive"),
        connect,
        report([check("access", "pass", required=False), check("serving", "inconclusive", required=False)], overall="inconclusive"),
    ]


def test_headline_matches_the_run_detail_page():
    cases = [{"wire": api_report(value), "headline": run_headline(value), "detail": headline_detail(value)}
             for value in parity_reports()]
    assert len({case["headline"] for case in cases}) >= 10
    run_render_checks(f"""
const cases={json.dumps(cases)};
for(const item of cases){{
  assert.equal(mainFinding(item.wire),item.headline);
  assert.equal(headlineDetail(item.wire),item.detail);
}}
const wire=cases.find(item=>item.detail).wire;
assert.notEqual(headlineDetail(wire),'');
assert.equal(headlineDetail({{...wire,finding:{{...wire.finding,detail:''}}}}),'');
""")


@pytest.mark.realtime(reason="renders the live and exported pages in a Node subprocess")
@pytest.mark.parametrize("value", parity_reports(), ids=lambda value: run_headline(value))
def test_saved_report_verdict_parity_across_interfaces(value, tmp_path, monkeypatch, capsys):
    from giraffe.web import create_app

    folder = tmp_path / "report-folder"
    markdown, junit = tmp_path / "summary.md", tmp_path / "junit.xml"

    async def run(*args, **kwargs):
        return value.model_copy(deep=True)

    async def prepare(*args):
        pass

    monkeypatch.setattr("giraffe.cli._run", run)
    monkeypatch.setattr("giraffe.local_tokenizer.ensure_tokenizers", prepare)
    exit_code = main(["run", "--url", "http://local/v1", "--model", "tiny", "--checks", "access",
                      "--skip-preflight", "--output", str(folder), "--json", "--fail-on", "never",
                      "--summary-md", str(markdown), "--junit", str(junit)])
    compact = json.loads(capsys.readouterr().out)
    expected_exit = states.EXIT_CODE_BLOCKED if any(
        check.required and check.status == "blocked" for check in value.checks) else 2 if value.overall == "skipped" else 0
    assert exit_code == compact["exit_code"] == expected_exit
    assert compact["run_id"] == value.run_id and compact["outcome"] == value.overall
    assert compact.get("abort_reason") == value.abort_reason

    report_json = Path(compact["report_paths"]["json"])
    standalone = Path(compact["report_paths"]["html"]).read_text()
    saved = RunReport.model_validate_json(report_json.read_bytes())
    assert [(row.target, row.id, row.status, row.summary) for row in saved.checks] == [
        (row.target, row.id, row.status, row.summary) for row in value.checks]

    client = TestClient(create_app(tmp_path), base_url="http://localhost")
    response = client.get(f"/api/runs/{folder.name}")
    client.close()
    assert response.status_code == 200, response.text
    live = response.json()
    wire = live["report"]
    assert wire["run_id"] == saved.run_id and wire["overall"] == saved.overall
    assert wire["abort_reason"] == value.abort_reason
    heading, detail = run_headline(value), headline_detail(value)
    assert wire["finding"] == {"headline": heading, "detail": detail}
    assert wire["request_counts"] == compact["request_counts"] is None
    assert [(row["target"], row["id"], row["status"], row["summary"]) for row in wire["checks"]] == [
        (row.target, row.id, row.status, row.summary) for row in saved.checks]

    exported = page_payload(standalone)["detail"]
    embedded = exported["report"]
    for key in ("run_id", "finding", "checks", "overall", "abort_reason", "request_counts", "comparison_summary"):
        assert embedded[key] == wire[key], key
    fallback = standalone.split('<noscript><main class="export-noscript">', 1)[1]
    assert fallback.startswith(f"<h1>{html.escape(heading)}</h1>")
    if detail:
        assert fallback.startswith(f"<h1>{html.escape(heading)}</h1><p>{html.escape(detail)}</p>")

    assert main(["report", str(folder), "--verbose"]) == 0
    terminal = capsys.readouterr().out
    md = html.unescape(markdown.read_text())
    assert terminal.splitlines()[0].endswith(heading)
    assert md.splitlines()[0] == f"## {value.overall.upper()} · {heading}"
    if detail:
        assert detail in " ".join(terminal.split())
        assert detail in md
    assert "Requests: not recorded for this report" in terminal and "Requests: not recorded for this report" in md

    comparison = wire["comparison_summary"]
    pages = json.dumps({"live": live, "exported": exported})
    run_render_checks(f"""
const heading={json.dumps(heading)},detailLine={json.dumps(detail)},acceptance={json.dumps(comparison["current_acceptance"])};
for(const [name,page] of Object.entries({pages})){{
  state.detail=page;renderDetail();
  const shown=document.querySelector('.result-heading');
  assert.deepEqual(shown.getAttribute('class').split(' ').filter(value=>!['page-heading','result-heading','is-entering'].includes(value)),[acceptance],name);
  assert.equal(shown.querySelector('h1').textContent,heading,name);
  if(detailLine)assert.equal(shown.querySelector('.result-guidance').textContent,detailLine,name);
  if(heading==='Stopped by you')assert.equal(shown.querySelector('.result-guidance').textContent,'Partial results below.',name);
}}
""", dom=True)
    if comparison["comparison_status"] == "absent":
        assert comparison["current_acceptance"] == compact["outcome"]
    else:
        from giraffe.summary_text import comparison_verdict_label

        label = comparison_verdict_label(comparison["comparison_status"])
        assert f"Baseline comparison: {label}" in fallback
        comparison_text = f"{label} · current acceptance: {comparison['current_acceptance']}"
        assert comparison_text in " ".join(terminal.split())
        assert comparison_text in md
    if any(check.id == "baseline" for check in value.checks):
        assert comparison["current_acceptance"] == "pass" and comparison["comparison_status"] == "fail"

    suites = ET.parse(junit)
    cases = {(case.get("classname"), case.get("name")): case for case in suites.findall(".//testcase")}
    expected = {(check.target, check.id): check for check in value.checks
                if check.id == "baseline" or check.id in value.manifest["config"]["checks"]}
    assert cases.keys() == expected.keys()
    for key, row in expected.items():
        case = cases[key]
        tags = {"fail": "failure", "blocked": "error", "skipped": "skipped", "inconclusive": "skipped"}
        assert [child.tag for child in case if child.tag != "system-out"] == (
            [tags[row.status]] if row.status in tags else [])
        prop = suites.find(f".//testsuite[@name='{row.target}']/properties/property[@name='requests.available']")
        assert prop.get("value") == "false"

    assert (heading == "Stopped by you") == (stop_kind_of(value) == states.STOP_KIND_USER)
    if value.abort_reason and stop_kind_of(value) != states.STOP_KIND_USER:
        assert value.abort_reason.casefold() in " ".join(terminal.split()).casefold()
        assert value.abort_reason.casefold() in md.casefold()


def test_check_names_match_the_run_detail_page():
    run_render_checks(f"""
const names={json.dumps(CHECK_NAMES)};
for(const [id,name] of Object.entries(names))assert.equal(checkGuide[id].name,name,id);
""")


def test_a_baseline_regression_never_changes_a_checks_own_status(tmp_path, monkeypatch):
    value = baseline_regression_report()
    summary = build_run_summary(value, json_path=tmp_path / "report.json", directory=tmp_path)
    assert summary.headline == "A material regression was detected"
    assert [(row.name, row.status) for row in summary.checks] == [("Endpoint response", "pass"), ("Response validity", "pass")]
    text, _ = render_summary(value, monkeypatch=monkeypatch)
    assert "  ✓ Endpoint response" in text and "  ✓ Response validity" in text and "✗" not in text
    markdown = tmp_path / "summary.md"
    write_summary_md(value, markdown, tmp_path / "report.json")
    assert "| Endpoint response | Passed |" in markdown.read_text() and "| Failed |" not in markdown.read_text()
    junit = tmp_path / "junit.xml"
    write_junit(value, junit)
    root = ET.parse(junit).getroot()
    *cases, baseline_case = root.findall(".//testcase")
    assert [(case.get("name"), case.get("classname")) for case in cases] == [("access", "local"), ("serving", "local")]
    assert all(case.find("failure") is None and case.find("error") is None for case in cases)
    assert "Baseline comparison" in cases[0].find("system-out").text  # annotation only
    # The regression fails the suite through its own testcase, as the run's verdict does.
    assert (baseline_case.get("name"), baseline_case.get("classname")) == (states.CHECK_ID_BASELINE, "local")
    assert baseline_case.find("failure").get("message") == "One material regression"
    assert root.get("failures") == root.find("testsuite").get("failures") == "1"


def test_baseline_section_uses_the_run_pages_wording_without_target_prefixes(monkeypatch):
    value = baseline_regression_report(launch_comparison={"status": "unverified", "settings": []},
                                       unknown_baseline=True, interpretation="Changes are context, not proof.")
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=120)
    section = text.split("Baseline comparison vs before\n")[1].split("\n\n")[0]
    assert "  Deployment\n    Deployment change: serving.launch_arguments" in section
    assert "    Launch setting comparison unverified." in section
    assert "    Baseline deployment configuration was not recorded." in section
    assert "    Changes are context, not proof." in section
    assert "confounded=" not in section and "causality unverified" not in section
    assert "local /" not in section and "(local ·" not in section
    confounded = baseline_regression_report(confounded=True)
    assert "    Confounded: multiple unrelated changes.\n    Intended change: serving.launch_arguments" in render_summary(
        confounded, monkeypatch=monkeypatch)[0]


def test_markdown_and_terminal_show_the_same_sections_in_the_same_order(tmp_path, monkeypatch):
    value = full_report()
    (tmp_path / "report.json").write_text("{}")
    terminal, _ = render_summary(value, monkeypatch=monkeypatch, directory=tmp_path)
    markdown = tmp_path / "summary.md"
    write_summary_md(value, markdown, tmp_path / "report.json")
    terminal_sections = ["headline"] + [line for line in terminal.splitlines()
                                        if line and not line.startswith(" ") and not line.startswith(("FAIL", "PASS"))]
    markdown_sections = ["headline"] + [line[4:] for line in markdown.read_text().splitlines() if line.startswith("### ")]
    assert terminal_sections == markdown_sections and len(terminal_sections) >= 7
    text = markdown.read_text()
    assert "Baseline delta" not in text and "Exempt:" not in text and "Run:" not in text


# --- extra sections -----------------------------------------------------------------------------

def gateway_report():
    policy = {"settings": {"capability": "key_rpm"}, "qualification": "observed", "interpretation": "Quotas were observed.",
              "users": [{"identity": "alice", "admitted": 3, "rejected": 1, "completed": 3, "planned": 4, "declared_rpm": 60}]}
    attribution = {"state": "verified", "matched_requests": 2, "observed_requests": 2,
                   "identities": [{"identity": "alice", "matched_requests": 2, "mismatched_requests": 0, "unverified_requests": 0}]}
    access = {"qualification": "Declared cases only.", "cases": [{
        "name": "allow", "identity": "alice", "expected": "allow", "observed": "allow", "status": "pass",
        "http_status": 200, "reason": "Accepted."}]}
    return report([check("gateway_policy", "pass", metrics={"gateway_policy": policy}),
                   check("gateway_attribution", "pass", metrics=attribution),
                   check("gateway_access", "pass", metrics={"gateway_access": access})])


def test_gateway_sections_render_in_the_terminal_and_markdown(tmp_path, monkeypatch):
    value = gateway_report()
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=120)
    assert "Gateway policy · key_rpm · observed\n  alice: 3 admitted, 1 rejected, 3 completed / 4 offered cap; declared 60 RPM\n  Quotas were observed." in text
    assert "Gateway attribution · verified · 2 matched / 2 observed requests\n  alice · 2 matched · 0 mismatched · 0 unverified" in text
    assert "Gateway access policy\n  allow / alice: expected allow, observed allow · pass · HTTP 200 · Accepted.\n  Declared cases only." in text
    markdown = tmp_path / "summary.md"
    write_summary_md(value, markdown, None)
    assert "### Gateway policy · key_rpm · observed\n\n- alice: 3 admitted" in markdown.read_text()


def test_multi_user_section_keeps_its_nesting(tmp_path, monkeypatch):
    from tests.test_multi_user_reporting import user_report

    value = user_report(missing=True)
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=120)
    body = text.split("Multi-user · shared-window delivered output\n")[1].split("\n\n")[0].splitlines()
    assert any(line.startswith("  ") and not line.startswith("   ") and "users ·" in line for line in body)
    assert any(line.startswith("    ") and "user-05" in line for line in body) or "user-05" in "\n".join(body)
    markdown = tmp_path / "summary.md"
    write_summary_md(value, markdown, None)
    assert "### Multi-user · shared-window delivered output" in markdown.read_text()


# --- exports ------------------------------------------------------------------------------------

def test_markdown_renders_the_same_model(tmp_path):
    value = with_unavailable_probe(report([check("access", "pass"), check("correctness", "fail", "Wrong | answer")],
                                          overall="fail", selected=["access", "correctness"]))
    (tmp_path / "report.json").write_text("{}")
    (tmp_path / "report.html").write_text("")
    path = tmp_path / "summary.md"
    write_summary_md(value, path, tmp_path / "report.json", html_path=tmp_path / "report.html")
    text = path.read_text()
    assert text.startswith("## FAIL · Answer correctness failed\n\nWrong | answer\n\ntiny · http://local/v1 · 5.5s\n")
    assert text.index("| Answer correctness | Failed | Wrong \\| answer |") < text.index("| Endpoint response | Passed |")
    assert text.index("### Optional measurements unavailable") > text.index("| Check | Result | Finding |")
    assert f"- HTML: {tmp_path / 'report.html'}" in text and f"- JSON: {tmp_path / 'report.json'}" in text


def test_markdown_lists_unavailable_metrics_by_state(tmp_path):
    path = tmp_path / "summary.md"
    write_summary_md(full_report(), path, None)
    text = path.read_text()
    assert "| State | Metrics | Why, and what to try next |\n| --- | --- | --- |\n| Insufficient evidence | " in text
    assert "| Not collected | TTFT (server-reported) | This saved run has no runtime telemetry collection evidence.<br>Next: " in text
    assert "Not available" not in text


def test_junit_keeps_the_stable_identity_and_carries_the_display_name(tmp_path):
    value = report([check("correctness", "fail", "Wrong answer"), check("access", "pass")], overall="fail")
    path = tmp_path / "junit.xml"
    write_junit(value, path)
    cases = ET.parse(path).findall(".//testcase")
    assert [(c.get("name"), c.get("classname")) for c in cases] == [("correctness", "local"), ("access", "local")]
    assert all(c.find("properties") is None for c in cases)
    assert [c.find("system-out").text for c in cases] == ["Title: Answer correctness", "Title: Endpoint response"]
    assert cases[0].find("failure").get("message") == "Wrong answer"


# --- end to end ---------------------------------------------------------------------------------

def test_real_run_prints_sections_in_order(tmp_path, capsys):
    with FakeEndpoint(mode="healthy") as endpoint:
        assert main(["run", "--url", endpoint.url, "--checks", "access,serving", "--output", str(tmp_path / "run")]) == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert lines[0] == "PASS  Selected acceptance checks passed"  # the separating blank line went to stderr
    headings = [line for line in lines if line and not line.startswith(" ") and not line.startswith("PASS")]
    assert headings[0] == "Checks" and headings[-2:] == ["Not selected", "Report"]
    assert headings.index("Performance · Warm-up") > headings.index("Checks")
    assert any(line.startswith("Giraffe · fake-model at http://127.0.0.1:") for line in captured.err.splitlines())
    assert any(re.match(r" +[0-9.]+s  Connection check$", line) for line in captured.err.splitlines())


def test_multi_target_sections_are_separated_by_exactly_one_blank_line(tmp_path, capsys):
    with FakeEndpoint(mode="healthy") as endpoint:
        config = tmp_path / "giraffe.json"
        config.write_text(json.dumps({"checks": ["access", "serving"], "targets": [
            {"name": "alpha", "url": endpoint.url, "model": "fake-model"},
            {"name": "beta", "url": endpoint.url, "model": "fake-model"}]}))
        main(["run", "--config", str(config), "--output", str(tmp_path / "run")])
    out = capsys.readouterr().out
    lines = out.split("\n")
    beta = lines.index("Checks · beta")
    assert lines[beta - 1] == "" and lines[beta - 2].startswith("  ")
    assert "\n\n\n" not in out
    titles = [index for index, line in enumerate(lines) if line and not line.startswith(" ") and index]
    assert all(lines[index - 1] == "" and lines[index - 2] != "" for index in titles[1:])


def test_baseline_row_names_each_scope_part_once_like_the_run_page(tmp_path):
    value = baseline_regression_report()
    value.baseline["targets"][0]["comparisons"] = [
        {"check": "correctness", "metric": "correctness_rate", "status": "fail", "baseline": 1.0, "current": 0.5}]
    from giraffe.reporting import comparison_summary
    # The wire scope names each part once (A1); the terminal and the run page both show it as is.
    assert comparison_summary(value)["rows"][0]["scope"] == "Answer correctness"
    text = " ".join(render_summary(value)[0].split())
    assert "Correct answers (Answer correctness): 100.0% -> 50.0%" in text
    assert "Answer correctness · Answer correctness" not in text
    path = tmp_path / "summary.md"
    write_summary_md(value, path, None)
    assert "- Correct answers (Answer correctness): 100.0% -&gt; 50.0%" in path.read_text()
    assert "Answer correctness · Answer correctness" not in path.read_text()


def test_baseline_row_scope_is_the_wire_scope_plus_the_run_pages_other_scopes_wording():
    """A1: the scope is worded once, by the wire's comparison summary; the CLI shows it as is."""
    from giraffe.run_wire import api_report
    from giraffe.summary_text import comparison_scope

    assert comparison_scope({"scope": "Answer correctness · Warm-up", "other_scopes": 1}) == (
        "Answer correctness · Warm-up · same result in 1 other scope")
    assert comparison_scope({"scope": "alpha · Answer correctness", "other_scopes": 2}) == (
        "alpha · Answer correctness · same result in 2 other scopes")
    assert comparison_scope({"scope": "Answer correctness"}) == "Answer correctness"
    for targets in (("local",), ("local", "beta")):
        value = baseline_regression_report()
        if len(targets) > 1:
            value.manifest["config"]["targets"].append({**value.manifest["config"]["targets"][0], "name": "beta"})
        wire = api_report(value)["comparison_summary"]["rows"][0]
        assert wire["scope"] == ("local · " if len(targets) > 1 else "") + "Endpoint response · Warm-up"
        assert f"({wire['scope']}): " in " ".join(render_summary(value)[0].split())


@pytest.mark.parametrize("width", [60, 100])
def test_url_mid_sentence_wraps_the_words_around_it(width):
    url = "http://127.0.0.1:65004/metrics"
    text = ("The metrics exporter at " + url + " does not expose a TTFT histogram (profile vllm-v1), "
            "so server-side first-token timing stays unknown for this run.")
    lines = wrap(text, width, "    ")
    assert len(lines) > 1 and all(display_width(line) <= width for line in lines)
    assert sum(url in line for line in lines) == 1
    assert " ".join(" ".join(lines).split()) == text


def test_only_a_token_wider_than_the_line_overflows():
    url = "https://example.com/" + "a" * 80
    lines = wrap(f"See {url} for the exporter route.", 60, "  ")
    assert lines == ["  See", "  " + url, "  for the exporter route."]


def test_long_checks_command_is_never_split():
    command = "--checks access,serving,correctness,first_output,generation,json,context,cancellation"
    for width in (60, 100, 120):
        lines = wrap(f"Next: Add Generation, which requests a longer answer: {command}.", width, " " * 30, keep=[command])
        assert sum(command + "." in line for line in lines) == 1
        assert not any(line.rstrip().endswith("--checks") for line in lines)


def test_hint_commands_come_from_the_availability_data(monkeypatch):
    from tests.test_unavailable_explanations import issue_report

    value = issue_report()
    target = value.performance["targets"][0]
    row = target["summaries"][target["default_window"]]["metrics"]["output_throughput"]
    command, = row["action_commands"]
    assert command.startswith("--checks ") and command in row["action"]
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=60)
    assert any(command in line for line in text.split("\n"))


def test_markdown_hint_puts_commands_in_backticks(tmp_path):
    from tests.test_unavailable_explanations import issue_report

    value = issue_report()
    target = value.performance["targets"][0]
    command = target["summaries"][target["default_window"]]["metrics"]["output_throughput"]["action_commands"][0]
    path = tmp_path / "summary.md"
    write_summary_md(value, path, None)
    assert f"`{command}`" in path.read_text()


def test_punctuation_touching_a_command_stays_attached():
    lines = wrap("set Keep response text to All (--retention all) to see reasoning timing.", 60, "", keep=["--retention all"])
    assert "(--retention all)" in " ".join(lines) and "( --retention" not in " ".join(lines)


def test_rerun_hint_keeps_its_checks_command_whole_at_60_columns(tmp_path, monkeypatch):
    value = report([check("access", "pass"), check("serving", "pass"), check("correctness", "pass"),
                    check("first_output", "pass"), not_selected("json")],
                   selected=["access", "serving", "correctness", "first_output"])
    command = "--checks access,serving,correctness,first_output,<check id>"
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=60)
    lines = text.split("\n")
    assert any(command + "." in line for line in lines), lines
    assert not any(line.rstrip().endswith("--checks") for line in lines)
    path = tmp_path / "summary.md"
    write_summary_md(value, path, None)
    assert f"To add checks, rerun with `{command}`." in path.read_text()


def _journal_only_run(directory: Path, config: dict) -> Path:
    """A run folder whose writer died before report.json: its status (with the configuration) and journal."""
    import socket

    from giraffe.evidence import EvidenceWriter
    from tests.test_evidence import record

    directory.mkdir()
    writer = EvidenceWriter(directory, {"config": config}, run_id="pending")
    writer.record_finished(record().model_copy(update={"sent": True}))
    writer.close()
    with subprocess.Popen([sys.executable, "-c", "pass"]) as owner:
        owner.wait(timeout=5)
    (directory / ".web.json").write_text(json.dumps({
        "id": "pending", "state": "running", "owner_pid": owner.pid, "owner_host": socket.gethostname(),
        "started_at": "2026-01-01T00:00:00+00:00", "heartbeat_at": "2000-01-01T00:00:00Z", "config": config}))
    return directory


@pytest.mark.parametrize("output", ["--summary-md", "--junit", "--save-config", "run folder"])
@pytest.mark.parametrize("kind", ["--config file", "--manifest folder", "--manifest file", "--from folder",
                                  "--from folder recovered after the read", "--from file", "--baseline folder",
                                  "--baseline file"])
def test_a_run_never_writes_over_the_exact_file_it_read(tmp_path, monkeypatch, capsys, kind, output):
    """I1: the output check uses the paths the loaders opened, never resolved again. With recovery finishing
    between the read of a journal-only --from folder and the check (injected at that boundary), the status file
    read and the recovered report.json are both protected; nothing is written and the run never starts."""
    from giraffe import cli_parser
    from giraffe.cli import _report_for_render

    saved = report([check("access", "pass")], overall="pass")
    config = RunConfig(targets=[{"name": "local", "url": "http://127.0.0.1:9", "model": "fake-model"}],
                       checks=["access"]).model_dump(mode="json")
    saved.manifest = {"config": config}
    old = tmp_path / "old"
    old.mkdir()
    (old / "report.json").write_text(saved.model_dump_json())
    (old / ".web.json").write_text(json.dumps({"id": "old", "state": "completed", "config": config}))
    (tmp_path / "backup.json").write_text(saved.model_dump_json())
    (tmp_path / "run.json").write_text(json.dumps(config))
    pending = tmp_path / "pending"
    use_config = ["--config", str(tmp_path / "run.json")]
    source, targets = {
        "--config file": (use_config, [tmp_path / "run.json"]),
        "--manifest folder": (["--manifest", str(old)], [old / "report.json"]),
        "--manifest file": (["--manifest", str(tmp_path / "backup.json")], [tmp_path / "backup.json"]),
        "--from folder": (["--from", str(old)], [old / "report.json", old / ".web.json"]),
        "--from folder recovered after the read": (["--from", str(pending)], [pending / ".web.json", pending / "report.json"]),
        "--from file": (["--from", str(tmp_path / "backup.json")], [tmp_path / "backup.json"]),
        "--baseline folder": ([*use_config, "--baseline", str(old)], [old / "report.json"]),
        "--baseline file": ([*use_config, "--baseline", str(tmp_path / "backup.json")], [tmp_path / "backup.json"]),
    }[kind]
    if kind.endswith("after the read"):
        _journal_only_run(pending, config)
        read = cli_parser.saved_run_configuration

        def recovered_after_the_read(*args, **kwargs):
            value = read(*args, **kwargs)
            _report_for_render(pending)  # a real journal recovery finishes between the read and the check
            return value

        monkeypatch.setattr(cli_parser, "saved_run_configuration", recovered_after_the_read)
    for target in targets:
        if kind.endswith("after the read") and (pending / "report.json").exists():
            shutil.rmtree(pending)
            _journal_only_run(pending, config)
        if output == "run folder":
            flags = ["--output", str(target.parent)]
        else:
            flags = ["--output", str(tmp_path / "new"), output, str(target)]
        capsys.readouterr()
        read_files = [path for path in tmp_path.rglob("*") if path.is_file() and ".report.lock" not in path.name]

        def recovered(path):
            return path.parent == pending and path.name in {"report.json", ".web.json"}

        before = {path: path.read_bytes() for path in read_files}
        assert main(["run", *source, *flags]) == 4, (kind, output, target)
        err = capsys.readouterr().err
        if output == "run folder":
            assert "Output directory is not empty" in err, err
        else:
            assert f"{target} is " in err and "pass a different path" in err, err
        after = {path: path.read_bytes() for path in tmp_path.rglob("*")
                 if path.is_file() and ".report.lock" not in path.name}
        # Every file read is byte-identical; a recovered file is exactly what recovery saved.
        for path, content in before.items():
            if not recovered(path):
                assert after[path] == content, path
        if kind.endswith("after the read"):
            assert RunReport.model_validate_json((pending / "report.json").read_bytes()).run_id
            assert json.loads((pending / ".web.json").read_text())["state"] == "interrupted"
        assert not (tmp_path / "new").exists()  # the run never started


def test_model_placement_block_matches_the_run_page(monkeypatch, tmp_path):
    from tests.test_ui_report_additions import PLACEMENT_MEMORY, PLACEMENT_TEXT, PLACEMENTS
    from giraffe.summary_text import placement_memory, placement_text
    for name, expected in PLACEMENT_TEXT.items():
        assert placement_text(PLACEMENTS[name]) == expected
    for name, expected in PLACEMENT_MEMORY.items():
        assert placement_memory(PLACEMENTS[name]) == expected
    assert placement_text({**PLACEMENTS["cpu"], "collected_at": "2026-12-04T10:00:00+00:00"}) == (
        "CPU · ollama /api/ps · 2026-12-04 10:00 UTC")
    value = report([check("access", "pass")])
    value.observations["targets"] = {"local": {"deployment": {"model_placement": PLACEMENTS["cpu"]}}}
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=120)
    assert "Model placement\n  CPU · ollama /api/ps\n  Total allocation 4 GiB · GPU memory (VRAM) 0 MiB" in text
    markdown = tmp_path / "summary.md"
    write_summary_md(value, markdown, tmp_path / "report.json")
    assert "### Model placement\n\n- CPU · ollama /api/ps\n- Total allocation 4 GiB" in markdown.read_text()
    for engine in ("vllm", "sglang", "tgi", "lmdeploy", "tensorrt-llm"):  # sglang is the memory-only reading
        value.observations["targets"]["local"]["deployment"]["model_placement"] = PLACEMENTS[engine]
        text = render_summary(value, monkeypatch=monkeypatch, width=120)[0]
        # Long reasons wrap at the terminal width; the words and their order are what must match.
        assert f"Model placement {PLACEMENT_TEXT[engine]}" in " ".join(text.split())
        write_summary_md(value, markdown, tmp_path / "report.json")
        assert f"### Model placement\n\n- {PLACEMENT_TEXT[engine]}" in markdown.read_text()
    value.observations["targets"]["local"]["deployment"]["model_placement"] = PLACEMENTS["disabled"]
    assert "Model placement" not in render_summary(value, monkeypatch=monkeypatch)[0]


def test_baseline_section_shows_host_memory_like_the_comparison_page(monkeypatch, tmp_path):
    from giraffe.ci_output import write_summary_md
    from giraffe.summary_text import host_memory_comparison_lines
    from tests.test_ui_report_additions import (HOST_MEMORY_COMPARISON, HOST_MEMORY_COMPARISON_LINES,
                                                HOST_MEMORY_OVERLAP_SOURCE_LINES, HOST_MEMORY_UNMEASURED,
                                                HOST_MEMORY_UNMEASURED_LINES)
    current = HOST_MEMORY_COMPARISON["current"]
    overlapped = {**HOST_MEMORY_COMPARISON, "current": {**current, "window": {**current["window"], "overlapping_targets": True}}}
    assert host_memory_comparison_lines(overlapped)[-2:] == HOST_MEMORY_OVERLAP_SOURCE_LINES
    value = baseline_regression_report()
    value.baseline["targets"][0].pop("configuration_diff")
    value.baseline["targets"][0]["host_memory"] = HOST_MEMORY_COMPARISON
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=120)
    section = text.split("Baseline comparison vs before\n")[1].split("\n\n")[0]
    # Long lines wrap at the terminal width; the words and their order are what must match.
    assert " ".join(HOST_MEMORY_COMPARISON_LINES) in " ".join(section.split())
    assert f"\n    {HOST_MEMORY_COMPARISON_LINES[0][:40]}" in section
    markdown = tmp_path / "summary.md"
    write_summary_md(value, markdown, tmp_path / "report.json")
    assert all(line in markdown.read_text() for line in HOST_MEMORY_COMPARISON_LINES)
    value.baseline["targets"][0]["host_memory"] = HOST_MEMORY_UNMEASURED
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=120)
    assert HOST_MEMORY_UNMEASURED_LINES[0] in " ".join(text.split())
    assert f"    {HOST_MEMORY_UNMEASURED_LINES[0][:40]}" in text


def test_baseline_section_shows_both_placements_like_the_comparison_page(monkeypatch):
    from tests.test_ui_report_additions import PLACEMENT_COMPARISON, PLACEMENT_COMPARISON_LINES
    value = baseline_regression_report()
    value.baseline["targets"][0]["placement"] = PLACEMENT_COMPARISON
    text, _ = render_summary(value, monkeypatch=monkeypatch, width=120)
    section = text.split("Baseline comparison vs before\n")[1].split("\n\n")[0]
    assert "\n".join(f"    {line}" for line in PLACEMENT_COMPARISON_LINES) in section
    value.baseline["targets"][0]["placement"] = None
    assert "model placement" not in render_summary(value, monkeypatch=monkeypatch)[0]
