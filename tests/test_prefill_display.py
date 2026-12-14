"""The terminal, web and portable report show the same qualified prefill evidence."""

import hashlib
import json

import pytest

from giraffe.models import RunReport
from giraffe.report_export import render_report_html
from giraffe.reporting import compare_baseline
from giraffe.run_wire import api_report
from giraffe.summary_model import build_run_summary
from giraffe.summary_text import extra_section
from tests.test_prefill import check, plan, runs, terminal_lines
from tests.test_report_export import rendered_text
from tests.test_ux_results import run_render_checks

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.mark.realtime(reason="mounts browser and portable report views in Node")
@pytest.mark.parametrize("source", [None, "llamacpp.metrics"])
def test_saved_prefill_source_withholds_only_the_affected_rate(monkeypatch, tmp_path, source):
    (report,) = runs(monkeypatch, plan())
    saved_check = check(report, "prefill")
    interrupted = "The server rejected a prompt for context length before the check finished."
    if source is not None:
        saved_check.summary += f" · {interrupted}"
    cold = saved_check.metrics["prefill"]["lengths"][0]["conditions"]["cold"]
    if source is None:
        del cold["source"]
    else:
        cold["source"] = source
    cold["median_tokens_per_second"] = 12345.0
    saved = report.model_dump_json()
    report = RunReport.model_validate_json(saved)

    reason = "The saved prefill measurement source is missing or incompatible. Rerun the check."
    _, lines = terminal_lines(report)
    assert any(line.startswith(f"Cold · 1,024 tokens: Unavailable · {reason} · first answer") for _, line in lines)
    assert any(line.startswith("Cold · 2,048 tokens: 20,000 tok/s median") for _, line in lines)
    finding = next(row.finding for row in build_run_summary(report).checks if row.id == "prefill")
    assert f"1,024 tokens: unavailable ({reason}) · 2,048 tokens: measured" in finding
    if source is not None:
        assert finding.endswith(interrupted)
    wire = api_report(report)
    display = next(row for row in wire["checks"] if row["id"] == "prefill")
    assert display["summary"] == finding
    assert display["status"] == saved_check.status
    run_render_checks(r"""
const savedCheck = %s, html = renderCheck(savedCheck, report([savedCheck]));
assert.match(html, /<td>1,024 tokens<\/td><td>Cold<\/td><td>Unavailable/);
assert.match(html, /<td>2,048 tokens<\/td><td>Cold<\/td><td>20,000 tok\/s/);
assert.ok(html.includes(%s));
assert.ok(!html.includes('12,345 tok/s'));
""" % (json.dumps(display), json.dumps(reason)))

    source_path = tmp_path / "saved.json"
    source_path.write_text(saved)
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    page_html = render_report_html(report, tmp_path, source_sha256=digest, report_path=source_path)
    (tmp_path / "report.html").write_text(page_html)
    page = rendered_text(tmp_path)
    assert finding in page
    assert "20,000 tok/s" in page
    assert "12,345 tok/s" not in page
    assert report.model_dump_json() == saved


def test_terminal_baseline_shows_missing_length_reason_and_known_counts(monkeypatch):
    baseline, current = runs(monkeypatch, plan(), plan())
    check(baseline, "prefill").metrics["prefill"]["lengths"].pop()
    result = compare_baseline(current, baseline)
    summary = build_run_summary(result)
    section = next(section for section in summary.sections if section.kind == "baseline")
    _, lines = extra_section(summary, section)
    assert any("2,048 tokens" in line and "Inconclusive" in line for _, line in lines)
    assert any(depth == 1 and "rerun" in line.casefold() for depth, line in lines)
    assert any("Baseline n=3 · Current n=3" in line for _, line in lines)
