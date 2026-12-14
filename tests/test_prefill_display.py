"""The terminal, web and portable report show the same qualified prefill evidence."""

import hashlib
import json

import pytest

from giraffe.models import RunReport
from giraffe.report_export import render_report_html
from giraffe.report_html import WRITTEN, write_report_html
from giraffe.reporting import compare_baseline, write_report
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
        saved_check.metrics["prefill"]["note"] = interrupted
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
    assert any(line.startswith(f"Cold · 1,024 tokens: Unavailable · {reason} · 3 of 3 samples · first answer") for _, line in lines)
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


@pytest.mark.parametrize("missing", ["conditions", "cache_hit", "definition", "lengths"])
def test_incomplete_prefill_payload_still_renders(monkeypatch, missing):
    (report,) = runs(monkeypatch, plan())
    prefill = check(report, "prefill").metrics["prefill"]
    if missing in ("definition", "lengths"):
        prefill.pop(missing)
    elif missing == "conditions":
        prefill["lengths"][0].pop("conditions")
    else:
        prefill["lengths"][0]["conditions"].pop("cache_hit")
    saved = report.model_dump_json()
    report = RunReport.model_validate_json(saved)

    _, lines = terminal_lines(report)
    evidence = next(row["metrics"]["prefill"] for row in api_report(report)["checks"] if row["id"] == "prefill")
    if missing == "lengths":
        assert not evidence["lengths"]
        assert "Rerun the check." in lines[0][1]
    else:
        assert len(evidence["lengths"]) == 2
        first = evidence["lengths"][0]["conditions"]
        condition = "cache_hit" if missing == "cache_hit" else "cold"
        assert first[condition]["state"] == "unavailable"
        assert "Rerun the check." in first[condition]["reason"]
        assert any("Cold · 2,048 tokens: 20,000 tok/s" in line for _, line in lines) == (missing != "definition")
    assert report.model_dump_json() == saved


@pytest.mark.parametrize("change", [
    {"n": 0}, {"n": 4}, {"n": 1.5}, {"n": True}, {"planned": None}, {"median_tokens_per_second": 0},
])
def test_invalid_saved_prefill_rate_preserves_first_answer_and_sibling(monkeypatch, change):
    (report,) = runs(monkeypatch, plan())
    prefill = check(report, "prefill").metrics["prefill"]
    cold = prefill["lengths"][0]["conditions"]["cold"]
    first = cold["first_output_median_ms"]
    cold.update(change)
    report = RunReport.model_validate_json(report.model_dump_json())

    _, lines = terminal_lines(report)
    assert any(line.startswith("Cold · 1,024 tokens: Unavailable") and "first answer" in line for _, line in lines)
    assert any(line.startswith("Cold · 2,048 tokens: 20,000 tok/s") for _, line in lines)
    wire = next(row["metrics"]["prefill"] for row in api_report(report)["checks"] if row["id"] == "prefill")
    displayed = wire["lengths"][0]["conditions"]["cold"]
    assert displayed["state"] == "unavailable"
    assert "median_tokens_per_second" not in displayed
    assert displayed["first_output_median_ms"] == first
    assert wire["lengths"][1]["conditions"]["cold"]["state"] == "measured"


@pytest.mark.parametrize("thresholds", [None, {}, {"cold_max_cached_fraction": .5, "cache_hit_min_cached_fraction": .5}])
def test_saved_prefill_definition_requires_matching_thresholds(monkeypatch, thresholds):
    (report,) = runs(monkeypatch, plan())
    prefill = check(report, "prefill").metrics["prefill"]
    prefill["definition"]["thresholds"] = thresholds
    report = RunReport.model_validate_json(report.model_dump_json())

    wire = next(row["metrics"]["prefill"] for row in api_report(report)["checks"] if row["id"] == "prefill")
    for length in wire["lengths"]:
        assert all(row["state"] == "unavailable" for row in length["conditions"].values())
        assert length["conditions"]["cold"]["first_output_n"] > 0
    _, lines = terminal_lines(report)
    assert all("20,000 tok/s" not in line for _, line in lines)
    assert sum("definition is missing or incompatible" in line and "first answer" in line for _, line in lines) == 4


@pytest.mark.realtime(reason="renders matched and withheld rates from the standalone report in Node")
@pytest.mark.parametrize("include_first_answer", [False, True])
def test_saved_baseline_renders_matched_rates_and_withheld_sibling(monkeypatch, tmp_path, include_first_answer):
    options = {"checks": ["prefill", "first_output"] if include_first_answer else ["prefill"], "samples": 5}
    baseline, current = runs(monkeypatch, plan(**options), plan(timings={"ms_per_token": .1}, **options))
    check(baseline, "prefill").metrics["prefill"]["lengths"].pop()
    compared = compare_baseline(current, baseline)
    write_report(compared, tmp_path)
    restored = RunReport.model_validate_json((tmp_path / "report.json").read_text())

    summary = build_run_summary(restored)
    section = next(section for section in summary.sections if section.kind == "baseline")
    _, lines = extra_section(summary, section)
    assert any("1,024 tokens · 3 of 3 matched: 20,000 tok/s → 10,000 tok/s (-10,000 tok/s)" in line
               for _, line in lines)
    assert any("2,048 tokens · 0 of 3 matched: Comparison unavailable" in line for _, line in lines)
    assert (2, "Saved prefill evidence is inconsistent (3)") in lines
    assert all(row["check"] != "prefill" for row in section.data["summary"]["rows"])
    target = api_report(restored)["baseline"]["targets"][0]
    assert bool(target.get("request_timings")) is include_first_answer
    assert len(target["prefill_rates"]) == 2

    assert write_report_html(tmp_path).status == WRITTEN
    page = rendered_text(tmp_path, hash="#results/comparison", selector="#main", checks=False)
    assert ("Matched request timings" in page) is include_first_answer
    assert "Nothing comparable between the runs" not in page
    if not include_first_answer:
        diagnostic = "No pass/fail metrics were comparable. Prompt processing rates are reported separately."
        assert any(diagnostic in line for _, line in lines)
        assert diagnostic in page
    assert "Matched prompt processing rates" in page
    assert "20,000 tok/s → 10,000 tok/s (-10,000 tok/s)" in page
    assert "Saved prefill evidence is inconsistent (3)" in page
