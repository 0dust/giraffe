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
from tests.test_prefill import LLAMACPP, OLLAMA, check, plan, runs, terminal_lines
from tests.test_prefill_comparison import fail_show_after_traffic, set_prefill_nonces
from tests.test_prefill_execution import run_prefill_context_rejection
from tests.test_report_export import rendered_text
from tests.test_ux_results import run_render_checks

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.mark.realtime(reason="mounts browser and portable report views in Node")
@pytest.mark.parametrize("source", [None, "llamacpp.metrics", ["llamacpp.timings"]])
def test_saved_prefill_source_withholds_only_the_affected_rate(monkeypatch, tmp_path, source):
    set_prefill_nonces(monkeypatch, 6)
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
    assert any(line.startswith(f"Unique prompt · 1,024 tokens: Unavailable · {reason} · 3 of 3 samples · first answer") for _, line in lines)
    assert any(line.startswith("Cold · 2,048 tokens: 20,000 tok/s median") for _, line in lines)
    assert (1, "First answer over 3 unique prompts; 3 confirmed by cache counts.") in lines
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
assert.match(html, /<td>1,024 tokens<\/td><td>Unique prompt<\/td><td>Unavailable/);
assert.match(html, /<td>2,048 tokens<\/td><td>Cold<\/td><td>20,000 tok\/s median/);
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
    assert "prefill_build_sha256" not in page_html
    assert "20,000 tok/s" in page
    assert "12,345 tok/s" not in page
    assert report.model_dump_json() == saved


@pytest.mark.parametrize("missing", ["conditions", "cache_hit", "definition", "lengths"])
def test_incomplete_prefill_payload_still_renders(monkeypatch, missing):
    set_prefill_nonces(monkeypatch, 6)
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
    assert len(evidence["lengths"]) == 2
    first = evidence["lengths"][0]["conditions"]
    condition = "cache_hit" if missing == "cache_hit" else "cold"
    assert first[condition]["state"] == "unavailable"
    assert "Rerun the check." in first[condition]["reason"]
    assert any("Cold · 2,048 tokens: 20,000 tok/s" in line for _, line in lines) == (
        missing not in {"definition", "lengths"})
    assert report.model_dump_json() == saved


@pytest.mark.parametrize("change", ["missing", "duplicate"])
def test_saved_prefill_lengths_follow_configuration(monkeypatch, change):
    set_prefill_nonces(monkeypatch, 6)
    (report,) = runs(monkeypatch, plan())
    saved_check = check(report, "prefill")
    entries = saved_check.metrics["prefill"]["lengths"]
    if change == "missing":
        entries.pop()
    else:
        entries.append(entries[1])
    saved = report.model_dump_json()
    report = RunReport.model_validate_json(saved)

    summary = build_run_summary(report)
    finding = next(row.finding for row in summary.checks if row.id == "prefill")
    _, lines = terminal_lines(report)
    wire = next(row for row in api_report(report)["checks"] if row["id"] == "prefill")
    entries = wire["metrics"]["prefill"]["lengths"]
    assert [entry["requested_input_tokens"] for entry in entries] == [1024, 2048]
    assert entries[0]["conditions"]["cold"]["state"] == "measured"
    assert all(row["state"] == "unavailable" for row in entries[1]["conditions"].values())
    assert "2,048 tokens: unavailable" in finding
    assert wire["summary"] == finding
    assert wire["status"] == saved_check.status
    assert any("Unique prompt · 2,048 tokens: Unavailable" in line for _, line in lines)
    assert report.model_dump_json() == saved


@pytest.mark.parametrize("partial", [False, True])
def test_saved_prefill_conflicting_counts_withhold_only_affected_rate(monkeypatch, partial):
    set_prefill_nonces(monkeypatch, 6)
    (report,) = runs(monkeypatch, plan())
    check(report, "prefill").metrics["prefill"]["lengths"][0]["conditions"]["cold"].update(
        processed_tokens_median=1, cached_tokens_median=1053)
    if partial:
        report.requests = [row for row in report.requests if row.workload.get("prefill_length") != 1024]
    report = RunReport.model_validate_json(report.model_dump_json())

    wire = next(row["metrics"]["prefill"] for row in api_report(report)["checks"] if row["id"] == "prefill")
    first, second = [row["conditions"]["cold"] for row in wire["lengths"]]
    assert first["state"] == "unavailable"
    assert "inconsistent" in first["reason"]
    assert "median_tokens_per_second" not in first
    assert second["state"] == "measured"


@pytest.mark.parametrize("change", [
    {"first_output_median_ms": 9999.0}, {"first_output_n": 1}, {"first_output_verified_n": 0},
])
def test_saved_prefill_withholds_only_contradictory_first_answer(monkeypatch, change):
    set_prefill_nonces(monkeypatch, 6)
    (report,) = runs(monkeypatch, plan())
    conditions = check(report, "prefill").metrics["prefill"]["lengths"][0]["conditions"]
    conditions["cold"].update(change, first_output_text="Unsupported cache claim.")
    conditions["cache_hit"]["first_output_text"] = "Unsupported cache claim."
    restored = RunReport.model_validate_json(report.model_dump_json())

    wire = next(row["metrics"]["prefill"] for row in api_report(restored)["checks"] if row["id"] == "prefill")
    cold, cache_hit = (wire["lengths"][0]["conditions"][key] for key in ("cold", "cache_hit"))
    assert cold["state"] == "measured"
    assert cold["median_tokens_per_second"] == pytest.approx(20_000)
    assert "first_output_median_ms" not in cold and "first_output_n" not in cold
    assert not cold.get("first_output_text")
    assert cache_hit["first_output_median_ms"] == conditions["cache_hit"]["first_output_median_ms"]
    assert cache_hit["first_output_text"] == "First answer over 1 exact repeats; 1 confirmed by cache counts."

    _, lines = terminal_lines(restored)
    assert any("Cold · 1,024 tokens: 20,000 tok/s" in line and "first answer" not in line for _, line in lines)
    assert any("Cold · 2,048 tokens: 20,000 tok/s" in line and "first answer" in line for _, line in lines)
    assert all("Unsupported cache claim." not in line and "9,999 ms" not in line for _, line in lines)


@pytest.mark.parametrize("change", [
    {"n": 0}, {"n": 4}, {"n": 1.5}, {"n": True}, {"planned": None}, {"median_tokens_per_second": 0},
])
def test_invalid_saved_prefill_rate_preserves_first_answer_and_sibling(monkeypatch, change):
    set_prefill_nonces(monkeypatch, 6)
    (report,) = runs(monkeypatch, plan())
    prefill = check(report, "prefill").metrics["prefill"]
    cold = prefill["lengths"][0]["conditions"]["cold"]
    first = cold["first_output_median_ms"]
    cold.update(change)
    report = RunReport.model_validate_json(report.model_dump_json())

    _, lines = terminal_lines(report)
    assert any(line.startswith("Unique prompt · 1,024 tokens: Unavailable") and "first answer" in line for _, line in lines)
    assert any(line.startswith("Cold · 2,048 tokens: 20,000 tok/s") for _, line in lines)
    wire = next(row["metrics"]["prefill"] for row in api_report(report)["checks"] if row["id"] == "prefill")
    displayed = wire["lengths"][0]["conditions"]["cold"]
    assert displayed["state"] == "unavailable"
    assert "median_tokens_per_second" not in displayed
    assert displayed["first_output_median_ms"] == first
    assert wire["lengths"][1]["conditions"]["cold"]["state"] == "measured"


@pytest.mark.parametrize("thresholds", [None, {}, {"cold_max_cached_fraction": .5, "cache_hit_min_cached_fraction": .5}])
def test_saved_prefill_definition_requires_matching_thresholds(monkeypatch, thresholds):
    set_prefill_nonces(monkeypatch, 6)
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


def test_partial_prefill_measurement_survives_saved_response_retention(monkeypatch, tmp_path):
    set_prefill_nonces(monkeypatch)
    report, _ = run_prefill_context_rejection(monkeypatch, reject_request=2)
    report.manifest["config"]["retention"] = "none"
    write_report(report, tmp_path)
    restored = RunReport.model_validate_json((tmp_path / "report.json").read_text())

    display = next(row for row in api_report(restored)["checks"] if row["id"] == "prefill")
    conditions = display["metrics"]["prefill"]["lengths"][0]["conditions"]
    assert display["status"] == "inconclusive"
    assert conditions["cold"]["state"] == "measured"
    assert conditions["cold"]["n"] == 1 and conditions["cold"]["planned"] == 5
    assert conditions["cache_hit"]["state"] == "unavailable"
    assert conditions["cache_hit"]["label"] == "Exact repeat"
    assert "The server rejected a prompt for context length" in display["summary"]


@pytest.mark.realtime(reason="renders matched and withheld rates from the standalone report in Node")
@pytest.mark.parametrize("include_first_answer", [False, True])
def test_saved_baseline_renders_matched_rates_and_withheld_sibling(monkeypatch, tmp_path, include_first_answer):
    set_prefill_nonces(monkeypatch)
    options = {"checks": ["prefill", "first_output"] if include_first_answer else ["prefill"], "samples": 5}
    baseline, current = runs(monkeypatch, plan(**options), plan(timings={**LLAMACPP, "ms_per_token": .1}, **options))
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


@pytest.mark.realtime(reason="renders the Ollama results and comparison from the standalone report in Node")
@pytest.mark.parametrize(("discovery", "show_fails", "version"), [
    ("ollama", False, "0.40.17"), ("ollama", True, None), ("none", False, None),
], ids=["reported", "end-read-failed", "no-discovery"])
def test_ollama_source_and_version_are_visible_everywhere(monkeypatch, tmp_path, discovery, show_fails, version):
    set_prefill_nonces(monkeypatch, 6)
    if show_fails:
        fail_show_after_traffic(monkeypatch)
    options = {"timings": {**OLLAMA, "version": "0.40.17"}, "settings": {"input_tokens": [1024]}, "stream": True,
               "target": {"deployment": {"discovery": discovery}}}
    baseline, current = runs(monkeypatch, plan(**options), plan(**options))
    write_report(compare_baseline(current, baseline), tmp_path)
    restored = RunReport.model_validate_json((tmp_path / "report.json").read_text())
    source = f"Ollama {version} timings · per request" if version else "Ollama timings · per request"
    reason = "Ollama version not reported or changed during the run (3)"

    _, lines = terminal_lines(restored)
    assert sum(source in line for _, line in lines) == 2
    assert (1, "Ollama reports whole milliseconds, so this rate may be overstated by up to about 25%.") in lines
    summary = build_run_summary(restored)
    _, compared = extra_section(summary, next(section for section in summary.sections if section.kind == "baseline"))
    assert ((2, reason) in compared) is (version is None)

    display = next(row for row in api_report(restored)["checks"] if row["id"] == "prefill")
    measured = display["metrics"]["prefill"]["lengths"][0]["conditions"].values()
    assert [row.get("engine_version") for row in measured] == [version] * 2
    run_render_checks(r"""
const savedCheck = %s, html = renderCheck(savedCheck, report([savedCheck]));
assert.equal(html.split(%s).length, 3);
""" % (json.dumps(display), json.dumps(source)))
    assert write_report_html(tmp_path).status == WRITTEN
    assert source in rendered_text(tmp_path)
    comparison = rendered_text(tmp_path, hash="#results/comparison", selector="#main", checks=False)
    assert (reason in comparison) is (version is None)
