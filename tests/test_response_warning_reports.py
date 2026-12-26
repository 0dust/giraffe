"""Response warnings stay separate from completion outcomes and token accounting."""

from giraffe.ci_output import write_summary_md
from giraffe.fixtures import score_response
from giraffe.models import RequestSpec, RunReport
from giraffe.run_wire import api_report
from tests.summary_fixtures import render_summary
from tests.test_fixtures import record as scoring_record
from tests.test_performance import LOAD_COHORT, load_record, point, record, report, staged, summary


def test_load_stage_warning_counts_include_drain_and_count_each_request_once():
    value = staged([
        # C1's warned reply completes when C2 starts, but still belongs to C1 alone.
        load_record("both", end=2000, response_warnings=["repeated_tail", "excessive_whitespace"],
                    finish_reason="stop", output_tokens=40),
        load_record("ordinary", start=2000, end=3500, level=2, finish_reason="stop", output_tokens=10),
        load_record("cap", start=2100, end=4000, level=2, response_warnings=["repeated_tail"],
                    finish_reason="length", output_tokens=50),
    ], [
        dict(stage_id=point(1), check_id="load", kind="concurrency", start_ms=0, end_ms=1000, intended_concurrency=1),
        dict(stage_id=point(1) + ".drain", check_id="load", kind="drain",
             start_ms=1000, end_ms=2000, intended_concurrency=0),
        dict(stage_id=point(2), check_id="load", kind="concurrency", start_ms=2000, end_ms=3000, intended_concurrency=2),
        dict(stage_id=point(2) + ".drain", check_id="load", kind="drain",
             start_ms=3000, end_ms=4000, intended_concurrency=0),
    ])

    first, second = [window for window in value.performance["targets"][0]["windows"] if window["kind"] == "stage"]
    assert (first["id"], first["end_ms"], first["completion_count"]) == (f"stage:0:{LOAD_COHORT}", 2000, 1)
    assert (second["id"], second["end_ms"], second["completion_count"]) == (f"stage:2:{LOAD_COHORT}", 4000, 2)
    assert summary(value, window=first["id"])["metrics"]["response_warnings"]["value"] == 1
    assert summary(value, window=second["id"])["metrics"]["response_warnings"]["value"] == 1

    full = summary(value)
    metrics = full["metrics"]
    assert metrics["response_warnings"]["value"] == 2
    assert metrics["response_warnings"] in full["sections"]["outcomes"]
    assert metrics["output_throughput"]["value"] == 25
    assert metrics["length_capped"]["value"] == 1
    assert metrics["normal_finish"]["value"] == 2
    assert metrics["unscored"]["value"] == 3


def test_summary_counts_requests_across_the_run_without_listing_every_reply():
    value = report([record(f"warning-id-{i}", response_warnings=["repeated_tail", "excessive_whitespace"])
                    for i in range(50)])
    text = " ".join(render_summary(value)[0].split())
    assert "Response warnings · 50 requests" in text
    assert "repeated text" in text and "excessive whitespace" in text
    assert "A reply that repeated text until the output cap can count as a wrong answer." in text
    assert "do not affect scores" not in text
    assert "response_warnings" in text
    assert "warning-id-" not in text


def test_report_counts_a_shared_response_with_both_warnings_once():
    spec = RequestSpec(fixture_id="short", scenario="warm", check_ids=["serving", "first_output"],
                       messages=[{"role": "user", "content": "Describe Canada."}], scorer="none")
    flagged = score_response(spec, scoring_record(
        spec, "Ottawa.\n" * 36 + "\n" * 40, id="flagged", target="t", finish_reason="stop"))
    control = score_response(spec, scoring_record(
        spec, "".join(f"| City {i} | Canada |\n" for i in range(36)),
        id="control", target="t", finish_reason="stop"))
    value = report([flagged, control])

    payload = api_report(value)
    assert payload["response_warning_summary"] == {
        "count": 1, "observed": ["excessive_whitespace", "repeated_tail"],
    }
    assert payload["requests"][0]["check_ids"] == ["serving", "first_output"]
    assert payload["requests"][0]["response_warnings"] == ["repeated_tail", "excessive_whitespace"]
    assert "response_warnings" not in payload["requests"][1]
    assert all("output" not in row for row in payload["requests"])
    text = " ".join(render_summary(value)[0].split())
    assert "Response warnings · 1 request" in text
    assert "The reply ended with repeated text and excessive whitespace." in text


def test_summary_names_only_observed_warning(tmp_path):
    value = report([record(response_warnings=["excessive_whitespace"])])
    path = tmp_path / "summary.md"
    write_summary_md(value, path)
    for rendered in (render_summary(value)[0], path.read_text(encoding="utf-8")):
        text = " ".join(rendered.split())
        assert "Response warnings · 1 request" in text
        assert "The reply ended with excessive whitespace." in text
        assert "repeated text" not in text
        assert "These warnings do not affect scores." in text


def test_legacy_report_without_warning_evidence_makes_no_claim():
    saved = report([record()]).model_dump(exclude={"performance"})
    assert "response_warnings" not in saved["requests"][0]
    legacy = RunReport.model_validate(saved)
    assert "response_warnings" not in summary(legacy)["metrics"]
    payload = api_report(legacy)
    assert "response_warnings" not in payload["requests"][0]
    assert "response_warning_summary" not in payload
    assert "Response warnings" not in render_summary(legacy)[0]
