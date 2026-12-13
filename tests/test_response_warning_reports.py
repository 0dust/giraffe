"""Response warnings stay separate from completion outcomes and token accounting."""

from giraffe.ci_output import write_summary_md
from giraffe.fixtures import score_response
from giraffe.models import RequestSpec, RunReport
from giraffe.run_wire import api_report
from tests.summary_fixtures import render_summary
from tests.test_fixtures import record as scoring_record
from tests.test_performance import record, report, summary


def test_warning_counts_follow_completion_windows_and_count_each_request_once():
    value = report([
        record("both", end=400, response_warnings=["repeated_tail", "excessive_whitespace"],
               finish_reason="stop", output_tokens=40),
        record("cap", end=500, response_warnings=["repeated_tail"], finish_reason="length", output_tokens=50),
        record("ordinary", start=500, end=1000, finish_reason="stop", output_tokens=10),
    ], observations={"targets": {"t": {"schedule_transitions": [
        {"stage_id": "send", "kind": "concurrency", "start_ms": 0, "end_ms": 500, "intended_concurrency": 2},
        {"stage_id": "drain", "kind": "drain", "start_ms": 500, "end_ms": 1000, "intended_concurrency": 0},
    ]}}})
    full = summary(value)
    metrics = full["metrics"]
    assert metrics["response_warnings"]["value"] == 2
    assert metrics["response_warnings"] in full["sections"]["outcomes"]
    for stage in (0, 1):
        window = summary(value, window=f"stage:{stage}:generation")
        assert window["metrics"]["response_warnings"]["value"] == 1
    assert metrics["output_throughput"]["value"] == 100
    assert metrics["length_capped"]["value"] == 1
    assert metrics["normal_finish"]["value"] == 2
    assert metrics["unscored"]["value"] == 3


def test_summary_counts_requests_across_the_run_without_listing_every_reply():
    value = report([record(f"warning-id-{i}", response_warnings=["repeated_tail", "excessive_whitespace"])
                    for i in range(50)])
    text = " ".join(render_summary(value)[0].split())
    assert "Response warnings · 50 requests" in text
    assert "repeated text" in text and "excessive whitespace" in text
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


def test_legacy_report_without_warning_evidence_makes_no_claim():
    saved = report([record()]).model_dump(exclude={"performance"})
    assert "response_warnings" not in saved["requests"][0]
    legacy = RunReport.model_validate(saved)
    assert "response_warnings" not in summary(legacy)["metrics"]
    payload = api_report(legacy)
    assert "response_warnings" not in payload["requests"][0]
    assert "response_warning_summary" not in payload
    assert "Response warnings" not in render_summary(legacy)[0]
