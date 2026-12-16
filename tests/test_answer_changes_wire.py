"""Baseline answer changes stay complete on disk and compact on the browser wire."""

import json
from copy import deepcopy

from giraffe.answer_changes import CATEGORIES, CHANGED, METHOD, REASONS
from giraffe.cli_parser import load_report
from giraffe.report_export import export_payload
from giraffe.reporting import compare_baseline, write_report
from giraffe.run_wire import api_report
from tests.test_answer_changes import five_of_six
from tests.test_reporting import make_report


def _request_id(index):
    return f"{index:032x}"


def _comparison(value):
    target, = value["baseline"]["targets"]
    return target["answer_changes"]


def test_answer_changes_survive_retention_and_project_the_same_way_in_portable_html(tmp_path):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    compared = compare_baseline(current, baseline)
    saved = load_report(write_report(compared, tmp_path))
    recorded = _comparison({"baseline": saved.baseline})
    assert all(not request.output for request in saved.requests)
    assert recorded == _comparison({"baseline": compared.baseline})
    original, = recorded["changes"]["correct_to_incorrect"]
    assert original["fixture_id"] == "arithmetic-v1"
    assert original["baseline"] == {"request_id": "baseline-1", "outcome": "correct", "score": True}
    assert "Private" not in json.dumps(recorded)

    wire = api_report(saved)
    exported = export_payload(saved, tmp_path, source_sha256="a" * 64)["detail"]["report"]
    changes = _comparison(wire)
    assert changes == _comparison(exported)
    assert changes["method"] == METHOD
    assert changes["counts"] == recorded["counts"]
    assert changes["scorable"] == recorded["scorable"]
    assert changes["unmatched"] == recorded["unmatched"]
    assert changes["changes"] == {
        "correct_to_incorrect": [{"baseline_id": "baseline-1", "current_id": "current-1", "repeats": 1}],
        "incorrect_to_correct": [{"baseline_id": "baseline-0", "current_id": "current-0", "repeats": 1}],
    }
    assert wire["comparison_summary"]["answer_changes"] == exported["comparison_summary"]["answer_changes"]


def _changes(rows):
    counts = dict.fromkeys(CATEGORIES, 0)
    counts["correct_to_incorrect"] = len(rows)
    sides = {"baseline": 0, "current": 0}
    return {"counts": counts, "scorable": dict.fromkeys(sides, len(rows)),
            "unmatched": {**sides, "reasons": {reason: dict(sides) for reason in REASONS}},
            "changes": dict(zip(CHANGED, (rows, []))), "method": METHOD}


def _row(current_id, baseline_id, **fields):
    return {"current": {"request_id": current_id, "score": False},
            "baseline": {"request_id": baseline_id, "score": True}, "repeats": 1, **fields}


def _wire_report(report, changes):
    report.baseline = {"status": "pass", "targets": [{"target": "local", "answer_changes": changes}]}
    return api_report(report)


def test_five_thousand_changes_keep_all_links_without_repeating_request_details():
    report = make_report("current", count=1)
    template, = report.requests
    request_ids = [_request_id(i) for i in range(5000)]
    report.requests = [template.model_copy(update={"id": rid}) for rid in request_ids]
    original_rows = [_row(rid, _request_id(index + 5000), fixture_id="arithmetic-v1", scenario="warm")
                     for index, rid in enumerate(request_ids)]
    wire = _wire_report(report, _changes(original_rows))
    rows = _comparison(wire)["changes"]["correct_to_incorrect"]
    assert len(rows) == 5000
    assert rows == [{"baseline_id": _request_id(index + 5000), "current_id": rid, "repeats": 1}
                    for index, rid in enumerate(request_ids)]
    assert request_ids == [request["id"] for request in wire["requests"]]
    assert len(json.dumps(rows, separators=(",", ":"))) < 560_000


def test_saved_answer_changes_whitelist_fields_and_never_duplicate_current_links():
    report = make_report("current", count=1)
    request, = report.requests
    request.id = _request_id(1)
    private = "secret from saved comparison"
    valid = _row(request.id, _request_id(101), question=private)
    valid["current"]["score_message"] = private
    value = _changes([
        _row(request.id, private),
        _row(_request_id(2), _request_id(102)),
        {**valid, "repeats": private},
        valid,
        deepcopy(valid),
    ])
    value["changes"]["incorrect_to_correct"] = [deepcopy(valid)]
    value["counts"]["incorrect_to_correct"] = 1
    value["counts"]["unexpected"] = value["scorable"]["unexpected"] = value["unexpected"] = private
    value["unmatched"]["reasons"]["unexpected"] = value["unmatched"]["unexpected"] = private
    value["unmatched"]["reasons"][REASONS[0]]["unexpected"] = private
    value["changes"]["unexpected"] = [private]
    value["method"] = private
    wire = _wire_report(report, value)
    result = _comparison(wire)
    assert result["changes"] == {"correct_to_incorrect": [
        {"baseline_id": _request_id(101), "current_id": request.id, "repeats": 1},
    ], "incorrect_to_correct": []}
    assert "method" not in result
    summary = wire["comparison_summary"]["answer_changes"]
    assert summary["counts"] == result["counts"]
    assert private not in json.dumps(wire)

    value["counts"]["correct_to_incorrect"] = private
    wire = _wire_report(report, value)
    assert "answer_changes" not in wire["baseline"]["targets"][0]
    assert "answer_changes" not in wire["comparison_summary"]
    assert private not in json.dumps(wire)


def test_incomplete_answer_change_counts_omit_both_section_and_summary_link():
    report = make_report("current", count=1)
    request, = report.requests
    value = _changes([_row(request.id, "baseline-1")])
    del value["scorable"]
    wire = _wire_report(report, value)
    assert "answer_changes" not in wire["baseline"]["targets"][0]
    assert "answer_changes" not in wire["comparison_summary"]
