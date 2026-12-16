"""Baseline answer changes stay complete on disk and compact on the browser wire."""

import json
from copy import deepcopy

import pytest

from giraffe.answer_changes import CATEGORIES, CHANGED, METHOD, REASONS
from giraffe.cli_parser import load_report
from giraffe.report_export import export_payload
from giraffe.reporting import compare_baseline, comparison_summary, write_report
from giraffe.run_wire import api_report
from tests.test_answer_changes import answer, five_of_six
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


def test_inconsistent_saved_answer_change_counts_omit_detail_and_summary(tmp_path):
    compared = compare_baseline(five_of_six("current", 1), five_of_six("baseline", 0))
    changes = _comparison({"baseline": compared.baseline})
    changes["counts"]["unchanged_correct"] = 40
    saved = load_report(write_report(compared, tmp_path))

    wire = api_report(saved)
    assert "answer_changes" not in wire["baseline"]["targets"][0]
    assert "answer_changes" not in wire["comparison_summary"]
    assert wire["overall"] == compared.overall


def test_unreconciled_saved_unmatched_reasons_omit_breakdown_but_keep_totals():
    compared = compare_baseline(five_of_six("current", 1), five_of_six("baseline", 0))
    changes = _comparison({"baseline": compared.baseline})
    changes["unmatched"]["reasons"]["only_in_one_run"]["current"] = 1

    wire = api_report(compared)
    assert _comparison(wire)["unmatched"] == {"baseline": 0, "current": 0, "reasons": {}}
    assert wire["comparison_summary"]["answer_changes"]["counts"] == changes["counts"]


@pytest.mark.parametrize("damage", ("wrong_current_score", "wrong_fixture", "missing_outcome", "missing_evaluation", "duplicate_id"))
def test_saved_answer_change_link_must_agree_with_unique_recorded_evidence(tmp_path, damage):
    compared = compare_baseline(five_of_six("current", 1), five_of_six("baseline", 0))
    changes = _comparison({"baseline": compared.baseline})
    changed, = changes["changes"]["correct_to_incorrect"]
    record = compared.requests[1]
    if damage == "wrong_current_score":
        changed["current"]["request_id"] = "current-2"
    elif damage == "wrong_fixture":
        changed["fixture_id"] = "other-fixture"
    elif damage == "missing_outcome":
        del changed["baseline"]["outcome"]
    elif damage == "missing_evaluation":
        record.evaluation = None
    else:
        compared.requests.append(record.model_copy())
    saved = load_report(write_report(compared, tmp_path))

    wire = api_report(saved)
    rows = _comparison(wire)["changes"]
    assert rows["correct_to_incorrect"] == []
    assert rows["incorrect_to_correct"] == [{"baseline_id": "baseline-0", "current_id": "current-0", "repeats": 1}]
    assert _comparison(wire)["counts"] == changes["counts"]


def test_removed_target_adds_unmatched_coverage_without_affecting_regression(tmp_path):
    current, baseline = five_of_six("current", 5), five_of_six("baseline", 5)
    for report in (current, baseline):
        report.requests = report.requests[:3]
        report.manifest["config"]["limits"]["min_samples"] = 3
    control = compare_baseline(current, baseline)

    removed = "removed"
    targets = baseline.manifest["config"]["targets"]
    targets.append({**targets[0], "name": removed})
    baseline.requests.extend(request.model_copy(update={"id": f"removed-{index}", "target": removed})
                             for index, request in enumerate(baseline.requests[:]))
    compared = compare_baseline(current, baseline)
    assert comparison_summary(compared)["answer_changes"]["unmatched"] == {"baseline": 3, "current": 0}

    assert compared.checks == control.checks
    assert compared.overall == control.overall == "pass"
    assert {key: value for key, value in compared.baseline.items() if key != "baseline_only_answer_changes"} == control.baseline
    saved = load_report(write_report(compared, tmp_path))
    stored, = saved.baseline["baseline_only_answer_changes"]
    assert stored["target"] == removed
    assert stored["answer_changes"]["scorable"] == {"baseline": 3, "current": 0}
    assert stored["answer_changes"]["unmatched"]["reasons"]["only_in_one_run"] == {"baseline": 3, "current": 0}
    assert stored["answer_changes"]["changes"] == {direction: [] for direction in CHANGED}

    wire = api_report(saved)
    assert [target["target"] for target in wire["baseline"]["targets"]] == ["local"]
    assert wire["baseline"]["baseline_only_answer_changes"] == [stored]
    summary = wire["comparison_summary"]["answer_changes"]
    assert summary["counts"]["unchanged_correct"] == 3
    assert summary["unmatched"] == {"baseline": 3, "current": 0}
    exported = export_payload(saved, tmp_path, source_sha256="a" * 64)["detail"]["report"]
    assert exported["baseline"]["baseline_only_answer_changes"] == [stored]
    assert exported["comparison_summary"]["answer_changes"] == summary

    pristine = deepcopy(stored)
    private = "private baseline-only detail"
    stored["unexpected"] = private
    stored["answer_changes"]["unexpected"] = private
    stored["answer_changes"]["unmatched"]["unexpected"] = private
    wire = api_report(saved)
    assert wire["baseline"]["baseline_only_answer_changes"] == [pristine]
    assert private not in json.dumps(wire)

    stored["answer_changes"]["scorable"]["current"] = 1
    wire = api_report(saved)
    assert "baseline_only_answer_changes" not in wire["baseline"]
    assert wire["comparison_summary"]["answer_changes"]["unmatched"] == {"baseline": 0, "current": 0}


def _changes(rows):
    counts = dict.fromkeys(CATEGORIES, 0)
    counts["correct_to_incorrect"] = len(rows)
    sides = {"baseline": 0, "current": 0}
    return {"counts": counts, "scorable": dict.fromkeys(sides, len(rows)),
            "unmatched": {**sides, "reasons": {reason: dict(sides) for reason in REASONS}},
            "changes": dict(zip(CHANGED, (rows, []))), "method": METHOD}


def _row(current_id, baseline_id, **fields):
    return {"current": {"request_id": current_id, "outcome": "incorrect", "score": False},
            "baseline": {"request_id": baseline_id, "outcome": "correct", "score": True},
            "check": "correctness", "scenario": "warm", "fixture_id": "arithmetic-v1", "repeats": 1, **fields}


def _wire_report(report, changes):
    report.baseline = {"status": "pass", "targets": [{"target": "local", "answer_changes": changes}]}
    return api_report(report)


def test_five_thousand_changes_keep_all_links_without_repeating_request_details():
    report = make_report("current", count=0)
    template = answer("current", 0, False)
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
    report = make_report("current", count=0)
    request, another_wrong, correct = [answer("current", index, score)
                                      for index, score in enumerate((False, False, True), start=1)]
    for index, record in zip((1, 3, 4), (request, another_wrong, correct), strict=True):
        record.id = _request_id(index)
    report.requests = [request, another_wrong, correct]
    private = "secret from saved comparison"
    valid = _row(request.id, _request_id(101), question=private)
    valid["current"]["score_message"] = private
    value = _changes([
        _row(request.id, private),
        _row(_request_id(2), _request_id(102)),
        {**valid, "repeats": private},
        {**valid, "baseline": {"request_id": _request_id(103), "outcome": "incorrect", "score": False}},
        valid,
        deepcopy(valid),
        _row(another_wrong.id, _request_id(101)),
    ])
    value["changes"]["incorrect_to_correct"] = [deepcopy(valid)]
    value["counts"]["correct_to_incorrect"] = 2
    value["counts"]["incorrect_to_correct"] = 1
    value["scorable"] = {"baseline": 3, "current": 3}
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
