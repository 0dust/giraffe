"""Baseline answer changes stay complete on disk and compact on the browser wire."""

import json
from collections import Counter
from copy import deepcopy
from urllib.parse import quote

import pytest

from giraffe.answer_changes import CATEGORIES, CHANGED, METHOD, REASONS
from giraffe.cli_parser import load_report
from giraffe.models import CheckResult
from giraffe.report_export import export_payload
from giraffe.reporting import (_json_size, compare_baseline, comparison_summary,
                               project_comparison_answer_change_targets, write_comparison_report, write_report)
from giraffe.run_wire import api_report, public_request_record
from tests.test_answer_changes import answer, five_of_six, versioned_report


def _request_id(index):
    return f"{index:032x}"


def _native_ids(report):
    for index, record in enumerate(report.requests):
        record.id = _request_id(index)
    return report


def _comparison(value):
    target, = value["baseline"]["targets"]
    return target["answer_changes"]


@pytest.mark.parametrize(("older_side", "incomplete"), [
    ("baseline", False), ("current", False), ("baseline", True), ("current", True),
])
def test_answer_change_recapture_keeps_known_counts_and_unknown_coverage_separate(tmp_path, older_side, incomplete):
    reports = {"baseline": five_of_six("baseline", 0), "current": five_of_six("current", 1)}
    del reports[older_side].manifest["grading_versions"]
    other_side, = reports.keys() - {older_side}
    if incomplete:
        reports[other_side].observations["request_counts"] = _request_counts(local=7)

    compared = compare_baseline(reports["current"], reports["baseline"])
    saved = load_report(write_report(compared, tmp_path))
    wire = api_report(saved)
    exported = export_payload(saved, tmp_path, source_sha256="a" * 64)["detail"]["report"]

    identity_guidance = f"Rerun the {older_side} target with this Giraffe version to record question and grading identity."
    if incomplete:
        identity_guidance += f" Rerun the {other_side} target with this Giraffe version to record answer-attempt coverage."
    coverage = {older_side: "known", other_side: "unavailable" if incomplete else "known"}
    for report in (wire, exported):
        changes = _comparison(report)
        summary = report["comparison_summary"]["answer_changes"]
        for entry in (changes, summary):
            assert entry["coverage"] == coverage
            assert entry["scorable"] == {"baseline": 6, "current": 6}
            assert entry["no_comparable_grades"]
            assert entry["coverage_rerun"] == identity_guidance
            assert ("coverage unavailable" in entry["candidate_text"]) is incomplete
            assert ("recorded unmatched" in entry["coverage_text"]) is incomplete
        assert changes["unmatched"]["reasons"]["missing_identity"] == {older_side: 6, other_side: 0}
        if not incomplete:
            assert changes["unmatched"]["reasons"]["only_in_one_run"] == {older_side: 0, other_side: 6}


def test_answer_changes_survive_retention_and_project_the_same_way_in_portable_html(tmp_path):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    compared = compare_baseline(current, _native_ids(baseline))
    saved = load_report(write_report(compared, tmp_path))
    recorded = _comparison({"baseline": saved.baseline})
    assert all(not request.output for request in saved.requests)
    assert recorded == _comparison({"baseline": compared.baseline})
    original, = recorded["changes"]["correct_to_incorrect"]
    assert original["fixture_id"] == "arithmetic-v2"
    assert original == {"check": "correctness", "scenario": "sustained", "fixture_id": "arithmetic-v2",
                        "repeats": 1, "baseline_id": _request_id(1), "current_id": "current-1"}
    assert "Private" not in json.dumps(recorded)

    saved.requests[0].workload["followup_slots"] = ["private slot"]
    saved.observations["saved_observation_shortfall"] = {"targets": []}
    wire = api_report(saved)
    exported = export_payload(saved, tmp_path, source_sha256="a" * 64)["detail"]["report"]
    assert "followup_slots" not in public_request_record(saved.requests[0])["workload"]
    changes = _comparison(wire)
    assert changes == _comparison(exported)
    assert changes["method"] == METHOD
    assert changes["counts"] == recorded["counts"]
    assert changes["scorable"] == recorded["scorable"]
    assert changes["coverage"] == recorded["coverage"] == {"baseline": "known", "current": "known"}
    for report in (wire, exported):
        public_text = json.dumps(report)
        assert "question_version" not in public_text
        assert "grading_versions" not in public_text
        assert "response_constraints_sha256" not in public_text
        assert "followup_slots" not in public_text
        assert "saved_observation_shortfall" not in public_text
    assert changes["unmatched"] == recorded["unmatched"]
    assert changes["changes"] == {
        "correct_to_incorrect": [{"baseline_id": _request_id(1), "current_id": "current-1", "repeats": 1}],
        "incorrect_to_correct": [{"baseline_id": _request_id(0), "current_id": "current-0", "repeats": 1}],
    }
    assert wire["comparison_summary"]["answer_changes"] == exported["comparison_summary"]["answer_changes"]


@pytest.mark.parametrize("damage", ["inconsistent", "incomplete"])
def test_invalid_saved_answer_change_counts_omit_detail_and_summary(tmp_path, damage):
    compared = compare_baseline(five_of_six("current", 1), five_of_six("baseline", 0))
    changes = _comparison({"baseline": compared.baseline})
    if damage == "inconsistent":
        changes["counts"]["unchanged_correct"] = 40
    else:
        del changes["scorable"]
    saved = load_report(write_report(compared, tmp_path))

    wire = api_report(saved)
    assert "answer_changes" not in wire["baseline"]["targets"][0]
    assert "answer_changes" not in wire["comparison_summary"]
    assert wire["overall"] == compared.overall


def test_shared_work_projects_only_the_citing_check(tmp_path):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    for report in (current, baseline):
        record = report.requests[1]
        record.check_ids = ["correctness", "serving"]
        report.checks = [CheckResult(id="serving", target="local", title="Serving", status="pass",
                                     summary="", evidence_ids=[record.id])]
    saved = load_report(write_report(compare_baseline(current, baseline), tmp_path))
    changes = _comparison(api_report(saved))["changes"]
    loss, = changes["correct_to_incorrect"]
    gain, = changes["incorrect_to_correct"]
    assert loss["check"] == "serving"
    assert "check" not in gain

    _comparison({"baseline": saved.baseline})["changes"]["correct_to_incorrect"][0]["check"] = "correctness"
    assert _comparison(api_report(saved))["changes"]["correct_to_incorrect"] == []


def test_single_answer_change_pair_uses_singular_labels():
    current, baseline = five_of_six("current", 5), five_of_six("baseline", 5)
    current.requests = current.requests[:2]
    baseline.requests = baseline.requests[:1]
    baseline.requests[0].requested_max_tokens = 16
    current.requests[0].requested_max_tokens = 32

    wire = api_report(compare_baseline(current, baseline))
    changes = _comparison(wire)
    assert changes["coverage_text"] == "1 matched pair · 1 unmatched (baseline 0, current 1) · 0 unscored"
    assert changes["candidate_text"] == "Baseline 1 answer attempt · Current 2 answer attempts"
    assert changes["context_note"] == "Serving and sampling may differ between runs."
    assert not {"context_counts", "context_summary", "delivery"} & changes.keys()


def test_unreconciled_saved_unmatched_reasons_omit_breakdown_but_keep_totals():
    compared = compare_baseline(five_of_six("current", 1), five_of_six("baseline", 0))
    changes = _comparison({"baseline": compared.baseline})
    changes["unmatched"]["reasons"]["only_in_one_run"]["current"] = 1

    wire = api_report(compared)
    assert _comparison(wire)["unmatched"] == {"baseline": 0, "current": 0, "reasons": {}}
    assert wire["comparison_summary"]["answer_changes"]["counts"] == changes["counts"]


@pytest.mark.parametrize("damage", (
    "wrong_current_score", "wrong_target", "wrong_fixture", "missing_id", "missing_evaluation",
    "invalid_constraints", "missing_grading_version", "unverified_role", "duplicate_id",
))
def test_saved_answer_change_link_must_agree_with_unique_recorded_evidence(tmp_path, damage):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    for report in (current, baseline):
        report.requests[1] = answer(report.run_id, 1, report is baseline, fixture_id="arithmetic-v2", scorer="contains")
    compared = compare_baseline(current, _native_ids(baseline))
    changes = _comparison({"baseline": compared.baseline})
    changed, = changes["changes"]["correct_to_incorrect"]
    record = compared.requests[1]
    if damage == "wrong_current_score":
        changed["current_id"] = "current-2"
    elif damage == "wrong_target":
        record.target = "other-target"
    elif damage == "wrong_fixture":
        changed["fixture_id"] = "other-fixture"
    elif damage == "missing_id":
        del changed["baseline_id"]
    elif damage == "missing_evaluation":
        record.evaluation = None
    elif damage == "invalid_constraints":
        record.response_constraints_sha256 = "malformed"
    elif damage == "missing_grading_version":
        del compared.manifest["grading_versions"]["contains"]
    elif damage == "unverified_role":
        record.scenario = changed["scenario"] = "load_primary_short_short"
        record.check_ids = ["load"]
        changed["check"] = "load"
    else:
        compared.requests.append(record.model_copy(update={"target": "other-target"}))
    saved = load_report(write_report(compared, tmp_path))

    wire = api_report(saved)
    rows = _comparison(wire)["changes"]
    assert rows["correct_to_incorrect"] == []
    assert rows["incorrect_to_correct"] == [{"baseline_id": _request_id(0), "current_id": "current-0", "repeats": 1}]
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
    public, = wire["baseline"]["baseline_only_answer_changes"]
    assert public["target"] == stored["target"]
    for field in ("counts", "scorable", "coverage", "unmatched", "changes"):
        assert public["answer_changes"][field] == stored["answer_changes"][field]
    summary = wire["comparison_summary"]["answer_changes"]
    assert summary["counts"]["unchanged_correct"] == 3
    assert summary["unmatched"] == {"baseline": 3, "current": 0}
    exported = export_payload(saved, tmp_path, source_sha256="a" * 64)["detail"]["report"]
    assert exported["baseline"]["baseline_only_answer_changes"] == [public]
    assert exported["comparison_summary"]["answer_changes"] == summary

    pristine = deepcopy(public)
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
    assert _comparison(wire)["counts"]["unchanged_correct"] == 3
    assert "answer_changes" not in wire["comparison_summary"]


def _request_counts(**targets):
    def counted(count):
        return {"sent": count, "budget_counted": count, "budget_counted_unsent": 0,
                "budget_exempt": 0, "budget_exempt_by_reason": {}, "saved_observations": count}

    return {**counted(sum(targets.values())), "available": True, "complete": True,
            "targets": {target: counted(count) for target, count in targets.items()}}


@pytest.mark.parametrize("retained", [0, 1, 2])
def test_baseline_only_target_keeps_coverage_after_rows_are_lost(tmp_path, retained):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    targets = baseline.manifest["config"]["targets"]
    targets.append({**targets[0], "name": "removed"})
    baseline.observations["request_counts"] = _request_counts(local=6, removed=2)
    baseline.requests.extend(
        row.model_copy(update={"id": f"removed-{row.id}", "target": "removed"})
        for row in baseline.requests[:2]
    )
    path = write_report(baseline, tmp_path)
    stored = json.loads(path.read_text())
    del stored["requests"][6 + retained:]
    path.write_text(json.dumps(stored))

    wire = api_report(compare_baseline(current, load_report(path)))
    removed, = wire["baseline"]["baseline_only_answer_changes"]
    assert removed["target"] == "removed"
    expected_coverage = "known" if retained == 2 else "unavailable"
    assert removed["answer_changes"]["coverage"] == {"baseline": expected_coverage, "current": "known"}
    assert removed["answer_changes"]["unmatched"]["baseline"] == retained
    summary = wire["comparison_summary"]["answer_changes"]
    assert summary["coverage"] == {"baseline": expected_coverage, "current": "known"}
    assert summary["unmatched"]["baseline"] == retained


@pytest.mark.parametrize("counts_saved, extra", [(False, False), (True, False), (True, True)])
def test_report_copy_preserves_disagreement_about_request_coverage(tmp_path, counts_saved, extra):
    baseline, current = five_of_six("baseline", 0), five_of_six("current", 1)
    current.checks[0].evidence_ids = [record.id for record in current.requests]
    if counts_saved:
        current.observations["request_counts"] = _request_counts(local=6)
    path = write_report(current, tmp_path / "current")
    stored = json.loads(path.read_text())
    if extra:
        extra_record = answer("current", 6, True, fixture_id="extra")
        stored["requests"].append(extra_record.model_dump(mode="json"))
    else:
        del stored["requests"][5]
    path.write_text(json.dumps(stored))

    partial = load_report(path)
    copied = load_report(write_report(partial, tmp_path / "copy"))
    original, duplicate = (_comparison(api_report(compare_baseline(report, baseline)))
                           for report in (partial, copied))
    assert original == duplicate
    assert original["coverage"] == {"baseline": "known", "current": "unavailable"}
    assert original["scorable"] == {"baseline": 6, "current": 7 if extra else 5}
    assert not any(original["counts"].values())


@pytest.mark.parametrize("raw_score", ["off", "true", 0, 1])
def test_imported_non_boolean_grades_are_unscored(tmp_path, raw_score):
    baseline, current = five_of_six("baseline", 0), five_of_six("current", 1)
    path = write_report(current, tmp_path)
    stored = json.loads(path.read_text())
    stored["requests"][1]["score"] = raw_score
    path.write_text(json.dumps(stored))

    changes = _comparison(api_report(compare_baseline(load_report(path), baseline)))
    assert changes["counts"] == dict.fromkeys(CATEGORIES, 0) | {
        "unscored": 1, "incorrect_to_correct": 1, "unchanged_correct": 4,
    }
    assert changes["changes"]["correct_to_incorrect"] == []

@pytest.mark.parametrize("damage", ["missing_constraints_sibling", "missing_coverage"])
def test_saved_links_withhold_stale_pairs_for_incomplete_current_evidence(tmp_path, damage):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    current.observations["request_counts"] = _request_counts(local=6)
    compared = compare_baseline(current, baseline)
    assert _comparison(api_report(compared))["changes"]["correct_to_incorrect"]
    path = write_report(compared, tmp_path)
    stored = json.loads(path.read_text())
    if damage == "missing_constraints_sibling":
        sibling = {**stored["requests"][1], "id": "current-unknown-constraints"}
        del sibling["response_constraints_sha256"]
        stored["requests"].append(sibling)
        stored["observations"]["request_counts"] = _request_counts(local=7)
    else:
        del stored["requests"][5]
    path.write_text(json.dumps(stored))

    rows = _comparison(api_report(load_report(path)))["changes"]
    assert rows["correct_to_incorrect"] == []
    assert bool(rows["incorrect_to_correct"]) is (damage == "missing_constraints_sibling")


def _changes(rows):
    counts = dict.fromkeys(CATEGORIES, 0)
    counts["correct_to_incorrect"] = len(rows)
    sides = {"baseline": 0, "current": 0}
    return {"counts": counts, "scorable": dict.fromkeys(sides, len(rows)),
            "coverage": dict.fromkeys(sides, "known"),
            "unmatched": {**sides, "reasons": {reason: dict(sides) for reason in REASONS}},
            "changes": dict(zip(CHANGED, (rows, []))), "method": METHOD}


def _row(current_id, baseline_id, **fields):
    return {"current_id": current_id, "baseline_id": baseline_id,
            "check": "correctness", "scenario": "sustained", "fixture_id": "arithmetic-v1", "repeats": 1, **fields}


def _wire_report(report, changes):
    report.baseline = {"status": "pass", "targets": [{"target": "local", "answer_changes": changes}]}
    return api_report(report)


def test_five_thousand_changes_keep_all_links_without_repeating_request_details():
    report = versioned_report("current")
    template = answer("current", 0, False)
    request_ids = [_request_id(i) for i in range(5000)]
    report.requests = [template.model_copy(update={"id": rid}) for rid in request_ids]
    original_rows = [_row(rid, _request_id(index + 5000), fixture_id="arithmetic-v1", scenario="sustained")
                     for index, rid in enumerate(request_ids)]
    wire = _wire_report(report, _changes(original_rows))
    rows = _comparison(wire)["changes"]["correct_to_incorrect"]
    assert len(rows) == 5000
    assert rows == [{"baseline_id": _request_id(index + 5000), "current_id": rid, "repeats": 1}
                    for index, rid in enumerate(request_ids)]
    assert request_ids == [request["id"] for request in wire["requests"]]
    assert len(json.dumps(rows, separators=(",", ":"))) < 560_000


def test_saved_answer_changes_whitelist_fields_and_never_duplicate_current_links():
    report = versioned_report("current")
    request, another_wrong, correct = [answer("current", index, score)
                                      for index, score in enumerate((False, False, True), start=1)]
    for index, record in zip((1, 3, 4), (request, another_wrong, correct), strict=True):
        record.id = _request_id(index)
    report.requests = [request, another_wrong, correct]
    private = "secret-from-saved-comparison"
    valid = _row(request.id, _request_id(101), question=private)
    valid["score_message"] = private
    value = _changes([
        _row(request.id, private),
        _row(_request_id(2), _request_id(102)),
        {**valid, "repeats": private},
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


def test_saved_projection_validates_only_questions_relevant_to_links(tmp_path, monkeypatch):
    from giraffe import answer_changes as matcher

    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    for report in (current, baseline):
        report.requests.append(report.requests[1].model_copy(
            update={"id": f"{report.run_id}-same-question", "score": report is baseline},
        ))
    link_display = {}
    compared = compare_baseline(current, baseline, link_display=link_display)
    saved = load_report(write_report(compared, tmp_path))
    validated = Counter()
    validate = matcher.validated_question_version

    def track(record):
        validated[record.id] += 1
        return validate(record)

    monkeypatch.setattr(matcher, "validated_question_version", track)
    fresh, = project_comparison_answer_change_targets(compared, compact=True, link_display=link_display)
    assert not validated
    wire = api_report(saved)
    assert fresh["answer_changes"] == _comparison(wire)
    assert _comparison(wire)["counts"]["correct_to_incorrect"] == 2
    assert _comparison(wire)["changes"]["correct_to_incorrect"]
    assert validated["current-0"] == 1
    assert validated.keys() <= {"current-0", "current-1", "current-same-question"}
    assert validated.total() <= 3


@pytest.mark.parametrize("damage", [None, "swap", "reuse_current", "reuse_baseline"])
def test_saved_redaction_collisions_validate_target_membership(tmp_path, damage):
    current, baseline = versioned_report("current"), versioned_report("baseline")
    for report, correct in ((current, False), (baseline, True)):
        template = report.manifest["config"]["targets"][0]
        report.manifest["config"]["targets"] = [
            {**template, "name": name} for name in ("shop-$north", "shop-$south")
        ]
        report.requests = [
            answer(report.run_id, i, correct, fixture_id=f"price-${19+i}").model_copy(update={"target": name})
            for i, name in enumerate(("shop-$north", "shop-$south"))
        ]
    saved = load_report(write_report(compare_baseline(current, _native_ids(baseline)), tmp_path))
    left, right = (target["answer_changes"]["changes"]["correct_to_incorrect"][0]
                   for target in saved.baseline["targets"])
    if damage == "swap":
        left["current_id"], right["current_id"] = right["current_id"], left["current_id"]
    elif damage == "reuse_current":
        right["current_id"] = left["current_id"]
    elif damage == "reuse_baseline":
        right["baseline_id"] = left["baseline_id"]

    wire = api_report(saved)
    exported = export_payload(saved, tmp_path, source_sha256="a" * 64)["detail"]["report"]
    assert wire["baseline"] == exported["baseline"]
    assert [target["target"] for target in wire["baseline"]["targets"]] == ["shop-[redacted]"] * 2
    for i, target in enumerate(wire["baseline"]["targets"]):
        value = target["answer_changes"]
        assert value["counts"]["correct_to_incorrect"] == 1
        assert value["changes"]["correct_to_incorrect"] == ([] if damage else [{
            "baseline_id": _request_id(i), "current_id": f"current-{i}", "repeats": 1,
            "fixture_id": "price-[redacted]",
        }])
    assert "Private" not in json.dumps(wire["baseline"])


def test_representative_link_survives_more_repeats_than_flipped_pairs():
    current, baseline = versioned_report("current"), versioned_report("baseline")
    baseline.requests = [answer("baseline", i, True) for i in range(5)]
    current.requests = [answer("current", i, i != 1) for i in range(4)]
    wire = api_report(compare_baseline(current, _native_ids(baseline)))

    changes = _comparison(wire)
    assert changes["counts"]["correct_to_incorrect"] == 1
    row, = changes["changes"]["correct_to_incorrect"]
    assert row["baseline_id"] in {record.id for record in baseline.requests if record.score is True}
    assert row["current_id"] == "current-1"
    assert row["repeats"] == 5
    assert row["representative"] is True


@pytest.mark.parametrize("web_save", [False, True])
def test_redacted_baseline_only_targets_keep_coverage_in_both_save_paths(tmp_path, web_save):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    common, removed = "shop-$north", "shop-$southern_store"
    for report in (current, baseline):
        for record in report.requests:
            record.target = common
        report.manifest["config"]["targets"][0]["name"] = common
    targets = baseline.manifest["config"]["targets"]
    targets.append({**targets[0], "name": removed})
    baseline.requests.append(answer("baseline-only", 0, True).model_copy(update={"target": removed}))
    compared = compare_baseline(current, baseline)
    if web_save:
        path = write_report(current, tmp_path)
        before = load_report(path)
        compared = compare_baseline(before, baseline)
        limit = _json_size(compared) - 1
        write_comparison_report(compared, tmp_path, max_run_storage=limit)
        assert compared.baseline["baseline_only_answer_changes"][0]["target"] == removed
        assert path.stat().st_size <= limit
    else:
        path = write_report(compared, tmp_path)

    saved = load_report(path)
    wire = api_report(saved)
    current_entry, = wire["baseline"]["targets"]
    baseline_entry, = wire["baseline"]["baseline_only_answer_changes"]
    assert baseline_entry["target"] == current_entry["target"] == "shop-[redacted]"
    assert baseline_entry["answer_changes"]["unmatched"]["baseline"] == 1
    assert wire["comparison_summary"]["answer_changes"]["unmatched"]["baseline"] == 1
    assert removed not in path.read_text()
    if web_save:
        assert saved.requests == before.requests


@pytest.mark.parametrize("request_id, opens", [
    ("historical: request 42", True), ("folder/row", False), ("..", False), ("", False), (" ", False),
])
async def test_archive_request_reference_accepts_safe_url_segments(tmp_path, request_id, opens):
    import httpx
    from giraffe.web import create_app

    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    current.requests[1].id = request_id
    saved = load_report(write_report(compare_baseline(current, _native_ids(baseline)), tmp_path / "archived"))
    wire = api_report(saved)
    changes = _comparison(wire)["changes"]["correct_to_incorrect"]
    assert changes == ([{"baseline_id": _request_id(1), "current_id": request_id, "repeats": 1}] if opens else [])
    assert request_id in {request["id"] for request in wire["requests"]}
    if opens:
        transport = httpx.ASGITransport(app=create_app(tmp_path))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8787") as client:
            response = await client.get(f"/api/runs/archived/requests/{quote(changes[0]['current_id'], safe='')}")
        assert response.status_code == 200
        assert response.json()["id"] == request_id


@pytest.mark.parametrize("historical_id", ["historical: request 42", "private-token-without-spaces"])
def test_compact_archive_reference_keeps_current_link_without_exposing_historical_id(tmp_path, historical_id):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    baseline.requests[1].id = historical_id
    saved = load_report(write_report(compare_baseline(current, baseline), tmp_path))

    wire = api_report(saved)
    exported = export_payload(saved, tmp_path, source_sha256="a" * 64)["detail"]["report"]
    for report in (wire, exported):
        changes = _comparison(report)
        assert changes["counts"]["correct_to_incorrect"] == 1
        assert changes["changes"]["correct_to_incorrect"] == [
            {"baseline_id": None, "current_id": "current-1", "repeats": 1},
        ]
        assert historical_id not in json.dumps(report)


def test_serial_answer_change_ignores_unrelated_private_workload_metadata(tmp_path):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    for report in (current, baseline):
        report.requests[1].workload.update(
            phase="measurement", population=9, offer_index=6, session_id="private session", turn_id=4,
        )
    saved = load_report(write_report(compare_baseline(current, _native_ids(baseline)), tmp_path))
    changes = _comparison(api_report(saved))
    pair, = changes["changes"]["correct_to_incorrect"]
    assert pair == {"baseline_id": _request_id(1), "current_id": "current-1", "repeats": 1}
