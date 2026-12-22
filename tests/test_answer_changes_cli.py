"""Saved answer changes in terminal and CI output."""

import json

import pytest

from giraffe.answer_evaluation import recheck_correctness
from giraffe.cli import main
from giraffe.cli_parser import load_report
from giraffe.reporting import (
    compare_baseline,
    project_comparison_answer_change_targets,
    save_baseline_report,
    write_comparison_report,
    write_report,
)
from giraffe.request_pack import pack_specs
from giraffe.run_wire import api_report, public_request_record
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_answer_changes import answer, five_of_six, recorded
from tests.test_request_pack import case, config, run_choice_pack
from tests.test_workloads import config as workload_config
from tests.virtual_clock import run_virtual


@pytest.mark.parametrize("older_side", ["baseline", "current"])
def test_compare_cli_names_the_older_run_to_recapture(tmp_path, capsys, older_side):
    paths = {
        side: write_report(five_of_six(side, miss), tmp_path / side)
        for side, miss in (("baseline", 0), ("current", 1))
    }
    args = ["compare", str(paths["current"]), "--baseline", str(paths["baseline"])]
    exit_code = main(args)
    assert "4 unchanged" in capsys.readouterr().out

    old_path = paths[older_side]
    old = json.loads(old_path.read_text())
    del old["manifest"]["grading_versions"]
    for request in old["requests"]:
        del request["question_version"]
    old_path.write_text(json.dumps(old))

    assert main(args) == exit_code
    rendered = capsys.readouterr().out
    assert "0 matched pairs · 12 unmatched (baseline 6, current 6) · 0 unscored" in rendered
    assert "Baseline 6 answer attempts · Current 6 answer attempts" in rendered
    assert f"Rerun the {older_side} target with this Giraffe version to record question and grading identity." in rendered
    assert "coverage unavailable" not in rendered
    assert "No reliable match" in rendered


@pytest.mark.parametrize(("damage", "valid_totals"), [
    ("missing_fixture", True),
    ("invalid_scenario", True),
    ("null_count", False),
    ("impossible_count", False),
    ("wrong_current_score", True),
    ("malformed_raw_score", True),
    ("missing_current_request", True),
    ("null_list", True),
])
def test_saved_comparison_with_optional_answer_changes_damage(tmp_path, capsys, damage, valid_totals):
    compared = compare_baseline(five_of_six("current", 1), five_of_six("baseline", 0))
    target, = compared.baseline["targets"]
    changes = target["answer_changes"]
    if damage == "missing_fixture":
        del changes["changes"]["correct_to_incorrect"][0]["fixture_id"]
    elif damage == "invalid_scenario":
        changes["changes"]["correct_to_incorrect"][0]["scenario"] = "load_primary_x_re"
    elif damage == "null_count":
        changes["counts"]["unchanged_correct"] = None
    elif damage == "impossible_count":
        changes["counts"]["unchanged_correct"] = 40
    elif damage == "wrong_current_score":
        compared.requests[1].score = True
    elif damage == "missing_current_request":
        del compared.requests[1]
    elif damage == "null_list":
        changes["changes"]["correct_to_incorrect"] = None
    report = write_report(compared, tmp_path / "current")
    if damage == "malformed_raw_score":
        stored = json.loads(report.read_text())
        stored["requests"][1]["score"] = "off"
        report.write_text(json.dumps(stored))
    markdown = tmp_path / "summary.md"

    args = ["report", str(report), "--verbose"]
    assert main(args) == 0
    stdout = capsys.readouterr().out
    assert main([*args, "--summary-md", str(markdown)]) == 0

    for rendered in (stdout, markdown.read_text()):
        assert "Baseline comparison" in rendered
        assert "Correct answers (Answer correctness" in rendered
        assert ("Answer changes ·" in rendered) is valid_totals
        assert ("4 unchanged" in rendered) is valid_totals
        assert ("Answer change details" in rendered) is valid_totals
        assert "arithmetic-v" not in rendered
        assert "baseline-0" not in rendered
        assert "current-1" not in rendered

    projected = list(project_comparison_answer_change_targets(load_report(report)))
    if valid_totals:
        entry, = projected
        assert entry["answer_changes"]["counts"]["correct_to_incorrect"] == 1
        assert entry["answer_changes"]["changes"]["correct_to_incorrect"] == []
        gain, = entry["answer_changes"]["changes"]["incorrect_to_correct"]
        assert gain["current"]["request_id"] == "current-0"
    else:
        assert projected == []


def test_standalone_compare_normalizes_control_characters_in_pack_fixture(tmp_path, capsys):
    configured = config([case("line one\nline two\x1b[31m")])
    spec = pack_specs(configured)[0]
    reports = []
    for run_id, output in (("current", "Wrong"), ("baseline", "A")):
        report = five_of_six(run_id, 1)
        report.requests = [recorded(run_id, 0, spec, output)]
        reports.append(write_report(report, tmp_path / run_id))

    assert main(["compare", str(reports[0]), "--baseline", str(reports[1])]) == 2

    stdout = capsys.readouterr().out
    change_lines = [line for line in stdout.splitlines() if line.startswith("  correct → incorrect ·")]
    assert len(change_lines) == 1
    assert "pack:line one line two\\x1b[31m" in change_lines[0]
    assert "baseline baseline-0 → current current-0" in change_lines[0]
    assert "\x1b" not in stdout


def test_removed_target_stays_in_cli_and_summary_coverage(tmp_path, capsys):
    current, baseline = five_of_six("current", 5), five_of_six("baseline", 5)
    current.requests = current.requests[:3]
    baseline.requests = baseline.requests[:3]
    config_targets = baseline.manifest["config"]["targets"]
    config_targets.append({**config_targets[0], "name": "removed"})
    baseline.requests += [
        request.model_copy(update={"id": f"removed-{index}", "target": "removed"})
        for index, request in enumerate(baseline.requests)
    ]
    current_path = write_report(current, tmp_path / "current")
    baseline_path = write_report(baseline, tmp_path / "baseline")
    compare_args = ["compare", str(current_path), "--baseline", str(baseline_path)]
    compare_exit = main(compare_args)

    expected = "removed · Baseline only · No comparable grades"
    assert expected in capsys.readouterr().out

    assert main([*compare_args, "--output-format", "json"]) == compare_exit
    payload = json.loads(capsys.readouterr().out)
    assert payload["comparison"]["answer_changes"]["unmatched"] == {"baseline": 3, "current": 0}
    assert list(payload["host_memory"]) == ["local"]
    assert "prefill_rates" not in payload
    local, removed = payload["answer_changes"]
    assert local["target"] == "local"
    assert removed["target"] == "removed"
    assert removed["answer_changes"]["scorable"] == {"baseline": 3, "current": 0}
    assert removed["answer_changes"]["changes"] == {"correct_to_incorrect": [], "incorrect_to_correct": []}

    compared_path = write_report(compare_baseline(current, baseline), tmp_path / "compared")
    markdown = tmp_path / "comparison.md"
    assert main(["report", str(compared_path), "--summary-md", str(markdown)]) == 0
    for rendered in (capsys.readouterr().out, markdown.read_text()):
        rendered = " ".join(rendered.split())
        assert "3 unchanged · 3 matched pairs · 3 unmatched (baseline 3, current 0)" in rendered
        assert "Baseline 6 answer attempts · Current 3 answer attempts" in rendered
        assert expected not in rendered
    assert f"Answer change details: {compared_path.resolve()}" in markdown.read_text()


def test_standalone_json_preserves_saved_request_ids_and_pair_metadata(tmp_path, capsys):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    current.requests[1].id = "archive current: answer 1"
    baseline.requests[1].id = "archive baseline: answer 1"
    current_path = write_report(current, tmp_path / "current")
    baseline_path = write_report(baseline, tmp_path / "baseline")

    sources = {path: path.read_bytes() for path in (current_path, baseline_path)}
    assert main(["compare", str(current_path), "--baseline", str(baseline_path), "--output-format", "json"]) == 2
    assert {path: path.read_bytes() for path in sources} == sources
    target, = json.loads(capsys.readouterr().out)["answer_changes"]

    pair, = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert pair == {
        "check": "correctness", "scenario": "sustained", "fixture_id": "arithmetic-v2", "repeats": 1,
        "baseline": {"request_id": "archive baseline: answer 1", "outcome": "correct", "score": True},
        "current": {"request_id": "archive current: answer 1", "outcome": "incorrect", "score": False},
    }


def test_large_comparisons_keep_automatic_summaries_aggregate_and_bound_compare_examples(tmp_path, capsys):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    for report in (current, baseline):
        report.requests = [
            answer(report.run_id, index, (index < 100) == (report is baseline),
                   fixture_id=f"question-{index}-[open](https://example.test/)")
            for index in range(200)
        ]
    current_path = write_report(current, tmp_path / "current")
    baseline_path = write_report(baseline, tmp_path / "baseline")
    compared_path = write_report(compare_baseline(current, baseline), tmp_path / "compared")
    markdown = tmp_path / "summary.md"

    assert main(["report", str(compared_path), "--summary-md", str(markdown)]) == 0
    count_line = "100 correct → incorrect, 100 incorrect → correct, 0 unchanged"
    for rendered in (capsys.readouterr().out, markdown.read_text()):
        assert count_line in " ".join(rendered.split())
        assert "200 matched pairs" in rendered
        assert "question-" not in rendered
        assert "baseline-0" not in rendered
        assert "current-0" not in rendered
        assert "Private question" not in rendered
        assert "Private expected" not in rendered
        assert "example.test" not in rendered
    assert f"Answer change details: {compared_path.resolve()}" in markdown.read_text()

    compare_args = ["compare", str(current_path), "--baseline", str(baseline_path)]
    compare_exit = main(compare_args)
    stdout = capsys.readouterr().out
    assert count_line in " ".join(stdout.split())
    for direction in ("correct → incorrect", "incorrect → correct"):
        assert len([line for line in stdout.splitlines() if line.startswith(f"  {direction} · question-")]) == 10
    assert stdout.count("90 more in the --output-format json result.") == 2

    assert main([*compare_args, "--output-format", "json"]) == compare_exit
    entry, = json.loads(capsys.readouterr().out)["answer_changes"]
    assert set(entry) == {"target", "answer_changes"}
    changes = entry["answer_changes"]["changes"]
    assert {key: len(rows) for key, rows in changes.items()} == {
        "correct_to_incorrect": 100,
        "incorrect_to_correct": 100,
    }


def test_fresh_cli_compare_does_not_revalidate_projected_questions(tmp_path, capsys, monkeypatch):
    from giraffe import answer_changes as matcher

    current = five_of_six("current", 1)
    baseline = five_of_six("baseline", 0)
    current_path = write_report(current, tmp_path / "current")
    baseline_path = write_report(baseline, tmp_path / "baseline")
    validated = []
    validate = matcher.validated_question_version

    def track(record):
        validated.append(record.id)
        return validate(record)

    monkeypatch.setattr(matcher, "validated_question_version", track)
    assert main(["compare", str(current_path), "--baseline", str(baseline_path), "--output-format", "json"]) == 2
    target, = json.loads(capsys.readouterr().out)["answer_changes"]
    changes = target["answer_changes"]["changes"]
    assert changes["correct_to_incorrect"][0]["current"]["request_id"] == "current-1"
    assert changes["incorrect_to_correct"][0]["current"]["request_id"] == "current-0"
    assert 0 < len(validated) <= len(current.requests) + len(baseline.requests)


def test_compared_reports_display_the_actual_scheduled_attempt(tmp_path, capsys, monkeypatch):
    _, baseline, _, _ = run_choice_pack(monkeypatch)
    _, current, _, _ = run_choice_pack(monkeypatch, reply="A, because B is wrong.")
    current_path = write_report(current, tmp_path / "current")
    baseline_path = write_report(baseline, tmp_path / "baseline")
    args = ["compare", str(current_path), "--baseline", str(baseline_path)]
    expected_attempts = {
        row.id: index for index, row in enumerate(
            sorted((request for request in current.requests if request.load_point),
                   key=lambda request: request.scheduled_offset_ms),
            start=1,
        )
    }
    assert len(expected_attempts) == 3

    compare_exit = main([*args, "--output-format", "json"])
    target, = json.loads(capsys.readouterr().out)["answer_changes"]
    changes = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert {row["current"]["request_id"]: row["attempt"] for row in changes
            if row["current"]["request_id"] in expected_attempts} == expected_attempts
    control, = [row for row in changes if row["current"]["request_id"] not in expected_attempts]
    assert "attempt" not in control
    assert main(args) == compare_exit
    stdout = capsys.readouterr().out
    for request_id, attempt in expected_attempts.items():
        line, = [line for line in stdout.splitlines() if f"current {request_id}" in line]
        assert f"Attempt {attempt}" in line

    compared = compare_baseline(load_report(current_path), load_report(baseline_path))
    saved = load_report(write_report(compared, tmp_path / "compared"))
    target, = api_report(saved)["baseline"]["targets"]
    compact = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert {row["current_id"]: row["attempt"] for row in compact
            if row["current_id"] in expected_attempts} == expected_attempts


@pytest.mark.usefixtures("local_tokenizer")
def test_saved_score_coercion_preserves_cli_verdict_and_private_evidence(tmp_path, capsys, monkeypatch):
    def save(name, mode):
        async def measure():
            with SimEndpoint(mode=mode, fault_contains="T8R2") as endpoint:
                return await run_suite(workload_config(
                    endpoint, checks=["correctness"], samples=90, concurrency=1, max_memory_mb=0,
                ))

        return write_report(run_virtual(monkeypatch, measure()), tmp_path / name)

    baseline_path = save("baseline", "healthy")
    current_path = save("current", "wrong")
    original = load_report(current_path)
    assert recheck_correctness(original, target=None, min_correctness=.9)["original"]["status"] == "fail"
    raw = json.loads(current_path.read_text())
    failed = [row for row in raw["requests"] if row.get("score") is False]
    assert len(failed) == 30
    failed_ids = {row["id"] for row in failed}
    variant = tmp_path / "variant.json"

    def compare(path):
        result = main(["compare", str(path), "--baseline", str(baseline_path), "--output-format", "json"])
        output = capsys.readouterr()
        return result, json.loads(output.out) if result != 4 else None

    missing = object()
    for encoded, score, scored, exit_code in (
        (False, False, 90, 1), (0, False, 90, 1), ("false", False, 90, 1),
        ("unknown", None, None, 4), (None, None, 60, 0), (missing, None, 60, 0),
    ):
        for row in failed:
            if encoded is missing:
                del row["score"]
            else:
                row["score"] = encoded
        variant.write_text(json.dumps(raw))
        exit_status, payload = compare(variant)
        assert exit_status == exit_code
        if encoded == "unknown":
            with pytest.raises(ValueError, match="valid boolean"):
                load_report(variant)
            continue

        loaded = load_report(variant)
        assert sum(row.score is True for row in loaded.requests) == 60
        assert sum(row.score is not None for row in loaded.requests) == scored
        assert {row.id for row in loaded.requests if row._untrusted_score} == (
            set() if encoded is False or encoded is None else failed_ids
        )
        for row in loaded.requests:
            if row.id in failed_ids:
                assert public_request_record(row)["score"] is score
        losses = sum(target["answer_changes"]["counts"]["correct_to_incorrect"]
                     for target in payload.get("answer_changes", []))
        assert losses == (30 if encoded is False else 0)

        snapshot = tmp_path / "snapshots" / "copy.json"
        portable = tmp_path / "reference.json"
        save_baseline_report(variant, snapshot, replace=True)
        save_baseline_report(variant, portable, replace=True, portable=True)
        write_comparison_report(load_report(snapshot), snapshot.parent, max_run_storage=0)
        for path in (snapshot, portable, snapshot.parent / "report.json"):
            for row in json.loads(path.read_text())["requests"]:
                if row["id"] in failed_ids:
                    if encoded is missing:
                        assert "score" not in row
                    else:
                        assert type(row["score"]) is type(encoded) and row["score"] == encoded
            assert compare(path)[0] == exit_code
            if encoded is not False and encoded is not None:
                with pytest.raises(ValueError, match="measurements or scores"):
                    recheck_correctness(load_report(path), target=None, min_correctness=.9)
