"""Saved answer changes in terminal and CI output."""

import json

import pytest

from giraffe.cli import main
from giraffe.reporting import compare_baseline, write_report
from giraffe.request_pack import pack_specs
from tests.test_answer_changes import five_of_six, recorded
from tests.test_request_pack import case, config


@pytest.mark.parametrize(("damage", "valid_totals"), [
    ("missing_fixture", True),
    ("invalid_scenario", True),
    ("null_count", False),
    ("impossible_count", False),
    ("wrong_current_score", True),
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
    else:
        changes["changes"]["correct_to_incorrect"] = None
    report = write_report(compared, tmp_path / "current")
    markdown = tmp_path / "summary.md"

    args = ["report", str(report), "--verbose"]
    assert main(args) == 0
    stdout = capsys.readouterr().out
    assert main([*args, "--summary-md", str(markdown)]) == 0

    for rendered in (stdout, markdown.read_text()):
        assert "Baseline comparison" in rendered
        assert "Correct answers (Answer correctness" in rendered
        assert ("Answer changes:" in rendered) is valid_totals
        assert ("4 unchanged" in rendered) is valid_totals
        assert ("baseline baseline-0 → current current-0" in " ".join(rendered.split())) is valid_totals
        assert "current-1" not in rendered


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
    change_lines = [line for line in stdout.splitlines() if line.startswith("  correct → incorrect:")]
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

    expected = "removed · Baseline only · Answer changes: 0 correct → incorrect, 0 incorrect → correct"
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
    assert "removed · Baseline only · Answer changes" in capsys.readouterr().out
    assert expected in markdown.read_text()


def test_standalone_json_preserves_saved_request_ids_and_pair_metadata(tmp_path, capsys):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    current.requests[1].id = "archive current: answer 1"
    baseline.requests[1].id = "archive baseline: answer 1"
    current_path = write_report(current, tmp_path / "current")
    baseline_path = write_report(baseline, tmp_path / "baseline")

    assert main(["compare", str(current_path), "--baseline", str(baseline_path), "--output-format", "json"]) == 2
    target, = json.loads(capsys.readouterr().out)["answer_changes"]

    pair, = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert pair == {
        "check": "correctness", "scenario": "warm", "fixture_id": "arithmetic-v1", "repeats": 1,
        "baseline": {"request_id": "archive baseline: answer 1", "outcome": "correct", "score": True},
        "current": {"request_id": "archive current: answer 1", "outcome": "incorrect", "score": False},
    }


@pytest.mark.parametrize("backslashes", ["", "\\", "\\\\"])
def test_answer_change_fixture_id_is_literal_in_markdown(tmp_path, capsys, backslashes):
    fixture_id = backslashes + "[open](https://example.test/)"
    spec = pack_specs(config([case(fixture_id)]))[0]
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    current.requests = [recorded("current", 0, spec, "Wrong")]
    baseline.requests = [recorded("baseline", 0, spec, "A")]
    report = write_report(compare_baseline(current, baseline), tmp_path / "current")
    markdown = tmp_path / "summary.md"

    assert main(["report", str(report), "--summary-md", str(markdown)]) == 0
    assert f"pack:{fixture_id}" in " ".join(capsys.readouterr().out.split())
    answer_line = next(line for line in markdown.read_text().splitlines()
                       if "correct → incorrect: pack:" in line)
    assert "pack:" + backslashes * 2 + r"\[open\](https\://example.test/)" in answer_line
