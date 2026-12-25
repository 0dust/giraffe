"""Saved analyses in the terminal and as redirected JSON."""

import json

import pytest

from giraffe import states
from giraffe.cli import main
from giraffe.cli_parser import load_report
from giraffe.experiments import compare_pairs
from giraffe.first_answer import recheck_first_answer
from tests.test_experiments import _report, _save
from tests.test_load_observations import make_report, record_request_counts
from tests.test_runner import client as client
from tests.test_saved_first_answer import saved_run as saved_run


def test_recheck_cli_preserves_evidence_precision_and_saved_verdict(saved_run, capsys):
    _, _, path = saved_run(retention="none")
    before = path.read_bytes()
    args = ["recheck", str(path.parent), "--first-output-ms", "500.0004"]

    assert main(args) == 0
    text = capsys.readouterr().out
    assert "First answer for service" in text
    assert "Original" in text and "Revised" in text
    assert "Verdict" in text and "fail" in text and "pass" in text
    assert text.count("500.0004") >= 3

    assert main([*args, "--target", "service", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "kind": "recheck", "outcome": "success", "exit_code": 0,
        **recheck_first_answer(load_report(path), target="service", first_output_ms=500.0004),
    }
    assert path.read_bytes() == before
    assert load_report(path).overall == "fail"


def test_recheck_cli_errors_explain_unsupported_report_or_limit(saved_run, capsys, tmp_path):
    _, _, path = saved_run()
    assert main(["recheck", str(path), "--first-output-ms", "inf", "--json"]) == states.EXIT_CODE_USAGE
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == "recheck" and result["outcome"] == "error"
    assert "finite positive number" in result["errors"][0]["message"]

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{}")
    assert main(["recheck", str(invalid), "--first-output-ms", "600"]) == states.EXIT_CODE_USAGE
    assert "Choose an original report.json" in capsys.readouterr().err


def test_experiment_cli_preserves_orders_deltas_and_invalid_attempts(tmp_path, capsys):
    def save(run_id, **kwargs):
        path = tmp_path / f"{run_id}.json"
        report = make_report(run_id=run_id, **kwargs)
        report.manifest.update(
            fixture_pack={"version": "1", "builtin_sha256": "fixed", "workload_fixture_sha256": "a" * 64},
            effective_traffic=None, load_shape={}, run_location={},
        )
        path.write_text(report.model_dump_json())
        return str(path)

    a1, b1 = save("a1"), save("b1", drain=.25)
    a2, b2 = save("a2"), save("b2", work=[{"score": None}, {"score": None}])
    a3 = save("a3")
    missing = str(tmp_path / "missing.json")
    pairs = [("AB", a1, b1), ("BA", a2, b2), ("AB", a3, missing)]
    original = (tmp_path / "a1.json").read_bytes()
    args = ["experiment", "--target", "local", "--point", "point"]
    for order, a, b in pairs:
        args.extend(["--pair", order, a, b])

    assert main(args) == 0
    text = capsys.readouterr().out
    assert "Pair 1 (A then B): matched" in text
    assert "Pair 2 (B then A): matched" in text
    assert "Pair 3 (A then B): invalid" in text
    assert "Differences by Load group" not in text
    assert "Positive performance differences favor B" in text
    assert "Total completed output tokens: 20" in text
    assert "drain seconds 0.25" in text and "observation seconds 1.25" in text
    assert "correct, timely answers/s -0.4" in " ".join(text.split())
    assert "Correct, timely answers/s: unavailable" in text
    assert "Cannot read the saved report" in text

    assert main([*args, "--output-format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {
        "kind": "experiment", "outcome": "success", "exit_code": 0,
        **compare_pairs(pairs, target="local", point_id="point"),
    }
    assert result["pairs"][1]["a"]["run_id"] == "a2"
    assert result["pairs"][1]["b"]["run_id"] == "b2"
    assert result["pairs"][1]["deltas"]["correct_work_per_second"] is None
    assert result["pairs"][2]["deltas"] is None
    assert (tmp_path / "a1.json").read_bytes() == original


@pytest.mark.parametrize("pair", [
    ("other", "a", "b"), ("AB", "a"), ("AB",),
    # Every argparse release passes a dashed value containing a space through as a pair value.
    ("AB", "a", "-b report"), ("AB", "-a report", "b"),
])
def test_experiment_cli_rejects_malformed_pair_arguments(pair, capsys):
    assert main(["experiment", "--target", "local", "--point", "point", "--pair",
                 *pair, "--json"]) == states.EXIT_CODE_USAGE
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == "experiment" and result["outcome"] == "error"
    assert "--pair" in result["errors"][0]["message"]


@pytest.mark.parametrize("option", [["--point", "point"], ["--pair", "BA", "c", "d"]], ids=["point", "next-pair"])
def test_experiment_cli_never_reads_the_next_option_as_a_report(option, capsys):
    assert main(["experiment", "--json", "--target", "local", "--point", "point", "--pair", "AB", "a", *option]) == (
        states.EXIT_CODE_USAGE)
    result = json.loads(capsys.readouterr().out)
    assert result["outcome"] == "error" and "--pair" in result["errors"][0]["message"]


def test_experiment_cli_separates_target_and_selected_point_baseline(tmp_path, capsys):
    a, b = _report("a", 0), _report("b", 1)
    for run, elapsed in ((a, 20), (b, 1100)):
        other = make_report(point_id="other", pattern="constant", drain=.2,
                            work=[{"elapsed_ms": elapsed, "arrival_elapsed_ms": elapsed, "completed_ms": elapsed}] * 2)
        run.checks[0].metrics["points"].extend(other.checks[0].metrics["points"])
        run.requests.extend(other.requests)
        record_request_counts(run)
        run.overall = run.checks[0].status = other.checks[0].status

    assert main(["experiment", "--target", "local", "--point", "point", "--pair", "AB",
                 _save(tmp_path, a), _save(tmp_path, b)]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "Target baseline comparison: fail." in text
    assert "Selected Load point baseline comparison: pass. This tested load remains accepted." in text


def test_experiment_cli_distinguishes_delayed_generation_from_missing_samples(tmp_path, capsys):
    paced = {"stream": True, "answer_reads": 2, "elapsed_ms": 400, "completed_ms": 400,
             "last_output_ms": 390, "first_read_output_tokens": 1, "last_read_output_tokens": 10}
    a, b = _report("a", 0, work=[paced]), _report("b", 1, work=[paced])
    a.observations["client_timing_health"] = {"schema_version": 1, "windows": []}
    b.observations["client_timing_health"] = {
        "schema_version": 1, "windows": [{"start_ms": 150, "end_ms": 350, "lag_ms": 150}],
    }
    args = ["experiment", "--target", "local", "--point", "point", "--pair", "AB", _save(tmp_path, a)]
    assert main([*args, _save(tmp_path, b)]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "median generation pace (tokens/s) unavailable" in text
    assert "Generation pace comparison requires timing" not in text
    before, after = text.split("B report:")
    assert "1/1 samples" in before and "raw only" not in before
    assert "1/1 samples" in after and "p50 23.1959" in after
    assert "Generation pace (tokens/s) (raw only, client scheduling delay)" in after

    c = _report("c", 2, work=[{**paced, "answer_reads": 1}])
    c.observations["client_timing_health"] = a.observations["client_timing_health"]
    assert main([*args, _save(tmp_path, c)]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "0/1 samples" in text and "missing samples" in text
    assert "client scheduling delay" not in text


@pytest.mark.parametrize("delayed", [False, True])
def test_experiment_cli_shows_opposing_mixed_group_deltas(tmp_path, capsys, delayed):
    def mixed(name, minute, phases):
        rows = []
        start = 150
        for elapsed, first in phases * 11:
            rows.append({"dispatch_ms": start, "completed_ms": start + elapsed,
                         "elapsed_ms": elapsed, "first_output_ms": first})
            start += elapsed
        run = _report(name, minute, mixed=True, work=rows, sending=1.2)
        run.observations["client_timing_health"] = {"schema_version": 1, "windows": []}
        return run

    a = mixed("a", 1, [(30, 20), (60, 40)])
    b = mixed("b", 0, [(60, 40), (30, 20)])
    if delayed:
        b.observations["client_timing_health"]["windows"].append({"start_ms": 0, "end_ms": 200, "lag_ms": 150})
    assert main(["experiment", "--target", "local", "--point", "point", "--pair", "BA",
                 _save(tmp_path, a), _save(tmp_path, b)]) == 0
    text = " ".join(capsys.readouterr().out.split())
    overall, groups = text.split("Differences by Load group")
    assert "B then A" in overall
    assert "B minus A for rates" in groups and "A minus B for latency and error rate" in groups
    short, medium = groups.split("Medium input → Short output")
    assert "Short input → Short output" in short
    assert "A: 11 valid, 11 scored" in short and "B: 11 valid, 11 scored" in short
    assert "first answer p95 (ms) +20" in medium and "completion p95 (ms) +30" in medium
    if delayed:
        assert "completion p95 (ms) unavailable" in short
        assert "client scheduling delay" in short
        assert "correct, timely answers/s unavailable" in short
    else:
        assert "completion p95 (ms) +0" in overall
        assert "first answer p95 (ms) -20" in short and "completion p95 (ms) -30" in short
