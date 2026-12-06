"""Per-question correctness changes across baseline and current runs (issue #293)."""
import json

import pytest

from giraffe import answer_changes as module
from giraffe.answer_changes import answer_changes, item_identity
from giraffe.models import CheckResult, EvaluationEvidence, RequestRecord, RunConfig, RunReport, Target
from giraffe.cli_parser import load_report
from giraffe.reporting import _retained, compare_baseline, comparison_summary, write_report
from giraffe.summary_text import answer_change_counts, answer_change_lines


def record(run, index, question, score, *, expected="4", target="local", scenario="warm", fixture="arith",
           messages=None, **extra):
    completed = score is not None or extra.pop("completed", False)
    return RequestRecord(
        id=f"{run}-{index}", target=target, fixture_id=fixture, scenario=scenario,
        check_ids=["serving", "correctness"], started_at="2026-10-04T10:00:00Z",
        status="completed" if completed else "failed", http_status=200, elapsed_ms=100,
        valid=completed, score=score,
        score_message=None if score is None else ("Matched" if score else f'Mismatch. Expected: "{expected}"; received: "5".'),
        evaluation=EvaluationEvidence(messages=messages if messages is not None else [{"role": "user", "content": question}],
                                      scorer="exact", expected=expected),
        **extra)


def run_report(run_id, records, *, model="test", targets=("local",)):
    config = RunConfig(targets=[Target(name=name, url="http://localhost:8000", model=model) for name in targets])
    return RunReport(run_id=run_id, started_at="2026-10-04T10:00:00Z", finished_at="2026-10-04T10:00:01Z",
                     overall="pass", manifest={"config": config.model_dump()},
                     checks=[CheckResult(id="correctness", target=name, title="Correctness", status="pass", summary="ok")
                             for name in targets],
                     requests=records)


def five_of_six(run, flipped):
    """Six questions, five correct; ``flipped`` names the one answered incorrectly."""
    return [record(run, i, f"q{i}", i != flipped, expected=f"a{i}") for i in range(6)]


def test_one_to_one_flips_both_ways_under_an_unchanged_aggregate():
    result = answer_changes(five_of_six("new", 1), five_of_six("old", 0), "local")
    assert result["counts"] == {"correct_to_incorrect": 1, "incorrect_to_correct": 1, "unchanged_correct": 4,
                                "unchanged_incorrect": 0, "unscored": 0}
    assert result["scorable"] == {"baseline": 6, "current": 6}
    assert result["unmatched"]["baseline"] == result["unmatched"]["current"] == 0
    worse, = result["changes"]["correct_to_incorrect"]
    better, = result["changes"]["incorrect_to_correct"]
    assert (worse["baseline"]["request_id"], worse["current"]["request_id"]) == ("old-1", "new-1")
    assert (better["baseline"]["request_id"], better["current"]["request_id"]) == ("old-0", "new-0")
    assert worse["check"] == "correctness" and worse["question"] == "q1" and worse["repeats"] == 1
    assert worse["current"]["outcome"] == "incorrect" and worse["current"]["score"] is False
    both_wrong = answer_changes([record("new", 0, "q", False)], [record("old", 0, "q", False)], "local")
    assert both_wrong["counts"]["unchanged_incorrect"] == 1


def test_changed_question_or_expected_answer_is_not_matched():
    old = [record("old", 0, "q", True, expected="4"), record("old", 1, "other", True, fixture="other")]
    new = [record("new", 0, "q", False, expected="5"), record("new", 1, "other edited", False, fixture="renamed")]
    result = answer_changes(new, old, "local")
    assert sum(result["counts"].values()) == 0
    reasons = result["unmatched"]["reasons"]
    assert reasons["question_changed"] == {"baseline": 1, "current": 1}
    assert reasons["only_in_one_run"] == {"baseline": 1, "current": 1}


def test_question_changed_needs_exactly_one_identity_per_side():
    # Prefix trials share one fixture id; a changed repeat count adds trials on one side only.
    old = [record("old", i, f"trial {i}", True, fixture="prefix_shared.v1") for i in range(2)]
    new = [record("new", i, f"trial {i}", True, fixture="prefix_shared.v1") for i in range(3)]
    result = answer_changes(new, old, "local")
    assert result["counts"]["unchanged_correct"] == 2
    assert result["unmatched"]["reasons"]["only_in_one_run"] == {"baseline": 0, "current": 1}
    assert result["unmatched"]["reasons"]["question_changed"] == {"baseline": 0, "current": 0}


def test_unscored_side_is_counted_as_unscored_not_a_flip():
    result = answer_changes([record("new", 0, "q", None)], [record("old", 0, "q", True)], "local")
    assert result["counts"]["unscored"] == 1
    assert result["changes"] == {"correct_to_incorrect": [], "incorrect_to_correct": []}


def test_repeats_pair_only_when_one_side_is_uniform():
    old = [record("old", i, "q", True) for i in range(5)]
    new = [record("new", 0, "q", True), record("new", 1, "q", True), record("new", 2, "q", True),
           record("new", 3, "q", False), record("new", 4, "q", None)]
    result = answer_changes(new, old, "local")
    assert result["counts"] == {"correct_to_incorrect": 1, "incorrect_to_correct": 0, "unchanged_correct": 3,
                                "unchanged_incorrect": 0, "unscored": 1}
    assert result["changes"]["correct_to_incorrect"][0]["repeats"] == 5
    mixed = answer_changes(new, [record("old", 0, "q", True), record("old", 1, "q", False),
                                 *[record("old", i, "q", True) for i in range(2, 5)]], "local")
    assert sum(mixed["counts"].values()) == 0
    assert mixed["unmatched"]["reasons"]["repeated_unpaired"] == {"baseline": 5, "current": 5}
    # A uniform side with more repeats pairs every request of the other side; its surplus is unmatched.
    extra = answer_changes(new[:3] + [new[3]], old, "local")
    assert extra["counts"]["correct_to_incorrect"] == 1 and extra["counts"]["unchanged_correct"] == 3
    assert extra["unmatched"]["reasons"]["extra_repeats"] == {"baseline": 1, "current": 0}
    # A mixed side larger than the uniform one cannot be paired independently of order.
    short = answer_changes(new, old[:2], "local")
    assert short["unmatched"]["reasons"]["repeated_unpaired"] == {"baseline": 2, "current": 5}


@pytest.mark.parametrize("extra", [
    {"workload": {"session_id": "s1", "mode": "live"}},
    {"tool_conversation": {"calls": [], "final_content": None}},
    {"messages": []},
])
def test_inputs_depending_on_earlier_answers_or_not_kept_are_unidentified(extra):
    result = answer_changes([record("new", 0, "q", False, **extra)], [record("old", 0, "q", True, **extra)], "local")
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 1}
    assert sum(result["counts"].values()) == 0


def test_targets_are_separate_and_probes_are_excluded():
    old = [record("old", 0, "q", True), record("old", 1, "q", True, target="other"),
           record("old", 2, "probe", True, identity="team-a"), record("old", 3, "deliberate", True, intentional=True),
           record("old", 4, "cancel", True, scenario="client_cancel")]
    new = [record("new", 0, "q", False), record("new", 1, "q", True, target="other"),
           record("new", 2, "probe", False, identity="team-a"), record("new", 3, "deliberate", False, intentional=True),
           record("new", 4, "cancel", False, scenario="client_cancel")]
    local, other = answer_changes(new, old, "local"), answer_changes(new, old, "other")
    assert local["scorable"] == other["scorable"] == {"baseline": 1, "current": 1}
    assert local["counts"]["correct_to_incorrect"] == 1 and other["counts"]["unchanged_correct"] == 1
    assert answer_changes(new, old, "absent") is None


def test_cache_busting_nonces_do_not_change_identity():
    from giraffe import concurrent_load, runner, workloads

    def identity(spec):
        return item_identity(record("x", 0, "", True, expected=spec.expected, messages=spec.messages))

    base = RunConfig(targets=[Target(name="local", url="http://localhost:8000", model="test")], checks=["prefix"])
    settings = base.load_test
    first = concurrent_load.make_spec(settings, "short_short", "load_c4", {}, 200, nonce="a" * 32)
    second = concurrent_load.make_spec(settings, "short_short", "load_c4", {}, 200, nonce="b" * 32)
    assert first.messages != second.messages and identity(first) == identity(second)
    config = runner._check_config(base, "prefix")
    counter = iter(range(10_000))
    prefix_a = list(workloads.prefix_requests(config, nonce=lambda: f"{next(counter):032x}"))
    prefix_b = list(workloads.prefix_requests(config, nonce=lambda: f"{next(counter) + 5000:032x}"))
    assert [spec.messages for spec in prefix_a] != [spec.messages for spec in prefix_b]
    assert [identity(spec) for spec in prefix_a] == [identity(spec) for spec in prefix_b]
    # Only a generated leading line is ignored; a hash inside the question still distinguishes it.
    inner = "Which commit?\n" + "c" * 32 + "\n"
    assert identity(first.model_copy(update={"messages": [{"role": "user", "content": inner}]})) != identity(
        first.model_copy(update={"messages": [{"role": "user", "content": inner.replace("c", "d")}]}))


def test_compare_baseline_records_changes_without_touching_verdicts(monkeypatch):
    current, baseline = run_report("current", five_of_six("new", 1)), run_report("baseline", five_of_six("old", 0))
    compared = compare_baseline(current, baseline)
    target, = compared.baseline["targets"]
    assert target["answer_changes"]["counts"]["correct_to_incorrect"] == 1
    monkeypatch.setattr(module, "answer_changes", lambda *args: None)
    without = compare_baseline(current, baseline)
    assert "answer_changes" not in without.baseline["targets"][0]
    stripped = json.loads(json.dumps(compared.baseline))
    del stripped["targets"][0]["answer_changes"]
    assert stripped == json.loads(json.dumps(without.baseline))
    assert [check.model_dump() for check in compared.checks] == [check.model_dump() for check in without.checks]
    assert compared.overall == without.overall


def test_changed_model_still_records_answer_changes():
    compared = compare_baseline(run_report("current", five_of_six("new", 1), model="new-model"),
                                run_report("baseline", five_of_six("old", 0)))
    target, = compared.baseline["targets"]
    assert target["reasons"] and target["answer_changes"]["counts"]["incorrect_to_correct"] == 1


def test_answer_excerpts_are_removed_and_changes_survive_retention_and_reload(tmp_path):
    compared = compare_baseline(run_report("current", five_of_six("new", 1)), run_report("baseline", five_of_six("old", 0)))
    worse = compared.baseline["targets"][0]["answer_changes"]["changes"]["correct_to_incorrect"][0]
    assert worse["current"]["score_message"] == "Mismatch."
    assert "Expected" not in json.dumps(compared.baseline)
    retained = _retained(compared)
    assert retained.baseline["targets"][0]["answer_changes"] == compared.baseline["targets"][0]["answer_changes"]
    saved = load_report(write_report(compared, tmp_path))
    assert saved.baseline["targets"][0]["answer_changes"] == compared.baseline["targets"][0]["answer_changes"]
    summary = comparison_summary(saved)
    assert summary["answer_changes"]["counts"]["correct_to_incorrect"] == 1
    assert summary["answer_changes"]["text"] == answer_change_counts(summary["answer_changes"])
    assert "answer_changes" not in comparison_summary(run_report("plain", []))


def test_cli_lines_share_wording_and_truncate():
    changes = answer_changes(five_of_six("new", 1), five_of_six("old", 0), "local")
    assert answer_change_counts(changes) == ("Answer changes: 1 correct → incorrect, 1 incorrect → correct, "
                                             "4 unchanged; 0 unmatched, 0 unscored")
    lines = answer_change_lines([{"target": "local", "answer_changes": changes}], False)
    assert lines[0] == (0, answer_change_counts(changes))
    assert lines[1][1].startswith("correct → incorrect: arith (") and lines[1][1].endswith("baseline old-1 → current new-1")
    many = answer_changes([record("new", i, f"q{i}", False, expected=f"a{i}") for i in range(13)],
                          [record("old", i, f"q{i}", True, expected=f"a{i}") for i in range(13)], "local")
    lines = answer_change_lines([{"target": "gpu", "answer_changes": many}, {"target": "none"}], True)
    assert lines[0][1].startswith("gpu · Answer changes: 13 correct → incorrect")
    assert len(lines) == 12 and lines[-1] == (1, "3 more in report.json (baseline.targets[].answer_changes).")


def test_compare_command_prints_answer_changes(tmp_path, capsys):
    from giraffe.cli import main

    paths = []
    for run_id, records in (("current", five_of_six("new", 1)), ("baseline", five_of_six("old", 0))):
        paths.append(write_report(run_report(run_id, records), tmp_path / run_id))
    main(["compare", str(paths[0]), "--baseline", str(paths[1])])
    output = capsys.readouterr().out
    assert "Answer changes: 1 correct → incorrect, 1 incorrect → correct, 4 unchanged; 0 unmatched, 0 unscored" in output
    assert "  correct → incorrect: arith" in output
    main(["compare", str(paths[0]), "--baseline", str(paths[1]), "--output-format", "json"])
    payload = json.loads(capsys.readouterr().out)
    target, = payload["answer_changes"]
    assert target["target"] == "local"
    worse, = target["answer_changes"]["changes"]["correct_to_incorrect"]
    assert (worse["baseline"]["request_id"], worse["current"]["request_id"]) == ("old-1", "new-1")
    assert payload["comparison"]["answer_changes"]["counts"]["correct_to_incorrect"] == 1


def test_generated_filler_length_does_not_change_identity_and_question_is_the_last_line():
    from giraffe import concurrent_load

    settings = RunConfig(targets=[Target(name="local", url="http://localhost:8000", model="test")]).load_test

    def load_record(shape, filler, nonce, *, expected=None, prepared=True):
        spec = concurrent_load.make_spec(settings, shape, "load_c4", {}, filler, nonce=nonce)
        workload = {"input_preparation": {"method": "tokenizer", "target_tokens": spec.requested_input_tokens}} if prepared else {}
        return record("x", 0, "", True, expected=expected or spec.expected, messages=spec.messages, workload=workload,
                      requested_input_tokens=spec.requested_input_tokens,
                      requested_output_tokens=spec.requested_output_tokens)

    first, second = load_record("short_short", 427, "a" * 32), load_record("short_short", 410, "b" * 32)
    assert first.evaluation.messages != second.evaluation.messages
    assert item_identity(first) == item_identity(second)
    assert item_identity(first) != item_identity(load_record("long_short", 427, "a" * 32))
    assert item_identity(first) != item_identity(load_record("short_short", 427, "a" * 32, expected="Z9Z9"))
    # Without the generated-filler marker (saved prompts, request packs) the full text still identifies the question.
    assert item_identity(load_record("short_short", 427, "a" * 32, prepared=False)) != item_identity(
        load_record("short_short", 410, "a" * 32, prepared=False))
    changes = answer_changes([first.model_copy(update={"id": "new-0", "score": False})],
                             [second.model_copy(update={"id": "old-0"})], "local")
    worse, = changes["changes"]["correct_to_incorrect"]
    assert worse["question"] == "Question: what is the box label? Start your reply with the label."
